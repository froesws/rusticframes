//! Parquet I/O for `DataFrame`.
//!
//! Reads Parquet files with all row groups loaded in memory.
//! Writes DataFrames using Snappy-compressed Parquet files.
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch, open_nonempty, single_batch};
use crate::{DataFrame, Series};
use arrow::array::{Array, BooleanArray, RecordBatch};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use bytes::Bytes;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};
use parquet::basic::{ConvertedType, Encoding};
use parquet::errors::ParquetError;
use parquet::file::reader::{ChunkReader, Length};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read};
use std::sync::Arc;

/// Reads a Parquet file into a `DataFrame`.
///
/// All row groups are loaded and concatenated in memory.
///
/// # Examples
///
/// ```no_run
/// use rusticframes::read_parquet;
///
/// let df = read_parquet("data.parquet").unwrap();
/// println!("{:?}", df.shape());
/// ```
pub fn read_parquet(path: &str) -> Result<DataFrame, RusticFramesError> {
    read(&open(path)?, None)
}

/// The schema [`read_parquet`] gives the file at `path`, from its footer
/// alone (no data is read), with `read_parquet`'s errors.
pub(crate) fn parquet_schema(path: &str) -> Result<SchemaRef, RusticFramesError> {
    Ok(open(path)?.schema().clone())
}

/// The file at `path` read for a lazy scan: first its whole footer schema
/// is compared with `expected`, the schema it had when the plan was built
/// (a [`RusticFramesError::SchemaMismatch`] naming both if it changed),
/// then only the columns of `projection` are decoded, in file order
/// (every column for `None`), as [`read_parquet`] would read them.
pub(crate) fn read_scan(
    path: &str,
    expected: &SchemaRef,
    projection: Option<&[Arc<str>]>,
) -> Result<DataFrame, RusticFramesError> {
    let (file, indices) = open_scan(path, expected, projection)?;
    read(&file, indices.as_deref())
}

// The file at `path` opened for a lazy scan, once its footer schema is
// checked against `expected`, and the indices of the columns of
// `projection` in it (`None` for every column).
fn open_scan(
    path: &str,
    expected: &SchemaRef,
    projection: Option<&[Arc<str>]>,
) -> Result<(ParquetFile, Option<Vec<usize>>), RusticFramesError> {
    let file = open(path)?;
    check_unchanged(path, expected, file.schema())?;
    let indices = projection
        .map(|columns| indices_of(file.schema(), columns))
        .transpose()?;
    Ok((file, indices))
}

/// The schema of a lazy scan of a file whose schema is `schema`, read
/// with `projection` (see [`read_scan`]).
pub(crate) fn scan_schema(
    schema: &SchemaRef,
    projection: Option<&[Arc<str>]>,
) -> Result<SchemaRef, RusticFramesError> {
    match projection {
        None => Ok(Arc::clone(schema)),
        Some(columns) => Ok(SchemaRef::new(
            schema.project(&indices_of(schema, columns)?)?,
        )),
    }
}

// The indices of `columns` in `schema`, which must list them in its own
// order.
fn indices_of(schema: &Schema, columns: &[Arc<str>]) -> Result<Vec<usize>, RusticFramesError> {
    let indices = columns
        .iter()
        .map(|name| index_of(schema, name))
        .collect::<Result<Vec<_>, _>>()?;
    debug_assert!(
        indices.is_sorted(),
        "a projection lists columns in file order"
    );
    Ok(indices)
}

// The index of the column `name` in `schema`.
fn index_of(schema: &Schema, name: &str) -> Result<usize, RusticFramesError> {
    schema
        .index_of(name)
        .map_err(|_| RusticFramesError::ColumnNotFound(name.to_string()))
}

// `Ok` when the file at `path` still has the schema `expected` (from its
// footer when the plan was built); `now` is its footer schema today.
fn check_unchanged(
    path: &str,
    expected: &SchemaRef,
    now: &SchemaRef,
) -> Result<(), RusticFramesError> {
    // Compared as names and `DataType`s, not as text: `DataType`'s
    // `Display` does not escape nested field names, so different schemas
    // can print alike.
    let unchanged = now.fields().len() == expected.fields().len()
        && now
            .fields()
            .iter()
            .zip(expected.fields())
            .all(|(n, e)| n.name() == e.name() && n.data_type() == e.data_type());
    if unchanged {
        return Ok(());
    }
    let text = |schema: &SchemaRef| {
        schema
            .fields()
            .iter()
            .map(|f| format!("{}: {}", f.name(), f.data_type()))
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(RusticFramesError::SchemaMismatch(format!(
        "{path:?} changed after scan_parquet: its columns were [{}], now [{}]",
        text(expected),
        text(now)
    )))
}

type Builder = ParquetRecordBatchReaderBuilder<SharedFile>;

/// Files with fewer rows are decoded by one reader even with `rayon`.
/// Measured on `lineitem` (16 columns, generic x86-64): from 16,384 rows
/// one task per column reads 1.7-1.9x faster (whole file or the 7 columns
/// of TPC-H q1, 7 or 22 threads); at 4,096 rows q1 is a draw (0.1 ms), so
/// waking the pool and building a reader per column stops paying off.
#[cfg(feature = "rayon")]
const PAR_MIN_ROWS: usize = 16_384;

// An open Parquet file and its footer, read once: readers are built from
// it instead of each reading the footer again. Clones share both.
#[derive(Clone)]
struct ParquetFile {
    file: SharedFile,
    metadata: ArrowReaderMetadata,
}

impl ParquetFile {
    // The whole schema of the file, from its footer.
    fn schema(&self) -> &SchemaRef {
        self.metadata.schema()
    }

    // A reader builder over the file, from the footer already read.
    fn builder(&self) -> Builder {
        Builder::new_with_metadata(self.file.clone(), self.metadata.clone())
    }

    // A reader of every row of the root columns at `indices` (every column
    // for `None`), in batches of the file's row count, so normally one.
    fn reader(
        &self,
        indices: Option<&[usize]>,
    ) -> Result<ParquetRecordBatchReader, RusticFramesError> {
        let mut builder = self.builder();
        if let Some(indices) = indices {
            let mask = ProjectionMask::roots(builder.parquet_schema(), indices.iter().copied());
            builder = builder.with_projection(mask);
        }
        // Batch size equal to the total row count yields a single batch,
        // skipping the full data copy in concat_batches.
        let total_rows = builder.metadata().file_metadata().num_rows() as usize;
        Ok(builder.with_batch_size(total_rows.max(1)).build()?)
    }
}

// The one open file every reader of a read shares, read with positional
// reads: readers on other threads never move a shared cursor, and all of
// them read the file that was opened, even if `path` is replaced meanwhile.
// Reads, errors and lengths are those of `parquet`'s `ChunkReader` for a
// `File`.
#[derive(Clone)]
struct SharedFile(Arc<File>);

impl Length for SharedFile {
    fn len(&self) -> u64 {
        Length::len(self.0.as_ref())
    }
}

impl ChunkReader for SharedFile {
    type T = BufReader<FileAt>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(BufReader::new(FileAt(Arc::clone(&self.0), start)))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let mut buffer = Vec::with_capacity(length);
        let read = FileAt(Arc::clone(&self.0), start)
            .take(length as u64)
            .read_to_end(&mut buffer)?;
        if read != length {
            return Err(ParquetError::EOF(format!(
                "Expected to read {length} bytes, read only {read}"
            )));
        }
        Ok(buffer.into())
    }
}

// A reader of a shared file from an offset of its own.
struct FileAt(Arc<File>, u64);

impl Read for FileAt {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(self.0.as_ref(), buf, self.1)?;
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(self.0.as_ref(), buf, self.1)?;
        // Elsewhere through the shared cursor, so whole reads and
        // `ScanChunks::read` keep to one reader there.
        #[cfg(not(any(unix, windows)))]
        let read = {
            use std::io::{Seek, SeekFrom};
            let mut file = self.0.as_ref();
            file.seek(SeekFrom::Start(self.1))?;
            file.read(buf)?
        };
        self.1 += read as u64;
        Ok(read)
    }
}

// Opens `path` and reads its footer, rejecting empty files.
fn open(path: &str) -> Result<ParquetFile, RusticFramesError> {
    let file = SharedFile(Arc::new(open_nonempty(path)?));
    // The options `ParquetRecordBatchReaderBuilder::try_new` uses.
    let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
        .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string()))?;
    Ok(ParquetFile { file, metadata })
}

// The root columns of the file at `indices` (in file order, no repeats;
// every column for `None`), as `read_parquet` gives them: only those
// columns are decoded. With the `rayon` feature, several columns and at
// least `PAR_MIN_ROWS` rows, the file is read as one scan chunk, each column
// decoded by its own task straight into one array; any other case, and a
// chunk that cannot be read that way, goes through `read_together`, which
// gives the result and the error of a single reader (the first failing
// column in file order, whatever thread fails first).
fn read(file: &ParquetFile, indices: Option<&[usize]>) -> Result<DataFrame, RusticFramesError> {
    // `file.schema()` describes the whole file.
    let schema = match indices {
        None => file.schema().clone(),
        Some(indices) => SchemaRef::new(file.schema().project(indices)?),
    };
    #[cfg(feature = "rayon")]
    if cfg!(any(unix, windows)) && schema.fields().len() > 1 {
        let indices =
            indices.map_or_else(|| (0..schema.fields().len()).collect(), <[usize]>::to_vec);
        if let Ok(chunks) = chunks_of(file.clone(), indices, usize::MAX)
            && chunks.rows() >= PAR_MIN_ROWS
            && let Some(mut whole) = chunks.read(0, chunks.rows())
        {
            return Ok(whole.remove(0));
        }
    }
    batch_to_dataframe(&schema, read_together(file, indices, &schema)?)
}

// The columns at `indices` read by one reader, which decodes them one
// after the other, each over every row group: the first column of the
// file that fails gives the error.
fn read_together(
    file: &ParquetFile,
    indices: Option<&[usize]>,
    schema: &SchemaRef,
) -> Result<RecordBatch, RusticFramesError> {
    let batches: Vec<RecordBatch> = file.reader(indices)?.collect::<Result<_, _>>()?;
    single_batch(schema, batches)
}

/// A lazy scan's file cut into chunks of consecutive row groups, for the
/// streaming executor, which decodes one chunk at a time instead of the
/// whole file (see [`scan_chunks`]). Whole reads take the file as one
/// chunk.
pub(crate) struct ScanChunks {
    file: ParquetFile,
    // The root columns read, in file order.
    indices: Vec<usize>,
    // Their schema.
    schema: SchemaRef,
    chunks: Vec<Chunk>,
    // The file's footer with some string columns read as dictionaries (see
    // `ScanChunks::encode_strings`).
    encoded: Option<ArrowReaderMetadata>,
}

/// A string column is read as dictionaries when its dictionary page takes
/// at most this many bytes in the file in every row group: far less than
/// the 1 MiB at which writers give dictionaries up, and a small table to
/// look values up in.
const MAX_DICTIONARY_BYTES: i64 = 16 * 1024;

// Consecutive row groups decoded together: `groups`, holding `rows` rows.
struct Chunk {
    groups: Vec<usize>,
    rows: usize,
}

/// The file at `path` for a lazy scan as [`read_scan`] reads it (same
/// checks and errors first, same columns), cut into chunks: each holds
/// consecutive row groups, as few as give at least `min_rows` rows (fewer
/// at the end of the file). Row groups without rows are left out.
pub(crate) fn scan_chunks(
    path: &str,
    expected: &SchemaRef,
    projection: Option<&[Arc<str>]>,
    min_rows: usize,
) -> Result<ScanChunks, RusticFramesError> {
    let (file, indices) = open_scan(path, expected, projection)?;
    let indices = indices.unwrap_or_else(|| (0..file.schema().fields().len()).collect());
    chunks_of(file, indices, min_rows)
}

// The root columns at `indices` (in file order, no repeats) of `file`, cut
// into chunks as `scan_chunks` cuts them.
fn chunks_of(
    file: ParquetFile,
    indices: Vec<usize>,
    min_rows: usize,
) -> Result<ScanChunks, RusticFramesError> {
    let schema = SchemaRef::new(file.schema().project(&indices)?);
    let mut chunks: Vec<Chunk> = Vec::new();
    for (group, metadata) in file.metadata.metadata().row_groups().iter().enumerate() {
        let rows = usize::try_from(metadata.num_rows()).map_err(|_| {
            RusticFramesError::InvalidSchema(format!(
                "row group {group} has {} rows",
                metadata.num_rows()
            ))
        })?;
        if rows == 0 {
            continue;
        }
        match chunks.last_mut() {
            Some(chunk) if chunk.rows < min_rows => {
                chunk.groups.push(group);
                chunk.rows += rows;
            }
            _ => chunks.push(Chunk {
                groups: vec![group],
                rows,
            }),
        }
    }
    Ok(ScanChunks {
        file,
        indices,
        schema,
        chunks,
        encoded: None,
    })
}

impl ScanChunks {
    /// The number of chunks.
    pub(crate) fn len(&self) -> usize {
        self.chunks.len()
    }

    /// The rows of the whole file.
    pub(crate) fn rows(&self) -> usize {
        self.chunks.iter().map(|c| c.rows).sum()
    }

    /// The schema of every chunk read.
    pub(crate) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// These chunks with each `Utf8` column that has a small dictionary
    /// ([`MAX_DICTIONARY_BYTES`]) in every row group read as `dtype`, an
    /// Arrow dictionary of strings: the same values, each row's an index
    /// into the distinct ones.
    pub(crate) fn encode_strings(mut self, dtype: &DataType) -> ScanChunks {
        let metadata = self.file.metadata.metadata();
        let leaves = self.file.metadata.parquet_schema();
        let small = |root: usize| {
            let mut own =
                (0..leaves.num_columns()).filter(|&leaf| leaves.get_column_root_idx(leaf) == root);
            let Some(leaf) = own.next() else { return false };
            // The decoder gives dictionary values the type `Utf8` only for
            // `UTF8` columns (JSON and ENUM ones come out as binary).
            if leaves.column(leaf).converted_type() != ConvertedType::UTF8 {
                return false;
            }
            let mut groups = (metadata.row_groups().iter()).filter(|group| group.num_rows() > 0);
            groups.all(|group| {
                let column = group.column(leaf);
                // Every data page must be dictionary-encoded: after a writer
                // gives its dictionary up, the rest of the group is plain
                // text, which `read_encoded` would read whole and hash again.
                // Unknown encodings count as not.
                let dictionary_only = column.page_encoding_stats_mask().is_some_and(|mask| {
                    mask.is_only(Encoding::RLE_DICTIONARY)
                        || mask.is_only(Encoding::PLAIN_DICTIONARY)
                });
                dictionary_only
                    && column.dictionary_page_offset().is_some_and(|start| {
                        let bytes = column.data_page_offset().checked_sub(start);
                        bytes.is_some_and(|b| (1..=MAX_DICTIONARY_BYTES).contains(&b))
                    })
            })
        };
        let mut any = false;
        let fields: Vec<_> = (self.file.schema().fields().iter().enumerate())
            .map(|(root, field)| {
                let encode = self.indices.contains(&root)
                    && field.data_type() == &DataType::Utf8
                    && small(root);
                any |= encode;
                match encode {
                    true => Arc::new(field.as_ref().clone().with_data_type(dtype.clone())),
                    false => Arc::clone(field),
                }
            })
            .collect();
        if any {
            let metadata_of = self.file.schema().metadata().clone();
            let schema = Arc::new(Schema::new_with_metadata(fields, metadata_of));
            let options = ArrowReaderOptions::default().with_schema(schema);
            self.encoded = ArrowReaderMetadata::try_new(Arc::clone(metadata), options).ok();
        }
        self
    }

    /// Whether [`encode_strings`](Self::encode_strings) encodes a column.
    pub(crate) fn encodes_strings(&self) -> bool {
        self.encoded.is_some()
    }

    // Whether column `c` (a position in `schema`) is read as dictionaries.
    fn is_encoded(&self, c: usize) -> bool {
        self.encoded.as_ref().is_some_and(|encoded| {
            encoded.schema().field(self.indices[c]).data_type() != self.schema.field(c).data_type()
        })
    }

    // The rows of `chunk` of the encoded column `c` in batches of
    // `batch_rows` rows. Each row group is read whole, with the dictionary
    // it was written with, and cut; a batch over several groups gets the
    // values of each one's dictionary (some may repeat). One reader over the
    // groups would build a new dictionary for such a batch, from the text
    // of every row.
    fn read_encoded(
        &self,
        chunk: &Chunk,
        batch_rows: usize,
        c: usize,
    ) -> Option<Vec<arrow::array::ArrayRef>> {
        let encoded = self.encoded.as_ref()?;
        let mut batches = vec![Vec::new(); chunk.rows.div_ceil(batch_rows)];
        let mut read = 0;
        for &group in &chunk.groups {
            let rows = usize::try_from(encoded.metadata().row_group(group).num_rows()).ok()?;
            let mut reader = (self.chunk_reader(encoded, &[group], c))
                .with_batch_size(rows)
                .build()
                .ok()?;
            let whole = reader.next()?.ok()?;
            if !matches!(whole.column(0).data_type(), DataType::Dictionary(_, v) if **v == DataType::Utf8)
            {
                return None;
            }
            if whole.num_rows() != rows || reader.next().is_some() {
                return None;
            }
            let mut start = 0;
            while start < rows {
                let len = (batch_rows - read % batch_rows).min(rows - start);
                let part = whole.column(0).slice(start, len);
                batches.get_mut(read / batch_rows)?.push(part);
                start += len;
                read += len;
            }
        }
        batches
            .into_iter()
            .map(|parts| match &parts[..] {
                [part] => Some(Arc::clone(part)),
                _ => {
                    let parts: Vec<&dyn Array> = parts.iter().map(|p| p.as_ref()).collect();
                    arrow::compute::concat(&parts).ok()
                }
            })
            .collect()
    }

    /// The rows of chunk `i` in batches of `batch_rows` rows (the last one
    /// shorter), each column decoded by its own reader (with the `rayon`
    /// feature, one task per column), as [`read_scan`] would give those
    /// rows. `None` when there is no chunk `i`, or when a column fails,
    /// panics or does not decode into those batches: the caller then reads
    /// the file with `read_scan`, for its result or its error.
    pub(crate) fn read(&self, i: usize, batch_rows: usize) -> Option<Vec<DataFrame>> {
        let all: Vec<usize> = (0..self.indices.len()).collect();
        self.read_columns(i, batch_rows, &all)
    }

    /// The compressed bytes the columns at `columns` (positions in
    /// [`schema`](Self::schema)) take in the file, from its footer.
    pub(crate) fn bytes(&self, columns: &[usize]) -> u64 {
        let groups = self.file.metadata.metadata().row_groups();
        let leaves = |c: usize| {
            let root = self.indices[c];
            let schema = self.file.metadata.parquet_schema();
            (0..schema.num_columns()).filter(move |&l| schema.get_column_root_idx(l) == root)
        };
        columns
            .iter()
            .flat_map(|&c| leaves(c))
            .map(|l| {
                groups
                    .iter()
                    .map(|g| u64::try_from(g.column(l).compressed_size()).unwrap_or(0))
                    .sum::<u64>()
            })
            .sum()
    }

    /// [`read`](Self::read) of only the columns at `columns` (positions in
    /// [`schema`](Self::schema), in its order).
    pub(crate) fn read_columns(
        &self,
        i: usize,
        batch_rows: usize,
        columns: &[usize],
    ) -> Option<Vec<DataFrame>> {
        use arrow::array::ArrayRef;
        let chunk = self.chunks.get(i)?;
        let batches = chunk.rows.div_ceil(batch_rows);
        let column = |c: usize| -> Option<Vec<ArrayRef>> {
            if self.is_encoded(c) {
                return self.read_encoded(chunk, batch_rows, c);
            }
            let reader = self
                .chunk_reader(&self.file.metadata, &chunk.groups, c)
                .with_batch_size(batch_rows)
                .build()
                .ok()?;
            let arrays: Vec<ArrayRef> = reader
                .map(|batch| batch.ok().map(|b| Arc::clone(b.column(0))))
                .collect::<Option<_>>()?;
            let sizes_ok = arrays.len() == batches
                && arrays
                    .iter()
                    .enumerate()
                    .all(|(b, a)| a.len() == batch_rows.min(chunk.rows - b * batch_rows));
            sizes_ok.then_some(arrays)
        };
        let mut arrays: Vec<std::vec::IntoIter<ArrayRef>> = self
            .decode(columns, column)?
            .into_iter()
            .map(Vec::into_iter)
            .collect();
        (0..batches)
            .map(|_| {
                let series = columns
                    .iter()
                    .zip(arrays.iter_mut())
                    .map(|(&c, arrays)| {
                        Some(Series::new(self.schema.field(c).name(), arrays.next()?))
                    })
                    .collect::<Option<Vec<_>>>()?;
                DataFrame::new(series).ok()
            })
            .collect()
    }

    /// The rows of chunk `i` that `keep` selects (masks without nulls,
    /// together one value per row of the chunk) of the columns at
    /// `columns` (positions in [`schema`](Self::schema), in its order),
    /// each as one array, as [`read_columns`](Self::read_columns) would
    /// give them after a filter by `keep`. Pages that hold no selected row
    /// are skipped, not decoded. `None` as for `read`.
    pub(crate) fn read_selected(
        &self,
        i: usize,
        columns: &[usize],
        keep: &[BooleanArray],
    ) -> Option<Vec<Series>> {
        use arrow::array::ArrayRef;
        use parquet::arrow::arrow_reader::RowSelection;
        let chunk = self.chunks.get(i)?;
        let total: usize = keep.iter().map(Array::len).sum();
        if total != chunk.rows || keep.iter().any(|k| k.null_count() > 0) {
            return None;
        }
        let kept: usize = keep.iter().map(BooleanArray::true_count).sum();
        let selection = RowSelection::from_filters(keep);
        let column = |c: usize| -> Option<ArrayRef> {
            if kept == 0 {
                return Some(arrow::array::new_empty_array(
                    self.schema.field(c).data_type(),
                ));
            }
            let mut reader = self
                .chunk_reader(&self.file.metadata, &chunk.groups, c)
                .with_row_selection(selection.clone())
                .with_batch_size(kept)
                .build()
                .ok()?;
            let batch = reader.next()?.ok()?;
            let ok = batch.num_rows() == kept && reader.next().is_none();
            ok.then(|| Arc::clone(batch.column(0)))
        };
        let arrays = self.decode(columns, column)?;
        Some(
            columns
                .iter()
                .zip(arrays)
                .map(|(&c, array)| Series::new(self.schema.field(c).name(), array))
                .collect(),
        )
    }

    // A reader builder of column `c` (a position in `schema`) over the row
    // groups `groups`, with the footer `metadata`.
    fn chunk_reader(&self, metadata: &ArrowReaderMetadata, groups: &[usize], c: usize) -> Builder {
        let builder = Builder::new_with_metadata(self.file.file.clone(), metadata.clone());
        let mask = ProjectionMask::roots(builder.parquet_schema(), [self.indices[c]]);
        builder
            .with_row_groups(groups.to_vec())
            .with_projection(mask)
    }

    // `column(c)` for each of `columns`, one task each with the `rayon`
    // feature. `None` if any gives `None` or panics.
    fn decode<T: Send>(
        &self,
        columns: &[usize],
        column: impl Fn(usize) -> Option<T> + Sync,
    ) -> Option<Vec<T>> {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let decode = |c: usize| catch_unwind(AssertUnwindSafe(|| column(c))).ok().flatten();
        // Elsewhere than on Unix and Windows, readers share the file's
        // cursor (see `FileAt`), so they take turns.
        #[cfg(feature = "rayon")]
        let decoded: Vec<Option<T>> = if cfg!(any(unix, windows)) {
            use rayon::prelude::*;
            columns.par_iter().map(|&c| decode(c)).collect()
        } else {
            columns.iter().map(|&c| decode(c)).collect()
        };
        #[cfg(not(feature = "rayon"))]
        let decoded: Vec<Option<T>> = columns.iter().map(|&c| decode(c)).collect();
        decoded.into_iter().collect()
    }
}

/// Reads only the given columns of a Parquet file, in the given order.
///
/// Columns that are not requested are neither read nor decoded, which makes
/// this much faster than [`read_parquet`] followed by a selection when a
/// file has many columns.
///
/// Returns [`RusticFramesError::ColumnNotFound`] for a name missing from the
/// file and [`RusticFramesError::DuplicateColumnName`] for a name requested
/// twice. An empty list gives a `DataFrame` without columns.
///
/// # Examples
///
/// ```no_run
/// use rusticframes::read_parquet_columns;
///
/// let df = read_parquet_columns("lineitem.parquet", &["l_shipdate", "l_discount"]).unwrap();
/// assert_eq!(df.column_names(), vec!["l_shipdate", "l_discount"]);
/// ```
pub fn read_parquet_columns(path: &str, columns: &[&str]) -> Result<DataFrame, RusticFramesError> {
    let file = open(path)?;
    if columns.is_empty() {
        return DataFrame::new(Vec::new());
    }
    // Resolve names to top-level column indices, rejecting unknown and
    // repeated names before any data is read.
    let mut indices = Vec::with_capacity(columns.len());
    for &name in columns {
        let i = index_of(file.schema(), name)?;
        if indices.contains(&i) {
            return Err(RusticFramesError::DuplicateColumnName(name.to_string()));
        }
        indices.push(i);
    }
    // The columns come back in file order, then are put in the asked one.
    indices.sort_unstable();
    let by_name = read(&file, Some(&indices))?;
    let series = columns
        .iter()
        .map(|name| by_name.column(name).cloned())
        .collect::<Result<Vec<_>, _>>()?;
    DataFrame::new(series)
}

/// Writes a `DataFrame` to a Parquet file using Snappy compression.
///
/// # Examples
///
/// ```no_run
/// use rusticframes::{DataFrame, Series, write_parquet};
///
/// let df = DataFrame::new(vec![
///     Series::from("x", vec![1i32, 2]),
/// ]).unwrap();
/// write_parquet(&df, "output.parquet").unwrap();
/// ```
pub fn write_parquet(df: &DataFrame, path: &str) -> Result<(), RusticFramesError> {
    let batch = df_to_record_batch(df)?;
    // Buffered sink: Parquet writes many small chunks (page headers,
    // dictionary pages, metadata), so a raw File would issue a syscall each.
    let file = BufWriter::new(File::create(path)?);

    let props = parquet::file::properties::WriterProperties::builder()
        // Snappy chosen as default compression: fast codec with reasonable
        // compression ratio, and no external native library required (pure Rust).
        .set_compression(parquet::basic::Compression::SNAPPY)
        .build();

    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), Some(props))?;

    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

#[cfg(test)]
mod tests;
