//! Parquet I/O for `DataFrame`.
//!
//! Reads Parquet files with all row groups loaded in memory.
//! Writes DataFrames using Snappy-compressed Parquet files.
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch, open_nonempty, single_batch};
use crate::{DataFrame, Series};
use arrow::array::{Array, BooleanArray, RecordBatch};
use arrow::datatypes::{Schema, SchemaRef};
use bytes::Bytes;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};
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
    read_whole(&open(path)?)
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
    let file = open(path)?;
    check_unchanged(path, expected, file.schema())?;
    match projection {
        None => read_whole(&file),
        Some(columns) => {
            let indices = indices_of(file.schema(), columns)?;
            read_projected(&file, &indices)
        }
    }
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
// it instead of each reading the footer again.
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
        // Elsewhere through the shared cursor, so `read_all` and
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

// Every column of the file, as `read_parquet` gives it.
fn read_whole(file: &ParquetFile) -> Result<DataFrame, RusticFramesError> {
    let schema = file.schema().clone();
    let batch = read_all(file, None, &schema)?;
    batch_to_dataframe(&schema, batch)
}

// The columns of the file at `indices` (in file order, no repeats), as
// `read_parquet` gives them. Only those columns are decoded.
fn read_projected(file: &ParquetFile, indices: &[usize]) -> Result<DataFrame, RusticFramesError> {
    // `file.schema()` describes the whole file, so the projected schema is
    // derived here.
    let schema = SchemaRef::new(file.schema().project(indices)?);
    let batch = read_all(file, Some(indices), &schema)?;
    batch_to_dataframe(&schema, batch)
}

// Every row of the root columns at `indices` (every column for `None`) as
// a single batch with `schema`. With the `rayon` feature, several columns
// and at least `PAR_MIN_ROWS` rows, the columns are decoded in parallel;
// any other case, and any column that fails or does not decode into one
// batch like the others, goes through `read_together`, which gives the
// result and the error of a single reader.
fn read_all(
    file: &ParquetFile,
    indices: Option<&[usize]>,
    schema: &SchemaRef,
) -> Result<RecordBatch, RusticFramesError> {
    #[cfg(feature = "rayon")]
    {
        let rows = file.metadata.metadata().file_metadata().num_rows();
        if cfg!(any(unix, windows))
            && schema.fields().len() > 1
            && usize::try_from(rows).is_ok_and(|rows| rows >= PAR_MIN_ROWS)
        {
            let all: Vec<usize>;
            let indices = match indices {
                Some(indices) => indices,
                None => {
                    all = (0..schema.fields().len()).collect();
                    &all
                }
            };
            if let Some(batch) = read_apart(file, indices, schema) {
                return Ok(batch);
            }
        }
    }
    read_together(file, indices, schema)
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

// The columns at `indices` decoded in parallel, one reader and one task
// per column, each straight into one array (no concatenation). `None`
// when any column fails, panics or does not give exactly one batch with
// as many rows as the others: `read_together` then reads them again, so
// that errors (the first failing column in file order, whatever thread
// fails first), panics and unusual files behave exactly as with one
// reader.
#[cfg(feature = "rayon")]
fn read_apart(file: &ParquetFile, indices: &[usize], schema: &SchemaRef) -> Option<RecordBatch> {
    use arrow::array::ArrayRef;
    use rayon::prelude::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let column = |i: usize| -> Option<ArrayRef> {
        let mut batches = file.reader(Some(&[i])).ok()?;
        let batch = batches.next()?.ok()?;
        // The single reader would also ask for the next batch.
        batches
            .next()
            .is_none()
            .then(|| Arc::clone(batch.column(0)))
    };
    let columns: Vec<Option<ArrayRef>> = indices
        .par_iter()
        .map(|&i| catch_unwind(AssertUnwindSafe(|| column(i))).ok().flatten())
        .collect();
    let columns: Vec<ArrayRef> = columns.into_iter().collect::<Option<_>>()?;
    let rows = columns.first()?.len();
    if columns.iter().any(|c| c.len() != rows) {
        return None;
    }
    RecordBatch::try_new(Arc::clone(schema), columns).ok()
}

/// A lazy scan's file cut into chunks of consecutive row groups, for the
/// streaming executor, which decodes one chunk at a time instead of the
/// whole file (see [`scan_chunks`]).
pub(crate) struct ScanChunks {
    file: ParquetFile,
    // The root columns read, in file order.
    indices: Vec<usize>,
    // Their schema.
    schema: SchemaRef,
    chunks: Vec<Chunk>,
}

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
    let file = open(path)?;
    check_unchanged(path, expected, file.schema())?;
    let indices = match projection {
        None => (0..file.schema().fields().len()).collect(),
        Some(columns) => indices_of(file.schema(), columns)?,
    };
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
            let reader = self
                .chunk_reader(chunk, c)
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
                .chunk_reader(chunk, c)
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
    // groups of `chunk`.
    fn chunk_reader(&self, chunk: &Chunk, c: usize) -> Builder {
        let builder = self.file.builder();
        let mask = ProjectionMask::roots(builder.parquet_schema(), [self.indices[c]]);
        builder
            .with_row_groups(chunk.groups.clone())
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
    let by_name = read_projected(&file, &indices)?;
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
mod tests {
    use super::*;
    use crate::io::test_util::TempFile;
    use crate::lazy::scan_parquet;
    use crate::test_util::assert_bit_identical;
    use crate::{DataFrame, RusticFramesError, Series};
    use arrow::array::{
        Date32Array, Int32Array, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    };
    use parquet::basic::{Compression, Encoding};
    use parquet::column::page::Page;
    use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
    use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterPropertiesBuilder};
    use parquet::file::reader::{FileReader, SerializedFileReader};

    #[test]
    fn parquet_roundtrip_with_nulls() {
        // Reading the file back also regresses the footer bug: before the
        // writer was finalized with close(), the produced file had no footer
        // and could not be read at all.
        let df = DataFrame::new(vec![
            Series::from("int", vec![1i32, 2, 3]),
            Series::from("text", vec![Some("a"), None, Some("c")]),
            Series::from("float", vec![1.5f64, 2.5, 3.5]),
            Series::from("flag", vec![true, false, true]),
        ])
        .unwrap();
        let file = TempFile::new("roundtrip", "parquet");
        write_parquet(&df, file.path.to_str().unwrap()).unwrap();

        let back = read_parquet(file.path.to_str().unwrap()).unwrap();
        assert_eq!(back.shape(), (3, 4));
        assert_eq!(back.column_names(), vec!["int", "text", "float", "flag"]);
        assert_eq!(back.row(1).unwrap(), vec!["2", "null", "2.5", "false"]);
    }

    #[test]
    fn parquet_empty_dataframe_roundtrip() {
        let df = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
        let file = TempFile::new("empty", "parquet");
        write_parquet(&df, file.path.to_str().unwrap()).unwrap();

        let back = read_parquet(file.path.to_str().unwrap()).unwrap();
        assert_eq!(back.shape().0, 0);
        assert_eq!(back.column_names(), vec!["a"]);
    }

    // Four columns of different types, with nulls, for the projection specs.
    fn sample_file(stem: &str) -> TempFile {
        let df = DataFrame::new(vec![
            Series::from("int", vec![1i32, 2, 3]),
            Series::from("text", vec![Some("a"), None, Some("c")]),
            Series::from("float", vec![1.5f64, 2.5, 3.5]),
            Series::from("flag", vec![true, false, true]),
        ])
        .unwrap();
        let file = TempFile::new(stem, "parquet");
        write_parquet(&df, file.path.to_str().unwrap()).unwrap();
        file
    }

    #[test]
    fn parquet_columns_returns_requested_columns_in_requested_order() {
        let file = sample_file("proj_order");
        let df = read_parquet_columns(file.path.to_str().unwrap(), &["float", "text"]).unwrap();
        assert_eq!(df.shape(), (3, 2));
        assert_eq!(df.column_names(), vec!["float", "text"]);
        assert_eq!(df.row(1).unwrap(), vec!["2.5", "null"]);
    }

    #[test]
    fn parquet_columns_match_full_read() {
        let file = sample_file("proj_full");
        let path = file.path.to_str().unwrap();
        let full = read_parquet(path).unwrap();
        let all = read_parquet_columns(path, &["int", "text", "float", "flag"]).unwrap();
        assert_eq!(all.column_names(), full.column_names());
        for name in full.column_names() {
            assert_eq!(
                all.column(name).unwrap().data(),
                full.column(name).unwrap().data(),
                "{name}"
            );
        }
    }

    #[test]
    fn parquet_columns_unknown_name_errors() {
        let file = sample_file("proj_missing");
        let err = read_parquet_columns(file.path.to_str().unwrap(), &["int", "nope"]).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(ref c) if c == "nope"));
    }

    #[test]
    fn parquet_columns_duplicate_name_errors() {
        let file = sample_file("proj_dup");
        let err = read_parquet_columns(file.path.to_str().unwrap(), &["int", "int"]).unwrap_err();
        assert!(matches!(err, RusticFramesError::DuplicateColumnName(ref c) if c == "int"));
    }

    #[test]
    fn parquet_columns_empty_selection_has_no_columns() {
        let file = sample_file("proj_none");
        let df = read_parquet_columns(file.path.to_str().unwrap(), &[]).unwrap();
        assert_eq!(df.shape(), (0, 0));
    }

    #[test]
    fn parquet_columns_across_row_groups() {
        // Several row groups and batches: values must come back in order.
        let n = 10_000i64;
        let df = DataFrame::new(vec![
            Series::from("id", (0..n).collect::<Vec<i64>>()),
            Series::from("half", (0..n).map(|i| i as f64 / 2.0).collect::<Vec<f64>>()),
        ])
        .unwrap();
        let file = TempFile::new("proj_groups", "parquet");
        let batch = crate::io::df_to_record_batch(&df).unwrap();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(1_000))
            .build();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&file.path).unwrap(),
            batch.schema(),
            Some(props),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let back = read_parquet_columns(file.path.to_str().unwrap(), &["id"]).unwrap();
        assert_eq!(back.shape(), (n as usize, 1));
        assert_eq!(
            back.column("id").unwrap().data(),
            df.column("id").unwrap().data()
        );
    }

    #[test]
    fn parquet_columns_missing_and_empty_files_error_like_read_parquet() {
        let err =
            read_parquet_columns("/nonexistent/missing_rusticframes.parquet", &["a"]).unwrap_err();
        assert!(matches!(err, RusticFramesError::IoError(_)));
        let file = TempFile::new("proj_empty_file", "parquet");
        std::fs::write(&file.path, b"").unwrap();
        let err = read_parquet_columns(file.path.to_str().unwrap(), &["a"]).unwrap_err();
        assert!(matches!(err, RusticFramesError::InvalidSchema(_)));
    }

    #[test]
    fn parquet_missing_file_errors() {
        let err = read_parquet("/nonexistent/definitely_missing_rusticframes.parquet").unwrap_err();
        assert!(matches!(err, RusticFramesError::IoError(_)));
    }

    #[test]
    fn parquet_empty_file_errors() {
        let file = TempFile::new("empty_file", "parquet");
        std::fs::write(&file.path, b"").unwrap();
        let err = read_parquet(file.path.to_str().unwrap()).unwrap_err();
        assert!(matches!(err, RusticFramesError::InvalidSchema(_)));
    }

    #[test]
    fn parquet_empty_file_error_message() {
        let file = TempFile::new("empty_file_message", "parquet");
        std::fs::write(&file.path, b"").unwrap();
        let path = file.path.to_str().unwrap();
        for err in [
            read_parquet(path).unwrap_err(),
            read_parquet_columns(path, &["a"]).unwrap_err(),
        ] {
            assert!(matches!(err, RusticFramesError::InvalidSchema(m) if m == "file is empty"));
        }
    }

    // `array`'s element `i` for every row of `0..n`, null on every `k`th.
    fn nullable<T>(n: usize, k: usize, value: impl Fn(usize) -> T) -> Vec<Option<T>> {
        (0..n).map(|i| (i % k != 0).then(|| value(i))).collect()
    }

    // `n` rows of every kind of column the reads are checked on, with nulls
    // (a whole run of pages of them in `i32`), NaN and -0.0. `high` has a
    // different string on every row, `low` repeats eleven.
    fn wide_frame(n: usize) -> DataFrame {
        let float = |i: usize| match i % 7 {
            1 => f64::NAN,
            2 => -0.0,
            3 => 0.0,
            _ => i as f64 / 3.0,
        };
        let i32s =
            Int32Array::from_iter((0..n).map(|i| {
                (i % 13 != 0 && !(10_000..13_000).contains(&i)).then_some(i as i32 - 500)
            }));
        let dates = Date32Array::from(nullable(n, 5, |i| 9_000 + (i % 3_000) as i32));
        let millis = TimestampMillisecondArray::from(nullable(n, 17, |i| i as i64 * 1_001));
        let micros =
            TimestampMicrosecondArray::from(nullable(n, 19, |i| -(i as i64))).with_timezone("UTC");
        let low = StringArray::from(nullable(n, 3, |i| format!("k{}", i % 11)));
        let high = StringArray::from(nullable(n, 23, |i| format!("row-{i:08}")));
        DataFrame::new(vec![
            Series::new("i32", Arc::new(i32s)),
            Series::from("i64", (0..n).map(|i| i as i64 * 3).collect::<Vec<_>>()),
            Series::from("u8", nullable(n, 29, |i| (i % 256) as u8)),
            Series::from("f32", nullable(n, 11, |i| float(i) as f32)),
            Series::from("f64", nullable(n, 9, float)),
            Series::from("flag", nullable(n, 4, |i| i % 3 == 0)),
            Series::new("low", Arc::new(low)),
            Series::new("high", Arc::new(high)),
            Series::new("date", Arc::new(dates)),
            Series::new("millis", Arc::new(millis)),
            Series::new("micros_utc", Arc::new(micros)),
        ])
        .unwrap()
    }

    // Row groups of 40,000 rows, data pages of 1,000, and a dictionary small
    // enough for high-cardinality strings to fall back to plain pages.
    fn small_pages() -> WriterPropertiesBuilder {
        WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(Some(40_000))
            .set_data_page_row_count_limit(1_000)
            .set_write_batch_size(500)
            .set_dictionary_page_size_limit(64 * 1024)
    }

    fn file_with(df: &DataFrame, stem: &str, props: WriterProperties) -> TempFile {
        let file = TempFile::new(stem, "parquet");
        let batch = crate::io::df_to_record_batch(df).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&file.path).unwrap(),
            batch.schema(),
            Some(props),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        file
    }

    // Every way of reading the file at `path`, whole or projected, against
    // `written`, the frame it was written from.
    #[track_caller]
    fn assert_reads(path: &str, written: &DataFrame) {
        let scan = || scan_parquet(path).unwrap();
        assert_bit_identical(&read_parquet(path).unwrap(), written);
        assert_bit_identical(&scan().collect().unwrap(), written);

        let all: Vec<&str> = written.column_names();
        let reversed: Vec<&str> = all.iter().rev().copied().collect();
        let some = vec!["high", "f64", "i32", "micros_utc", "flag"];
        for names in [all, reversed, some, vec!["low"]] {
            let expected = written.select(names.iter().copied()).unwrap();
            assert_bit_identical(&read_parquet_columns(path, &names).unwrap(), &expected);
            let selected = scan().select(names.iter().copied()).collect().unwrap();
            assert_bit_identical(&selected, &expected);
        }
    }

    #[test]
    fn parquet_reads_return_the_written_values_across_row_groups_and_pages() {
        let written = wide_frame(150_000);
        let file = file_with(&written, "pages", small_pages().build());
        let path = file.path.to_str().unwrap();

        // The file has the layout this test is about.
        let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
        assert_eq!(reader.metadata().num_row_groups(), 4);
        let high = written.column_names().iter().position(|&n| n == "high");
        let pages = reader.get_row_group(0).unwrap();
        let encodings: Vec<Encoding> = pages
            .get_column_page_reader(high.unwrap())
            .unwrap()
            .map(Result::unwrap)
            .filter(|page| matches!(page, Page::DataPage { .. }))
            .map(|page| page.encoding())
            .collect();
        assert!(encodings.len() >= 40, "{}", encodings.len());
        assert!(encodings.contains(&Encoding::RLE_DICTIONARY));
        assert!(encodings.contains(&Encoding::PLAIN));

        assert_reads(path, &written);
    }

    #[test]
    fn parquet_reads_a_file_without_a_page_index() {
        // Neither column nor offset index, as pandas writes by default.
        let written = wide_frame(70_000);
        let props = small_pages()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true)
            .build();
        let file = file_with(&written, "no_index", props);
        let path = file.path.to_str().unwrap();

        let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
        for group in reader.metadata().row_groups() {
            for column in group.columns() {
                assert_eq!(column.column_index_offset(), None);
                assert_eq!(column.offset_index_offset(), None);
            }
        }

        assert_reads(path, &written);
    }

    #[test]
    fn parquet_reads_zero_rows_with_every_column() {
        let written = wide_frame(0);
        let file = file_with(&written, "zero_rows", small_pages().build());
        assert_reads(file.path.to_str().unwrap(), &written);
    }

    // The `(offset, length)` of page `page` of column `column` in row group
    // `group`, from the offset index.
    fn page_at(path: &str, group: usize, column: usize, page: usize) -> (usize, usize) {
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&File::open(path).unwrap())
            .unwrap();
        let location = &metadata.offset_index().unwrap()[group][column].page_locations()[page];
        (
            location.offset as usize,
            location.compressed_page_size as usize,
        )
    }

    #[test]
    fn parquet_corrupt_pages_fail_with_the_first_corrupt_column_in_file_order() {
        let n = 70_000;
        let written = DataFrame::new(vec![
            Series::from("early", (0..n).collect::<Vec<i64>>()),
            Series::from("middle", (0..n).map(|i| i * 2).collect::<Vec<i64>>()),
            Series::from("late", (0..n).map(|i| i * 3).collect::<Vec<i64>>()),
        ])
        .unwrap();
        // `late` is gzip, whose checksum tells it from a bad page header.
        let props = small_pages()
            .set_column_compression("late".into(), Compression::GZIP(Default::default()))
            .build();
        let file = file_with(&written, "corrupt", props);
        let path = file.path.to_str().unwrap();
        let sound = std::fs::read(path).unwrap();
        // The header of a page of `early` in the last row group, and the
        // trailer of a page of `late` in the first one.
        let (early, _) = page_at(path, 1, 0, 1);
        let (late, late_len) = page_at(path, 0, 2, 1);
        let corrupt = |ranges: &[std::ops::Range<usize>]| {
            let mut bytes = sound.clone();
            for range in ranges {
                bytes[range.clone()].fill(0xFF);
            }
            std::fs::write(path, bytes).unwrap();
        };
        let (bad_header, bad_checksum) = (early..early + 8, late + late_len - 8..late + late_len);

        // Every read of `names` (and of the whole file when `None`).
        let errors = |names: Option<&[&str]>| {
            let scan = scan_parquet(path).unwrap();
            match names {
                None => [read_parquet(path).unwrap_err(), scan.collect().unwrap_err()],
                Some(names) => [
                    read_parquet_columns(path, names).unwrap_err(),
                    scan.select(names.iter().copied()).collect().unwrap_err(),
                ],
            }
        };
        #[track_caller]
        fn assert_arrow(errors: [RusticFramesError; 2], message: &str) {
            for err in errors {
                assert!(matches!(err, RusticFramesError::Arrow(_)), "{err:?}");
                assert_eq!(err.to_string(), message);
            }
        }
        let header =
            "arrow error: Parquet argument error: Parquet error: Unexpected struct field type 15";
        let checksum = "arrow error: Parquet argument error: External: corrupt gzip stream does not have a matching checksum";

        corrupt(std::slice::from_ref(&bad_checksum));
        assert_arrow(errors(None), checksum);
        assert_arrow(errors(Some(&["late", "early"])), checksum);

        corrupt(std::slice::from_ref(&bad_header));
        assert_arrow(errors(None), header);

        // Both: the earlier column of the file wins, although its bad page
        // comes in a later row group and is asked for last.
        corrupt(&[bad_header, bad_checksum]);
        assert_arrow(errors(None), header);
        assert_arrow(errors(Some(&["late", "early"])), header);
        assert_arrow(errors(Some(&["late", "middle"])), checksum);

        // A column that is not asked for is not decoded.
        let middle = written.select(["middle"]).unwrap();
        assert_bit_identical(&read_parquet_columns(path, &["middle"]).unwrap(), &middle);
        let selected = scan_parquet(path).unwrap().select(["middle"]).collect();
        assert_bit_identical(&selected.unwrap(), &middle);
    }

    // The frames of `batches` stacked.
    fn stacked(batches: Vec<DataFrame>) -> DataFrame {
        DataFrame::concat(&batches).unwrap()
    }

    #[test]
    fn parquet_scan_chunks_hold_whole_row_groups_in_batches() {
        // Row groups of 40,000, 40,000, 40,000 and 30,000 rows.
        let written = wide_frame(150_000);
        let file = file_with(&written, "chunks", small_pages().build());
        let path = file.path.to_str().unwrap();
        let schema = parquet_schema(path).unwrap();

        // As few row groups as give 50,000 rows: two of them, then two.
        let chunks = scan_chunks(path, &schema, None, 50_000).unwrap();
        assert_eq!((chunks.len(), chunks.rows()), (2, 150_000));
        assert_eq!(chunks.schema(), &schema);
        let first = chunks.read(0, 65_536).unwrap();
        let second = chunks.read(1, 65_536).unwrap();
        let rows = |batches: &[DataFrame]| batches.iter().map(|b| b.shape().0).collect::<Vec<_>>();
        assert_eq!(rows(&first), [65_536, 14_464]);
        assert_eq!(rows(&second), [65_536, 4_464]);
        assert!(chunks.read(2, 65_536).is_none());
        let all: Vec<DataFrame> = first.into_iter().chain(second).collect();
        assert_bit_identical(&stacked(all), &written);

        // One row group each, projected; any batch size.
        let names: Vec<Arc<str>> = vec!["f64".into(), "low".into(), "micros_utc".into()];
        let chunks = scan_chunks(path, &schema, Some(&names), 1).unwrap();
        assert_eq!(chunks.len(), 4);
        let all: Vec<DataFrame> = (0..4)
            .flat_map(|i| chunks.read(i, 7_000).unwrap())
            .collect();
        assert_eq!(all[0].shape(), (7_000, 3));
        let expected = written.select(["f64", "low", "micros_utc"]).unwrap();
        assert_bit_identical(&stacked(all), &expected);
    }

    #[test]
    fn parquet_scan_chunks_fail_like_read_scan() {
        let written = wide_frame(1_000);
        let file = file_with(&written, "chunks_errors", small_pages().build());
        let path = file.path.to_str().unwrap();
        let schema = parquet_schema(path).unwrap();
        let errors = |expected: &SchemaRef, projection: Option<&[Arc<str>]>| {
            let chunks = scan_chunks(path, expected, projection, 1).err().unwrap();
            let read = read_scan(path, expected, projection).unwrap_err();
            assert_eq!(format!("{chunks:?}"), format!("{read:?}"));
        };
        // The file changed since the plan was built.
        let other = SchemaRef::new(schema.project(&[0, 1]).unwrap());
        errors(&other, None);
        // A missing file.
        let gone = TempFile::new("chunks_gone", "parquet");
        let missing = gone.path.to_str().unwrap();
        let (chunks, read) = (
            scan_chunks(missing, &schema, None, 1).err().unwrap(),
            read_scan(missing, &schema, None).unwrap_err(),
        );
        assert_eq!(format!("{chunks:?}"), format!("{read:?}"));
        // An unknown column (which a plan never asks for).
        errors(&schema, Some(&["nope".into()]));
    }

    #[test]
    fn parquet_scan_chunks_do_not_read_a_corrupt_chunk() {
        let n = 70_000;
        let written = DataFrame::new(vec![
            Series::from("early", (0..n).collect::<Vec<i64>>()),
            Series::from("late", (0..n).map(|i| i * 3).collect::<Vec<i64>>()),
        ])
        .unwrap();
        let file = file_with(&written, "chunks_corrupt", small_pages().build());
        let path = file.path.to_str().unwrap();
        let schema = parquet_schema(path).unwrap();
        // A page header of `late` in the second row group.
        let (late, _) = page_at(path, 1, 1, 1);
        let mut bytes = std::fs::read(path).unwrap();
        bytes[late..late + 8].fill(0xFF);
        std::fs::write(path, bytes).unwrap();

        let chunks = scan_chunks(path, &schema, None, 1).unwrap();
        assert_eq!(chunks.len(), 2);
        let first = stacked(chunks.read(0, 10_000).unwrap());
        assert_bit_identical(&first, &written.head(40_000));
        assert!(chunks.read(1, 10_000).is_none());
        // Without the corrupt column, both read.
        let early: Vec<Arc<str>> = vec!["early".into()];
        let chunks = scan_chunks(path, &schema, Some(&early), 1).unwrap();
        assert!(chunks.read(1, 10_000).is_some());
    }

    // ---- Whole reads (`read_parquet`, `read_parquet_columns`) around empty
    // row groups, nested columns and the size from which columns are decoded
    // in parallel. ----

    // A flat file written row group by row group, `groups[i]` rows in group
    // `i` (zero for an empty row group), with the columns `a` (required
    // i64), `b` (optional i64), `s` (optional string) and `d` (required f64)
    // in that file order, small pages, and the frame it holds.
    fn file_of_row_groups(stem: &str, groups: &[usize]) -> (TempFile, DataFrame) {
        use parquet::data_type::{ByteArray, DoubleType, Int64Type};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;
        let n: usize = groups.iter().sum();
        let a: Vec<i64> = (0..n as i64).map(|g| g * 3 - 5).collect();
        let b: Vec<Option<i64>> = nullable(n, 5, |g| g as i64 * 7);
        let s: Vec<Option<String>> = nullable(n, 4, |g| format!("s{}", g % 97));
        let d: Vec<f64> = (0..n).map(|g| g as f64 / 4.0).collect();
        let schema = Arc::new(
            parse_message_type(
                "message m { required int64 a; optional int64 b; \
                 optional binary s (STRING); required double d; }",
            )
            .unwrap(),
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_data_page_row_count_limit(2_000)
                .set_write_batch_size(500)
                .build(),
        );
        let file = TempFile::new(stem, "parquet");
        let mut writer =
            SerializedFileWriter::new(File::create(&file.path).unwrap(), schema, props).unwrap();
        let mut start = 0;
        for &rows in groups {
            let range = start..start + rows;
            start += rows;
            let mut group = writer.next_row_group().unwrap();
            let mut column = group.next_column().unwrap().unwrap();
            column
                .typed::<Int64Type>()
                .write_batch(&a[range.clone()], None, None)
                .unwrap();
            column.close().unwrap();
            let mut column = group.next_column().unwrap().unwrap();
            let levels: Vec<i16> = b[range.clone()]
                .iter()
                .map(|v| v.is_some() as i16)
                .collect();
            let values: Vec<i64> = b[range.clone()].iter().flatten().copied().collect();
            column
                .typed::<Int64Type>()
                .write_batch(&values, Some(&levels), None)
                .unwrap();
            column.close().unwrap();
            let mut column = group.next_column().unwrap().unwrap();
            let levels: Vec<i16> = s[range.clone()]
                .iter()
                .map(|v| v.is_some() as i16)
                .collect();
            let values: Vec<ByteArray> = s[range.clone()]
                .iter()
                .flatten()
                .map(|v| ByteArray::from(v.as_str()))
                .collect();
            column
                .typed::<parquet::data_type::ByteArrayType>()
                .write_batch(&values, Some(&levels), None)
                .unwrap();
            column.close().unwrap();
            let mut column = group.next_column().unwrap().unwrap();
            column
                .typed::<DoubleType>()
                .write_batch(&d[range], None, None)
                .unwrap();
            column.close().unwrap();
            group.close().unwrap();
        }
        writer.close().unwrap();
        let frame = DataFrame::new(vec![
            Series::from("a", a),
            Series::from("b", b),
            Series::new("s", Arc::new(StringArray::from(s))),
            Series::from("d", d),
        ])
        .unwrap();
        (file, frame)
    }

    // The rows of each row group of the file at `path`.
    fn row_group_rows(path: &str) -> Vec<i64> {
        let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
        reader
            .metadata()
            .row_groups()
            .iter()
            .map(|group| group.num_rows())
            .collect()
    }

    // The whole file and every projection of it in several orders (the file
    // order is `a`, `b`, `s`, `d`), against the frame it was written from.
    #[track_caller]
    fn assert_whole_reads(path: &str, written: &DataFrame) {
        assert_bit_identical(&read_parquet(path).unwrap(), written);
        let all: Vec<&str> = written.column_names();
        let reversed: Vec<&str> = all.iter().rev().copied().collect();
        for names in [
            all,
            reversed,
            vec!["s", "a"],
            vec!["d", "b", "a"],
            vec!["b", "s", "d"],
            vec!["s"],
            vec!["d"],
        ] {
            let expected = written.select(names.iter().copied()).unwrap();
            let got = read_parquet_columns(path, &names).unwrap();
            assert_eq!(got.column_names(), names);
            assert_bit_identical(&got, &expected);
        }
    }

    #[test]
    fn parquet_whole_reads_skip_over_empty_row_groups() {
        // 20,000 rows, past the size from which columns decode in parallel.
        for (stem, groups) in [
            ("empty_middle", vec![9_000, 0, 11_000]),
            ("empty_end", vec![20_000, 0]),
            ("empty_ends", vec![0, 8_000, 0, 0, 12_000, 0, 0]),
            ("empty_front", vec![0, 20_000]),
            ("empty_pairs", vec![5_000, 0, 5_000, 0, 5_000, 0, 5_000, 0]),
            ("tiny_groups", vec![1, 0, 19_998, 0, 1]),
        ] {
            let (file, written) = file_of_row_groups(stem, &groups);
            let path = file.path.to_str().unwrap();
            let expected: Vec<i64> = groups.iter().map(|&n| n as i64).collect();
            assert_eq!(row_group_rows(path), expected, "{stem}");
            assert_eq!(written.shape(), (20_000, 4));
            assert_whole_reads(path, &written);
        }
    }

    #[test]
    fn parquet_whole_reads_are_the_same_on_both_sides_of_the_parallel_threshold() {
        for n in [16_382, 16_383, 16_384, 16_385] {
            for (stem, groups) in [
                ("limit_one", vec![n]),
                ("limit_two", vec![n / 2, n - n / 2]),
                ("limit_empty_end", vec![n, 0]),
                ("limit_empty_middle", vec![n - 1, 0, 1]),
                ("limit_empty_front", vec![0, n]),
            ] {
                let (file, written) = file_of_row_groups(stem, &groups);
                let path = file.path.to_str().unwrap();
                assert_eq!(written.shape().0, n, "{stem}");
                assert_whole_reads(path, &written);
            }
        }
    }

    #[test]
    fn parquet_whole_reads_of_empty_files_and_small_groups() {
        // Only empty row groups: no rows, but the columns and their types.
        let (file, written) = file_of_row_groups("only_empty_groups", &[0, 0, 0]);
        let path = file.path.to_str().unwrap();
        assert_eq!(row_group_rows(path), [0, 0, 0]);
        assert_eq!(written.shape(), (0, 4));
        assert_whole_reads(path, &written);
        // Few rows in several groups.
        let (file, written) = file_of_row_groups("small_groups", &[3, 0, 2, 1, 0]);
        assert_whole_reads(file.path.to_str().unwrap(), &written);
    }

    #[test]
    fn parquet_whole_reads_of_one_column_and_of_many() {
        let n = 20_000;
        let one = DataFrame::new(vec![Series::from(
            "only",
            nullable(n, 6, |i| i as i64 * 11),
        )])
        .unwrap();
        let props = small_pages()
            .set_max_row_group_row_count(Some(6_000))
            .build();
        let file = file_with(&one, "one_column", props);
        let path = file.path.to_str().unwrap();
        assert_eq!(row_group_rows(path), [6_000, 6_000, 6_000, 2_000]);
        assert_bit_identical(&read_parquet(path).unwrap(), &one);
        assert_bit_identical(&read_parquet_columns(path, &["only"]).unwrap(), &one);

        // The same values among many columns, in the file and projected out.
        let many = DataFrame::new(vec![
            Series::from("x1", (0..n as i64).collect::<Vec<_>>()),
            one.column("only").unwrap().clone(),
            Series::from("x2", (0..n).map(|i| i as f32 * 0.5).collect::<Vec<_>>()),
            Series::new(
                "x3",
                Arc::new(StringArray::from(nullable(n, 3, |i| format!("v{}", i % 5)))),
            ),
        ])
        .unwrap();
        let props = small_pages()
            .set_max_row_group_row_count(Some(6_000))
            .build();
        let file = file_with(&many, "many_columns", props);
        let path = file.path.to_str().unwrap();
        assert_bit_identical(&read_parquet(path).unwrap(), &many);
        assert_bit_identical(&read_parquet_columns(path, &["only"]).unwrap(), &one);
        let names = ["x3", "only", "x1"];
        let expected = many.select(names).unwrap();
        assert_bit_identical(&read_parquet_columns(path, &names).unwrap(), &expected);
    }

    #[test]
    fn parquet_columns_in_requested_order_other_than_the_file_order() {
        let (file, written) = file_of_row_groups("requested_order", &[7_000, 0, 7_000, 6_000, 0]);
        let path = file.path.to_str().unwrap();
        for names in [
            vec!["d", "s", "b", "a"],
            vec!["s", "d"],
            vec!["b", "a"],
            vec!["d", "a", "s"],
        ] {
            let got = read_parquet_columns(path, &names).unwrap();
            assert_eq!(got.column_names(), names);
            assert_eq!(got.shape(), (20_000, names.len()));
            assert_bit_identical(&got, &written.select(names.iter().copied()).unwrap());
        }
        // Names that fail before any data is read.
        let err = read_parquet_columns(path, &["d", "nope"]).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(ref n) if n == "nope"));
        let err = read_parquet_columns(path, &["d", "a", "d"]).unwrap_err();
        assert!(matches!(err, RusticFramesError::DuplicateColumnName(ref n) if n == "d"));
    }

    // Root columns of every nested kind next to flat ones, so that a root's
    // leaves shift the leaf index of every column after it: `st` is a
    // struct with three leaves (one of them a list), `li` a list of nullable
    // integers, `dict` a dictionary of strings.
    fn nested_batch(n: usize) -> arrow::array::RecordBatch {
        use arrow::array::builder::{Int64Builder, ListBuilder, StringDictionaryBuilder};
        use arrow::array::{ArrayRef, Int64Array, RecordBatch, StructArray};
        use arrow::buffer::NullBuffer;
        use arrow::datatypes::{DataType, Field, Int32Type};
        let list_of = |n: usize, modulus: usize, item_null: usize| -> ArrayRef {
            let mut builder = ListBuilder::new(Int64Builder::new());
            for i in 0..n {
                if i % 9 == 4 {
                    builder.append_null();
                    continue;
                }
                for j in 0..i % modulus {
                    if (i + j) % item_null == 0 {
                        builder.values().append_null();
                    } else {
                        builder.values().append_value((i * 10 + j) as i64);
                    }
                }
                builder.append(true);
            }
            Arc::new(builder.finish())
        };
        let x = Int32Array::from(nullable(n, 6, |i| i as i32 - 100));
        let y = StringArray::from(nullable(n, 7, |i| format!("y{}", i % 13)));
        let z = list_of(n, 3, 4);
        let fields = vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Utf8, true),
            Field::new("z", z.data_type().clone(), true),
        ];
        let valid = NullBuffer::from((0..n).map(|i| i % 11 != 10).collect::<Vec<_>>());
        let st = StructArray::new(
            fields.into(),
            vec![Arc::new(x), Arc::new(y), z],
            Some(valid),
        );
        let mut dict = StringDictionaryBuilder::<Int32Type>::new();
        for i in 0..n {
            if i % 8 == 3 {
                dict.append_null();
            } else {
                dict.append_value(format!("word{}", i % 6));
            }
        }
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "before",
                Arc::new(Int64Array::from_iter_values(0..n as i64)),
            ),
            ("st", Arc::new(st)),
            ("li", list_of(n, 4, 5)),
            ("dict", Arc::new(dict.finish())),
            (
                "after",
                Arc::new(StringArray::from(nullable(n, 3, |i| format!("a{i}")))),
            ),
        ];
        RecordBatch::try_from_iter_with_nullable(
            columns.into_iter().map(|(name, array)| (name, array, true)),
        )
        .unwrap()
    }

    fn write_batch(
        stem: &str,
        batch: &arrow::array::RecordBatch,
        rows_per_group: usize,
    ) -> TempFile {
        let file = TempFile::new(stem, "parquet");
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_group))
            .set_data_page_row_count_limit(1_500)
            .set_write_batch_size(500)
            .build();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&file.path).unwrap(),
            batch.schema(),
            Some(props),
        )
        .unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        file
    }

    // `df`'s column `name` is `expected`, type and values.
    #[track_caller]
    fn assert_column(df: &DataFrame, name: &str, expected: &arrow::array::ArrayRef) {
        let got = df.column(name).unwrap();
        assert_eq!(got.dtype(), expected.data_type(), "dtype of {name}");
        assert_eq!(got.len(), expected.len(), "length of {name}");
        assert_eq!(got.data().to_data(), expected.to_data(), "values of {name}");
    }

    #[test]
    fn parquet_whole_reads_of_nested_and_dictionary_columns() {
        for n in [1_000, 16_383, 16_384, 20_000] {
            let batch = nested_batch(n);
            let file = write_batch("nested", &batch, 7_000);
            let path = file.path.to_str().unwrap();
            let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
            // The leaves of the roots: before, st (x, y, z.item), li, dict, after.
            assert_eq!(
                reader
                    .metadata()
                    .file_metadata()
                    .schema_descr()
                    .num_columns(),
                7
            );
            assert_eq!(
                reader
                    .metadata()
                    .file_metadata()
                    .schema_descr()
                    .root_schema()
                    .get_fields()
                    .len(),
                5
            );

            let schema = batch.schema();
            let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            let whole = read_parquet(path).unwrap();
            assert_eq!(whole.column_names(), names);
            assert_eq!(whole.shape(), (n, 5));
            for name in &names {
                assert_column(&whole, name, batch.column_by_name(name).unwrap());
            }
            assert_eq!(
                whole.column("dict").unwrap().dtype(),
                &arrow::datatypes::DataType::Dictionary(
                    Box::new(arrow::datatypes::DataType::Int32),
                    Box::new(arrow::datatypes::DataType::Utf8)
                )
            );

            // One root at a time, and several in an order other than the file's.
            for name in &names {
                let one = read_parquet_columns(path, &[name]).unwrap();
                assert_eq!(one.column_names(), [*name]);
                assert_column(&one, name, batch.column_by_name(name).unwrap());
            }
            for asked in [
                vec!["after", "st", "before"],
                vec!["li", "dict"],
                vec!["dict", "st"],
                vec!["after", "dict", "li", "st", "before"],
                vec!["st", "after"],
            ] {
                let got = read_parquet_columns(path, &asked).unwrap();
                assert_eq!(got.column_names(), asked);
                for name in &asked {
                    assert_column(&got, name, batch.column_by_name(name).unwrap());
                }
            }
        }
    }

    // `k` flat columns of `n` i64s, the first `a` of them plain and the rest
    // gzip, so that a corrupt page header and a corrupt gzip checksum give
    // different errors.
    fn corruptible(n: usize, group_rows: usize) -> (TempFile, DataFrame) {
        let columns: Vec<Series> = (0..5)
            .map(|c| {
                let values = (0..n as i64).map(|i| i * (c + 1)).collect::<Vec<_>>();
                Series::from(format!("c{c}").as_str(), values)
            })
            .collect();
        let written = DataFrame::new(columns).unwrap();
        let mut props = small_pages().set_max_row_group_row_count(Some(group_rows));
        for c in [3, 4] {
            props = props.set_column_compression(
                format!("c{c}").as_str().into(),
                Compression::GZIP(Default::default()),
            );
        }
        let file = file_with(&written, "corrupt_whole", props.build());
        (file, written)
    }

    #[test]
    fn parquet_whole_reads_fail_with_the_first_corrupt_column_in_file_order() {
        const HEADER: &str =
            "arrow error: Parquet argument error: Parquet error: Unexpected struct field type 15";
        const CHECKSUM: &str = "arrow error: Parquet argument error: External: corrupt gzip stream does not have a matching checksum";
        // Both sides of the size from which the columns decode in parallel.
        for (n, group_rows) in [(16_383, 16_383), (16_384, 16_384), (20_000, 6_000)] {
            let (file, written) = corruptible(n, group_rows);
            let path = file.path.to_str().unwrap();
            let sound = std::fs::read(path).unwrap();
            let last_group = row_group_rows(path).len() - 1;
            // A page header of `c1` in the last row group, a page of `c3`
            // (gzip) and the end of a page of `c4` (gzip) in the first one.
            let (c1, _) = page_at(path, last_group, 1, 1);
            let (c3, c3_len) = page_at(path, 0, 3, 1);
            let (c4, c4_len) = page_at(path, 0, 4, 1);
            let header = |at: usize| at..at + 8;
            let checksum = |at: usize, len: usize| at + len - 8..at + len;
            let corrupt = |ranges: &[std::ops::Range<usize>]| {
                let mut bytes = sound.clone();
                for range in ranges {
                    bytes[range.clone()].fill(0xFF);
                }
                std::fs::write(path, bytes).unwrap();
            };
            #[track_caller]
            fn fails(result: Result<DataFrame, RusticFramesError>, message: &str) {
                let err = result.unwrap_err();
                assert!(matches!(err, RusticFramesError::Arrow(_)), "{err:?}");
                assert_eq!(err.to_string(), message);
            }

            // The last column alone.
            corrupt(&[checksum(c4, c4_len)]);
            fails(read_parquet(path), CHECKSUM);
            fails(read_parquet_columns(path, &["c4"]), CHECKSUM);
            fails(read_parquet_columns(path, &["c4", "c0"]), CHECKSUM);
            // The columns before it are fine.
            let names = ["c3", "c2", "c0"];
            let got = read_parquet_columns(path, &names).unwrap();
            assert_bit_identical(&got, &written.select(names).unwrap());

            // Two columns: the first in file order wins, whatever the order
            // asked, and although its bad page is in a later row group.
            corrupt(&[checksum(c4, c4_len), checksum(c3, c3_len)]);
            fails(read_parquet(path), CHECKSUM);
            corrupt(&[checksum(c4, c4_len), header(c1)]);
            fails(read_parquet(path), HEADER);
            fails(read_parquet_columns(path, &["c4", "c1"]), HEADER);
            fails(read_parquet_columns(path, &["c1", "c4", "c0"]), HEADER);
            fails(read_parquet_columns(path, &["c4", "c3", "c0"]), CHECKSUM);
            corrupt(&[header(c1), checksum(c3, c3_len), checksum(c4, c4_len)]);
            fails(read_parquet(path), HEADER);
            fails(read_parquet_columns(path, &["c4", "c3"]), CHECKSUM);
        }
    }
}
