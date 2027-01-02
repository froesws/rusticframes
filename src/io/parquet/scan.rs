//! Chunked scans: a file cut into runs of row groups, decoded one chunk at
//! a time (whole reads take the file as one chunk).

use super::file::{Builder, ParquetFile};
use super::open_scan;
use crate::error::RusticFramesError;
use crate::utils::par_map;
use crate::{DataFrame, Series};
use arrow::array::{Array, BooleanArray};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::basic::{ConvertedType, Encoding};
use std::sync::Arc;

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
pub(super) fn chunks_of(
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
        let parallel = cfg!(any(unix, windows));
        par_map(columns.to_vec(), parallel, decode)
            .into_iter()
            .collect()
    }
}
