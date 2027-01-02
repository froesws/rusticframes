//! Parquet I/O for `DataFrame`.
//!
//! Reads Parquet files with all row groups loaded in memory.
//! Writes DataFrames using Snappy-compressed Parquet files.
use crate::DataFrame;
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch, single_batch};
use arrow::array::RecordBatch;
#[cfg(test)]
use arrow::datatypes::DataType;
use arrow::datatypes::{Schema, SchemaRef};
use std::fs::File;
use std::io::BufWriter;
use std::sync::Arc;

mod file;
mod scan;
#[cfg(feature = "rayon")]
use file::PAR_MIN_ROWS;
use file::{ParquetFile, open};
#[cfg(feature = "rayon")]
use scan::chunks_of;
pub(crate) use scan::{ScanChunks, scan_chunks};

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
