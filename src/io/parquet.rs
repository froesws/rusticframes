//! Parquet I/O for `DataFrame`.
//!
//! Reads Parquet files with all row groups loaded in memory.
//! Writes DataFrames using Snappy-compressed Parquet files.
use crate::DataFrame;
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch, open_nonempty, single_batch};
use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs::File;
use std::io::BufWriter;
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
    read_whole(open(path)?)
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
    let builder = open(path)?;
    check_unchanged(path, expected, builder.schema())?;
    match projection {
        None => read_whole(builder),
        Some(columns) => {
            let indices = indices_of(builder.schema(), columns)?;
            read_projected(builder, &indices)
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

type Builder = ParquetRecordBatchReaderBuilder<File>;

// Opens `path` as a Parquet reader builder, rejecting empty files.
fn open(path: &str) -> Result<Builder, RusticFramesError> {
    Builder::try_new(open_nonempty(path)?)
        .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string()))
}

// Every column of the file, as `read_parquet` gives it.
fn read_whole(builder: Builder) -> Result<DataFrame, RusticFramesError> {
    let schema = builder.schema().clone();
    let batch = read_all(builder, &schema)?;
    batch_to_dataframe(&schema, batch)
}

// The columns of the file at `indices` (in file order, no repeats), as
// `read_parquet` gives them. Only those columns are decoded.
fn read_projected(builder: Builder, indices: &[usize]) -> Result<DataFrame, RusticFramesError> {
    // `builder.schema()` keeps describing the whole file, so the projected
    // schema is derived here.
    let schema = SchemaRef::new(builder.schema().project(indices)?);
    let mask = ProjectionMask::roots(builder.parquet_schema(), indices.iter().copied());
    let batch = read_all(builder.with_projection(mask), &schema)?;
    batch_to_dataframe(&schema, batch)
}

// Reads every row the builder selects into a single batch with `schema`.
fn read_all(builder: Builder, schema: &SchemaRef) -> Result<RecordBatch, RusticFramesError> {
    // Batch size equal to the total row count yields a single batch,
    // skipping the full data copy in concat_batches.
    let total_rows = builder.metadata().file_metadata().num_rows() as usize;
    let reader = builder.with_batch_size(total_rows.max(1)).build()?;
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>()?;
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
    let builder = open(path)?;
    if columns.is_empty() {
        return DataFrame::new(Vec::new());
    }
    // Resolve names to top-level column indices, rejecting unknown and
    // repeated names before any data is read.
    let mut indices = Vec::with_capacity(columns.len());
    for &name in columns {
        let i = index_of(builder.schema(), name)?;
        if indices.contains(&i) {
            return Err(RusticFramesError::DuplicateColumnName(name.to_string()));
        }
        indices.push(i);
    }
    // The columns come back in file order, then are put in the asked one.
    indices.sort_unstable();
    let by_name = read_projected(builder, &indices)?;
    let series = columns
        .iter()
        .map(|name| by_name.select(name).cloned())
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
    use crate::{DataFrame, RusticFramesError, Series};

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
                all.select(name).unwrap().data(),
                full.select(name).unwrap().data(),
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
            back.select("id").unwrap().data(),
            df.select("id").unwrap().data()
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
}
