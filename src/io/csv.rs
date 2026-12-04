//! CSV I/O for `DataFrame`.
//!
//! Reads CSV files with automatic type inference and header-based column naming.
//! Writes DataFrames with a header row using the Arrow CSV writer.
use crate::DataFrame;
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch};
use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use arrow::csv::ReaderBuilder;
use std::fs::File;
use std::io::Seek;
use std::sync::Arc;

/// Reads a CSV file with automatic type inference.
///
/// The first row is treated as a header containing column names.
/// Arrow types are inferred from the data. All columns are loaded into memory.
///
/// Supports `Int32`, `Int64`, `Float32`, `Float64`, `Utf8`, and `Boolean` columns.
///
/// # Examples
///
/// ```no_run
/// use rusticframes::read_csv;
///
/// let df = read_csv("data.csv").unwrap();
/// println!("{}", df.shape().0);
/// ```
pub fn read_csv(path: &str) -> Result<DataFrame, RusticFramesError> {
    let mut file = File::open(path)?;

    if file.metadata()?.len() == 0 {
        return Err(RusticFramesError::InvalidSchema(
            "file is empty".to_string(),
        ));
    }

    let (schema, records) = arrow::csv::reader::Format::default()
        .with_header(true)
        .infer_schema(&mut file, None)
        .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string()))?;

    let schema = Arc::new(schema);
    // Reuse the open handle instead of reopening the file: inference already
    // read it to the end, so seek back to the start (also avoids a TOCTOU
    // window where the file could change between inference and reading).
    file.seek(std::io::SeekFrom::Start(0))?;
    // A batch size equal to the total record count yields a single batch,
    // skipping an intermediate Vec of batches and the full data copy in
    // concat_batches.
    let reader = ReaderBuilder::new(schema.clone())
        .with_header(true)
        .with_batch_size(records.max(1))
        .build(file)?;

    let mut batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>()?;

    let batch = if batches.is_empty() {
        RecordBatch::new_empty(schema.clone())
    } else if batches.len() == 1 {
        batches.remove(0)
    } else {
        concat_batches(&schema, batches.iter())
            .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string()))?
    };

    batch_to_dataframe(&schema, batch)
}

/// Writes a `DataFrame` to a CSV file with a header row.
///
/// Uses the Arrow CSV writer for efficient vectorized output.
///
/// # Examples
///
/// ```no_run
/// use rusticframes::{DataFrame, Series, write_csv};
///
/// let df = DataFrame::new(vec![
///     Series::from("x", vec![1i32, 2]),
/// ]).unwrap();
/// write_csv(&df, "output.csv").unwrap();
/// ```
pub fn write_csv(df: &DataFrame, path: &str) -> Result<(), RusticFramesError> {
    let batch = df_to_record_batch(df)?;
    let file = File::create(path)?;

    let mut writer = arrow::csv::WriterBuilder::new()
        .with_header(true)
        .build(file);

    writer.write(&batch)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::test_util::TempFile;
    use crate::{DataFrame, RusticFramesError, Series};

    #[test]
    fn csv_roundtrip_all_types_with_nulls() {
        let df = DataFrame::new(vec![
            Series::from("int", vec![1i32, 2, 3]),
            Series::from("float", vec![1.5f64, 2.5, 3.5]),
            Series::from("text", vec![Some("a"), None, Some("c")]),
            Series::from("flag", vec![true, false, true]),
        ])
        .unwrap();
        let file = TempFile::new("roundtrip", "csv");
        write_csv(&df, file.path.to_str().unwrap()).unwrap();

        let back = read_csv(file.path.to_str().unwrap()).unwrap();
        assert_eq!(back.shape(), (3, 4));
        assert_eq!(back.column_names(), vec!["int", "float", "text", "flag"]);
        assert_eq!(back.row(0).unwrap(), vec!["1", "1.5", "a", "true"]);
        assert_eq!(back.row(1).unwrap(), vec!["2", "2.5", "null", "false"]);
        assert_eq!(back.row(2).unwrap(), vec!["3", "3.5", "c", "true"]);
        // Arrow infers integers as Int64 and floats as Float64.
        assert_eq!(
            back.select("int").unwrap().dtype(),
            &arrow::datatypes::DataType::Int64
        );
        assert_eq!(
            back.select("float").unwrap().dtype(),
            &arrow::datatypes::DataType::Float64
        );
        assert_eq!(
            back.select("flag").unwrap().dtype(),
            &arrow::datatypes::DataType::Boolean
        );
    }

    #[test]
    fn csv_empty_dataframe_roundtrip() {
        let df = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
        let file = TempFile::new("empty", "csv");
        write_csv(&df, file.path.to_str().unwrap()).unwrap();

        let back = read_csv(file.path.to_str().unwrap()).unwrap();
        assert_eq!(back.shape().0, 0);
        assert_eq!(back.column_names(), vec!["a"]);
    }

    #[test]
    fn csv_missing_file_errors() {
        let err = read_csv("/nonexistent/definitely_missing_rusticframes.csv").unwrap_err();
        assert!(matches!(err, RusticFramesError::IoError(_)));
    }

    #[test]
    fn csv_empty_file_errors() {
        // A zero-byte file is not a schema mismatch; it should be rejected
        // with a clear message before type inference runs.
        let file = TempFile::new("empty_file", "csv");
        std::fs::write(&file.path, b"").unwrap();
        let err = read_csv(file.path.to_str().unwrap()).unwrap_err();
        assert!(matches!(err, RusticFramesError::InvalidSchema(_)));
    }

    #[test]
    fn csv_empty_file_error_message() {
        let file = TempFile::new("empty_file_message", "csv");
        std::fs::write(&file.path, b"").unwrap();
        let err = read_csv(file.path.to_str().unwrap()).unwrap_err();
        assert!(matches!(err, RusticFramesError::InvalidSchema(m) if m == "file is empty"));
    }
}
