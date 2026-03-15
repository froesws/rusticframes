//! Parquet I/O for `DataFrame`.
//!
//! Reads Parquet files with all row groups loaded in memory.
//! Writes DataFrames using Snappy-compressed Parquet files.
use crate::DataFrame;
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch};
use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use std::fs::File;
use std::io::BufWriter;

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
    let file = File::open(path)?;

    if file.metadata()?.len() == 0 {
        return Err(RusticFramesError::InvalidSchema(
            "file is empty".to_string(),
        ));
    }

    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string()))?;

    let schema = builder.schema().clone();
    // Batch size equal to the total row count yields a single batch,
    // skipping the full data copy in concat_batches.
    let total_rows = builder.metadata().file_metadata().num_rows() as usize;
    let reader = builder.with_batch_size(total_rows.max(1)).build()?;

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
}
