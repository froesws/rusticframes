//! CSV I/O for `DataFrame`.
//!
//! Reads CSV files with automatic type inference and header-based column naming.
//! Writes DataFrames with a header row using the Arrow CSV writer.
use crate::DataFrame;
use crate::error::RusticFramesError;
use crate::io::{batch_to_dataframe, df_to_record_batch, open_nonempty, single_batch};
use arrow::array::RecordBatch;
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
    let mut file = open_nonempty(path)?;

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

    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>()?;
    batch_to_dataframe(&schema, single_batch(&schema, batches)?)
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
mod tests;
