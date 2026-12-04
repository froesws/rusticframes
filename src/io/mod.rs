//! File I/O module — CSV and Parquet readers and writers for DataFrames.
pub mod csv;
pub mod parquet;

use crate::DataFrame;
use crate::Series;
use crate::error::RusticFramesError;
use arrow::array::{Array, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::{Field, Schema, SchemaRef};
use std::fs::File;
use std::sync::Arc;

/// Opens the file at `path` for reading, rejecting a zero-byte file with
/// `InvalidSchema("file is empty")` before any format parsing runs.
pub(crate) fn open_nonempty(path: &str) -> Result<File, RusticFramesError> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Err(RusticFramesError::InvalidSchema(
            "file is empty".to_string(),
        ));
    }
    Ok(file)
}

/// The decoded `batches` as one batch with `schema`: an empty batch for
/// none, the batch itself for one (no copy), concatenated otherwise.
pub(crate) fn single_batch(
    schema: &SchemaRef,
    mut batches: Vec<RecordBatch>,
) -> Result<RecordBatch, RusticFramesError> {
    match batches.len() {
        0 => Ok(RecordBatch::new_empty(schema.clone())),
        1 => Ok(batches.remove(0)),
        _ => concat_batches(schema, batches.iter())
            .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string())),
    }
}

/// Constructs an Arrow Schema from the column names and data types of a DataFrame.
///
/// Field nullability is derived from the data: columns containing nulls are
/// marked nullable, which lets the Parquet writer emit tighter files (no
/// definition levels when a column has no nulls).
pub(crate) fn build_schema(df: &DataFrame) -> Arc<Schema> {
    let fields: Vec<Field> = df
        .columns()
        .iter()
        .map(|s| Field::new(s.name(), s.dtype().clone(), s.data().null_count() != 0))
        .collect();
    Arc::new(Schema::new(fields))
}

/// Converts a decoded `RecordBatch` into a `DataFrame`, taking the column
/// names from the schema. Shared by the CSV and Parquet readers.
pub(crate) fn batch_to_dataframe(
    schema: &Arc<Schema>,
    batch: RecordBatch,
) -> Result<DataFrame, crate::error::RusticFramesError> {
    let columns: Vec<Series> = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| Series::new(field.name(), batch.column(i).clone()))
        .collect();
    DataFrame::new(columns)
}

/// Converts a DataFrame into an Arrow RecordBatch.
pub(crate) fn df_to_record_batch(
    df: &DataFrame,
) -> Result<RecordBatch, crate::error::RusticFramesError> {
    let schema = build_schema(df);
    let arrays: Vec<Arc<dyn arrow::array::Array>> =
        df.columns().iter().map(|s| s.data().clone()).collect();
    RecordBatch::try_new(schema, arrays)
        .map_err(|e| crate::error::RusticFramesError::SchemaMismatch(e.to_string()))
}

#[cfg(test)]
pub(crate) mod test_util {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Temporary file guard: creates a unique path under the system temp dir
    /// and removes the file on drop, even if the test panics.
    pub struct TempFile {
        pub path: PathBuf,
    }

    impl TempFile {
        pub fn new(stem: &str, ext: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rusticframes_{}_{}_{}.{}",
                stem,
                std::process::id(),
                n,
                ext
            ));
            TempFile { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}
