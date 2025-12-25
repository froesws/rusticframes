//! File I/O module — CSV and Parquet readers and writers for DataFrames.
pub mod csv;
pub mod parquet;

use crate::DataFrame;
use crate::Series;
use arrow::array::{Array, RecordBatch};
use arrow::datatypes::{Field, Schema};
use std::sync::Arc;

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
