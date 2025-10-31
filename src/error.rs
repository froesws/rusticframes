//! Central error type and conversions for the rusticframes crate.
//!
//! All fallible operations return `Result<_, RusticFramesError>`. The enum uses
//! `#[non_exhaustive]` so external crates must include a wildcard arm when
//! matching — new variants can be added without a semver break. The `From`
//! impls bridge Arrow, Parquet, and I/O errors into `RusticFramesError` so that
//! the `?` operator works seamlessly with those libraries.

use std::io;

/// Central error type for all RusticFrames operations.
///
/// Every fallible operation in the crate returns `Result<_, RusticFramesError>`.
/// Implements `Display`, `Debug`, `std::error::Error`, and `From` conversions
/// for `ArrowError`, `ParquetError`, and `io::Error`.
///
/// # Examples
///
/// ```
/// use rusticframes::RusticFramesError;
///
/// let err = RusticFramesError::ColumnNotFound("missing_col".into());
/// assert!(format!("{}", err).contains("missing_col"));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RusticFramesError {
    /// Columns in a `DataFrame` have different row counts.
    #[error("all columns in a DataFrame must have the same length")]
    MismatchedColumnLengths,
    /// Two or more columns share the same name.
    #[error("duplicate column name found: {0}")]
    DuplicateColumnName(String),
    /// Referenced column does not exist in the `DataFrame`.
    #[error("column not found: {0}")]
    ColumnNotFound(String),
    /// The requested operation is not implemented for this data type or context.
    #[error("operation not supported: {0}")]
    OperationNotSupported(String),
    /// A filesystem or I/O error occurred.
    #[error("I/O error: {0}")]
    IoError(#[source] io::Error),
    /// An Arrow kernel or compute error.
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    /// A Parquet encode or decode error.
    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    /// Arrow schema does not match expectations.
    #[error("schema mismatch: {0}")]
    SchemaMismatch(String),
    /// Integer arithmetic overflow (e.g. `i32::MAX + 1`).
    #[error("arithmetic overflow: {0}")]
    ArithmeticOverflow(String),
    /// A function received a Series whose Arrow data type is incompatible.
    #[error("type mismatch: {0}")]
    TypeMismatch(String),
    /// The provided schema is invalid.
    #[error("invalid schema: {0}")]
    InvalidSchema(String),
    /// Attempted division or modulo by zero.
    #[error("division by zero")]
    DivisionByZero,
    /// A row or column index is out of range.
    #[error("index out of bounds: {0}")]
    IndexOutOfBounds(usize),
}

impl From<io::Error> for RusticFramesError {
    fn from(err: io::Error) -> Self {
        RusticFramesError::IoError(err)
    }
}
