//! Combinators for boolean masks.
//!
//! Masks produced by comparisons can be combined with [`Series::and`],
//! [`Series::or`] and [`Series::not`] to build a single filter, instead of
//! applying one `filter_by_mask` per condition. Nulls follow three-valued
//! (Kleene) logic, as in SQL, Arrow and pandas' nullable `boolean` dtype:
//! `false AND null = false`, `true OR null = true`, otherwise a null operand
//! gives null. [`crate::DataFrame::filter_by_mask`] drops rows whose mask
//! is null.

use crate::error::RusticFramesError;
use crate::series::Series;
use arrow::array::BooleanArray;
use arrow::compute::kernels::boolean;
use std::sync::Arc;

// The series as a boolean array, or a `TypeMismatch` naming the operation.
fn as_mask<'a>(s: &'a Series, op: &str) -> Result<&'a BooleanArray, RusticFramesError> {
    s.as_primitive::<BooleanArray>().ok_or_else(|| {
        RusticFramesError::TypeMismatch(format!(
            "{op} needs boolean masks, but '{}' is {:?}",
            s.name(),
            s.dtype()
        ))
    })
}

// Validates both operands, then applies an Arrow Kleene kernel.
fn binary(
    a: &Series,
    b: &Series,
    symbol: &str,
    kernel: fn(&BooleanArray, &BooleanArray) -> Result<BooleanArray, arrow::error::ArrowError>,
) -> Result<Series, RusticFramesError> {
    let (x, y) = (as_mask(a, symbol)?, as_mask(b, symbol)?);
    if x.len() != y.len() {
        return Err(RusticFramesError::MismatchedColumnLengths);
    }
    Ok(Series::new(
        format!("{} {symbol} {}", a.name(), b.name()),
        Arc::new(kernel(x, y)?),
    ))
}

impl Series {
    /// Element-wise logical AND of two boolean masks of the same length.
    ///
    /// Returns [`RusticFramesError::TypeMismatch`] if either operand is not
    /// boolean, and [`RusticFramesError::MismatchedColumnLengths`] if the
    /// lengths differ.
    pub fn and(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary(self, other, "&", boolean::and_kleene)
    }

    /// Element-wise logical OR of two boolean masks of the same length.
    ///
    /// Same errors as [`Series::and`].
    pub fn or(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary(self, other, "|", boolean::or_kleene)
    }

    /// Element-wise logical NOT of a boolean mask; nulls stay null.
    ///
    /// Returns [`RusticFramesError::TypeMismatch`] if the series is not
    /// boolean.
    pub fn not(&self) -> Result<Series, RusticFramesError> {
        let x = as_mask(self, "!")?;
        Ok(Series::new(
            format!("!{}", self.name()),
            Arc::new(boolean::not(x)?),
        ))
    }
}

#[cfg(test)]
mod tests;
