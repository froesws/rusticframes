//! Boolean-mask filtering for `DataFrame`.

use crate::{DataFrame, Expr, RusticFramesError, Series};
use arrow::array::Array;

impl DataFrame {
    /// Filters rows using a boolean mask `Series`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3, 4]);
    /// let mask = Series::from("mask", vec![true, false, true, false]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let filtered = df.filter_by_mask(&mask).unwrap();
    /// assert_eq!(filtered.shape(), (2, 1));
    /// ```
    pub fn filter_by_mask(&self, mask: &Series) -> Result<DataFrame, RusticFramesError> {
        if mask.len() != self.shape().0 {
            return Err(RusticFramesError::MismatchedColumnLengths);
        }

        let mask_array = mask
            .data()
            .as_any()
            .downcast_ref::<arrow::array::BooleanArray>()
            .ok_or_else(|| {
                RusticFramesError::TypeMismatch("Filter mask must be boolean".to_string())
            })?;

        // Arrow's filter kernel keeps the rows whose mask value is true (a
        // null counts as false); the predicate is prepared once and applied
        // to every column, in parallel with the `rayon` feature.
        let predicate = arrow::compute::FilterBuilder::new(mask_array)
            .optimize()
            .build();
        let columns = crate::utils::map_columns(self.columns(), mask_array.len(), |a| {
            Ok(predicate.filter(a)?)
        })?;
        DataFrame::new(columns)
    }

    /// Keeps the rows for which `predicate` is true.
    ///
    /// The predicate is evaluated against `self` and must give a boolean
    /// column, otherwise `TypeMismatch`. Rows where it is false or null are
    /// dropped, as in pandas. Columns keep their order, names and dtypes.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("qty", vec![10i32, 30, 50]),
    ///     Series::from("mode", vec!["MAIL", "AIR", "SHIP"]),
    /// ])
    /// .unwrap();
    /// let out = df.filter(col("qty").lt(lit(40)) & col("mode").neq(lit("AIR"))).unwrap();
    /// assert_eq!(out.shape(), (1, 2));
    /// assert_eq!(out.row(0).unwrap(), vec!["10", "MAIL"]);
    /// ```
    pub fn filter(&self, predicate: Expr) -> Result<DataFrame, RusticFramesError> {
        let mask = predicate.evaluate(self)?;
        if mask.dtype() != &arrow::datatypes::DataType::Boolean {
            return Err(RusticFramesError::TypeMismatch(format!(
                "Filter predicate must be boolean, got {}",
                mask.dtype()
            )));
        }
        self.filter_by_mask(&mask)
    }
}

#[cfg(test)]
mod tests;
