//! Boolean-mask filtering for `DataFrame`.

use crate::utils::{indices_to_u32, take_rows};
use crate::{DataFrame, RusticFramesError, Series};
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

        let mut indices: Vec<usize> = Vec::with_capacity(mask_array.len());
        indices.extend(
            (0..mask_array.len()).filter(|&i| mask_array.is_valid(i) && mask_array.value(i)),
        );

        let index_array = indices_to_u32(&indices)?;
        let mut filtered_columns = Vec::with_capacity(self.columns.len());
        for series in &self.columns {
            let built = take_rows(series.data().as_ref(), &index_array)?;
            filtered_columns.push(series.with_data(built));
        }

        DataFrame::new(filtered_columns)
    }
}
