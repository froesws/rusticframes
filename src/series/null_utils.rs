//! Null handling, value access, and type-checking utilities for `Series`.

use crate::error::RusticFramesError;
use crate::series::Series;
use arrow::array::Array;
use arrow::datatypes::DataType;
use std::sync::Arc;

impl Series {
    /// Returns a boolean `Series` indicating which elements are null.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3]);
    /// let nulls = s.is_null().unwrap();
    /// assert_eq!(nulls.len(), 3);
    /// ```
    pub fn is_null(&self) -> Result<Series, RusticFramesError> {
        self.null_mask(false)
    }

    /// Returns a boolean `Series` indicating which elements are **not** null.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    /// let not_null = s.is_not_null().unwrap();
    /// assert_eq!(not_null.len(), 3);
    /// ```
    pub fn is_not_null(&self) -> Result<Series, RusticFramesError> {
        self.null_mask(true)
    }

    /// Fills null values with the corresponding value from another `Series`.
    ///
    /// Both `Series` must have the same length and data type.
    /// Supports `Int32`, `Float64`, `Date32`, `Date64`, and `Timestamp(Millisecond)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let a = Series::from("a", vec![Some(1i32), None, Some(3)]);
    /// let b = Series::from("b", vec![10i32, 20, 30]);
    /// let filled = a.fill_null(&b).unwrap();
    /// assert_eq!(filled.len(), 3);
    /// ```
    pub fn fill_null(&self, fill_value: &Series) -> Result<Series, RusticFramesError> {
        if self.len() != fill_value.len() {
            return Err(RusticFramesError::MismatchedColumnLengths);
        }

        if self.dtype() != fill_value.dtype() {
            return Err(RusticFramesError::TypeMismatch(format!(
                "Cannot fill {:?} with {:?}",
                self.dtype(),
                fill_value.dtype()
            )));
        }

        // COALESCE semantics via the zip kernel: where self is null, take the
        // fill value; otherwise keep the original value.
        let mask = arrow::compute::is_null(self.data.as_ref())?;
        let filled = arrow::compute::kernels::zip::zip(&mask, &fill_value.data, &self.data)?;
        Ok(self.derived(format!("{}_filled", self.name()), filled))
    }

    /// Removes all null values, returning a shorter `Series`.
    ///
    /// Supports `Int32`, `Float64`, `Utf8`, `Date32`, `Date64`,
    /// and `Timestamp(Millisecond)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    /// let cleaned = s.drop_null().unwrap();
    /// assert_eq!(cleaned.len(), 2);
    /// ```
    pub fn drop_null(&self) -> Result<Series, RusticFramesError> {
        let mask = arrow::compute::is_not_null(self.data.as_ref())?;
        let filtered = arrow::compute::filter(self.data.as_ref(), &mask)?;
        Ok(self.derived(format!("{}_no_null", self.name()), filtered))
    }

    /// Returns the value at `index` as a `String`.
    ///
    /// Values are returned unquoted; nulls are rendered as `"null"`.
    /// Returns [`RusticFramesError::IndexOutOfBounds`] if `index` is out of range.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![10i32]);
    /// assert_eq!(s.value_at(0).unwrap(), "10");
    /// ```
    pub fn value_at(&self, index: usize) -> Result<String, RusticFramesError> {
        if index >= self.len() {
            return Err(RusticFramesError::IndexOutOfBounds(index));
        }
        Ok(self.value_to_string(index))
    }

    /// Returns a zero-copy slice of the `Series` from `offset` with the given `length`.
    ///
    /// The underlying Arrow array's `slice()` method is O(1) — it creates a new
    /// `ArrayRef` that shares the same memory buffer but adjusts the offset and
    /// length. No data is copied.
    ///
    /// Returns [`RusticFramesError::IndexOutOfBounds`] if the slice exceeds the `Series` length.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3, 4, 5]);
    /// let slice = s.slice(1, 3).unwrap();
    /// assert_eq!(slice.len(), 3);
    /// ```
    pub fn slice(&self, offset: usize, length: usize) -> Result<Series, RusticFramesError> {
        if offset
            .checked_add(length)
            .is_none_or(|end| end > self.len())
        {
            return Err(RusticFramesError::IndexOutOfBounds(
                offset.saturating_add(length),
            ));
        }
        let sliced = self.data.slice(offset, length);
        Ok(self.derived(format!("{}_slice", self.name()), sliced))
    }

    /// Returns `true` if the `Series` holds numeric data (integer or float).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32]);
    /// assert!(s.is_numeric());
    /// ```
    pub fn is_numeric(&self) -> bool {
        matches!(
            self.dtype(),
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float32
                | DataType::Float64
        )
    }

    /// Returns `true` if the `Series` holds string data.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec!["hello"]);
    /// assert!(s.is_string());
    /// ```
    pub fn is_string(&self) -> bool {
        matches!(self.dtype(), DataType::Utf8)
    }

    /// Returns `true` if the `Series` holds boolean data.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![true, false]);
    /// assert!(s.is_boolean());
    /// ```
    pub fn is_boolean(&self) -> bool {
        matches!(self.dtype(), DataType::Boolean)
    }

    // Builds a boolean Series marking null (or non-null when `invert` is true) positions.
    // Each element is `true` if the original value is null (invert=false) or
    // not-null (invert=true). The resulting Series is named with `_is_null` or
    // `_is_not_null` suffix for clarity in downstream filtering.
    fn null_mask(&self, invert: bool) -> Result<Series, RusticFramesError> {
        let suffix = if invert { "_is_not_null" } else { "_is_null" };
        let mask = if invert {
            arrow::compute::is_not_null(self.data.as_ref())?
        } else {
            arrow::compute::is_null(self.data.as_ref())?
        };
        Ok(Series::new(
            format!("{}{}", self.name(), suffix),
            Arc::new(mask),
        ))
    }
}
