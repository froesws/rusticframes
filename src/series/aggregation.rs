//! Aggregation and statistical operations on `Series`.
//!
//! All functions ignore null values. Standard deviation and variance use
//! the **sample** formula (n-1 denominator).

use crate::error::RusticFramesError;
use crate::expected_array;
use crate::series::Series;
use arrow::array::Array;
use arrow::datatypes::DataType;

macro_rules! sum_int_body {
    ($slf:expr, $array_ty:ty) => {{
        let arr = $slf
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        // Fast path: no nulls, iterate contiguous values slice.
        // Uses i128 accumulator to prevent intermediate overflow when summing
        // many large i32/i64 values. The final cast to f64 may lose precision
        // for values above 2^53, but this matches the documented API contract
        // (returns f64).
        if arr.null_count() == 0 {
            let sum: i128 = arr.values().iter().map(|&v| v as i128).sum();
            Ok(sum as f64)
        } else {
            let mut sum: i128 = 0;
            for i in 0..arr.len() {
                if arr.is_valid(i) {
                    sum += arr.value(i) as i128;
                }
            }
            Ok(sum as f64)
        }
    }};
}

macro_rules! sum_f64_body {
    ($slf:expr, $array_ty:ty) => {{
        let arr = $slf
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        if arr.null_count() == 0 {
            let sum: f64 = arr.values().iter().map(|&v| v as f64).sum();
            Ok(sum)
        } else {
            let mut sum: f64 = 0.0;
            for i in 0..arr.len() {
                if arr.is_valid(i) {
                    sum += arr.value(i) as f64;
                }
            }
            Ok(sum)
        }
    }};
}

macro_rules! minmax_body {
    ($slf:expr, $array_ty:ty, $cmp:tt, $is_nan:expr) => {{
        let arr = $slf
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        // Compare in the native type (a per-element f64 cast would merge
        // distinct i64 values above 2^53) and skip NaN values, so the
        // result does not depend on row order. The `$cmp` token tree
        // receives `<` (min) or `>` (max) as a Rust operator.
        let mut best = None;
        if arr.null_count() == 0 {
            for &v in arr.values() {
                if $is_nan(v) {
                    continue;
                }
                best = Some(match best {
                    None => v,
                    Some(m) => {
                        if v $cmp m {
                            v
                        } else {
                            m
                        }
                    }
                });
            }
        } else {
            for i in 0..arr.len() {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    if $is_nan(v) {
                        continue;
                    }
                    best = Some(match best {
                        None => v,
                        Some(m) => {
                            if v $cmp m {
                                v
                            } else {
                                m
                            }
                        }
                    });
                }
            }
        }
        Ok(best.map(|b| b as f64))
    }};
}

impl Series {
    /// Sum of all non-null values. Returns `0.0` if all values are null.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    /// Always returns `f64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3, 4]);
    /// assert_eq!(s.sum().unwrap(), 10.0);
    ///
    /// let s2 = Series::from("y", vec![1i64, 2, 3]);
    /// assert_eq!(s2.sum().unwrap(), 6.0);
    /// ```
    pub fn sum(&self) -> Result<f64, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 => sum_int_body!(self, arrow::array::Int32Array),
            DataType::Int64 => sum_int_body!(self, arrow::array::Int64Array),
            DataType::Float32 => sum_f64_body!(self, arrow::array::Float32Array),
            DataType::Float64 => sum_f64_body!(self, arrow::array::Float64Array),
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "sum() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Arithmetic mean of all non-null values. Returns `f64::NAN` if the
    /// `Series` is empty or all values are null (mean of empty set is undefined).
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 6.0]);
    /// assert_eq!(s.mean().unwrap(), 4.0);
    /// ```
    pub fn mean(&self) -> Result<f64, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 | DataType::Int64 | DataType::Float32 | DataType::Float64 => {
                let sum = self.sum()?;
                let count = self.count_non_null();
                if count == 0 {
                    Ok(f64::NAN)
                } else {
                    Ok(sum / count as f64)
                }
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "mean() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Minimum non-null value. NaN values are ignored. Returns `None` if
    /// all values are null or the `Series` is empty.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, `Float64`, `Date32`,
    /// `Date64`, and `Timestamp(Millisecond)` columns.
    /// Always returns `Option<f64>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![3i32, 1, 4, 2]);
    /// assert_eq!(s.min().unwrap(), Some(1.0));
    /// ```
    pub fn min(&self) -> Result<Option<f64>, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 => minmax_body!(self, arrow::array::Int32Array, <, |_: i32| false),
            DataType::Int64 => minmax_body!(self, arrow::array::Int64Array, <, |_: i64| false),
            DataType::Float32 => {
                minmax_body!(self, arrow::array::Float32Array, <, |v: f32| v.is_nan())
            }
            DataType::Float64 => {
                minmax_body!(self, arrow::array::Float64Array, <, |v: f64| v.is_nan())
            }
            DataType::Date32 => minmax_body!(self, arrow::array::Date32Array, <, |_: i32| false),
            DataType::Date64 => minmax_body!(self, arrow::array::Date64Array, <, |_: i64| false),
            DataType::Timestamp(arrow::datatypes::TimeUnit::Millisecond, None) => {
                minmax_body!(self, arrow::array::TimestampMillisecondArray, <, |_: i64| false)
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "min() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Maximum non-null value. NaN values are ignored. Returns `None` if
    /// all values are null or the `Series` is empty.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, `Float64`, `Date32`,
    /// `Date64`, and `Timestamp(Millisecond)` columns.
    /// Always returns `Option<f64>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![3i32, 1, 4, 2]);
    /// assert_eq!(s.max().unwrap(), Some(4.0));
    /// ```
    pub fn max(&self) -> Result<Option<f64>, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 => minmax_body!(self, arrow::array::Int32Array, >, |_: i32| false),
            DataType::Int64 => minmax_body!(self, arrow::array::Int64Array, >, |_: i64| false),
            DataType::Float32 => {
                minmax_body!(self, arrow::array::Float32Array, >, |v: f32| v.is_nan())
            }
            DataType::Float64 => {
                minmax_body!(self, arrow::array::Float64Array, >, |v: f64| v.is_nan())
            }
            DataType::Date32 => minmax_body!(self, arrow::array::Date32Array, >, |_: i32| false),
            DataType::Date64 => minmax_body!(self, arrow::array::Date64Array, >, |_: i64| false),
            DataType::Timestamp(arrow::datatypes::TimeUnit::Millisecond, None) => {
                minmax_body!(self, arrow::array::TimestampMillisecondArray, >, |_: i64| false)
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "max() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Total number of elements (including nulls). Same as [`Series::len`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3]);
    /// assert_eq!(s.count(), 3);
    /// ```
    #[must_use]
    pub fn count(&self) -> usize {
        self.len()
    }

    /// Count of non-null elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    /// assert_eq!(s.count_non_null(), 2);
    /// ```
    #[must_use]
    pub fn count_non_null(&self) -> usize {
        self.len() - self.data.null_count()
    }

    /// Sample standard deviation (n-1 divisor). Returns `f64::NAN` if fewer
    /// than 2 non-null values.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    /// let stddev = s.std().unwrap();
    /// assert!(stddev > 0.0);
    /// ```
    pub fn std(&self) -> Result<f64, RusticFramesError> {
        let (variance, count) = self.variance_sum()?;
        if count < 2 {
            return Ok(f64::NAN);
        }
        Ok((variance / (count - 1) as f64).sqrt())
    }

    /// Sample variance (n-1 divisor). Returns `f64::NAN` if fewer than
    /// 2 non-null values.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 6.0]);
    /// assert!(s.var().unwrap() > 0.0);
    /// ```
    pub fn var(&self) -> Result<f64, RusticFramesError> {
        let (variance, count) = self.variance_sum()?;
        if count < 2 {
            return Ok(f64::NAN);
        }
        Ok(variance / (count - 1) as f64)
    }

    // Computes the sum of squared deviations from the mean for variance/std
    // using a single-pass Welford accumulation: count, mean, and M2 are
    // updated together, so the column is traversed only once (instead of
    // once for mean and again for squared deviations) and the running mean
    // improves numerical stability.
    fn variance_sum(&self) -> Result<(f64, usize), RusticFramesError> {
        if self.count_non_null() < 2 {
            return Ok((0.0, 0));
        }
        macro_rules! welford {
            ($array_ty:ty) => {{
                let arr = self
                    .as_primitive::<$array_ty>()
                    .ok_or_else(|| expected_array(stringify!($array_ty)))?;
                let mut count = 0usize;
                let mut mean = 0.0f64;
                let mut m2 = 0.0f64;
                for i in 0..arr.len() {
                    if arr.is_valid(i) {
                        let x = arr.value(i) as f64;
                        count += 1;
                        let delta = x - mean;
                        mean += delta / count as f64;
                        m2 += delta * (x - mean);
                    }
                }
                Ok((m2, count))
            }};
        }
        match self.dtype() {
            DataType::Int32 => welford!(arrow::array::Int32Array),
            DataType::Int64 => welford!(arrow::array::Int64Array),
            DataType::Float32 => welford!(arrow::array::Float32Array),
            DataType::Float64 => welford!(arrow::array::Float64Array),
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "std/var not supported for {:?}",
                self.dtype()
            ))),
        }
    }
}
