//! # Aggregation and statistical operations on `Series`.
//!
//! All functions ignore null values, and `sum`, `mean`, `std` and `var` also
//! skip NaN, like pandas' default `skipna=True` ([`AggOptions`] lets NaN
//! propagate instead, as in Arrow). Standard deviation and variance use
//! the **sample** formula (n-1 denominator), computed in two passes (mean,
//! then squared deviations) like pandas.
//!
//! The work is done by the vectorized kernels in `crate::kernels`, which
//! pick SSE2, SSE4.2, AVX2 or AVX-512 at runtime (`simd` feature) and split
//! long columns across threads (`rayon` feature). Results are identical,
//! bit for bit, whichever path runs.

use crate::error::RusticFramesError;
use crate::kernels::agg;
use crate::kernels::simd_level;
use crate::scalar::ScalarValue;
use crate::series::Series;
use arrow::array::{Array, PrimitiveArray};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Date64Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};

/// Options for [`Series::sum_with`], [`Series::mean_with`],
/// [`Series::std_with`], [`Series::var_with`],
/// [`GroupedDataFrame::sum_with`](crate::dataframe::groupby::GroupedDataFrame::sum_with)
/// and
/// [`GroupedDataFrame::mean_with`](crate::dataframe::groupby::GroupedDataFrame::mean_with).
///
/// The default is pandas' behaviour: NaN values in float columns are
/// skipped like nulls.
///
/// Build it with [`AggOptions::new`] (or `default()`) and one method per
/// field; the methods are `const`, so options can be constants.
///
/// # Examples
///
/// ```
/// use rusticframes::{AggOptions, Series};
///
/// const ARROW: AggOptions = AggOptions::new().skipna(false);
/// assert!(!ARROW.skipna);
/// assert_eq!(AggOptions::new(), AggOptions::default());
///
/// let s = Series::from("x", vec![1.0, f64::NAN, 2.0]);
/// assert_eq!(s.mean().unwrap(), 1.5);
/// assert!(s.mean_with(ARROW).unwrap().is_nan());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct AggOptions {
    /// Skip NaN values in float columns, as if they were null (the default,
    /// as in pandas' `skipna=True`): they add nothing to a sum and do not
    /// count for a mean, a standard deviation or a variance, so a column
    /// (or group) holding only NaN and nulls sums to `0.0` and has a NaN
    /// mean. When `false`, NaN is a value that propagates, as in Arrow: a
    /// sum, mean, standard deviation or variance with any valid NaN is NaN.
    /// Nulls are skipped either way.
    pub skipna: bool,
}

impl Default for AggOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl AggOptions {
    /// The default options (pandas' behaviour); the same as
    /// [`AggOptions::default`].
    #[must_use]
    pub const fn new() -> Self {
        AggOptions { skipna: true }
    }

    /// Sets [`AggOptions::skipna`]: skip NaN values (`true`, the default)
    /// or let them propagate (`false`, Arrow's behaviour).
    #[must_use]
    pub const fn skipna(mut self, skipna: bool) -> Self {
        self.skipna = skipna;
        self
    }
}

impl Series {
    /// Sum of all non-null values, exact and typed.
    ///
    /// Signed integer columns (`Int8` to `Int64`) give
    /// [`ScalarValue::Int64`] and unsigned ones (`UInt8` to `UInt64`) give
    /// [`ScalarValue::UInt64`], like pandas (numpy promotes small integers
    /// to the platform integer). The total is exact: it is accumulated in
    /// 128 bits, so no intermediate value wraps and nothing is rounded.
    /// `Float32` gives [`ScalarValue::Float32`] (accumulated in `f64`,
    /// rounded to `f32` once at the end) and `Float64` gives
    /// [`ScalarValue::Float64`].
    ///
    /// NaN values in float columns are skipped like nulls, as in pandas, so
    /// an empty column, or one with only nulls and NaN, sums to zero of the
    /// result type (pandas `min_count=0`). A float sum starts from `+0.0`,
    /// so a column of `-0.0` values sums to `+0.0`, as in pandas. Use
    /// [`Series::sum_with`] to let NaN propagate instead.
    ///
    /// # Errors
    ///
    /// A total outside the range of `i64` (or `u64`) returns
    /// [`RusticFramesError::ArithmeticOverflow`], as `Series` arithmetic
    /// does. pandas silently wraps such a sum. Any other dtype returns
    /// [`RusticFramesError::OperationNotSupported`]. Use [`Series::mean`]
    /// when only an `f64` is needed: it never overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3, 4]);
    /// assert_eq!(s.sum().unwrap(), ScalarValue::Int64(10));
    ///
    /// let s2 = Series::from("y", vec![200u8, 100]);
    /// assert_eq!(s2.sum().unwrap(), ScalarValue::UInt64(300));
    ///
    /// let s3 = Series::from("z", vec![1.5f64, 2.0]);
    /// assert_eq!(s3.sum().unwrap(), ScalarValue::Float64(3.5));
    ///
    /// // Exact above 2^53, where an f64 sum would round.
    /// let big = Series::from("b", vec![1i64 << 53, 1, 1]);
    /// assert_eq!(big.sum().unwrap(), ScalarValue::Int64((1 << 53) + 2));
    ///
    /// // pandas wraps an overflowing sum; this errors.
    /// let over = Series::from("o", vec![i64::MAX, 1]);
    /// assert!(over.sum().is_err());
    /// ```
    pub fn sum(&self) -> Result<ScalarValue, RusticFramesError> {
        self.sum_with(AggOptions::new())
    }

    /// Like [`Series::sum`], with [`AggOptions`].
    ///
    /// `sum()` is `sum_with(AggOptions::default())`. With `skipna: false`
    /// NaN propagates, as in Arrow: a float column holding a NaN (outside
    /// the nulls) sums to NaN. Integer columns have no NaN, so the option
    /// changes nothing for them.
    ///
    /// # Errors
    ///
    /// As [`Series::sum`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![1.5f64, f64::NAN, 2.0]);
    /// assert_eq!(s.sum().unwrap(), ScalarValue::Float64(3.5));
    /// let arrow = s.sum_with(AggOptions::new().skipna(false)).unwrap();
    /// assert!(matches!(arrow, ScalarValue::Float64(v) if v.is_nan()));
    /// ```
    pub fn sum_with(&self, options: AggOptions) -> Result<ScalarValue, RusticFramesError> {
        let level = simd_level();
        macro_rules! signed {
            ($t:ty) => {
                i64::try_from(agg::sum_int(level, self.primitive::<$t>()?))
                    .map(ScalarValue::Int64)
                    .map_err(|_| self.sum_overflow("i64"))
            };
        }
        macro_rules! unsigned {
            ($t:ty) => {
                u64::try_from(agg::sum_int(level, self.primitive::<$t>()?))
                    .map(ScalarValue::UInt64)
                    .map_err(|_| self.sum_overflow("u64"))
            };
        }
        match self.dtype() {
            DataType::Int8 => signed!(Int8Type),
            DataType::Int16 => signed!(Int16Type),
            DataType::Int32 => signed!(Int32Type),
            DataType::Int64 => signed!(Int64Type),
            DataType::UInt8 => unsigned!(UInt8Type),
            DataType::UInt16 => unsigned!(UInt16Type),
            DataType::UInt32 => unsigned!(UInt32Type),
            DataType::UInt64 => unsigned!(UInt64Type),
            // Accumulated in f64; a Float32 total is rounded to f32 once.
            DataType::Float32 => Ok(ScalarValue::Float32(
                self.float_sum(options.skipna)?.0 as f32,
            )),
            DataType::Float64 => Ok(ScalarValue::Float64(self.float_sum(options.skipna)?.0)),
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "sum() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    // The `f64` sum of a float column and the number of valid NaN values it
    // skipped (with `skipna`; none are skipped otherwise, and NaN
    // propagates). Errors for any other dtype.
    fn float_sum(&self, skipna: bool) -> Result<(f64, usize), RusticFramesError> {
        let level = simd_level();
        match (self.dtype(), skipna) {
            (DataType::Float32, true) => Ok(agg::sum_float_skipnan(
                level,
                self.primitive::<Float32Type>()?,
            )),
            (DataType::Float64, true) => Ok(agg::sum_float_skipnan(
                level,
                self.primitive::<Float64Type>()?,
            )),
            (DataType::Float32, false) => {
                Ok((agg::sum_float(level, self.primitive::<Float32Type>()?), 0))
            }
            (DataType::Float64, false) => {
                Ok((agg::sum_float(level, self.primitive::<Float64Type>()?), 0))
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "sum() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    // The error for an integer total outside the result type.
    fn sum_overflow(&self, result: &str) -> RusticFramesError {
        RusticFramesError::ArithmeticOverflow(format!(
            "sum of column '{}' ({:?}) does not fit in {}",
            self.name(),
            self.dtype(),
            result
        ))
    }

    // The sum as an `f64`: the exact integer total rounded once, or the
    // float accumulator. Used by `mean`, `std` and `var`.
    fn sum_f64(&self) -> Result<f64, RusticFramesError> {
        let level = simd_level();
        match self.dtype() {
            DataType::Int8 => Ok(agg::sum_int(level, self.primitive::<Int8Type>()?) as f64),
            DataType::Int16 => Ok(agg::sum_int(level, self.primitive::<Int16Type>()?) as f64),
            DataType::Int32 => Ok(agg::sum_int(level, self.primitive::<Int32Type>()?) as f64),
            DataType::Int64 => Ok(agg::sum_int(level, self.primitive::<Int64Type>()?) as f64),
            DataType::UInt8 => Ok(agg::sum_int(level, self.primitive::<UInt8Type>()?) as f64),
            DataType::UInt16 => Ok(agg::sum_int(level, self.primitive::<UInt16Type>()?) as f64),
            DataType::UInt32 => Ok(agg::sum_int(level, self.primitive::<UInt32Type>()?) as f64),
            DataType::UInt64 => Ok(agg::sum_int(level, self.primitive::<UInt64Type>()?) as f64),
            DataType::Float32 => Ok(agg::sum_float(level, self.primitive::<Float32Type>()?)),
            DataType::Float64 => Ok(agg::sum_float(level, self.primitive::<Float64Type>()?)),
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "sum() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Arithmetic mean of all non-null values. NaN values in float columns
    /// are skipped like nulls, as in pandas. Returns `f64::NAN` if the
    /// `Series` is empty or holds only nulls and NaN (mean of empty set is
    /// undefined). Use [`Series::mean_with`] to let NaN propagate instead.
    ///
    /// Supports every integer width, `Float32` and `Float64` columns. Always
    /// returns `f64`, like pandas.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 6.0]);
    /// assert_eq!(s.mean().unwrap(), 4.0);
    ///
    /// // NaN is skipped, like pandas' skipna=True.
    /// let s = Series::from("x", vec![2.0, f64::NAN, 6.0]);
    /// assert_eq!(s.mean().unwrap(), 4.0);
    /// ```
    pub fn mean(&self) -> Result<f64, RusticFramesError> {
        self.mean_with(AggOptions::new())
    }

    /// Like [`Series::mean`], with [`AggOptions`].
    ///
    /// `mean()` is `mean_with(AggOptions::default())`. With `skipna: false`
    /// NaN propagates, as in Arrow: the mean of a float column holding a NaN
    /// (outside the nulls) is NaN.
    ///
    /// # Errors
    ///
    /// As [`Series::mean`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, Series};
    ///
    /// let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN), Some(2.0)]);
    /// assert_eq!(s.mean().unwrap(), 1.5);
    /// assert!(s.mean_with(AggOptions::new().skipna(false)).unwrap().is_nan());
    /// ```
    pub fn mean_with(&self, options: AggOptions) -> Result<f64, RusticFramesError> {
        match self.dtype() {
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Ok(Self::mean_of(self.sum_f64()?, self.count_non_null())),
            DataType::Float32 | DataType::Float64 => {
                let (sum, skipped) = self.float_sum(options.skipna)?;
                Ok(Self::mean_of(sum, self.count_non_null() - skipped))
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "mean() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    // `sum / count`, NaN when nothing was counted.
    fn mean_of(sum: f64, count: usize) -> f64 {
        if count == 0 {
            f64::NAN
        } else {
            sum / count as f64
        }
    }

    /// Minimum non-null value, in the column's own type.
    ///
    /// Supports every integer width, `Float32`, `Float64`, `Date32`,
    /// `Date64`, and `Timestamp` (any unit or timezone) columns. The result
    /// is a [`ScalarValue`] of the column's own type, so `Int64`/`UInt64`
    /// values above 2^53 stay exact, dates stay dates and a timestamp keeps
    /// its unit and timezone (pandas keeps the dtype too). NaN values are
    /// ignored; an empty column, or one with only nulls and NaN, gives
    /// [`ScalarValue::Null`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![3i32, 1, 4, 2]);
    /// assert_eq!(s.min().unwrap(), ScalarValue::Int32(1));
    ///
    /// let bytes = Series::from("b", vec![200u8, 7]);
    /// assert_eq!(bytes.min().unwrap(), ScalarValue::UInt8(7));
    ///
    /// let none = Series::from("n", vec![None::<f64>, None]);
    /// assert_eq!(none.min().unwrap(), ScalarValue::Null);
    /// ```
    pub fn min(&self) -> Result<ScalarValue, RusticFramesError> {
        self.min_max(false)
    }

    /// Maximum non-null value, in the column's own type.
    ///
    /// Supports every integer width, `Float32`, `Float64`, `Date32`,
    /// `Date64`, and `Timestamp` (any unit or timezone) columns. The result
    /// is a [`ScalarValue`] of the column's own type, so `Int64`/`UInt64`
    /// values above 2^53 stay exact, dates stay dates and a timestamp keeps
    /// its unit and timezone (pandas keeps the dtype too). NaN values are
    /// ignored; an empty column, or one with only nulls and NaN, gives
    /// [`ScalarValue::Null`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![3i32, 1, 4, 2]);
    /// assert_eq!(s.max().unwrap(), ScalarValue::Int32(4));
    ///
    /// let big = Series::from("b", vec![u64::MAX, 1]);
    /// assert_eq!(big.max().unwrap(), ScalarValue::UInt64(u64::MAX));
    /// ```
    pub fn max(&self) -> Result<ScalarValue, RusticFramesError> {
        self.min_max(true)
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

    /// Sample standard deviation (n-1 divisor). NaN values in float columns
    /// are skipped like nulls, as in pandas: they count neither for the mean
    /// nor for the divisor. Returns `f64::NAN` if fewer than 2 values remain.
    /// Use [`Series::std_with`] to let NaN propagate instead.
    ///
    /// Supports every integer width, `Float32` and `Float64` columns.
    /// Integer values are converted to `f64` for the deviations, as pandas
    /// does; the mean comes from their exact integer sum.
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
        self.std_with(AggOptions::new())
    }

    /// Like [`Series::std`], with [`AggOptions`].
    ///
    /// `std()` is `std_with(AggOptions::default())`. With `skipna: false`
    /// NaN propagates, as in Arrow: the standard deviation of a float column
    /// holding a NaN (outside the nulls) is NaN.
    ///
    /// # Errors
    ///
    /// As [`Series::std`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, Series};
    ///
    /// let s = Series::from("x", vec![1.0, f64::NAN, 3.0]);
    /// assert_eq!(s.std().unwrap(), 2.0f64.sqrt());
    /// assert!(s.std_with(AggOptions::new().skipna(false)).unwrap().is_nan());
    /// ```
    pub fn std_with(&self, options: AggOptions) -> Result<f64, RusticFramesError> {
        let (variance, count) = self.variance_sum(options.skipna)?;
        if count < 2 {
            return Ok(f64::NAN);
        }
        Ok((variance / (count - 1) as f64).sqrt())
    }

    /// Sample variance (n-1 divisor). NaN values in float columns are
    /// skipped like nulls, as in pandas: they count neither for the mean nor
    /// for the divisor. Returns `f64::NAN` if fewer than 2 values remain.
    /// Use [`Series::var_with`] to let NaN propagate instead.
    ///
    /// Supports every integer width, `Float32` and `Float64` columns.
    /// Integer values are converted to `f64` for the deviations, as pandas
    /// does; the mean comes from their exact integer sum.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 6.0]);
    /// assert!(s.var().unwrap() > 0.0);
    ///
    /// // pandas: pd.Series([2, 4, 4, 4, 5, 5, 7, 9], dtype="uint8").var()
    /// let bytes = Series::from("b", vec![2u8, 4, 4, 4, 5, 5, 7, 9]);
    /// assert_eq!(bytes.var().unwrap(), 32.0 / 7.0);
    /// ```
    pub fn var(&self) -> Result<f64, RusticFramesError> {
        self.var_with(AggOptions::new())
    }

    /// Like [`Series::var`], with [`AggOptions`].
    ///
    /// `var()` is `var_with(AggOptions::default())`. With `skipna: false`
    /// NaN propagates, as in Arrow: the variance of a float column holding a
    /// NaN (outside the nulls) is NaN.
    ///
    /// # Errors
    ///
    /// As [`Series::var`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, Series};
    ///
    /// let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN), Some(3.0)]);
    /// assert_eq!(s.var().unwrap(), 2.0);
    /// assert!(s.var_with(AggOptions::new().skipna(false)).unwrap().is_nan());
    /// ```
    pub fn var_with(&self, options: AggOptions) -> Result<f64, RusticFramesError> {
        let (variance, count) = self.variance_sum(options.skipna)?;
        if count < 2 {
            return Ok(f64::NAN);
        }
        Ok(variance / (count - 1) as f64)
    }

    // Returns the sum of squared deviations from the mean and the number of
    // values it covers, for variance/std: the valid values, without NaN when
    // `skipna` (with NaN, and so a NaN result, otherwise).
    fn variance_sum(&self, skipna: bool) -> Result<(f64, usize), RusticFramesError> {
        let count = self.count_non_null();
        if count < 2 {
            return Ok((0.0, 0));
        }
        let level = simd_level();
        // Two passes, like pandas: the mean first, then the sum of squared
        // deviations from it. Each pass is a vectorized, blocked reduction.
        // A float column without NaN takes the same kernels whether or not
        // NaN is skipped (see `agg::sum_float_skipnan`), so its result does
        // not depend on `skipna`.
        if skipna && matches!(self.dtype(), DataType::Float32 | DataType::Float64) {
            let (sum, skipped) = self.float_sum(true)?;
            let count = count - skipped;
            if count < 2 {
                return Ok((0.0, 0));
            }
            let mean = sum / count as f64;
            let m2 = if self.dtype() == &DataType::Float32 {
                agg::sum_sq_dev_skipnan(level, self.primitive::<Float32Type>()?, mean)
            } else {
                agg::sum_sq_dev_skipnan(level, self.primitive::<Float64Type>()?, mean)
            };
            return Ok((m2, count));
        }
        let mean = self.sum_f64()? / count as f64;
        let m2 = match self.dtype() {
            DataType::Int8 => agg::sum_sq_dev(level, self.primitive::<Int8Type>()?, mean),
            DataType::Int16 => agg::sum_sq_dev(level, self.primitive::<Int16Type>()?, mean),
            DataType::Int32 => agg::sum_sq_dev(level, self.primitive::<Int32Type>()?, mean),
            DataType::Int64 => agg::sum_sq_dev(level, self.primitive::<Int64Type>()?, mean),
            DataType::UInt8 => agg::sum_sq_dev(level, self.primitive::<UInt8Type>()?, mean),
            DataType::UInt16 => agg::sum_sq_dev(level, self.primitive::<UInt16Type>()?, mean),
            DataType::UInt32 => agg::sum_sq_dev(level, self.primitive::<UInt32Type>()?, mean),
            DataType::UInt64 => agg::sum_sq_dev(level, self.primitive::<UInt64Type>()?, mean),
            DataType::Float32 => agg::sum_sq_dev(level, self.primitive::<Float32Type>()?, mean),
            DataType::Float64 => agg::sum_sq_dev(level, self.primitive::<Float64Type>()?, mean),
            _ => {
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "std/var not supported for {:?}",
                    self.dtype()
                )));
            }
        };
        Ok((m2, count))
    }

    // Shared min/max dispatch: compares in the native type and wraps the
    // winner in the matching `ScalarValue` (Null when there is none).
    fn min_max(&self, is_max: bool) -> Result<ScalarValue, RusticFramesError> {
        use arrow::datatypes::TimeUnit;
        let level = simd_level();
        macro_rules! go {
            ($t:ty, $wrap:expr) => {
                Ok(agg::min_max(level, self.primitive::<$t>()?, is_max)
                    .map_or(ScalarValue::Null, $wrap))
            };
        }
        match self.dtype() {
            DataType::Int8 => go!(Int8Type, ScalarValue::Int8),
            DataType::Int16 => go!(Int16Type, ScalarValue::Int16),
            DataType::Int32 => go!(Int32Type, ScalarValue::Int32),
            DataType::Int64 => go!(Int64Type, ScalarValue::Int64),
            DataType::UInt8 => go!(UInt8Type, ScalarValue::UInt8),
            DataType::UInt16 => go!(UInt16Type, ScalarValue::UInt16),
            DataType::UInt32 => go!(UInt32Type, ScalarValue::UInt32),
            DataType::UInt64 => go!(UInt64Type, ScalarValue::UInt64),
            DataType::Float32 => go!(Float32Type, ScalarValue::Float32),
            DataType::Float64 => go!(Float64Type, ScalarValue::Float64),
            DataType::Date32 => go!(Date32Type, ScalarValue::Date32),
            DataType::Date64 => go!(Date64Type, ScalarValue::Date64),
            DataType::Timestamp(unit, tz) => {
                let wrap = |v| ScalarValue::Timestamp(v, *unit, tz.clone());
                match unit {
                    TimeUnit::Second => go!(TimestampSecondType, wrap),
                    TimeUnit::Millisecond => go!(TimestampMillisecondType, wrap),
                    TimeUnit::Microsecond => go!(TimestampMicrosecondType, wrap),
                    TimeUnit::Nanosecond => go!(TimestampNanosecondType, wrap),
                }
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "{}() not supported for {:?}",
                if is_max { "max" } else { "min" },
                self.dtype()
            ))),
        }
    }

    // Downcasts to a primitive array of type `T`.
    fn primitive<T: ArrowPrimitiveType>(&self) -> Result<&PrimitiveArray<T>, RusticFramesError> {
        self.downcast::<PrimitiveArray<T>>()
    }
}
