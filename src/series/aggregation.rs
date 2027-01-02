//! # Aggregation and statistical operations on `Series`.
//!
//! All functions ignore null values, `sum` also counts the true values of a
//! boolean column, `min` and `max` also take boolean and string columns (as
//! pandas does), and `sum`, `mean`, `std` and `var` also
//! skip NaN, like pandas' default `skipna=True` ([`AggOptions`] lets NaN
//! propagate instead, as in Arrow). Standard deviation and variance use
//! the **sample** formula (n-1 denominator), computed in two passes (mean,
//! then squared deviations) like pandas.
//!
//! The work is done by the vectorized kernels in `crate::kernels`, which
//! pick SSE2, SSE4.2, AVX2 or AVX-512 at runtime (`simd` feature) and split
//! long columns across threads (`rayon` feature). Results are identical,
//! bit for bit, whichever path runs.

use crate::dtype::{is_float, is_integer, unsupported, with_primitive_type};
use crate::error::RusticFramesError;
use crate::kernels::agg::{self, IntSum};
use crate::kernels::simd_level;
use crate::scalar::ScalarValue;
use crate::series::Series;
use arrow::array::{BooleanArray, StringArray};
use arrow::datatypes::{ArrowPrimitiveType, DataType};

/// Options for [`Series::sum_with`], [`Series::mean_with`],
/// [`Series::std_with`], [`Series::var_with`], [`Series::min_with`],
/// [`Series::max_with`], [`Series::count_with_options`],
/// [`GroupedDataFrame::sum_with`](crate::dataframe::groupby::GroupedDataFrame::sum_with),
/// [`GroupedDataFrame::mean_with`](crate::dataframe::groupby::GroupedDataFrame::mean_with),
/// [`GroupedDataFrame::min_with`](crate::dataframe::groupby::GroupedDataFrame::min_with),
/// [`GroupedDataFrame::max_with`](crate::dataframe::groupby::GroupedDataFrame::max_with),
/// [`AggExpr::min_with`](crate::dataframe::groupby::AggExpr::min_with),
/// [`AggExpr::max_with`](crate::dataframe::groupby::AggExpr::max_with),
/// [`LazyGroupBy::min_with`](crate::lazy::LazyGroupBy::min_with),
/// [`LazyGroupBy::max_with`](crate::lazy::LazyGroupBy::max_with)
/// and
/// [`GroupedDataFrame::count_with_options`](crate::dataframe::groupby::GroupedDataFrame::count_with_options).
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
/// use rusticframes::{AggOptions, ScalarValue, Series};
///
/// const ARROW: AggOptions = AggOptions::new().skipna(false);
/// assert!(!ARROW.skipna);
/// assert_eq!(AggOptions::new(), AggOptions::default());
///
/// let s = Series::from("x", vec![1.0, f64::NAN, 2.0]);
/// assert_eq!(s.mean().unwrap(), 1.5);
/// assert!(s.mean_with(ARROW).unwrap().is_nan());
///
/// // `min` and `max` of a float column with no value are NaN, as in
/// // pandas; `all_missing_null(true)` gives Arrow's null.
/// let none = Series::from("x", vec![Some(f64::NAN), None]);
/// assert!(matches!(none.min().unwrap(), ScalarValue::Float64(v) if v.is_nan()));
/// let arrow = AggOptions::new().all_missing_null(true);
/// assert_eq!(none.min_with(arrow).unwrap(), ScalarValue::Null);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct AggOptions {
    /// Skip NaN values in float columns, as if they were null (the default,
    /// as in pandas' `skipna=True`): they add nothing to a sum and do not
    /// count for a mean, a standard deviation or a variance, so a column
    /// (or group) holding only NaN and nulls sums to `0.0` and has a NaN
    /// mean. When `false`, NaN is a value that propagates, as in Arrow: a
    /// sum, mean, standard deviation or variance with any valid NaN is NaN,
    /// and a count takes NaN for a value instead of a missing one.
    /// Nulls are skipped either way.
    pub skipna: bool,
    /// What `min` and `max` give for a `Float32` or `Float64` column (or
    /// group) without a value, that is, with no row or only nulls and NaN:
    /// NaN (`false`, the default, as in pandas) or null (`true`, Arrow's
    /// result for a column without a value). Other dtypes have no NaN and
    /// give null either way; `sum`, `mean` and the rest ignore this field.
    /// `skipna` does not change `min` and `max`, which skip NaN.
    pub all_missing_null: bool,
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
        AggOptions {
            skipna: true,
            all_missing_null: false,
        }
    }

    /// Sets [`AggOptions::skipna`]: skip NaN values (`true`, the default)
    /// or let them propagate (`false`, Arrow's behaviour).
    #[must_use]
    pub const fn skipna(mut self, skipna: bool) -> Self {
        self.skipna = skipna;
        self
    }

    /// Sets [`AggOptions::all_missing_null`]: `min` and `max` of a float
    /// column or group without a value give null (`true`, Arrow's
    /// behaviour) instead of NaN (`false`, the default, as in pandas).
    #[must_use]
    pub const fn all_missing_null(mut self, all_missing_null: bool) -> Self {
        self.all_missing_null = all_missing_null;
        self
    }
}

/// What [`Series::count_with`],
/// [`AggExpr::count_with`](crate::AggExpr::count_with) and
/// [`GroupedDataFrame::count_with`](crate::dataframe::groupby::GroupedDataFrame::count_with)
/// count.
///
/// A value is missing when it is null or, in a float column, NaN, as
/// pandas' `isna` and this crate's aggregations, sorts and group-by keys
/// see it. The default, [`CountMode::Valid`], is pandas' `count`; the other
/// modes are those of Arrow's `count` (`only_null`, `all`). Arrow takes NaN
/// for a value: the `count_with_options` methods with
/// [`AggOptions::skipna`]`(false)` do too.
///
/// `is_null`, `is_not_null` (of [`Series`] and [`Expr`](crate::Expr)) and
/// [`Series::drop_null`] follow Arrow: NaN is not null for them, so a filter
/// on `is_not_null` keeps the NaN values that `count` skips.
///
/// # Examples
///
/// ```
/// use rusticframes::{AggExpr, CountMode, DataFrame, Series};
///
/// let df = DataFrame::new(vec![
///     Series::from("k", vec!["a", "a", "a"]),
///     Series::from("v", vec![Some(1.5), None, Some(f64::NAN)]),
/// ])
/// .unwrap();
/// let out = df
///     .group_by("k")
///     .unwrap()
///     .agg(&[
///         AggExpr::count("v"),
///         AggExpr::count_with("v", CountMode::Null).alias("missing"),
///         AggExpr::count_with("v", CountMode::All).alias("rows"),
///     ])
///     .unwrap();
/// assert_eq!(out.row(0).unwrap(), ["a", "1", "2", "3"]);
/// assert_eq!(CountMode::default(), CountMode::Valid);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CountMode {
    /// The values that are not missing (the default), like pandas' `count`.
    #[default]
    Valid,
    /// The missing values: nulls, and NaN in float columns, like pandas'
    /// `isna().sum()`.
    Null,
    /// Every value, missing or not: the rows, like pandas' `size`.
    All,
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
    /// A `Boolean` column gives [`ScalarValue::Int64`], the number of true
    /// values (nulls are skipped), like pandas.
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
    /// does. pandas silently wraps such a sum. Any other dtype
    /// (strings included, which pandas concatenates) returns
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
    ///
    /// // The sum of booleans counts the true values.
    /// let flags = Series::from("f", vec![Some(true), None, Some(true), Some(false)]);
    /// assert_eq!(flags.sum().unwrap(), ScalarValue::Int64(2));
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
        let dtype = self.dtype();
        with_primitive_type!(
            dtype,
            signed,
            |T| self.exact_sum::<T, i64>("i64"),
            with_primitive_type!(
                dtype,
                unsigned,
                |T| self.exact_sum::<T, u64>("u64"),
                match dtype {
                    // Accumulated in f64; a Float32 total is rounded to f32 once.
                    DataType::Float32 => Ok(ScalarValue::Float32(
                        self.float_sum(options.skipna)?.0 as f32,
                    )),
                    DataType::Float64 => {
                        Ok(ScalarValue::Float64(self.float_sum(options.skipna)?.0))
                    }
                    // The number of true values, nulls skipped (there is no
                    // NaN, so `skipna` changes nothing, as for integers).
                    DataType::Boolean => Ok(ScalarValue::Int64(
                        self.downcast::<BooleanArray>()?.true_count() as i64,
                    )),
                    _ => Err(unsupported("sum()", dtype)),
                }
            )
        )
    }

    // The exact sum of an integer column of type `T` in the result type `W`
    // (named `result` in the overflow error).
    fn exact_sum<T, W>(&self, result: &str) -> Result<ScalarValue, RusticFramesError>
    where
        T: ArrowPrimitiveType,
        T::Native: IntSum,
        W: TryFrom<i128> + Into<ScalarValue>,
    {
        W::try_from(agg::sum_int(simd_level(), self.primitive::<T>()?))
            .map(Into::into)
            .map_err(|_| self.sum_overflow(result))
    }

    // The `f64` sum of a float column and the number of valid NaN values it
    // skipped (with `skipna`; none are skipped otherwise, and NaN
    // propagates). Errors for any other dtype.
    fn float_sum(&self, skipna: bool) -> Result<(f64, usize), RusticFramesError> {
        let level = simd_level();
        with_primitive_type!(
            self.dtype(),
            float,
            |T| {
                let arr = self.primitive::<T>()?;
                Ok(if skipna {
                    agg::sum_float_skipnan(level, arr)
                } else {
                    (agg::sum_float(level, arr), 0)
                })
            },
            Err(unsupported("sum()", self.dtype()))
        )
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
        with_primitive_type!(
            self.dtype(),
            int,
            |T| Ok(agg::sum_int(level, self.primitive::<T>()?) as f64),
            Ok(self.float_sum(false)?.0)
        )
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
        if is_integer(self.dtype()) {
            Ok(Self::mean_of(self.sum_f64()?, self.count_non_null()))
        } else if is_float(self.dtype()) {
            let (sum, skipped) = self.float_sum(options.skipna)?;
            Ok(Self::mean_of(sum, self.count_non_null() - skipped))
        } else {
            Err(unsupported("mean()", self.dtype()))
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
    /// `Date64`, `Timestamp` (any unit or timezone), `Boolean` (false before
    /// true) and `Utf8` (by code point, the empty string a value) columns,
    /// as pandas does. The result is a [`ScalarValue`] of the column's own
    /// type, so `Int64`/`UInt64`
    /// values above 2^53 stay exact, dates stay dates and a timestamp keeps
    /// its unit and timezone (pandas keeps the dtype too). NaN values are
    /// ignored; a float column with no value (empty, or only nulls and
    /// NaN) gives NaN of its type, as in pandas, and other dtypes give
    /// [`ScalarValue::Null`]. [`Series::min_with`] with
    /// [`AggOptions::all_missing_null`] gives null for floats too.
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
    /// let none = Series::from("n", vec![None::<i32>, None]);
    /// assert_eq!(none.min().unwrap(), ScalarValue::Null);
    ///
    /// // Strings compare by code point, false comes before true.
    /// let words = Series::from("w", vec![Some("b"), None, Some("a"), Some("")]);
    /// assert_eq!(words.min().unwrap(), ScalarValue::from(""));
    /// let flags = Series::from("f", vec![true, false]);
    /// assert_eq!(flags.min().unwrap(), ScalarValue::Boolean(false));
    /// ```
    pub fn min(&self) -> Result<ScalarValue, RusticFramesError> {
        self.min_max(false, AggOptions::new())
    }

    /// Like [`Series::min`], with [`AggOptions`]: with
    /// [`AggOptions::all_missing_null`] a float column with no value gives
    /// [`ScalarValue::Null`], as in Arrow, instead of NaN. `min()` is
    /// `min_with(AggOptions::default())`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![Some(f64::NAN), None]);
    /// assert!(matches!(s.min().unwrap(), ScalarValue::Float64(v) if v.is_nan()));
    /// let arrow = AggOptions::new().all_missing_null(true);
    /// assert_eq!(s.min_with(arrow).unwrap(), ScalarValue::Null);
    /// ```
    pub fn min_with(&self, options: AggOptions) -> Result<ScalarValue, RusticFramesError> {
        self.min_max(false, options)
    }

    /// Like [`Series::max`], with [`AggOptions`]: with
    /// [`AggOptions::all_missing_null`] a float column with no value gives
    /// [`ScalarValue::Null`], as in Arrow, instead of NaN. `max()` is
    /// `max_with(AggOptions::default())`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![f32::NAN]);
    /// assert!(matches!(s.max().unwrap(), ScalarValue::Float32(v) if v.is_nan()));
    /// let arrow = AggOptions::new().all_missing_null(true);
    /// assert_eq!(s.max_with(arrow).unwrap(), ScalarValue::Null);
    /// ```
    pub fn max_with(&self, options: AggOptions) -> Result<ScalarValue, RusticFramesError> {
        self.min_max(true, options)
    }

    /// Maximum non-null value, in the column's own type.
    ///
    /// Supports every integer width, `Float32`, `Float64`, `Date32`,
    /// `Date64`, `Timestamp` (any unit or timezone), `Boolean` (false before
    /// true) and `Utf8` (by code point, the empty string a value) columns,
    /// as pandas does. The result is a [`ScalarValue`] of the column's own
    /// type, so `Int64`/`UInt64`
    /// values above 2^53 stay exact, dates stay dates and a timestamp keeps
    /// its unit and timezone (pandas keeps the dtype too). NaN values are
    /// ignored; a float column with no value (empty, or only nulls and
    /// NaN) gives NaN of its type, as in pandas, and other dtypes give
    /// [`ScalarValue::Null`]. [`Series::max_with`] with
    /// [`AggOptions::all_missing_null`] gives null for floats too.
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
    ///
    /// // Strings compare by code point, true comes after false.
    /// let words = Series::from("w", vec![Some("b"), None, Some("a"), Some("")]);
    /// assert_eq!(words.max().unwrap(), ScalarValue::from("b"));
    /// let flags = Series::from("f", vec![true, false]);
    /// assert_eq!(flags.max().unwrap(), ScalarValue::Boolean(true));
    /// ```
    pub fn max(&self) -> Result<ScalarValue, RusticFramesError> {
        self.min_max(true, AggOptions::new())
    }

    /// Number of values that are not missing: neither null nor, in a float
    /// column, NaN, like pandas' `Series.count()`. [`Series::len`] counts
    /// every element, [`Series::count_with`] the missing ones, and
    /// [`Series::count_non_null`] counts NaN as a value, as Arrow does, and
    /// so do the masks of [`Series::is_null`] and [`Series::is_not_null`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN), Some(3.0)]);
    /// assert_eq!(s.count(), 2);
    /// assert_eq!(s.len(), 4);
    /// ```
    #[must_use]
    pub fn count(&self) -> usize {
        self.count_with(CountMode::Valid)
    }

    /// The elements that `mode` counts: those that are not missing
    /// ([`CountMode::Valid`], the default, as [`Series::count`]), the
    /// missing ones ([`CountMode::Null`]: nulls, and NaN in float columns)
    /// or all of them ([`CountMode::All`], as [`Series::len`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{CountMode, Series};
    ///
    /// let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN)]);
    /// assert_eq!(s.count_with(CountMode::Valid), 1);
    /// assert_eq!(s.count_with(CountMode::Null), 2);
    /// assert_eq!(s.count_with(CountMode::All), 3);
    /// ```
    #[must_use]
    pub fn count_with(&self, mode: CountMode) -> usize {
        self.count_with_options(mode, AggOptions::new())
    }

    /// Like [`Series::count_with`], with [`AggOptions`]: with `skipna:
    /// false` NaN in a float column is a value, as in Arrow's `count`, so
    /// [`CountMode::Valid`] counts it and [`CountMode::Null`] counts only
    /// nulls. `count_with(m)` is
    /// `count_with_options(m, AggOptions::default())`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, CountMode, Series};
    ///
    /// let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN)]);
    /// let arrow = AggOptions::new().skipna(false);
    /// assert_eq!(s.count_with_options(CountMode::Valid, arrow), 2);
    /// assert_eq!(s.count_with_options(CountMode::Null, arrow), 1);
    /// ```
    #[must_use]
    pub fn count_with_options(&self, mode: CountMode, options: AggOptions) -> usize {
        let missing = || {
            crate::utils::not_missing(self.data.as_ref(), options.skipna)
                .map_or(0, |valid| valid.null_count())
        };
        match mode {
            CountMode::Valid => self.len() - missing(),
            CountMode::Null => missing(),
            CountMode::All => self.len(),
        }
    }

    /// Count of non-null elements, NaN included: Arrow's count of valid
    /// values, the same as [`Series::count_with_options`] with
    /// [`CountMode::Valid`] and `skipna(false)`. The nulls in the values of
    /// a dictionary or run-end encoded column are nulls too.
    /// [`Series::count`] also skips NaN, like pandas.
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
        self.count_with_options(CountMode::Valid, AggOptions::new().skipna(false))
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
        if skipna && is_float(self.dtype()) {
            let (sum, skipped) = self.float_sum(true)?;
            let count = count - skipped;
            if count < 2 {
                return Ok((0.0, 0));
            }
            let mean = sum / count as f64;
            let m2 = with_primitive_type!(
                self.dtype(),
                float,
                |T| agg::sum_sq_dev_skipnan(level, self.primitive::<T>()?, mean),
                return Err(unsupported("std/var", self.dtype()))
            );
            return Ok((m2, count));
        }
        let mean = self.sum_f64()? / count as f64;
        let m2 = with_primitive_type!(
            self.dtype(),
            number,
            |T| agg::sum_sq_dev(level, self.primitive::<T>()?, mean),
            return Err(unsupported("std/var", self.dtype()))
        );
        Ok((m2, count))
    }

    // Shared min/max dispatch: compares in the native type and wraps the
    // winner in the matching `ScalarValue` (Null when there is none, but
    // NaN in a float column unless `options.all_missing_null`).
    fn min_max(&self, is_max: bool, options: AggOptions) -> Result<ScalarValue, RusticFramesError> {
        let level = simd_level();
        let dtype = self.dtype();
        let none = |nan: ScalarValue| {
            if options.all_missing_null {
                ScalarValue::Null
            } else {
                nan
            }
        };
        with_primitive_type!(
            dtype,
            number,
            |T| Ok(
                agg::min_max(level, self.primitive::<T>()?, is_max).map_or_else(
                    || match dtype {
                        DataType::Float32 => none(ScalarValue::Float32(f32::NAN)),
                        DataType::Float64 => none(ScalarValue::Float64(f64::NAN)),
                        _ => ScalarValue::Null,
                    },
                    ScalarValue::from
                )
            ),
            with_primitive_type!(
                dtype,
                temporal,
                |T| Ok(agg::min_max(level, self.primitive::<T>()?, is_max)
                    .map_or(ScalarValue::Null, |v| ScalarValue::temporal(v, dtype))),
                self.min_max_other(is_max)
            )
        )
    }

    // `min` or `max` of a `Boolean` (false before true) or `Utf8` column
    // (by bytes, which is code point order): `Null` without a value.
    fn min_max_other(&self, is_max: bool) -> Result<ScalarValue, RusticFramesError> {
        match self.dtype() {
            DataType::Boolean => {
                let a = self.downcast::<BooleanArray>()?;
                let v = if is_max {
                    arrow::compute::max_boolean(a)
                } else {
                    arrow::compute::min_boolean(a)
                };
                Ok(v.map_or(ScalarValue::Null, ScalarValue::Boolean))
            }
            DataType::Utf8 => {
                let a = self.downcast::<StringArray>()?;
                let v = if is_max {
                    arrow::compute::max_string(a)
                } else {
                    arrow::compute::min_string(a)
                };
                Ok(v.map_or(ScalarValue::Null, ScalarValue::from))
            }
            dtype => Err(unsupported(if is_max { "max()" } else { "min()" }, dtype)),
        }
    }
}
