//! Group-by operations for `DataFrame`.
//!
//! Grouping gives every row a dense group id: groups are numbered
//! `0..n_groups` in key order, and each row stores the id of its group (rows
//! with a missing key form a group of their own, or belong to no group with
//! `dropna`). Numeric keys are hashed as exact
//! total-order keys (see `utils::numeric_keys`), string keys as borrowed
//! `&str`, so no `String` is allocated per row. Aggregations are then one
//! sequential pass over the rows that updates one accumulator per group.
//!
//! Groups are emitted in deterministic key order (numerically for numeric
//! keys; lexicographically by bytes for strings) with the missing-key group
//! last, and the key column of aggregation results keeps the original
//! column's data type.
//!
//! # Missing keys
//!
//! As in pandas, a missing key is a value: by default (`dropna = false`) the
//! rows with a missing key form one group per key combination, ordered after
//! all the others, and its key in the result is null. In float columns null
//! and NaN are the same missing value. [`GroupByOptions`] with
//! `dropna = true` drops every row with a missing key in any key column
//! instead (pandas' own default); with `nan_is_null = false` NaN is a value
//! of its own (after every number, before the null group) and only nulls
//! are missing.
//!
//! Values are accumulated in row order within each group, so results do not
//! depend on the number of groups or threads. `sum` keeps the column's
//! family: signed integers sum exactly to `Int64`, unsigned ones to `UInt64`
//! (a group total outside that type is an
//! [`ArithmeticOverflow`](RusticFramesError::ArithmeticOverflow) error where
//! pandas wraps), `Float32` to `Float32` and `Float64` to `Float64`; groups
//! without a valid value sum to 0. `mean` returns a `Float64` column. `sum`
//! and `mean` skip NaN values like nulls, as pandas does, unless
//! [`AggOptions::skipna`] is `false`. `min` and `max` keep the aggregated
//! column's data type, skip NaN, and return null for groups without a valid
//! value.

use super::keys::{Groups, combine_ids, dense_ids};
use crate::utils::ToF64;
use crate::{AggOptions, DataFrame, RusticFramesError, Series};
use arrow::array::PrimitiveArray;
use arrow::datatypes::{ArrowPrimitiveType, DataType};
use std::fmt;
use std::sync::Arc;

// Per-group sums of the valid values of a float column, accumulated in f64 in
// row order. With `skipna`, NaN values are skipped like nulls; otherwise they
// propagate.
//
// The first pass adds every valid value. NaN propagates through addition, so
// a group whose sum is not NaN holds no NaN, and when no group sum is NaN
// that pass is the answer: data without NaN costs one check per group.
// Otherwise, with `skipna`, `group_sums_skipnan` sums again.
fn group_sums<T>(groups: &Groups, arr: &PrimitiveArray<T>, skipna: bool) -> Vec<f64>
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    groups.for_each_valid(arr, |g, row| sums[g] += values[row].to_f64());
    if skipna && has_nan(&sums) {
        return group_sums_skipnan(groups, arr).0;
    }
    sums
}

// Whether any of `sums` is NaN. A fold without early exit, so it compiles
// to vector compares: the check costs little even with a million groups.
fn has_nan(sums: &[f64]) -> bool {
    sums.iter().fold(false, |any, s| any | s.is_nan())
}

// Per-group sums and counts of the valid, non-NaN values. Every other value
// is added in the same order as in `group_sums`, and skipping a value is the
// same as adding `+0.0` to a sum that starts at `+0.0` (so is never `-0.0`):
// the sums are bit-identical to those of the column with every NaN made null.
fn group_sums_skipnan<T>(groups: &Groups, arr: &PrimitiveArray<T>) -> (Vec<f64>, Vec<usize>)
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    let mut counts = vec![0usize; groups.len()];
    groups.for_each_valid(arr, |g, row| {
        let v = values[row].to_f64();
        if !v.is_nan() {
            sums[g] += v;
            counts[g] += 1;
        }
    });
    (sums, counts)
}

// Exact per-group sums of the valid values of an integer column. `None`
// when a group total does not fit the result type `W` (`i64` for signed
// columns, `u64` for unsigned ones).
//
// When the largest magnitude in the column times the largest group size
// fits `W`, no partial total can overflow `W`, so the groups accumulate in
// `W` directly. Otherwise they accumulate in `i128`, where no partial total
// can overflow, so the row order never matters.
fn group_sums_exact<T, W>(groups: &Groups, arr: &PrimitiveArray<T>) -> Option<Vec<W>>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128> + Into<W> + Copy,
    W: Copy + Default + std::ops::Add<Output = W> + TryFrom<i128>,
{
    let values = arr.values();
    let max_abs = values
        .iter()
        .map(|&v| Into::<i128>::into(v).unsigned_abs())
        .max()
        .unwrap_or(0);
    let max_count = groups.counts.iter().copied().max().unwrap_or(0) as u128;
    let bounded = max_abs
        .checked_mul(max_count)
        .and_then(|bound| i128::try_from(bound).ok())
        .is_some_and(|bound| W::try_from(bound).is_ok());
    if bounded {
        let mut sums = vec![W::default(); groups.len()];
        groups.for_each_valid(arr, |g, row| sums[g] = sums[g] + values[row].into());
        return Some(sums);
    }
    let mut sums = vec![0i128; groups.len()];
    groups.for_each_valid(arr, |g, row| sums[g] += Into::<i128>::into(values[row]));
    sums.into_iter().map(|s| W::try_from(s).ok()).collect()
}

// Per-group means of the valid values; NaN for a group without any. With
// `skipna`, NaN values are skipped like nulls (not counted either), checked
// as in `group_sums`; otherwise they propagate.
fn group_means<T>(groups: &Groups, arr: &PrimitiveArray<T>, skipna: bool) -> Vec<f64>
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    let mut counts = vec![0usize; groups.len()];
    groups.for_each_valid(arr, |g, row| {
        sums[g] += values[row].to_f64();
        counts[g] += 1;
    });
    if skipna && has_nan(&sums) {
        (sums, counts) = group_sums_skipnan(groups, arr);
    }
    sums.iter()
        .zip(&counts)
        .map(|(&s, &c)| if c > 0 { s / c as f64 } else { f64::NAN })
        .collect()
}

// Row of the minimum (or maximum, with `is_max`) valid value of each group,
// comparing native values exactly. NaN values are skipped (a value that is
// not equal to itself); `None` for a group without a valid value. Ties keep
// the first row.
fn group_arg_extremes<T>(
    groups: &Groups,
    arr: &PrimitiveArray<T>,
    is_max: bool,
) -> Vec<Option<usize>>
where
    T: ArrowPrimitiveType,
    T::Native: PartialOrd + Copy,
{
    let values = arr.values();
    let mut best: Vec<Option<(usize, T::Native)>> = vec![None; groups.len()];
    groups.for_each_valid(arr, |g, row| {
        let v = values[row];
        #[allow(clippy::eq_op)]
        if v != v {
            return;
        }
        let better = match best[g] {
            None => true,
            Some((_, b)) => {
                if is_max {
                    v > b
                } else {
                    v < b
                }
            }
        };
        if better {
            best[g] = Some((row, v));
        }
    });
    best.into_iter().map(|b| b.map(|(row, _)| row)).collect()
}

// `keys` with every NaN turned into null, for float arrays that hold a NaN;
// `None` when there is nothing to change.
fn nan_as_null(keys: &arrow::array::ArrayRef) -> Option<arrow::array::ArrayRef> {
    use arrow::array::{Array, AsArray};
    use arrow::buffer::{BooleanBuffer, NullBuffer};
    use arrow::datatypes::{Float32Type, Float64Type};
    fn convert<T: ArrowPrimitiveType>(
        a: &PrimitiveArray<T>,
        is_nan: fn(T::Native) -> bool,
    ) -> Option<arrow::array::ArrayRef> {
        let values = a.values();
        if !values.iter().any(|&v| is_nan(v)) {
            return None;
        }
        let not_nan = BooleanBuffer::collect_bool(values.len(), |i| !is_nan(values[i]));
        let nulls = NullBuffer::union(a.nulls(), Some(&NullBuffer::new(not_nan)));
        Some(Arc::new(PrimitiveArray::<T>::new(values.clone(), nulls)))
    }
    match keys.data_type() {
        DataType::Float32 => convert(keys.as_primitive::<Float32Type>(), f32::is_nan),
        DataType::Float64 => convert(keys.as_primitive::<Float64Type>(), f64::is_nan),
        _ => None,
    }
}

/// Options for [`DataFrame::group_by_with`].
///
/// The default matches [`DataFrame::group_by`]: missing keys form groups,
/// and NaN is a missing key like null.
///
/// Build it with [`GroupByOptions::new`] (or `default()`) and one method
/// per field; the methods are `const`, so options can be constants.
///
/// # Examples
///
/// ```
/// use rusticframes::GroupByOptions;
///
/// const DROPNA: GroupByOptions = GroupByOptions::new().dropna(true);
/// assert!(DROPNA.dropna && DROPNA.nan_is_null);
/// assert_eq!(GroupByOptions::new(), GroupByOptions::default());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct GroupByOptions {
    /// Drop the rows that have a missing key (null, or NaN in a float
    /// column) in any key column, like pandas' default `dropna=True`. When
    /// `false` (the default here), missing keys form a group that sorts
    /// after all the others and whose key is null.
    pub dropna: bool,
    /// Treat NaN in float key columns as null (the default, as in pandas).
    /// When `false`, NaN is a value: NaN keys form their own group, ordered
    /// after every number and before the null group, and `dropna` drops only
    /// null keys.
    pub nan_is_null: bool,
}

impl Default for GroupByOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl GroupByOptions {
    /// The default options (pandas' behaviour); the same as
    /// [`GroupByOptions::default`].
    #[must_use]
    pub const fn new() -> Self {
        GroupByOptions {
            dropna: false,
            nan_is_null: true,
        }
    }

    /// Sets [`GroupByOptions::dropna`]: drop rows with a missing key (`true`)
    /// or keep them as a group of their own (`false`, the default).
    #[must_use]
    pub const fn dropna(mut self, dropna: bool) -> Self {
        self.dropna = dropna;
        self
    }

    /// Sets [`GroupByOptions::nan_is_null`]: treat NaN keys as missing
    /// (`true`, the default) or as a group of their own (`false`).
    #[must_use]
    pub const fn nan_is_null(mut self, nan_is_null: bool) -> Self {
        self.nan_is_null = nan_is_null;
        self
    }
}

impl DataFrame {
    /// Groups rows by the values in a column.
    ///
    /// Returns a [`GroupedDataFrame`] that supports `count`, `sum`, `mean`,
    /// `min`, and `max` aggregation per group. Groups are emitted in
    /// deterministic key order, with the group of missing keys (null, and NaN
    /// in float columns) last and keyed by null, like pandas'
    /// `dropna=False`; use [`DataFrame::group_by_with`] to drop them.
    /// Returns an error for dtypes without grouping semantics.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "b", "a"]);
    /// let val = Series::from("val", vec![1i32, 2, 3]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let result = grouped.sum("val").unwrap();
    /// assert_eq!(result.shape(), (2, 2));
    /// ```
    pub fn group_by(&self, column_name: &str) -> Result<GroupedDataFrame, RusticFramesError> {
        self.group_by_columns(&[column_name])
    }

    /// Groups rows by the distinct combinations of several columns.
    ///
    /// Groups are emitted in lexicographic order of the keys, each column in
    /// its own `group_by` order (numeric ascending, booleans false before
    /// true, strings by bytes), a missing key (null, or NaN in a float
    /// column) being the last value of its column. Missing keys are kept as
    /// groups (pandas `dropna=False`); see [`DataFrame::group_by_with`] to
    /// drop them. Aggregation results have one key column per grouping
    /// column, in the given order, each keeping its data type (a missing key
    /// shows as null), followed by the aggregate column.
    ///
    /// # Errors
    ///
    /// Returns [`RusticFramesError::OperationNotSupported`] if `columns` is
    /// empty or names the same column more than once, and
    /// [`RusticFramesError::ColumnNotFound`] if a named column does not
    /// exist.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 1, 1]);
    /// let b = Series::from("b", vec!["x", "x", "y", "x"]);
    /// let v = Series::from("v", vec![1i32, 2, 3, 4]);
    /// let df = DataFrame::new(vec![a, b, v]).unwrap();
    /// let sums = df.group_by_columns(&["a", "b"]).unwrap().sum("v").unwrap();
    /// // (1, x) = 5, (1, y) = 3, (2, x) = 2
    /// assert_eq!(sums.shape(), (3, 3));
    /// assert_eq!(sums.row(0).unwrap(), ["1", "x", "5"]);
    /// ```
    pub fn group_by_columns(
        &self,
        columns: &[&str],
    ) -> Result<GroupedDataFrame, RusticFramesError> {
        self.group_by_with(columns, GroupByOptions::default())
    }

    /// Groups rows by the distinct combinations of several columns, with
    /// [`GroupByOptions`].
    ///
    /// Behaves like [`DataFrame::group_by_columns`], which is
    /// `group_by_with(columns, GroupByOptions::default())`. With
    /// `dropna: true`, a row with a missing key (null, or NaN in a float
    /// column) in any key column belongs to no group, as in pandas'
    /// default; with `dropna: false` missing keys form groups, ordered last
    /// in their column, and the key of such a group is null.
    /// With `nan_is_null: false`, NaN keys in float columns are values
    /// instead: they form their own group, ordered after every number and
    /// before the null group, and `dropna` drops only null keys.
    ///
    /// # Errors
    ///
    /// The same as [`DataFrame::group_by_columns`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, GroupByOptions, Series};
    ///
    /// let k = Series::from("k", vec![Some(1i32), None, Some(1), None]);
    /// let v = Series::from("v", vec![1i32, 2, 3, 4]);
    /// let df = DataFrame::new(vec![k, v]).unwrap();
    ///
    /// let kept = df.group_by_with(&["k"], GroupByOptions::default()).unwrap();
    /// let counts = kept.count().unwrap();
    /// assert_eq!(counts.row(0).unwrap(), ["1", "2"]);
    /// assert_eq!(counts.row(1).unwrap(), ["null", "2"]); // the NA group, last
    ///
    /// let drop = GroupByOptions::new().dropna(true);
    /// let dropped = df.group_by_with(&["k"], drop).unwrap();
    /// assert_eq!(dropped.count().unwrap().shape(), (1, 2));
    ///
    /// // NaN as a value: its own group before the null group.
    /// let x = Series::from("x", vec![Some(1.0f64), Some(f64::NAN), None]);
    /// let df = DataFrame::new(vec![x]).unwrap();
    /// let nan_value = GroupByOptions::new().nan_is_null(false);
    /// let counts = df.group_by_with(&["x"], nan_value).unwrap().count().unwrap();
    /// assert_eq!(counts.row(1).unwrap(), ["NaN", "1"]);
    /// assert_eq!(counts.row(2).unwrap(), ["null", "1"]);
    /// ```
    pub fn group_by_with(
        &self,
        columns: &[&str],
        options: GroupByOptions,
    ) -> Result<GroupedDataFrame, RusticFramesError> {
        let Some((first, rest)) = columns.split_first() else {
            return Err(RusticFramesError::OperationNotSupported(
                "group_by_columns needs at least one column".to_string(),
            ));
        };
        for (i, name) in columns.iter().enumerate() {
            if columns[..i].contains(name) {
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "group_by_columns got column {name:?} twice"
                )));
            }
        }
        let ids = |name: &str| dense_ids(self.select(name)?, options.dropna, options.nan_is_null);
        let mut groups = ids(first)?;
        for name in rest {
            groups = combine_ids(&groups, &ids(name)?)?;
        }
        Ok(GroupedDataFrame {
            dataframe: self.clone(),
            group_columns: columns.iter().map(|c| c.to_string()).collect(),
            groups,
            nan_is_null: options.nan_is_null,
        })
    }
}

/// A grouped `DataFrame` produced by [`DataFrame::group_by`].
///
/// Supports `count()`, `sum()`, `mean()`, `min()`, and `max()`
/// aggregation per group, one per call, or several at once with
/// [`GroupedDataFrame::agg`].
///
/// # Examples
///
/// ```
/// use rusticframes::{DataFrame, Series};
///
/// let cat = Series::from("cat", vec!["a", "b", "a"]);
/// let val = Series::from("val", vec![1i32, 2, 3]);
/// let df = DataFrame::new(vec![cat, val]).unwrap();
/// let grouped = df.group_by("cat").unwrap();
/// let result = grouped.count().unwrap();
/// assert_eq!(result.shape(), (2, 2));
/// ```
#[derive(Debug, Clone)]
pub struct GroupedDataFrame {
    /// The original DataFrame being grouped (cloned).
    dataframe: DataFrame,
    /// Names of the grouping key columns, in the order they were given.
    group_columns: Vec<String>,
    /// Dense group id of every row, in key order.
    groups: Groups,
    /// Whether NaN keys were treated as null (their group is keyed by null).
    nan_is_null: bool,
}

// What an `AggExpr` computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum AggKind {
    Count,
    Sum,
    Mean,
    Min,
    Max,
}

impl AggKind {
    fn name(self) -> &'static str {
        match self {
            AggKind::Count => "count",
            AggKind::Sum => "sum",
            AggKind::Mean => "mean",
            AggKind::Min => "min",
            AggKind::Max => "max",
        }
    }
}

/// One aggregate of a group-by, for [`GroupedDataFrame::agg`].
///
/// Each constructor matches the [`GroupedDataFrame`] method of the same
/// name: the column `agg` computes for it is the one that method returns
/// after the keys, bit for bit, with the same default name (`v_sum`,
/// `count`, with `_agg` appended when it equals a key name).
/// [`AggExpr::alias`] names it instead, like pandas named aggregation.
///
/// It prints as `count()`, `sum(v)`, `sum(v, skipna=false)` (options only
/// when they differ from the default) and `mean(q) AS avg_qty`.
///
/// # Examples
///
/// ```
/// use rusticframes::{AggExpr, AggOptions};
///
/// assert_eq!(AggExpr::sum("v").to_string(), "sum(v)");
/// let arrow = AggExpr::sum_with("v", AggOptions::new().skipna(false));
/// assert_eq!(arrow.to_string(), "sum(v, skipna=false)");
/// assert_eq!(AggExpr::mean("q").alias("avg_qty").to_string(), "mean(q) AS avg_qty");
/// assert_eq!(AggExpr::count().to_string(), "count()");
/// ```
///
/// It is `Eq` and `Hash`, like the options structs, so aggregates can be
/// deduplicated or used as map keys:
///
/// ```
/// use rusticframes::AggExpr;
/// use std::collections::HashSet;
///
/// let aggs = [AggExpr::sum("v"), AggExpr::count(), AggExpr::sum("v")];
/// let distinct: HashSet<&AggExpr> = aggs.iter().collect();
/// assert_eq!(distinct.len(), 2);
/// assert_ne!(AggExpr::sum("v"), AggExpr::sum("v").alias("total"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AggExpr {
    kind: AggKind,
    column: Option<Arc<str>>,
    options: AggOptions,
    alias: Option<Arc<str>>,
}

impl AggExpr {
    fn new(kind: AggKind, column: Option<&str>, options: AggOptions) -> AggExpr {
        AggExpr {
            kind,
            column: column.map(Arc::from),
            options,
            alias: None,
        }
    }

    /// Rows per group, as [`GroupedDataFrame::count`]: an `Int64` column
    /// named `count`.
    pub fn count() -> AggExpr {
        AggExpr::new(AggKind::Count, None, AggOptions::new())
    }

    /// The sum of `column` per group, as [`GroupedDataFrame::sum`].
    pub fn sum(column: &str) -> AggExpr {
        AggExpr::sum_with(column, AggOptions::new())
    }

    /// The sum of `column` per group, as [`GroupedDataFrame::sum_with`].
    pub fn sum_with(column: &str, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Sum, Some(column), options)
    }

    /// The mean of `column` per group, as [`GroupedDataFrame::mean`].
    pub fn mean(column: &str) -> AggExpr {
        AggExpr::mean_with(column, AggOptions::new())
    }

    /// The mean of `column` per group, as [`GroupedDataFrame::mean_with`].
    pub fn mean_with(column: &str, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Mean, Some(column), options)
    }

    /// The minimum of `column` per group, as [`GroupedDataFrame::min`].
    pub fn min(column: &str) -> AggExpr {
        AggExpr::new(AggKind::Min, Some(column), AggOptions::new())
    }

    /// The maximum of `column` per group, as [`GroupedDataFrame::max`].
    pub fn max(column: &str) -> AggExpr {
        AggExpr::new(AggKind::Max, Some(column), AggOptions::new())
    }

    /// Names the result column `name` instead of the default name.
    #[must_use]
    pub fn alias(mut self, name: &str) -> AggExpr {
        self.alias = Some(Arc::from(name));
        self
    }

    // The default name, before the `_agg` suffix for a clash with a key.
    fn base_name(&self) -> String {
        match &self.column {
            Some(column) => format!("{column}_{}", self.kind.name()),
            None => self.kind.name().to_string(),
        }
    }
}

impl fmt::Display for AggExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.kind.name())?;
        if let Some(column) = &self.column {
            f.write_str(column)?;
        }
        if self.options.skipna != AggOptions::new().skipna {
            write!(f, ", skipna={}", self.options.skipna)?;
        }
        f.write_str(")")?;
        if let Some(alias) = &self.alias {
            write!(f, " AS {alias}")?;
        }
        Ok(())
    }
}

impl GroupedDataFrame {
    // Builds the key columns of an aggregation result by taking the first
    // row of each group from the original grouping columns, preserving
    // their data types (and therefore their value formatting).
    //
    // A group whose key is missing in a column (null, or NaN when it counts
    // as null) shows null there, whichever row came first.
    fn key_series(&self) -> Result<Vec<Series>, RusticFramesError> {
        let idx = crate::utils::indices_to_u32(&self.groups.firsts)?;
        self.group_columns
            .iter()
            .map(|name| {
                let col = self.dataframe.select(name)?;
                // A null first row takes as null already; only a NaN that
                // counts as null needs rewriting.
                let mut arr = crate::utils::take_rows(col.data().as_ref(), &idx)?;
                if self.nan_is_null {
                    arr = nan_as_null(&arr).unwrap_or(arr);
                }
                Ok(col.with_data(arr))
            })
            .collect()
    }

    // Returns the name for an aggregation output column, deduplicated
    // against the group key column names.
    fn agg_name(&self, base: &str) -> String {
        if self.group_columns.iter().any(|c| c == base) {
            format!("{}_agg", base)
        } else {
            base.to_string()
        }
    }

    // Key columns followed by the aggregate columns.
    fn with_keys(&self, aggs: Vec<Series>) -> Result<DataFrame, RusticFramesError> {
        let mut columns = self.key_series()?;
        columns.extend(aggs);
        DataFrame::new(columns)
    }

    // The column of one aggregate, named `name`.
    fn aggregate(&self, agg: &AggExpr, name: &str) -> Result<Series, RusticFramesError> {
        let column = agg.column.as_deref().unwrap_or_default();
        match agg.kind {
            AggKind::Count => {
                let counts: Vec<i64> = self.groups.counts.iter().map(|&c| c as i64).collect();
                Ok(Series::from(name, counts))
            }
            AggKind::Sum => self.agg_sum(column, agg.options.skipna, name),
            AggKind::Mean => self.agg_mean(column, agg.options.skipna, name),
            AggKind::Min => self.agg_extreme(column, false, name),
            AggKind::Max => self.agg_extreme(column, true, name),
        }
    }

    // Typed min/max: picks the winning row of each group by exact native
    // comparison, then gathers those rows with `take`, so the result keeps
    // the column's dtype (no `i64` precision loss, dates stay dates) and
    // groups without a valid value become null.
    fn agg_extreme(
        &self,
        column_name: &str,
        is_max: bool,
        name: &str,
    ) -> Result<Series, RusticFramesError> {
        use arrow::datatypes::*;
        let agg_col = self.dataframe.select(column_name)?;
        macro_rules! pick {
            ($t:ty) => {{
                let arr = agg_col.downcast::<PrimitiveArray<$t>>()?;
                group_arg_extremes(&self.groups, arr, is_max)
            }};
        }
        let winners = match agg_col.dtype() {
            DataType::Int8 => pick!(Int8Type),
            DataType::Int16 => pick!(Int16Type),
            DataType::Int32 => pick!(Int32Type),
            DataType::Int64 => pick!(Int64Type),
            DataType::UInt8 => pick!(UInt8Type),
            DataType::UInt16 => pick!(UInt16Type),
            DataType::UInt32 => pick!(UInt32Type),
            DataType::UInt64 => pick!(UInt64Type),
            DataType::Float32 => pick!(Float32Type),
            DataType::Float64 => pick!(Float64Type),
            DataType::Date32 => pick!(Date32Type),
            DataType::Date64 => pick!(Date64Type),
            DataType::Timestamp(TimeUnit::Second, _) => pick!(TimestampSecondType),
            DataType::Timestamp(TimeUnit::Millisecond, _) => pick!(TimestampMillisecondType),
            DataType::Timestamp(TimeUnit::Microsecond, _) => pick!(TimestampMicrosecondType),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => pick!(TimestampNanosecondType),
            other => {
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "{}() not supported for {:?}",
                    if is_max { "max" } else { "min" },
                    other
                )));
            }
        };
        let idx = crate::utils::opt_indices_to_u32(&winners)?;
        let values = crate::utils::take_rows(agg_col.data().as_ref(), &idx)?;
        Ok(agg_col.derived(name, values))
    }

    // Per-group sums that keep the column's family: exact `Int64` for signed
    // integers and exact `UInt64` for unsigned ones (an error when a group
    // total does not fit), `Float32` for `Float32` and `Float64` for
    // `Float64`. Groups without a valid value sum to zero.
    fn agg_sum(
        &self,
        column_name: &str,
        skipna: bool,
        name: &str,
    ) -> Result<Series, RusticFramesError> {
        use arrow::datatypes::*;
        let agg_col = self.dataframe.select(column_name)?;
        macro_rules! exact {
            ($t:ty, $wide:ty) => {{
                let arr = agg_col.downcast::<PrimitiveArray<$t>>()?;
                let sums = group_sums_exact::<$t, $wide>(&self.groups, arr).ok_or_else(|| {
                    RusticFramesError::ArithmeticOverflow(format!(
                        "sum of column '{}' ({:?}) does not fit in {} for some group",
                        column_name,
                        agg_col.dtype(),
                        stringify!($wide)
                    ))
                })?;
                Series::from(name, sums)
            }};
        }
        let out = match agg_col.dtype() {
            DataType::Int8 => exact!(Int8Type, i64),
            DataType::Int16 => exact!(Int16Type, i64),
            DataType::Int32 => exact!(Int32Type, i64),
            DataType::Int64 => exact!(Int64Type, i64),
            DataType::UInt8 => exact!(UInt8Type, u64),
            DataType::UInt16 => exact!(UInt16Type, u64),
            DataType::UInt32 => exact!(UInt32Type, u64),
            DataType::UInt64 => exact!(UInt64Type, u64),
            DataType::Float32 => {
                let arr = agg_col.downcast::<PrimitiveArray<Float32Type>>()?;
                let sums = group_sums(&self.groups, arr, skipna);
                // Accumulated in f64, rounded to f32 once per group.
                let sums: Vec<f32> = sums.into_iter().map(|v| v as f32).collect();
                Series::from(name, sums)
            }
            DataType::Float64 => {
                let arr = agg_col.downcast::<PrimitiveArray<Float64Type>>()?;
                Series::from(name, group_sums(&self.groups, arr, skipna))
            }
            other => {
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "sum() not supported for {:?}",
                    other
                )));
            }
        };
        Ok(out)
    }

    // Per-group means as a `Float64` column.
    fn agg_mean(
        &self,
        column_name: &str,
        skipna: bool,
        name: &str,
    ) -> Result<Series, RusticFramesError> {
        use arrow::datatypes::*;
        let agg_col = self.dataframe.select(column_name)?;
        macro_rules! apply {
            ($f:ident) => {
                match agg_col.dtype() {
                    DataType::Int8 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<Int8Type>>()?,
                        skipna,
                    ),
                    DataType::Int16 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<Int16Type>>()?,
                        skipna,
                    ),
                    DataType::Int32 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<Int32Type>>()?,
                        skipna,
                    ),
                    DataType::Int64 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<Int64Type>>()?,
                        skipna,
                    ),
                    DataType::UInt8 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<UInt8Type>>()?,
                        skipna,
                    ),
                    DataType::UInt16 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<UInt16Type>>()?,
                        skipna,
                    ),
                    DataType::UInt32 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<UInt32Type>>()?,
                        skipna,
                    ),
                    DataType::UInt64 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<UInt64Type>>()?,
                        skipna,
                    ),
                    DataType::Float32 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<Float32Type>>()?,
                        skipna,
                    ),
                    DataType::Float64 => $f(
                        &self.groups,
                        agg_col.downcast::<PrimitiveArray<Float64Type>>()?,
                        skipna,
                    ),
                    _ => {
                        return Err(RusticFramesError::OperationNotSupported(format!(
                            "mean() not supported for {:?}",
                            agg_col.dtype()
                        )));
                    }
                }
            };
        }
        Ok(Series::from(name, apply!(group_means)))
    }

    /// Several aggregates at once: the key columns, then one column per
    /// aggregate, in the given order (pandas named aggregation,
    /// `df.groupby(k).agg(total=("v", "sum"), ...)`).
    ///
    /// Each aggregate column is the one its single method returns after
    /// the keys, bit for bit and with the same default name
    /// ([`AggExpr::sum_with`]`(c, o)` gives the column of
    /// [`GroupedDataFrame::sum_with`]`(c, o)`); [`AggExpr::alias`] renames
    /// it. The keys are computed once.
    ///
    /// # Errors
    ///
    /// [`RusticFramesError::OperationNotSupported`] when `aggs` is empty (as
    /// pandas' `agg([])` raises) and [`RusticFramesError::DuplicateColumnName`]
    /// when two output columns would share a name (an alias equal to a key
    /// name included); both are checked before any aggregate is computed.
    /// Otherwise the first failing aggregate's error, the one its single
    /// method returns (unknown column, unsupported dtype, sum overflow).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggExpr, DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "b", "a"]);
    /// let qty = Series::from("qty", vec![1i32, 2, 3]);
    /// let df = DataFrame::new(vec![cat, qty]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let out = grouped
    ///     .agg(&[
    ///         AggExpr::sum("qty"),
    ///         AggExpr::mean("qty").alias("avg_qty"),
    ///         AggExpr::count(),
    ///     ])
    ///     .unwrap();
    /// assert_eq!(out.column_names(), ["cat", "qty_sum", "avg_qty", "count"]);
    /// assert_eq!(out.row(0).unwrap(), ["a", "4", "2", "2"]);
    /// // The same column as the single method.
    /// assert_eq!(out.select("qty_sum").unwrap(), grouped.sum("qty").unwrap().select("qty_sum").unwrap());
    /// ```
    pub fn agg(&self, aggs: &[AggExpr]) -> Result<DataFrame, RusticFramesError> {
        if aggs.is_empty() {
            return Err(RusticFramesError::OperationNotSupported(
                "agg needs at least one aggregate".to_string(),
            ));
        }
        let names: Vec<String> = aggs
            .iter()
            .map(|a| match &a.alias {
                Some(alias) => alias.to_string(),
                None => self.agg_name(&a.base_name()),
            })
            .collect();
        for (i, name) in names.iter().enumerate() {
            if self.group_columns.contains(name) || names[..i].contains(name) {
                return Err(RusticFramesError::DuplicateColumnName(name.clone()));
            }
        }
        let columns = aggs
            .iter()
            .zip(&names)
            .map(|(agg, name)| self.aggregate(agg, name))
            .collect::<Result<Vec<_>, _>>()?;
        self.with_keys(columns)
    }

    // One aggregate with its default name, after the keys: `agg` of just
    // `agg`, so a single method fails exactly as `agg(&[one])` does (an
    // output name clash before the aggregate's own error).
    fn agg_one(&self, agg: AggExpr) -> Result<DataFrame, RusticFramesError> {
        self.agg(&[agg])
    }

    /// Counts rows in each group. Returns a `DataFrame` with the grouping
    /// key and an `Int64` `count` column.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["x", "x", "y"]);
    /// let val = Series::from("val", vec![1i32, 2, 3]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let counts = grouped.count().unwrap();
    /// assert_eq!(counts.shape(), (2, 2));
    /// ```
    pub fn count(&self) -> Result<DataFrame, RusticFramesError> {
        self.agg_one(AggExpr::count())
    }

    /// Computes the sum of a numeric column for each group.
    ///
    /// Supports every integer width, `Float32` and `Float64` columns. The
    /// result column is `Int64` for signed integers and `UInt64` for unsigned
    /// ones, summed exactly (no rounding through `f64`), `Float32` for
    /// `Float32` and `Float64` for `Float64`. NaN values are skipped like
    /// nulls, as in pandas, so a group with only nulls and NaN sums to 0;
    /// [`GroupedDataFrame::sum_with`] lets NaN propagate instead.
    ///
    /// # Errors
    ///
    /// A group total outside the range of `i64` (or `u64`) returns
    /// [`RusticFramesError::ArithmeticOverflow`]; pandas wraps instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "b", "a"]);
    /// let val = Series::from("val", vec![10i32, 20, 30]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let result = grouped.sum("val").unwrap();
    /// // a=40, b=20, as an exact Int64 column
    /// assert_eq!(result.shape().0, 2);
    /// assert_eq!(result.select("val_sum").unwrap().dtype(), &arrow::datatypes::DataType::Int64);
    /// ```
    pub fn sum(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.sum_with(column_name, AggOptions::new())
    }

    /// Like [`GroupedDataFrame::sum`], with [`AggOptions`].
    ///
    /// `sum(c)` is `sum_with(c, AggOptions::default())`. With `skipna:
    /// false` NaN propagates, as in Arrow: a group holding a NaN (outside
    /// the nulls) of a float column sums to NaN. Integer columns have no
    /// NaN, so the option changes nothing for them.
    ///
    /// # Errors
    ///
    /// As [`GroupedDataFrame::sum`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "a", "b"]);
    /// let val = Series::from("val", vec![1.5, f64::NAN, 2.0]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// // pandas: NaN is skipped.
    /// assert_eq!(grouped.sum("val").unwrap().row(0).unwrap(), ["a", "1.5"]);
    /// // Arrow: NaN propagates.
    /// let arrow = grouped.sum_with("val", AggOptions::new().skipna(false)).unwrap();
    /// assert_eq!(arrow.row(0).unwrap(), ["a", "NaN"]);
    /// ```
    pub fn sum_with(
        &self,
        column_name: &str,
        options: AggOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        self.agg_one(AggExpr::sum_with(column_name, options))
    }

    /// Computes the arithmetic mean of a numeric column for each group.
    ///
    /// Supports every integer width, `Float32` and `Float64` columns.
    /// The result column is always `Float64`. NaN values are skipped like
    /// nulls, as in pandas, so a group with only nulls and NaN has a NaN
    /// mean; [`GroupedDataFrame::mean_with`] lets NaN propagate instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "a", "b"]);
    /// let val = Series::from("val", vec![10i32, 20, 30]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let result = grouped.mean("val").unwrap();
    /// // a=15, b=30
    /// assert_eq!(result.shape().0, 2);
    /// ```
    pub fn mean(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.mean_with(column_name, AggOptions::new())
    }

    /// Like [`GroupedDataFrame::mean`], with [`AggOptions`].
    ///
    /// `mean(c)` is `mean_with(c, AggOptions::default())`. With `skipna:
    /// false` NaN propagates, as in Arrow: the mean of a group holding a NaN
    /// (outside the nulls) is NaN.
    ///
    /// # Errors
    ///
    /// As [`GroupedDataFrame::mean`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggOptions, DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "a", "a"]);
    /// let val = Series::from("val", vec![1.0, f64::NAN, 2.0]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// assert_eq!(grouped.mean("val").unwrap().row(0).unwrap(), ["a", "1.5"]);
    /// let arrow = grouped.mean_with("val", AggOptions::new().skipna(false)).unwrap();
    /// assert_eq!(arrow.row(0).unwrap(), ["a", "NaN"]);
    /// ```
    pub fn mean_with(
        &self,
        column_name: &str,
        options: AggOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        self.agg_one(AggExpr::mean_with(column_name, options))
    }

    /// Computes the minimum value of a numeric or date column for each group.
    ///
    /// Supports all integer, float, date, and timestamp types. The result
    /// column keeps the input data type (dates stay dates, `Int64` stays
    /// exact). NaN values are ignored; groups with no valid value are null.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "a", "b"]);
    /// let val = Series::from("val", vec![10i32, 20, 30]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let result = grouped.min("val").unwrap();
    /// assert_eq!(result.shape().0, 2);
    /// ```
    pub fn min(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.agg_one(AggExpr::min(column_name))
    }

    /// Computes the maximum value of a numeric or date column for each group.
    ///
    /// Supports all integer, float, date, and timestamp types. The result
    /// column keeps the input data type (dates stay dates, `Int64` stays
    /// exact). NaN values are ignored; groups with no valid value are null.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let cat = Series::from("cat", vec!["a", "a", "b"]);
    /// let val = Series::from("val", vec![10i32, 20, 30]);
    /// let df = DataFrame::new(vec![cat, val]).unwrap();
    /// let grouped = df.group_by("cat").unwrap();
    /// let result = grouped.max("val").unwrap();
    /// assert_eq!(result.shape().0, 2);
    /// ```
    pub fn max(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.agg_one(AggExpr::max(column_name))
    }
}
