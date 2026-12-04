//! Group-by operations for `DataFrame`.
//!
//! Grouping gives every row a dense group id: groups are numbered
//! `0..n_groups` in key order, and each row stores the id of its group (rows
//! with a null key belong to no group). Numeric keys are hashed as exact
//! total-order keys (see `utils::numeric_keys`), string keys as borrowed
//! `&str`, so no `String` is allocated per row. Aggregations are then one
//! sequential pass over the rows that updates one accumulator per group.
//!
//! Groups are emitted in deterministic key order (numerically for numeric
//! keys, NaN last; lexicographically by bytes for strings), and the key
//! column of aggregation results keeps the original column's data type.
//!
//! Values are accumulated in row order within each group, so results do not
//! depend on the number of groups or threads. `sum` and `mean` return
//! `Float64` columns (so `i64` sums above 2^53 lose precision). `min` and
//! `max` keep the aggregated column's data type and return null for groups
//! without a valid value.

use crate::utils::{ToF64, numeric_keys};
use crate::{DataFrame, RusticFramesError, Series, expected_array};
use ahash::AHashMap as HashMap;
use arrow::array::{Array, PrimitiveArray};
use arrow::datatypes::{ArrowPrimitiveType, DataType};
use std::hash::Hash;

/// Group id of rows whose key is null: they belong to no group.
const NO_GROUP: u32 = u32::MAX;

/// Dense group ids of the rows of a frame.
#[derive(Debug, Clone)]
struct Groups {
    /// Group of every row, numbered in key order; `NO_GROUP` for null keys.
    ids: Vec<u32>,
    /// First row of each group.
    firsts: Vec<usize>,
    /// Number of rows in each group.
    counts: Vec<usize>,
}

impl Groups {
    // Numbers the distinct keys in order of first appearance while hashing,
    // then renumbers them in key order, so ids follow the sorted keys.
    fn from_keys<K, I>(keys: I, len: usize) -> Result<Groups, RusticFramesError>
    where
        K: Hash + Eq + Ord + Copy,
        I: Iterator<Item = Option<K>>,
    {
        if len >= NO_GROUP as usize {
            return Err(RusticFramesError::OperationNotSupported(format!(
                "group_by supports fewer than {NO_GROUP} rows, got {len}"
            )));
        }
        let mut seen: HashMap<K, u32> = HashMap::new();
        let mut distinct: Vec<K> = Vec::new();
        let mut first_rows: Vec<usize> = Vec::new();
        let mut ids: Vec<u32> = Vec::with_capacity(len);
        for (row, key) in keys.enumerate() {
            let id = match key {
                None => NO_GROUP,
                Some(key) => *seen.entry(key).or_insert_with(|| {
                    distinct.push(key);
                    first_rows.push(row);
                    (distinct.len() - 1) as u32
                }),
            };
            ids.push(id);
        }
        drop(seen);

        // `order[rank]` is the first-appearance id of the group with that
        // rank in key order; `rank_of` is its inverse.
        let mut order: Vec<u32> = (0..distinct.len() as u32).collect();
        order.sort_unstable_by_key(|&id| distinct[id as usize]);
        let mut rank_of = vec![0u32; distinct.len()];
        for (rank, &id) in order.iter().enumerate() {
            rank_of[id as usize] = rank as u32;
        }
        let mut counts = vec![0usize; distinct.len()];
        for id in &mut ids {
            if *id != NO_GROUP {
                *id = rank_of[*id as usize];
                counts[*id as usize] += 1;
            }
        }
        let firsts = order.iter().map(|&id| first_rows[id as usize]).collect();
        Ok(Groups {
            ids,
            firsts,
            counts,
        })
    }

    fn len(&self) -> usize {
        self.firsts.len()
    }

    // Calls `f(group, row)` for every row that belongs to a group and holds
    // a valid value in `arr`, in row order.
    #[inline(always)]
    fn for_each_valid(&self, arr: &dyn Array, mut f: impl FnMut(usize, usize)) {
        match arr.nulls().filter(|n| n.null_count() > 0) {
            None => {
                for (row, &id) in self.ids.iter().enumerate() {
                    if id != NO_GROUP {
                        f(id as usize, row);
                    }
                }
            }
            Some(nulls) => {
                for (row, &id) in self.ids.iter().enumerate() {
                    if id != NO_GROUP && nulls.is_valid(row) {
                        f(id as usize, row);
                    }
                }
            }
        }
    }
}

// Per-group sums of the valid values, accumulated in f64 in row order.
fn group_sums<T>(groups: &Groups, arr: &PrimitiveArray<T>) -> Vec<f64>
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    groups.for_each_valid(arr, |g, row| sums[g] += values[row].to_f64());
    sums
}

// Per-group means of the valid values; NaN for a group without any.
fn group_means<T>(groups: &Groups, arr: &PrimitiveArray<T>) -> Vec<f64>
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

// The column's array as the concrete type `A`.
fn typed<A: Array + 'static>(col: &Series) -> Result<&A, RusticFramesError> {
    col.data()
        .as_any()
        .downcast_ref::<A>()
        .ok_or_else(|| expected_array(std::any::type_name::<A>()))
}

impl DataFrame {
    /// Groups rows by the values in a column.
    ///
    /// Returns a [`GroupedDataFrame`] that supports `count`, `sum`, `mean`,
    /// `min`, and `max` aggregation per group. Groups are emitted in
    /// deterministic key order. Returns an error for dtypes without
    /// grouping semantics.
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
        let group_col = self.select(column_name)?;
        let len = group_col.len();
        let is_numeric = matches!(
            group_col.dtype(),
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Date32
                | DataType::Date64
                | DataType::Timestamp(_, _)
                | DataType::Float32
                | DataType::Float64
                | DataType::Boolean
        );
        let groups = if is_numeric {
            let keys = numeric_keys(group_col)?;
            Groups::from_keys(keys.into_iter(), len)?
        } else if let Some(arr) = group_col
            .data()
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
        {
            Groups::from_keys(arr.iter(), len)?
        } else {
            // Remaining dtypes have no meaningful grouping semantics.
            return Err(RusticFramesError::OperationNotSupported(format!(
                "group_by not supported for {:?}",
                group_col.dtype()
            )));
        };
        Ok(GroupedDataFrame {
            dataframe: self.clone(),
            group_column: column_name.to_string(),
            groups,
        })
    }
}

/// A grouped `DataFrame` produced by [`DataFrame::group_by`].
///
/// Supports `count()`, `sum()`, `mean()`, `min()`, and `max()`
/// aggregation per group.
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
    /// Name of the column used as the grouping key.
    group_column: String,
    /// Dense group id of every row, in key order.
    groups: Groups,
}

// Aggregation kind for the shared group aggregation implementation.
#[derive(Clone, Copy)]
enum AggKind {
    Sum,
    Mean,
    Min,
    Max,
}

impl AggKind {
    fn name(self) -> &'static str {
        match self {
            AggKind::Sum => "sum",
            AggKind::Mean => "mean",
            AggKind::Min => "min",
            AggKind::Max => "max",
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            AggKind::Sum => "_sum",
            AggKind::Mean => "_mean",
            AggKind::Min => "_min",
            AggKind::Max => "_max",
        }
    }
}

impl GroupedDataFrame {
    // Builds the key column of an aggregation result by taking the first row
    // of each group from the original grouping column, preserving its data
    // type (and therefore its value formatting).
    fn key_series(&self) -> Result<Series, RusticFramesError> {
        let col = self.dataframe.select(&self.group_column)?;
        let idx = crate::utils::indices_to_u32(&self.groups.firsts)?;
        let arr = crate::utils::take_rows(col.data().as_ref(), &idx)?;
        Ok(col.with_data(arr))
    }

    // Returns the name for an aggregation output column, deduplicated
    // against the group key column name.
    fn agg_name(&self, base: &str) -> String {
        if base == self.group_column {
            format!("{}_agg", base)
        } else {
            base.to_string()
        }
    }

    // Typed min/max: picks the winning row of each group by exact native
    // comparison, then gathers those rows with `take`, so the result keeps
    // the column's dtype (no `i64` precision loss, dates stay dates) and
    // groups without a valid value become null.
    fn agg_extreme(&self, column_name: &str, is_max: bool) -> Result<DataFrame, RusticFramesError> {
        use arrow::datatypes::*;
        let agg_col = self.dataframe.select(column_name)?;
        macro_rules! pick {
            ($t:ty) => {{
                let arr = agg_col
                    .as_primitive::<PrimitiveArray<$t>>()
                    .ok_or_else(|| expected_array(stringify!($t)))?;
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
        let kind = if is_max { AggKind::Max } else { AggKind::Min };
        let name = self.agg_name(&format!("{}{}", column_name, kind.suffix()));
        let key_series = self.key_series()?;
        DataFrame::new(vec![key_series, agg_col.derived(&name, values)])
    }

    // Computes a numeric aggregation over each group and assembles the
    // result DataFrame with the typed key column.
    fn agg_series(&self, column_name: &str, kind: AggKind) -> Result<DataFrame, RusticFramesError> {
        use arrow::array::{Float32Array, Float64Array, Int32Array, Int64Array};
        let agg_col = self.dataframe.select(column_name)?;
        macro_rules! apply {
            ($f:ident) => {
                match agg_col.dtype() {
                    DataType::Int32 => $f(&self.groups, typed::<Int32Array>(agg_col)?),
                    DataType::Int64 => $f(&self.groups, typed::<Int64Array>(agg_col)?),
                    DataType::Float32 => $f(&self.groups, typed::<Float32Array>(agg_col)?),
                    DataType::Float64 => $f(&self.groups, typed::<Float64Array>(agg_col)?),
                    _ => {
                        return Err(RusticFramesError::OperationNotSupported(format!(
                            "{}() not supported for {:?}",
                            kind.name(),
                            agg_col.dtype()
                        )));
                    }
                }
            };
        }
        let out = match kind {
            AggKind::Sum => apply!(group_sums),
            AggKind::Mean => apply!(group_means),
            AggKind::Min | AggKind::Max => {
                return self.agg_extreme(column_name, matches!(kind, AggKind::Max));
            }
        };
        let key_series = self.key_series()?;
        let name = self.agg_name(&format!("{}{}", column_name, kind.suffix()));
        let agg_series = Series::from(name.as_str(), out);
        DataFrame::new(vec![key_series, agg_series])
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
        let counts: Vec<i64> = self.groups.counts.iter().map(|&c| c as i64).collect();
        let key_series = self.key_series()?;
        let count_name = self.agg_name("count");
        let count_series = Series::from(count_name.as_str(), counts);
        DataFrame::new(vec![key_series, count_series])
    }

    /// Computes the sum of a numeric column for each group.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    /// The result column is always `Float64`.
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
    /// // a=40, b=20
    /// assert_eq!(result.shape().0, 2);
    /// ```
    pub fn sum(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.agg_series(column_name, AggKind::Sum)
    }

    /// Computes the arithmetic mean of a numeric column for each group.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    /// The result column is always `Float64`.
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
        self.agg_series(column_name, AggKind::Mean)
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
        self.agg_series(column_name, AggKind::Min)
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
        self.agg_series(column_name, AggKind::Max)
    }
}
