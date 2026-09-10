//! Group-by operations for `DataFrame`.
//!
//! Grouping uses a dual-HashMap strategy: numeric key types are converted
//! to total-order `u64` keys (f64 domain — see [`crate::utils::numeric_keys`])
//! for use in an `AHashMap<u64, Vec<usize>>`, while string keys use
//! `AHashMap<String, Vec<usize>>`. This avoids allocating a `String` for
//! every row in the common numeric-key case.
//!
//! Groups are emitted in deterministic key order (numerically for numeric
//! keys, lexicographically for strings), and the key column of aggregation
//! results keeps the original column's data type.
//!
//! Aggregations (`sum`, `mean`, `min`, `max`) always return `Float64`
//! columns, which means `i64` values above 2^53 lose precision.

use crate::utils::{ToF64, numeric_keys};
use crate::{DataFrame, RusticFramesError, Series, expected_array};
use ahash::AHashMap as HashMap;
use arrow::array::{Array, PrimitiveArray};
use arrow::datatypes::{ArrowPrimitiveType, DataType};

/// Minimum number of groups for the parallel aggregation path to kick in
/// (`rayon` feature). Below this, the sequential loop runs instead.
#[cfg(feature = "rayon")]
const PAR_GROUPS: usize = 1024;

// Sums the values at `indices` of a primitive array, skipping nulls.
// The result is accumulated in f64, matching the documented API contract.
fn group_sum<T>(arr: &PrimitiveArray<T>, indices: &[usize]) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let mut sum = 0.0f64;
    for &idx in indices {
        if arr.is_valid(idx) {
            sum += arr.value(idx).to_f64();
        }
    }
    sum
}

// Mean of the values at `indices`, skipping nulls. Returns NaN for an
// empty (or all-null) group.
fn group_mean<T>(arr: &PrimitiveArray<T>, indices: &[usize]) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &idx in indices {
        if arr.is_valid(idx) {
            sum += arr.value(idx).to_f64();
            count += 1;
        }
    }
    if count > 0 {
        sum / count as f64
    } else {
        f64::NAN
    }
}

// Minimum of the values at `indices`, skipping nulls and NaN values.
// Returns NaN for an empty (or all-null/all-NaN) group.
fn group_min<T>(arr: &PrimitiveArray<T>, indices: &[usize]) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let mut val = f64::INFINITY;
    let mut has_valid = false;
    for &idx in indices {
        if arr.is_valid(idx) {
            let v = arr.value(idx).to_f64();
            if v.is_nan() {
                continue;
            }
            if v < val {
                val = v;
            }
            has_valid = true;
        }
    }
    if has_valid { val } else { f64::NAN }
}

// Maximum of the values at `indices`, skipping nulls and NaN values.
// Returns NaN for an empty (or all-null/all-NaN) group.
fn group_max<T>(arr: &PrimitiveArray<T>, indices: &[usize]) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: ToF64 + Copy,
{
    let mut val = f64::NEG_INFINITY;
    let mut has_valid = false;
    for &idx in indices {
        if arr.is_valid(idx) {
            let v = arr.value(idx).to_f64();
            if v.is_nan() {
                continue;
            }
            if v > val {
                val = v;
            }
            has_valid = true;
        }
    }
    if has_valid { val } else { f64::NAN }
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
        if is_numeric {
            let keys = numeric_keys(group_col)?;
            let mut groups: HashMap<u64, Vec<usize>> = HashMap::with_capacity(len);
            for (i, key) in keys.iter().enumerate() {
                if let Some(k) = key {
                    groups.entry(*k).or_default().push(i);
                }
            }
            Ok(GroupedDataFrame {
                dataframe: self.clone(),
                group_column: column_name.to_string(),
                int_groups: Some(groups),
                str_groups: HashMap::new(),
            })
        } else if let Some(arr) = group_col
            .data()
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
        {
            // Borrow the &str keys from the array and materialize owned
            // Strings only for the distinct group keys.
            let mut borrowed: HashMap<&str, Vec<usize>> = HashMap::with_capacity(len);
            for i in 0..len {
                if arr.is_valid(i) {
                    borrowed.entry(arr.value(i)).or_default().push(i);
                }
            }
            let str_groups: HashMap<String, Vec<usize>> = borrowed
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            Ok(GroupedDataFrame {
                dataframe: self.clone(),
                group_column: column_name.to_string(),
                int_groups: None,
                str_groups,
            })
        } else {
            // Remaining dtypes have no meaningful grouping semantics.
            Err(RusticFramesError::OperationNotSupported(format!(
                "group_by not supported for {:?}",
                group_col.dtype()
            )))
        }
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
    /// Groups keyed by total-order u64 (numeric/date types). `None` when
    /// grouping by string column.
    int_groups: Option<HashMap<u64, Vec<usize>>>,
    /// Groups keyed by String (Utf8 columns or fallback for untyped keys).
    str_groups: HashMap<String, Vec<usize>>,
}

// Helper macro: iterates over both group types (`int_groups` and `str_groups`)
// in deterministic key order (numeric keys ascending, strings lexicographic),
// pushing the first row index of each group into a `Vec<usize>` and executing
// `$body` for each `(indices)` group.
//
// Parameters:
//   $self:         the `GroupedDataFrame`
//   $indices_name: variable name bound to `&Vec<usize>` indices in `$body`
//   $body:         block executed once per group
macro_rules! for_each_group {
    ($self:ident, $indices_name:ident, $body:block) => {{
        let entries = $self.sorted_group_indices();
        let mut firsts = Vec::with_capacity(entries.len());
        for $indices_name in entries {
            firsts.push($indices_name[0]);
            $body
        }
        firsts
    }};
}

// Helper macro: resolves the aggregation column to a typed primitive array
// once (outside the group loop), then applies `$agg_fn` per group. With the
// `rayon` feature enabled and enough groups, the groups are processed in
// parallel and the results are reassembled in deterministic key order.
macro_rules! group_agg {
    ($self:ident, $agg_col:expr, $array_ty:ty, $out:ident, $agg_fn:path) => {{
        let arr = $agg_col
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        #[cfg(feature = "rayon")]
        {
            if let Some((firsts, results)) = $self.par_agg(arr, $agg_fn) {
                $out = results;
                firsts
            } else {
                for_each_group!($self, indices, {
                    $out.push($agg_fn(arr, indices));
                })
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            for_each_group!($self, indices, {
                $out.push($agg_fn(arr, indices));
            })
        }
    }};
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
    /// Returns the number of groups.
    fn group_count(&self) -> usize {
        self.int_groups
            .as_ref()
            .map_or(self.str_groups.len(), |m| m.len())
    }

    // Builds the key column of an aggregation result by taking the first row
    // of each group from the original grouping column, preserving its data
    // type (and therefore its value formatting).
    fn key_series(&self, first_indices: &[usize]) -> Result<Series, RusticFramesError> {
        let col = self.dataframe.select(&self.group_column)?;
        let idx = crate::utils::indices_to_u32(first_indices)?;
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

    // Returns the group index lists in deterministic key order (numeric keys
    // ascending, strings lexicographic), matching the `for_each_group` order.
    fn sorted_group_indices(&self) -> Vec<&Vec<usize>> {
        if let Some(ig) = &self.int_groups {
            let mut entries: Vec<(u64, &Vec<usize>)> = ig.iter().map(|(k, v)| (*k, v)).collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            entries.into_iter().map(|(_, v)| v).collect()
        } else {
            let mut entries: Vec<(&String, &Vec<usize>)> = self.str_groups.iter().collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            entries.into_iter().map(|(_, v)| v).collect()
        }
    }

    // The sorted group entries when there are enough of them for the
    // parallel path; `None` otherwise.
    #[cfg(feature = "rayon")]
    fn par_entries(&self) -> Option<Vec<&Vec<usize>>> {
        let entries = self.sorted_group_indices();
        if entries.len() < PAR_GROUPS {
            None
        } else {
            Some(entries)
        }
    }

    // Parallel aggregation over the groups. Returns `None` when there are
    // fewer than `PAR_GROUPS` groups, signalling the caller to fall back to
    // the sequential loop. The indexed collect preserves the deterministic
    // key order of the input entries.
    #[cfg(feature = "rayon")]
    fn par_agg<T, F>(
        &self,
        arr: &PrimitiveArray<T>,
        agg: F,
    ) -> Option<(Vec<usize>, Vec<f64>)>
    where
        T: ArrowPrimitiveType,
        T::Native: ToF64 + Copy,
        F: Fn(&PrimitiveArray<T>, &[usize]) -> f64 + Sync,
    {
        use rayon::prelude::*;
        let entries = self.par_entries()?;
        let pairs: Vec<(usize, f64)> = entries
            .par_iter()
            .map(|indices| (indices[0], agg(arr, indices)))
            .collect();
        let (firsts, results) = pairs.into_iter().unzip();
        Some((firsts, results))
    }

    // Parallel count over the groups. Same `None` signalling convention as
    // `par_agg`.
    #[cfg(feature = "rayon")]
    fn par_group_count(&self) -> Option<Vec<(usize, i64)>> {
        use rayon::prelude::*;
        let entries = self.par_entries()?;
        Some(
            entries
                .par_iter()
                .map(|indices| (indices[0], indices.len() as i64))
                .collect(),
        )
    }

    // Computes a numeric aggregation over each group and assembles the
    // result DataFrame with the typed key column.
    fn agg_series(&self, column_name: &str, kind: AggKind) -> Result<DataFrame, RusticFramesError> {
        let agg_col = self.dataframe.select(column_name)?;
        let mut out: Vec<f64> = Vec::with_capacity(self.group_count());
        macro_rules! unsupported {
            () => {{
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "{}() not supported for {:?}",
                    kind.name(),
                    agg_col.dtype()
                )));
            }};
        }
        let firsts = match kind {
            AggKind::Sum => match agg_col.dtype() {
                DataType::Int32 => {
                    group_agg!(self, agg_col, arrow::array::Int32Array, out, group_sum)
                }
                DataType::Int64 => {
                    group_agg!(self, agg_col, arrow::array::Int64Array, out, group_sum)
                }
                DataType::Float32 => {
                    group_agg!(self, agg_col, arrow::array::Float32Array, out, group_sum)
                }
                DataType::Float64 => {
                    group_agg!(self, agg_col, arrow::array::Float64Array, out, group_sum)
                }
                _ => unsupported!(),
            },
            AggKind::Mean => match agg_col.dtype() {
                DataType::Int32 => {
                    group_agg!(self, agg_col, arrow::array::Int32Array, out, group_mean)
                }
                DataType::Int64 => {
                    group_agg!(self, agg_col, arrow::array::Int64Array, out, group_mean)
                }
                DataType::Float32 => {
                    group_agg!(self, agg_col, arrow::array::Float32Array, out, group_mean)
                }
                DataType::Float64 => {
                    group_agg!(self, agg_col, arrow::array::Float64Array, out, group_mean)
                }
                _ => unsupported!(),
            },
            AggKind::Min => match agg_col.dtype() {
                DataType::Int32 => {
                    group_agg!(self, agg_col, arrow::array::Int32Array, out, group_min)
                }
                DataType::Int64 => {
                    group_agg!(self, agg_col, arrow::array::Int64Array, out, group_min)
                }
                DataType::Float32 => {
                    group_agg!(self, agg_col, arrow::array::Float32Array, out, group_min)
                }
                DataType::Float64 => {
                    group_agg!(self, agg_col, arrow::array::Float64Array, out, group_min)
                }
                DataType::Date32 => {
                    group_agg!(self, agg_col, arrow::array::Date32Array, out, group_min)
                }
                DataType::Date64 => {
                    group_agg!(self, agg_col, arrow::array::Date64Array, out, group_min)
                }
                DataType::Timestamp(unit, _) => match unit {
                    arrow::datatypes::TimeUnit::Second => {
                        group_agg!(
                            self,
                            agg_col,
                            arrow::array::TimestampSecondArray,
                            out,
                            group_min
                        )
                    }
                    arrow::datatypes::TimeUnit::Millisecond => group_agg!(
                        self,
                        agg_col,
                        arrow::array::TimestampMillisecondArray,
                        out,
                        group_min
                    ),
                    arrow::datatypes::TimeUnit::Microsecond => group_agg!(
                        self,
                        agg_col,
                        arrow::array::TimestampMicrosecondArray,
                        out,
                        group_min
                    ),
                    arrow::datatypes::TimeUnit::Nanosecond => group_agg!(
                        self,
                        agg_col,
                        arrow::array::TimestampNanosecondArray,
                        out,
                        group_min
                    ),
                },
                _ => unsupported!(),
            },
            AggKind::Max => match agg_col.dtype() {
                DataType::Int32 => {
                    group_agg!(self, agg_col, arrow::array::Int32Array, out, group_max)
                }
                DataType::Int64 => {
                    group_agg!(self, agg_col, arrow::array::Int64Array, out, group_max)
                }
                DataType::Float32 => {
                    group_agg!(self, agg_col, arrow::array::Float32Array, out, group_max)
                }
                DataType::Float64 => {
                    group_agg!(self, agg_col, arrow::array::Float64Array, out, group_max)
                }
                DataType::Date32 => {
                    group_agg!(self, agg_col, arrow::array::Date32Array, out, group_max)
                }
                DataType::Date64 => {
                    group_agg!(self, agg_col, arrow::array::Date64Array, out, group_max)
                }
                DataType::Timestamp(unit, _) => match unit {
                    arrow::datatypes::TimeUnit::Second => {
                        group_agg!(
                            self,
                            agg_col,
                            arrow::array::TimestampSecondArray,
                            out,
                            group_max
                        )
                    }
                    arrow::datatypes::TimeUnit::Millisecond => group_agg!(
                        self,
                        agg_col,
                        arrow::array::TimestampMillisecondArray,
                        out,
                        group_max
                    ),
                    arrow::datatypes::TimeUnit::Microsecond => group_agg!(
                        self,
                        agg_col,
                        arrow::array::TimestampMicrosecondArray,
                        out,
                        group_max
                    ),
                    arrow::datatypes::TimeUnit::Nanosecond => group_agg!(
                        self,
                        agg_col,
                        arrow::array::TimestampNanosecondArray,
                        out,
                        group_max
                    ),
                },
                _ => unsupported!(),
            },
        };
        let key_series = self.key_series(&firsts)?;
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
        let mut counts: Vec<i64> = Vec::with_capacity(self.group_count());
        let firsts = {
            #[cfg(feature = "rayon")]
            {
                if let Some(pairs) = self.par_group_count() {
                    let (firsts, cnts): (Vec<usize>, Vec<i64>) = pairs.into_iter().unzip();
                    counts = cnts;
                    firsts
                } else {
                    for_each_group!(self, indices, {
                        counts.push(indices.len() as i64);
                    })
                }
            }
            #[cfg(not(feature = "rayon"))]
            {
                for_each_group!(self, indices, {
                    counts.push(indices.len() as i64);
                })
            }
        };
        let key_series = self.key_series(&firsts)?;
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
    /// Supports all numeric and date types. NaN values are ignored; returns
    /// `f64::NAN` for groups with no valid values. The result column is always `Float64`.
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
    /// Supports all numeric and date types. NaN values are ignored; returns
    /// `f64::NAN` for groups with no valid values. The result column is always `Float64`.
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
