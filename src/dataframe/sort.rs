//! Column-based sorting for `DataFrame`.
//!
//! With the `rayon` feature enabled, sorting key sets longer than
//! `PAR_MIN_LEN` (65 536 elements) uses a parallel sort.

use crate::expected_array;
use crate::{DataFrame, RusticFramesError};
use arrow::array::Array;
use std::cmp::Ordering;

// Comparator helper: nulls always sort first, in both directions.
fn cmp_nulls_first<K: Ord>(a: &Option<K>, b: &Option<K>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => x.cmp(y),
    }
}

// Descending variant: values compare reversed, but nulls still sort first.
fn cmp_nulls_first_desc<K: Ord>(a: &Option<K>, b: &Option<K>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => y.cmp(x),
    }
}

// Sorts the keyed pairs with the given comparator, using the parallel sort
// for large key sets when the `rayon` feature is enabled.
#[cfg(feature = "rayon")]
fn sort_keyed_by<K: Send + Sync>(
    keyed: &mut [(Option<K>, usize)],
    cmp: impl Fn(&(Option<K>, usize), &(Option<K>, usize)) -> Ordering + Sync,
) {
    if keyed.len() >= crate::utils::PAR_MIN_LEN {
        use rayon::prelude::*;
        keyed.par_sort_unstable_by(cmp);
    } else {
        keyed.sort_unstable_by(cmp);
    }
}

#[cfg(not(feature = "rayon"))]
fn sort_keyed_by<K: Send + Sync>(
    keyed: &mut [(Option<K>, usize)],
    cmp: impl Fn(&(Option<K>, usize), &(Option<K>, usize)) -> Ordering,
) {
    keyed.sort_unstable_by(cmp);
}

// Sorts `(key, index)` pairs ascending. The keys are extracted in a single
// O(n) pass, so the O(n log n) comparisons never touch the source array.
fn sort_keyed_asc<K: Ord + Send + Sync>(mut keyed: Vec<(Option<K>, usize)>) -> Vec<usize> {
    sort_keyed_by(&mut keyed, |a, b| cmp_nulls_first(&a.0, &b.0));
    keyed.into_iter().map(|(_, i)| i).collect()
}

fn sort_keyed_desc<K: Ord + Send + Sync>(mut keyed: Vec<(Option<K>, usize)>) -> Vec<usize> {
    sort_keyed_by(&mut keyed, |a, b| cmp_nulls_first_desc(&a.0, &b.0));
    keyed.into_iter().map(|(_, i)| i).collect()
}

// Total-order comparison for float keys (f32/f64), giving NaN a
// deterministic position after all real values.
trait TotalCmp {
    fn total_cmp(&self, other: &Self) -> Ordering;
}

impl TotalCmp for f32 {
    fn total_cmp(&self, other: &Self) -> Ordering {
        f32::total_cmp(self, other)
    }
}

impl TotalCmp for f64 {
    fn total_cmp(&self, other: &Self) -> Ordering {
        f64::total_cmp(self, other)
    }
}

fn sort_keyed_float_asc<F: TotalCmp + Copy + Send + Sync>(
    mut keyed: Vec<(Option<F>, usize)>,
) -> Vec<usize> {
    sort_keyed_by(&mut keyed, |a, b| match (&a.0, &b.0) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => x.total_cmp(y),
    });
    keyed.into_iter().map(|(_, i)| i).collect()
}

fn sort_keyed_float_desc<F: TotalCmp + Copy + Send + Sync>(
    mut keyed: Vec<(Option<F>, usize)>,
) -> Vec<usize> {
    sort_keyed_by(&mut keyed, |a, b| match (&a.0, &b.0) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => y.total_cmp(x),
    });
    keyed.into_iter().map(|(_, i)| i).collect()
}

// Precomputes `(key, index)` pairs for an integer/date array and sorts them
// with nulls always first, in both directions.
//
// Parameters:
//   $sort_col:  the `&Series` being sorted
//   $array_ty:  the concrete Arrow array type (e.g. `Int32Array`)
//   $label:     human-readable type name for error messages
//   $ascending: `true` for smallest-first, `false` for largest-first
macro_rules! sort_keys_ord {
    ($sort_col:expr, $array_ty:ty, $label:expr, $ascending:expr) => {{
        let arr = $sort_col
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array($label))?;
        let keyed: Vec<(Option<_>, usize)> = (0..arr.len())
            .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
            .collect();
        if $ascending {
            sort_keyed_asc(keyed)
        } else {
            sort_keyed_desc(keyed)
        }
    }};
}

// Same key-precompute strategy for float columns, comparing with total_cmp.
macro_rules! sort_keys_float {
    ($sort_col:expr, $array_ty:ty, $label:expr, $ascending:expr) => {{
        let arr = $sort_col
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array($label))?;
        let keyed: Vec<(Option<_>, usize)> = (0..arr.len())
            .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
            .collect();
        if $ascending {
            sort_keyed_float_asc(keyed)
        } else {
            sort_keyed_float_desc(keyed)
        }
    }};
}

impl DataFrame {
    /// Sorts the `DataFrame` by a column. Set `ascending: true` for
    /// smallest-first, `false` for largest-first. Null values always sort
    /// first, regardless of direction.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("val", vec![3i32, 1, 2]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let sorted = df.sort_by("val", true).unwrap();
    /// let row = sorted.row(0).unwrap();
    /// assert_eq!(row[0], "1");
    /// ```
    pub fn sort_by(
        &self,
        column_name: &str,
        ascending: bool,
    ) -> Result<DataFrame, RusticFramesError> {
        let sort_col = self.select(column_name)?;

        let indices: Vec<usize> = match sort_col.dtype() {
            arrow::datatypes::DataType::Int32 => {
                sort_keys_ord!(sort_col, arrow::array::Int32Array, "Int32Array", ascending)
            }
            arrow::datatypes::DataType::Int64 => {
                sort_keys_ord!(sort_col, arrow::array::Int64Array, "Int64Array", ascending)
            }
            arrow::datatypes::DataType::Float32 => {
                sort_keys_float!(
                    sort_col,
                    arrow::array::Float32Array,
                    "Float32Array",
                    ascending
                )
            }
            arrow::datatypes::DataType::Float64 => {
                sort_keys_float!(
                    sort_col,
                    arrow::array::Float64Array,
                    "Float64Array",
                    ascending
                )
            }
            arrow::datatypes::DataType::Utf8 => {
                let arr = sort_col
                    .data()
                    .as_any()
                    .downcast_ref::<arrow::array::StringArray>()
                    .ok_or_else(|| expected_array("StringArray"))?;

                let keyed: Vec<(Option<&str>, usize)> = (0..arr.len())
                    .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
                    .collect();
                if ascending {
                    sort_keyed_asc(keyed)
                } else {
                    sort_keyed_desc(keyed)
                }
            }
            arrow::datatypes::DataType::Date32 => {
                sort_keys_ord!(
                    sort_col,
                    arrow::array::Date32Array,
                    "Date32Array",
                    ascending
                )
            }
            arrow::datatypes::DataType::Date64 => {
                sort_keys_ord!(
                    sort_col,
                    arrow::array::Date64Array,
                    "Date64Array",
                    ascending
                )
            }
            arrow::datatypes::DataType::Timestamp(unit, _) => match unit {
                arrow::datatypes::TimeUnit::Second => {
                    sort_keys_ord!(
                        sort_col,
                        arrow::array::TimestampSecondArray,
                        "TimestampSecondArray",
                        ascending
                    )
                }
                arrow::datatypes::TimeUnit::Millisecond => {
                    sort_keys_ord!(
                        sort_col,
                        arrow::array::TimestampMillisecondArray,
                        "TimestampMillisecondArray",
                        ascending
                    )
                }
                arrow::datatypes::TimeUnit::Microsecond => {
                    sort_keys_ord!(
                        sort_col,
                        arrow::array::TimestampMicrosecondArray,
                        "TimestampMicrosecondArray",
                        ascending
                    )
                }
                arrow::datatypes::TimeUnit::Nanosecond => {
                    sort_keys_ord!(
                        sort_col,
                        arrow::array::TimestampNanosecondArray,
                        "TimestampNanosecondArray",
                        ascending
                    )
                }
            },
            arrow::datatypes::DataType::Boolean => {
                let arr = sort_col
                    .as_primitive::<arrow::array::BooleanArray>()
                    .ok_or_else(|| expected_array("BooleanArray"))?;
                let keyed: Vec<(Option<bool>, usize)> = (0..arr.len())
                    .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
                    .collect();
                if ascending {
                    sort_keyed_asc(keyed)
                } else {
                    sort_keyed_desc(keyed)
                }
            }
            _ => {
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "Sorting not supported for {:?}",
                    sort_col.dtype()
                )));
            }
        };

        let index_array = crate::utils::indices_to_u32(&indices)?;
        let mut sorted_columns = Vec::with_capacity(self.columns.len());
        for series in &self.columns {
            let built = crate::utils::take_rows(series.data().as_ref(), &index_array)?;
            sorted_columns.push(series.with_data(built));
        }

        DataFrame::new(sorted_columns)
    }

    /// Sorts the `DataFrame` by a column in ascending order (smallest first).
    /// Null values always sort first, regardless of direction.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let s = Series::from("val", vec![3i32, 1, 2]);
    /// let df = DataFrame::new(vec![s]).unwrap();
    /// let sorted = df.sort_by_asc("val").unwrap();
    /// let row = sorted.row(0).unwrap();
    /// assert_eq!(row[0], "1");
    /// ```
    pub fn sort_by_asc(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.sort_by(column_name, true)
    }

    /// Sorts the `DataFrame` by a column in descending order (largest first).
    /// Null values always sort first, regardless of direction.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let s = Series::from("val", vec![3i32, 1, 2]);
    /// let df = DataFrame::new(vec![s]).unwrap();
    /// let sorted = df.sort_by_desc("val").unwrap();
    /// let row = sorted.row(0).unwrap();
    /// assert_eq!(row[0], "3");
    /// ```
    pub fn sort_by_desc(&self, column_name: &str) -> Result<DataFrame, RusticFramesError> {
        self.sort_by(column_name, false)
    }

    /// Sorts the `DataFrame` by several columns at once.
    ///
    /// `by` lists `(column, ascending)` pairs. The first pair decides the
    /// order, later pairs break ties, and rows equal on every key keep
    /// their original order (the sort is stable). Each column follows the
    /// same conventions as [`DataFrame::sort_by`]: nulls sort first in both
    /// directions (pandas' default is `na_position="last"`; this is a known
    /// deviation), and floats are ordered with `total_cmp`, so `-0.0` sorts
    /// before `0.0` and NaN after every number.
    ///
    /// `sort_by(c, asc)` is equivalent to `sort_by_columns(&[(c, asc)])`.
    ///
    /// Returns an error if `by` is empty
    /// ([`RusticFramesError::OperationNotSupported`]), names a column that
    /// does not exist ([`RusticFramesError::ColumnNotFound`]), or names a
    /// column of a type `sort_by` does not support.
    pub fn sort_by_columns(&self, _by: &[(&str, bool)]) -> Result<DataFrame, RusticFramesError> {
        todo!("M0: multi-column sort")
    }
}
