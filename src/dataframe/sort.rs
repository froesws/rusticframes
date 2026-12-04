//! Column-based sorting for `DataFrame`.
//!
//! With the `rayon` feature enabled, sorting key sets longer than
//! `PAR_MIN_LEN` (65 536 elements) uses a parallel sort.

use crate::Series;
use crate::expected_array;
use crate::{DataFrame, RusticFramesError};
use arrow::array::Array;
use arrow::datatypes::{DataType, TimeUnit};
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

// Sorts `items` unstably, in parallel for large inputs when the `rayon`
// feature is enabled. The comparators used here are total orders, so the
// result never depends on the algorithm or the thread count.
#[cfg(feature = "rayon")]
fn par_sort_by<T: Send>(items: &mut [T], cmp: impl Fn(&T, &T) -> Ordering + Sync) {
    if items.len() >= crate::utils::PAR_MIN_LEN {
        use rayon::prelude::*;
        items.par_sort_unstable_by(cmp);
    } else {
        items.sort_unstable_by(cmp);
    }
}

#[cfg(not(feature = "rayon"))]
fn par_sort_by<T: Send>(items: &mut [T], cmp: impl Fn(&T, &T) -> Ordering + Sync) {
    items.sort_unstable_by(cmp);
}

// The result of sorting one column: the row order, and optionally a rank per
// row (`ranks[row]`). Ranks are 0 for nulls and otherwise count the distinct
// keys below the row's key, starting at 1, so equal keys share a rank and
// ranks compare exactly like the keys in the requested direction.
struct Sorted {
    order: Vec<usize>,
    ranks: Vec<u32>,
}

// Sorts `(key, row)` pairs with `cmp` on the keys. Rows with equal keys are
// ordered by row number, which makes the order total and the sort stable.
// The keys are extracted in a single O(n) pass, so the O(n log n)
// comparisons never touch the source array.
fn sort_keyed_by<K: Send + Sync>(
    mut keyed: Vec<(Option<K>, usize)>,
    cmp: impl Fn(&Option<K>, &Option<K>) -> Ordering + Sync,
    want_ranks: bool,
) -> Sorted {
    par_sort_by(&mut keyed, |a, b| cmp(&a.0, &b.0).then(a.1.cmp(&b.1)));
    let mut ranks = Vec::new();
    if want_ranks {
        ranks = vec![0u32; keyed.len()];
        let mut rank = 0u32;
        for (j, (key, row)) in keyed.iter().enumerate() {
            if key.is_some() {
                if j == 0 || cmp(&keyed[j - 1].0, key) != Ordering::Equal {
                    rank += 1;
                }
                ranks[*row] = rank;
            }
        }
    }
    Sorted {
        order: keyed.into_iter().map(|(_, i)| i).collect(),
        ranks,
    }
}

fn sort_keyed_asc<K: Ord + Send + Sync>(keyed: Vec<(Option<K>, usize)>, ranks: bool) -> Sorted {
    sort_keyed_by(keyed, cmp_nulls_first, ranks)
}

fn sort_keyed_desc<K: Ord + Send + Sync>(keyed: Vec<(Option<K>, usize)>, ranks: bool) -> Sorted {
    sort_keyed_by(keyed, cmp_nulls_first_desc, ranks)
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
    keyed: Vec<(Option<F>, usize)>,
    ranks: bool,
) -> Sorted {
    let cmp = |a: &Option<F>, b: &Option<F>| match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => x.total_cmp(y),
    };
    sort_keyed_by(keyed, cmp, ranks)
}

fn sort_keyed_float_desc<F: TotalCmp + Copy + Send + Sync>(
    keyed: Vec<(Option<F>, usize)>,
    ranks: bool,
) -> Sorted {
    let cmp = |a: &Option<F>, b: &Option<F>| match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => y.total_cmp(x),
    };
    sort_keyed_by(keyed, cmp, ranks)
}

// Precomputes `(key, index)` pairs for an integer/date array and sorts them
// with nulls always first, in both directions.
//
// Parameters:
//   $sort_col:  the `&Series` being sorted
//   $array_ty:  the concrete Arrow array type (e.g. `Int32Array`)
//   $label:     human-readable type name for error messages
//   $ascending: `true` for smallest-first, `false` for largest-first
//   $ranks:     whether to also compute per-row ranks
macro_rules! sort_keys_ord {
    ($sort_col:expr, $array_ty:ty, $label:expr, $ascending:expr, $ranks:expr) => {{
        let arr = $sort_col
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array($label))?;
        let keyed: Vec<(Option<_>, usize)> = (0..arr.len())
            .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
            .collect();
        if $ascending {
            sort_keyed_asc(keyed, $ranks)
        } else {
            sort_keyed_desc(keyed, $ranks)
        }
    }};
}

// Same key-precompute strategy for float columns, comparing with total_cmp.
macro_rules! sort_keys_float {
    ($sort_col:expr, $array_ty:ty, $label:expr, $ascending:expr, $ranks:expr) => {{
        let arr = $sort_col
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array($label))?;
        let keyed: Vec<(Option<_>, usize)> = (0..arr.len())
            .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
            .collect();
        if $ascending {
            sort_keyed_float_asc(keyed, $ranks)
        } else {
            sort_keyed_float_desc(keyed, $ranks)
        }
    }};
}

fn unsupported(dtype: &arrow::datatypes::DataType) -> RusticFramesError {
    RusticFramesError::OperationNotSupported(format!("Sorting not supported for {dtype:?}"))
}

// Sorts one column, nulls first, with row order breaking ties.
fn sort_column(
    sort_col: &Series,
    ascending: bool,
    ranks: bool,
) -> Result<Sorted, RusticFramesError> {
    Ok(match sort_col.dtype() {
        DataType::Int32 => {
            sort_keys_ord!(
                sort_col,
                arrow::array::Int32Array,
                "Int32Array",
                ascending,
                ranks
            )
        }
        DataType::Int64 => {
            sort_keys_ord!(
                sort_col,
                arrow::array::Int64Array,
                "Int64Array",
                ascending,
                ranks
            )
        }
        DataType::Float32 => {
            sort_keys_float!(
                sort_col,
                arrow::array::Float32Array,
                "Float32Array",
                ascending,
                ranks
            )
        }
        DataType::Float64 => {
            sort_keys_float!(
                sort_col,
                arrow::array::Float64Array,
                "Float64Array",
                ascending,
                ranks
            )
        }
        DataType::Utf8 => {
            let arr = sort_col
                .data()
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .ok_or_else(|| expected_array("StringArray"))?;

            let keyed: Vec<(Option<&str>, usize)> = (0..arr.len())
                .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
                .collect();
            if ascending {
                sort_keyed_asc(keyed, ranks)
            } else {
                sort_keyed_desc(keyed, ranks)
            }
        }
        DataType::Date32 => {
            sort_keys_ord!(
                sort_col,
                arrow::array::Date32Array,
                "Date32Array",
                ascending,
                ranks
            )
        }
        DataType::Date64 => {
            sort_keys_ord!(
                sort_col,
                arrow::array::Date64Array,
                "Date64Array",
                ascending,
                ranks
            )
        }
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => sort_keys_ord!(
                sort_col,
                arrow::array::TimestampSecondArray,
                "TimestampSecondArray",
                ascending,
                ranks
            ),
            TimeUnit::Millisecond => sort_keys_ord!(
                sort_col,
                arrow::array::TimestampMillisecondArray,
                "TimestampMillisecondArray",
                ascending,
                ranks
            ),
            TimeUnit::Microsecond => sort_keys_ord!(
                sort_col,
                arrow::array::TimestampMicrosecondArray,
                "TimestampMicrosecondArray",
                ascending,
                ranks
            ),
            TimeUnit::Nanosecond => sort_keys_ord!(
                sort_col,
                arrow::array::TimestampNanosecondArray,
                "TimestampNanosecondArray",
                ascending,
                ranks
            ),
        },
        DataType::Boolean => {
            let arr = sort_col
                .as_primitive::<arrow::array::BooleanArray>()
                .ok_or_else(|| expected_array("BooleanArray"))?;
            let keyed: Vec<(Option<bool>, usize)> = (0..arr.len())
                .map(|i| (arr.is_valid(i).then(|| arr.value(i)), i))
                .collect();
            if ascending {
                sort_keyed_asc(keyed, ranks)
            } else {
                sort_keyed_desc(keyed, ranks)
            }
        }
        other => return Err(unsupported(other)),
    })
}

// Compares two rows of one column in the `sort_by` order, without
// precomputing anything: nulls first, then the values, reversed for
// descending. Used by `top_k`, which looks at each row only a few times.
type RowCmp<'a> = Box<dyn Fn(usize, usize) -> Ordering + Sync + 'a>;

fn cmp_row_values(
    a_valid: bool,
    b_valid: bool,
    ascending: bool,
    values: impl FnOnce() -> Ordering,
) -> Ordering {
    match (a_valid, b_valid) {
        (false, false) => Ordering::Equal,
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        (true, true) if ascending => values(),
        (true, true) => values().reverse(),
    }
}

// Builds a `RowCmp` over a primitive array; `$cmp` compares two values
// (`Ord::cmp`, or `total_cmp` for floats).
macro_rules! row_cmp_primitive {
    ($col:expr, $array_ty:ty, $label:expr, $ascending:expr, $cmp:path) => {{
        let arr = $col
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array($label))?;
        let ascending = $ascending;
        Box::new(move |a: usize, b: usize| {
            cmp_row_values(arr.is_valid(a), arr.is_valid(b), ascending, || {
                $cmp(&arr.value(a), &arr.value(b))
            })
        }) as RowCmp<'_>
    }};
}

fn row_cmp(col: &Series, ascending: bool) -> Result<RowCmp<'_>, RusticFramesError> {
    use arrow::array::*;
    Ok(match col.dtype() {
        DataType::Int32 => row_cmp_primitive!(col, Int32Array, "Int32Array", ascending, Ord::cmp),
        DataType::Int64 => row_cmp_primitive!(col, Int64Array, "Int64Array", ascending, Ord::cmp),
        DataType::Float32 => {
            row_cmp_primitive!(col, Float32Array, "Float32Array", ascending, f32::total_cmp)
        }
        DataType::Float64 => {
            row_cmp_primitive!(col, Float64Array, "Float64Array", ascending, f64::total_cmp)
        }
        DataType::Utf8 => {
            let arr = col
                .data()
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| expected_array("StringArray"))?;
            Box::new(move |a: usize, b: usize| {
                cmp_row_values(arr.is_valid(a), arr.is_valid(b), ascending, || {
                    arr.value(a).cmp(arr.value(b))
                })
            })
        }
        DataType::Date32 => {
            row_cmp_primitive!(col, Date32Array, "Date32Array", ascending, Ord::cmp)
        }
        DataType::Date64 => {
            row_cmp_primitive!(col, Date64Array, "Date64Array", ascending, Ord::cmp)
        }
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => row_cmp_primitive!(
                col,
                TimestampSecondArray,
                "TimestampSecondArray",
                ascending,
                Ord::cmp
            ),
            TimeUnit::Millisecond => row_cmp_primitive!(
                col,
                TimestampMillisecondArray,
                "TimestampMillisecondArray",
                ascending,
                Ord::cmp
            ),
            TimeUnit::Microsecond => row_cmp_primitive!(
                col,
                TimestampMicrosecondArray,
                "TimestampMicrosecondArray",
                ascending,
                Ord::cmp
            ),
            TimeUnit::Nanosecond => row_cmp_primitive!(
                col,
                TimestampNanosecondArray,
                "TimestampNanosecondArray",
                ascending,
                Ord::cmp
            ),
        },
        DataType::Boolean => {
            row_cmp_primitive!(col, BooleanArray, "BooleanArray", ascending, Ord::cmp)
        }
        other => return Err(unsupported(other)),
    })
}

// Row order for several rank columns, compared lexicographically with the
// row number as the last tie-break. The ranks of one row are packed into a
// single integer when they fit in 64 or 128 bits, so the sort compares one
// number per pair instead of walking the columns.
fn order_by_ranks(ranks: &[Vec<u32>], n: usize) -> Vec<usize> {
    // Ranks go up to `n`, so each takes this many bits.
    let bits = (usize::BITS - n.leading_zeros()) as usize;
    let total = bits * ranks.len();
    if total <= 64 {
        order_packed::<u64>(ranks, n, bits)
    } else if total <= 128 {
        order_packed::<u128>(ranks, n, bits)
    } else {
        let mut idx: Vec<u32> = (0..n as u32).collect();
        par_sort_by(&mut idx, |&a, &b| {
            ranks
                .iter()
                .map(|r| r[a as usize].cmp(&r[b as usize]))
                .find(|o| o.is_ne())
                .unwrap_or_else(|| a.cmp(&b))
        });
        idx.into_iter().map(|i| i as usize).collect()
    }
}

fn order_packed<T>(ranks: &[Vec<u32>], n: usize, bits: usize) -> Vec<usize>
where
    T: Ord
        + Copy
        + Send
        + From<u32>
        + std::ops::Shl<usize, Output = T>
        + std::ops::BitOr<Output = T>,
{
    let mut keyed: Vec<(T, u32)> = (0..n)
        .map(|i| {
            let key = ranks
                .iter()
                .fold(T::from(0), |acc, r| (acc << bits) | T::from(r[i]));
            (key, i as u32)
        })
        .collect();
    par_sort_by(&mut keyed, |a, b| a.cmp(b));
    keyed.into_iter().map(|(_, i)| i as usize).collect()
}

impl DataFrame {
    /// Sorts the `DataFrame` by a column. Set `ascending: true` for
    /// smallest-first, `false` for largest-first. Null values always sort
    /// first, regardless of direction. Rows with equal keys keep their
    /// original order.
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
        self.sort_by_columns(&[(column_name, ascending)])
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
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let g = Series::from("g", vec!["b", "a", "b", "a"]);
    /// let v = Series::from("v", vec![1i32, 2, 3, 4]);
    /// let df = DataFrame::new(vec![g, v]).unwrap();
    /// let sorted = df.sort_by_columns(&[("g", true), ("v", false)]).unwrap();
    /// assert_eq!(sorted.row(0).unwrap(), vec!["a", "4"]);
    /// assert_eq!(sorted.row(3).unwrap(), vec!["b", "1"]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `by` is empty
    /// ([`RusticFramesError::OperationNotSupported`]), names a column that
    /// does not exist ([`RusticFramesError::ColumnNotFound`]), or names a
    /// column of a type `sort_by` does not support.
    pub fn sort_by_columns(&self, by: &[(&str, bool)]) -> Result<DataFrame, RusticFramesError> {
        let indices = self.sorted_order(by)?;
        self.take_sorted(&indices)
    }

    // Row order of the stable lexicographic sort by `by`.
    fn sorted_order(&self, by: &[(&str, bool)]) -> Result<Vec<usize>, RusticFramesError> {
        if by.is_empty() {
            return Err(RusticFramesError::OperationNotSupported(
                "sort_by_columns needs at least one column".to_string(),
            ));
        }
        let cols: Vec<&Series> = by
            .iter()
            .map(|(name, _)| self.select(name))
            .collect::<Result<_, _>>()?;
        let n = self.shape().0;
        // Ranks and row numbers are u32.
        u32::try_from(n).map_err(|_| RusticFramesError::IndexOutOfBounds(n))?;

        if let [col] = cols[..] {
            return Ok(sort_column(col, by[0].1, false)?.order);
        }
        let ranks = cols
            .iter()
            .zip(by)
            .map(|(col, (_, ascending))| Ok(sort_column(col, *ascending, true)?.ranks))
            .collect::<Result<Vec<_>, RusticFramesError>>()?;
        Ok(order_by_ranks(&ranks, n))
    }

    // Rebuilds every column in the given row order.
    fn take_sorted(&self, indices: &[usize]) -> Result<DataFrame, RusticFramesError> {
        let index_array = crate::utils::indices_to_u32(indices)?;
        let mut sorted_columns = Vec::with_capacity(self.columns.len());
        for series in &self.columns {
            let built = crate::utils::take_rows(series.data().as_ref(), &index_array)?;
            sorted_columns.push(series.with_data(built));
        }
        DataFrame::new(sorted_columns)
    }

    /// Returns the first `k` rows of [`DataFrame::sort_by_columns`], without
    /// sorting the whole frame.
    ///
    /// The result is identical to sorting by `by` and keeping the first `k`
    /// rows, ties included (equal keys keep their original order), but only
    /// the `k` smallest rows are fully sorted, which is much cheaper for
    /// small `k`. A `k` larger than the frame gives the whole sorted frame;
    /// `k == 0` gives an empty frame with the same columns. The ordering
    /// conventions are those of `sort_by_columns`: nulls first in both
    /// directions (pandas' default is `na_position="last"`; this is a known
    /// deviation) and floats by `total_cmp`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let v = Series::from("v", vec![5i32, 3, 9, 1, 7]);
    /// let df = DataFrame::new(vec![v]).unwrap();
    /// let top = df.top_k(&[("v", false)], 2).unwrap();
    /// assert_eq!(top.shape(), (2, 1));
    /// assert_eq!(top.row(0).unwrap(), vec!["9"]);
    /// assert_eq!(top.row(1).unwrap(), vec!["7"]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the same errors as `sort_by_columns`.
    pub fn top_k(&self, by: &[(&str, bool)], k: usize) -> Result<DataFrame, RusticFramesError> {
        if by.is_empty() {
            return Err(RusticFramesError::OperationNotSupported(
                "top_k needs at least one column".to_string(),
            ));
        }
        let cols: Vec<&Series> = by
            .iter()
            .map(|(name, _)| self.select(name))
            .collect::<Result<_, _>>()?;
        let n = self.shape().0;
        u32::try_from(n).map_err(|_| RusticFramesError::IndexOutOfBounds(n))?;
        let cmps: Vec<RowCmp<'_>> = cols
            .iter()
            .zip(by)
            .map(|(col, (_, ascending))| row_cmp(col, *ascending))
            .collect::<Result<_, _>>()?;
        if k >= n {
            return self.sort_by_columns(by);
        }

        // Total order: the keys, then the row number. Because it is total,
        // the k smallest rows and their order are the same as in a stable
        // full sort, whatever select_nth_unstable_by does with ties.
        let total = |&a: &u32, &b: &u32| {
            cmps.iter()
                .map(|c| c(a as usize, b as usize))
                .find(|o| o.is_ne())
                .unwrap_or_else(|| a.cmp(&b))
        };
        let mut rows: Vec<u32> = (0..n as u32).collect();
        if k > 0 {
            rows.select_nth_unstable_by(k - 1, total);
        }
        rows.truncate(k);
        rows.sort_unstable_by(total);
        let indices: Vec<usize> = rows.into_iter().map(|r| r as usize).collect();
        self.take_sorted(&indices)
    }
}
