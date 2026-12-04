//! Column-based sorting for `DataFrame`.
//!
//! With the `rayon` feature enabled, sorting key sets longer than
//! `PAR_MIN_LEN` (65 536 elements) uses a parallel sort.
//!
//! Every integer width (`Int8` to `Int64`, `UInt8` to `UInt64`), `Float32`/`Float64`,
//! strings, booleans, dates and timestamps can be sorted.
//!
//! By default missing values (null, and NaN in float columns) sort last in
//! both directions, like pandas; [`SortOptions`] moves them first and can
//! sort NaN as a number above `+inf` instead.

use crate::Series;
use crate::{DataFrame, RusticFramesError};
use arrow::array::ArrayAccessor;
use arrow::datatypes::{DataType, TimeUnit};
use std::cmp::Ordering;

// A value that can be a sort key. Integers, dates, strings and booleans
// compare with `Ord`; floats compare numerically, so `-0.0` equals `0.0`
// (they tie and keep row order) and NaN is above `+inf`. With
// `SortOptions::nan_is_null` NaN is a missing value, like null, and never
// reaches `cmp_key` (see `key_at`).
trait SortKey: Copy + Send + Sync {
    fn cmp_key(&self, other: &Self) -> Ordering;
    // NaN, for floats.
    #[inline]
    fn is_nan_key(&self) -> bool {
        false
    }
}

macro_rules! sort_key_by {
    ($cmp:path => $($t:ty),*) => {
        $(impl SortKey for $t {
            #[inline]
            fn cmp_key(&self, other: &Self) -> Ordering {
                $cmp(self, other)
            }
        })*
    };
}
sort_key_by!(Ord::cmp => i8, i16, i32, i64, u8, u16, u32, u64, bool, &str);

macro_rules! float_sort_key {
    ($($t:ty),*) => {
        $(impl SortKey for $t {
            #[inline]
            fn cmp_key(&self, other: &Self) -> Ordering {
                // Numeric order (so `-0.0 == 0.0`), with every NaN equal to
                // the others and above `+inf`.
                match (self.is_nan(), other.is_nan()) {
                    (false, false) => self.partial_cmp(other).unwrap_or(Ordering::Equal),
                    (a, b) => a.cmp(&b),
                }
            }
            #[inline]
            fn is_nan_key(&self) -> bool {
                self.is_nan()
            }
        })*
    };
}
float_sort_key!(f32, f64);

// Missing values sort last (or first) in both directions, whatever the
// direction of `cmp`, which orders the present values.
#[inline]
fn missing_cmp<K>(
    a: &Option<K>,
    b: &Option<K>,
    nulls_last: bool,
    cmp: impl Fn(&K, &K) -> Ordering,
) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) if nulls_last => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) if nulls_last => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => cmp(x, y),
    }
}

// Descending order of present values (missing ones stay put via
// `missing_cmp`).
#[inline]
fn cmp_desc<K: SortKey>(a: &K, b: &K) -> Ordering {
    b.cmp_key(a)
}

#[inline]
fn key_at<A: ArrayAccessor>(arr: A, i: usize, nan_is_null: bool) -> Option<A::Item>
where
    A::Item: SortKey,
{
    arr.is_valid(i)
        .then(|| arr.value(i))
        .filter(|v| !(nan_is_null && v.is_nan_key()))
}

// Something done with a typed sortable array. `with_sort_keys` downcasts a
// column and hands it to a visitor, so the supported dtypes are listed once.
trait SortKeyVisitor<'a> {
    type Output;
    fn visit<A>(self, arr: A) -> Self::Output
    where
        A: ArrayAccessor + Copy + 'a,
        A::Item: SortKey;
}

fn with_sort_keys<'a, V: SortKeyVisitor<'a>>(
    col: &'a Series,
    visitor: V,
) -> Result<V::Output, RusticFramesError> {
    use arrow::array::*;
    Ok(match col.dtype() {
        DataType::Int8 => visitor.visit(col.downcast::<Int8Array>()?),
        DataType::Int16 => visitor.visit(col.downcast::<Int16Array>()?),
        DataType::Int32 => visitor.visit(col.downcast::<Int32Array>()?),
        DataType::Int64 => visitor.visit(col.downcast::<Int64Array>()?),
        DataType::UInt8 => visitor.visit(col.downcast::<UInt8Array>()?),
        DataType::UInt16 => visitor.visit(col.downcast::<UInt16Array>()?),
        DataType::UInt32 => visitor.visit(col.downcast::<UInt32Array>()?),
        DataType::UInt64 => visitor.visit(col.downcast::<UInt64Array>()?),
        DataType::Float32 => visitor.visit(col.downcast::<Float32Array>()?),
        DataType::Float64 => visitor.visit(col.downcast::<Float64Array>()?),
        DataType::Utf8 => visitor.visit(col.downcast::<StringArray>()?),
        DataType::Date32 => visitor.visit(col.downcast::<Date32Array>()?),
        DataType::Date64 => visitor.visit(col.downcast::<Date64Array>()?),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => visitor.visit(col.downcast::<TimestampSecondArray>()?),
            TimeUnit::Millisecond => visitor.visit(col.downcast::<TimestampMillisecondArray>()?),
            TimeUnit::Microsecond => visitor.visit(col.downcast::<TimestampMicrosecondArray>()?),
            TimeUnit::Nanosecond => visitor.visit(col.downcast::<TimestampNanosecondArray>()?),
        },
        DataType::Boolean => visitor.visit(col.downcast::<BooleanArray>()?),
        other => {
            return Err(RusticFramesError::OperationNotSupported(format!(
                "Sorting not supported for {other:?}"
            )));
        }
    })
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
// row (`ranks[row]`). Ranks count the distinct present keys below the row's
// key, starting at 1, so equal keys share a rank; missing values get rank 0
// (first) or the rank above all of them (last). Ranks compare exactly like the keys in the
// requested direction.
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
    nulls_last: bool,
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
        // Missing values rank 0 (first), or one above every present key
        // (last). There are at most `n - 1` present ranks when any value is
        // missing, so this still fits the bits `order_by_ranks` reserves.
        if nulls_last {
            for (key, row) in &keyed {
                if key.is_none() {
                    ranks[*row] = rank + 1;
                }
            }
        }
    }
    Sorted {
        order: keyed.into_iter().map(|(_, i)| i).collect(),
        ranks,
    }
}

// Sorts one column, with row order breaking ties.
struct SortColumn {
    ascending: bool,
    ranks: bool,
    options: SortOptions,
}

impl SortKeyVisitor<'_> for SortColumn {
    type Output = Sorted;
    fn visit<A>(self, arr: A) -> Sorted
    where
        A: ArrayAccessor + Copy,
        A::Item: SortKey,
    {
        let SortOptions {
            nulls_last,
            nan_is_null,
        } = self.options;
        let keyed: Vec<_> = (0..arr.len())
            .map(|i| (key_at(arr, i, nan_is_null), i))
            .collect();
        if self.ascending {
            let cmp = |a: &Option<A::Item>, b: &Option<A::Item>| {
                missing_cmp(a, b, nulls_last, A::Item::cmp_key)
            };
            sort_keyed_by(keyed, cmp, self.ranks, nulls_last)
        } else {
            let cmp =
                |a: &Option<A::Item>, b: &Option<A::Item>| missing_cmp(a, b, nulls_last, cmp_desc);
            sort_keyed_by(keyed, cmp, self.ranks, nulls_last)
        }
    }
}

fn sort_column(
    col: &Series,
    ascending: bool,
    ranks: bool,
    options: SortOptions,
) -> Result<Sorted, RusticFramesError> {
    with_sort_keys(
        col,
        SortColumn {
            ascending,
            ranks,
            options,
        },
    )
}

// Compares two rows of one column in the `sort_by` order, without
// precomputing anything. Used by `top_k`, which looks at each row only a few
// times.
type RowCmp<'a> = Box<dyn Fn(usize, usize) -> Ordering + Sync + 'a>;

struct RowCmpVisitor {
    ascending: bool,
    options: SortOptions,
}

impl<'a> SortKeyVisitor<'a> for RowCmpVisitor {
    type Output = RowCmp<'a>;
    fn visit<A>(self, arr: A) -> RowCmp<'a>
    where
        A: ArrayAccessor + Copy + 'a,
        A::Item: SortKey,
    {
        let SortOptions {
            nulls_last,
            nan_is_null,
        } = self.options;
        if self.ascending {
            Box::new(move |a, b| {
                let (a, b) = (key_at(arr, a, nan_is_null), key_at(arr, b, nan_is_null));
                missing_cmp(&a, &b, nulls_last, A::Item::cmp_key)
            })
        } else {
            Box::new(move |a, b| {
                let (a, b) = (key_at(arr, a, nan_is_null), key_at(arr, b, nan_is_null));
                missing_cmp(&a, &b, nulls_last, cmp_desc)
            })
        }
    }
}

fn row_cmp(
    col: &Series,
    ascending: bool,
    options: SortOptions,
) -> Result<RowCmp<'_>, RusticFramesError> {
    with_sort_keys(col, RowCmpVisitor { ascending, options })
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

// `top_k` sorts everything once k reaches n / this: past that point the full
// radix/rank sort beats selecting k rows with per-row comparators.
const TOP_K_FULL_SORT_DIVISOR: usize = 8;

/// Options for [`DataFrame::sort_by_columns_with`] and
/// [`DataFrame::top_k_with`].
///
/// The default is pandas' behaviour: missing values last, NaN missing.
#[derive(Debug, Clone, Copy)]
pub struct SortOptions {
    /// Put missing values last (the default) or first, in both directions.
    pub nulls_last: bool,
    /// Treat NaN in float columns as null (the default, as in pandas). When
    /// `false`, NaN is a number greater than `+inf`: last ascending and
    /// first descending, as in Arrow's total order; nulls then follow
    /// `nulls_last` on their own.
    pub nan_is_null: bool,
}

impl Default for SortOptions {
    fn default() -> Self {
        SortOptions {
            nulls_last: true,
            nan_is_null: true,
        }
    }
}

impl DataFrame {
    /// Like [`DataFrame::sort_by_columns`], with [`SortOptions`].
    ///
    /// `sort_by_columns(by)` is `sort_by_columns_with(by,
    /// SortOptions::default())`. `nulls_last: false` puts missing values
    /// first in both directions; `nan_is_null: false` sorts NaN as a number
    /// above `+inf` (last ascending, first descending) and leaves only nulls
    /// to `nulls_last`. `-0.0` equals `0.0` in every mode, and rows equal on
    /// every key keep their original order.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, SortOptions};
    ///
    /// let x = Series::from("x", vec![Some(2.0f64), None, Some(f64::NAN), Some(1.0)]);
    /// let df = DataFrame::new(vec![x]).unwrap();
    /// // Nulls first, NaN as the largest number.
    /// let options = SortOptions { nulls_last: false, nan_is_null: false };
    /// let sorted = df.sort_by_columns_with(&[("x", true)], options).unwrap();
    /// let shown: Vec<_> = (0..4).map(|i| sorted.row(i).unwrap()[0].clone()).collect();
    /// assert_eq!(shown, ["null", "1", "2", "NaN"]);
    /// ```
    ///
    /// # Errors
    ///
    /// The same as [`DataFrame::sort_by_columns`].
    pub fn sort_by_columns_with(
        &self,
        by: &[(&str, bool)],
        options: SortOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        let indices = self.sorted_order(by, options)?;
        self.take_sorted(&indices)
    }

    /// Sorts the `DataFrame` by a column. Set `ascending: true` for
    /// smallest-first, `false` for largest-first. Missing values (nulls, and
    /// NaN in float columns) always sort last, regardless of direction, like
    /// pandas' `na_position="last"`. Rows with equal keys keep their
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
    ///
    /// // Any integer width sorts, unsigned ones included.
    /// let bytes = DataFrame::new(vec![Series::from("b", vec![200u8, 7, 90])]).unwrap();
    /// assert_eq!(bytes.sort_by("b", false).unwrap().row(0).unwrap()[0], "200");
    /// ```
    pub fn sort_by(
        &self,
        column_name: &str,
        ascending: bool,
    ) -> Result<DataFrame, RusticFramesError> {
        self.sort_by_columns(&[(column_name, ascending)])
    }

    /// Sorts the `DataFrame` by a column in ascending order (smallest first).
    /// Missing values (nulls, and NaN in float columns) always sort last.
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
    /// Missing values (nulls, and NaN in float columns) still sort last.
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
    /// same conventions as [`DataFrame::sort_by`]: missing values (nulls, and
    /// NaN in float columns, as in pandas) sort last in both directions,
    /// within the group of rows tied on the earlier keys, and floats are
    /// ordered numerically, so `-0.0` and `0.0` are equal and keep their
    /// original order.
    ///
    /// `sort_by(c, asc)` is equivalent to `sort_by_columns(&[(c, asc)])`.
    /// See [`DataFrame::sort_by_columns_with`] for other missing-value
    /// placements.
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
        self.sort_by_columns_with(by, SortOptions::default())
    }

    // Row order of the stable lexicographic sort by `by`.
    fn sorted_order(
        &self,
        by: &[(&str, bool)],
        options: SortOptions,
    ) -> Result<Vec<usize>, RusticFramesError> {
        let cols = self.sort_columns(by, "sort_by_columns")?;
        let n = self.shape().0;

        if let [col] = cols[..] {
            return Ok(sort_column(col, by[0].1, false, options)?.order);
        }
        let ranks = cols
            .iter()
            .zip(by)
            .map(|(col, (_, ascending))| Ok(sort_column(col, *ascending, true, options)?.ranks))
            .collect::<Result<Vec<_>, RusticFramesError>>()?;
        Ok(order_by_ranks(&ranks, n))
    }

    // The columns named by `by`, after checking that there is at least one
    // and that row numbers fit in u32 (ranks and row numbers are u32). `op`
    // names the calling operation in the error message.
    fn sort_columns(
        &self,
        by: &[(&str, bool)],
        op: &str,
    ) -> Result<Vec<&Series>, RusticFramesError> {
        if by.is_empty() {
            return Err(RusticFramesError::OperationNotSupported(format!(
                "{op} needs at least one column"
            )));
        }
        let cols = by
            .iter()
            .map(|(name, _)| self.select(name))
            .collect::<Result<_, _>>()?;
        let n = self.shape().0;
        u32::try_from(n).map_err(|_| RusticFramesError::IndexOutOfBounds(n))?;
        Ok(cols)
    }

    // Rebuilds every column in the given row order.
    fn take_sorted(&self, indices: &[usize]) -> Result<DataFrame, RusticFramesError> {
        let index_array = crate::utils::indices_to_u32(indices)?;
        self.take(&index_array)
    }

    /// Returns the first `k` rows of [`DataFrame::sort_by_columns`], without
    /// sorting the whole frame.
    ///
    /// The result is identical to sorting by `by` and keeping the first `k`
    /// rows, ties included (equal keys keep their original order), but only
    /// the `k` smallest rows are fully sorted, which is much cheaper for
    /// small `k`. A `k` larger than the frame gives the whole sorted frame;
    /// `k == 0` gives an empty frame with the same columns. The ordering
    /// conventions are those of `sort_by_columns`: missing values last in both
    /// directions for nulls and NaN (pandas' `na_position="last"`) and
    /// floats numerically (`-0.0` equals `0.0`).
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
        self.top_k_with(by, k, SortOptions::default())
    }

    /// Like [`DataFrame::top_k`], with [`SortOptions`].
    ///
    /// The result equals the first `k` rows of
    /// [`DataFrame::sort_by_columns_with`] with the same options, for every
    /// combination of options.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, SortOptions};
    ///
    /// let v = Series::from("v", vec![Some(5i32), None, Some(3), Some(9)]);
    /// let df = DataFrame::new(vec![v]).unwrap();
    /// let options = SortOptions { nulls_last: false, ..SortOptions::default() };
    /// let top = df.top_k_with(&[("v", true)], 2, options).unwrap();
    /// assert_eq!(top.row(0).unwrap(), vec!["null"]);
    /// assert_eq!(top.row(1).unwrap(), vec!["3"]);
    /// ```
    ///
    /// # Errors
    ///
    /// The same as [`DataFrame::top_k`].
    pub fn top_k_with(
        &self,
        by: &[(&str, bool)],
        k: usize,
        options: SortOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        let cols = self.sort_columns(by, "top_k")?;
        let n = self.shape().0;
        // For large k the full sort is faster than selecting through boxed
        // row comparators, and its first k rows are the same rows in the
        // same order (the selection below uses a total order that agrees
        // with the stable sort).
        if k >= n / TOP_K_FULL_SORT_DIVISOR {
            let mut indices = self.sorted_order(by, options)?;
            indices.truncate(k);
            return self.take_sorted(&indices);
        }
        let cmps: Vec<RowCmp<'_>> = cols
            .iter()
            .zip(by)
            .map(|(col, (_, ascending))| row_cmp(col, *ascending, options))
            .collect::<Result<_, _>>()?;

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
