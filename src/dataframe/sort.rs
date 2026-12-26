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

// A value that can be a sort key. `sort_key` turns it into a key compared
// with `Ord`, once, when the keys are extracted, so the comparisons of the
// sort itself are plain integer (or string) comparisons. Integers, dates,
// strings and booleans are their own keys. Floats are normalised first:
// `-0.0` gets the key of `0.0` (they tie and keep row order) and every NaN
// the key of one positive NaN, so the order of the keys is the numeric order
// with NaN equal to NaN and above `+inf`. With `SortOptions::nan_is_null`
// NaN is a missing value, like null, and has no key.
trait SortKey: Copy + Send + Sync {
    type Key: Ord + Copy + Send + Sync;
    // The key, or `None` for a missing value.
    fn sort_key(self, nan_is_null: bool) -> Option<Self::Key>;
    // The order of the keys of two values, when both are numbers (not NaN)
    // and it can be found without computing them. Used by `top_k`, which
    // compares rows without extracting their keys first.
    fn quick_cmp(self, other: Self) -> Option<Ordering>;
}

macro_rules! sort_key_by_ord {
    ($($t:ty),*) => {
        $(impl SortKey for $t {
            type Key = Self;
            #[inline]
            fn sort_key(self, _nan_is_null: bool) -> Option<Self> {
                Some(self)
            }
            #[inline]
            fn quick_cmp(self, other: Self) -> Option<Ordering> {
                Some(self.cmp(&other))
            }
        })*
    };
}
sort_key_by_ord!(i8, i16, i32, i64, u8, u16, u32, u64, bool, &str);

macro_rules! float_sort_key {
    ($($t:ty => $bits:ty, $ubits:ty, $shift:expr);*) => {
        $(impl SortKey for $t {
            type Key = $bits;
            #[inline]
            fn sort_key(self, nan_is_null: bool) -> Option<$bits> {
                if self.is_nan() {
                    // Every NaN gets the key of the same positive NaN, which
                    // is its bit pattern.
                    return (!nan_is_null).then_some(<$t>::NAN.to_bits() as $bits);
                }
                // The integer `total_cmp` compares: flipping the magnitude
                // bits of negative numbers makes signed integer order the
                // IEEE total order. That order puts `-0.0` (key -1) just
                // below `0.0` (key 0); adding 1 to every negative key folds
                // `-0.0` into `0.0` and keeps the other keys in order.
                let b = self.to_bits() as $bits;
                let t = b ^ ((((b >> $shift) as $ubits) >> 1) as $bits);
                Some(t - (t >> $shift))
            }
            #[inline]
            fn quick_cmp(self, other: Self) -> Option<Ordering> {
                if self.is_nan() || other.is_nan() {
                    return None;
                }
                // Numeric order (`-0.0 == 0.0`, as with the keys), computed
                // from two flags rather than by branching on the values,
                // whose order is unpredictable.
                Some((self > other).cmp(&(self < other)))
            }
        })*
    };
}
float_sort_key!(f32 => i32, u32, 31; f64 => i64, u64, 63);

// Orders two optional keys: present keys ascending (`ASC`) or descending,
// missing ones last (`NULLS_LAST`) or first in both directions. The options
// are const parameters so each combination is its own comparator, with no
// branch on them per comparison.
#[inline]
fn missing_cmp<K: Ord, const ASC: bool, const NULLS_LAST: bool>(
    a: Option<K>,
    b: Option<K>,
) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) if ASC => x.cmp(&y),
        (Some(x), Some(y)) => y.cmp(&x),
        (None, None) => Ordering::Equal,
        (None, Some(_)) if NULLS_LAST => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) if NULLS_LAST => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
    }
}

#[inline]
fn key_at<A: ArrayAccessor>(
    arr: A,
    i: usize,
    nan_is_null: bool,
) -> Option<<A::Item as SortKey>::Key>
where
    A::Item: SortKey,
{
    if arr.is_valid(i) {
        arr.value(i).sort_key(nan_is_null)
    } else {
        None
    }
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

// Sorts one column, with row order breaking ties.
//
// The present keys are extracted in a single O(n) pass, so the O(n log n)
// comparisons never touch the source array. Missing values all tie, so they
// are set aside in row order and placed before or after the sorted present
// keys, which leaves only present keys for the sort to compare.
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
        let n = arr.len();
        let mut present = Vec::with_capacity(n);
        let mut missing = Vec::new();
        for i in 0..n {
            match key_at(arr, i, nan_is_null) {
                Some(key) => present.push((key, i)),
                None => missing.push(i),
            }
        }
        // Rows with equal keys are ordered by row number, which makes the
        // order total and the sort stable.
        if self.ascending {
            par_sort_by(&mut present, |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        } else {
            par_sort_by(&mut present, |a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        }

        let mut ranks = Vec::new();
        if self.ranks {
            ranks = vec![0u32; n];
            let mut rank = 0u32;
            for (j, (key, row)) in present.iter().enumerate() {
                if j == 0 || present[j - 1].0 != *key {
                    rank += 1;
                }
                ranks[*row] = rank;
            }
            // Missing values rank 0 (first), or one above every present key
            // (last). There are at most `n - 1` present ranks when any value
            // is missing, so this still fits the bits `order_by_ranks`
            // reserves.
            if nulls_last {
                for &row in &missing {
                    ranks[row] = rank + 1;
                }
            }
        }

        let present = present.into_iter().map(|(_, i)| i);
        let order = if nulls_last {
            present.chain(missing).collect()
        } else {
            missing.into_iter().chain(present).collect()
        };
        Sorted { order, ranks }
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

// The comparator for one combination of direction and missing-value
// placement, chosen once per column.
fn row_cmp_for<'a, A, const ASC: bool, const NULLS_LAST: bool>(
    arr: A,
    nan_is_null: bool,
) -> RowCmp<'a>
where
    A: ArrayAccessor + Copy + 'a,
    A::Item: SortKey,
{
    Box::new(move |a, b| {
        // Two valid numbers are compared directly; nulls and NaN go
        // through their keys.
        if arr.is_valid(a)
            && arr.is_valid(b)
            && let Some(o) = arr.value(a).quick_cmp(arr.value(b))
        {
            return if ASC { o } else { o.reverse() };
        }
        missing_cmp::<_, ASC, NULLS_LAST>(key_at(arr, a, nan_is_null), key_at(arr, b, nan_is_null))
    })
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
        match (self.ascending, nulls_last) {
            (true, true) => row_cmp_for::<A, true, true>(arr, nan_is_null),
            (true, false) => row_cmp_for::<A, true, false>(arr, nan_is_null),
            (false, true) => row_cmp_for::<A, false, true>(arr, nan_is_null),
            (false, false) => row_cmp_for::<A, false, false>(arr, nan_is_null),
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
///
/// Build it with [`SortOptions::new`] (or `default()`) and one method per
/// field; the methods are `const`, so options can be constants.
///
/// # Examples
///
/// ```
/// use rusticframes::SortOptions;
///
/// const ARROW_ORDER: SortOptions = SortOptions::new().nulls_last(false).nan_is_null(false);
/// assert!(!ARROW_ORDER.nulls_last && !ARROW_ORDER.nan_is_null);
/// assert_eq!(SortOptions::new(), SortOptions::default());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
        Self::new()
    }
}

impl SortOptions {
    /// The default options (pandas' behaviour); the same as
    /// [`SortOptions::default`].
    #[must_use]
    pub const fn new() -> Self {
        SortOptions {
            nulls_last: true,
            nan_is_null: true,
        }
    }

    /// Sets [`SortOptions::nulls_last`]: put missing values last (`true`, the
    /// default) or first.
    #[must_use]
    pub const fn nulls_last(mut self, nulls_last: bool) -> Self {
        self.nulls_last = nulls_last;
        self
    }

    /// Sets [`SortOptions::nan_is_null`]: treat NaN as missing (`true`, the
    /// default) or as a number above `+inf` (`false`, Arrow's order).
    #[must_use]
    pub const fn nan_is_null(mut self, nan_is_null: bool) -> Self {
        self.nan_is_null = nan_is_null;
        self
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
    /// let options = SortOptions::new().nulls_last(false).nan_is_null(false);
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
        self.take_indices(&indices)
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
            .map(|(name, _)| self.column(name))
            .collect::<Result<_, _>>()?;
        let n = self.shape().0;
        u32::try_from(n).map_err(|_| RusticFramesError::IndexOutOfBounds(n))?;
        Ok(cols)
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
    /// let options = SortOptions::new().nulls_last(false);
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
            return self.take_indices(&indices);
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
        self.take_indices(&indices)
    }

    /// [`DataFrame::sort_by_columns_with`]`(by, options)` of the rows these
    /// `runs` were sorted from, with its errors: `self` holds the runs end
    /// to end, `runs` gives their lengths, and each run is the sort (by
    /// `by`, with `options`) of consecutive rows, the first rows first. The
    /// runs are merged by the keys, then by position, which puts rows with
    /// equal keys in the order of the rows they came from: the order of the
    /// stable sort of all those rows.
    pub(crate) fn merge_sorted_runs(
        &self,
        by: &[(&str, bool)],
        options: SortOptions,
        runs: &[usize],
    ) -> Result<DataFrame, RusticFramesError> {
        let cols = self.sort_columns(by, "sort_by_columns")?;
        let n = self.shape().0;
        let lens: usize = runs.iter().sum();
        if lens != n {
            return Err(RusticFramesError::SchemaMismatch(format!(
                "runs of {lens} rows for a frame of {n}"
            )));
        }
        let cmps: Vec<RowCmp<'_>> = cols
            .iter()
            .zip(by)
            .map(|(col, (_, ascending))| row_cmp(col, *ascending, options))
            .collect::<Result<_, _>>()?;
        // The keys, then the position.
        let total = |a: u32, b: u32| {
            cmps.iter()
                .map(|c| c(a as usize, b as usize))
                .find(|o| o.is_ne())
                .unwrap_or_else(|| a.cmp(&b))
        };
        // `sort_columns` checked that positions fit `u32`.
        let positions: Vec<u32> = (0..n as u32).collect();
        let mut rest = positions.as_slice();
        let runs: Vec<&[u32]> = runs
            .iter()
            .map(|&len| {
                let (run, after) = rest.split_at(len);
                rest = after;
                run
            })
            .collect();
        let order = merge_runs(&runs, &total);
        self.take(&arrow::array::UInt32Array::from(order))
    }
}

/// Rows a task of [`merge_runs`] merges, about.
const MERGE_PART: usize = 65_536;

/// Samples [`merge_runs`] takes per part, to choose where the parts begin.
const MERGE_SAMPLES: usize = 8;

// The rows of `runs`, each sorted by `total` (a total order), merged into
// one sorted order. Large inputs are cut into parts at rows sampled from
// the runs: each part takes, from every run, the rows between two of
// them, so the parts can be merged on their own (in parallel with
// `rayon`) and put end to end. The result does not depend on the cut,
// since `total` orders every pair of rows.
fn merge_runs(runs: &[&[u32]], total: &(impl Fn(u32, u32) -> Ordering + Sync)) -> Vec<u32> {
    let n: usize = runs.iter().map(|run| run.len()).sum();
    let parts = n / MERGE_PART;
    if parts < 2 || runs.len() < 2 {
        return merge_slices(runs.to_vec(), total);
    }
    // Every `step`-th row of each run, sorted: the parts begin at evenly
    // spaced ones.
    let step = (MERGE_PART / MERGE_SAMPLES).max(1);
    let mut samples: Vec<u32> = runs
        .iter()
        .flat_map(|run| {
            // A run shorter than a step still gives its middle row.
            let first = if run.len() < step {
                run.len() / 2
            } else {
                step - 1
            };
            run.iter().skip(first).step_by(step).copied()
        })
        .collect();
    // Parts need a splitter each; with too few samples, merge in one.
    if samples.len() < parts {
        return merge_slices(runs.to_vec(), total);
    }
    samples.sort_unstable_by(|&a, &b| total(a, b));
    let splitters: Vec<u32> = (1..parts)
        .map(|j| samples[j * samples.len() / parts])
        .collect();
    // For each run, where each part begins in it: at its first row not
    // below the part's first splitter.
    let bounds: Vec<Vec<usize>> = runs
        .iter()
        .map(|run| {
            let mut b = Vec::with_capacity(parts + 1);
            b.push(0);
            b.extend(
                splitters
                    .iter()
                    .map(|&s| run.partition_point(|&r| total(r, s) == Ordering::Less)),
            );
            b.push(run.len());
            b
        })
        .collect();
    let part = |j: usize| {
        let slices = runs
            .iter()
            .zip(&bounds)
            .map(|(run, b)| &run[b[j]..b[j + 1]])
            .collect();
        merge_slices(slices, total)
    };
    #[cfg(feature = "rayon")]
    let merged: Vec<Vec<u32>> = {
        use rayon::prelude::*;
        (0..parts).into_par_iter().map(part).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let merged: Vec<Vec<u32>> = (0..parts).map(part).collect();
    merged.concat()
}

// `slices`, each sorted by `total`, merged two by two until one is left.
fn merge_slices(slices: Vec<&[u32]>, total: &impl Fn(u32, u32) -> Ordering) -> Vec<u32> {
    let mut runs: Vec<Vec<u32>> = slices
        .into_iter()
        .filter(|s| !s.is_empty())
        .map(<[u32]>::to_vec)
        .collect();
    while runs.len() > 1 {
        let mut pairs = runs.into_iter();
        let mut next = Vec::new();
        while let Some(a) = pairs.next() {
            next.push(match pairs.next() {
                Some(b) => merge_two(&a, &b, total),
                None => a,
            });
        }
        runs = next;
    }
    runs.pop().unwrap_or_default()
}

// `a` and `b`, each sorted by `total`, merged.
fn merge_two(a: &[u32], b: &[u32], total: &impl Fn(u32, u32) -> Ordering) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if total(b[j], a[i]) == Ordering::Less {
            out.push(b[j]);
            j += 1;
        } else {
            out.push(a[i]);
            i += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}
