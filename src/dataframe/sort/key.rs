//! Sort keys: the typed key of every sortable dtype, how missing values
//! compare, and the visitor that dispatches a column to its key type.

use crate::RusticFramesError;
use crate::Series;
use crate::dtype::with_primitive_type;
use arrow::array::{ArrayAccessor, BooleanArray, StringArray};
use arrow::datatypes::DataType;
use std::cmp::Ordering;

// A value that can be a sort key. `sort_key` turns it into a key compared
// with `Ord`, once, when the keys are extracted, so the comparisons of the
// sort itself are plain integer (or string) comparisons. Integers, dates,
// strings and booleans are their own keys. Floats are normalised first:
// `-0.0` gets the key of `0.0` (they tie and keep row order) and every NaN
// the key of one positive NaN, so the order of the keys is the numeric order
// with NaN equal to NaN and above `+inf`. With `SortOptions::nan_is_null`
// NaN is a missing value, like null, and has no key.
pub(super) trait SortKey: Copy + Send + Sync {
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
pub(super) fn missing_cmp<K: Ord, const ASC: bool, const NULLS_LAST: bool>(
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
pub(super) fn key_at<A: ArrayAccessor>(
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
pub(super) trait SortKeyVisitor<'a> {
    type Output;
    fn visit<A>(self, arr: A) -> Self::Output
    where
        A: ArrayAccessor + Copy + 'a,
        A::Item: SortKey;
}

pub(super) fn with_sort_keys<'a, V: SortKeyVisitor<'a>>(
    col: &'a Series,
    visitor: V,
) -> Result<V::Output, RusticFramesError> {
    Ok(match col.dtype() {
        DataType::Utf8 => visitor.visit(col.downcast::<StringArray>()?),
        DataType::Boolean => visitor.visit(col.downcast::<BooleanArray>()?),
        dtype => with_primitive_type!(
            dtype,
            number | temporal,
            |T| visitor.visit(col.primitive::<T>()?),
            return Err(RusticFramesError::OperationNotSupported(format!(
                "Sorting not supported for {dtype:?}"
            )))
        ),
    })
}
