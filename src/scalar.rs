//! A single typed value, the result of an aggregation such as
//! [`Series::sum`](crate::Series::sum).
//!
//! Aggregations keep the column's own type (an `Int64` sum is an exact
//! `i64`, a `Date32` maximum is still a date) instead of squeezing every
//! result into an `f64`, like pandas does.

use crate::Series;
use arrow::datatypes::{DataType, TimeUnit};
use std::sync::Arc;

/// One typed value, or a null.
///
/// # Examples
///
/// ```
/// use rusticframes::ScalarValue;
///
/// let v = ScalarValue::Int64(42);
/// assert_eq!(v.as_i64(), Some(42));
/// assert_eq!(v.to_string(), "42");
/// ```
///
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ScalarValue {
    /// No value: `min` and `max` of an empty or all-null column that is not a
    /// float one (for `Float32` and `Float64` they give NaN, unless
    /// `AggOptions::all_missing_null(true)` asks for null).
    Null,
    /// A signed 8-bit integer.
    Int8(i8),
    /// A signed 16-bit integer.
    Int16(i16),
    /// A signed 32-bit integer.
    Int32(i32),
    /// A signed 64-bit integer.
    Int64(i64),
    /// An unsigned 8-bit integer.
    UInt8(u8),
    /// An unsigned 16-bit integer.
    UInt16(u16),
    /// An unsigned 32-bit integer.
    UInt32(u32),
    /// An unsigned 64-bit integer.
    UInt64(u64),
    /// A 32-bit float.
    Float32(f32),
    /// A 64-bit float.
    Float64(f64),
    /// Days since the Unix epoch.
    Date32(i32),
    /// Milliseconds since the Unix epoch.
    Date64(i64),
    /// A count of the unit since the Unix epoch, with an optional timezone.
    Timestamp(i64, TimeUnit, Option<Arc<str>>),
    /// A boolean: the `min` or `max` of a `Boolean` column.
    Boolean(bool),
    /// A string: the `min` or `max` of a `Utf8` column.
    Utf8(Arc<str>),
}

impl ScalarValue {
    /// Whether this is [`ScalarValue::Null`].
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, ScalarValue::Null)
    }

    /// The value as an `f64`: numbers converted, dates and timestamps as
    /// their raw count. `None` for [`ScalarValue::Null`], booleans and strings.
    ///
    /// Integers above 2^53 are rounded.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            ScalarValue::Null | ScalarValue::Boolean(_) | ScalarValue::Utf8(_) => return None,
            ScalarValue::Int8(v) => f64::from(*v),
            ScalarValue::Int16(v) => f64::from(*v),
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => f64::from(*v),
            ScalarValue::Int64(v) | ScalarValue::Date64(v) | ScalarValue::Timestamp(v, _, _) => {
                *v as f64
            }
            ScalarValue::UInt8(v) => f64::from(*v),
            ScalarValue::UInt16(v) => f64::from(*v),
            ScalarValue::UInt32(v) => f64::from(*v),
            ScalarValue::UInt64(v) => *v as f64,
            ScalarValue::Float32(v) => f64::from(*v),
            ScalarValue::Float64(v) => *v,
        })
    }

    /// The value as an `i64`: integers that fit, dates and timestamps as
    /// their raw count. `None` for floats, out-of-range integers and
    /// [`ScalarValue::Null`].
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ScalarValue::Null
            | ScalarValue::Float32(_)
            | ScalarValue::Float64(_)
            | ScalarValue::Boolean(_)
            | ScalarValue::Utf8(_) => None,
            ScalarValue::Int8(v) => Some(i64::from(*v)),
            ScalarValue::Int16(v) => Some(i64::from(*v)),
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => Some(i64::from(*v)),
            ScalarValue::Int64(v) | ScalarValue::Date64(v) | ScalarValue::Timestamp(v, _, _) => {
                Some(*v)
            }
            ScalarValue::UInt8(v) => Some(i64::from(*v)),
            ScalarValue::UInt16(v) => Some(i64::from(*v)),
            ScalarValue::UInt32(v) => Some(i64::from(*v)),
            ScalarValue::UInt64(v) => i64::try_from(*v).ok(),
        }
    }

    /// The value as a `u64`: non-negative integers, and dates and
    /// timestamps at or after the epoch as their raw count. `None` for
    /// negative values, floats and [`ScalarValue::Null`], like
    /// [`ScalarValue::as_i64`] for values out of its range.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::ScalarValue;
    ///
    /// assert_eq!(ScalarValue::from(u64::MAX).as_u64(), Some(u64::MAX));
    /// assert_eq!(ScalarValue::from(-1i32).as_u64(), None);
    /// assert_eq!(ScalarValue::from(1.0).as_u64(), None);
    /// ```
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            ScalarValue::Null
            | ScalarValue::Float32(_)
            | ScalarValue::Float64(_)
            | ScalarValue::Boolean(_)
            | ScalarValue::Utf8(_) => None,
            ScalarValue::Int8(v) => u64::try_from(*v).ok(),
            ScalarValue::Int16(v) => u64::try_from(*v).ok(),
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => u64::try_from(*v).ok(),
            ScalarValue::Int64(v) | ScalarValue::Date64(v) | ScalarValue::Timestamp(v, _, _) => {
                u64::try_from(*v).ok()
            }
            ScalarValue::UInt8(v) => Some(u64::from(*v)),
            ScalarValue::UInt16(v) => Some(u64::from(*v)),
            ScalarValue::UInt32(v) => Some(u64::from(*v)),
            ScalarValue::UInt64(v) => Some(*v),
        }
    }

    /// The Arrow data type of the value; `None` for [`ScalarValue::Null`].
    #[must_use]
    pub fn data_type(&self) -> Option<DataType> {
        Some(match self {
            ScalarValue::Null => return None,
            ScalarValue::Int8(_) => DataType::Int8,
            ScalarValue::Int16(_) => DataType::Int16,
            ScalarValue::Int32(_) => DataType::Int32,
            ScalarValue::Int64(_) => DataType::Int64,
            ScalarValue::UInt8(_) => DataType::UInt8,
            ScalarValue::UInt16(_) => DataType::UInt16,
            ScalarValue::UInt32(_) => DataType::UInt32,
            ScalarValue::UInt64(_) => DataType::UInt64,
            ScalarValue::Float32(_) => DataType::Float32,
            ScalarValue::Float64(_) => DataType::Float64,
            ScalarValue::Date32(_) => DataType::Date32,
            ScalarValue::Date64(_) => DataType::Date64,
            ScalarValue::Timestamp(_, unit, tz) => DataType::Timestamp(*unit, tz.clone()),
            ScalarValue::Boolean(_) => DataType::Boolean,
            ScalarValue::Utf8(_) => DataType::Utf8,
        })
    }
}

// A Rust value becomes the variant of its own type.
macro_rules! scalar_from {
    ($($t:ty => $variant:ident),* $(,)?) => {$(
        impl From<$t> for ScalarValue {
            fn from(v: $t) -> Self {
                ScalarValue::$variant(v)
            }
        }
    )*};
}

scalar_from!(
    i8 => Int8,
    i16 => Int16,
    i32 => Int32,
    i64 => Int64,
    u8 => UInt8,
    u16 => UInt16,
    u32 => UInt32,
    u64 => UInt64,
    f32 => Float32,
    f64 => Float64,
    bool => Boolean,
);

impl From<&str> for ScalarValue {
    fn from(v: &str) -> Self {
        ScalarValue::Utf8(Arc::from(v))
    }
}

impl From<String> for ScalarValue {
    fn from(v: String) -> Self {
        ScalarValue::Utf8(Arc::from(v))
    }
}

/// A `ScalarValue` is a comparison operand for [`Series::equal`],
/// [`Series::greater_than`] and the other comparison methods, with its own
/// type (as with [`crate::Numeric`]): a number compares with a numeric column
/// of any type, integers by exact value, and any other value needs a column
/// of its type. Comparing with [`ScalarValue::Null`] gives `false`
/// for `==`, `<`, `<=`, `>` and `>=` and `true` for `!=`, as in pandas (null
/// where the column is null); see [`crate::CompareOptions`] for Arrow's
/// all-null result.
///
/// # Examples
///
/// ```
/// use rusticframes::{ScalarValue, Series};
///
/// let s = Series::from("x", vec![3u64, u64::MAX, 7]);
/// let is_max = s.equal(&s.max().unwrap()).unwrap();
/// assert_eq!(is_max, Series::from("x", vec![false, true, false]));
///
/// let big = s.greater_than(ScalarValue::from(5u64)).unwrap();
/// assert_eq!(big, Series::from("x", vec![false, true, true]));
/// ```
impl crate::IntoDatum for ScalarValue {
    type Datum = arrow::array::Scalar<arrow::array::ArrayRef>;

    fn into_datum(self) -> Self::Datum {
        (&self).into_datum()
    }
}

/// Like the owned `ScalarValue`; the value is copied into the comparison.
impl crate::IntoDatum for &ScalarValue {
    type Datum = arrow::array::Scalar<arrow::array::ArrayRef>;

    fn into_datum(self) -> Self::Datum {
        // Null has no type to compare in: a Null-typed operand, which the
        // comparison handles before the kernels.
        let array = self
            .to_array()
            .unwrap_or_else(|| arrow::array::new_null_array(&DataType::Null, 1));
        arrow::array::Scalar::new(array)
    }
}

impl ScalarValue {
    // The date or timestamp of `dtype` whose raw count is `v` (an `i32`
    // for `Date32`, an `i64` otherwise).
    pub(crate) fn temporal(v: impl Into<i64>, dtype: &DataType) -> ScalarValue {
        let v = v.into();
        match dtype {
            DataType::Date32 => ScalarValue::Date32(v as i32),
            DataType::Date64 => ScalarValue::Date64(v),
            DataType::Timestamp(unit, tz) => ScalarValue::Timestamp(v, *unit, tz.clone()),
            other => unreachable!("not a date or timestamp type: {other:?}"),
        }
    }

    // The value as a one-row array of its own type; `None` for Null.
    fn to_array(&self) -> Option<arrow::array::ArrayRef> {
        use arrow::array::*;
        Some(match self {
            ScalarValue::Null => return None,
            ScalarValue::Int8(v) => Arc::new(Int8Array::from(vec![*v])),
            ScalarValue::Int16(v) => Arc::new(Int16Array::from(vec![*v])),
            ScalarValue::Int32(v) => Arc::new(Int32Array::from(vec![*v])),
            ScalarValue::Int64(v) => Arc::new(Int64Array::from(vec![*v])),
            ScalarValue::UInt8(v) => Arc::new(UInt8Array::from(vec![*v])),
            ScalarValue::UInt16(v) => Arc::new(UInt16Array::from(vec![*v])),
            ScalarValue::UInt32(v) => Arc::new(UInt32Array::from(vec![*v])),
            ScalarValue::UInt64(v) => Arc::new(UInt64Array::from(vec![*v])),
            ScalarValue::Float32(v) => Arc::new(Float32Array::from(vec![*v])),
            ScalarValue::Float64(v) => Arc::new(Float64Array::from(vec![*v])),
            ScalarValue::Date32(v) => Arc::new(Date32Array::from(vec![*v])),
            ScalarValue::Date64(v) => Arc::new(Date64Array::from(vec![*v])),
            ScalarValue::Boolean(v) => Arc::new(BooleanArray::from(vec![*v])),
            ScalarValue::Utf8(v) => Arc::new(StringArray::from(vec![&**v])),
            ScalarValue::Timestamp(v, unit, tz) => match unit {
                TimeUnit::Second => {
                    Arc::new(TimestampSecondArray::from(vec![*v]).with_timezone_opt(tz.clone()))
                }
                TimeUnit::Millisecond => Arc::new(
                    TimestampMillisecondArray::from(vec![*v]).with_timezone_opt(tz.clone()),
                ),
                TimeUnit::Microsecond => Arc::new(
                    TimestampMicrosecondArray::from(vec![*v]).with_timezone_opt(tz.clone()),
                ),
                TimeUnit::Nanosecond => {
                    Arc::new(TimestampNanosecondArray::from(vec![*v]).with_timezone_opt(tz.clone()))
                }
            },
        })
    }
}

impl std::fmt::Display for ScalarValue {
    // Formats the value through a one-row `Series`, so numbers, dates and
    // timestamps read exactly as they do in a `Series`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.to_array() {
            None => f.write_str("null"),
            Some(array) => f.write_str(&Series::new("", array).value_to_string(0)),
        }
    }
}

#[cfg(test)]
mod tests;
