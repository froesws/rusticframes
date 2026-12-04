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
    /// No value (the aggregate of an empty or all-null column).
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
}

impl ScalarValue {
    /// Whether this is [`ScalarValue::Null`].
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, ScalarValue::Null)
    }

    /// The value as an `f64`: numbers converted, dates and timestamps as
    /// their raw count. `None` for [`ScalarValue::Null`].
    ///
    /// Integers above 2^53 are rounded.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            ScalarValue::Null => return None,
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
            ScalarValue::Null | ScalarValue::Float32(_) | ScalarValue::Float64(_) => None,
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
            ScalarValue::Null | ScalarValue::Float32(_) | ScalarValue::Float64(_) => None,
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
);

/// A `ScalarValue` is a comparison operand for [`Series::equal`],
/// [`Series::greater_than`] and the other comparison methods, compared in
/// its own type: the column must have that same type (as with
/// [`crate::Numeric`]), and comparing with [`ScalarValue::Null`] returns an
/// error.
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
        // comparison kernels reject for every other column type.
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
mod tests {
    use super::*;

    fn all_variants() -> Vec<ScalarValue> {
        vec![
            ScalarValue::Null,
            ScalarValue::Int8(-8),
            ScalarValue::Int16(-16),
            ScalarValue::Int32(-32),
            ScalarValue::Int64(-64),
            ScalarValue::UInt8(8),
            ScalarValue::UInt16(16),
            ScalarValue::UInt32(32),
            ScalarValue::UInt64(64),
            ScalarValue::Float32(1.5),
            ScalarValue::Float64(2.5),
            ScalarValue::Date32(19_000),
            ScalarValue::Date64(86_400_000),
            ScalarValue::Timestamp(1_700_000_000_000, TimeUnit::Millisecond, None),
        ]
    }

    #[test]
    fn is_null_only_for_null() {
        for v in all_variants() {
            assert_eq!(v.is_null(), v == ScalarValue::Null, "{v:?}");
        }
    }

    #[test]
    fn as_f64_every_variant() {
        let expected = [
            None,
            Some(-8.0),
            Some(-16.0),
            Some(-32.0),
            Some(-64.0),
            Some(8.0),
            Some(16.0),
            Some(32.0),
            Some(64.0),
            Some(1.5),
            Some(2.5),
            Some(19_000.0),
            Some(86_400_000.0),
            Some(1_700_000_000_000.0),
        ];
        for (v, e) in all_variants().iter().zip(expected) {
            assert_eq!(v.as_f64(), e, "{v:?}");
        }
        // Float32 widens exactly.
        assert_eq!(ScalarValue::Float32(0.1).as_f64(), Some(f64::from(0.1f32)));
        // Integers above 2^53 round to the nearest f64.
        assert_eq!(
            ScalarValue::Int64(9_007_199_254_740_993).as_f64(),
            Some(9_007_199_254_740_992.0)
        );
        assert_eq!(
            ScalarValue::Float64(f64::NAN).as_f64().map(f64::is_nan),
            Some(true)
        );
    }

    #[test]
    fn as_i64_every_variant() {
        let expected = [
            None,
            Some(-8),
            Some(-16),
            Some(-32),
            Some(-64),
            Some(8),
            Some(16),
            Some(32),
            Some(64),
            None,
            None,
            Some(19_000),
            Some(86_400_000),
            Some(1_700_000_000_000),
        ];
        for (v, e) in all_variants().iter().zip(expected) {
            assert_eq!(v.as_i64(), e, "{v:?}");
        }
    }

    #[test]
    fn as_i64_range_limits() {
        assert_eq!(
            ScalarValue::UInt64(i64::MAX as u64).as_i64(),
            Some(i64::MAX)
        );
        assert_eq!(ScalarValue::UInt64(i64::MAX as u64 + 1).as_i64(), None);
        assert_eq!(ScalarValue::UInt64(u64::MAX).as_i64(), None);
        assert_eq!(ScalarValue::Int64(i64::MIN).as_i64(), Some(i64::MIN));
        assert_eq!(ScalarValue::UInt32(u32::MAX).as_i64(), Some(4_294_967_295));
        assert_eq!(ScalarValue::Float64(3.0).as_i64(), None);
    }

    #[test]
    fn as_u64_every_variant() {
        let expected = [
            None,
            None,
            None,
            None,
            None,
            Some(8),
            Some(16),
            Some(32),
            Some(64),
            None,
            None,
            Some(19_000),
            Some(86_400_000),
            Some(1_700_000_000_000),
        ];
        for (v, e) in all_variants().iter().zip(expected) {
            assert_eq!(v.as_u64(), e, "{v:?}");
        }
    }

    #[test]
    fn as_u64_range_limits() {
        assert_eq!(ScalarValue::UInt64(u64::MAX).as_u64(), Some(u64::MAX));
        assert_eq!(ScalarValue::Int64(i64::MAX).as_u64(), Some(i64::MAX as u64));
        assert_eq!(ScalarValue::Int8(0).as_u64(), Some(0));
        assert_eq!(ScalarValue::Int8(-1).as_u64(), None);
        assert_eq!(ScalarValue::Int16(i16::MAX).as_u64(), Some(32_767));
        assert_eq!(ScalarValue::Int32(i32::MIN).as_u64(), None);
        assert_eq!(ScalarValue::Int64(-1).as_u64(), None);
        assert_eq!(ScalarValue::Date32(-1).as_u64(), None);
        assert_eq!(ScalarValue::Date64(-1).as_u64(), None);
        assert_eq!(
            ScalarValue::Timestamp(-1, TimeUnit::Second, None).as_u64(),
            None
        );
        assert_eq!(ScalarValue::Float64(3.0).as_u64(), None);
        assert_eq!(ScalarValue::Float32(3.0).as_u64(), None);
    }

    #[test]
    fn from_each_primitive_type() {
        assert_eq!(ScalarValue::from(-8i8), ScalarValue::Int8(-8));
        assert_eq!(ScalarValue::from(-16i16), ScalarValue::Int16(-16));
        assert_eq!(ScalarValue::from(-32i32), ScalarValue::Int32(-32));
        assert_eq!(ScalarValue::from(i64::MIN), ScalarValue::Int64(i64::MIN));
        assert_eq!(ScalarValue::from(8u8), ScalarValue::UInt8(8));
        assert_eq!(ScalarValue::from(16u16), ScalarValue::UInt16(16));
        assert_eq!(ScalarValue::from(32u32), ScalarValue::UInt32(32));
        assert_eq!(ScalarValue::from(u64::MAX), ScalarValue::UInt64(u64::MAX));
        assert_eq!(ScalarValue::from(1.5f32), ScalarValue::Float32(1.5));
        assert_eq!(ScalarValue::from(2.5f64), ScalarValue::Float64(2.5));
        // `into()` works where a ScalarValue is expected.
        let v: ScalarValue = 7i64.into();
        assert_eq!(v.as_i64(), Some(7));
        // NaN is kept (it is a value, not Null).
        let nan = ScalarValue::from(f64::NAN);
        assert!(!nan.is_null());
        assert!(nan.as_f64().unwrap().is_nan());
    }

    #[test]
    fn data_type_every_variant() {
        let tz: Option<Arc<str>> = Some("UTC".into());
        let expected = [
            None,
            Some(DataType::Int8),
            Some(DataType::Int16),
            Some(DataType::Int32),
            Some(DataType::Int64),
            Some(DataType::UInt8),
            Some(DataType::UInt16),
            Some(DataType::UInt32),
            Some(DataType::UInt64),
            Some(DataType::Float32),
            Some(DataType::Float64),
            Some(DataType::Date32),
            Some(DataType::Date64),
            Some(DataType::Timestamp(TimeUnit::Millisecond, None)),
        ];
        for (v, e) in all_variants().iter().zip(expected) {
            assert_eq!(v.data_type(), e, "{v:?}");
        }
        for unit in [
            TimeUnit::Second,
            TimeUnit::Millisecond,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ] {
            assert_eq!(
                ScalarValue::Timestamp(0, unit, tz.clone()).data_type(),
                Some(DataType::Timestamp(unit, tz.clone()))
            );
        }
    }

    #[test]
    fn display_numbers_like_series_values() {
        assert_eq!(ScalarValue::Null.to_string(), "null");
        assert_eq!(ScalarValue::Int8(-8).to_string(), "-8");
        assert_eq!(ScalarValue::Int16(-16).to_string(), "-16");
        assert_eq!(ScalarValue::Int32(-32).to_string(), "-32");
        assert_eq!(
            ScalarValue::Int64(i64::MIN).to_string(),
            "-9223372036854775808"
        );
        assert_eq!(ScalarValue::UInt8(8).to_string(), "8");
        assert_eq!(ScalarValue::UInt16(16).to_string(), "16");
        assert_eq!(ScalarValue::UInt32(32).to_string(), "32");
        assert_eq!(
            ScalarValue::UInt64(u64::MAX).to_string(),
            "18446744073709551615"
        );
        assert_eq!(ScalarValue::Float32(1.5).to_string(), "1.5");
        assert_eq!(ScalarValue::Float64(2.0).to_string(), "2");
        assert_eq!(ScalarValue::Float64(f64::NAN).to_string(), "NaN");
    }

    #[test]
    fn display_dates_like_series_values() {
        // pandas: pd.Timestamp(19000 * 86400, unit="s") -> 2022-01-08
        assert_eq!(ScalarValue::Date32(19_000).to_string(), "2022-01-08");
        assert_eq!(ScalarValue::Date32(0).to_string(), "1970-01-01");
        assert_eq!(ScalarValue::Date32(-1).to_string(), "1969-12-31");
        assert_eq!(
            ScalarValue::Date64(86_400_000).to_string(),
            "1970-01-02 00:00:00"
        );
        assert_eq!(ScalarValue::Date64(-1).to_string(), "1969-12-31 23:59:59");
    }

    #[test]
    fn display_timestamps_in_every_unit() {
        // pandas: pd.Timestamp(1_700_000_000, unit="s") -> 2023-11-14 22:13:20
        let want = "2023-11-14 22:13:20";
        let ts = |v, u, tz: Option<&str>| ScalarValue::Timestamp(v, u, tz.map(Arc::from));
        assert_eq!(ts(1_700_000_000, TimeUnit::Second, None).to_string(), want);
        assert_eq!(
            ts(1_700_000_000_000, TimeUnit::Millisecond, None).to_string(),
            want
        );
        assert_eq!(
            ts(1_700_000_000_000_000, TimeUnit::Microsecond, None).to_string(),
            want
        );
        assert_eq!(
            ts(1_700_000_000_000_000_000, TimeUnit::Nanosecond, None).to_string(),
            want
        );
        // The timezone does not change the formatted instant, as in Series.
        assert_eq!(
            ts(1_700_000_000, TimeUnit::Second, Some("UTC")).to_string(),
            want
        );
    }

    #[test]
    fn clone_and_equality() {
        for v in all_variants() {
            assert_eq!(v.clone(), v);
        }
        assert_ne!(ScalarValue::Int64(1), ScalarValue::Int32(1));
        assert_ne!(
            ScalarValue::Timestamp(1, TimeUnit::Second, None),
            ScalarValue::Timestamp(1, TimeUnit::Millisecond, None)
        );
    }
}
