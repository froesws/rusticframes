//! A single typed value, the result of an aggregation such as
//! [`Series::sum`](crate::Series::sum).
//!
//! Aggregations keep the column's own type (an `Int64` sum is an exact
//! `i64`, a `Date32` maximum is still a date) instead of squeezing every
//! result into an `f64`, like pandas does.

use arrow::datatypes::{DataType, TimeUnit};
use std::sync::Arc;

/// One typed value, or a null.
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
        todo!("parity: ScalarValue::is_null")
    }

    /// The value as an `f64`: numbers converted, dates and timestamps as
    /// their raw count. `None` for [`ScalarValue::Null`].
    ///
    /// Integers above 2^53 are rounded.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        todo!("parity: ScalarValue::as_f64")
    }

    /// The value as an `i64`: integers that fit, dates and timestamps as
    /// their raw count. `None` for floats, out-of-range integers and
    /// [`ScalarValue::Null`].
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        todo!("parity: ScalarValue::as_i64")
    }

    /// The Arrow data type of the value; `None` for [`ScalarValue::Null`].
    #[must_use]
    pub fn data_type(&self) -> Option<DataType> {
        todo!("parity: ScalarValue::data_type")
    }
}

impl std::fmt::Display for ScalarValue {
    fn fmt(&self, _f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        todo!("parity: ScalarValue Display")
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
    #[ignore = "parity: ScalarValue not implemented yet"]
    fn is_null_only_for_null() {
        for v in all_variants() {
            assert_eq!(v.is_null(), v == ScalarValue::Null, "{v:?}");
        }
    }

    #[test]
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
    #[ignore = "parity: ScalarValue not implemented yet"]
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
