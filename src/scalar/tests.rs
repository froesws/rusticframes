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
        ScalarValue::Boolean(true),
        ScalarValue::Utf8("é".into()),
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
        None,
        None,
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
        None,
        None,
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
        None,
        None,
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
        Some(DataType::Boolean),
        Some(DataType::Utf8),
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

#[test]
fn from_bool_and_strings() {
    assert_eq!(ScalarValue::from(true), ScalarValue::Boolean(true));
    assert_eq!(ScalarValue::from("ab"), ScalarValue::Utf8("ab".into()));
    assert_eq!(
        ScalarValue::from(String::from("ab")),
        ScalarValue::Utf8("ab".into())
    );
    assert!(!ScalarValue::from("").is_null());
    assert!(!ScalarValue::from(false).is_null());
}

#[test]
fn display_booleans_and_strings() {
    assert_eq!(ScalarValue::Boolean(true).to_string(), "true");
    assert_eq!(ScalarValue::Boolean(false).to_string(), "false");
    assert_eq!(ScalarValue::from("héllo").to_string(), "héllo");
    assert_eq!(ScalarValue::from("").to_string(), "");
}

#[test]
fn booleans_and_strings_are_comparison_operands() {
    let b = Series::from("b", vec![true, false, true]);
    assert_eq!(
        b.equal(ScalarValue::Boolean(true)).unwrap(),
        Series::from("b", vec![true, false, true])
    );
    let s = Series::from("s", vec![Some("a"), Some("b"), None]);
    assert_eq!(
        s.equal(ScalarValue::from("b")).unwrap(),
        Series::from("s", vec![Some(false), Some(true), None])
    );
    assert_eq!(
        s.less_than(ScalarValue::from("b")).unwrap(),
        Series::from("s", vec![Some(true), Some(false), None])
    );
    // Like any scalar, only a column of its own type compares.
    assert!(s.equal(ScalarValue::Boolean(true)).is_err());
    assert!(b.equal(ScalarValue::from("true")).is_err());
    assert!(
        Series::from("n", vec![1i32])
            .equal(ScalarValue::from("1"))
            .is_err()
    );
}
