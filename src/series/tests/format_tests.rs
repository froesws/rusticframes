//! How values are displayed: `value_at`, `value_to_string`, the `Display`
//! of a series and the rows of a frame, for every dtype.

use crate::series::Series;

#[test]
fn test_date32_construction_and_display() {
    // 2023-12-10 = 19701 days after 1970-01-01
    let dates = Series::from_date32("d", vec![19701]);
    assert_eq!(dates.len(), 1);
    assert!(dates.is_date());
    assert!(!dates.is_numeric());
    assert!(!dates.is_string());
    assert!(!dates.is_boolean());
    assert_eq!(dates.value_at(0).unwrap(), "2023-12-10");
}

#[test]
fn test_date64_construction_and_display() {
    // 2023-12-10 12:34:56 in ms after epoch
    let ms = 1702211696000i64;
    let dates = Series::from_date64("d", vec![ms]);
    assert_eq!(dates.len(), 1);
    assert!(dates.is_date());
    assert!(dates.value_at(0).unwrap().contains("2023-12-10"));
    assert!(dates.value_at(0).unwrap().contains("12:34:56"));
}

#[test]
fn test_timestamp_ms_construction_and_display() {
    let ms = 1702211696000i64;
    let ts = Series::from_timestamp_ms("ts", vec![ms]);
    assert_eq!(ts.len(), 1);
    assert!(ts.is_date());
    assert!(ts.value_at(0).unwrap().contains("2023-12-10"));
    assert!(ts.value_at(0).unwrap().contains("12:34:56"));
}

#[test]
fn test_series_display_truncates() {
    let s = Series::from("x", (0..15).collect::<Vec<i32>>());
    let out = format!("{}", s);
    assert!(out.contains("..."));
    assert!(out.contains("DataType: Int32"));
    assert!(out.contains("x"));
}

#[test]
fn test_series_display_short() {
    let s = Series::from("x", vec![1i32, 2, 3]);
    let out = format!("{}", s);
    assert!(!out.contains("..."));
    assert!(out.contains("DataType: Int32"));
}

#[test]
fn test_value_to_string_uint_types() {
    let s = Series::from("x", vec![1u8, 2, 3]);
    assert_eq!(s.value_at(1).unwrap(), "2");
    let s = Series::from("x", vec![1u32, 2, 3]);
    assert_eq!(s.value_at(1).unwrap(), "2");
    let s = Series::from("x", vec![1u64, 2, 3]);
    assert_eq!(s.value_at(1).unwrap(), "2");
    let s = Series::from("x", vec![1i8, 2, 3]);
    assert_eq!(s.value_at(1).unwrap(), "2");
}

#[test]
fn test_timestamp_second_display() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![10i64, 3661])),
    );
    assert_eq!(ts.value_at(0).unwrap(), "1970-01-01 00:00:10");
    assert_eq!(ts.value_at(1).unwrap(), "1970-01-01 01:01:01");
}

#[test]
fn test_series_display_between_head_and_tail() {
    // Regression: a Series with 6-10 rows used to render only the first
    // five rows with no ellipsis. All rows must be shown.
    let s = Series::from("x", (0..7).collect::<Vec<i32>>());
    let out = format!("{}", s);
    assert!(!out.contains("..."));
    assert!(out.contains("0"));
    assert!(out.contains("6"));
}

#[test]
fn test_date32_display_at_the_calendar_edges() {
    let dates = Series::from_date32(
        "d",
        vec![i32::MIN, i32::MAX, 11_016, -25_508, -25_509, 0, -1],
    );
    let shown: Vec<String> = (0..dates.len())
        .map(|i| dates.value_at(i).unwrap())
        .collect();
    assert_eq!(
        shown,
        [
            "-5877641-06-23",
            "5881580-07-11",
            "2000-02-29",
            "1900-03-01",
            "1900-02-28",
            "1970-01-01",
            "1969-12-31"
        ]
    );
}

#[test]
fn test_date32_display_in_a_custom_format_at_the_edges() {
    // 2000 is a leap year, 1900 is not: 1900-03-01 follows 1900-02-28.
    let dates =
        Series::from_date32("d", vec![11_016, -25_509, -25_508]).with_date_format("DD/MM/YYYY");
    assert_eq!(dates.value_at(0).unwrap(), "29/02/2000");
    assert_eq!(dates.value_at(1).unwrap(), "28/02/1900");
    assert_eq!(dates.value_at(2).unwrap(), "01/03/1900");
}

// A series of `[value, null]` from an Arrow array of one value.
fn with_null<A>(array: A) -> Series
where
    A: arrow::array::Array + 'static,
{
    Series::new("c", std::sync::Arc::new(array))
}

#[test]
fn test_value_at_formats_every_integer_width() {
    use arrow::array::*;
    let cases: Vec<(Series, &str)> = vec![
        (with_null(Int8Array::from(vec![Some(-128), None])), "-128"),
        (
            with_null(Int16Array::from(vec![Some(i16::MIN), None])),
            "-32768",
        ),
        (
            with_null(Int32Array::from(vec![Some(i32::MIN), None])),
            "-2147483648",
        ),
        (
            with_null(Int64Array::from(vec![Some(i64::MIN), None])),
            "-9223372036854775808",
        ),
        (with_null(UInt8Array::from(vec![Some(255), None])), "255"),
        (
            with_null(UInt16Array::from(vec![Some(65_535), None])),
            "65535",
        ),
        (
            with_null(UInt32Array::from(vec![Some(u32::MAX), None])),
            "4294967295",
        ),
        (
            with_null(UInt64Array::from(vec![Some(u64::MAX), None])),
            "18446744073709551615",
        ),
    ];
    for (series, want) in cases {
        assert_eq!(series.value_at(0).unwrap(), want, "{:?}", series.dtype());
        assert_eq!(series.value_at(1).unwrap(), "null", "{:?}", series.dtype());
    }
}

#[test]
fn test_value_at_formats_floats_bools_and_strings() {
    let f32s = Series::from("c", vec![Some(0.1f32), None, Some(1.0), Some(-0.0)]);
    assert_eq!(f32s.value_at(0).unwrap(), "0.1");
    assert_eq!(f32s.value_at(1).unwrap(), "null");
    assert_eq!(f32s.value_at(2).unwrap(), "1");
    assert_eq!(f32s.value_at(3).unwrap(), "-0");

    let f64s = Series::from(
        "c",
        vec![
            Some(0.1 + 0.2),
            None,
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(1e21),
        ],
    );
    assert_eq!(f64s.value_at(0).unwrap(), "0.30000000000000004");
    assert_eq!(f64s.value_at(1).unwrap(), "null");
    assert_eq!(f64s.value_at(2).unwrap(), "NaN");
    assert_eq!(f64s.value_at(3).unwrap(), "inf");
    assert_eq!(f64s.value_at(4).unwrap(), "-inf");
    assert_eq!(f64s.value_at(5).unwrap(), "1000000000000000000000");

    let bools = Series::from("c", vec![Some(true), None, Some(false)]);
    assert_eq!(bools.value_at(0).unwrap(), "true");
    assert_eq!(bools.value_at(1).unwrap(), "null");
    assert_eq!(bools.value_at(2).unwrap(), "false");

    let strings = Series::from("c", vec![Some("héllo"), None, Some(""), Some("a\"b")]);
    assert_eq!(strings.value_at(0).unwrap(), "héllo");
    assert_eq!(strings.value_at(1).unwrap(), "null");
    assert_eq!(strings.value_at(2).unwrap(), "");
    assert_eq!(strings.value_at(3).unwrap(), "a\"b");
    // A string spelling "null" is indistinguishable from a null.
    assert_eq!(Series::from("c", vec!["null"]).value_at(0).unwrap(), "null");
}

#[test]
fn test_value_at_formats_dates_with_a_custom_format() {
    let dates = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date32Array::from(vec![
            Some(19_701),
            None,
            Some(-1),
        ])),
    )
    .with_date_format("DD/MM/YYYY");
    assert_eq!(dates.value_at(0).unwrap(), "10/12/2023");
    assert_eq!(dates.value_at(1).unwrap(), "null");
    assert_eq!(dates.value_at(2).unwrap(), "31/12/1969");

    let stamps = Series::from_date64("d", vec![1_702_211_696_000]).with_date_format("HH:mm:ss");
    assert_eq!(stamps.value_at(0).unwrap(), "12:34:56");
}

#[test]
fn test_value_at_formats_instants_before_the_epoch() {
    use arrow::array::*;
    use arrow::datatypes::TimeUnit;
    // Floor division: one millisecond before the epoch is 23:59:59.999.
    let date64 = with_null(Date64Array::from(vec![Some(-1), None, Some(-86_400_000)]));
    assert_eq!(date64.value_at(0).unwrap(), "1969-12-31 23:59:59");
    assert_eq!(date64.value_at(1).unwrap(), "null");
    assert_eq!(date64.value_at(2).unwrap(), "1969-12-31 00:00:00");

    let sec = with_null(TimestampSecondArray::from(vec![Some(-1), None]));
    assert_eq!(sec.value_at(0).unwrap(), "1969-12-31 23:59:59");
    assert_eq!(sec.value_at(1).unwrap(), "null");

    let ms = with_null(TimestampMillisecondArray::from(vec![Some(-1_001), None]));
    assert_eq!(ms.value_at(0).unwrap(), "1969-12-31 23:59:58");

    // -1_000_001 us is -1001 ms after flooring: one second earlier than
    // -1_000_000 us.
    let us = with_null(TimestampMicrosecondArray::from(vec![
        Some(-1_000_000),
        None,
        Some(-1_000_001),
        Some(1_999_999),
    ]));
    assert_eq!(us.value_at(0).unwrap(), "1969-12-31 23:59:59");
    assert_eq!(us.value_at(1).unwrap(), "null");
    assert_eq!(us.value_at(2).unwrap(), "1969-12-31 23:59:58");
    assert_eq!(us.value_at(3).unwrap(), "1970-01-01 00:00:01");

    let ns = with_null(TimestampNanosecondArray::from(vec![
        Some(-1_000_000_000),
        None,
        Some(-1_000_000_001),
    ]));
    assert_eq!(ns.value_at(0).unwrap(), "1969-12-31 23:59:59");
    assert_eq!(ns.value_at(1).unwrap(), "null");
    assert_eq!(ns.value_at(2).unwrap(), "1969-12-31 23:59:58");

    // The timezone does not change the printed instant.
    let zoned = with_null(TimestampSecondArray::from(vec![Some(0), None]).with_timezone("+02:00"));
    assert_eq!(
        zoned.dtype(),
        &arrow::datatypes::DataType::Timestamp(TimeUnit::Second, Some("+02:00".into()))
    );
    assert_eq!(zoned.value_at(0).unwrap(), "1970-01-01 00:00:00");
}

#[test]
fn test_value_at_of_an_unsupported_dtype() {
    use arrow::array::{Array, BinaryArray};
    let bytes = with_null(BinaryArray::from(vec![Some(&b"ab"[..]), None]));
    assert_eq!(bytes.value_at(0).unwrap(), "Unsupported type: Binary");
    // The null check comes first.
    assert_eq!(bytes.value_at(1).unwrap(), "null");
    assert_eq!(bytes.data().null_count(), 1);
}

#[test]
fn test_rows_and_display_format_every_dtype_alike() {
    use crate::DataFrame;
    use arrow::array::*;
    use std::sync::Arc;
    let df = DataFrame::new(vec![
        Series::from("i8", vec![Some(-1i8), None]),
        Series::from("u64", vec![Some(u64::MAX), None]),
        Series::from("f32", vec![Some(0.1f32), None]),
        Series::from("f64", vec![Some(2.5f64), None]),
        Series::from("b", vec![Some(true), None]),
        Series::from("s", vec![Some("x"), None]),
        Series::new("d32", Arc::new(Date32Array::from(vec![Some(19_701), None])))
            .with_date_format("DD/MM/YYYY"),
        Series::new("d64", Arc::new(Date64Array::from(vec![Some(-1), None]))),
        Series::new(
            "ts",
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(-1_000_001),
                None,
            ])),
        ),
        Series::new(
            "bin",
            Arc::new(BinaryArray::from(vec![Some(&b"z"[..]), None])),
        ),
    ])
    .unwrap();
    let want = [
        "-1",
        "18446744073709551615",
        "0.1",
        "2.5",
        "true",
        "x",
        "10/12/2023",
        "1969-12-31 23:59:59",
        "1969-12-31 23:59:58",
        "Unsupported type: Binary",
    ];
    assert_eq!(df.row(0).unwrap(), want);
    assert_eq!(df.row(1).unwrap(), ["null"; 10]);
    assert_eq!(
        df.rows(&[1, 0]).unwrap(),
        vec![
            vec!["null".to_string(); 10],
            want.iter().map(|s| s.to_string()).collect()
        ]
    );
    // Series Display uses the same text, a row per line.
    let shown = Series::from("f", vec![Some(0.1f32), None]).to_string();
    assert!(shown.contains("0.1") && shown.contains("null"), "{shown}");
}
