//! Date32, Date64 and timestamp series: construction, filter, sort, shuffle,
//! min/max, calendar edge cases, dates before 1970 and `try_into_date32`.

use crate::series::Series;
use crate::{RusticFramesError, ScalarValue};

#[test]
fn test_date32_custom_format() {
    let dates = Series::from_date32("d", vec![19701]).with_date_format("DD/MM/YYYY");
    assert_eq!(dates.value_at(0).unwrap(), "10/12/2023");
}

#[test]
fn test_date_format_survives_derived_series() {
    let dates = Series::from_date32("d", vec![19701, 19702, 19703]).with_date_format("DD/MM/YYYY");

    let sliced = dates.slice(0, 2).unwrap();
    assert_eq!(sliced.value_at(0).unwrap(), "10/12/2023");
    assert_eq!(sliced.value_at(1).unwrap(), "11/12/2023");

    let nulled = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date32Array::from(vec![
            Some(19701i32),
            None,
            Some(19702),
        ])),
    )
    .with_date_format("DD/MM/YYYY");
    let cleaned = nulled.drop_null().unwrap();
    assert_eq!(cleaned.value_at(1).unwrap(), "11/12/2023");

    let filler = Series::from_date32("f", vec![19710, 19711, 19712]);
    let filled = nulled.fill_null(&filler).unwrap();
    assert_eq!(filled.value_at(1).unwrap(), "20/12/2023");
}

#[test]
fn test_date32_filter() {
    let a = Series::from("label", vec!["a", "b", "c"]);
    let d = Series::from_date32("date", vec![19700, 19701, 19702]);
    let mask = Series::from("mask", vec![true, false, true]);
    let df = crate::DataFrame::new(vec![a, d]).unwrap();
    let filtered = df.filter_by_mask(&mask).unwrap();
    assert_eq!(filtered.shape(), (2, 2));
}

#[test]
fn test_date32_sort() {
    let d = Series::from_date32("date", vec![19702, 19700, 19701]);
    let df = crate::DataFrame::new(vec![d]).unwrap();
    let sorted = df.sort_by_asc("date").unwrap();
    let r0 = sorted.row(0).unwrap()[0].clone();
    let r2 = sorted.row(2).unwrap()[0].clone();
    assert!(r0 < r2, "asc sort: expected {} < {}", r0, r2);
}

#[test]
fn test_date32_min_max() {
    let d = Series::from_date32("date", vec![19702, 19700, 19701]);
    assert_eq!(d.min().unwrap(), ScalarValue::Date32(19700));
    assert_eq!(d.max().unwrap(), ScalarValue::Date32(19702));
}

#[test]
fn test_date32_shuffle() {
    let d = Series::from_date32("date", vec![19700, 19701, 19702, 19703]);
    let df = crate::DataFrame::new(vec![d]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (4, 1));
}

#[test]
fn test_date32_epoch_zero() {
    let d = Series::from_date32("d", vec![0]);
    assert_eq!(d.value_at(0).unwrap(), "1970-01-01");
}

#[test]
fn test_date32_negative_epoch() {
    let d = Series::from_date32("d", vec![-1]);
    assert_eq!(d.value_at(0).unwrap(), "1969-12-31");
}

#[test]
fn test_date32_leap_year_feb29() {
    // 2024 is a leap year. Day 19782 = 2024-02-29
    let d = Series::from_date32("d", vec![19782]);
    assert_eq!(d.value_at(0).unwrap(), "2024-02-29");
}

#[test]
fn test_date32_leap_year_feb28() {
    // Day 19781 = 2024-02-28
    let d = Series::from_date32("d", vec![19781]);
    assert_eq!(d.value_at(0).unwrap(), "2024-02-28");
}

#[test]
fn test_date32_mar1_after_leap_feb29() {
    let d = Series::from_date32("d", vec![19783]);
    assert_eq!(d.value_at(0).unwrap(), "2024-03-01");
}

#[test]
fn test_date_all_null_min() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(all_null));
    let d = crate::Series::new("date", arr);
    assert_eq!(d.min().unwrap(), ScalarValue::Null);
}

#[test]
fn test_date_all_null_max() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(all_null));
    let d = crate::Series::new("date", arr);
    assert_eq!(d.max().unwrap(), ScalarValue::Null);
}

#[test]
fn test_date_sort_with_nulls() {
    // ascending by date, then nulls last
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(vec![
        Some(19702i32),
        None,
        Some(0), // epoch zero = 1970-01-01
    ]));
    let d = crate::Series::new("date", arr);
    let df = crate::DataFrame::new(vec![d]).unwrap();
    let sorted = df.sort_by_asc("date").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1970-01-01");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_date64_filter() {
    let a = Series::from("label", vec!["x", "y"]);
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64("d", vec![19700 * ms_per_day, 19701 * ms_per_day]);
    let mask = Series::from("mask", vec![true, false]);
    let df = crate::DataFrame::new(vec![a, d]).unwrap();
    let filtered = df.filter_by_mask(&mask).unwrap();
    assert_eq!(filtered.shape(), (1, 2));
}

#[test]
fn test_date64_sort() {
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64(
        "d",
        vec![19702 * ms_per_day, 19700 * ms_per_day, 19701 * ms_per_day],
    );
    let df = crate::DataFrame::new(vec![d]).unwrap();
    let sorted = df.sort_by_asc("d").unwrap();
    let r0 = sorted.row(0).unwrap()[0].clone();
    let r2 = sorted.row(2).unwrap()[0].clone();
    assert!(r0 < r2, "asc sort: expected {} < {}", r0, r2);
}

#[test]
fn test_date64_shuffle() {
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64(
        "d",
        vec![
            19700 * ms_per_day,
            19701 * ms_per_day,
            19702 * ms_per_day,
            19703 * ms_per_day,
        ],
    );
    let df = crate::DataFrame::new(vec![d]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (4, 1));
}

#[test]
fn test_date64_min_max() {
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64(
        "d",
        vec![19702 * ms_per_day, 19700 * ms_per_day, 19701 * ms_per_day],
    );
    assert_eq!(d.min().unwrap(), ScalarValue::Date64(19700 * ms_per_day));
    assert_eq!(d.max().unwrap(), ScalarValue::Date64(19702 * ms_per_day));
}

#[test]
fn test_timestamp_ms_filter() {
    let ms: i64 = 1700000000000;
    let a = Series::from("label", vec!["x", "y"]);
    let ts = Series::from_timestamp_ms("ts", vec![ms, ms + 1000]);
    let mask = Series::from("mask", vec![true, false]);
    let df = crate::DataFrame::new(vec![a, ts]).unwrap();
    let filtered = df.filter_by_mask(&mask).unwrap();
    assert_eq!(filtered.shape(), (1, 2));
}

#[test]
fn test_timestamp_ms_sort() {
    let ms: i64 = 1700000000000;
    let ts = Series::from_timestamp_ms("ts", vec![ms + 2000, ms, ms + 1000]);
    let df = crate::DataFrame::new(vec![ts]).unwrap();
    let sorted = df.sort_by_asc("ts").unwrap();
    let r0 = sorted.row(0).unwrap()[0].clone();
    let r2 = sorted.row(2).unwrap()[0].clone();
    assert!(r0 < r2, "asc sort: expected {} < {}", r0, r2);
}

#[test]
fn test_timestamp_ms_shuffle() {
    let ms: i64 = 1700000000000;
    let ts = Series::from_timestamp_ms("ts", vec![ms, ms + 1000, ms + 2000, ms + 3000]);
    let df = crate::DataFrame::new(vec![ts]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (4, 1));
}

#[test]
fn test_timestamp_ms_min_max() {
    let ms: i64 = 1700000000000;
    let ts = Series::from_timestamp_ms("ts", vec![ms + 2000, ms, ms + 1000]);
    let unit = arrow::datatypes::TimeUnit::Millisecond;
    assert_eq!(ts.min().unwrap(), ScalarValue::Timestamp(ms, unit, None));
    assert_eq!(
        ts.max().unwrap(),
        ScalarValue::Timestamp(ms + 2000, unit, None)
    );
}

#[test]
fn test_date32_year_boundary_dec31_to_jan1() {
    // 2023-12-31 (day 19722) to 2024-01-01 (day 19723)
    let d = Series::from_date32("d", vec![19722, 19723]);
    assert_eq!(d.value_at(0).unwrap(), "2023-12-31");
    assert_eq!(d.value_at(1).unwrap(), "2024-01-01");
}

#[test]
fn test_date32_sort_cross_year_boundary() {
    let d = Series::from_date32("d", vec![19723, 19722]); // Jan 1, Dec 31
    let df = crate::DataFrame::new(vec![d]).unwrap();
    let sorted = df.sort_by_asc("d").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2023-12-31");
    assert_eq!(sorted.row(1).unwrap()[0], "2024-01-01");
}

#[test]
fn test_date32_far_future() {
    // Day 110000 = year ~2271
    let d = Series::from_date32("d", vec![110000]);
    let val = d.value_at(0).unwrap();
    assert!(val.starts_with("2")); // year in 2200s
    assert_ne!(val, "null");
    assert!(!val.contains("Unsupported"));
}

#[test]
fn test_date32_groupby_max_integration() {
    let cat = Series::from("cat", vec!["a", "b", "a"]);
    let dates = Series::from_date32("d", vec![19701, 19700, 19702]);
    let df = crate::DataFrame::new(vec![cat, dates]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let max_result = grouped.max("d").unwrap();
    assert_eq!(max_result.shape().0, 2);
}

#[test]
fn test_try_into_date32_iso_format() {
    let strings = Series::from("dates", vec!["2023-12-10", "2024-01-15"]);
    let dates = strings.try_into_date32("YYYY-MM-DD").unwrap();
    assert!(dates.is_date());
    assert_eq!(dates.len(), 2);
    assert_eq!(dates.value_at(0).unwrap(), "2023-12-10");
    assert_eq!(dates.value_at(1).unwrap(), "2024-01-15");
}

#[test]
fn test_try_into_date32_dd_mm_yyyy_format() {
    let strings = Series::from("dates", vec!["10/12/2023", "15/01/2024"]);
    let dates = strings.try_into_date32("DD/MM/YYYY").unwrap();
    assert_eq!(dates.len(), 2);
    assert_eq!(dates.value_at(0).unwrap(), "2023-12-10");
    assert_eq!(dates.value_at(1).unwrap(), "2024-01-15");
}

#[test]
fn test_try_into_date32_with_nulls() {
    let strings = Series::from("dates", vec![Some("2023-12-10"), None, Some("2024-01-15")]);
    let dates = strings.try_into_date32("YYYY-MM-DD").unwrap();
    assert_eq!(dates.len(), 3);
    assert_eq!(dates.value_at(1).unwrap(), "null");
}

#[test]
fn test_try_into_date32_invalid_format() {
    let strings = Series::from("dates", vec!["not-a-date"]);
    let result = strings.try_into_date32("YYYY-MM-DD");
    assert!(result.is_err());
}

#[test]
fn test_try_into_date32_non_string_series() {
    let ints = Series::from("ints", vec![1, 2, 3]);
    let result = ints.try_into_date32("YYYY-MM-DD");
    assert!(result.is_err());
}

#[test]
fn test_try_into_date32_multibyte_string_errors_instead_of_panicking() {
    let strings = Series::from("dates", vec!["2023-12-1é"]);
    let result = strings.try_into_date32("YYYY-MM-DD");
    assert!(result.is_err());
}

#[test]
fn test_try_into_date32_invalid_month_day_rejected() {
    let strings = Series::from("dates", vec!["2023-13-45", "2023-00-10"]);
    let result = strings.try_into_date32("YYYY-MM-DD");
    assert!(result.is_err());
}

#[test]
fn test_try_into_date32_impossible_dates_rejected() {
    // Feb 31 used to roll over silently to March 3.
    let strings = Series::from("dates", vec!["2023-02-31", "2023-04-31"]);
    let result = strings.try_into_date32("YYYY-MM-DD");
    assert!(result.is_err());
}

#[test]
fn test_try_into_date32_leap_day_accepted() {
    let strings = Series::from("dates", vec!["2024-02-29", "2023-02-28"]);
    let dates = strings.try_into_date32("YYYY-MM-DD").unwrap();
    assert_eq!(dates.value_at(0).unwrap(), "2024-02-29");
    assert_eq!(dates.value_at(1).unwrap(), "2023-02-28");
}

#[test]
fn test_date64_pre_1970_not_midnight() {
    // 1 second before epoch midnight: 1969-12-31 23:59:59
    let ms: i64 = -1000;
    let d = Series::from_date64("d", vec![ms]);
    let val = d.value_at(0).unwrap();
    assert!(val.contains("1969-12-31"));
    assert!(val.contains("23:59:59"));
}

#[test]
fn test_timestamp_ms_pre_1970_not_midnight() {
    let ms: i64 = -1000;
    let ts = Series::from_timestamp_ms("ts", vec![ms]);
    let val = ts.value_at(0).unwrap();
    assert!(val.contains("1969-12-31"));
    assert!(val.contains("23:59:59"));
}

#[test]
fn test_date64_pre_1970_midnight() {
    // exact midnight: 1969-12-31 00:00:00
    let ms: i64 = -86400000;
    let d = Series::from_date64("d", vec![ms]);
    let val = d.value_at(0).unwrap();
    assert!(val.contains("1969-12-31"));
    assert!(val.contains("00:00:00"));
}

#[test]
fn test_try_into_date32_missing_yyyy() {
    let s = Series::from("d", vec!["01/15"]);
    let err = s.try_into_date32("MM/DD");
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::InvalidSchema(_))));
}

#[test]
fn test_try_into_date32_missing_mm() {
    let s = Series::from("d", vec!["2024/15"]);
    let err = s.try_into_date32("YYYY/DD");
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::InvalidSchema(_))));
}

#[test]
fn test_try_into_date32_missing_dd() {
    let s = Series::from("d", vec!["2024/01"]);
    let err = s.try_into_date32("YYYY/MM");
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::InvalidSchema(_))));
}
