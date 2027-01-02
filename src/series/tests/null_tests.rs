//! Null handling: `fill_null`, `drop_null` and `is_null` for every dtype.

use crate::RusticFramesError;
use crate::series::Series;

#[test]
fn test_date32_drop_null() {
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(vec![
        Some(19700i32),
        None,
        Some(19702),
    ]));
    let d = crate::Series::new("date", arr);
    let cleaned = d.drop_null().unwrap();
    assert_eq!(cleaned.len(), 2);
}

#[test]
fn test_date32_fill_null() {
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(vec![
        Some(19700i32),
        None,
        Some(19702),
    ]));
    let d = crate::Series::new("date", arr);
    let fill = std::sync::Arc::new(arrow::array::Date32Array::from(vec![
        19799i32, 19800, 19801,
    ]));
    let filler = crate::Series::new("filler", fill);
    let result = d.fill_null(&filler).unwrap();
    assert_eq!(result.len(), 3);
}

#[test]
fn test_date_all_null_drop_null() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(all_null));
    let d = crate::Series::new("date", arr);
    assert_eq!(d.drop_null().unwrap().len(), 0);
}

#[test]
fn test_date64_drop_null() {
    let ms_per_day: i64 = 86_400_000;
    let arr = std::sync::Arc::new(arrow::array::Date64Array::from(vec![
        Some(19700 * ms_per_day),
        None,
        Some(19702 * ms_per_day),
    ]));
    let d = crate::Series::new("date", arr);
    let cleaned = d.drop_null().unwrap();
    assert_eq!(cleaned.len(), 2);
}

#[test]
fn test_timestamp_ms_drop_null() {
    let ms: i64 = 1700000000000;
    let arr = std::sync::Arc::new(arrow::array::TimestampMillisecondArray::from(vec![
        Some(ms),
        None,
        Some(ms + 2000),
    ]));
    let d = crate::Series::new("ts", arr);
    let cleaned = d.drop_null().unwrap();
    assert_eq!(cleaned.len(), 2);
}

#[test]
fn test_date64_fill_null() {
    let ms_per_day: i64 = 86_400_000;
    let arr = std::sync::Arc::new(arrow::array::Date64Array::from(vec![
        Some(19700 * ms_per_day),
        None,
        Some(19702 * ms_per_day),
    ]));
    let d = crate::Series::new("date", arr);
    let fill = std::sync::Arc::new(arrow::array::Date64Array::from(vec![
        19799 * ms_per_day,
        19800 * ms_per_day,
        19801 * ms_per_day,
    ]));
    let filler = crate::Series::new("filler", fill);
    let result = d.fill_null(&filler).unwrap();
    assert_eq!(result.len(), 3);
    // position 1 was null, should now be the filler's value at position 1
    assert_ne!(result.value_at(1).unwrap(), "null");
    // position 0 was not null, should still be the original value
    assert!(result.value_at(0).unwrap().contains("2023-12-09"));
}

#[test]
fn test_timestamp_ms_fill_null() {
    let ms: i64 = 1700000000000;
    let arr = std::sync::Arc::new(arrow::array::TimestampMillisecondArray::from(vec![
        Some(ms),
        None,
        Some(ms + 2000),
    ]));
    let d = crate::Series::new("ts", arr);
    let fill = std::sync::Arc::new(arrow::array::TimestampMillisecondArray::from(vec![
        ms + 9999,
        ms + 9999,
        ms + 9999,
    ]));
    let filler = crate::Series::new("filler", fill);
    let result = d.fill_null(&filler).unwrap();
    assert_eq!(result.len(), 3);
    // The filled position (index 1) should have the filler's value
    assert!(result.value_at(1).unwrap() != "null");
}

#[test]
fn test_fill_null_mismatched_lengths() {
    let a = Series::from("a", vec![Some(1i32), None, Some(3)]);
    let b = Series::from("b", vec![10i32, 20]);
    let err = a.fill_null(&b);
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::MismatchedColumnLengths)
    ));
}

#[test]
fn test_fill_null_mismatched_types() {
    let a = Series::from("a", vec![Some(1i32), None]);
    let b = Series::from("b", vec![10.0f64, 20.0]);
    let err = a.fill_null(&b);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::TypeMismatch(_))));
}

#[test]
fn test_fill_null_float64() {
    let s = Series::from("x", vec![Some(1.0f64), None, Some(3.0)]);
    let filler = Series::from("f", vec![10.0f64, 20.0, 30.0]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.len(), 3);
}

#[test]
fn test_fill_null_both_null_at_same_index() {
    let s = Series::from("x", vec![Some(1.0f64), None, Some(3.0)]);
    let filler = Series::from("f", vec![Some(10.0f64), None, Some(30.0)]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.value_at(0).unwrap(), "1");
    assert_eq!(result.value_at(1).unwrap(), "null");
    assert_eq!(result.value_at(2).unwrap(), "3");
}

#[test]
fn test_drop_null_float64() {
    let s = Series::from("x", vec![Some(1.0), None, Some(2.0), None, Some(3.0)]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 3);
}

#[test]
fn test_drop_null_utf8() {
    let s = Series::from("x", vec![Some("a"), None, Some("b"), None, Some("c")]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.value_at(0).unwrap(), "a");
    assert_eq!(result.value_at(1).unwrap(), "b");
    assert_eq!(result.value_at(2).unwrap(), "c");
}

#[test]
fn test_drop_null_no_nulls() {
    let s = Series::from("x", vec![1.0, 2.0, 3.0]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 3);
}

#[test]
fn test_fill_null_int32() {
    let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    let filler = Series::from("f", vec![10i32, 20, 30]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(1).unwrap(), "20");
    assert_eq!(result.value_at(2).unwrap(), "3");
}

#[test]
fn test_fill_null_int64() {
    let s = Series::from("x", vec![Some(1i64), None]);
    let filler = Series::from("f", vec![10i64, 20]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(1).unwrap(), "20");
}

#[test]
fn test_fill_null_float32() {
    let s = Series::from("x", vec![Some(1.0f32), None]);
    let filler = Series::from("f", vec![10.0f32, 20.0]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(1).unwrap(), "20");
}

#[test]
fn test_fill_null_utf8() {
    let s = Series::from("x", vec![Some("a"), None, Some("c")]);
    let filler = Series::from("f", vec!["x", "y", "z"]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(1).unwrap(), "y");
    assert_eq!(result.value_at(2).unwrap(), "c");
}

#[test]
fn test_fill_null_boolean() {
    let s = Series::from("x", vec![Some(true), None]);
    let filler = Series::from("f", vec![false, true]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(0).unwrap(), "true");
    assert_eq!(result.value_at(1).unwrap(), "true");
}

#[test]
fn test_fill_null_date32() {
    let s = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date32Array::from(vec![Some(19701i32), None])),
    );
    let filler = Series::from_date32("f", vec![19701, 19702]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(0).unwrap(), "2023-12-10");
    assert_eq!(result.value_at(1).unwrap(), "2023-12-11");
}

#[test]
fn test_fill_null_date64() {
    let s = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date64Array::from(vec![
            Some(0i64),
            None,
            Some(86_400_000),
        ])),
    );
    let filler = Series::from_date64("f", vec![0, 86_400_000, 2 * 86_400_000]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(1).unwrap(), "1970-01-02 00:00:00");
}

#[test]
fn test_fill_null_timestamp_ms() {
    let s = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampMillisecondArray::from(vec![
            Some(0i64),
            None,
        ])),
    );
    let filler = Series::from_timestamp_ms("f", vec![0, 1000]);
    let result = s.fill_null(&filler).unwrap();
    assert_eq!(result.value_at(1).unwrap(), "1970-01-01 00:00:01");
}

#[test]
fn test_drop_null_int32() {
    let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result.value_at(1).unwrap(), "3");
}

#[test]
fn test_drop_null_int64() {
    let s = Series::from("x", vec![Some(1i64), None, Some(3)]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
}

#[test]
fn test_drop_null_float32() {
    let s = Series::from("x", vec![Some(1.0f32), None, Some(3.0)]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
}

#[test]
fn test_drop_null_boolean() {
    let s = Series::from("x", vec![Some(true), None, Some(false)]);
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result.value_at(1).unwrap(), "false");
}

#[test]
fn test_drop_null_date32() {
    let s = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date32Array::from(vec![
            Some(19701i32),
            None,
            Some(19702),
        ])),
    );
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result.value_at(1).unwrap(), "2023-12-11");
}

#[test]
fn test_drop_null_date64() {
    let s = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date64Array::from(vec![
            Some(0i64),
            None,
            Some(86_400_000),
        ])),
    );
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
}

#[test]
fn test_drop_null_timestamp_ms() {
    let s = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampMillisecondArray::from(vec![
            Some(0i64),
            None,
            Some(1000),
        ])),
    );
    let result = s.drop_null().unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result.value_at(1).unwrap(), "1970-01-01 00:00:01");
}

#[test]
fn test_is_null_mixed_nulls_assert_values() {
    let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    let null_mask = s.is_null().unwrap();
    assert_eq!(null_mask.value_at(0).unwrap(), "false");
    assert_eq!(null_mask.value_at(1).unwrap(), "true");
    assert_eq!(null_mask.value_at(2).unwrap(), "false");
    let not_null_mask = s.is_not_null().unwrap();
    assert_eq!(not_null_mask.value_at(0).unwrap(), "true");
    assert_eq!(not_null_mask.value_at(1).unwrap(), "false");
    assert_eq!(not_null_mask.value_at(2).unwrap(), "true");
}
