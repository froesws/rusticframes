//! Unit tests for the `Series` type and its operations.
//!
//! Covers:
//!   - Construction (from vectors, empty, null-containing)
//!   - Type checking (is_numeric, is_string, is_boolean, is_date)
//!   - Value access (value_at, slice, row iteration)
//!   - Arithmetic (add, subtract, multiply, divide, modulo)
//!     including overflow, division-by-zero, and null propagation
//!   - Aggregation (sum, mean, min, max, count, std, var)
//!     including edge cases: all-null, empty, single-element
//!   - Comparison operations (gt, lt, eq, neq, gte, lte)
//!   - Null handling (is_null, is_not_null, fill_null, drop_null)
//!   - Date operations (try_into_date32, date formatting, epoch days)
//!   - Display / string formatting
//!   - Edge cases: i32::MAX/MIN, NaN, Infinity, epsilon, leap years
//!
//! MIT License
//!
//! Copyright (c) [2025] [William Froes]
//! Project: [rusticframes]
//! Developed at: [Uergs -- Universidade Estadual do Rio Grande do Sul]
use crate::series::Series;
use crate::{Numeric, RusticFramesError, ScalarValue};
use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::DataType;

// The `Float64` payload of a sum; panics on any other result.
fn sum_f64_value(s: &Series) -> f64 {
    match s.sum().unwrap() {
        ScalarValue::Float64(v) => v,
        other => panic!("expected a Float64 sum, got {other:?}"),
    }
}

#[test]
fn test_series_new() {
    let int_data: arrow::array::PrimitiveArray<arrow::datatypes::Int32Type> =
        arrow::array::PrimitiveArray::from(vec![Some(1), Some(2), Some(3)]);
    let series = Series::new("numbers", std::sync::Arc::new(int_data));

    assert_eq!(series.name(), "numbers");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Int32);
}

#[test]
fn test_series_from_i32() {
    let series = Series::from("my_integers", vec![10, 20, 30]);
    assert_eq!(series.name(), "my_integers");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Int32);
}

#[test]
fn test_series_from_optional_i32() {
    let series = Series::from("my_optional_integers", vec![Some(10), None, Some(30)]);
    assert_eq!(series.name(), "my_optional_integers");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Int32);
    assert!(series.data().is_null(1));
    assert!(!series.data().is_valid(1));
}

#[test]
fn test_series_from_f64() {
    let series = Series::from("my_floats", vec![1.1, 2.2, 3.3]);
    assert_eq!(series.name(), "my_floats");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Float64);
}

#[test]
fn test_series_from_bool() {
    let series = Series::from("my_booleans", vec![true, false, true]);
    assert_eq!(series.name(), "my_booleans");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Boolean);
}

#[test]
fn test_series_from_str() {
    let series = Series::from("fruits", vec!["apple", "banana", "cherry"]);
    assert_eq!(series.name(), "fruits");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Utf8);
}

#[test]
fn test_series_from_optional_str() {
    let series = Series::from("optional_fruits", vec![Some("apple"), None, Some("cherry")]);
    assert_eq!(series.name(), "optional_fruits");
    assert_eq!(series.len(), 3);
    assert_eq!(series.dtype(), &DataType::Utf8);
    assert!(series.data().is_null(1));
}

#[test]
fn test_series_from_string() {
    let data = vec!["apple".to_string(), "banana".to_string()];
    let series = Series::from("string_fruits", data);
    assert_eq!(series.name(), "string_fruits");
    assert_eq!(series.len(), 2);
    assert_eq!(series.dtype(), &DataType::Utf8);
}

#[test]
fn test_as_primitive_downcast() {
    let series_i32 = Series::from("numbers", vec![1, 2, 3]);

    if let Some(int_array) = series_i32.as_primitive::<Int32Array>() {
        assert_eq!(int_array.value(0), 1);
    } else {
        panic!("Downcast to Int32Array should succeed");
    }

    let float_array = series_i32.as_primitive::<Float64Array>();
    assert!(
        float_array.is_none(),
        "Downcast to Float64Array should fail"
    );
}

#[test]
fn test_value_to_string() {
    let series_i32 = Series::from("test_i32", vec![Some(123), None]);
    assert_eq!(series_i32.value_to_string(0), "123");
    assert_eq!(series_i32.value_to_string(1), "null");

    let series_f64 = Series::from("test_f64", vec![Some(45.6), None]);
    assert_eq!(series_f64.value_to_string(0), "45.6");
    assert_eq!(series_f64.value_to_string(1), "null");

    let series_bool = Series::from("test_bool", vec![Some(true), None]);
    assert_eq!(series_bool.value_to_string(0), "true");
    assert_eq!(series_bool.value_to_string(1), "null");

    let series_str = Series::from("test_str", vec![Some("hello"), None]);
    assert_eq!(series_str.value_to_string(0), "hello");
    assert_eq!(series_str.value_to_string(1), "null");
}

#[test]
#[should_panic]
fn test_value_to_string_out_of_bounds() {
    let series = Series::from("panic_test", vec![1, 2]);
    series.value_to_string(99);
}

#[test]
fn test_series_len() {
    let series = Series::from("length_test", vec![1, 2, 3, 4, 5]);
    assert_eq!(series.len(), 5);
}

// ============================================================================
// NEW TESTS: EDGE CASES & HIGH PRIORITY COVERAGE
// ============================================================================

// --- NULL HANDLING EDGE CASES ---

#[test]
fn test_series_all_null_arithmetic_add() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series_null = Series::from("null_series", all_null);
    let series_normal = Series::from("normal", vec![1, 2, 3]);

    let result = series_null.add(&series_normal);
    assert!(result.is_ok());
    let result = result.unwrap();
    assert_eq!(result.len(), 3);
    for i in 0..3 {
        assert_eq!(result.value_to_string(i), "null");
    }
}

#[test]
fn test_series_all_null_arithmetic_multiply() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series_null = Series::from("null_series", all_null);
    let series_normal = Series::from("normal", vec![5, 10, 15]);

    let result = series_null.multiply(&series_normal);
    assert!(result.is_ok());
    let result = result.unwrap();
    for i in 0..3 {
        assert_eq!(result.value_to_string(i), "null");
    }
}

#[test]
fn test_series_all_null_sum() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series_null = Series::from("null_series", all_null);

    let sum = series_null.sum();
    assert!(sum.is_ok());
    assert_eq!(sum.unwrap(), ScalarValue::Int64(0));
}

#[test]
fn test_series_all_null_mean() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series_null = Series::from("null_series", all_null);

    let mean = series_null.mean();
    // Mean of all-null series should either be NaN or 0.0
    assert!(mean.is_ok());
    let mean_val = mean.unwrap();
    assert!(mean_val.is_nan() || mean_val == 0.0);
}

#[test]
fn test_series_all_null_min() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series_null = Series::from("null_series", all_null);

    let min = series_null.min();
    assert!(min.is_ok());
    assert_eq!(min.unwrap(), ScalarValue::Null);
}

#[test]
fn test_series_mixed_null_arithmetic() {
    let series1: Vec<Option<i32>> = vec![Some(1), None, Some(3)];
    let series2: Vec<Option<i32>> = vec![Some(10), Some(20), None];

    let s1 = Series::from("s1", series1);
    let s2 = Series::from("s2", series2);

    let result = s1.add(&s2).unwrap();
    assert_eq!(result.value_to_string(0), "11");
    assert_eq!(result.value_to_string(1), "null");
    assert_eq!(result.value_to_string(2), "null");
}

// --- DIVISION & MODULO EDGE CASES ---

#[test]
fn test_series_division_by_zero_error() {
    let series = Series::from("nums", vec![10, 20, 30]);
    let zeros = Series::from("zeros", vec![1, 0, 1]);

    let result = series.divide(&zeros);
    assert!(result.is_err());
}

#[test]
fn test_series_modulo_by_zero_error() {
    let series = Series::from("nums", vec![10, 20, 30]);
    let zeros = Series::from("zeros", vec![1, 0, 1]);

    let result = series.modulo(&zeros);
    assert!(result.is_err());
}

#[test]
fn test_series_modulo_negative_numbers() {
    let series = Series::from("nums", vec![-5, -3, 3, 5]);
    let divisor = Series::from("div", vec![2, 2, 2, 2]);

    let result = series.modulo(&divisor).unwrap();
    assert_eq!(result.value_to_string(0), "-1");
    assert_eq!(result.value_to_string(1), "-1");
    assert_eq!(result.value_to_string(2), "1");
    assert_eq!(result.value_to_string(3), "1");
}

#[test]
fn test_series_modulo_i32_min_by_neg_one_errors() {
    let series = Series::from("nums", vec![i32::MIN]);
    let divisor = Series::from("div", vec![-1]);

    let result = series.modulo(&divisor);
    assert!(result.is_err());
}

// --- BOUNDARY CONDITIONS ---

#[test]
fn test_series_slice_exact_boundaries() {
    let series = Series::from("nums", vec![1, 2, 3, 4, 5]);

    // Slice entire series
    let full = series.slice(0, 5).unwrap();
    assert_eq!(full.len(), 5);

    // Slice single element
    let single = series.slice(2, 1).unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single.value_to_string(0), "3");

    // Slice at end boundary
    let at_end = series.slice(4, 1).unwrap();
    assert_eq!(at_end.len(), 1);
    assert_eq!(at_end.value_to_string(0), "5");
}

#[test]
fn test_series_slice_out_of_bounds() {
    let series = Series::from("nums", vec![1, 2, 3]);

    // Start beyond length
    let result = series.slice(5, 1);
    assert!(result.is_err());

    // End beyond length
    let result = series.slice(0, 100);
    assert!(result.is_err());

    // Start + length beyond length
    let result = series.slice(2, 5);
    assert!(result.is_err());
}

#[test]
fn test_series_slice_huge_offset_errors_instead_of_panicking() {
    let series = Series::from("nums", vec![1, 2, 3]);

    let result = series.slice(usize::MAX, 1);
    assert!(result.is_err());

    let result = series.slice(usize::MAX, usize::MAX);
    assert!(result.is_err());
}

#[test]
fn test_empty_series_operations() {
    let empty: Vec<i32> = vec![];
    let series = Series::from("empty", empty);

    assert_eq!(series.len(), 0);
    assert!(series.is_empty());

    // Aggregations on empty series
    let mean = series.mean().unwrap();
    assert!(mean.is_nan() || mean == 0.0);
    assert_eq!(series.count(), 0);
}

#[test]
fn test_empty_series_slice() {
    let empty: Vec<i32> = vec![];
    let series = Series::from("empty", empty);

    let result = series.slice(0, 0);
    assert!(result.is_ok());
    assert_eq!(result.unwrap().len(), 0);
}

// --- TYPE CONVERSIONS & SAFETY ---

#[test]
fn test_series_downcast_wrong_type_returns_none() {
    let series_i32 = Series::from("nums", vec![1, 2, 3]);
    assert!(
        series_i32
            .as_primitive::<arrow::array::Float64Array>()
            .is_none()
    );

    let series_f64 = Series::from("floats", vec![1.1, 2.2, 3.3]);
    assert!(
        series_f64
            .as_primitive::<arrow::array::Int32Array>()
            .is_none()
    );
}

#[test]
fn test_series_string_value_at_whitespace() {
    let series = Series::from("strings", vec![Some("  hello  "), Some(""), None]);
    assert_eq!(series.value_to_string(0), "  hello  ");
    assert_eq!(series.value_to_string(1), "");
    assert_eq!(series.value_to_string(2), "null");
}

// --- EXTREME VALUES ---

#[test]
fn test_series_extreme_i32_values() {
    let series = Series::from("extreme", vec![i32::MAX, i32::MIN, 0, -1]);
    assert!(series.value_to_string(0).parse::<i32>().is_ok());
    assert_eq!(series.value_to_string(0).parse::<i32>().unwrap(), i32::MAX);
    assert_eq!(series.value_to_string(1).parse::<i32>().unwrap(), i32::MIN);
}

#[test]
fn test_series_arithmetic_near_overflow() {
    let series = Series::from("nums", vec![i32::MAX - 1, i32::MAX - 1]);
    let one = Series::from("one", vec![1, 1]);

    let result = series.add(&one);
    assert!(result.is_ok());
    assert_eq!(result.unwrap().value_to_string(0), i32::MAX.to_string());
}

#[test]
fn test_series_float_special_values() {
    let series = Series::from("floats", vec![f64::INFINITY, f64::NEG_INFINITY, 0.0]);
    assert!(series.value_to_string(0).contains("inf") || series.value_to_string(0).contains("∞"));
    assert_eq!(series.value_to_string(2), "0");
}

// --- SINGLE ELEMENT OPERATIONS ---

#[test]
fn test_single_element_series() {
    let series = Series::from("single", vec![42]);
    assert_eq!(series.len(), 1);
    assert_eq!(series.mean().unwrap(), 42.0);
}

#[test]
fn test_single_element_arithmetic() {
    let s1 = Series::from("s1", vec![10]);
    let s2 = Series::from("s2", vec![5]);

    let sum = s1.add(&s2).unwrap();
    assert_eq!(sum.value_to_string(0), "15");

    let product = s1.multiply(&s2).unwrap();
    assert_eq!(product.value_to_string(0), "50");
}

#[test]
fn test_mean_all_null_returns_nan() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series = Series::from("null_series", all_null);
    let mean = series.mean().unwrap();
    assert!(mean.is_nan(), "Expected NaN, got {}", mean);
}

#[test]
fn test_mean_empty_series_returns_nan() {
    let empty: Vec<i32> = vec![];
    let series = Series::from("empty", empty);
    let mean = series.mean().unwrap();
    assert!(mean.is_nan(), "Expected NaN for empty series, got {}", mean);
}

#[test]
fn test_std_single_value_returns_nan() {
    let single = Series::from("single", vec![42i32]);
    let std_val = single.std().unwrap();
    assert!(
        std_val.is_nan(),
        "Expected NaN for single value std, got {}",
        std_val
    );
}

#[test]
fn test_std_two_values_returns_valid() {
    let two = Series::from("two", vec![10i32, 20]);
    let std_val = two.std().unwrap();
    assert!(!std_val.is_nan());
    assert!(std_val > 0.0);
}

#[test]
fn test_var_all_null_returns_nan() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let series = Series::from("null_series", all_null);
    let var_val = series.var().unwrap();
    assert!(
        var_val.is_nan(),
        "Expected NaN for all-null var, got {}",
        var_val
    );
}

#[test]
fn test_var_single_value_returns_nan() {
    let single = Series::from("single", vec![42i32]);
    let var_val = single.var().unwrap();
    assert!(
        var_val.is_nan(),
        "Expected NaN for single value var, got {}",
        var_val
    );
}

// ============================================================================
// DATE TYPE TESTS
// ============================================================================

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

// ============================================================================
// DATE EDGE CASES
// ============================================================================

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
fn test_date_all_null_drop_null() {
    let all_null: Vec<Option<i32>> = vec![None, None, None];
    let arr = std::sync::Arc::new(arrow::array::Date32Array::from(all_null));
    let d = crate::Series::new("date", arr);
    assert_eq!(d.drop_null().unwrap().len(), 0);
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

// ============================================================================
// DATE COMPARISON OPS
// ============================================================================

#[test]
fn test_date32_comparison_ops() {
    let d = Series::from_date32("d", vec![19700, 19701, 19702]);
    let mask = d.greater_than(crate::Numeric::date32(19700)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "false");
    assert_eq!(mask.value_at(1).unwrap(), "true");
    assert_eq!(mask.value_at(2).unwrap(), "true");

    let lte = d.less_than_or_equal(crate::Numeric::date32(19701)).unwrap();
    assert_eq!(lte.value_at(0).unwrap(), "true");
    assert_eq!(lte.value_at(1).unwrap(), "true");
    assert_eq!(lte.value_at(2).unwrap(), "false");

    let eq = d.equal(crate::Numeric::date32(19701)).unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "false");
    assert_eq!(eq.value_at(1).unwrap(), "true");

    let neq = d.not_equal(crate::Numeric::date32(19701)).unwrap();
    assert_eq!(neq.value_at(0).unwrap(), "true");
    assert_eq!(neq.value_at(1).unwrap(), "false");
}

#[test]
fn test_date64_comparison_ops() {
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64("d", vec![19700 * ms_per_day, 19701 * ms_per_day]);
    let mask = d
        .greater_than(crate::Numeric::date64(19700 * ms_per_day))
        .unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "false");
    assert_eq!(mask.value_at(1).unwrap(), "true");
}

#[test]
fn test_timestamp_ms_comparison_ops() {
    let ms: i64 = 1700000000000;
    let ts = Series::from_timestamp_ms("ts", vec![ms, ms + 1000, ms + 2000]);
    let mask = ts
        .less_than(crate::Numeric::timestamp_millis(ms + 1000))
        .unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "false");
    assert_eq!(mask.value_at(2).unwrap(), "false");
}

// ============================================================================
// DATE64 OPERATION TESTS
// ============================================================================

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
fn test_date64_min_max() {
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64(
        "d",
        vec![19702 * ms_per_day, 19700 * ms_per_day, 19701 * ms_per_day],
    );
    assert_eq!(d.min().unwrap(), ScalarValue::Date64(19700 * ms_per_day));
    assert_eq!(d.max().unwrap(), ScalarValue::Date64(19702 * ms_per_day));
}

// ============================================================================
// TIMESTAMP OPERATION TESTS
// ============================================================================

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

// ============================================================================
// DATE64/TIMESTAMP fill_null TESTS
// ============================================================================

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

// ============================================================================
// YEAR BOUNDARY EDGE CASES
// ============================================================================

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

// ============================================================================
// try_into_date32 TESTS
// ============================================================================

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

// ============================================================================
// PRE-1970 DATE REGRESSION TESTS (rem_euclid bug fix)
// ============================================================================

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
fn test_groupby_minmax_all_null_returns_null() {
    let cat = Series::from("cat", vec!["x", "x"]);
    let vals: Vec<Option<i32>> = vec![None, None];
    let d = Series::from("v", vals);
    let df = crate::DataFrame::new(vec![cat, d]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let min_r = grouped.min("v").unwrap();
    let max_r = grouped.max("v").unwrap();
    // Single group with all nulls: the result is null and keeps Int32.
    let min_col = min_r.column("v_min").unwrap();
    let max_col = max_r.column("v_max").unwrap();
    assert_eq!(min_col.dtype(), &arrow::datatypes::DataType::Int32);
    assert_eq!(min_col.value_at(0).unwrap(), "null");
    assert_eq!(max_col.value_at(0).unwrap(), "null");
}

// ============================================================================
// NEW TESTS: Untrusted types, error paths, edge cases
// ============================================================================

// --- GROUP A: Untested numeric types (i8, i16, u8, u16, u32, u64, f32) ---

#[test]
fn test_series_from_i8() {
    let s = Series::from("x", vec![1i8, 2, 3]);
    assert_eq!(s.name(), "x");
    assert_eq!(s.len(), 3);
    assert_eq!(*s.dtype(), DataType::Int8);
}

#[test]
fn test_series_from_i16() {
    let s = Series::from("x", vec![1i16, 2, 3]);
    assert_eq!(*s.dtype(), DataType::Int16);
    assert_eq!(s.len(), 3);
}

#[test]
fn test_series_from_u8() {
    let s = Series::from("x", vec![1u8, 2, 3]);
    assert_eq!(*s.dtype(), DataType::UInt8);
    assert_eq!(s.len(), 3);
}

#[test]
fn test_series_from_u16() {
    let s = Series::from("x", vec![1u16, 2, 3]);
    assert_eq!(*s.dtype(), DataType::UInt16);
    assert_eq!(s.len(), 3);
}

#[test]
fn test_series_from_u32() {
    let s = Series::from("x", vec![1u32, 2, 3]);
    assert_eq!(*s.dtype(), DataType::UInt32);
    assert_eq!(s.len(), 3);
}

#[test]
fn test_series_from_u64() {
    let s = Series::from("x", vec![1u64, 2, 3]);
    assert_eq!(*s.dtype(), DataType::UInt64);
    assert_eq!(s.len(), 3);
}

#[test]
fn test_series_from_float32() {
    let s = Series::from("x", vec![1.0f32, 2.5, -3.0]);
    assert_eq!(*s.dtype(), DataType::Float32);
    assert_eq!(s.len(), 3);
}

// --- GROUP B: Arithmetic overflow errors ---

#[test]
fn test_add_overflow_int32() {
    let a = Series::from("a", vec![i32::MAX]);
    let b = Series::from("b", vec![1i32]);
    let err = a.add(&b);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::ArithmeticOverflow(_))));
}

#[test]
fn test_subtract_overflow_int32() {
    let a = Series::from("a", vec![i32::MIN]);
    let b = Series::from("b", vec![1i32]);
    let err = a.subtract(&b);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::ArithmeticOverflow(_))));
}

#[test]
fn test_multiply_overflow_int32() {
    let a = Series::from("a", vec![i32::MAX / 2 + 1]);
    let b = Series::from("b", vec![2i32]);
    let err = a.multiply(&b);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::ArithmeticOverflow(_))));
}

// --- GROUP C: Float64 division by zero ---

#[test]
fn test_divide_by_zero_float64() {
    let a = Series::from("a", vec![10.0f64]);
    let b = Series::from("b", vec![0.0f64]);
    let err = a.divide(&b);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::DivisionByZero)));
}

// --- GROUP D: Comparison operations with numeric scalars ---

#[test]
fn test_comparison_numeric_int32() {
    let s = Series::from("x", vec![1i32, 5, 10]);
    assert_eq!(s.greater_than(Numeric::int32(4)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::int32(6)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::int32(5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::int32(5)).unwrap().len(), 3);
    assert_eq!(s.greater_than_or_equal(Numeric::int32(5)).unwrap().len(), 3);
    assert_eq!(s.less_than_or_equal(Numeric::int32(5)).unwrap().len(), 3);
}

#[test]
fn test_comparison_numeric_int64() {
    let s = Series::from("x", vec![1i64, 5, 10]);
    assert_eq!(s.greater_than(Numeric::int64(4)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::int64(6)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::int64(5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::int64(5)).unwrap().len(), 3);
}

#[test]
fn test_comparison_numeric_float32() {
    let s = Series::from("x", vec![1.0f32, 5.5, 10.0]);
    assert_eq!(s.greater_than(Numeric::float32(4.0)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::float32(6.0)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::float32(5.5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::float32(5.5)).unwrap().len(), 3);
}

#[test]
fn test_comparison_numeric_float64() {
    let s = Series::from("x", vec![1.0, 5.5, 10.0]);
    assert_eq!(s.greater_than(Numeric::float64(4.0)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::float64(6.0)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::float64(5.5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::float64(5.5)).unwrap().len(), 3);
}

#[test]
fn test_greater_than_or_equal_all_types() {
    let s_i32 = Series::from("x", vec![1i32, 2, 3]);
    let s_f64 = Series::from("x", vec![1.0, 2.0, 3.0]);
    let s_date = Series::from_date32("d", vec![19700, 19701, 19702]);

    assert_eq!(
        s_i32
            .greater_than_or_equal(Numeric::int32(2))
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        s_f64
            .greater_than_or_equal(Numeric::float64(2.0))
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        s_date
            .greater_than_or_equal(Numeric::date32(19701))
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn test_less_than_or_equal_all_types() {
    let s_i32 = Series::from("x", vec![1i32, 2, 3]);
    let s_f64 = Series::from("x", vec![1.0, 2.0, 3.0]);
    let s_date = Series::from_date32("d", vec![19700, 19701, 19702]);

    assert_eq!(
        s_i32.less_than_or_equal(Numeric::int32(2)).unwrap().len(),
        3
    );
    assert_eq!(
        s_f64
            .less_than_or_equal(Numeric::float64(2.0))
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        s_date
            .less_than_or_equal(Numeric::date32(19701))
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn test_comparison_null_propagation() {
    let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    let mask = s.greater_than(Numeric::int32(0)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "null");
    assert_eq!(mask.value_at(2).unwrap(), "true");

    let eq = s.equal(Numeric::int32(3)).unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "false");
    assert_eq!(eq.value_at(1).unwrap(), "null");
    assert_eq!(eq.value_at(2).unwrap(), "true");

    let neq = s.not_equal(Numeric::int32(3)).unwrap();
    assert_eq!(neq.value_at(0).unwrap(), "true");
    assert_eq!(neq.value_at(1).unwrap(), "null");
    assert_eq!(neq.value_at(2).unwrap(), "false");
}

#[test]
fn test_comparison_boolean() {
    let s = Series::from("x", vec![true, false, true]);
    let eq = s.equal(Numeric::boolean(true)).unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "true");
    assert_eq!(eq.value_at(1).unwrap(), "false");
    assert_eq!(eq.value_at(2).unwrap(), "true");
}

#[test]
fn test_comparison_string_literals() {
    let s = Series::from("name", vec!["alice", "bob", "carol"]);

    let eq = s.equal("bob").unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "false");
    assert_eq!(eq.value_at(1).unwrap(), "true");
    assert_eq!(eq.value_at(2).unwrap(), "false");

    let neq = s.not_equal("bob").unwrap();
    assert_eq!(neq.value_at(1).unwrap(), "false");

    let gt = s.greater_than("bob").unwrap();
    assert_eq!(gt.value_at(0).unwrap(), "false");
    assert_eq!(gt.value_at(1).unwrap(), "false");
    assert_eq!(gt.value_at(2).unwrap(), "true");

    let gte = s.greater_than_or_equal("bob").unwrap();
    assert_eq!(gte.value_at(1).unwrap(), "true");

    let lt = s.less_than("bob").unwrap();
    assert_eq!(lt.value_at(0).unwrap(), "true");
    assert_eq!(lt.value_at(2).unwrap(), "false");

    let lte = s.less_than_or_equal("bob").unwrap();
    assert_eq!(lte.value_at(1).unwrap(), "true");

    let owned = s.equal("bob".to_string()).unwrap();
    assert_eq!(owned.value_at(1).unwrap(), "true");
}

#[test]
fn test_comparison_string_numeric_ctrs() {
    let s = Series::from("name", vec!["alice", "bob", "carol"]);

    let eq = s.equal(Numeric::utf8("bob")).unwrap();
    assert_eq!(eq.value_at(1).unwrap(), "true");

    let null = Series::from("x", vec![Some("a"), None, Some("c")]);
    let null_eq = null.equal(Numeric::null_utf8()).unwrap();
    assert_eq!(null_eq.value_at(0).unwrap(), "null");
    assert_eq!(null_eq.value_at(1).unwrap(), "null");
    assert_eq!(null_eq.value_at(2).unwrap(), "null");

    let mask = s.equal(Numeric::null_utf8()).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "null");
    assert_eq!(mask.value_at(1).unwrap(), "null");
    assert_eq!(mask.value_at(2).unwrap(), "null");
}

#[test]
fn test_comparison_string_null_propagation() {
    let s = Series::from("x", vec![Some("a"), None, Some("c")]);
    let mask = s.equal("a").unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "null");
    assert_eq!(mask.value_at(2).unwrap(), "false");
}

#[test]
fn test_comparison_date64() {
    let s = Series::from_date64("d", vec![0, 86_400_000, 2 * 86_400_000]);
    let gt = s.greater_than(Numeric::date64(0)).unwrap();
    assert_eq!(gt.value_at(0).unwrap(), "false");
    assert_eq!(gt.value_at(1).unwrap(), "true");
    assert_eq!(gt.value_at(2).unwrap(), "true");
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
fn test_min_max_nan_position_independent() {
    // A leading NaN used to poison min/max because every comparison with
    // NaN is false. NaN is now ignored regardless of position.
    let s = Series::from("x", vec![f64::NAN, 1.0, 2.0]);
    assert_eq!(s.min().unwrap(), ScalarValue::Float64(1.0));
    assert_eq!(s.max().unwrap(), ScalarValue::Float64(2.0));

    let s = Series::from("x", vec![1.0, 2.0, f64::NAN]);
    assert_eq!(s.min().unwrap(), ScalarValue::Float64(1.0));
    assert_eq!(s.max().unwrap(), ScalarValue::Float64(2.0));
}

#[test]
fn test_min_max_all_nan_returns_none() {
    let s = Series::from("x", vec![f64::NAN, f64::NAN]);
    assert_eq!(s.min().unwrap(), ScalarValue::Null);
    assert_eq!(s.max().unwrap(), ScalarValue::Null);
}

#[test]
fn test_min_max_int64_above_2pow53() {
    // Values above 2^53 must be compared natively, not through f64.
    let s = Series::from(
        "x",
        vec![
            9_007_199_254_740_992i64,
            9_007_199_254_740_994,
            9_007_199_254_740_993,
        ],
    );
    assert_eq!(s.min().unwrap(), ScalarValue::Int64(9_007_199_254_740_992));
    assert_eq!(s.max().unwrap(), ScalarValue::Int64(9_007_199_254_740_994));
}

// --- GROUP E: try_into_date32 format errors ---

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

// --- GROUP F: fill_null error paths ---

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

// --- GROUP G: Aggregation with Int64 and Float32 ---

#[test]
fn test_aggregation_int64() {
    let s = Series::from("x", vec![1i64, 2, 3, 4, 5]);
    assert_eq!(s.mean().unwrap(), 3.0);
    assert!(s.std().unwrap().is_finite());
    assert!(s.var().unwrap().is_finite());
}

#[test]
fn test_aggregation_float32() {
    let s = Series::from("x", vec![1.0f32, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(s.mean().unwrap(), 3.0);
    assert!(s.std().unwrap().is_finite());
    assert!(s.var().unwrap().is_finite());
}

// ============================================================================
// GROUP L: Larger data tests (20-30 elements)
// ============================================================================

#[test]
fn test_sum_mean_large_int32() {
    let vals: Vec<i32> = (1..=30).collect();
    let s = Series::from("x", vals);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(465));
    assert!((s.mean().unwrap() - 15.5).abs() < 1e-10);
}

#[test]
fn test_min_max_large_float64() {
    let vals: Vec<f64> = (0..30).map(|i| (i as f64).sin()).collect();
    let s = Series::from("x", vals);
    let expected_min = (0..30)
        .map(|i| (i as f64).sin())
        .fold(f64::INFINITY, f64::min);
    let expected_max = (0..30)
        .map(|i| (i as f64).sin())
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(s.min().unwrap(), ScalarValue::Float64(expected_min));
    assert_eq!(s.max().unwrap(), ScalarValue::Float64(expected_max));
}

#[test]
fn test_std_var_large_known_values() {
    let mut vals = Vec::new();
    vals.extend(std::iter::repeat_n(1.0f64, 10));
    vals.extend(std::iter::repeat_n(2.0f64, 10));
    vals.extend(std::iter::repeat_n(3.0f64, 10));
    let s = Series::from("x", vals);
    assert!((s.mean().unwrap() - 2.0).abs() < 1e-10);
    assert!(s.std().unwrap() > 0.0);
    assert!(s.var().unwrap() > 0.0);
}

#[test]
fn test_count_non_null_large_mixed() {
    let vals: Vec<Option<i32>> = (0..30)
        .map(|i| if i % 6 == 0 { None } else { Some(i) })
        .collect();
    let s = Series::from("x", vals);
    assert_eq!(s.len(), 30);
    assert_eq!(s.count_non_null(), 25);
}

// ============================================================================
// EXPANDED COVERAGE: Float64 null handling, arithmetic, edge cases
// ============================================================================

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

#[test]
fn test_add_float64_success() {
    let a = Series::from("a", vec![1.5, 2.5, 3.5]);
    let b = Series::from("b", vec![0.5, 1.0, 1.5]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.len(), 3);
}

#[test]
fn test_subtract_float64_success() {
    let a = Series::from("a", vec![10.0, 7.5, 5.0]);
    let b = Series::from("b", vec![3.0, 1.5, 5.0]);
    let c = a.subtract(&b).unwrap();
    assert_eq!(c.len(), 3);
}

#[test]
fn test_multiply_float64_success() {
    let a = Series::from("a", vec![2.0, 3.0, 4.0]);
    let b = Series::from("b", vec![1.5, 2.0, 0.5]);
    let c = a.multiply(&b).unwrap();
    assert_eq!(c.len(), 3);
}

#[test]
fn test_divide_float64_success() {
    let a = Series::from("a", vec![10.0, 6.0, 3.0]);
    let b = Series::from("b", vec![2.0, 3.0, 0.5]);
    let c = a.divide(&b).unwrap();
    assert_eq!(c.len(), 3);
}

#[test]
fn test_add_float64_special_values() {
    let a = Series::from("a", vec![f64::NAN, f64::INFINITY, 1.0]);
    let b = Series::from("b", vec![1.0, 1.0, f64::NAN]);
    let c = a.add(&b).unwrap();
    assert!(c.value_at(0).unwrap().contains("NaN"));
    assert!(c.value_at(1).unwrap().contains("inf"));
    assert!(c.value_at(2).unwrap().contains("NaN"));
}

#[test]
fn test_arithmetic_empty_series() {
    let a = Series::from("a", Vec::<f64>::new());
    let b = Series::from("b", Vec::<f64>::new());
    let c = a.add(&b).unwrap();
    assert_eq!(c.len(), 0);
}

#[test]
fn test_add_float32_success() {
    let a = Series::from("a", vec![1.5f32, 2.5, 3.5]);
    let b = Series::from("b", vec![0.5f32, 1.0, 1.5]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.len(), 3);
    assert_eq!(c.value_at(0).unwrap(), "2");
    assert_eq!(c.value_at(1).unwrap(), "3.5");
    assert_eq!(c.value_at(2).unwrap(), "5");
}

#[test]
fn test_subtract_float32_success() {
    let a = Series::from("a", vec![10.0f32, 7.5, 5.0]);
    let b = Series::from("b", vec![3.0f32, 1.5, 5.0]);
    let c = a.subtract(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "7");
    assert_eq!(c.value_at(1).unwrap(), "6");
    assert_eq!(c.value_at(2).unwrap(), "0");
}

#[test]
fn test_multiply_float32_success() {
    let a = Series::from("a", vec![2.0f32, 3.0, 4.0]);
    let b = Series::from("b", vec![1.5f32, 2.0, 0.5]);
    let c = a.multiply(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "3");
    assert_eq!(c.value_at(1).unwrap(), "6");
    assert_eq!(c.value_at(2).unwrap(), "2");
}

#[test]
fn test_divide_float32_success() {
    let a = Series::from("a", vec![10.0f32, 6.0, 3.0]);
    let b = Series::from("b", vec![2.0f32, 3.0, 0.5]);
    let c = a.divide(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "5");
    assert_eq!(c.value_at(1).unwrap(), "2");
    assert_eq!(c.value_at(2).unwrap(), "6");
}

#[test]
fn test_arithmetic_float32_null_propagation() {
    let a = Series::from("a", vec![Some(1.0f32), None, Some(3.0)]);
    let b = Series::from("b", vec![Some(2.0f32), Some(2.0), None]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "3");
    assert_eq!(c.value_at(1).unwrap(), "null");
    assert_eq!(c.value_at(2).unwrap(), "null");
}

#[test]
fn test_divide_float32_by_zero_errors() {
    let a = Series::from("a", vec![1.0f32, 2.0]);
    let b = Series::from("b", vec![0.0f32, 4.0]);
    assert!(matches!(
        a.divide(&b).unwrap_err(),
        RusticFramesError::DivisionByZero
    ));
}

#[test]
fn test_add_float32_special_values() {
    let a = Series::from("a", vec![f32::NAN, f32::INFINITY, 1.0]);
    let b = Series::from("b", vec![1.0, 1.0, f32::NAN]);
    let c = a.add(&b).unwrap();
    assert!(c.value_at(0).unwrap().contains("NaN"));
    assert!(c.value_at(1).unwrap().contains("inf"));
    assert!(c.value_at(2).unwrap().contains("NaN"));
}

#[test]
fn test_arithmetic_float32_chunk_boundaries() {
    // Lengths around the 8-lane SIMD chunk size exercise the fast path,
    // the scalar remainder, and the full-scalar fallback.
    for len in [0usize, 1, 7, 8, 9, 16, 17, 1000] {
        let a: Vec<f32> = (0..len).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..len).map(|i| (i * 2) as f32).collect();
        let sa = Series::from("a", a);
        let sb = Series::from("b", b);
        let c = sa.add(&sb).unwrap();
        assert_eq!(c.len(), len);
        for i in [0, len.saturating_sub(1)] {
            if len > 0 {
                assert_eq!(
                    c.value_at(i).unwrap(),
                    (i as f32 + (i * 2) as f32).to_string()
                );
            }
        }
    }
}

#[test]
fn test_arithmetic_float32_mixed_type_errors() {
    let a = Series::from("a", vec![1.0f32, 2.0]);
    let b = Series::from("b", vec![1i32, 2]);
    assert!(a.add(&b).is_err());
}

#[test]
fn test_add_int32_chunk_boundaries() {
    // Lengths around the 8-lane SIMD chunk size exercise the fast path,
    // the scalar remainder, and the full-scalar fallback.
    for len in [0usize, 1, 7, 8, 9, 16, 17, 1000] {
        let a: Vec<i32> = (0..len).map(|i| i as i32).collect();
        let b: Vec<i32> = (0..len).map(|i| (i * 3) as i32).collect();
        let sa = Series::from("a", a);
        let sb = Series::from("b", b);
        let c = sa.add(&sb).unwrap();
        assert_eq!(c.len(), len);
        for i in [0, len.saturating_sub(1)] {
            if len > 0 {
                assert_eq!(
                    c.value_at(i).unwrap(),
                    (i as i32 + (i * 3) as i32).to_string()
                );
            }
        }
    }
}

#[test]
fn test_subtract_int32_chunk_boundaries() {
    for len in [0usize, 1, 7, 8, 9, 16, 17, 1000] {
        let a: Vec<i32> = (0..len).map(|i| (i * 5) as i32).collect();
        let b: Vec<i32> = (0..len).map(|i| (i * 2) as i32).collect();
        let sa = Series::from("a", a);
        let sb = Series::from("b", b);
        let c = sa.subtract(&sb).unwrap();
        assert_eq!(c.len(), len);
        for i in [0, len.saturating_sub(1)] {
            if len > 0 {
                assert_eq!(
                    c.value_at(i).unwrap(),
                    ((i * 5) as i32 - (i * 2) as i32).to_string()
                );
            }
        }
    }
}

#[test]
fn test_add_int32_overflow_in_first_chunk() {
    let mut a: Vec<i32> = vec![1; 8];
    a[2] = i32::MAX;
    let mut b: Vec<i32> = vec![1; 8];
    b[2] = 1;
    let err = Series::from("a", a).add(&Series::from("b", b)).unwrap_err();
    assert!(format!("{}", err).contains("overflows Int32 at index 2"));
}

#[test]
fn test_add_int32_overflow_in_later_chunk() {
    // 20 values: the 9th chunk boundary is crossed before the overflow,
    // so the error must report the absolute index.
    let mut a: Vec<i32> = vec![0; 20];
    a[17] = i32::MAX;
    let mut b: Vec<i32> = vec![0; 20];
    b[17] = 1;
    let err = Series::from("a", a).add(&Series::from("b", b)).unwrap_err();
    assert!(format!("{}", err).contains("overflows Int32 at index 17"));
}

#[test]
fn test_subtract_int32_overflow_at_min() {
    let mut a: Vec<i32> = vec![0; 9];
    a[8] = i32::MIN;
    let mut b: Vec<i32> = vec![0; 9];
    b[8] = 1;
    let err = Series::from("a", a)
        .subtract(&Series::from("b", b))
        .unwrap_err();
    assert!(format!("{}", err).contains("overflows Int32 at index 8"));
}

#[test]
fn test_add_int32_with_nulls_skips_overflow_check() {
    // Null lanes must not trigger the overflow error: only valid pairs
    // are checked, matching the scalar semantics.
    let a = Series::from("a", vec![Some(1i32), None]);
    let b = Series::from("b", vec![Some(2i32), Some(i32::MAX)]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "3");
    assert_eq!(c.value_at(1).unwrap(), "null");
}

#[test]
fn test_add_int64_success() {
    let a = Series::from("a", vec![1i64, 2, 3]);
    let b = Series::from("b", vec![4i64, 5, 6]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "5");
    assert_eq!(c.value_at(1).unwrap(), "7");
    assert_eq!(c.value_at(2).unwrap(), "9");
}

#[test]
fn test_subtract_int64_success() {
    let a = Series::from("a", vec![10i64, 7, 5]);
    let b = Series::from("b", vec![3i64, 1, 5]);
    let c = a.subtract(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "7");
    assert_eq!(c.value_at(2).unwrap(), "0");
}

#[test]
fn test_multiply_int64_success() {
    let a = Series::from("a", vec![2i64, 3]);
    let b = Series::from("b", vec![4i64, 5]);
    let c = a.multiply(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "8");
    assert_eq!(c.value_at(1).unwrap(), "15");
}

#[test]
fn test_divide_int64_success() {
    let a = Series::from("a", vec![10i64, 6]);
    let b = Series::from("b", vec![2i64, 3]);
    let c = a.divide(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "5");
    assert_eq!(c.value_at(1).unwrap(), "2");
}

#[test]
fn test_modulo_int64_success() {
    let a = Series::from("a", vec![10i64, 15]);
    let b = Series::from("b", vec![3i64, 4]);
    let c = a.modulo(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "1");
    assert_eq!(c.value_at(1).unwrap(), "3");
}

#[test]
fn test_modulo_int64_by_zero_errors() {
    let a = Series::from("a", vec![10i64, 15]);
    let b = Series::from("b", vec![0i64, 3]);
    assert!(matches!(
        a.modulo(&b).unwrap_err(),
        RusticFramesError::DivisionByZero
    ));
}

#[test]
fn test_modulo_int64_negative_numbers() {
    // Rust's `%` remainder semantics: the result takes the dividend's sign.
    let a = Series::from("a", vec![-10i64, 10, -7]);
    let b = Series::from("b", vec![3i64, -3, 4]);
    let c = a.modulo(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "-1");
    assert_eq!(c.value_at(1).unwrap(), "1");
    assert_eq!(c.value_at(2).unwrap(), "-3");
}

#[test]
fn test_modulo_int64_min_by_neg_one_errors() {
    let a = Series::from("a", vec![i64::MIN]);
    let b = Series::from("b", vec![-1i64]);
    let err = a.modulo(&b).unwrap_err();
    assert!(format!("{}", err).contains("overflows Int64"));
}

#[test]
fn test_arithmetic_float64_chunk_boundaries() {
    // Lengths around the 4-lane SIMD chunk size exercise the fast path,
    // the scalar remainder, and the full-scalar fallback.
    for len in [0usize, 1, 3, 4, 5, 8, 9, 1000] {
        let a: Vec<f64> = (0..len).map(|i| i as f64).collect();
        let b: Vec<f64> = (0..len).map(|i| (i * 2 + 1) as f64).collect();
        let sa = Series::from("a", a);
        let sb = Series::from("b", b);
        let c = sa.add(&sb).unwrap();
        assert_eq!(c.len(), len);
        for i in [0, len.saturating_sub(1)] {
            if len > 0 {
                assert_eq!(
                    c.value_at(i).unwrap(),
                    (i as f64 + (i * 2 + 1) as f64).to_string()
                );
            }
        }
    }
}

#[test]
fn test_divide_float64_chunk_boundaries() {
    for len in [0usize, 1, 3, 4, 5, 8, 9, 1000] {
        let a: Vec<f64> = (0..len).map(|i| (i * 3) as f64).collect();
        let b: Vec<f64> = (0..len).map(|i| (i + 1) as f64).collect();
        let c = Series::from("a", a).divide(&Series::from("b", b)).unwrap();
        assert_eq!(c.len(), len);
        if len > 0 {
            assert_eq!(c.value_at(0).unwrap(), "0");
            let last = len - 1;
            let expected = (last * 3) as f64 / (last + 1) as f64;
            assert_eq!(c.value_at(last).unwrap(), expected.to_string());
        }
    }
}

#[test]
fn test_add_int64_chunk_boundaries() {
    // Lengths around the 4-lane SIMD chunk size exercise the fast path,
    // the scalar remainder, and the full-scalar fallback.
    for len in [0usize, 1, 3, 4, 5, 8, 9, 1000] {
        let a: Vec<i64> = (0..len).map(|i| i as i64).collect();
        let b: Vec<i64> = (0..len).map(|i| (i * 7) as i64).collect();
        let sa = Series::from("a", a);
        let sb = Series::from("b", b);
        let c = sa.add(&sb).unwrap();
        assert_eq!(c.len(), len);
        for i in [0, len.saturating_sub(1)] {
            if len > 0 {
                assert_eq!(
                    c.value_at(i).unwrap(),
                    (i as i64 + (i * 7) as i64).to_string()
                );
            }
        }
    }
}

#[test]
fn test_subtract_int64_chunk_boundaries() {
    for len in [0usize, 1, 3, 4, 5, 8, 9, 1000] {
        let a: Vec<i64> = (0..len).map(|i| (i * 11) as i64).collect();
        let b: Vec<i64> = (0..len).map(|i| (i * 4) as i64).collect();
        let sa = Series::from("a", a);
        let sb = Series::from("b", b);
        let c = sa.subtract(&sb).unwrap();
        assert_eq!(c.len(), len);
        for i in [0, len.saturating_sub(1)] {
            if len > 0 {
                assert_eq!(
                    c.value_at(i).unwrap(),
                    ((i * 11) as i64 - (i * 4) as i64).to_string()
                );
            }
        }
    }
}

#[test]
fn test_add_int64_overflow_in_later_chunk() {
    let mut a: Vec<i64> = vec![0; 10];
    a[9] = i64::MAX;
    let mut b: Vec<i64> = vec![0; 10];
    b[9] = 1;
    let err = Series::from("a", a).add(&Series::from("b", b)).unwrap_err();
    assert!(format!("{}", err).contains("overflows Int64 at index 9"));
}

#[test]
fn test_subtract_int64_overflow_at_min() {
    let mut a: Vec<i64> = vec![0; 5];
    a[4] = i64::MIN;
    let mut b: Vec<i64> = vec![0; 5];
    b[4] = 1;
    let err = Series::from("a", a)
        .subtract(&Series::from("b", b))
        .unwrap_err();
    assert!(format!("{}", err).contains("overflows Int64 at index 4"));
}

#[test]
fn test_multiply_int64_overflow_scalar_path() {
    let a = Series::from("a", vec![i64::MAX, 1]);
    let b = Series::from("b", vec![2i64, 1]);
    let err = a.multiply(&b).unwrap_err();
    assert!(format!("{}", err).contains("overflows Int64 at index 0"));
}

#[test]
fn test_divide_int64_by_zero_errors() {
    let a = Series::from("a", vec![10i64, 20]);
    let b = Series::from("b", vec![0i64, 4]);
    assert!(matches!(
        a.divide(&b).unwrap_err(),
        RusticFramesError::DivisionByZero
    ));
}

#[test]
fn test_add_int64_null_propagation() {
    let a = Series::from("a", vec![Some(1i64), None, Some(3)]);
    let b = Series::from("b", vec![Some(2i64), Some(2), None]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "3");
    assert_eq!(c.value_at(1).unwrap(), "null");
    assert_eq!(c.value_at(2).unwrap(), "null");
}

#[test]
fn test_arithmetic_int64_mixed_type_errors() {
    let a = Series::from("a", vec![1i64, 2]);
    let b = Series::from("b", vec![1.0f64, 2.0]);
    assert!(a.add(&b).is_err());
}

#[test]
fn test_add_float64_nulls_across_chunk_boundaries() {
    // Nulls in the SIMD chunk, in the scalar remainder, and on both sides
    // must propagate without affecting the valid lanes.
    let a = Series::from(
        "a",
        vec![
            Some(1.0),
            None,
            Some(3.0),
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(7.0),
            Some(8.0),
            Some(9.0),
        ],
    );
    let b = Series::from(
        "b",
        vec![
            Some(10.0),
            Some(2.0),
            None,
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(7.0),
            Some(8.0),
            None,
        ],
    );
    let c = a.add(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "11");
    assert_eq!(c.value_at(1).unwrap(), "null");
    assert_eq!(c.value_at(2).unwrap(), "null");
    assert_eq!(c.value_at(3).unwrap(), "8");
    assert_eq!(c.value_at(8).unwrap(), "null");
}

#[test]
fn test_divide_float64_zero_on_null_lane_is_ignored() {
    // A zero divisor on a lane that is null on either side must not
    // trigger DivisionByZero: only valid pairs are checked.
    let a = Series::from("a", vec![Some(1.0), None, Some(8.0), Some(6.0)]);
    let b = Series::from("b", vec![Some(2.0), Some(0.0), Some(2.0), None]);
    let c = a.divide(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "0.5");
    assert_eq!(c.value_at(1).unwrap(), "null");
    assert_eq!(c.value_at(2).unwrap(), "4");
    assert_eq!(c.value_at(3).unwrap(), "null");
}

#[test]
fn test_divide_float32_zero_on_null_lane_is_ignored() {
    let a = Series::from("a", vec![Some(1.0f32), Some(4.0), None, Some(3.0)]);
    let b = Series::from("b", vec![Some(2.0f32), Some(4.0), Some(0.0), Some(3.0)]);
    let c = a.divide(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "0.5");
    assert_eq!(c.value_at(1).unwrap(), "1");
    assert_eq!(c.value_at(2).unwrap(), "null");
    assert_eq!(c.value_at(3).unwrap(), "1");
}

#[test]
fn test_add_float32_nulls_across_chunk_boundaries() {
    // 20 values cross the 8-lane chunk boundary with nulls in the chunk,
    // the remainder, and on both sides.
    let a = Series::from(
        "a",
        vec![
            Some(1.0f32),
            None,
            Some(3.0),
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(7.0),
            Some(8.0),
            Some(9.0),
            Some(10.0),
            Some(11.0),
            Some(12.0),
            Some(13.0),
            Some(14.0),
            Some(15.0),
            Some(16.0),
            None,
            Some(18.0),
            Some(19.0),
            Some(20.0),
        ],
    );
    let b = Series::from(
        "b",
        vec![
            Some(10.0f32),
            Some(2.0),
            None,
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(7.0),
            Some(8.0),
            Some(9.0),
            Some(10.0),
            Some(11.0),
            Some(12.0),
            Some(13.0),
            Some(14.0),
            Some(15.0),
            None,
            Some(17.0),
            Some(18.0),
            Some(19.0),
            Some(20.0),
        ],
    );
    let c = a.add(&b).unwrap();
    assert_eq!(c.value_at(0).unwrap(), "11");
    assert_eq!(c.value_at(1).unwrap(), "null");
    assert_eq!(c.value_at(2).unwrap(), "null");
    assert_eq!(c.value_at(3).unwrap(), "8");
    assert_eq!(c.value_at(9).unwrap(), "20");
    assert_eq!(c.value_at(15).unwrap(), "null");
    assert_eq!(c.value_at(16).unwrap(), "null");
    assert_eq!(c.value_at(17).unwrap(), "36");
    assert_eq!(c.value_at(19).unwrap(), "40");
}

#[test]
fn test_multiply_float64_nulls_across_chunk_boundaries() {
    // Nine values cross the 4-lane chunk boundary with nulls in both the
    // chunk and the scalar remainder.
    let len = 9usize;
    let a: Vec<Option<f64>> = (0..len)
        .map(|i| {
            if i % 4 == 1 {
                None
            } else {
                Some((i + 1) as f64)
            }
        })
        .collect();
    let b: Vec<Option<f64>> = (0..len)
        .map(|i| if i % 3 == 2 { None } else { Some(2.0) })
        .collect();
    let c = Series::from("a", a)
        .multiply(&Series::from("b", b))
        .unwrap();
    assert_eq!(c.value_at(0).unwrap(), "2");
    assert_eq!(c.value_at(1).unwrap(), "null");
    assert_eq!(c.value_at(2).unwrap(), "null");
    assert_eq!(c.value_at(3).unwrap(), "8");
    assert_eq!(c.value_at(4).unwrap(), "10");
    assert_eq!(c.value_at(5).unwrap(), "null");
    assert_eq!(c.value_at(6).unwrap(), "14");
    assert_eq!(c.value_at(7).unwrap(), "16");
    assert_eq!(c.value_at(8).unwrap(), "null");
}

#[test]
fn test_modulo_float64_type_mismatch() {
    let a = Series::from("a", vec![10.0, 20.0]);
    let b = Series::from("b", vec![3.0, 4.0]);
    let result = a.modulo(&b);
    assert!(result.is_err());
    assert!(format!("{}", result.unwrap_err()).contains("not supported"));
}

#[test]
fn test_min_max_float_with_nan_values() {
    let vals: Vec<Option<f64>> = vec![
        Some(1.0),
        Some(f64::NAN),
        Some(2.0),
        Some(f64::NAN),
        Some(0.5),
    ];
    let s = Series::from("x", vals);
    let min_result = s.min().unwrap();
    let max_result = s.max().unwrap();
    assert_eq!(min_result, ScalarValue::Float64(0.5));
    assert_eq!(max_result, ScalarValue::Float64(2.0));
}

#[test]
fn test_std_var_exact_zero() {
    let s = Series::from("x", vec![5.0, 5.0, 5.0]);
    let var = s.var().unwrap();
    let std = s.std().unwrap();
    assert!((var - 0.0).abs() < 1e-10);
    assert!((std - 0.0).abs() < 1e-10);
}

#[test]
fn test_var_float64_chunk_boundaries() {
    // Lengths around the 4-lane SIMD chunk size exercise the fast path,
    // the scalar remainder, and the full-scalar fallback. The expected
    // value is computed with a two-pass scalar formula.
    for len in [0usize, 1, 2, 3, 4, 5, 8, 9, 17, 1000] {
        let vals: Vec<f64> = (0..len).map(|i| i as f64).collect();
        let s = Series::from("x", vals);
        let result = s.var().unwrap();
        if len < 2 {
            assert!(result.is_nan(), "len {len}");
            continue;
        }
        let n = len as f64;
        let mean = (n - 1.0) / 2.0;
        let expected: f64 = (0..len)
            .map(|i| {
                let d = i as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0);
        assert!(
            (result - expected).abs() < 1e-6,
            "len {len}: {result} vs {expected}"
        );
    }
}

#[test]
fn test_var_float64_nan_propagates_without_skipna() {
    let s = Series::from("x", vec![1.0, f64::NAN, 3.0, 4.0]);
    let arrow = crate::AggOptions::new().skipna(false);
    assert!(s.var_with(arrow).unwrap().is_nan());
    assert!(s.std_with(arrow).unwrap().is_nan());
}

#[test]
fn test_var_above_parallel_threshold_with_nulls() {
    // Long enough to take the parallel path when the `rayon` feature is
    // enabled; the result must match the two-pass scalar formula.
    let len = 200_000usize;
    let vals: Vec<Option<f64>> = (0..len)
        .map(|i| {
            if i % 11 == 0 {
                None
            } else {
                Some((i % 500) as f64 - 250.0)
            }
        })
        .collect();
    let s = Series::from("x", vals);
    let valid: Vec<f64> = (0..len)
        .filter(|i| i % 11 != 0)
        .map(|i| (i % 500) as f64 - 250.0)
        .collect();
    let n = valid.len() as f64;
    let mean = valid.iter().sum::<f64>() / n;
    let expected = valid.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    let result = s.var().unwrap();
    assert!((result - expected).abs() < 1e-6, "{result} vs {expected}");
}

#[test]
fn test_std_int64_above_parallel_threshold() {
    let len = 200_000usize;
    let vals: Vec<i64> = (0..len).map(|i| (i % 1000) as i64).collect();
    let s = Series::from("x", vals);
    let valid: Vec<f64> = (0..len).map(|i| (i % 1000) as f64).collect();
    let n = valid.len() as f64;
    let mean = valid.iter().sum::<f64>() / n;
    let expected = (valid.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt();
    let result = s.std().unwrap();
    assert!((result - expected).abs() < 1e-6, "{result} vs {expected}");
}

#[test]
fn test_sum_float64_exact_value() {
    let s = Series::from("x", vec![1.5, 2.5, 3.0]);
    let result = sum_f64_value(&s);
    assert!((result - 7.0).abs() < 1e-10);
}

#[test]
fn test_sum_float64_chunk_boundaries() {
    // Lengths around the 4-lane SIMD chunk size exercise the fast path,
    // the scalar remainder, and the full-scalar fallback.
    for len in [0usize, 1, 3, 4, 5, 8, 9, 1000] {
        let vals: Vec<f64> = (0..len).map(|i| i as f64).collect();
        let s = Series::from("x", vals);
        let expected = (len as f64) * (len as f64 - 1.0) / 2.0;
        let result = sum_f64_value(&s);
        assert!(
            (result - expected).abs() < 1e-6,
            "len {len}: {result} vs {expected}"
        );
    }
}

#[test]
fn test_sum_float64_nan_propagates_without_skipna() {
    let s = Series::from("x", vec![1.0, f64::NAN, 3.0]);
    let arrow = crate::AggOptions::new().skipna(false);
    assert!(matches!(s.sum_with(arrow).unwrap(), ScalarValue::Float64(v) if v.is_nan()));
}

#[test]
fn test_min_max_float64_chunk_boundaries_with_nan() {
    for len in [0usize, 1, 3, 4, 5, 8, 9, 17, 1000] {
        let mut vals: Vec<f64> = (0..len).map(|i| (i as f64) - 500.0).collect();
        if len > 2 {
            vals[1] = f64::NAN;
        }
        if len > 6 {
            vals[6] = f64::NAN;
        }
        let s = Series::from("x", vals);
        let min = s.min().unwrap();
        let max = s.max().unwrap();
        if len == 0 {
            assert_eq!(min, ScalarValue::Null);
            assert_eq!(max, ScalarValue::Null);
        } else {
            assert_eq!(min, ScalarValue::Float64(-500.0));
            assert_eq!(max, ScalarValue::Float64(len as f64 - 1.0 - 500.0));
        }
    }
}

#[test]
fn test_min_max_float64_all_nan_chunked() {
    let vals: Vec<f64> = vec![f64::NAN; 9];
    let s = Series::from("x", vals);
    assert_eq!(s.min().unwrap(), ScalarValue::Null);
    assert_eq!(s.max().unwrap(), ScalarValue::Null);
}

#[test]
fn test_sum_float64_with_nulls_chunk_boundaries() {
    let vals: Vec<Option<f64>> = (0..10)
        .map(|i| if i % 3 == 0 { None } else { Some(i as f64) })
        .collect();
    let s = Series::from("x", vals);
    let expected: f64 = (0..10).filter(|i| i % 3 != 0).map(|i| i as f64).sum();
    assert!((sum_f64_value(&s) - expected).abs() < 1e-10);
}

#[test]
fn test_sum_int32_above_parallel_threshold() {
    // Long enough to take the parallel path when the `rayon` feature is
    // enabled; the result must be identical either way.
    let len = 200_000usize;
    let vals: Vec<i32> = (0..len).map(|i| (i % 1000) as i32).collect();
    let s = Series::from("x", vals);
    let expected: i64 = (0..len).map(|i| (i % 1000) as i64).sum();
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(expected));
}

#[test]
fn test_sum_float64_above_parallel_threshold_with_nulls() {
    let len = 200_000usize;
    let vals: Vec<Option<f64>> = (0..len)
        .map(|i| {
            if i % 7 == 0 {
                None
            } else {
                Some((i % 999) as f64)
            }
        })
        .collect();
    let s = Series::from("x", vals);
    let expected: f64 = (0..len)
        .filter(|i| i % 7 != 0)
        .map(|i| (i % 999) as f64)
        .sum();
    assert_eq!(s.sum().unwrap(), ScalarValue::Float64(expected));
}

#[test]
fn test_sum_int64_above_parallel_threshold() {
    let len = 200_000usize;
    let vals: Vec<i64> = (0..len).map(|i| i as i64).collect();
    let s = Series::from("x", vals);
    let expected = (len as i64) * (len as i64 - 1) / 2;
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(expected));
}

#[test]
fn test_sum_int32_above_parallel_threshold_with_nulls() {
    let len = 200_000usize;
    let vals: Vec<Option<i32>> = (0..len)
        .map(|i| {
            if i % 5 == 0 {
                None
            } else {
                Some((i % 1000) as i32)
            }
        })
        .collect();
    let s = Series::from("x", vals);
    let expected: i64 = (0..len)
        .filter(|i| i % 5 != 0)
        .map(|i| (i % 1000) as i64)
        .sum();
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(expected));
}

#[test]
fn test_aggregations_all_null_above_parallel_threshold() {
    let vals: Vec<Option<f64>> = vec![None; 200_000];
    let s = Series::from("x", vals);
    assert!(s.mean().unwrap().is_nan());
    assert!(s.var().unwrap().is_nan());
    assert!(s.std().unwrap().is_nan());
}

#[test]
fn test_min_max_above_parallel_threshold_with_nan_and_nulls() {
    // Long enough to take the parallel path when the `rayon` feature is
    // enabled; the result must be identical either way.
    let len = 200_000usize;
    let vals: Vec<Option<f64>> = (0..len)
        .map(|i| match i % 13 {
            0 => None,
            1 => Some(f64::NAN),
            _ => Some((i % 10_000) as f64 - 5_000.0),
        })
        .collect();
    let s = Series::from("x", vals);
    assert_eq!(s.min().unwrap(), ScalarValue::Float64(-5_000.0));
    assert_eq!(s.max().unwrap(), ScalarValue::Float64(4_999.0));
}

#[test]
fn test_min_max_above_parallel_threshold_all_nan() {
    let vals: Vec<f64> = vec![f64::NAN; 200_000];
    let s = Series::from("x", vals);
    assert_eq!(s.min().unwrap(), ScalarValue::Null);
    assert_eq!(s.max().unwrap(), ScalarValue::Null);
}

#[test]
fn test_min_max_int64_above_parallel_threshold_native_compare() {
    // Values above 2^53 must be compared natively even in the parallel path.
    let len = 200_000usize;
    let mut vals: Vec<i64> = (0..len).map(|i| (i % 1000) as i64).collect();
    vals[150_000] = 9_007_199_254_740_993;
    vals[150_001] = 9_007_199_254_740_994;
    let s = Series::from("x", vals);
    assert_eq!(s.max().unwrap(), ScalarValue::Int64(9_007_199_254_740_994));
    assert_eq!(s.min().unwrap(), ScalarValue::Int64(0));
}

#[test]
fn test_count_non_null_utf8() {
    let s = Series::from("x", vec![Some("a"), None, Some("b")]);
    assert_eq!(s.count_non_null(), 2);
}

#[test]
fn test_min_unsupported_type_error() {
    let s = Series::from("x", vec!["a", "b", "c"]);
    let result = s.min();
    assert!(result.is_err());
}

#[test]
fn test_max_unsupported_type_error() {
    let s = Series::from("x", vec!["a", "b", "c"]);
    let result = s.max();
    assert!(result.is_err());
}

#[test]
fn test_series_min_max_timestamp_all_units_and_tz() {
    use arrow::array::*;
    let arrays: Vec<arrow::array::ArrayRef> = vec![
        std::sync::Arc::new(TimestampSecondArray::from(vec![3i64, 1, 2])),
        std::sync::Arc::new(TimestampMicrosecondArray::from(vec![3i64, 1, 2])),
        std::sync::Arc::new(TimestampNanosecondArray::from(vec![3i64, 1, 2]).with_timezone("UTC")),
        std::sync::Arc::new(
            TimestampMillisecondArray::from(vec![3i64, 1, 2]).with_timezone("+02:00"),
        ),
    ];
    for arr in arrays {
        let s = Series::new("t", arr);
        let DataType::Timestamp(unit, tz) = s.dtype().clone() else {
            panic!("not a timestamp: {:?}", s.dtype());
        };
        assert!(s.is_date());
        assert_eq!(
            s.min().unwrap(),
            ScalarValue::Timestamp(1, unit, tz.clone())
        );
        assert_eq!(s.max().unwrap(), ScalarValue::Timestamp(3, unit, tz));
    }
}

#[test]
fn test_divide_ignores_zero_divisor_in_null_rows() {
    // Arrow stores 0 under null slots; dividing by a null row must yield
    // null, not a DivisionByZero error, for floats and integers alike.
    let a = Series::from("a", vec![Some(1.0f64), Some(2.0), Some(3.0)]);
    let b = Series::from("b", vec![Some(2.0f64), None, Some(4.0)]);
    let q = a.divide(&b).unwrap();
    assert_eq!(q.value_at(1).unwrap(), "null");
    assert_eq!(q.value_at(2).unwrap(), "0.75");

    let x = Series::from("x", vec![Some(7i64), Some(9)]);
    let y = Series::from("y", vec![None, Some(3i64)]);
    let r = x.modulo(&y).unwrap();
    assert_eq!(r.value_at(0).unwrap(), "null");
    assert_eq!(r.value_at(1).unwrap(), "0");

    // A zero in a valid row is still an error.
    let z = Series::from("z", vec![Some(0.0f64), None, Some(1.0)]);
    assert!(matches!(
        a.divide(&z),
        Err(crate::RusticFramesError::DivisionByZero)
    ));
}

#[test]
fn test_arithmetic_above_parallel_threshold_matches_scalar() {
    let n = 200_000;
    let a: Vec<Option<i64>> = (0..n)
        .map(|i| (i % 13 != 0).then_some(i as i64 * 3))
        .collect();
    let b: Vec<Option<i64>> = (0..n)
        .map(|i| (i % 7 != 0).then_some(5 - i as i64))
        .collect();
    let sum = Series::from("a", a.clone())
        .add(&Series::from("b", b.clone()))
        .unwrap();
    let arr = sum.as_primitive::<arrow::array::Int64Array>().unwrap();
    for i in 0..n {
        let expected = a[i].zip(b[i]).map(|(x, y)| x + y);
        let got = arrow::array::Array::is_valid(arr, i).then(|| arr.value(i));
        assert_eq!(got, expected, "row {i}");
    }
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

// ---- value formatting for every dtype, pinned before the refactor ----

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

// A mask as one word per row: "true", "false" or "null".
fn mask_words(mask: &Series) -> Vec<String> {
    (0..mask.len()).map(|i| mask.value_at(i).unwrap()).collect()
}

// Float columns compare like IEEE and pandas: NaN is never ordered or
// equal (only `!=` holds), -0.0 equals 0.0, nulls stay null.
macro_rules! nan_semantics_tests {
    ($scalar_test:ident, $series_test:ident, $ty:ty, $ctor:path) => {
        #[test]
        fn $scalar_test() {
            let s = Series::from(
                "x",
                vec![Some(<$ty>::NAN), Some(1.0), Some(-0.0), Some(0.0), None],
            );
            let words = |m: Series| mask_words(&m);
            // pandas: s > 1, s == nan, s != nan, s < 0, s == 0, s >= 0, s != 0
            assert_eq!(
                words(s.greater_than($ctor(1.0)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.equal($ctor(<$ty>::NAN)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.not_equal($ctor(<$ty>::NAN)).unwrap()),
                ["true", "true", "true", "true", "null"]
            );
            assert_eq!(
                words(s.less_than($ctor(0.0)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.equal($ctor(0.0)).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.greater_than_or_equal($ctor(0.0)).unwrap()),
                ["false", "true", "true", "true", "null"]
            );
            assert_eq!(
                words(s.less_than_or_equal($ctor(0.0)).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.not_equal($ctor(0.0)).unwrap()),
                ["true", "true", "false", "false", "null"]
            );
            // A NaN scalar: nothing is ordered against it.
            assert_eq!(
                words(s.less_than($ctor(<$ty>::NAN)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.greater_than_or_equal($ctor(<$ty>::NAN)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
        }

        #[test]
        fn $series_test() {
            let s = Series::from(
                "x",
                vec![Some(<$ty>::NAN), Some(1.0), Some(-0.0), Some(0.0), None],
            );
            let t = Series::from(
                "y",
                vec![
                    Some(<$ty>::NAN),
                    Some(<$ty>::NAN),
                    Some(0.0),
                    Some(-0.0),
                    Some(1.0),
                ],
            );
            let words = |m: Series| mask_words(&m);
            // pandas: s.gt(t) / lt / ge / le / eq / ne
            let none = ["false", "false", "false", "false", "null"];
            assert_eq!(words(s.greater_than(t.data().clone()).unwrap()), none);
            assert_eq!(words(s.less_than(t.data().clone()).unwrap()), none);
            assert_eq!(
                words(s.greater_than_or_equal(t.data().clone()).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.less_than_or_equal(t.data().clone()).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.equal(t.data().clone()).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.not_equal(t.data().clone()).unwrap()),
                ["true", "true", "false", "false", "null"]
            );
            // The other way round: NaN on the right only.
            assert_eq!(
                words(t.less_than(s.data().clone()).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
        }
    };
}

nan_semantics_tests!(
    test_float64_comparison_scalar_follows_pandas,
    test_float64_comparison_series_follows_pandas,
    f64,
    Numeric::float64
);
nan_semantics_tests!(
    test_float32_comparison_scalar_follows_pandas,
    test_float32_comparison_series_follows_pandas,
    f32,
    Numeric::float32
);

// sum/mean on every integer width: the sum is exact in `i64` (signed) or
// `u64` (unsigned) and errors when the total does not fit; the mean stays an
// `f64` computed from the exact total.
macro_rules! int_sum_mean_tests {
    ($($name:ident: $ty:ty => $wide:ty, $variant:ident),* $(,)?) => {$(
        #[test]
        fn $name() {
            let total = |exact: i128| -> Result<ScalarValue, RusticFramesError> {
                <$wide>::try_from(exact)
                    .map(ScalarValue::$variant)
                    .map_err(|_| RusticFramesError::ArithmeticOverflow(String::new()))
            };
            let check = |got: Result<ScalarValue, RusticFramesError>,
                         want: Result<ScalarValue, RusticFramesError>| match (got, want) {
                (Ok(g), Ok(w)) => assert_eq!(g, w),
                (Err(RusticFramesError::ArithmeticOverflow(_)), Err(_)) => {}
                (g, w) => panic!("got {g:?}, want {w:?}"),
            };

            // pandas: Series([1, 2, 3, None, 4]).sum() == 10, .mean() == 2.5
            let s = Series::from("x", vec![Some(1 as $ty), Some(2), Some(3), None, Some(4)]);
            check(s.sum(), total(10));
            assert_eq!(s.mean().unwrap(), 2.5);

            // No values: sum is 0 (pandas min_count=0), mean is NaN.
            let nulls = Series::from("x", vec![None::<$ty>, None]);
            check(nulls.sum(), total(0));
            assert!(nulls.mean().unwrap().is_nan());
            let empty = Series::from("x", Vec::<$ty>::new());
            check(empty.sum(), total(0));
            assert!(empty.mean().unwrap().is_nan());

            // Exact at the extremes: the total is exact; it errors only when
            // it does not fit the result type. The mean never errors.
            let ends = vec![<$ty>::MAX, <$ty>::MAX, <$ty>::MIN, 1];
            let exact: i128 = ends.iter().map(|&v| v as i128).sum();
            let s = Series::from("x", ends);
            check(s.sum(), total(exact));
            assert_eq!(s.mean().unwrap(), exact as f64 / 4.0);

            // Long enough for the parallel path, with nulls.
            let vals: Vec<Option<$ty>> = (0..200_000usize)
                .map(|i| (i % 7 != 3).then(|| (i % 100) as $ty))
                .collect();
            let exact: i128 = vals.iter().flatten().map(|&v| v as i128).sum();
            let count = vals.iter().flatten().count();
            let s = Series::from("x", vals);
            check(s.sum(), total(exact));
            assert_eq!(s.mean().unwrap(), exact as f64 / count as f64);
        }
    )*};
}

int_sum_mean_tests!(
    test_sum_mean_int8: i8 => i64, Int64,
    test_sum_mean_int16: i16 => i64, Int64,
    test_sum_mean_int32_exact: i32 => i64, Int64,
    test_sum_mean_int64_exact: i64 => i64, Int64,
    test_sum_mean_uint8: u8 => u64, UInt64,
    test_sum_mean_uint16: u16 => u64, UInt64,
    test_sum_mean_uint32: u32 => u64, UInt64,
    test_sum_mean_uint64: u64 => u64, UInt64,
);

#[test]
fn test_sum_integer_result_types() {
    // pandas: Series([1, 2, 3], dtype="int8").sum() is an int64
    // (numpy promotes small integers to the platform integer).
    let s = Series::from("x", vec![100i8, 100, 100]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(300));
    let s = Series::from("x", vec![200u8, 200]);
    assert_eq!(s.sum().unwrap(), ScalarValue::UInt64(400));
    let s = Series::from("x", vec![-5i16, 2]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(-3));
}

#[test]
fn test_sum_is_exact_above_2_pow_53() {
    // pandas: Series([2**53, 1, 1], dtype="int64").sum() == 2**53 + 2
    let s = Series::from("x", vec![1i64 << 53, 1, 1]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64((1 << 53) + 2));
    // pandas: Series([2**64 - 6, 3], dtype="uint64").sum() == 2**64 - 3
    let s = Series::from("x", vec![u64::MAX - 5, 3]);
    assert_eq!(s.sum().unwrap(), ScalarValue::UInt64(u64::MAX - 2));
    assert_eq!(s.mean().unwrap(), 9.223372036854776e18);
}

#[test]
fn test_sum_overflow_errors_instead_of_wrapping() {
    // pandas wraps these (int64 max + 1 gives int64 min; four times 2^63 as
    // uint64 gives 0); a sum here errors, as Series arithmetic does.
    let s = Series::from("x", vec![i64::MAX, 1]);
    assert!(matches!(
        s.sum(),
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    let s = Series::from("x", vec![i64::MIN, -1]);
    assert!(matches!(
        s.sum(),
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    let s = Series::from("x", vec![1u64 << 63; 4]);
    assert!(matches!(
        s.sum(),
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    let s = Series::from("x", vec![u64::MAX, 1]);
    assert!(matches!(
        s.sum(),
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    // The mean of the same values still works.
    assert_eq!(s.mean().unwrap(), 9.223372036854776e18);
}

#[test]
fn test_sum_overflow_depends_on_the_total_not_the_partials() {
    // The running total leaves the i64 range but the final one is inside it.
    let s = Series::from("x", vec![i64::MAX, 1, -1, -10]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(i64::MAX - 10));
    let s = Series::from("x", vec![i64::MAX, i64::MAX, i64::MIN, i64::MIN, 5]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(3));
    let s = Series::from("x", vec![i64::MIN, i64::MIN, i64::MAX, i64::MAX, 0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(-2));
}

#[test]
fn test_sum_float_types_keep_their_type() {
    let s = Series::from("x", vec![1.5f32, 2.25, 3.0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float32(6.75));
    let s = Series::from("x", vec![1.5f64, 2.25, 3.0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float64(6.75));
    // Float32 is accumulated in f64 and rounded to f32 once, at the end.
    let s = Series::from("x", vec![16_777_216.0f32, 1.0, 1.0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float32(16_777_218.0));
}

#[test]
fn test_sum_float_empty_and_all_null_is_zero() {
    // pandas (min_count=0): empty and all-NaN sums are 0.0
    for len in [0usize, 3] {
        let s = Series::from("x", vec![None::<f64>; len]);
        assert_eq!(s.sum().unwrap(), ScalarValue::Float64(0.0));
        let s = Series::from("x", vec![None::<f32>; len]);
        assert_eq!(s.sum().unwrap(), ScalarValue::Float32(0.0));
    }
    let s = Series::from("x", Vec::<f64>::new());
    assert_eq!(s.sum().unwrap(), ScalarValue::Float64(0.0));
}

#[test]
fn test_sum_unsupported_dtype_still_errors() {
    for s in [
        Series::from("x", vec!["a", "b"]),
        Series::from("x", vec![true, false]),
        Series::from_date32("x", vec![1, 2]),
    ] {
        assert!(matches!(
            s.sum(),
            Err(RusticFramesError::OperationNotSupported(_))
        ));
    }
}

#[test]
fn test_sum_small_cases_are_typed() {
    assert_eq!(
        Series::from("x", Vec::<i32>::new()).sum().unwrap(),
        ScalarValue::Int64(0)
    );
    assert_eq!(
        Series::from("x", vec![42]).sum().unwrap(),
        ScalarValue::Int64(42)
    );
    assert_eq!(
        Series::from("x", vec![1i64, 2, 3, 4, 5]).sum().unwrap(),
        ScalarValue::Int64(15)
    );
    assert_eq!(
        Series::from("x", vec![1.0f32, 2.0, 3.0, 4.0, 5.0])
            .sum()
            .unwrap(),
        ScalarValue::Float32(15.0)
    );
    let mut vals = vec![1.0f64; 10];
    vals.extend(vec![2.0; 10]);
    vals.extend(vec![3.0; 10]);
    assert_eq!(
        Series::from("x", vals).sum().unwrap(),
        ScalarValue::Float64(60.0)
    );
    let vals: Vec<Option<i32>> = (0..30)
        .map(|i| if i % 6 == 0 { None } else { Some(i) })
        .collect();
    let expected: i64 = (1..30).filter(|i| i % 6 != 0).map(|i| i as i64).sum();
    assert_eq!(
        Series::from("x", vals).sum().unwrap(),
        ScalarValue::Int64(expected)
    );
    assert_eq!(
        Series::from("x", vec![None::<f64>; 200_000]).sum().unwrap(),
        ScalarValue::Float64(0.0)
    );
}

// min/max on every integer width. The value comes back in the column's own
// type, as in pandas (an int8 column has an int8 minimum).
macro_rules! int_min_max_tests {
    ($($name:ident: $ty:ty => $variant:ident),* $(,)?) => {$(
        #[test]
        fn $name() {
            // pandas: Series([3, 1, None, 4, 2]).min() == 1, .max() == 4
            let s = Series::from("x", vec![Some(3 as $ty), Some(1), None, Some(4), Some(2)]);
            assert_eq!(s.min().unwrap(), ScalarValue::$variant(1));
            assert_eq!(s.max().unwrap(), ScalarValue::$variant(4));

            let nulls = Series::from("x", vec![None::<$ty>, None]);
            assert_eq!(nulls.min().unwrap(), ScalarValue::Null);
            assert_eq!(nulls.max().unwrap(), ScalarValue::Null);
            let empty = Series::from("x", Vec::<$ty>::new());
            assert_eq!(empty.min().unwrap(), ScalarValue::Null);
            assert_eq!(empty.max().unwrap(), ScalarValue::Null);

            // The extremes of the type are real values, not identities.
            let ends = Series::from("x", vec![<$ty>::MAX, 5, <$ty>::MIN]);
            assert_eq!(ends.min().unwrap(), ScalarValue::$variant(<$ty>::MIN));
            assert_eq!(ends.max().unwrap(), ScalarValue::$variant(<$ty>::MAX));
            let only_max = Series::from("x", vec![Some(<$ty>::MIN), None]);
            assert_eq!(only_max.max().unwrap(), ScalarValue::$variant(<$ty>::MIN));
            let only_min = Series::from("x", vec![Some(<$ty>::MAX), None]);
            assert_eq!(only_min.min().unwrap(), ScalarValue::$variant(<$ty>::MAX));

            // Long enough for the parallel path, with nulls.
            let vals: Vec<Option<$ty>> = (0..200_000usize)
                .map(|i| (i % 7 != 3).then(|| (i % 100) as $ty))
                .collect();
            let s = Series::from("x", vals);
            assert_eq!(s.min().unwrap(), ScalarValue::$variant(0));
            assert_eq!(s.max().unwrap(), ScalarValue::$variant(99));
        }
    )*};
}

int_min_max_tests!(
    test_min_max_int8: i8 => Int8,
    test_min_max_int16: i16 => Int16,
    test_min_max_int32: i32 => Int32,
    test_min_max_int64: i64 => Int64,
    test_min_max_uint8: u8 => UInt8,
    test_min_max_uint16: u16 => UInt16,
    test_min_max_uint32: u32 => UInt32,
    test_min_max_uint64: u64 => UInt64,
);

#[test]
fn test_min_max_unsigned_above_2_pow_63_is_exact() {
    // pandas: Series([2**64 - 1, 2**63, 5], dtype="uint64").max() == 2**64 - 1
    let s = Series::from("x", vec![u64::MAX, 1 << 63, 5]);
    assert_eq!(s.max().unwrap(), ScalarValue::UInt64(u64::MAX));
    assert_eq!(s.min().unwrap(), ScalarValue::UInt64(5));
    let s = Series::from("x", vec![u64::MAX - 1, u64::MAX]);
    assert_eq!(s.min().unwrap(), ScalarValue::UInt64(u64::MAX - 1));
}

#[test]
fn test_min_max_float_types_keep_their_type() {
    let s = Series::from("x", vec![Some(2.5f32), None, Some(-1.25), Some(f32::NAN)]);
    assert_eq!(s.min().unwrap(), ScalarValue::Float32(-1.25));
    assert_eq!(s.max().unwrap(), ScalarValue::Float32(2.5));
    let s = Series::from("x", vec![Some(2.5f64), None, Some(-1.25), Some(f64::NAN)]);
    assert_eq!(s.min().unwrap(), ScalarValue::Float64(-1.25));
    assert_eq!(s.max().unwrap(), ScalarValue::Float64(2.5));
    // Only NaN and nulls: no value (NaN handling is unchanged).
    let s = Series::from("x", vec![Some(f32::NAN), None]);
    assert_eq!(s.min().unwrap(), ScalarValue::Null);
    assert_eq!(s.max().unwrap(), ScalarValue::Null);
}

#[test]
fn test_min_max_temporal_types_keep_their_type() {
    use arrow::array::*;
    use arrow::datatypes::TimeUnit;
    let d32 = Series::from_date32("d", vec![5, -3, 9]);
    assert_eq!(d32.min().unwrap(), ScalarValue::Date32(-3));
    assert_eq!(d32.max().unwrap(), ScalarValue::Date32(9));
    let d64 = Series::from_date64("d", vec![5_000, -3_000, 9_000]);
    assert_eq!(d64.min().unwrap(), ScalarValue::Date64(-3_000));
    assert_eq!(d64.max().unwrap(), ScalarValue::Date64(9_000));

    // Every timestamp unit, with and without a timezone.
    let utc: Option<std::sync::Arc<str>> = Some("UTC".into());
    let cases: Vec<(
        arrow::array::ArrayRef,
        TimeUnit,
        Option<std::sync::Arc<str>>,
    )> = vec![
        (
            std::sync::Arc::new(TimestampSecondArray::from(vec![7i64, -2, 4])),
            TimeUnit::Second,
            None,
        ),
        (
            std::sync::Arc::new(
                TimestampMillisecondArray::from(vec![7i64, -2, 4]).with_timezone("UTC"),
            ),
            TimeUnit::Millisecond,
            utc.clone(),
        ),
        (
            std::sync::Arc::new(TimestampMicrosecondArray::from(vec![7i64, -2, 4])),
            TimeUnit::Microsecond,
            None,
        ),
        (
            std::sync::Arc::new(
                TimestampNanosecondArray::from(vec![7i64, -2, 4]).with_timezone("UTC"),
            ),
            TimeUnit::Nanosecond,
            utc,
        ),
    ];
    for (arr, unit, tz) in cases {
        let s = Series::new("t", arr);
        assert_eq!(
            s.min().unwrap(),
            ScalarValue::Timestamp(-2, unit, tz.clone())
        );
        assert_eq!(s.max().unwrap(), ScalarValue::Timestamp(7, unit, tz));
    }
}

#[test]
fn test_min_max_small_cases_are_typed() {
    let empty = Series::from("x", Vec::<i32>::new());
    assert_eq!(empty.min().unwrap(), ScalarValue::Null);
    assert_eq!(empty.max().unwrap(), ScalarValue::Null);
    let s = Series::from("x", vec![1i64, 2, 3, 4, 5]);
    assert_eq!(s.min().unwrap(), ScalarValue::Int64(1));
    assert_eq!(s.max().unwrap(), ScalarValue::Int64(5));
    let s = Series::from("x", vec![1.0f32, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(s.min().unwrap(), ScalarValue::Float32(1.0));
    assert_eq!(s.max().unwrap(), ScalarValue::Float32(5.0));
    let vals: Vec<Option<i32>> = (0..30)
        .map(|i| if i % 6 == 0 { None } else { Some(i) })
        .collect();
    let s = Series::from("x", vals);
    assert_eq!(s.min().unwrap(), ScalarValue::Int32(1));
    assert_eq!(s.max().unwrap(), ScalarValue::Int32(29));
    let s = Series::from("x", vec![None::<f64>; 200_000]);
    assert_eq!(s.min().unwrap(), ScalarValue::Null);
    assert_eq!(s.max().unwrap(), ScalarValue::Null);
}

// ---------------------------------------------------------------------------
// std and var for every integer width. pandas converts integer columns to
// float64 before `nanvar`, so the result must equal (bit for bit) the result
// for the same values in a Float64 column; ddof=1.
// ---------------------------------------------------------------------------

macro_rules! int_std_var_tests {
    ($($name:ident: $t:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            // pandas: pd.Series([2, 4, 4, 4, 5, 5, 7, 9], dtype=...).var() -> 32/7
            let vals: Vec<$t> = vec![2, 4, 4, 4, 5, 5, 7, 9];
            let s = Series::from("x", vals);
            assert_eq!(s.var().unwrap(), 32.0 / 7.0);
            assert_eq!(s.std().unwrap(), (32.0f64 / 7.0).sqrt());

            // Nulls are skipped.
            let vals: Vec<Option<$t>> = vec![Some(1), None, Some(3), None];
            let s = Series::from("x", vals);
            assert_eq!(s.var().unwrap(), 2.0);
            assert_eq!(s.std().unwrap(), 2.0f64.sqrt());

            // Fewer than two values: NaN, like pandas with ddof=1.
            let s = Series::from("x", vec![Some(7 as $t), None]);
            assert!(s.var().unwrap().is_nan());
            assert!(s.std().unwrap().is_nan());
            let s = Series::from("x", Vec::<$t>::new());
            assert!(s.var().unwrap().is_nan());
            assert!(s.std().unwrap().is_nan());

            // Long enough for the parallel path, with nulls: bit-identical
            // to the same values as Float64.
            let len = 200_003usize;
            let vals: Vec<Option<$t>> = (0..len)
                .map(|i| (i % 13 != 4).then(|| (i % 101) as $t))
                .collect();
            let floats: Vec<Option<f64>> = vals.iter().map(|v| v.map(|x| x as f64)).collect();
            let s = Series::from("x", vals);
            let f = Series::from("x", floats);
            assert_eq!(s.var().unwrap().to_bits(), f.var().unwrap().to_bits());
            assert_eq!(s.std().unwrap().to_bits(), f.std().unwrap().to_bits());
        }
    )*};
}

int_std_var_tests!(
    test_std_var_int8: i8,
    test_std_var_int16: i16,
    test_std_var_int32: i32,
    test_std_var_int64: i64,
    test_std_var_uint8: u8,
    test_std_var_uint16: u16,
    test_std_var_uint32: u32,
    test_std_var_uint64: u64,
);

#[test]
fn test_std_var_integer_extremes() {
    // Negative values in a narrow signed type.
    // pandas: pd.Series([-128, 127], dtype="int8").var() -> 32512.5 (255²/2)
    let s = Series::from("x", vec![i8::MIN, i8::MAX]);
    assert_eq!(s.var().unwrap(), 32_512.5);
    // Large unsigned values: [0, 2^60] has mean 2^59 and m2 2^119, exact.
    // pandas: pd.Series([0, 2**60], dtype="uint64").var() -> 2**119
    let s = Series::from("x", vec![0u64, 1 << 60]);
    assert_eq!(s.var().unwrap(), 2f64.powi(119));
    assert_eq!(s.std().unwrap(), 2f64.powf(59.5));
}

// ---------------------------------------------------------------------------
// ScalarValue as a comparison operand: compared in its own type, with the
// same IEEE/pandas float rules as any other operand.
// ---------------------------------------------------------------------------

fn mask(s: &Series) -> Vec<Option<bool>> {
    use arrow::array::AsArray;
    s.data().as_boolean().iter().collect()
}

macro_rules! scalar_operand_tests {
    ($($name:ident: $t:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            let s = Series::from("x", vec![Some(1 as $t), Some(2 as $t), None, Some(3 as $t)]);
            let two = ScalarValue::from(2 as $t);
            let (t, f) = (Some(true), Some(false));
            assert_eq!(mask(&s.greater_than(two.clone()).unwrap()), [f, f, None, t]);
            assert_eq!(mask(&s.greater_than_or_equal(&two).unwrap()), [f, t, None, t]);
            assert_eq!(mask(&s.less_than(&two).unwrap()), [t, f, None, f]);
            assert_eq!(mask(&s.less_than_or_equal(&two).unwrap()), [t, t, None, f]);
            assert_eq!(mask(&s.equal(&two).unwrap()), [f, t, None, f]);
            assert_eq!(mask(&s.not_equal(two).unwrap()), [t, f, None, t]);
            assert_eq!(s.equal(ScalarValue::from(2 as $t)).unwrap().name(), "x");
        }
    )*};
}

scalar_operand_tests!(
    test_scalar_operand_int8: i8,
    test_scalar_operand_int16: i16,
    test_scalar_operand_int32: i32,
    test_scalar_operand_int64: i64,
    test_scalar_operand_uint8: u8,
    test_scalar_operand_uint16: u16,
    test_scalar_operand_uint32: u32,
    test_scalar_operand_uint64: u64,
    test_scalar_operand_float32: f32,
    test_scalar_operand_float64: f64,
);

#[test]
fn test_scalar_operand_dates_and_timestamps() {
    let (t, f) = (Some(true), Some(false));
    let d = Series::from_date32("d", vec![19700, 19701, 19702]);
    let m = d.greater_than(ScalarValue::Date32(19700)).unwrap();
    assert_eq!(mask(&m), [f, t, t]);

    let day: i64 = 86_400_000;
    let d = Series::from_date64("d", vec![19700 * day, 19701 * day]);
    let m = d.equal(ScalarValue::Date64(19701 * day)).unwrap();
    assert_eq!(mask(&m), [f, t]);

    let ms: i64 = 1_700_000_000_000;
    let ts = Series::from_timestamp_ms("ts", vec![ms, ms + 1000, ms + 2000]);
    let at = ScalarValue::Timestamp(ms + 1000, arrow::datatypes::TimeUnit::Millisecond, None);
    assert_eq!(mask(&ts.less_than(at).unwrap()), [t, f, f]);
}

#[test]
fn test_scalar_operand_float_follows_ieee() {
    let (t, f) = (Some(true), Some(false));
    let s = Series::from("x", vec![-0.0f64, f64::NAN, 1.0]);
    // -0.0 == 0.0, NaN compares false except with !=.
    assert_eq!(mask(&s.equal(ScalarValue::from(0.0)).unwrap()), [t, f, f]);
    assert_eq!(
        mask(&s.not_equal(ScalarValue::from(0.0)).unwrap()),
        [f, t, t]
    );
    assert_eq!(mask(&s.equal(ScalarValue::from(-0.0)).unwrap()), [t, f, f]);
    assert_eq!(
        mask(&s.greater_than(ScalarValue::from(f64::NAN)).unwrap()),
        [f, f, f]
    );
    assert_eq!(
        mask(&s.not_equal(ScalarValue::from(f64::NAN)).unwrap()),
        [t, t, t]
    );
}

#[test]
fn test_scalar_operand_from_an_aggregate() {
    // The result of min/max compares against its own column, exactly even
    // above 2^53.
    let s = Series::from("x", vec![u64::MAX - 1, u64::MAX, 5]);
    let max = s.max().unwrap();
    let m = s.equal(&max).unwrap();
    assert_eq!(mask(&m), [Some(false), Some(true), Some(false)]);
    let m = s.less_than(s.min().unwrap()).unwrap();
    assert_eq!(mask(&m), [Some(false); 3]);
}

#[test]
fn test_scalar_operand_type_mismatch_and_null_are_errors() {
    let s = Series::from("x", vec![1i64, 2]);
    assert!(s.equal(ScalarValue::Int32(1)).is_err());
    assert!(s.equal(ScalarValue::Float64(1.0)).is_err());
    assert!(s.equal(ScalarValue::Null).is_err());
    assert!(s.greater_than(&ScalarValue::Null).is_err());
}

// pandas' `skipna=True`: NaN in a float column is skipped like a null by
// `sum` and `mean`, and does not count for the mean's divisor.
#[test]
fn test_sum_mean_skip_nan_like_pandas() {
    // pd.Series([1.0, nan, 2.0]).sum() == 3.0, .mean() == 1.5
    let s = Series::from("x", vec![1.0, f64::NAN, 2.0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float64(3.0));
    assert_eq!(s.mean().unwrap(), 1.5);

    // Nulls and NaN together: both are skipped.
    let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN), Some(4.0)]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float64(5.0));
    assert_eq!(s.mean().unwrap(), 2.5);

    // pd.Series([1.5, nan, 2.0], dtype="float32"): sum 3.5, mean 1.75
    let s = Series::from("x", vec![1.5f32, f32::NAN, 2.0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float32(3.5));
    assert_eq!(s.mean().unwrap(), 1.75);

    // inf survives a skipped NaN; inf + -inf is still NaN, as in pandas.
    let s = Series::from("x", vec![f64::NAN, f64::INFINITY, 1.0]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Float64(f64::INFINITY));
    assert_eq!(s.mean().unwrap(), f64::INFINITY);
    let s = Series::from("x", vec![f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
    assert!(sum_f64_value(&s).is_nan());
    assert!(s.mean().unwrap().is_nan());
}

// pandas: the sum of only NaN (and nulls) is 0.0 (`min_count=0`), the mean
// is NaN, like an all-null column.
#[test]
fn test_sum_mean_of_only_nan_like_pandas() {
    for s in [
        Series::from("x", vec![f64::NAN, f64::NAN]),
        Series::from("x", vec![Some(f64::NAN), None]),
        Series::from("x", vec![f64::NAN; 200_000]),
    ] {
        assert_eq!(sum_f64_value(&s).to_bits(), 0.0f64.to_bits());
        assert!(s.mean().unwrap().is_nan());
    }
    let s = Series::from("x", vec![f32::NAN, f32::NAN]);
    match s.sum().unwrap() {
        ScalarValue::Float32(v) => assert_eq!(v.to_bits(), 0.0f32.to_bits()),
        other => panic!("expected a Float32 sum, got {other:?}"),
    }
    assert!(s.mean().unwrap().is_nan());
}

// pandas sums from +0.0: pd.Series([-0.0]).sum() and
// pd.Series([-0.0, nan]).sum() are both 0.0, not -0.0 (numpy's nansum turns
// NaN into 0.0 the same way).
#[test]
fn test_sum_of_negative_zero_and_nan_is_positive_zero() {
    let zero = 0.0f64.to_bits();
    for vals in [vec![-0.0], vec![-0.0, -0.0], vec![-0.0, f64::NAN]] {
        let s = Series::from("x", vals.clone());
        assert_eq!(sum_f64_value(&s).to_bits(), zero, "{vals:?}");
        assert_eq!(s.mean().unwrap().to_bits(), zero, "{vals:?}");
    }
}

// Skipping a NaN must give, bit for bit, what the same column gives with
// that NaN made null, at every length (lanes, words, blocks and the parallel
// path), with and without nulls, and leave columns without NaN untouched.
#[test]
fn test_sum_mean_skipna_match_nan_as_null_bitwise() {
    use crate::AggOptions;
    let arrow = AggOptions::new().skipna(false);
    for len in [
        1usize, 15, 17, 63, 65, 1000, 16_384, 16_385, 40_000, 200_003,
    ] {
        for nulls in [false, true] {
            let value = |i: usize| ((i * 7919) % 1000) as f64 / 3.0 - 150.0;
            let missing = |i: usize| nulls && i % 7 == 3;
            // NaN in a few rows, one of them in the last block only.
            let nan = |i: usize| i % 997 == 5 || i == len - 1;
            let with_nan: Vec<Option<f64>> = (0..len)
                .map(|i| {
                    if missing(i) {
                        None
                    } else if nan(i) {
                        Some(f64::NAN)
                    } else {
                        Some(value(i))
                    }
                })
                .collect();
            let as_null: Vec<Option<f64>> =
                with_nan.iter().map(|v| v.filter(|x| !x.is_nan())).collect();
            let ctx = format!("len {len} nulls {nulls}");
            let a = Series::from("x", with_nan.clone());
            let b = Series::from("x", as_null.clone());
            assert_eq!(
                sum_f64_value(&a).to_bits(),
                sum_f64_value(&b).to_bits(),
                "{ctx}"
            );
            assert_eq!(
                a.mean().unwrap().to_bits(),
                b.mean().unwrap().to_bits(),
                "{ctx}"
            );
            // Without NaN, skipping changes nothing.
            assert_eq!(b.sum().unwrap(), b.sum_with(arrow).unwrap(), "{ctx}");
            assert_eq!(
                b.mean().unwrap().to_bits(),
                b.mean_with(arrow).unwrap().to_bits(),
                "{ctx}"
            );

            // The same for Float32.
            let to32 = |v: &Vec<Option<f64>>| -> Vec<Option<f32>> {
                v.iter().map(|o| o.map(|x| x as f32)).collect()
            };
            let a = Series::from("x", to32(&with_nan));
            let b = Series::from("x", to32(&as_null));
            assert_eq!(a.sum().unwrap(), b.sum().unwrap(), "{ctx}");
            assert_eq!(
                a.mean().unwrap().to_bits(),
                b.mean().unwrap().to_bits(),
                "{ctx}"
            );
        }
    }
}

// Arrow's behaviour, opt-in: with `skipna(false)` NaN propagates; nulls are
// still skipped, and integer columns are unaffected.
#[test]
fn test_sum_mean_without_skipna_propagate_nan() {
    use crate::AggOptions;
    let arrow = AggOptions::new().skipna(false);
    let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN), Some(4.0)]);
    assert!(matches!(s.sum_with(arrow).unwrap(), ScalarValue::Float64(v) if v.is_nan()));
    assert!(s.mean_with(arrow).unwrap().is_nan());
    let s = Series::from("x", vec![f32::NAN; 200_000]);
    assert!(matches!(s.sum_with(arrow).unwrap(), ScalarValue::Float32(v) if v.is_nan()));
    assert!(s.mean_with(arrow).unwrap().is_nan());

    let s = Series::from("x", vec![Some(1.0), None, Some(4.0)]);
    assert_eq!(s.sum_with(arrow).unwrap(), ScalarValue::Float64(5.0));
    assert_eq!(s.mean_with(arrow).unwrap(), 2.5);
    let s = Series::from("x", vec![Some(1i32), None, Some(4)]);
    assert_eq!(s.sum_with(arrow).unwrap(), ScalarValue::Int64(5));
    assert_eq!(s.mean_with(arrow).unwrap(), 2.5);
    // The default options are pandas'.
    let s = Series::from("x", vec![1.0, f64::NAN]);
    assert_eq!(
        s.sum_with(AggOptions::default()).unwrap(),
        ScalarValue::Float64(1.0)
    );
    assert_eq!(s.mean_with(AggOptions::new()).unwrap(), 1.0);
}

// pandas' `skipna=True`: NaN is skipped like a null by `std` and `var`; it
// counts neither for the mean nor for the n-1 divisor.
#[test]
fn test_std_var_skip_nan_like_pandas() {
    // pd.Series([1.0, nan, 3.0]).var() == 2.0, .std() == sqrt(2)
    let s = Series::from("x", vec![1.0, f64::NAN, 3.0]);
    assert_eq!(s.var().unwrap(), 2.0);
    assert_eq!(s.std().unwrap(), 2.0f64.sqrt());

    // pandas: [2, 4, 4, 4, 5, 5, 7, 9, nan, nan] -> var 32/7, with a null
    // as well here.
    let s = Series::from(
        "x",
        vec![
            Some(2.0),
            Some(4.0),
            Some(f64::NAN),
            Some(4.0),
            None,
            Some(4.0),
            Some(5.0),
            Some(5.0),
            Some(f64::NAN),
            Some(7.0),
            Some(9.0),
        ],
    );
    assert_eq!(s.var().unwrap(), 32.0 / 7.0);
    assert_eq!(s.std().unwrap(), (32.0f64 / 7.0).sqrt());

    // Float32: pd.Series([1.5, nan, 2.5, 4.0], dtype="float32").var()
    // is 1.5833334 (19/12, computed here in f64).
    let s = Series::from("x", vec![1.5f32, f32::NAN, 2.5, 4.0]);
    assert!((s.var().unwrap() - 19.0 / 12.0).abs() < 1e-12);

    // Fewer than two values left: NaN, as in pandas.
    for vals in [
        vec![1.0, f64::NAN],
        vec![f64::NAN, f64::NAN, f64::NAN],
        vec![f64::NAN; 200_000],
    ] {
        let s = Series::from("x", vals);
        assert!(s.var().unwrap().is_nan());
        assert!(s.std().unwrap().is_nan());
    }
    let s = Series::from("x", vec![Some(f64::NAN), None, Some(1.0)]);
    assert!(s.var().unwrap().is_nan());

    // inf still makes the deviations NaN, as in pandas.
    let s = Series::from("x", vec![f64::INFINITY, 1.0, f64::NAN]);
    assert!(s.var().unwrap().is_nan());
}

// Skipping a NaN gives, bit for bit, the std and var of the same column with
// that NaN made null, at every length (lanes, words, blocks and the parallel
// path), with and without nulls; columns without NaN are left untouched.
#[test]
fn test_std_var_skipna_match_nan_as_null_bitwise() {
    use crate::AggOptions;
    let arrow = AggOptions::new().skipna(false);
    for len in [
        2usize, 3, 15, 17, 63, 65, 1000, 16_384, 16_385, 40_000, 200_003,
    ] {
        for nulls in [false, true] {
            let value = |i: usize| ((i * 7919) % 1000) as f64 / 3.0 - 150.0;
            let missing = |i: usize| nulls && i % 7 == 3;
            let nan = |i: usize| i % 997 == 5 || i == len - 1;
            let with_nan: Vec<Option<f64>> = (0..len)
                .map(|i| {
                    if missing(i) {
                        None
                    } else if nan(i) {
                        Some(f64::NAN)
                    } else {
                        Some(value(i))
                    }
                })
                .collect();
            let as_null: Vec<Option<f64>> =
                with_nan.iter().map(|v| v.filter(|x| !x.is_nan())).collect();
            let ctx = format!("len {len} nulls {nulls}");
            let a = Series::from("x", with_nan.clone());
            let b = Series::from("x", as_null.clone());
            assert_eq!(
                a.var().unwrap().to_bits(),
                b.var().unwrap().to_bits(),
                "{ctx}"
            );
            assert_eq!(
                a.std().unwrap().to_bits(),
                b.std().unwrap().to_bits(),
                "{ctx}"
            );
            // Without NaN, skipping changes nothing.
            assert_eq!(
                b.var().unwrap().to_bits(),
                b.var_with(arrow).unwrap().to_bits(),
                "{ctx}"
            );
            assert_eq!(
                b.std().unwrap().to_bits(),
                b.std_with(arrow).unwrap().to_bits(),
                "{ctx}"
            );

            let to32 = |v: &Vec<Option<f64>>| -> Vec<Option<f32>> {
                v.iter().map(|o| o.map(|x| x as f32)).collect()
            };
            let a = Series::from("x", to32(&with_nan));
            let b = Series::from("x", to32(&as_null));
            assert_eq!(
                a.var().unwrap().to_bits(),
                b.var().unwrap().to_bits(),
                "{ctx}"
            );
            assert_eq!(
                b.var().unwrap().to_bits(),
                b.var_with(arrow).unwrap().to_bits(),
                "{ctx}"
            );
        }
    }
}

// Arrow's behaviour, opt-in: with `skipna(false)` NaN propagates into std
// and var; nulls are still skipped, and integer columns are unaffected.
#[test]
fn test_std_var_without_skipna_propagate_nan() {
    use crate::AggOptions;
    let arrow = AggOptions::new().skipna(false);
    let s = Series::from("x", vec![Some(1.0), None, Some(f64::NAN), Some(3.0)]);
    assert!(s.var_with(arrow).unwrap().is_nan());
    assert!(s.std_with(arrow).unwrap().is_nan());
    let s = Series::from("x", vec![f32::NAN; 200_000]);
    assert!(s.var_with(arrow).unwrap().is_nan());

    let s = Series::from("x", vec![Some(1.0), None, Some(3.0)]);
    assert_eq!(s.var_with(arrow).unwrap(), 2.0);
    let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    assert_eq!(s.var_with(arrow).unwrap(), 2.0);
    assert_eq!(s.std_with(arrow).unwrap(), 2.0f64.sqrt());
    // The default options are pandas'.
    let s = Series::from("x", vec![1.0, f64::NAN, 3.0]);
    assert_eq!(s.var_with(AggOptions::default()).unwrap(), 2.0);
    assert_eq!(s.std_with(AggOptions::new()).unwrap(), 2.0f64.sqrt());
}

// Every arithmetic method: the result name, and the exact error for each
// failure (unsupported dtypes, overflow, zero divisor), with its operator.
#[test]
fn test_arithmetic_operators_names_and_errors() {
    type Method = fn(&Series, &Series) -> Result<Series, RusticFramesError>;
    let methods: [(&str, Method); 5] = [
        ("+", Series::add),
        ("-", Series::subtract),
        ("*", Series::multiply),
        ("/", Series::divide),
        ("%", Series::modulo),
    ];
    let text = |r: Result<Series, RusticFramesError>| match r {
        Ok(s) => format!("Ok: {} {:?}", s.name(), s.dtype()),
        Err(RusticFramesError::TypeMismatch(m)) => format!("TypeMismatch: {m}"),
        Err(RusticFramesError::ArithmeticOverflow(m)) => format!("ArithmeticOverflow: {m}"),
        Err(RusticFramesError::DivisionByZero) => "DivisionByZero".to_string(),
        Err(other) => format!("{other:?}"),
    };
    let i32s = Series::from("a", vec![7i32, -9]);
    let i64s = Series::from("b", vec![2i64, 4]);
    let f64s = Series::from("c", vec![2.0f64, 4.0]);
    let f32s = Series::from("d", vec![2.0f32, 4.0]);
    let u8s = Series::from("e", vec![2u8, 4]);
    let i32_max = Series::from("m", vec![1i32, i32::MAX]);
    let i32_min = Series::from("n", vec![1i32, i32::MIN]);
    let ones = Series::from("o", vec![1i32, 1]);
    let neg = Series::from("g", vec![1i32, -1]);
    let zero = Series::from("z", vec![1i32, 0]);
    let fzero = Series::from("y", vec![1.0f64, 0.0]);
    let mut got = Vec::new();
    for (symbol, method) in methods {
        got.push(format!("{symbol} i32: {}", text(method(&i32s, &i32s))));
        got.push(format!("{symbol} i64: {}", text(method(&i64s, &i64s))));
        got.push(format!("{symbol} f32: {}", text(method(&f32s, &f32s))));
        got.push(format!("{symbol} f64: {}", text(method(&f64s, &f64s))));
        got.push(format!("{symbol} u8: {}", text(method(&u8s, &u8s))));
        got.push(format!("{symbol} mixed: {}", text(method(&i32s, &i64s))));
        got.push(format!("{symbol} max+1: {}", text(method(&i32_max, &ones))));
        got.push(format!("{symbol} min,-1: {}", text(method(&i32_min, &neg))));
        got.push(format!("{symbol} zero: {}", text(method(&i32s, &zero))));
        got.push(format!("{symbol} fzero: {}", text(method(&f64s, &fzero))));
    }
    let want = [
        "+ i32: Ok: a + a Int32",
        "+ i64: Ok: b + b Int64",
        "+ f32: Ok: d + d Float32",
        "+ f64: Ok: c + c Float64",
        "+ u8: TypeMismatch: + not supported between UInt8 and UInt8",
        "+ mixed: TypeMismatch: + not supported between Int32 and Int64",
        "+ max+1: ArithmeticOverflow: 2147483647 + 1 overflows Int32 at index 1",
        "+ min,-1: ArithmeticOverflow: -2147483648 + -1 overflows Int32 at index 1",
        "+ zero: Ok: a + z Int32",
        "+ fzero: Ok: c + y Float64",
        "- i32: Ok: a - a Int32",
        "- i64: Ok: b - b Int64",
        "- f32: Ok: d - d Float32",
        "- f64: Ok: c - c Float64",
        "- u8: TypeMismatch: - not supported between UInt8 and UInt8",
        "- mixed: TypeMismatch: - not supported between Int32 and Int64",
        "- max+1: Ok: m - o Int32",
        "- min,-1: Ok: n - g Int32",
        "- zero: Ok: a - z Int32",
        "- fzero: Ok: c - y Float64",
        "* i32: Ok: a * a Int32",
        "* i64: Ok: b * b Int64",
        "* f32: Ok: d * d Float32",
        "* f64: Ok: c * c Float64",
        "* u8: TypeMismatch: * not supported between UInt8 and UInt8",
        "* mixed: TypeMismatch: * not supported between Int32 and Int64",
        "* max+1: Ok: m * o Int32",
        "* min,-1: ArithmeticOverflow: -2147483648 * -1 overflows Int32 at index 1",
        "* zero: Ok: a * z Int32",
        "* fzero: Ok: c * y Float64",
        "/ i32: Ok: a / a Int32",
        "/ i64: Ok: b / b Int64",
        "/ f32: Ok: d / d Float32",
        "/ f64: Ok: c / c Float64",
        "/ u8: TypeMismatch: / not supported between UInt8 and UInt8",
        "/ mixed: TypeMismatch: / not supported between Int32 and Int64",
        "/ max+1: Ok: m / o Int32",
        "/ min,-1: ArithmeticOverflow: -2147483648 / -1 overflows Int32 at index 1",
        "/ zero: DivisionByZero",
        "/ fzero: DivisionByZero",
        "% i32: Ok: a % a Int32",
        "% i64: Ok: b % b Int64",
        "% f32: TypeMismatch: % not supported between Float32 and Float32",
        "% f64: TypeMismatch: % not supported between Float64 and Float64",
        "% u8: TypeMismatch: % not supported between UInt8 and UInt8",
        "% mixed: TypeMismatch: % not supported between Int32 and Int64",
        "% max+1: Ok: m % o Int32",
        "% min,-1: ArithmeticOverflow: -2147483648 % -1 overflows Int32 at index 1",
        "% zero: DivisionByZero",
        "% fzero: TypeMismatch: % not supported between Float64 and Float64",
    ];
    assert_eq!(got, want);
}

#[test]
fn test_count_skips_nulls_and_nan_like_pandas() {
    use crate::CountMode;
    // pandas: pd.Series([1.0, nan, None, -0.0]).count() == 2
    let f = Series::from("f", vec![Some(1.0), Some(f64::NAN), None, Some(-0.0)]);
    assert_eq!(f.count(), 2);
    assert_eq!(f.count_with(CountMode::Valid), 2);
    assert_eq!(f.count_with(CountMode::Null), 2);
    assert_eq!(f.count_with(CountMode::All), 4);
    // Arrow's count of valid values keeps NaN.
    assert_eq!(f.count_non_null(), 3);
    let f32s = Series::from("g", vec![Some(f32::NAN), Some(2.5f32), None]);
    assert_eq!(f32s.count(), 1);
    assert_eq!(f32s.count_with(CountMode::Null), 2);
    // Other dtypes: only nulls are missing.
    let i = Series::from("i", vec![Some(1i64), None, Some(3)]);
    assert_eq!(i.count(), 2);
    assert_eq!(i.count_with(CountMode::Null), 1);
    let s = Series::from("s", vec![Some("a"), None, Some(""), None]);
    assert_eq!(s.count(), 2);
    assert_eq!(s.count_with(CountMode::All), 4);
    let b = Series::from("b", vec![Some(true), Some(false), None]);
    assert_eq!(b.count(), 2);
    let d = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date32Array::from(vec![Some(1), None])),
    );
    assert_eq!(d.count(), 1);
    // Empty and all-missing columns.
    let empty = Series::from("e", Vec::<f64>::new());
    assert_eq!(empty.count(), 0);
    assert_eq!(empty.count_with(CountMode::Null), 0);
    let gone = Series::from("n", vec![None, Some(f64::NAN)]);
    assert_eq!(gone.count(), 0);
    assert_eq!(gone.count_with(CountMode::Null), 2);
}

#[test]
fn test_count_matches_the_group_by_count_of_one_group() {
    use crate::{AggExpr, CountMode, DataFrame};
    let vals: Vec<Option<f64>> = (0..200)
        .map(|i| match i % 7 {
            0 => None,
            1 => Some(f64::NAN),
            n => Some(n as f64 - 3.0),
        })
        .collect();
    let v = Series::from("v", vals);
    let df = DataFrame::new(vec![Series::from("k", vec![1i32; 200]), v.clone()]).unwrap();
    let g = df.group_by("k").unwrap();
    for mode in [CountMode::Valid, CountMode::Null, CountMode::All] {
        let out = g.agg(&[AggExpr::count_with("v", mode)]).unwrap();
        assert_eq!(out.row(0).unwrap()[1], v.count_with(mode).to_string());
    }
}

#[test]
fn test_count_of_encoded_floats_skips_nan() {
    use crate::CountMode;
    use arrow::array::{DictionaryArray, Float64Array, Int32Array, RunArray};
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), Some(2), None, Some(1)]),
        Arc::new(Float64Array::from(vec![Some(1.0), Some(f64::NAN), None])),
    )
    .unwrap();
    let ree = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2, 3, 5]),
        &Float64Array::from(vec![Some(1.0), Some(f64::NAN), None]),
    )
    .unwrap();
    let dict = Series::new("d", Arc::new(dict));
    assert_eq!(dict.count(), 1);
    assert_eq!(dict.count_with(CountMode::Null), 4);
    let ree = Series::new("r", Arc::new(ree));
    assert_eq!(ree.count(), 2);
    assert_eq!(ree.count_with(CountMode::Null), 3);
    assert_eq!(ree.count_with(CountMode::All), 5);
}

#[test]
fn test_count_with_skipna_false_counts_nan_as_a_value() {
    use crate::{AggOptions, CountMode};
    use arrow::array::{DictionaryArray, Float64Array, Int32Array};
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;
    let arrow = AggOptions::new().skipna(false);
    let f = Series::from("f", vec![Some(1.0), Some(f64::NAN), None, Some(f64::NAN)]);
    assert_eq!(f.count_with_options(CountMode::Valid, arrow), 3);
    assert_eq!(f.count_with_options(CountMode::Null, arrow), 1);
    assert_eq!(f.count_with_options(CountMode::All, arrow), 4);
    assert_eq!(
        f.count_with_options(CountMode::Valid, arrow),
        f.count_non_null()
    );
    for mode in [CountMode::Valid, CountMode::Null, CountMode::All] {
        assert_eq!(
            f.count_with_options(mode, AggOptions::new()),
            f.count_with(mode)
        );
    }
    let g = Series::from("g", vec![Some(f32::NAN), None]);
    assert_eq!(g.count_with_options(CountMode::Valid, arrow), 1);
    let s = Series::from("s", vec![Some("a"), None]);
    assert_eq!(s.count_with_options(CountMode::Null, arrow), 1);
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), Some(2), None]),
        Arc::new(Float64Array::from(vec![Some(1.0), Some(f64::NAN), None])),
    )
    .unwrap();
    let dict = Series::new("d", Arc::new(dict));
    assert_eq!(dict.count_with_options(CountMode::Valid, arrow), 2);
    assert_eq!(dict.count_with_options(CountMode::Null, arrow), 2);
}

#[test]
fn test_count_of_doubly_encoded_floats_skips_nan() {
    use crate::{AggOptions, CountMode};
    use arrow::array::{ArrayRef, DictionaryArray, Float64Array, Int32Array, RunArray};
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;
    // Logical values 1.0, NaN, null (in the values), null (in the keys).
    let inner = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), Some(2), None]),
        Arc::new(Float64Array::from(vec![Some(1.0), Some(f64::NAN), None])),
    )
    .unwrap();
    // The same values, each once, through a second encoding.
    let runs = RunArray::<Int32Type>::try_new(&Int32Array::from(vec![1, 2, 3, 4]), &inner).unwrap();
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0, 1, 2, 3]),
        Arc::new(inner.clone()),
    )
    .unwrap();
    let arrow = AggOptions::new().skipna(false);
    for data in [Arc::new(runs) as ArrayRef, Arc::new(dict)] {
        let dtype = data.data_type().clone();
        let s = Series::new("v", data.clone());
        assert_eq!(s.count(), 1, "{dtype}");
        assert_eq!(s.count_with(CountMode::Null), 3, "{dtype}");
        assert_eq!(s.count_with(CountMode::All), 4, "{dtype}");
        assert_eq!(s.count_with_options(CountMode::Valid, arrow), 2, "{dtype}");
        assert_eq!(s.count_with_options(CountMode::Null, arrow), 2, "{dtype}");
        // A slice that starts at the NaN.
        let tail = Series::new("v", data.slice(1, 3));
        assert_eq!(tail.count(), 0, "{dtype}");
        assert_eq!(tail.count_with(CountMode::Null), 3, "{dtype}");
    }
}

#[test]
fn test_count_non_null_sees_the_nulls_of_encoded_and_null_columns() {
    use arrow::array::{
        ArrayRef, DictionaryArray, Float64Array, Int32Array, NullArray, RunArray, StringArray,
    };
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;
    let count = |data: ArrayRef| Series::new("x", data).count_non_null();
    // 1.0, NaN, null in the values, null in the keys: NaN is a value.
    let floats = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), Some(2), None]),
        Arc::new(Float64Array::from(vec![Some(1.0), Some(f64::NAN), None])),
    )
    .unwrap();
    assert_eq!(count(Arc::new(floats)), 2);
    // "a", null, null, "a", the nulls in the values.
    let strings = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0, 1, 1, 0]),
        Arc::new(StringArray::from(vec![Some("a"), None])),
    )
    .unwrap();
    assert_eq!(count(Arc::new(strings)), 2);
    // Runs: 1.0, 1.0, null, null, null, NaN.
    let runs = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2, 5, 6]),
        &Float64Array::from(vec![Some(1.0), None, Some(f64::NAN)]),
    )
    .unwrap();
    let runs: ArrayRef = Arc::new(runs);
    assert_eq!(count(runs.slice(1, 3)), 1);
    assert_eq!(count(runs), 3);
    // Every row of a Null column is null.
    assert_eq!(count(Arc::new(NullArray::new(4))), 0);
}

#[test]
fn test_count_of_float16_skips_nan() {
    use crate::{AggOptions, CountMode};
    use arrow::array::Float16Array;
    use arrow::datatypes::{ArrowPrimitiveType, Float16Type};
    type Half = <Float16Type as ArrowPrimitiveType>::Native;
    let values = [Some(1.0), Some(f32::NAN), None].map(|v| v.map(Half::from_f32));
    let s = Series::new("h", std::sync::Arc::new(Float16Array::from_iter(values)));
    assert_eq!(s.count(), 1);
    assert_eq!(s.count_with(CountMode::Null), 2);
    let arrow = AggOptions::new().skipna(false);
    assert_eq!(s.count_with_options(CountMode::Valid, arrow), 2);
    assert_eq!(s.count_non_null(), 2);
}

// Whether `v` is a NaN of `dtype`'s float width.
fn is_nan_scalar(v: &ScalarValue, f64_width: bool) -> bool {
    match v {
        ScalarValue::Float64(v) => f64_width && v.is_nan(),
        ScalarValue::Float32(v) => !f64_width && v.is_nan(),
        _ => false,
    }
}

#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_min_max_of_all_missing_floats_is_nan() {
    use crate::AggOptions;
    let f64_cols = [
        Series::from("x", vec![f64::NAN, f64::NAN]),
        Series::from("x", vec![None::<f64>, None]),
        Series::from("x", vec![Some(f64::NAN), None, Some(f64::NAN)]),
        Series::from("x", Vec::<f64>::new()),
    ];
    let f32_cols = [
        Series::from("x", vec![f32::NAN]),
        Series::from("x", vec![None::<f32>, None, None]),
        Series::from("x", vec![None, Some(f32::NAN)]),
        Series::from("x", Vec::<f32>::new()),
    ];
    for (cols, f64_width) in [(&f64_cols, true), (&f32_cols, false)] {
        for s in cols {
            for got in [
                s.min().unwrap(),
                s.max().unwrap(),
                s.min_with(AggOptions::new()).unwrap(),
                s.max_with(AggOptions::new()).unwrap(),
                s.min_with(AggOptions::new().skipna(false)).unwrap(),
                s.max_with(AggOptions::new().skipna(false)).unwrap(),
            ] {
                assert!(is_nan_scalar(&got, f64_width), "{s:?}: {got:?}");
            }
            // The Arrow opt-in keeps the old null.
            let arrow = AggOptions::new().all_missing_null(true);
            assert_eq!(s.min_with(arrow).unwrap(), ScalarValue::Null, "{s:?}");
            assert_eq!(s.max_with(arrow).unwrap(), ScalarValue::Null, "{s:?}");
        }
    }
    // A value, however small, wins over the missing ones, in either option.
    let mixed = Series::from("x", vec![Some(f64::NAN), None, Some(-0.5), Some(f64::NAN)]);
    for options in [AggOptions::new(), AggOptions::new().all_missing_null(true)] {
        assert_eq!(mixed.min_with(options).unwrap(), ScalarValue::Float64(-0.5));
        assert_eq!(mixed.max_with(options).unwrap(), ScalarValue::Float64(-0.5));
    }
    assert_eq!(mixed.min().unwrap(), ScalarValue::Float64(-0.5));
    assert_eq!(mixed.max().unwrap(), ScalarValue::Float64(-0.5));
}

#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_min_max_of_all_missing_non_floats_stay_null() {
    use crate::AggOptions;
    let nulls = [
        Series::from("x", vec![None::<i32>, None]),
        Series::from("x", vec![None::<i64>]),
        Series::from("x", vec![None::<u8>, None]),
        Series::from("x", Vec::<i64>::new()),
        Series::new(
            "x",
            std::sync::Arc::new(arrow::array::Date32Array::from(vec![None, None])),
        ),
    ];
    for s in &nulls {
        for options in [
            AggOptions::new(),
            AggOptions::new().skipna(false),
            AggOptions::new().all_missing_null(true),
        ] {
            assert_eq!(s.min_with(options).unwrap(), ScalarValue::Null, "{s:?}");
            assert_eq!(s.max_with(options).unwrap(), ScalarValue::Null, "{s:?}");
        }
        assert_eq!(s.min().unwrap(), ScalarValue::Null);
        assert_eq!(s.max().unwrap(), ScalarValue::Null);
    }
}
