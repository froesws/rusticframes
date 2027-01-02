//! Unit tests for the `Series` type: construction from vectors and arrays,
//! downcasts, slicing, empty and single-element series.

use crate::series::Series;
use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::DataType;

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

#[test]
fn test_series_float_special_values() {
    let series = Series::from("floats", vec![f64::INFINITY, f64::NEG_INFINITY, 0.0]);
    assert!(series.value_to_string(0).contains("inf") || series.value_to_string(0).contains("∞"));
    assert_eq!(series.value_to_string(2), "0");
}

#[test]
fn test_single_element_series() {
    let series = Series::from("single", vec![42]);
    assert_eq!(series.len(), 1);
    assert_eq!(series.mean().unwrap(), 42.0);
}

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
