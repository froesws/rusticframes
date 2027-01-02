//! Series arithmetic: add, subtract, multiply, divide and modulo for every
//! numeric dtype, overflow and zero-divisor errors, null propagation and the
//! chunk and parallel-threshold boundaries.

use crate::RusticFramesError;
use crate::series::Series;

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
fn test_series_modulo_i32_min_by_neg_one_is_zero() {
    let series = Series::from("nums", vec![i32::MIN]);
    let divisor = Series::from("div", vec![-1]);

    let result = series.modulo(&divisor).unwrap();
    assert_eq!(result.value_at(0).unwrap(), "0");
}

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
fn test_single_element_arithmetic() {
    let s1 = Series::from("s1", vec![10]);
    let s2 = Series::from("s2", vec![5]);

    let sum = s1.add(&s2).unwrap();
    assert_eq!(sum.value_to_string(0), "15");

    let product = s1.multiply(&s2).unwrap();
    assert_eq!(product.value_to_string(0), "50");
}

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

#[test]
fn test_divide_by_zero_float64() {
    let a = Series::from("a", vec![10.0f64]);
    let b = Series::from("b", vec![0.0f64]);
    let err = a.divide(&b);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::DivisionByZero)));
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
    let b = Series::from("b", vec!["1", "2"]);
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
fn test_modulo_int64_min_by_neg_one_is_zero() {
    let a = Series::from("a", vec![i64::MIN]);
    let b = Series::from("b", vec![-1i64]);
    assert_eq!(a.modulo(&b).unwrap().value_at(0).unwrap(), "0");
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
    let b = Series::from("b", vec!["1", "2"]);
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
        "+ u8: Ok: e + e UInt8",
        "+ mixed: Ok: a + b Int64",
        "+ max+1: ArithmeticOverflow: 2147483647 + 1 overflows Int32 at index 1",
        "+ min,-1: ArithmeticOverflow: -2147483648 + -1 overflows Int32 at index 1",
        "+ zero: Ok: a + z Int32",
        "+ fzero: Ok: c + y Float64",
        "- i32: Ok: a - a Int32",
        "- i64: Ok: b - b Int64",
        "- f32: Ok: d - d Float32",
        "- f64: Ok: c - c Float64",
        "- u8: Ok: e - e UInt8",
        "- mixed: Ok: a - b Int64",
        "- max+1: Ok: m - o Int32",
        "- min,-1: Ok: n - g Int32",
        "- zero: Ok: a - z Int32",
        "- fzero: Ok: c - y Float64",
        "* i32: Ok: a * a Int32",
        "* i64: Ok: b * b Int64",
        "* f32: Ok: d * d Float32",
        "* f64: Ok: c * c Float64",
        "* u8: Ok: e * e UInt8",
        "* mixed: Ok: a * b Int64",
        "* max+1: Ok: m * o Int32",
        "* min,-1: ArithmeticOverflow: -2147483648 * -1 overflows Int32 at index 1",
        "* zero: Ok: a * z Int32",
        "* fzero: Ok: c * y Float64",
        "/ i32: Ok: a / a Int32",
        "/ i64: Ok: b / b Int64",
        "/ f32: Ok: d / d Float32",
        "/ f64: Ok: c / c Float64",
        "/ u8: Ok: e / e UInt8",
        "/ mixed: Ok: a / b Int64",
        "/ max+1: Ok: m / o Int32",
        "/ min,-1: ArithmeticOverflow: -2147483648 / -1 overflows Int32 at index 1",
        "/ zero: DivisionByZero",
        "/ fzero: DivisionByZero",
        "% i32: Ok: a % a Int32",
        "% i64: Ok: b % b Int64",
        "% f32: TypeMismatch: % not supported between Float32 and Float32",
        "% f64: TypeMismatch: % not supported between Float64 and Float64",
        "% u8: Ok: e % e UInt8",
        "% mixed: Ok: a % b Int64",
        "% max+1: Ok: m % o Int32",
        "% min,-1: Ok: n % g Int32",
        "% zero: DivisionByZero",
        "% fzero: TypeMismatch: % not supported between Float64 and Float64",
    ];
    assert_eq!(got, want);
}
