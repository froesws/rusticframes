//! Series aggregation: sum, mean, min, max, count, std and var for every
//! dtype, including integer extremes, NaN skipping as in pandas and the
//! `skipna(false)` opt-in.

use crate::series::Series;
use crate::{RusticFramesError, ScalarValue};
use arrow::datatypes::DataType;

// The `Float64` payload of a sum; panics on any other result.
fn sum_f64_value(s: &Series) -> f64 {
    match s.sum().unwrap() {
        ScalarValue::Float64(v) => v,
        other => panic!("expected a Float64 sum, got {other:?}"),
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
fn test_min_max_all_nan_returns_nan() {
    let s = Series::from("x", vec![f64::NAN, f64::NAN]);
    assert!(is_nan_scalar(&s.min().unwrap(), true));
    assert!(is_nan_scalar(&s.max().unwrap(), true));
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
            assert!(is_nan_scalar(&min, true));
            assert!(is_nan_scalar(&max, true));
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
    assert!(is_nan_scalar(&s.min().unwrap(), true));
    assert!(is_nan_scalar(&s.max().unwrap(), true));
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
    assert!(is_nan_scalar(&s.min().unwrap(), true));
    assert!(is_nan_scalar(&s.max().unwrap(), true));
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
    // Strings have a min now; a `LargeUtf8` column does not.
    let large = arrow::array::LargeStringArray::from(vec!["a", "b", "c"]);
    let s = Series::new("x", std::sync::Arc::new(large));
    let result = s.min();
    assert!(result.is_err());
}

#[test]
fn test_max_unsupported_type_error() {
    // Strings have a max now; a `LargeUtf8` column does not.
    let large = arrow::array::LargeStringArray::from(vec!["a", "b", "c"]);
    let s = Series::new("x", std::sync::Arc::new(large));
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
    // Only NaN and nulls: no value, so NaN of the column's type.
    let s = Series::from("x", vec![Some(f32::NAN), None]);
    assert!(is_nan_scalar(&s.min().unwrap(), false));
    assert!(is_nan_scalar(&s.max().unwrap(), false));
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
    assert!(is_nan_scalar(&s.min().unwrap(), true));
    assert!(is_nan_scalar(&s.max().unwrap(), true));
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
