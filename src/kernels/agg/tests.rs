use super::*;
use arrow::array::{
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};

// Lengths around lane, word and block boundaries.
const LENS: [usize; 9] = [0, 1, 15, 17, 63, 65, 1000, 16_384, 40_000];

fn f64_data(len: usize, nulls: bool) -> Float64Array {
    (0..len)
        .map(|i| {
            if nulls && i % 7 == 3 {
                None
            } else if i % 97 == 5 {
                Some(f64::NAN)
            } else {
                Some(((i * 7919) % 1000) as f64 / 3.0 - 150.0)
            }
        })
        .collect()
}

fn i64_data(len: usize, nulls: bool) -> Int64Array {
    (0..len)
        .map(|i| {
            (!nulls || i % 5 != 1).then(|| {
                let x = (i as i64).wrapping_mul(0x9E37_79B9_7F4A_7C15u64 as i64);
                if i % 3 == 0 { x } else { x >> 20 }
            })
        })
        .collect()
}

// Every SIMD level must give bit-identical results.
#[test]
fn test_all_levels_agree_bitwise() {
    for len in LENS {
        for nulls in [false, true] {
            let f = f64_data(len, nulls);
            let i = i64_data(len, nulls);
            let base = SimdLevel::Sse2;
            for level in SimdLevel::available() {
                let ctx = format!("{level} len {len} nulls {nulls}");
                assert_eq!(
                    sum_float(level, &f).to_bits(),
                    sum_float(base, &f).to_bits(),
                    "{ctx}"
                );
                assert_eq!(sum_int(level, &i), sum_int(base, &i), "{ctx}");
                for is_max in [false, true] {
                    assert_eq!(
                        min_max(level, &f, is_max).map(f64::to_bits),
                        min_max(base, &f, is_max).map(f64::to_bits),
                        "{ctx}"
                    );
                    assert_eq!(
                        min_max(level, &i, is_max),
                        min_max(base, &i, is_max),
                        "{ctx}"
                    );
                }
                assert_eq!(
                    sum_sq_dev(level, &f, 1.5).to_bits(),
                    sum_sq_dev(base, &f, 1.5).to_bits(),
                    "{ctx}"
                );
            }
        }
    }
}

// The rayon path computes the same blocks as the sequential one and folds
// them in the same order, so the bits must match. 200k rows exceeds the
// parallel threshold; the sliced input also exercises bitmap offsets.
#[test]
fn test_parallel_blocks_match_sequential_fold() {
    use crate::kernels::BLOCK;
    let level = SimdLevel::Avx512.supported();
    let f = f64_data(200_003, true).slice(3, 200_000);
    let sequential = (0..f.len())
        .step_by(BLOCK)
        .map(|start| sum_float(level, &f.slice(start, BLOCK.min(f.len() - start))))
        .fold(0.0, |a, b| a + b);
    assert_eq!(sum_float(level, &f).to_bits(), sequential.to_bits());
}

#[test]
fn test_int_sums_are_exact() {
    for len in LENS {
        for nulls in [false, true] {
            let i = i64_data(len, nulls);
            let expected: i128 = i.iter().flatten().map(i128::from).sum();
            assert_eq!(sum_int(SimdLevel::Avx512.supported(), &i), expected);
            let small: Int32Array = i.iter().map(|o| o.map(|x| x as i32)).collect();
            let expected: i128 = small.iter().flatten().map(i128::from).sum();
            assert_eq!(sum_int(SimdLevel::Avx512.supported(), &small), expected);
        }
    }
    let extremes = Int64Array::from(vec![i64::MAX; 40_000]);
    assert_eq!(
        sum_int(SimdLevel::Avx512.supported(), &extremes),
        i128::from(i64::MAX) * 40_000
    );
}

#[test]
fn test_sum_matches_sequential_within_rounding() {
    let f = f64_data(40_000, true);
    let seq: f64 = f.iter().flatten().filter(|v| !v.is_nan()).sum();
    let clean: Float64Array = f.iter().map(|o| o.filter(|v| !v.is_nan())).collect();
    let fast = sum_float(SimdLevel::Avx512.supported(), &clean);
    assert!(
        (fast - seq).abs() <= 1e-9 * seq.abs().max(1.0),
        "{fast} vs {seq}"
    );
}

#[test]
fn test_min_max_skip_nan_and_nulls() {
    let level = SimdLevel::Avx512.supported();
    let a = Float64Array::from(vec![Some(f64::NAN), None, Some(2.0), Some(-1.0)]);
    assert_eq!(min_max(level, &a, false), Some(-1.0));
    assert_eq!(min_max(level, &a, true), Some(2.0));
    let all_nan = Float64Array::from(vec![f64::NAN; 40]);
    assert_eq!(min_max(level, &all_nan, true), None);
    let neg_inf = Float64Array::from(vec![f64::NAN, f64::NEG_INFINITY]);
    assert_eq!(min_max(level, &neg_inf, true), Some(f64::NEG_INFINITY));
    let f32s = Float32Array::from(vec![Some(3.0f32), None, Some(f32::NAN)]);
    assert_eq!(min_max(level, &f32s, false), Some(3.0));
    let ints = Int64Array::from(vec![Some(i64::MIN), None]);
    assert_eq!(min_max(level, &ints, true), Some(i64::MIN));
    let none = Int32Array::from(vec![None, None]);
    assert_eq!(min_max(level, &none, true), None);
}

// Every integer width, at every SIMD level: exact and bit-identical.
macro_rules! int_width_sum_tests {
    ($($name:ident: $arr:ident, $ty:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            for len in LENS {
                for nulls in [false, true] {
                    let a: $arr = (0..len)
                        .map(|i| {
                            (!nulls || i % 5 != 1).then(|| {
                                let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                if i % 3 == 0 { x as $ty } else { (x >> 40) as $ty }
                            })
                        })
                        .collect();
                    let expected: i128 = a.iter().flatten().map(|v| v as i128).sum();
                    for level in SimdLevel::available() {
                        assert_eq!(
                            sum_int(level, &a),
                            expected,
                            "{level} len {len} nulls {nulls}"
                        );
                    }
                }
            }
            let top = vec![<$ty>::MAX; 40_000];
            let a = $arr::from(top);
            for level in SimdLevel::available() {
                assert_eq!(sum_int(level, &a), <$ty>::MAX as i128 * 40_000);
            }
            let bottom = $arr::from(vec![<$ty>::MIN; 40_000]);
            for level in SimdLevel::available() {
                assert_eq!(sum_int(level, &bottom), <$ty>::MIN as i128 * 40_000);
            }
        }
    )*};
}
int_width_sum_tests!(
    test_int8_sums_are_exact_at_every_level: Int8Array, i8,
    test_int16_sums_are_exact_at_every_level: Int16Array, i16,
    test_uint8_sums_are_exact_at_every_level: UInt8Array, u8,
    test_uint16_sums_are_exact_at_every_level: UInt16Array, u16,
    test_uint32_sums_are_exact_at_every_level: UInt32Array, u32,
    test_uint64_sums_are_exact_at_every_level: UInt64Array, u64,
);

// min/max of every integer width, at every SIMD level.
macro_rules! int_width_min_max_tests {
    ($($name:ident: $arr:ident, $ty:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            for len in LENS {
                for nulls in [false, true] {
                    let a: $arr = (0..len)
                        .map(|i| {
                            (!nulls || i % 5 != 1).then(|| {
                                let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                if i % 3 == 0 { x as $ty } else { (x >> 40) as $ty }
                            })
                        })
                        .collect();
                    let lo = a.iter().flatten().min();
                    let hi = a.iter().flatten().max();
                    for level in SimdLevel::available() {
                        let ctx = format!("{level} len {len} nulls {nulls}");
                        assert_eq!(min_max(level, &a, false), lo, "{ctx}");
                        assert_eq!(min_max(level, &a, true), hi, "{ctx}");
                    }
                }
            }
            let ends = $arr::from(vec![Some(<$ty>::MIN), None, Some(<$ty>::MAX)]);
            for level in SimdLevel::available() {
                assert_eq!(min_max(level, &ends, false), Some(<$ty>::MIN));
                assert_eq!(min_max(level, &ends, true), Some(<$ty>::MAX));
            }
        }
    )*};
}
int_width_min_max_tests!(
    test_int8_min_max_at_every_level: Int8Array, i8,
    test_int16_min_max_at_every_level: Int16Array, i16,
    test_uint8_min_max_at_every_level: UInt8Array, u8,
    test_uint16_min_max_at_every_level: UInt16Array, u16,
    test_uint32_min_max_at_every_level: UInt32Array, u32,
    test_uint64_min_max_at_every_level: UInt64Array, u64,
);
