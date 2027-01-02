//! Characterization of the group-by `sum`/`mean`/`min`/`max` columns, pinned
//! before the eager and the streaming paths share their code: the bits of
//! float sums and means against a reference fold written here, the special
//! values, the dtypes and names of the output columns, and the errors (the
//! variant and the text) in the order they are raised.

use crate::test_util::Lcg;
use crate::{AggExpr, AggOptions, DataFrame, RusticFramesError, Series};
use arrow::array::{
    Array, Date32Array, Float32Array, Float64Array, Int64Array, TimestampMillisecondArray,
    UInt64Array,
};
use arrow::datatypes::DataType;
use std::sync::Arc;

fn no_skip() -> AggOptions {
    AggOptions::new().skipna(false)
}

// The `Float64` column `name` of `df`, as bits.
fn f64_bits(df: &DataFrame, name: &str) -> Vec<u64> {
    let col = df.column(name).unwrap();
    assert_eq!(col.dtype(), &DataType::Float64, "dtype of {name}");
    let arr = col.downcast::<Float64Array>().unwrap();
    assert_eq!(arr.null_count(), 0, "nulls in {name}");
    arr.values().iter().map(|v| v.to_bits()).collect()
}

// The `Float32` column `name` of `df`, as bits.
fn f32_bits(df: &DataFrame, name: &str) -> Vec<u32> {
    let col = df.column(name).unwrap();
    assert_eq!(col.dtype(), &DataType::Float32, "dtype of {name}");
    let arr = col.downcast::<Float32Array>().unwrap();
    assert_eq!(arr.null_count(), 0, "nulls in {name}");
    arr.values().iter().map(|v| v.to_bits()).collect()
}

// A frame with the key `k` (values `keys`) and the value column `v`.
fn frame(keys: Vec<i32>, v: Series) -> DataFrame {
    DataFrame::new(vec![Series::from("k", keys), v]).unwrap()
}

// The row indices of each group of `keys`, groups in ascending key order,
// rows in row order.
fn groups_of(keys: &[i32]) -> Vec<Vec<usize>> {
    let mut by_key = std::collections::BTreeMap::<i32, Vec<usize>>::new();
    for (i, &k) in keys.iter().enumerate() {
        by_key.entry(k).or_default().push(i);
    }
    by_key.into_values().collect()
}

// Reference: the sum of the valid (non-null, and non-NaN with `skipna`)
// values of each group, folded in row order in f64 from +0.0.
fn ref_f64_sums(keys: &[i32], values: &[Option<f64>], skipna: bool) -> Vec<f64> {
    groups_of(keys)
        .iter()
        .map(|rows| {
            let mut sum = 0.0f64;
            for &i in rows {
                match values[i] {
                    Some(v) if skipna && v.is_nan() => {}
                    Some(v) => sum += v,
                    None => {}
                }
            }
            sum
        })
        .collect()
}

// Reference: the mean as sum / count of the same valid values; NaN when
// there is none.
fn ref_f64_means(keys: &[i32], values: &[Option<f64>], skipna: bool) -> Vec<f64> {
    groups_of(keys)
        .iter()
        .map(|rows| {
            let (mut sum, mut n) = (0.0f64, 0u64);
            for &i in rows {
                match values[i] {
                    Some(v) if skipna && v.is_nan() => {}
                    Some(v) => {
                        sum += v;
                        n += 1;
                    }
                    None => {}
                }
            }
            if n > 0 { sum / n as f64 } else { f64::NAN }
        })
        .collect()
}

// Random floats of every magnitude, with nulls and NaN, in a few groups.
fn random_floats(seed: u64, n: usize, groups: u64) -> (Vec<i32>, Vec<Option<f64>>) {
    let mut r = Lcg(seed);
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for _ in 0..n {
        keys.push(r.below(groups) as i32);
        let m = r.next() as f64 / 7.0;
        let scale = [1e-12, 1e-3, 1.0, 1e6, 1e12][r.below(5) as usize];
        values.push(match r.below(12) {
            0 => None,
            1 => Some(f64::NAN),
            2 => Some(-0.0),
            _ => Some(if r.below(2) == 0 {
                m * scale
            } else {
                -m * scale
            }),
        });
    }
    (keys, values)
}

#[test]
fn test_float64_sum_and_mean_bits_match_a_row_order_fold() {
    for (seed, n, groups) in [(1, 50, 3), (2, 5_000, 7), (3, 40_000, 2_000)] {
        let (keys, values) = random_floats(seed, n, groups);
        let df = frame(keys.clone(), Series::from("v", values.clone()));
        let g = df.group_by("k").unwrap();
        for skipna in [true, false] {
            let options = AggOptions::new().skipna(skipna);
            let sums = g.sum_with("v", options).unwrap();
            let means = g.mean_with("v", options).unwrap();
            let want = ref_f64_sums(&keys, &values, skipna);
            let got = f64_bits(&sums, "v_sum");
            for (i, (&g, w)) in got.iter().zip(&want).enumerate() {
                if w.is_nan() {
                    assert!(f64::from_bits(g).is_nan(), "sum {i} skipna={skipna}");
                } else {
                    assert_eq!(g, w.to_bits(), "sum {i} skipna={skipna} n={n}");
                }
            }
            let want = ref_f64_means(&keys, &values, skipna);
            let got = f64_bits(&means, "v_mean");
            for (i, (&g, w)) in got.iter().zip(&want).enumerate() {
                if w.is_nan() {
                    assert!(f64::from_bits(g).is_nan(), "mean {i} skipna={skipna}");
                } else {
                    assert_eq!(g, w.to_bits(), "mean {i} skipna={skipna} n={n}");
                }
            }
        }
    }
}

#[test]
fn test_float32_sum_is_a_f64_fold_rounded_once() {
    // 2^24 + 1 + 1 + 1: adding in f32 loses every 1 (16777216), adding in
    // f64 and rounding once gives 16777219 -> 16777220 in f32.
    let keys = vec![0, 0, 0, 0, 1, 1, 1];
    let values = vec![
        Some(16_777_216.0f32),
        Some(1.0),
        Some(1.0),
        Some(1.0),
        Some(0.1),
        Some(0.2),
        Some(0.3),
    ];
    let df = frame(keys.clone(), Series::from("v", values.clone()));
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    let got = f32_bits(&sums, "v_sum");
    let want = |rows: &[usize]| -> f32 {
        let mut s = 0.0f64;
        for &i in rows {
            s += values[i].unwrap() as f64;
        }
        s as f32
    };
    assert_eq!(got[0], want(&[0, 1, 2, 3]).to_bits());
    assert_eq!(got[1], want(&[4, 5, 6]).to_bits());
    assert_eq!(got[0], 16_777_220.0f32.to_bits());
    // The reference differs from a plain f32 fold, so the test can tell them apart.
    let f32_fold: f32 = [16_777_216.0f32, 1.0, 1.0, 1.0].iter().sum();
    assert_ne!(f32_fold.to_bits(), got[0]);
    let f64_fold = (0.1f32 as f64 + 0.2f32 as f64 + 0.3f32 as f64) as f32;
    assert_eq!(got[1], f64_fold.to_bits());
}

#[test]
fn test_float32_sum_and_mean_bits_match_the_reference_on_random_data() {
    let mut r = Lcg(77);
    let n = 30_000;
    let keys: Vec<i32> = (0..n).map(|_| r.below(500) as i32).collect();
    let values: Vec<Option<f32>> = (0..n)
        .map(|_| match r.below(15) {
            0 => None,
            1 => Some(f32::NAN),
            _ => Some((r.next() as f32 / 3.0) * [1e-4f32, 1.0, 1e4][r.below(3) as usize]),
        })
        .collect();
    let df = frame(keys.clone(), Series::from("v", values.clone()));
    let g = df.group_by("k").unwrap();
    let sums = g.sum("v").unwrap();
    let means = g.mean("v").unwrap();
    let as_f64: Vec<Option<f64>> = values.iter().map(|v| v.map(f64::from)).collect();
    let want: Vec<u32> = ref_f64_sums(&keys, &as_f64, true)
        .into_iter()
        .map(|s| (s as f32).to_bits())
        .collect();
    assert_eq!(f32_bits(&sums, "v_sum"), want);
    let want: Vec<u64> = ref_f64_means(&keys, &as_f64, true)
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(f64_bits(&means, "v_mean"), want);
}

// The mean of every integer width: the group's values added in f64 in row
// order, divided by the count; the sum exact in the wide type.
macro_rules! int_mean_bits_tests {
    ($($name:ident: $ty:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            let mut r = Lcg(5);
            let n = 6_000usize;
            let keys: Vec<i32> = (0..n).map(|i| (i % 5) as i32).collect();
            let pick = |r: &mut Lcg| -> Option<$ty> {
                match r.below(10) {
                    0 => None,
                    1 => Some(<$ty>::MAX),
                    2 => Some(<$ty>::MIN),
                    _ => Some((r.next() as i64).wrapping_mul(r.next() as i64 | 1) as $ty),
                }
            };
            let values: Vec<Option<$ty>> = (0..n).map(|_| pick(&mut r)).collect();
            let df = frame(keys.clone(), Series::from("v", values.clone()));
            let means = df.group_by("k").unwrap().mean("v").unwrap();
            let want: Vec<u64> = groups_of(&keys)
                .iter()
                .map(|rows| {
                    let (mut s, mut c) = (0.0f64, 0u64);
                    for &i in rows {
                        if let Some(v) = values[i] {
                            s += v as f64;
                            c += 1;
                        }
                    }
                    (s / c as f64).to_bits()
                })
                .collect();
            assert_eq!(f64_bits(&means, "v_mean"), want);
        }
    )*};
}

int_mean_bits_tests!(
    test_int8_mean_bits_match_the_reference: i8,
    test_int16_mean_bits_match_the_reference: i16,
    test_int32_mean_bits_match_the_reference: i32,
    test_int64_mean_bits_match_the_reference: i64,
    test_uint8_mean_bits_match_the_reference: u8,
    test_uint16_mean_bits_match_the_reference: u16,
    test_uint32_mean_bits_match_the_reference: u32,
    test_uint64_mean_bits_match_the_reference: u64,
);

#[test]
fn test_int64_and_uint64_above_2_pow_53() {
    // Values that f64 cannot hold: the sum is exact, the mean is the f64 fold.
    let keys = vec![0, 0, 0, 1, 1];
    let big = (1i64 << 53) + 1;
    let signed = vec![big, big, big + 2, -big, -big - 4];
    let df = frame(keys.clone(), Series::from("v", signed.clone()));
    let g = df.group_by("k").unwrap();
    let sums = g.sum("v").unwrap();
    let got = sums
        .column("v_sum")
        .unwrap()
        .downcast::<Int64Array>()
        .unwrap();
    assert_eq!(got.values().to_vec(), [3 * big + 2, -2 * big - 4]);
    let means = g.mean("v").unwrap();
    let want = |rows: &[usize]| {
        let s: f64 = rows.iter().map(|&i| signed[i] as f64).sum();
        (s / rows.len() as f64).to_bits()
    };
    assert_eq!(
        f64_bits(&means, "v_mean"),
        [want(&[0, 1, 2]), want(&[3, 4])]
    );

    let ubig = (1u64 << 63) + 1;
    let unsigned = vec![ubig, 5, 7, (1u64 << 62) + 3, (1u64 << 62) + 5];
    let df = frame(keys, Series::from("v", unsigned.clone()));
    let g = df.group_by("k").unwrap();
    let sums = g.sum("v").unwrap();
    let got = sums
        .column("v_sum")
        .unwrap()
        .downcast::<UInt64Array>()
        .unwrap();
    assert_eq!(got.values().to_vec(), [ubig + 12, (1u64 << 63) + 8]);
    let means = g.mean("v").unwrap();
    let want = |rows: &[usize]| {
        let s: f64 = rows.iter().map(|&i| unsigned[i] as f64).sum();
        (s / rows.len() as f64).to_bits()
    };
    assert_eq!(
        f64_bits(&means, "v_mean"),
        [want(&[0, 1, 2]), want(&[3, 4])]
    );
}

#[test]
fn test_a_group_of_only_negative_zeros_sums_and_averages_to_positive_zero() {
    let keys = vec![0, 0, 1, 1];
    for skipna in [true, false] {
        let options = AggOptions::new().skipna(skipna);
        let df = frame(
            keys.clone(),
            Series::from("v", vec![-0.0f64, -0.0, 1.0, -0.0]),
        );
        let g = df.group_by("k").unwrap();
        let sums = g.sum_with("v", options).unwrap();
        assert_eq!(
            f64_bits(&sums, "v_sum"),
            [0.0f64.to_bits(), 1.0f64.to_bits()]
        );
        let means = g.mean_with("v", options).unwrap();
        assert_eq!(
            f64_bits(&means, "v_mean"),
            [0.0f64.to_bits(), 0.5f64.to_bits()]
        );
        let df = frame(
            keys.clone(),
            Series::from("v", vec![-0.0f32, -0.0, 1.0, -0.0]),
        );
        let sums = df.group_by("k").unwrap().sum_with("v", options).unwrap();
        assert_eq!(
            f32_bits(&sums, "v_sum"),
            [0.0f32.to_bits(), 1.0f32.to_bits()]
        );
    }
}

#[test]
fn test_infinities_of_opposite_signs_sum_to_nan_and_overflow_to_infinity() {
    let keys = vec![0, 0, 1, 1, 2, 2, 3];
    let values = vec![
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e308,
        1e308,
        -1e308,
        -1e308,
        f64::INFINITY,
    ];
    for skipna in [true, false] {
        let options = AggOptions::new().skipna(skipna);
        let df = frame(keys.clone(), Series::from("v", values.clone()));
        let g = df.group_by("k").unwrap();
        let sums = f64_bits(&g.sum_with("v", options).unwrap(), "v_sum");
        assert!(f64::from_bits(sums[0]).is_nan(), "skipna={skipna}");
        assert_eq!(
            sums[1..],
            [
                f64::INFINITY.to_bits(),
                f64::NEG_INFINITY.to_bits(),
                f64::INFINITY.to_bits()
            ]
        );
        let means = f64_bits(&g.mean_with("v", options).unwrap(), "v_mean");
        assert!(f64::from_bits(means[0]).is_nan(), "skipna={skipna}");
        assert_eq!(
            means[1..],
            [
                f64::INFINITY.to_bits(),
                f64::NEG_INFINITY.to_bits(),
                f64::INFINITY.to_bits()
            ]
        );
    }
    // In f32 the same values overflow earlier: 3e38 + 3e38 is inf as f32
    // only if the f64 sum rounded once does not fit, and it does not.
    let df = frame(vec![0, 0], Series::from("v", vec![3e38f32, 3e38]));
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(f32_bits(&sums, "v_sum"), [f32::INFINITY.to_bits()]);
}

#[test]
fn test_groups_of_only_nulls_or_only_nan() {
    let keys = vec![0, 0, 1, 1, 2, 2];
    let values: Vec<Option<f64>> = vec![
        None,
        None,
        Some(f64::NAN),
        Some(f64::NAN),
        None,
        Some(f64::NAN),
    ];
    let df = frame(keys.clone(), Series::from("v", values));
    let g = df.group_by("k").unwrap();
    // skipna (the default): NaN counts as null.
    let sums = g.sum("v").unwrap();
    assert_eq!(f64_bits(&sums, "v_sum"), [0u64; 3]);
    let means = f64_bits(&g.mean("v").unwrap(), "v_mean");
    assert!(means.iter().all(|&b| f64::from_bits(b).is_nan()));
    // Without it: nulls are still skipped, NaN propagates.
    let sums = f64_bits(&g.sum_with("v", no_skip()).unwrap(), "v_sum");
    assert_eq!(sums[0], 0);
    assert!(f64::from_bits(sums[1]).is_nan() && f64::from_bits(sums[2]).is_nan());
    let means = f64_bits(&g.mean_with("v", no_skip()).unwrap(), "v_mean");
    assert!(means.iter().all(|&b| f64::from_bits(b).is_nan()));

    // Float32 and an integer column of nulls.
    let df = frame(
        keys.clone(),
        Series::from(
            "v",
            vec![
                None,
                None,
                Some(f32::NAN),
                Some(f32::NAN),
                None,
                Some(f32::NAN),
            ],
        ),
    );
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(f32_bits(&sums, "v_sum"), [0u32; 3]);
    let df = frame(keys, Series::from("v", vec![None::<i32>; 6]));
    let g = df.group_by("k").unwrap();
    let sums = g.sum("v").unwrap();
    let got = sums
        .column("v_sum")
        .unwrap()
        .downcast::<Int64Array>()
        .unwrap();
    assert_eq!(got.values().to_vec(), [0, 0, 0]);
    assert_eq!(got.null_count(), 0);
    let means = f64_bits(&g.mean("v").unwrap(), "v_mean");
    assert!(means.iter().all(|&b| f64::from_bits(b).is_nan()));
}

// A date, timestamp (with a time zone) and string column next to the key.
fn temporal_frame() -> DataFrame {
    let stamps = TimestampMillisecondArray::from(vec![Some(30), Some(10), None, Some(20)])
        .with_timezone("+02:00");
    DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2, 2]),
        Series::new(
            "d",
            Arc::new(Date32Array::from(vec![
                Some(300),
                Some(100),
                None,
                Some(200),
            ])),
        )
        .with_date_format("DD/MM/YYYY"),
        Series::new("t", Arc::new(stamps)),
        Series::from("s", vec!["a", "b", "c", "d"]),
        Series::from("b", vec![true, false, true, true]),
    ])
    .unwrap()
}

#[test]
fn test_min_and_max_keep_the_dtype_time_zone_and_date_format() {
    let df = temporal_frame();
    let g = df.group_by("k").unwrap();
    let tz_dtype = DataType::Timestamp(
        arrow::datatypes::TimeUnit::Millisecond,
        Some("+02:00".into()),
    );
    for (name, dtype) in [("d", DataType::Date32), ("t", tz_dtype)] {
        for (is_max, suffix) in [(false, "min"), (true, "max")] {
            let out = if is_max { g.max(name) } else { g.min(name) }.unwrap();
            let col = format!("{name}_{suffix}");
            assert_eq!(out.column_names(), ["k", col.as_str()]);
            let series = out.column(&col).unwrap();
            assert_eq!(series.dtype(), &dtype, "{col}");
            assert_eq!(
                series.date_format,
                df.column(name).unwrap().date_format,
                "{col}"
            );
        }
    }
    let out = g.min("d").unwrap();
    let dates = out
        .column("d_min")
        .unwrap()
        .downcast::<Date32Array>()
        .unwrap();
    assert_eq!((dates.value(0), dates.is_null(1)), (100, false));
    assert_eq!(dates.value(1), 200);
    let out = g.max("d").unwrap();
    let dates = out
        .column("d_max")
        .unwrap()
        .downcast::<Date32Array>()
        .unwrap();
    assert_eq!((dates.value(0), dates.value(1)), (300, 200));
    let out = g.max("t").unwrap();
    let stamps = out
        .column("t_max")
        .unwrap()
        .downcast::<TimestampMillisecondArray>()
        .unwrap();
    assert_eq!((stamps.value(0), stamps.value(1)), (30, 20));
    assert!(out.column("d").is_err());
    // The date format survives, the formatted rows show it.
    assert_eq!(g.min("d").unwrap().row(0).unwrap(), ["1", "11/04/1970"]);
}

#[test]
fn test_a_group_without_valid_values_has_a_null_min_and_max() {
    let df = frame(
        vec![0, 0, 1],
        Series::from("v", vec![None, None, Some(4i16)]),
    );
    let g = df.group_by("k").unwrap();
    for out in [g.min("v").unwrap(), g.max("v").unwrap()] {
        let col = &out.columns()[1];
        assert_eq!(col.dtype(), &DataType::Int16);
        assert_eq!(
            (col.data().is_null(0), col.data().is_null(1)),
            (true, false)
        );
    }
}

#[test]
fn test_output_names_dtypes_and_the_agg_suffix() {
    let df = DataFrame::new(vec![
        Series::from("v_sum", vec![1i32, 1, 2]),
        Series::from("v_mean", vec![1i32, 1, 2]),
        Series::from("v_min", vec![1i32, 1, 2]),
        Series::from("v_max", vec![1i32, 1, 2]),
        Series::from("v", vec![1.5f32, 2.5, 3.5]),
    ])
    .unwrap();
    for (key, out) in [
        ("v_sum", "v_sum_agg"),
        ("v_mean", "v_mean_agg"),
        ("v_min", "v_min_agg"),
        ("v_max", "v_max_agg"),
    ] {
        let g = df.group_by(key).unwrap();
        let result = match key {
            "v_sum" => g.sum("v"),
            "v_mean" => g.mean("v"),
            "v_min" => g.min("v"),
            _ => g.max("v"),
        }
        .unwrap();
        assert_eq!(result.column_names(), [key, out]);
    }
    // Plain names and dtypes: sum Float32, mean Float64, min and max Float32.
    let g = df.group_by("v_sum").unwrap();
    let all = g
        .agg(&[
            AggExpr::sum("v"),
            AggExpr::mean("v"),
            AggExpr::min("v"),
            AggExpr::max("v"),
            AggExpr::sum("v").alias("total"),
            AggExpr::size(),
        ])
        .unwrap();
    assert_eq!(
        all.column_names(),
        [
            "v_sum",
            "v_sum_agg",
            "v_mean",
            "v_min",
            "v_max",
            "total",
            "size"
        ]
    );
    let dtypes: Vec<&DataType> = all.columns().iter().map(|c| c.dtype()).collect();
    assert_eq!(
        dtypes,
        [
            &DataType::Int32,
            &DataType::Float32,
            &DataType::Float64,
            &DataType::Float32,
            &DataType::Float32,
            &DataType::Float32,
            &DataType::Int64
        ]
    );
    // An alias is taken as is, even when it looks like a default name.
    let out = g
        .agg(&[
            AggExpr::mean("v").alias("v_sum_agg"),
            AggExpr::max("v").alias("x"),
        ])
        .unwrap();
    assert_eq!(out.column_names(), ["v_sum", "v_sum_agg", "x"]);
    // Integer sums and the means of ints.
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1]),
        Series::from("a", vec![1u8, 2]),
        Series::from("b", vec![1i16, 2]),
    ])
    .unwrap();
    let out = df
        .group_by("k")
        .unwrap()
        .agg(&[AggExpr::sum("a"), AggExpr::sum("b"), AggExpr::mean("a")])
        .unwrap();
    let dtypes: Vec<&DataType> = out.columns().iter().map(|c| c.dtype()).collect();
    assert_eq!(
        dtypes,
        [
            &DataType::Int32,
            &DataType::UInt64,
            &DataType::Int64,
            &DataType::Float64
        ]
    );
}

// The variant and the text of an error.
fn text(err: RusticFramesError) -> (&'static str, String) {
    let variant = match &err {
        RusticFramesError::ColumnNotFound(_) => "ColumnNotFound",
        RusticFramesError::OperationNotSupported(_) => "OperationNotSupported",
        RusticFramesError::ArithmeticOverflow(_) => "ArithmeticOverflow",
        RusticFramesError::DuplicateColumnName(_) => "DuplicateColumnName",
        _ => "other",
    };
    (variant, err.to_string())
}

#[test]
fn test_sum_and_mean_of_unsupported_dtypes_name_the_operation_and_dtype() {
    let df = temporal_frame();
    let g = df.group_by("k").unwrap();
    for (column, dtype) in [("s", "Utf8"), ("b", "Boolean"), ("d", "Date32")] {
        // Booleans sum (to a count of the true values).
        if column != "b" {
            let err = g.sum(column).unwrap_err();
            assert_eq!(
                text(err),
                (
                    "OperationNotSupported",
                    format!("operation not supported: sum() not supported for {dtype}")
                ),
                "sum of {column}"
            );
        }
        let err = g.mean(column).unwrap_err();
        assert_eq!(
            text(err),
            (
                "OperationNotSupported",
                format!("operation not supported: mean() not supported for {dtype}")
            ),
            "mean of {column}"
        );
        // The same through agg and with the other options.
        if column != "b" {
            let err = g.sum_with(column, no_skip()).unwrap_err();
            assert_eq!(text(err).0, "OperationNotSupported");
        }
    }
    // min and max of a column that has neither (strings and booleans do).
    let large = arrow::array::LargeStringArray::from(vec!["a", "b", "c", "d"]);
    let df = DataFrame::new(vec![
        df.column("k").unwrap().clone(),
        Series::new("s", Arc::new(large)),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    {
        let (column, dtype) = ("s", "LargeUtf8");
        assert_eq!(
            text(g.min(column).unwrap_err()),
            (
                "OperationNotSupported",
                format!("operation not supported: min() not supported for {dtype}")
            )
        );
        assert_eq!(
            text(g.max(column).unwrap_err()),
            (
                "OperationNotSupported",
                format!("operation not supported: max() not supported for {dtype}")
            )
        );
    }
}

#[test]
fn test_a_missing_aggregated_column() {
    let df = temporal_frame();
    let g = df.group_by("k").unwrap();
    let want = ("ColumnNotFound", "column not found: nope".to_string());
    assert_eq!(text(g.sum("nope").unwrap_err()), want);
    assert_eq!(text(g.mean("nope").unwrap_err()), want);
    assert_eq!(text(g.min("nope").unwrap_err()), want);
    assert_eq!(text(g.max("nope").unwrap_err()), want);
    assert_eq!(text(g.agg(&[AggExpr::sum("nope")]).unwrap_err()), want);
}

#[test]
fn test_sum_overflow_of_i64_and_u64_names_the_column_and_the_type() {
    let df = frame(vec![0, 0], Series::from("v", vec![i64::MAX, 1]));
    let err = df.group_by("k").unwrap().sum("v").unwrap_err();
    assert_eq!(
        text(err),
        (
            "ArithmeticOverflow",
            "arithmetic overflow: sum of column 'v' (Int64) does not fit in i64 for some group"
                .to_string()
        )
    );
    let df = frame(vec![0, 0], Series::from("w", vec![u64::MAX, 1]));
    let err = df.group_by("k").unwrap().sum("w").unwrap_err();
    assert_eq!(
        text(err),
        (
            "ArithmeticOverflow",
            "arithmetic overflow: sum of column 'w' (UInt64) does not fit in u64 for some group"
                .to_string()
        )
    );
    // Narrower widths overflow their wide type, not their own: the message
    // names the column's dtype and the wide type.
    let df = frame(vec![0, 0], Series::from("v", vec![i64::MIN, -1]));
    let err = df.group_by("k").unwrap().sum("v").unwrap_err();
    assert_eq!(text(err).0, "ArithmeticOverflow");
    let df = frame(vec![0, 0], Series::from("u", vec![u64::MAX, u64::MAX]));
    let err = df
        .group_by("k")
        .unwrap()
        .agg(&[AggExpr::mean("u"), AggExpr::sum("u")])
        .unwrap_err();
    assert_eq!(
        text(err).1,
        "arithmetic overflow: sum of column 'u' (UInt64) does not fit in u64 for some group"
    );
}

#[test]
fn test_the_first_failing_aggregate_wins() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1]),
        Series::from("ok", vec![1i32, 2]),
        Series::from("s", vec!["a", "b"]),
        Series::from("big", vec![i64::MAX, 1]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let first = |aggs: &[AggExpr]| text(g.agg(aggs).unwrap_err());
    let unsupported = (
        "OperationNotSupported",
        "operation not supported: sum() not supported for Utf8".to_string(),
    );
    let missing = ("ColumnNotFound", "column not found: nope".to_string());
    let overflow = (
        "ArithmeticOverflow",
        "arithmetic overflow: sum of column 'big' (Int64) does not fit in i64 for some group"
            .to_string(),
    );
    assert_eq!(
        first(&[AggExpr::sum("ok"), AggExpr::sum("s"), AggExpr::sum("nope")]),
        unsupported
    );
    assert_eq!(
        first(&[AggExpr::sum("ok"), AggExpr::sum("nope"), AggExpr::sum("s")]),
        missing
    );
    assert_eq!(
        first(&[AggExpr::mean("ok"), AggExpr::sum("big"), AggExpr::mean("s")]),
        overflow
    );
    assert_eq!(
        first(&[
            AggExpr::mean("s"),
            AggExpr::sum("big"),
            AggExpr::sum("nope")
        ]),
        (
            "OperationNotSupported",
            "operation not supported: mean() not supported for Utf8".to_string()
        )
    );
}

#[test]
fn test_a_name_conflict_comes_before_the_aggregate_error() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1]),
        Series::from("ok", vec![1i32, 2]),
        Series::from("s", vec!["a", "b"]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    // An alias equal to the key, and two aggregates with one name, with a
    // failing aggregate in front.
    assert_eq!(
        text(
            g.agg(&[AggExpr::sum("s"), AggExpr::sum("ok").alias("k")])
                .unwrap_err()
        ),
        (
            "DuplicateColumnName",
            "duplicate column name found: k".to_string()
        )
    );
    assert_eq!(
        text(
            g.agg(&[AggExpr::sum("nope"), AggExpr::sum("ok"), AggExpr::sum("ok")])
                .unwrap_err()
        ),
        (
            "DuplicateColumnName",
            "duplicate column name found: ok_sum".to_string()
        )
    );
    // The single methods report the clash of their default name first.
    let df = DataFrame::new(vec![
        Series::from("v_sum", vec![1i32, 1]),
        Series::from("v", vec!["a", "b"]),
    ])
    .unwrap();
    let err = df.group_by("v_sum").unwrap().sum("v").unwrap_err();
    assert_eq!(
        text(err),
        (
            "OperationNotSupported",
            "operation not supported: sum() not supported for Utf8".to_string()
        ),
        "the `_agg` suffix avoids the clash"
    );
}
