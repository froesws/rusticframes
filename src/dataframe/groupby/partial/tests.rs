use super::*;
use crate::test_util::{assert_bit_identical, assert_close, relative_difference};
use crate::{AggOptions, Series};
use arrow::datatypes::Float64Type;
use std::ops::Range;
use std::sync::Arc;

// Rows `range` of `df`.
fn rows(df: &DataFrame, range: Range<usize>) -> DataFrame {
    let columns = df
        .columns()
        .iter()
        .map(|s| s.with_data(s.data().slice(range.start, range.len())))
        .collect();
    DataFrame::new(columns).unwrap()
}

// `df` cut before each row of `cuts` (in order, repeats making empty
// parts), each part aggregated with a table for `room` rows, merged.
fn in_parts(
    df: &DataFrame,
    cuts: &[usize],
    keys: &[&str],
    options: GroupByOptions,
    aggs: &[AggExpr],
    room: usize,
) -> Result<DataFrame, RusticFramesError> {
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(df.shape().0);
    let parts = bounds
        .windows(2)
        .map(|w| partial(&rows(df, w[0]..w[1]), keys, options, aggs, room))
        .collect::<Result<Vec<_>, _>>()?;
    merge(&parts, keys, options, aggs)
}

// Ways to cut `n` rows: whole, one row a part, two and three rows a
// part, and uneven parts with empty ones.
fn cuts(n: usize) -> Vec<Vec<usize>> {
    vec![
        vec![],
        (1..n).collect(),
        (2..n).step_by(2).collect(),
        (3..n).step_by(3).collect(),
        vec![0, 1, 1, 5.min(n), n],
    ]
}

// Twelve rows of keys of every kind (missing ones, NaN with both signs,
// -0.0 and 0.0, dates with a format) and values whose sums are exact
// in any order (small multiples of powers of two), with nulls, NaN,
// -0.0 and integers at their limits.
fn mixed() -> DataFrame {
    let nan = f64::NAN;
    let dates = arrow::array::Date32Array::from(vec![
        Some(9000),
        None,
        Some(9100),
        Some(9000),
        Some(8000),
        Some(9500),
        None,
        Some(9100),
        Some(9000),
        Some(8000),
        Some(9500),
        Some(9100),
    ]);
    DataFrame::new(vec![
        Series::from(
            "ki",
            vec![
                Some(3i32),
                None,
                Some(-1),
                Some(3),
                Some(0),
                Some(7),
                None,
                Some(3),
                Some(-1),
                Some(0),
                Some(7),
                Some(3),
            ],
        ),
        Series::from(
            "kf",
            vec![
                Some(0.5),
                Some(-nan),
                Some(-0.0),
                None,
                Some(0.0),
                Some(nan),
                Some(0.5),
                None,
                Some(-0.0),
                Some(nan),
                Some(2.0),
                Some(-nan),
            ],
        ),
        Series::from(
            "ks",
            vec![
                Some("b"),
                Some("a"),
                None,
                Some("b"),
                Some(""),
                Some("a"),
                None,
                Some("b"),
                Some("a"),
                Some(""),
                Some("b"),
                Some("a"),
            ],
        ),
        Series::new("kd", Arc::new(dates)).with_date_format("DD/MM/YYYY"),
        Series::from(
            "vi",
            vec![
                Some(1i32),
                None,
                Some(i32::MAX),
                Some(-4),
                Some(i32::MIN),
                Some(2),
                Some(3),
                None,
                Some(5),
                Some(-1),
                Some(0),
                Some(7),
            ],
        ),
        Series::from("vu", vec![1u64, 2, 0, u64::MAX / 4, 3, 5, 8, 0, 1, 2, 4, 6]),
        Series::from(
            "vf",
            vec![
                Some(0.25),
                None,
                Some(nan),
                Some(-0.0),
                Some(0.0),
                Some(1.5),
                Some(-2.5),
                Some(0.25),
                Some(-0.0),
                Some(nan),
                Some(3.0),
                Some(0.0),
            ],
        ),
        Series::from(
            "vs",
            vec![
                Some(1.5f32),
                Some(f32::NAN),
                None,
                Some(-0.0),
                Some(0.0),
                Some(2.5),
                Some(-1.0),
                Some(1.5),
                Some(0.5),
                None,
                Some(-0.0),
                Some(4.0),
            ],
        ),
    ])
    .unwrap()
}

// Every aggregate of `mixed`'s values.
fn every_agg() -> Vec<AggExpr> {
    let keep_nan = AggOptions::new().skipna(false);
    vec![
        AggExpr::size(),
        AggExpr::count("vf"),
        AggExpr::count_with("vs", CountMode::Null),
        AggExpr::count_with_options("vf", CountMode::Valid, keep_nan).alias("vf_arrow"),
        AggExpr::count("vi"),
        AggExpr::sum("vi"),
        AggExpr::sum("vu"),
        AggExpr::sum("vf"),
        AggExpr::sum_with("vf", keep_nan).alias("vf_nan"),
        AggExpr::sum("vs"),
        AggExpr::sum_with("vs", keep_nan).alias("vs_nan"),
        AggExpr::mean("vi"),
        AggExpr::mean("vu"),
        AggExpr::mean("vf"),
        AggExpr::mean_with("vs", keep_nan),
        AggExpr::min("vf"),
        AggExpr::max("vf"),
        AggExpr::min("vs"),
        AggExpr::max("vi"),
        AggExpr::min("kd").alias("first"),
        AggExpr::max("vu"),
    ]
}

// Every option, on keys of each kind alone and together.
fn group_bys() -> Vec<(Vec<&'static str>, GroupByOptions)> {
    let keys: [&[&str]; 7] = [
        &["ki"],
        &["kf"],
        &["ks"],
        &["kd"],
        &["ks", "ki"],
        &["kf", "ks"],
        &["kd", "kf", "ki"],
    ];
    let mut out = Vec::new();
    for k in keys {
        for dropna in [false, true] {
            for nan_is_null in [true, false] {
                let options = GroupByOptions::new()
                    .dropna(dropna)
                    .nan_is_null(nan_is_null);
                out.push((k.to_vec(), options));
            }
        }
    }
    out
}

#[test]
fn test_parts_merge_to_the_whole_group_by() {
    // Exact sums: the same frame bit for bit, however the rows are
    // cut, with or without a table for the integer keys.
    let df = mixed();
    let aggs = every_agg();
    for (keys, options) in group_bys() {
        let whole = df
            .group_by_with(&keys, options)
            .unwrap()
            .agg(&aggs)
            .unwrap();
        for cut in cuts(df.shape().0) {
            for room in [0, 1 << 20] {
                let merged = in_parts(&df, &cut, &keys, options, &aggs, room).unwrap();
                let same = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    assert_bit_identical(&merged, &whole)
                }));
                assert!(same.is_ok(), "{keys:?} {options:?} cut at {cut:?}");
            }
        }
    }
}

#[test]
fn test_parts_change_only_the_last_digits_of_float_sums() {
    // Tenths do not add exactly: each part's sum rounds on its own.
    let n = 1_000;
    let df = DataFrame::new(vec![
        Series::from("k", (0..n).map(|i| i % 7).collect::<Vec<i64>>()),
        Series::from("x", (0..n).map(|i| i as f64 / 10.0).collect::<Vec<_>>()),
        Series::from("y", (0..n).map(|i| i as f32 / 10.0).collect::<Vec<_>>()),
    ])
    .unwrap();
    let aggs = [
        AggExpr::sum("x"),
        AggExpr::mean("x"),
        AggExpr::sum("y"),
        AggExpr::mean("y"),
    ];
    let whole = df.group_by("k").unwrap().agg(&aggs).unwrap();
    let cut: Vec<usize> = (64..n as usize).step_by(64).collect();
    let merged = in_parts(&df, &cut, &["k"], GroupByOptions::new(), &aggs, 0).unwrap();
    assert_close(&merged, &whole);
    // The same parts merge to the same bits every time.
    let again = in_parts(&df, &cut, &["k"], GroupByOptions::new(), &aggs, 0).unwrap();
    assert_bit_identical(&again, &merged);
    let mut worst = 0.0f64;
    for name in ["x_sum", "x_mean"] {
        let (a, b) = (merged.column(name).unwrap(), whole.column(name).unwrap());
        let (a, b) = (
            a.primitive::<Float64Type>().unwrap(),
            b.primitive::<Float64Type>().unwrap(),
        );
        for (x, y) in a.values().iter().zip(b.values()) {
            worst = worst.max(relative_difference(*x, *y));
        }
    }
    assert!(worst < 1e-14, "{worst}");
}

#[test]
fn test_parts_fail_when_an_integer_sum_leaves_its_type() {
    let max = i64::MAX;
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32; 4]),
        Series::from("v", vec![max, max, -max, -max]),
        Series::from("u", vec![u64::MAX, 0, 1, 0]),
    ])
    .unwrap();
    let options = GroupByOptions::new();
    let sum = |c: &str| [AggExpr::sum(c)];
    // A part's sum leaves i64, the group's does not.
    assert!(df.group_by("k").unwrap().agg(&sum("v")).is_ok());
    let err = in_parts(&df, &[2], &["k"], options, &sum("v"), 0).unwrap_err();
    assert!(
        matches!(err, RusticFramesError::ArithmeticOverflow(_)),
        "{err:?}"
    );
    // With one row a part, the merge adds them exactly.
    let merged = in_parts(&df, &[1, 2, 3], &["k"], options, &sum("v"), 0).unwrap();
    assert_bit_identical(&merged, &df.group_by("k").unwrap().agg(&sum("v")).unwrap());
    // The group's sum leaves u64: the merge fails.
    assert!(df.group_by("k").unwrap().agg(&sum("u")).is_err());
    let err = in_parts(&df, &[1, 2, 3], &["k"], options, &sum("u"), 0).unwrap_err();
    assert!(
        matches!(err, RusticFramesError::ArithmeticOverflow(_)),
        "{err:?}"
    );
}

#[test]
fn test_parts_fail_as_the_group_by_fails() {
    let df = mixed();
    let options = GroupByOptions::new();
    let fails = |keys: &[&str], aggs: &[AggExpr]| {
        let eager = df.group_by_with(keys, options).and_then(|g| g.agg(aggs));
        let part = partial(&df, keys, options, aggs, 0).map(|_| ());
        assert_eq!(format!("{:?}", part), format!("{:?}", eager.map(|_| ())));
    };
    fails(&["nope"], &[AggExpr::size()]);
    fails(&["ks"], &[AggExpr::sum("nope")]);
    fails(&["ks"], &[AggExpr::sum("kd")]);
    fails(&["ks"], &[AggExpr::mean("ks")]);
    fails(&[], &[AggExpr::size()]);
    // No parts at all.
    assert!(merge(&[], &["ks"], options, &[AggExpr::size()]).is_err());
}

#[test]
fn test_merge_of_many_large_parts_sums_each_part_then_adds_in_part_order() {
    // Enough partial rows to run a merge's aggregates on several threads:
    // the float sums must still be each part's sums, added in part order.
    let (parts, per_part, groups) = (20usize, 8_000usize, 6_000i64);
    let key = |i: usize| (i as i64 * 7919) % groups;
    let value = |i: usize| ((i * 2_654_435_761) % 1_000_003) as f64 / 1_000.0 + 0.1;
    let n = parts * per_part;
    let df = DataFrame::new(vec![
        Series::from("k", (0..n).map(key).collect::<Vec<i64>>()),
        Series::from("x", (0..n).map(value).collect::<Vec<f64>>()),
        Series::from("v", (0..n).map(|i| i as i64).collect::<Vec<i64>>()),
    ])
    .unwrap();
    let aggs = [
        AggExpr::size(),
        AggExpr::sum("x"),
        AggExpr::mean("x"),
        AggExpr::sum("v"),
        AggExpr::max("x"),
    ];
    let cut: Vec<usize> = (1..parts).map(|p| p * per_part).collect();
    let merged = in_parts(&df, &cut, &["k"], GroupByOptions::new(), &aggs, n).unwrap();

    // The reference: sum each part's rows in order, add the parts in order.
    let mut sums = vec![0.0f64; groups as usize];
    let mut seen = vec![false; groups as usize];
    for p in 0..parts {
        let mut part = vec![0.0f64; groups as usize];
        let mut hit = vec![false; groups as usize];
        for i in p * per_part..(p + 1) * per_part {
            let g = key(i) as usize;
            part[g] += value(i);
            hit[g] = true;
        }
        for g in 0..groups as usize {
            if hit[g] {
                sums[g] += part[g];
                seen[g] = true;
            }
        }
    }
    let expected: Vec<u64> = (0..groups as usize)
        .filter(|&g| seen[g])
        .map(|g| sums[g].to_bits())
        .collect();
    let got: Vec<u64> = merged
        .column("x_sum")
        .unwrap()
        .primitive::<Float64Type>()
        .unwrap()
        .values()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(got, expected);
    assert_eq!(merged.shape(), (groups as usize, 6));
}
