//! Characterization of the group-by, pinned before its internals change.
//!
//! These tests describe what `group_by` and its aggregations do today, in
//! the corners a rewrite could silently change: special key values, group
//! order, nulls and NaN in the aggregated column, the order in which values
//! are summed, empty inputs, and the parallel path. Missing keys (null, and
//! NaN in float columns) form a group ordered last with a null key only with
//! `GroupByOptions::dropna(false)` (pandas `dropna=False`); by default they
//! are dropped.

use super::unit_test::{sorted_rows, ts_dtype, ts_series};
use crate::test_util::{Lcg, keep, names, rows, vv};
use crate::{DataFrame, GroupByOptions, RusticFramesError, Series};
use std::collections::BTreeMap;

fn as_str(rows: &[[&str; 2]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

#[test]
fn test_float_keys_nan_is_the_na_group_last_and_zeros_merge() {
    let df = DataFrame::new(vec![
        Series::from(
            "k",
            vec![
                1.5,
                f64::NAN,
                -0.0,
                0.0,
                f64::NAN,
                f64::NEG_INFINITY,
                f64::INFINITY,
                1.5,
            ],
        ),
        Series::from("v", vec![1i32; 8]),
    ])
    .unwrap();
    let counts = df.group_by_with(&["k"], keep()).unwrap().size().unwrap();
    // The zero group shows its first row's key (-0.0); NaN is the missing
    // key: last, shown as null.
    assert_eq!(
        rows(&counts),
        as_str(&[
            ["-inf", "1"],
            ["-0", "2"],
            ["1.5", "2"],
            ["inf", "1"],
            ["null", "2"]
        ])
    );
}

#[test]
fn test_boolean_keys_false_before_true() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![true, false, true]),
        Series::from("v", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(rows(&sums), as_str(&[["false", "2"], ["true", "4"]]));
}

#[test]
fn test_string_keys_in_byte_order() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["b", "B", "a", "é", "z"]),
        Series::from("v", vec![1i32; 5]),
    ])
    .unwrap();
    let keys: Vec<String> = rows(&df.group_by("k").unwrap().size().unwrap())
        .into_iter()
        .map(|r| r[0].clone())
        .collect();
    assert_eq!(keys, ["B", "a", "b", "z", "é"]);
}

#[test]
fn test_null_values_in_the_aggregated_column() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "b", "b"]),
        Series::from("v", vec![Some(1i32), None, None, None]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    // size counts rows, whatever the other columns hold.
    assert_eq!(rows(&g.size().unwrap()), as_str(&[["a", "2"], ["b", "2"]]));
    // A group without valid values sums to 0 and has a NaN mean.
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        as_str(&[["a", "1"], ["b", "0"]])
    );
    assert_eq!(
        rows(&g.mean("v").unwrap()),
        as_str(&[["a", "1"], ["b", "NaN"]])
    );
}

// pandas' `skipna=True`: NaN values are skipped like nulls, so a group of
// only NaN sums to 0 and has a NaN mean, and the sum starts from +0.0 (a
// group of -0.0 values sums to 0.0, not -0.0).
#[test]
fn test_nan_values_are_skipped_in_sum_and_mean() {
    use arrow::array::Float64Array;
    // pandas: sum [1.0, 0.0, 0.0, 0.0], mean [1.0, nan, 0.0, 0.0]
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "b", "b", "c", "c", "d"]),
        Series::from(
            "v",
            vec![1.0f64, f64::NAN, f64::NAN, f64::NAN, -0.0, f64::NAN, -0.0],
        ),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let sums = g.sum("v").unwrap();
    let sums = sums.column("v_sum").unwrap();
    let sums: Vec<u64> = sums
        .downcast::<Float64Array>()
        .unwrap()
        .values()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(sums, [1.0f64, 0.0, 0.0, 0.0].map(f64::to_bits));
    let means = g.mean("v").unwrap();
    assert_eq!(
        rows(&means),
        as_str(&[["a", "1"], ["b", "NaN"], ["c", "0"], ["d", "0"]])
    );

    // Nulls and NaN together, and Float32.
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "a", "b", "b"]),
        Series::from(
            "v",
            vec![Some(1.5f32), None, Some(f32::NAN), None, Some(f32::NAN)],
        ),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        as_str(&[["a", "1.5"], ["b", "0"]])
    );
    assert_eq!(
        rows(&g.mean("v").unwrap()),
        as_str(&[["a", "1.5"], ["b", "NaN"]])
    );
}

// Arrow's behaviour, opt-in: with `skipna(false)` NaN propagates into the
// sum and mean of its group; nulls are still skipped.
#[test]
fn test_nan_values_propagate_into_sum_and_mean_without_skipna() {
    use crate::AggOptions;
    let arrow = AggOptions::new().skipna(false);
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "b", "b"]),
        Series::from("v", vec![Some(1.0f64), Some(f64::NAN), Some(2.0), None]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(
        rows(&g.sum_with("v", arrow).unwrap()),
        as_str(&[["a", "NaN"], ["b", "2"]])
    );
    assert_eq!(
        rows(&g.mean_with("v", arrow).unwrap()),
        as_str(&[["a", "NaN"], ["b", "2"]])
    );
    // Default options are pandas'; integers are unaffected by the option.
    assert_eq!(
        rows(&g.sum_with("v", AggOptions::default()).unwrap()),
        as_str(&[["a", "1"], ["b", "2"]])
    );
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "b"]),
        Series::from("v", vec![Some(1i32), None, Some(4)]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(
        rows(&g.sum_with("v", arrow).unwrap()),
        as_str(&[["a", "1"], ["b", "4"]])
    );
    assert_eq!(
        rows(&g.mean_with("v", arrow).unwrap()),
        as_str(&[["a", "1"], ["b", "4"]])
    );
}

// Skipping NaN gives, bit for bit, the sums and means of the same column
// with every NaN made null, and leaves a column without NaN untouched.
#[test]
fn test_group_sum_mean_skipna_match_nan_as_null_bitwise() {
    use crate::AggOptions;
    use arrow::array::Float64Array;
    let len = 200_003;
    let keys: Vec<i64> = (0..len).map(|i| ((i * 31) % 101) as i64).collect();
    let value = |i: usize| ((i * 7919) % 1000) as f64 / 3.0 - 150.0;
    let with_nan: Vec<Option<f64>> = (0..len)
        .map(|i| {
            if i % 7 == 3 {
                None
            } else if i % 101 == 0 || i % 997 == 5 {
                // Group 0 is only NaN and nulls.
                Some(f64::NAN)
            } else {
                Some(value(i))
            }
        })
        .collect();
    let as_null: Vec<Option<f64>> = with_nan.iter().map(|v| v.filter(|x| !x.is_nan())).collect();
    let frame = |v: Vec<Option<f64>>| {
        DataFrame::new(vec![Series::from("k", keys.clone()), Series::from("v", v)]).unwrap()
    };
    let bits = |df: DataFrame, col: &str| -> Vec<u64> {
        df.column(col)
            .unwrap()
            .downcast::<Float64Array>()
            .unwrap()
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let a = frame(with_nan).group_by("k").unwrap();
    let b = frame(as_null).group_by("k").unwrap();
    let a_sums = bits(a.sum("v").unwrap(), "v_sum");
    assert_eq!(a_sums, bits(b.sum("v").unwrap(), "v_sum"));
    assert_eq!(a_sums[0], 0.0f64.to_bits());
    let a_means = bits(a.mean("v").unwrap(), "v_mean");
    assert_eq!(a_means, bits(b.mean("v").unwrap(), "v_mean"));
    assert!(f64::from_bits(a_means[0]).is_nan());
    let arrow = AggOptions::new().skipna(false);
    assert_eq!(
        bits(b.sum("v").unwrap(), "v_sum"),
        bits(b.sum_with("v", arrow).unwrap(), "v_sum")
    );
    assert_eq!(
        bits(b.mean("v").unwrap(), "v_mean"),
        bits(b.mean_with("v", arrow).unwrap(), "v_mean")
    );
}

// Floating-point sums depend on order; each group adds its values in row
// order, one after the other.
#[test]
fn test_group_values_are_summed_in_row_order() {
    let sum_of = |values: Vec<f64>| {
        let df = DataFrame::new(vec![
            Series::from("k", vec![7i32; values.len()]),
            Series::from("v", values),
        ])
        .unwrap();
        rows(&df.group_by("k").unwrap().sum("v").unwrap())[0][1].clone()
    };
    assert_eq!(sum_of(vec![1e16, 1.0, -1e16]), "0");
    assert_eq!(sum_of(vec![1e16, -1e16, 1.0]), "1");
}

#[test]
fn test_empty_dataframe_has_no_groups() {
    let df = DataFrame::new(vec![
        Series::from("k", Vec::<i32>::new()),
        Series::from("v", Vec::<f64>::new()),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(g.size().unwrap().shape(), (0, 2));
    assert_eq!(g.sum("v").unwrap().shape(), (0, 2));
    assert_eq!(g.mean("v").unwrap().shape(), (0, 2));
    assert_eq!(g.min("v").unwrap().shape(), (0, 2));
}

// Callers rely on every aggregation listing the groups in the same order
// (e.g. to put several aggregations side by side).
#[test]
fn test_all_aggregations_list_groups_in_the_same_order() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![3i64, 1, 2, 1, 3, 3]),
        Series::from("v", vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let keys =
        |out: DataFrame| -> Vec<String> { rows(&out).into_iter().map(|r| r[0].clone()).collect() };
    let expected = ["1", "2", "3"];
    assert_eq!(keys(g.size().unwrap()), expected);
    assert_eq!(keys(g.sum("v").unwrap()), expected);
    assert_eq!(keys(g.mean("v").unwrap()), expected);
    assert_eq!(keys(g.min("v").unwrap()), expected);
    assert_eq!(keys(g.max("v").unwrap()), expected);
}

#[test]
fn test_key_column_keeps_its_date_format() {
    let df = DataFrame::new(vec![
        Series::from_date32("d", vec![19702, 19701, 19702]).with_date_format("DD/MM/YYYY"),
        Series::from("v", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let counts = df.group_by("d").unwrap().size().unwrap();
    assert_eq!(
        rows(&counts),
        as_str(&[["10/12/2023", "1"], ["11/12/2023", "2"]])
    );
}

// 3000 groups takes the parallel path (`rayon`, at least 1024 groups); the
// result must match a reference computed row by row, group by group.
#[test]
fn test_many_groups_match_a_row_by_row_reference() {
    let n = 60_000usize;
    let groups = 3_000i64;
    let key = |i: usize| (i as i64 * 7_919) % groups;
    let keys: Vec<Option<i64>> = (0..n).map(|i| (i % 11 != 0).then(|| key(i))).collect();
    let vals: Vec<Option<f64>> = (0..n)
        .map(|i| (i % 7 != 0).then(|| (i % 1_000) as f64 / 8.0 - 40.0))
        .collect();
    let df = DataFrame::new(vec![
        Series::from("k", keys.clone()),
        Series::from("v", vals.clone()),
    ])
    .unwrap();

    // (rows, sum in row order, valid count, min, max) per key; the missing
    // key (`true, 0`) is a group of its own, ordered after every value.
    type Stats = (usize, f64, usize, f64, f64);
    let mut reference: BTreeMap<(bool, i64), Stats> = BTreeMap::new();
    for (k, v) in keys.iter().zip(&vals) {
        let e = reference
            .entry(k.map_or((true, 0), |k| (false, k)))
            .or_insert((0, 0.0, 0, f64::INFINITY, f64::NEG_INFINITY));
        e.0 += 1;
        if let Some(v) = v {
            e.1 += v;
            e.2 += 1;
            e.3 = e.3.min(*v);
            e.4 = e.4.max(*v);
        }
    }

    let g = df.group_by_with(&["k"], keep()).unwrap();
    let (count, sum, mean) = (g.size().unwrap(), g.sum("v").unwrap(), g.mean("v").unwrap());
    let (min, max) = (g.min("v").unwrap(), g.max("v").unwrap());
    assert_eq!(count.shape().0, reference.len());
    for (i, (&(is_na, k), (c, s, valid, lo, hi))) in reference.iter().enumerate() {
        let k = if is_na {
            "null".to_string()
        } else {
            k.to_string()
        };
        assert_eq!(
            count.row(i).unwrap(),
            [k.clone(), c.to_string()],
            "count {k}"
        );
        assert_eq!(sum.row(i).unwrap()[1], s.to_string(), "sum {k}");
        assert_eq!(
            mean.row(i).unwrap()[1],
            (s / *valid as f64).to_string(),
            "mean {k}"
        );
        assert_eq!(min.row(i).unwrap()[1], lo.to_string(), "min {k}");
        assert_eq!(max.row(i).unwrap()[1], hi.to_string(), "max {k}");
    }
}

// ---------------------------------------------------------------------------
// Multi-column grouping. Expected values come from pandas
// (`df.groupby([...]).sum()/size()/mean()/min()/max()`).
// ---------------------------------------------------------------------------

fn rows_of(df: &DataFrame) -> Vec<Vec<String>> {
    rows(df)
}

#[test]
fn test_two_int_keys() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 1, 2, 1]),
        Series::from("b", vec![10i64, 10, 20, 10, 10]),
        Series::from("v", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap();
    let g = df.group_by_columns(&["a", "b"]).unwrap();
    let sum = g.sum("v").unwrap();
    assert_eq!(names(&sum), ["a", "b", "v_sum"]);
    assert_eq!(
        rows_of(&sum),
        vv(&[&["1", "10", "6"], &["1", "20", "3"], &["2", "10", "6"]])
    );
    assert_eq!(
        rows_of(&g.size().unwrap()),
        vv(&[&["1", "10", "2"], &["1", "20", "1"], &["2", "10", "2"]])
    );
    assert_eq!(
        rows_of(&g.min("v").unwrap()),
        vv(&[&["1", "10", "1"], &["1", "20", "3"], &["2", "10", "2"]])
    );
    assert_eq!(
        rows_of(&g.max("v").unwrap()),
        vv(&[&["1", "10", "5"], &["1", "20", "3"], &["2", "10", "4"]])
    );
    // The key columns keep their own dtypes.
    assert_eq!(
        sum.column("a").unwrap().dtype(),
        df.column("a").unwrap().dtype()
    );
    assert_eq!(
        sum.column("b").unwrap().dtype(),
        df.column("b").unwrap().dtype()
    );
}

#[test]
fn test_int_and_string_keys() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![2i32, 1, 2, 1]),
        Series::from("s", vec!["y", "x", "x", "x"]),
        Series::from("v", vec![1.0f64, 2.0, 3.0, 4.0]),
    ])
    .unwrap();
    let g = df.group_by_columns(&["a", "s"]).unwrap();
    assert_eq!(
        rows_of(&g.mean("v").unwrap()),
        vv(&[&["1", "x", "3"], &["2", "x", "3"], &["2", "y", "1"]])
    );
    // Key order follows the given column order.
    let g = df.group_by_columns(&["s", "a"]).unwrap();
    assert_eq!(
        rows_of(&g.size().unwrap()),
        vv(&[&["x", "1", "2"], &["x", "2", "1"], &["y", "2", "1"]])
    );
}

#[test]
fn test_groups_are_in_lexicographic_key_order() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![2i32, -1, 2, -1, 0]),
        Series::from("b", vec![1i32, 2, 2, 1, 5]),
        Series::from("v", vec![1i32; 5]),
    ])
    .unwrap();
    let counts = df.group_by_columns(&["a", "b"]).unwrap().size().unwrap();
    assert_eq!(
        rows_of(&counts),
        vv(&[
            &["-1", "1", "1"],
            &["-1", "2", "1"],
            &["0", "5", "1"],
            &["2", "1", "1"],
            &["2", "2", "1"]
        ])
    );
}

fn null_keys_frame() -> DataFrame {
    DataFrame::new(vec![
        Series::from("a", vec![Some(1i32), None, Some(1), Some(2), None]),
        Series::from("b", vec![Some("x"), Some("x"), None, Some("x"), None]),
        Series::from("v", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap()
}

// Pandas `dropna=False`: NA is a value of its column, ordered last, and the
// key columns show null for it.
#[test]
fn test_null_keys_form_groups_ordered_last_without_dropna() {
    let df = null_keys_frame();
    let g = df.group_by_with(&["a", "b"], keep()).unwrap();
    assert_eq!(
        rows_of(&g.sum("v").unwrap()),
        vv(&[
            &["1", "x", "1"],
            &["1", "null", "3"],
            &["2", "x", "4"],
            &["null", "x", "2"],
            &["null", "null", "5"]
        ])
    );
    assert_eq!(
        rows_of(&g.size().unwrap()),
        vv(&[
            &["1", "x", "1"],
            &["1", "null", "1"],
            &["2", "x", "1"],
            &["null", "x", "1"],
            &["null", "null", "1"]
        ])
    );
    // `dropna` is the default: without the option the null rows are out.
    let default = df.group_by_columns(&["a", "b"]).unwrap();
    assert_ne!(
        rows_of(&default.sum("v").unwrap()),
        rows_of(&g.sum("v").unwrap())
    );
    assert!(GroupByOptions::default().dropna);
}

// Pandas default `dropna=True`: a null in any key column drops the row.
#[test]
fn test_dropna_drops_rows_with_a_null_in_any_key() {
    let df = null_keys_frame();
    let g = df
        .group_by_with(
            &["a", "b"],
            GroupByOptions {
                dropna: true,
                ..GroupByOptions::default()
            },
        )
        .unwrap();
    assert_eq!(
        rows_of(&g.sum("v").unwrap()),
        vv(&[&["1", "x", "1"], &["2", "x", "4"]])
    );
    assert_eq!(
        rows_of(&g.size().unwrap()),
        vv(&[&["1", "x", "1"], &["2", "x", "1"]])
    );
}

#[test]
fn test_single_key_na_group_for_every_key_dtype() {
    use arrow::array::{Date32Array, TimestampSecondArray};
    use std::sync::Arc;
    let keys: Vec<Series> = vec![
        Series::from("k", vec![Some(2i32), None, Some(1), None]),
        Series::from("k", vec![Some(2i64), None, Some(1), None]),
        Series::from("k", vec![Some(2.5f32), None, Some(1.5), Some(f32::NAN)]),
        Series::from("k", vec![Some(2.5f64), Some(f64::NAN), Some(1.5), None]),
        Series::from("k", vec![Some("b"), None, Some("a"), None]),
        Series::from("k", vec![Some(true), None, Some(false), None]),
        Series::new(
            "k",
            Arc::new(Date32Array::from(vec![
                Some(20_000),
                None,
                Some(19_000),
                None,
            ])),
        ),
        Series::new(
            "k",
            Arc::new(TimestampSecondArray::from(vec![
                Some(20),
                None,
                Some(10),
                None,
            ])),
        ),
    ];
    for key in keys {
        let dtype = format!("{:?}", key.dtype());
        let df = DataFrame::new(vec![key, Series::from("v", vec![1i32, 2, 3, 4])]).unwrap();
        let counts = df.group_by_with(&["k"], keep()).unwrap().size().unwrap();
        assert_eq!(counts.shape(), (3, 2), "{dtype}");
        // Value order, then the NA group (rows 1 and 3), keyed by null.
        assert_eq!(counts.row(2).unwrap(), ["null", "2"], "{dtype}");
        assert_eq!(counts.row(0).unwrap()[1], "1", "{dtype}");
        assert_eq!(counts.row(1).unwrap()[1], "1", "{dtype}");
        assert_eq!(
            counts.column("k").unwrap().dtype(),
            df.column("k").unwrap().dtype()
        );
        assert_eq!(
            counts.column("k").unwrap().data().null_count(),
            1,
            "{dtype}"
        );
        // dropna drops the NA rows.
        let kept = df
            .group_by_with(
                &["k"],
                GroupByOptions {
                    dropna: true,
                    ..GroupByOptions::default()
                },
            )
            .unwrap()
            .size()
            .unwrap();
        assert_eq!(kept.shape(), (2, 2), "{dtype}");
        assert_eq!(kept.column("k").unwrap().data().null_count(), 0, "{dtype}");
    }
}

#[test]
fn test_na_group_aggregates_like_any_other_group() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), None, Some(1), None]),
        Series::from("v", vec![1.0f64, 2.0, 3.0, 4.0]),
    ])
    .unwrap();
    let g = df.group_by_with(&["k"], keep()).unwrap();
    assert_eq!(
        rows_of(&g.sum("v").unwrap()),
        vv(&[&["1", "4"], &["null", "6"]])
    );
    assert_eq!(
        rows_of(&g.mean("v").unwrap()),
        vv(&[&["1", "2"], &["null", "3"]])
    );
    assert_eq!(
        rows_of(&g.min("v").unwrap()),
        vv(&[&["1", "1"], &["null", "2"]])
    );
    assert_eq!(
        rows_of(&g.max("v").unwrap()),
        vv(&[&["1", "3"], &["null", "4"]])
    );
}

// In a float key column null and NaN are one missing value (one group), even
// when the NaN row comes first; the group's key is null, not NaN.
#[test]
fn test_float_null_and_nan_share_one_na_group_keyed_by_null() {
    let df = DataFrame::new(vec![
        Series::from(
            "a",
            vec![Some(f64::NAN), None, Some(1.0), Some(f64::NAN), None],
        ),
        Series::from("b", vec![Some(1i32), Some(1), Some(1), Some(2), Some(2)]),
        Series::from("v", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap();
    let one = df.group_by_with(&["a"], keep()).unwrap().size().unwrap();
    assert_eq!(rows_of(&one), vv(&[&["1", "1"], &["null", "4"]]));
    let two = df
        .group_by_with(&["a", "b"], keep())
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(
        rows_of(&two),
        vv(&[&["1", "1", "3"], &["null", "1", "3"], &["null", "2", "9"]])
    );
    let dropped = df
        .group_by_with(
            &["a", "b"],
            GroupByOptions {
                dropna: true,
                ..GroupByOptions::default()
            },
        )
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(rows_of(&dropped), vv(&[&["1", "1", "3"]]));
}

#[test]
fn test_nan_key_is_missing_and_sorts_last() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![f64::NAN, 1.0, f64::NAN, f64::NAN]),
        Series::from("b", vec![1i32, 1, 1, 2]),
        Series::from("v", vec![1i32, 2, 3, 4]),
    ])
    .unwrap();
    let sum = df
        .group_by_with(&["a", "b"], keep())
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(
        rows_of(&sum),
        vv(&[&["1", "1", "2"], &["null", "1", "4"], &["null", "2", "4"]])
    );
}

#[test]
fn test_key_column_named_like_the_aggregate() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2]),
        Series::from("v_sum", vec![1i32, 1, 1]),
        Series::from("size", vec![5i32, 5, 5]),
        Series::from("v", vec![1i32, 2, 3]),
    ])
    .unwrap();
    // The aggregate column avoids every key column name, not just the first.
    let sum = df
        .group_by_columns(&["k", "v_sum"])
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(names(&sum), ["k", "v_sum", "v_sum_agg"]);
    assert_eq!(rows_of(&sum), vv(&[&["1", "1", "3"], &["2", "1", "3"]]));
    let count = df.group_by_columns(&["k", "size"]).unwrap().size().unwrap();
    assert_eq!(names(&count), ["k", "size", "size_agg"]);
}

#[test]
fn test_three_keys() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![true, false, true, true, false]),
        Series::from("b", vec!["p", "p", "q", "p", "p"]),
        Series::from("c", vec![1i64, 1, 1, 1, 2]),
        Series::from("v", vec![1.0f64, 2.0, 3.0, 4.0, 5.0]),
    ])
    .unwrap();
    let g = df.group_by_columns(&["a", "b", "c"]).unwrap();
    assert_eq!(
        rows_of(&g.sum("v").unwrap()),
        vv(&[
            &["false", "p", "1", "2"],
            &["false", "p", "2", "5"],
            &["true", "p", "1", "5"],
            &["true", "q", "1", "3"]
        ])
    );
}

#[test]
fn test_empty_frame_with_several_keys() {
    let df = DataFrame::new(vec![
        Series::from("a", Vec::<i32>::new()),
        Series::from("b", Vec::<&str>::new()),
        Series::from("v", Vec::<f64>::new()),
    ])
    .unwrap();
    let g = df.group_by_columns(&["a", "b"]).unwrap();
    assert_eq!(g.size().unwrap().shape(), (0, 3));
    assert_eq!(g.sum("v").unwrap().shape(), (0, 3));
    assert_eq!(g.max("v").unwrap().shape(), (0, 3));
}

#[test]
fn test_single_column_matches_group_by() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![Some(3i64), None, Some(1), Some(3), Some(2)]),
        Series::from(
            "v",
            vec![Some(1.5f64), Some(2.0), None, Some(4.0), Some(f64::NAN)],
        ),
    ])
    .unwrap();
    let one = df.group_by("k").unwrap();
    let many = df.group_by_columns(&["k"]).unwrap();
    assert_eq!(
        rows_of(&one.size().unwrap()),
        rows_of(&many.size().unwrap())
    );
    assert_eq!(
        rows_of(&one.sum("v").unwrap()),
        rows_of(&many.sum("v").unwrap())
    );
    assert_eq!(
        rows_of(&one.mean("v").unwrap()),
        rows_of(&many.mean("v").unwrap())
    );
    assert_eq!(
        rows_of(&one.min("v").unwrap()),
        rows_of(&many.min("v").unwrap())
    );
    assert_eq!(
        rows_of(&one.max("v").unwrap()),
        rows_of(&many.max("v").unwrap())
    );
}

#[test]
fn test_invalid_column_lists() {
    use crate::RusticFramesError;
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        Series::from("b", vec![1i32, 2]),
    ])
    .unwrap();
    assert!(matches!(
        df.group_by_columns(&[]),
        Err(RusticFramesError::OperationNotSupported(_))
    ));
    assert!(matches!(
        df.group_by_columns(&["a", "missing"]),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
    assert!(df.group_by_columns(&["a", "b", "a"]).is_err());
}

#[test]
fn test_two_keys_with_a_copied_column_match_the_single_key_group_by() {
    let keys: Vec<Option<i64>> = (0..500usize)
        .map(|i| (i % 13 != 0).then(|| (i * 37 % 41) as i64))
        .collect();
    let vals: Vec<Option<f64>> = (0..500usize)
        .map(|i| (i % 5 != 0).then(|| i as f64 / 4.0 - 20.0))
        .collect();
    let df = DataFrame::new(vec![
        Series::from("k", keys.clone()),
        Series::from("k_copy", keys),
        Series::from("v", vals),
    ])
    .unwrap();

    let single = df.group_by("k").unwrap();
    let both = df.group_by_columns(&["k", "k_copy"]).unwrap();
    let pairs = [
        (single.size().unwrap(), both.size().unwrap()),
        (single.sum("v").unwrap(), both.sum("v").unwrap()),
        (single.mean("v").unwrap(), both.mean("v").unwrap()),
        (single.min("v").unwrap(), both.min("v").unwrap()),
        (single.max("v").unwrap(), both.max("v").unwrap()),
    ];
    for (s, b) in pairs {
        assert_eq!(s.shape().0, b.shape().0);
        assert!(s.shape().0 > 1);
        for (i, (sr, br)) in rows(&s).iter().zip(rows(&b)).enumerate() {
            assert_eq!(sr[0], br[0], "key {i}");
            assert_eq!(br[0], br[1], "copied key {i}");
            assert_eq!(sr.last(), br.last(), "aggregate {i}");
        }
    }
}

// ---------------------------------------------------------------------------
// `dropna` x `nan_is_null`, in all four combinations. With `nan_is_null:
// false` NaN is a value (after every number, before the null group) and
// `dropna` drops only null keys.
// ---------------------------------------------------------------------------

fn opts(dropna: bool, nan_is_null: bool) -> GroupByOptions {
    GroupByOptions {
        dropna,
        nan_is_null,
    }
}

// ((dropna, nan_is_null), expected rows).
type Case = ((bool, bool), Vec<Vec<String>>);

fn nan_frame() -> DataFrame {
    DataFrame::new(vec![
        Series::from(
            "k",
            vec![
                Some(1.0f64),
                Some(f64::NAN),
                None,
                Some(2.0),
                Some(f64::NAN),
                None,
            ],
        ),
        Series::from("b", vec![1i32, 1, 1, 1, 2, 2]),
        Series::from("v", vec![1i32, 2, 3, 4, 5, 6]),
    ])
    .unwrap()
}

#[test]
fn test_default_group_by_options() {
    let o = GroupByOptions::default();
    assert!(o.dropna);
    assert!(o.nan_is_null);
}

#[test]
fn test_single_float_key_in_every_option_combination() {
    let df = nan_frame();
    let cases: [Case; 4] = [
        // NaN is null: one NA group last, keyed by null.
        (
            (false, true),
            vv(&[&["1", "1"], &["2", "4"], &["null", "16"]]),
        ),
        // NaN is a value: its own group, then the null group.
        (
            (false, false),
            vv(&[&["1", "1"], &["2", "4"], &["NaN", "7"], &["null", "9"]]),
        ),
        // Drop every missing key.
        ((true, true), vv(&[&["1", "1"], &["2", "4"]])),
        // Drop only null keys; NaN stays a value.
        (
            (true, false),
            vv(&[&["1", "1"], &["2", "4"], &["NaN", "7"]]),
        ),
    ];
    for ((dropna, nan_is_null), want) in cases {
        let g = df.group_by_with(&["k"], opts(dropna, nan_is_null)).unwrap();
        assert_eq!(
            rows_of(&g.sum("v").unwrap()),
            want,
            "dropna={dropna} nan_is_null={nan_is_null}"
        );
        let counts = g.size().unwrap();
        assert_eq!(counts.shape().0, want.len());
    }
}

#[test]
fn test_composite_float_key_in_every_option_combination() {
    let df = nan_frame();
    let cases: [Case; 4] = [
        (
            (false, true),
            vv(&[
                &["1", "1", "1"],
                &["2", "1", "4"],
                &["null", "1", "5"],
                &["null", "2", "11"],
            ]),
        ),
        (
            (false, false),
            vv(&[
                &["1", "1", "1"],
                &["2", "1", "4"],
                &["NaN", "1", "2"],
                &["NaN", "2", "5"],
                &["null", "1", "3"],
                &["null", "2", "6"],
            ]),
        ),
        ((true, true), vv(&[&["1", "1", "1"], &["2", "1", "4"]])),
        (
            (true, false),
            vv(&[
                &["1", "1", "1"],
                &["2", "1", "4"],
                &["NaN", "1", "2"],
                &["NaN", "2", "5"],
            ]),
        ),
    ];
    for ((dropna, nan_is_null), want) in cases {
        let g = df
            .group_by_with(&["k", "b"], opts(dropna, nan_is_null))
            .unwrap();
        assert_eq!(
            rows_of(&g.sum("v").unwrap()),
            want,
            "dropna={dropna} nan_is_null={nan_is_null}"
        );
    }
}

// NaN-ness is decided per key column, and the key of the null group is null
// whichever row came first.
#[test]
fn test_two_float_key_columns_with_nan_and_null() {
    let df = DataFrame::new(vec![
        Series::from(
            "a",
            vec![Some(f64::NAN), Some(f64::NAN), Some(1.0), Some(1.0)],
        ),
        Series::from(
            "b",
            vec![Some(1.0f32), Some(f32::NAN), Some(f32::NAN), None],
        ),
        Series::from("v", vec![1i32, 2, 3, 4]),
    ])
    .unwrap();
    let nan_value = df
        .group_by_with(&["a", "b"], opts(false, false))
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(
        rows_of(&nan_value),
        vv(&[
            &["1", "NaN", "3"],
            &["1", "null", "4"],
            &["NaN", "1", "1"],
            &["NaN", "NaN", "2"]
        ])
    );
    let nan_null = df
        .group_by_with(&["a", "b"], opts(false, true))
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(
        rows_of(&nan_null),
        vv(&[
            &["1", "null", "7"],
            &["null", "1", "1"],
            &["null", "null", "2"]
        ])
    );
    // Only null drops with nan_is_null = false: rows 0..=2 stay.
    let dropped = df
        .group_by_with(&["a", "b"], opts(true, false))
        .unwrap()
        .sum("v")
        .unwrap();
    assert_eq!(
        rows_of(&dropped),
        vv(&[&["1", "NaN", "3"], &["NaN", "1", "1"], &["NaN", "NaN", "2"]])
    );
}

#[test]
fn test_nan_is_null_false_leaves_other_key_dtypes_alone() {
    let df = DataFrame::new(vec![
        Series::from("i", vec![Some(2i64), None, Some(1), None]),
        Series::from("s", vec![Some("b"), None, Some("a"), None]),
        Series::from("v", vec![1i32, 2, 3, 4]),
    ])
    .unwrap();
    for key in ["i", "s"] {
        let a = df.group_by_with(&[key], opts(false, false)).unwrap();
        let b = df.group_by_with(&[key], opts(false, true)).unwrap();
        assert_eq!(rows_of(&a.size().unwrap()), rows_of(&b.size().unwrap()));
        assert_eq!(rows_of(&a.size().unwrap()).len(), 3, "{key}");
        let kept = df.group_by_with(&[key], opts(true, false)).unwrap();
        assert_eq!(rows_of(&kept.size().unwrap()).len(), 2, "{key}");
    }
}

// group-by sum and mean on every integer width: the sum is an exact `Int64`
// column (signed input) or `UInt64` column (unsigned input) and errors when a
// group total does not fit; the mean stays `Float64`.
macro_rules! int_groupby_sum_mean_tests {
    ($($name:ident: $ty:ty => $wide:ty, $arr:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            use crate::RusticFramesError;
            use arrow::array::Float64Array;
            use arrow::datatypes::DataType;
            let wide_type = if <$ty>::MIN == 0 { DataType::UInt64 } else { DataType::Int64 };
            // The value of the exact sum column per key.
            let sums_by_key = |df: &DataFrame, col: &str| -> BTreeMap<String, $wide> {
                assert_eq!(df.column(col).unwrap().dtype(), &wide_type);
                let vals = df.column(col).unwrap().downcast::<$arr>().unwrap();
                (0..df.shape().0)
                    .map(|i| (df.row(i).unwrap()[0].clone(), vals.value(i)))
                    .collect()
            };
            // The value of a Float64 mean column per key.
            let means_by_key = |df: &DataFrame, col: &str| -> BTreeMap<String, f64> {
                assert_eq!(df.column(col).unwrap().dtype(), &DataType::Float64);
                let vals = df.column(col).unwrap().downcast::<Float64Array>().unwrap();
                (0..df.shape().0)
                    .map(|i| (df.row(i).unwrap()[0].clone(), vals.value(i)))
                    .collect()
            };
            // pandas: groupby("k").v.sum() -> a 4, b 2, c 0 (all null);
            // .mean() -> a 2, b 2, c NaN.
            let df = DataFrame::new(vec![
                Series::from("k", vec!["a", "b", "a", "b", "c"]),
                Series::from("v", vec![Some(1 as $ty), Some(2), Some(3), None, None]),
            ])
            .unwrap();
            let g = df.group_by("k").unwrap();
            let sums = sums_by_key(&g.sum("v").unwrap(), "v_sum");
            assert_eq!(sums, BTreeMap::from([
                ("a".to_string(), 4), ("b".to_string(), 2), ("c".to_string(), 0),
            ]));
            let means = means_by_key(&g.mean("v").unwrap(), "v_mean");
            assert_eq!((means["a"], means["b"]), (2.0, 2.0));
            assert!(means["c"].is_nan());

            // The type's extremes are summed exactly; a group whose total
            // does not fit the result type is an error (pandas wraps).
            let extremes = |values: Vec<$ty>| {
                let keys = vec![1i32; values.len()];
                let exact: i128 = values.iter().map(|&v| v as i128).sum();
                let df = DataFrame::new(vec![
                    Series::from("k", keys),
                    Series::from("v", values),
                ])
                .unwrap();
                let got = df.group_by("k").unwrap().sum("v");
                match <$wide>::try_from(exact) {
                    Ok(want) => {
                        assert_eq!(sums_by_key(&got.unwrap(), "v_sum")["1"], want);
                    }
                    Err(_) => assert!(
                        matches!(got, Err(RusticFramesError::ArithmeticOverflow(_))),
                        "{got:?}"
                    ),
                }
            };
            extremes(vec![<$ty>::MAX, 1]);
            extremes(vec![<$ty>::MIN, <$ty>::MIN]);
            extremes(vec![<$ty>::MAX, <$ty>::MAX, <$ty>::MIN, 1]);
            extremes(vec![<$ty>::MAX, 1, <$ty>::MIN, <$ty>::MIN, <$ty>::MIN, 1]);

            // Long enough for the parallel path.
            let n = 20_000usize;
            let df = DataFrame::new(vec![
                Series::from("k", (0..n).map(|i| (i % 2000) as i64).collect::<Vec<_>>()),
                Series::from("v", (0..n).map(|i| (i % 100) as $ty).collect::<Vec<_>>()),
            ])
            .unwrap();
            let sums = sums_by_key(&df.group_by("k").unwrap().sum("v").unwrap(), "v_sum");
            for k in 0..2000usize {
                let expected: usize = (0..n).filter(|i| i % 2000 == k).map(|i| i % 100).sum();
                assert_eq!(sums[&k.to_string()], expected as $wide, "group {k}");
            }
        }
    )*};
}

int_groupby_sum_mean_tests!(
    test_groupby_sum_mean_int8: i8 => i64, arrow::array::Int64Array,
    test_groupby_sum_mean_int16: i16 => i64, arrow::array::Int64Array,
    test_groupby_sum_mean_int32: i32 => i64, arrow::array::Int64Array,
    test_groupby_sum_mean_int64: i64 => i64, arrow::array::Int64Array,
    test_groupby_sum_mean_uint8: u8 => u64, arrow::array::UInt64Array,
    test_groupby_sum_mean_uint16: u16 => u64, arrow::array::UInt64Array,
    test_groupby_sum_mean_uint32: u32 => u64, arrow::array::UInt64Array,
    test_groupby_sum_mean_uint64: u64 => u64, arrow::array::UInt64Array,
);

#[test]
fn test_groupby_int_sum_is_exact_above_2_pow_53() {
    use arrow::array::Int64Array;
    // pandas: groupby("k").v.sum() on int64 [2**53, 1, 1] -> 2**53 + 1, 1
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2]),
        Series::from("v", vec![1i64 << 53, 1, 1]),
    ])
    .unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    let vals = sums.column("v_sum").unwrap();
    let vals = vals.downcast::<Int64Array>().unwrap();
    assert_eq!((vals.value(0), vals.value(1)), ((1 << 53) + 1, 1));
}

#[test]
fn test_groupby_int_sum_depends_on_the_total_not_the_row_order() {
    use arrow::array::{Int64Array, UInt64Array};
    // The running total leaves the i64 range, the final total does not.
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32; 4]),
        Series::from("v", vec![i64::MAX, 1, -1, -10]),
    ])
    .unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    let vals = sums.column("v_sum").unwrap();
    assert_eq!(
        vals.downcast::<Int64Array>().unwrap().value(0),
        i64::MAX - 10
    );
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32; 3]),
        Series::from("v", vec![u64::MAX, 5, 0]),
    ])
    .unwrap();
    assert!(df.group_by("k").unwrap().sum("v").is_err());
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32; 3]),
        Series::from("v", vec![u64::MAX - 5, 5, 0]),
    ])
    .unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    let vals = sums.column("v_sum").unwrap();
    assert_eq!(vals.downcast::<UInt64Array>().unwrap().value(0), u64::MAX);
}

#[test]
fn test_groupby_int_sum_overflow_is_an_error_not_a_wrap() {
    use crate::RusticFramesError;
    // pandas wraps these totals; Series arithmetic errors, and so does this.
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2]),
        Series::from("v", vec![i64::MAX, 1, 5]),
    ])
    .unwrap();
    let err = df.group_by("k").unwrap().sum("v").unwrap_err();
    assert!(matches!(err, RusticFramesError::ArithmeticOverflow(_)));
    // The mean of the same column is still fine.
    assert_eq!(df.group_by("k").unwrap().mean("v").unwrap().shape(), (2, 2));
}

#[test]
fn test_groupby_float_sums_keep_their_float_type() {
    use arrow::array::{Float32Array, Float64Array};
    // pandas: float32 groupby sums stay float32 ([2**24, 1, 1] -> 16777218).
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "a", "b", "c"]),
        Series::from(
            "v",
            vec![Some(16_777_216.0f32), Some(1.0), Some(1.0), Some(0.5), None],
        ),
    ])
    .unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    let vals = sums.column("v_sum").unwrap();
    let vals = vals.downcast::<Float32Array>().unwrap();
    assert_eq!(
        (vals.value(0), vals.value(1), vals.value(2)),
        (16_777_218.0, 0.5, 0.0)
    );

    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "b"]),
        Series::from("v", vec![1.5f64, f64::NAN, 2.0]),
    ])
    .unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    let vals = sums.column("v_sum").unwrap();
    let vals = vals.downcast::<Float64Array>().unwrap();
    // NaN is skipped, as in pandas.
    assert_eq!(vals.value(0), 1.5);
    assert_eq!(vals.value(1), 2.0);

    // The mean stays Float64 for a Float32 column.
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a"]),
        Series::from("v", vec![1.0f32, 2.0]),
    ])
    .unwrap();
    let means = df.group_by("k").unwrap().mean("v").unwrap();
    assert_eq!(
        means.column("v_mean").unwrap().dtype(),
        &arrow::datatypes::DataType::Float64
    );
}

// Groups of integer and temporal keys whose values are dense (a range of
// at most twice the row count) or just too sparse for that, in every
// order, with nulls, against a reference: groups in ascending key order,
// the null group last unless `dropna`, each group's count, exact sum and
// first row, and the key shown as in that first row.

// A key column of `dtype` holding `base + offset` for each offset (`None`
// is null).
fn dense_key_column(dtype: &str, offsets: &[Option<u64>]) -> Series {
    let at = |base: i128| -> Vec<Option<i128>> {
        offsets
            .iter()
            .map(|o| o.map(|o| base + o as i128))
            .collect()
    };
    match dtype {
        "Int8" => Series::from(
            "k",
            at(-100)
                .into_iter()
                .map(|v| v.map(|v| v as i8))
                .collect::<Vec<_>>(),
        ),
        "UInt8" => Series::from(
            "k",
            at(0)
                .into_iter()
                .map(|v| v.map(|v| v as u8))
                .collect::<Vec<_>>(),
        ),
        "Int32" => Series::from(
            "k",
            at(-5_000)
                .into_iter()
                .map(|v| v.map(|v| v as i32))
                .collect::<Vec<_>>(),
        ),
        "Int64" => Series::from(
            "k",
            at(-(1 << 40))
                .into_iter()
                .map(|v| v.map(|v| v as i64))
                .collect::<Vec<_>>(),
        ),
        "UInt64" => Series::from(
            "k",
            at(u64::MAX as i128 - 300_000)
                .into_iter()
                .map(|v| v.map(|v| v as u64))
                .collect::<Vec<_>>(),
        ),
        "Date32" => {
            let days: Vec<Option<i32>> = at(18_000)
                .into_iter()
                .map(|v| v.map(|v| v as i32))
                .collect();
            Series::new(
                "k",
                std::sync::Arc::new(arrow::array::Date32Array::from(days)),
            )
        }
        other => unreachable!("{other}"),
    }
}

#[test]
fn test_dense_and_sparse_integer_keys_match_a_reference() {
    let mut rng = Lcg(3);
    let cases: [(&str, usize, u64); 9] = [
        ("Int8", 200, 120),
        ("UInt8", 200, 255),
        ("Int32", 1_000, 2_000), // range == 2 * rows
        ("Int32", 1_000, 2_001), // just above
        ("Int64", 5_000, 3_000),
        ("Int64", 5_000, 50_000), // sparse
        ("UInt64", 3_000, 6_000),
        ("Date32", 2_000, 900),
        ("Int64", 70_000, 100_000),
    ];
    for (dtype, n, range) in cases {
        for null_pct in [0u64, 10] {
            // Sorted runs or random order; the extremes of the range always appear.
            for sorted in [false, true] {
                let mut offsets: Vec<Option<u64>> = (0..n)
                    .map(|_| (rng.below(100) >= null_pct).then(|| rng.below(range)))
                    .collect();
                offsets[n / 2] = Some(0);
                offsets[n / 3] = Some(range - 1);
                if sorted {
                    offsets.sort();
                }
                let df = DataFrame::new(vec![
                    dense_key_column(dtype, &offsets),
                    Series::from(
                        "v",
                        (0..n as i64).map(|i| i * 7 - 1_000).collect::<Vec<_>>(),
                    ),
                    Series::from("row", (0..n as i64).collect::<Vec<_>>()),
                ])
                .unwrap();
                for dropna in [false, true] {
                    // Expected: (count, sum, first row) per offset, then nulls.
                    let mut groups: BTreeMap<u64, (i64, i64, usize)> = BTreeMap::new();
                    let mut nulls: Option<(i64, i64, usize)> = None;
                    for (row, o) in offsets.iter().enumerate() {
                        let v = row as i64 * 7 - 1_000;
                        let g = match o {
                            Some(o) => groups.entry(*o).or_insert((0, 0, row)),
                            None => nulls.get_or_insert((0, 0, row)),
                        };
                        g.0 += 1;
                        g.1 += v;
                    }
                    let nulls = if dropna { None } else { nulls };
                    let want: Vec<Vec<String>> = groups
                        .values()
                        .chain(nulls.as_ref())
                        .map(|&(count, sum, first)| {
                            vec![
                                df.row(first).unwrap()[0].clone(),
                                count.to_string(),
                                sum.to_string(),
                                first.to_string(),
                            ]
                        })
                        .collect();
                    let got = df
                        .group_by_with(&["k"], GroupByOptions::new().dropna(dropna))
                        .unwrap()
                        .agg(&[
                            crate::AggExpr::size(),
                            crate::AggExpr::sum("v"),
                            crate::AggExpr::min("row"),
                        ])
                        .unwrap();
                    assert_eq!(
                        rows(&got),
                        want,
                        "{dtype} n={n} range={range} nulls={null_pct}% sorted={sorted} dropna={dropna}"
                    );
                }
            }
        }
    }
}

// (offset, tag) of a row; `None` is null.
type PairKey<'a> = (Option<u64>, Option<&'a str>);

#[test]
fn test_dense_integer_key_with_a_second_key() {
    let mut rng = Lcg(5);
    let n = 3_000;
    let offsets: Vec<Option<u64>> = (0..n)
        .map(|_| (rng.below(20) > 0).then(|| rng.below(500)))
        .collect();
    let tags: Vec<Option<&str>> = (0..n)
        .map(|_| ["x", "y", "z"].get(rng.below(4) as usize).copied())
        .collect();
    let df = DataFrame::new(vec![
        dense_key_column("Int32", &offsets),
        Series::from("t", tags.clone()),
        Series::from("row", (0..n as i64).collect::<Vec<_>>()),
    ])
    .unwrap();
    // (offset or null last, tag or null last) -> (count, first row)
    let mut want: BTreeMap<PairKey, (usize, usize)> = BTreeMap::new();
    let last = |o: Option<u64>| o.map_or((1, 0), |o| (0, o));
    for row in 0..n {
        let e = want.entry((offsets[row], tags[row])).or_insert((0, row));
        e.0 += 1;
    }
    let mut want: Vec<_> = want.into_iter().collect();
    want.sort_by_key(|((o, t), _)| (last(*o), t.is_none(), *t));
    let want: Vec<Vec<String>> = want
        .into_iter()
        .map(|(_, (count, first))| {
            let r = df.row(first).unwrap();
            vec![
                r[0].clone(),
                r[1].clone(),
                count.to_string(),
                first.to_string(),
            ]
        })
        .collect();
    let got = df
        .group_by_with(&["k", "t"], keep())
        .unwrap()
        .agg(&[crate::AggExpr::size(), crate::AggExpr::min("row")])
        .unwrap();
    assert_eq!(rows(&got), want);
}

// Groups of `key` (whose valid values are `values`, `None` for null)
// against the same reference: ascending keys, the null group last unless
// `dropna`, each group's count and first row.
fn assert_int_groups(key: Series, values: &[Option<i128>], label: &str) {
    let n = values.len();
    let df = DataFrame::new(vec![
        key,
        Series::from("row", (0..n as i64).collect::<Vec<_>>()),
    ])
    .unwrap();
    for dropna in [false, true] {
        let mut groups: BTreeMap<i128, (usize, usize)> = BTreeMap::new();
        let mut nulls: Option<(usize, usize)> = None;
        for (row, v) in values.iter().enumerate() {
            let g = match v {
                Some(v) => groups.entry(*v).or_insert((0, row)),
                None => nulls.get_or_insert((0, row)),
            };
            g.0 += 1;
        }
        let nulls = if dropna { None } else { nulls };
        let want: Vec<Vec<String>> = groups
            .values()
            .chain(nulls.as_ref())
            .map(|&(count, first)| {
                vec![
                    df.row(first).unwrap()[0].clone(),
                    count.to_string(),
                    first.to_string(),
                ]
            })
            .collect();
        let got = df
            .group_by_with(&["k"], GroupByOptions::new().dropna(dropna))
            .unwrap()
            .agg(&[crate::AggExpr::size(), crate::AggExpr::min("row")])
            .unwrap();
        assert_eq!(rows(&got), want, "{label} dropna={dropna}");
    }
}

#[test]
fn test_integer_key_edges_match_a_reference() {
    let mut rng = Lcg(9);
    let mut random = |n: usize, lo: i128, span: u64| -> Vec<Option<i128>> {
        (0..n)
            .map(|_| (rng.below(10) > 0).then(|| lo + rng.below(span) as i128))
            .collect()
    };
    let int64 = |values: &[Option<i128>]| {
        Series::from(
            "k",
            values
                .iter()
                .map(|v| v.map(|v| v as i64))
                .collect::<Vec<_>>(),
        )
    };
    let uint64 = |values: &[Option<i128>]| {
        Series::from(
            "k",
            values
                .iter()
                .map(|v| v.map(|v| v as u64))
                .collect::<Vec<_>>(),
        )
    };
    let empty: Vec<Option<i128>> = Vec::new();
    assert_int_groups(int64(&empty), &empty, "empty");
    let all_null = vec![None; 50];
    assert_int_groups(int64(&all_null), &all_null, "all null");
    let near_min = random(300, i64::MIN as i128, 200);
    assert_int_groups(int64(&near_min), &near_min, "near i64::MIN");
    let near_max = random(300, i64::MAX as i128 - 199, 200);
    assert_int_groups(int64(&near_max), &near_max, "near i64::MAX");
    let both_ends: Vec<Option<i128>> = (0..300)
        .map(|i| match i % 3 {
            0 => Some(i64::MIN as i128),
            1 => Some(i64::MAX as i128),
            _ => None,
        })
        .collect();
    assert_int_groups(int64(&both_ends), &both_ends, "both ends of i64");
    let near_u64_max = random(300, u64::MAX as i128 - 199, 200);
    assert_int_groups(uint64(&near_u64_max), &near_u64_max, "near u64::MAX");

    // A slice whose parent holds values far outside the slice's range: the
    // slice alone is dense.
    let inner = random(500, -100, 400);
    let mut parent = vec![Some(-1_000_000_000i128)];
    parent.extend(inner.iter().copied());
    parent.push(Some(1_000_000_000));
    let sliced = int64(&parent);
    let sliced = Series::new("k", sliced.data().slice(1, inner.len()));
    assert_int_groups(sliced, &inner, "sliced");
    // And a slice of a sparse parent that holds only nulls.
    let parent: Vec<Option<i128>> = (0..40)
        .map(|i| (i % 2 == 0).then_some(i * 1_000_000))
        .collect();
    let sliced = Series::new("k", int64(&parent).data().slice(11, 1));
    assert_int_groups(sliced, &[None], "sliced to one null");
}

#[test]
fn test_groupby_single_group() {
    let s1 = Series::from("category", vec!["A", "A", "A", "A"]);
    let s2 = Series::from("value", vec![10, 20, 30, 40]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let grouped = df.group_by("category").unwrap();
    let result = grouped.size().unwrap();

    assert_eq!(result.shape().0, 1);
    assert_eq!(result.row(0).unwrap()[1], "4");
}

#[test]
fn test_groupby_all_unique() {
    let s1 = Series::from("id", vec![1, 2, 3, 4, 5]);
    let s2 = Series::from("val", vec![10, 20, 30, 40, 50]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let grouped = df.group_by("id").unwrap();
    let result = grouped.size().unwrap();

    assert_eq!(result.shape().0, 5);
    for i in 0..5 {
        assert_eq!(result.row(i).unwrap()[1], "1");
    }
}

#[test]
fn test_groupby_above_parallel_threshold() {
    // 2000 groups: enough to take the parallel path when the `rayon`
    // feature is enabled. Keys must come out in deterministic order and
    // the aggregations must match either way.
    let n_groups = 2000usize;
    let rows_per_group = 100usize;
    let len = n_groups * rows_per_group;
    let keys: Vec<i32> = (0..len).map(|i| (i / rows_per_group) as i32).collect();
    let vals: Vec<i32> = (0..len).map(|i| (i % rows_per_group) as i32).collect();
    let df = DataFrame::new(vec![Series::from("k", keys), Series::from("v", vals)]).unwrap();

    let grouped = df.group_by("k").unwrap();
    assert_eq!(grouped.size().unwrap().shape(), (n_groups, 2));

    let sums = grouped.sum("v").unwrap();
    let means = grouped.mean("v").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();

    let expected_sum = ((rows_per_group as f64) * (rows_per_group as f64 - 1.0) / 2.0).to_string();
    let expected_mean = ((rows_per_group as f64 - 1.0) / 2.0).to_string();
    for g in 0..n_groups {
        assert_eq!(sums.row(g).unwrap()[0], g.to_string(), "sum key order");
        assert_eq!(sums.row(g).unwrap()[1], expected_sum, "sum group {g}");
        assert_eq!(means.row(g).unwrap()[1], expected_mean, "mean group {g}");
        assert_eq!(mins.row(g).unwrap()[1], "0", "min group {g}");
        assert_eq!(maxs.row(g).unwrap()[1], "99", "max group {g}");
    }
}

#[test]
fn test_groupby_string_above_parallel_threshold() {
    // String keys exercise the borrowed-key group map in the parallel path.
    let n_groups = 1500usize;
    let len = n_groups * 50;
    let keys: Vec<String> = (0..len).map(|i| format!("group-{:04}", i / 50)).collect();
    let vals: Vec<i32> = (0..len).map(|i| (i % 50) as i32).collect();
    let df = DataFrame::new(vec![Series::from("k", keys), Series::from("v", vals)]).unwrap();

    let grouped = df.group_by("k").unwrap();
    let counts = grouped.size().unwrap();
    assert_eq!(counts.shape(), (n_groups, 2));
    for g in 0..n_groups {
        assert_eq!(counts.row(g).unwrap()[0], format!("group-{g:04}"));
        assert_eq!(counts.row(g).unwrap()[1], "50");
    }
}

#[test]
fn test_groupby_min_max_nan_above_parallel_threshold() {
    // At scale, NaN must still be skipped per group, and an all-NaN group
    // must return NaN (not +/- infinity from the sentinels).
    let n_groups = 1500usize;
    let per_group = 100usize;
    let len = n_groups * per_group;
    let keys: Vec<i32> = (0..len).map(|i| (i / per_group) as i32).collect();
    let vals: Vec<f64> = (0..len)
        .map(|i| {
            let g = i / per_group;
            let pos = i % per_group;
            if g == 7 || pos == 0 {
                f64::NAN
            } else {
                pos as f64
            }
        })
        .collect();
    let df = DataFrame::new(vec![Series::from("k", keys), Series::from("v", vals)]).unwrap();

    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();
    for g in 0..n_groups {
        let min_row = mins.row(g).unwrap();
        let max_row = maxs.row(g).unwrap();
        if g == 7 {
            assert_eq!(min_row[1], "NaN", "all-NaN group min {g}");
            assert_eq!(max_row[1], "NaN", "all-NaN group max {g}");
        } else {
            assert_eq!(min_row[1], "1", "min group {g}");
            assert_eq!(max_row[1], "99", "max group {g}");
        }
    }
}

#[test]
fn test_groupby_string_null_keys_form_a_group() {
    let key = Series::from("k", vec![Some("a"), None, Some("a")]);
    let val = Series::from("v", vec![1i32, 2, 3]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let keep = crate::GroupByOptions::new().dropna(false);
    let grouped = df.group_by_with(&["k"], keep).unwrap();
    let counts = grouped.size().unwrap();
    assert_eq!(counts.shape().0, 2);
    assert_eq!(counts.row(1).unwrap(), ["null", "1"]);
    let keys = counts.column_names();
    assert_eq!(keys.len(), 2);
}

#[test]
fn test_groupby_sum_unsupported_type() {
    let cat = Series::from("cat", vec!["a", "b", "a"]);
    let val = Series::from("val", vec!["x", "y", "z"]);
    let df = DataFrame::new(vec![cat, val]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let err = grouped.sum("val");
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_groupby_mean_unsupported_type() {
    let cat = Series::from("cat", vec!["a", "b"]);
    let val = Series::from("val", vec!["x", "y"]);
    let df = DataFrame::new(vec![cat, val]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let err = grouped.mean("val");
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_groupby_min_unsupported_type() {
    let cat = Series::from("cat", vec!["a", "b"]);
    let large = arrow::array::LargeStringArray::from(vec!["x", "y"]);
    let val = Series::new("val", std::sync::Arc::new(large));
    let df = DataFrame::new(vec![cat, val]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let err = grouped.min("val");
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_groupby_timestamp_second_key() {
    let key = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![1i64, 1, 2])),
    );
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("ts").unwrap();
    let counts = grouped.size().unwrap();
    assert_eq!(counts.shape().0, 2);
}

#[test]
fn test_groupby_float_distinct_values_not_merged() {
    let key = Series::from("k", vec![1.5f64, 1.500_000_000_000_000_2, 1.5]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let counts = grouped.size().unwrap();
    assert_eq!(counts.shape().0, 2);
}

#[test]
fn test_groupby_float_key_column_keeps_type() {
    let key = Series::from("k", vec![1.5f64, 2.0, 1.5]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().size().unwrap();
    // The key column keeps the original Float64 dtype, so values render as
    // numbers instead of raw bit patterns.
    assert_eq!(sorted_rows(&counts), vec![vec!["1.5", "2"], vec!["2", "1"]]);
}

#[test]
fn test_groupby_date32_key_column_keeps_type() {
    let key = Series::from_date32("d", vec![19701, 19702, 19701]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("d").unwrap().size().unwrap();
    assert_eq!(
        sorted_rows(&counts),
        vec![vec!["2023-12-10", "2"], vec!["2023-12-11", "1"]]
    );
}

#[test]
fn test_groupby_deterministic_key_order() {
    let key = Series::from("k", vec!["b", "a", "c", "a"]);
    let val = Series::from("v", vec![1i32, 2, 3, 4]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().size().unwrap();
    let keys: Vec<String> = (0..counts.shape().0)
        .map(|i| counts.row(i).unwrap()[0].clone())
        .collect();
    assert_eq!(keys, vec!["a", "b", "c"]);
}

#[test]
fn test_groupby_large_three_groups() {
    let cats: Vec<&str> = (0..30)
        .map(|i| match i % 3 {
            0 => "a",
            1 => "b",
            _ => "c",
        })
        .collect();
    let vals: Vec<i32> = (1..=30).collect();
    let cat_s = Series::from("cat", cats);
    let val_s = Series::from("val", vals);
    let df = DataFrame::new(vec![cat_s, val_s]).unwrap();
    let grouped = df.group_by("cat").unwrap();

    let counts = grouped.size().unwrap();
    for i in 0..counts.shape().0 {
        let c: i32 = counts.row(i).unwrap()[1].parse().unwrap();
        assert_eq!(c, 10, "each group should have 10 rows");
    }

    let sums = grouped.sum("val").unwrap();
    for i in 0..sums.shape().0 {
        let s: f64 = sums.row(i).unwrap()[1].parse().unwrap();
        assert!(s > 0.0, "sum should be positive");
    }
}

#[test]
fn test_groupby_float32_key() {
    let key = Series::from("k", vec![1.0f32, 2.0, 1.0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let result = grouped.sum("v").unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_float64_key() {
    let key = Series::from("k", vec![1.0, 2.0, 1.0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let result = grouped.mean("v").unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_date64_key() {
    let key = Series::from_date64("d", vec![0, 86400000, 0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("d").unwrap();
    let result = grouped.sum("v").unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_timestamp_ms_key() {
    let key = Series::from_timestamp_ms("ts", vec![0, 1000, 0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("ts").unwrap();
    let result = grouped.size().unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_sum_int64() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![100i64, 200, 300]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let sums = grouped.sum("v").unwrap();
    assert_eq!(sums.shape(), (2, 2));
}

#[test]
fn test_groupby_mean_int64() {
    let key = Series::from("k", vec!["x", "x", "y"]);
    let val = Series::from("v", vec![10i64, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let means = grouped.mean("v").unwrap();
    assert_eq!(means.shape(), (2, 2));
}

#[test]
fn test_groupby_min_max_int64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let val = Series::from("v", vec![5i64, 10, 20]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();
    assert_eq!(mins.shape(), (2, 2));
    assert_eq!(maxs.shape(), (2, 2));
}

#[test]
fn test_groupby_min_float32() {
    let key = Series::from("k", vec!["x", "x"]);
    let val = Series::from("v", vec![3.0f32, 1.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    assert_eq!(mins.shape(), (1, 2));
}

#[test]
fn test_groupby_max_float64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let val = Series::from("v", vec![1.5, 2.5, 3.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let maxs = grouped.max("v").unwrap();
    assert_eq!(maxs.shape(), (2, 2));
}

#[test]
fn test_groupby_sum_int32() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(sorted_rows(&sums), vec![vec!["a", "40"], vec!["b", "20"]]);
}

#[test]
fn test_groupby_sum_float32() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![1.5f32, 2.5, 3.5]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(sorted_rows(&sums), vec![vec!["a", "5"], vec!["b", "2.5"]]);
}

#[test]
fn test_groupby_mean_float64() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![10.0f64, 20.0, 30.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let means = df.group_by("k").unwrap().mean("v").unwrap();
    assert_eq!(sorted_rows(&means), vec![vec!["a", "20"], vec!["b", "20"]]);
}

#[test]
fn test_groupby_min_date32() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let d = Series::from_date32("d", vec![19702, 19701, 19703]);
    let df = DataFrame::new(vec![key, d]).unwrap();
    let mins = df.group_by("k").unwrap().min("d").unwrap();
    assert_eq!(
        sorted_rows(&mins),
        vec![vec!["a", "2023-12-10"], vec!["b", "2023-12-12"]]
    );
}

#[test]
fn test_groupby_max_date64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let d = Series::from_date64("d", vec![0, 86_400_000, 2 * 86_400_000]);
    let df = DataFrame::new(vec![key, d]).unwrap();
    let maxs = df.group_by("k").unwrap().max("d").unwrap();
    assert_eq!(
        sorted_rows(&maxs),
        vec![
            vec!["a", "1970-01-02 00:00:00"],
            vec!["b", "1970-01-03 00:00:00"]
        ]
    );
}

#[test]
fn test_groupby_min_max_timestamp_second() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![
            20i64, 10, 30,
        ])),
    );
    let df = DataFrame::new(vec![key, ts]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("ts").unwrap();
    assert_eq!(mins.column("ts_min").unwrap().dtype(), ts_dtype());
    assert_eq!(
        sorted_rows(&mins),
        vec![
            vec!["a", "1970-01-01 00:00:10"],
            vec!["b", "1970-01-01 00:00:30"]
        ]
    );
    let maxs = grouped.max("ts").unwrap();
    assert_eq!(
        sorted_rows(&maxs),
        vec![
            vec!["a", "1970-01-01 00:00:20"],
            vec!["b", "1970-01-01 00:00:30"]
        ]
    );
}

#[test]
fn test_groupby_min_max_timestamp_ms() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let ts = Series::from_timestamp_ms("ts", vec![2000, 1000, 3000]);
    let df = DataFrame::new(vec![key, ts]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("ts").unwrap();
    let maxs = grouped.max("ts").unwrap();
    assert_eq!(
        sorted_rows(&mins),
        vec![
            vec!["a", "1970-01-01 00:00:01"],
            vec!["b", "1970-01-01 00:00:03"]
        ]
    );
    assert_eq!(
        sorted_rows(&maxs),
        vec![
            vec!["a", "1970-01-01 00:00:02"],
            vec!["b", "1970-01-01 00:00:03"]
        ]
    );
}

#[test]
fn test_groupby_min_max_all_nan_group_returns_nan() {
    // A group containing only NaN values has no valid value, so min/max
    // return NaN, as in pandas (and the dtype stays Float64).
    let key = Series::from("k", vec!["a", "a", "b"]);
    let val = Series::from("v", vec![f64::NAN, f64::NAN, 1.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();
    assert_eq!(sorted_rows(&mins), vec![vec!["a", "NaN"], vec!["b", "1"]]);
    assert_eq!(sorted_rows(&maxs), vec![vec!["a", "NaN"], vec!["b", "1"]]);
}

#[test]
fn test_groupby_numeric_null_keys_form_a_group() {
    let key = Series::from("k", vec![Some(1i32), None, Some(1)]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let keep = crate::GroupByOptions::new().dropna(false);
    let counts = df.group_by_with(&["k"], keep).unwrap().size().unwrap();
    assert_eq!(counts.shape().0, 2);
    assert_eq!(counts.row(0).unwrap(), ["1", "2"]);
    assert_eq!(counts.row(1).unwrap(), ["null", "1"]);
}

#[test]
fn test_groupby_uint64_key_keeps_type() {
    let key = Series::from("k", vec![1u64, 2, 1]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().size().unwrap();
    assert_eq!(sorted_rows(&counts), vec![vec!["1", "2"], vec!["2", "1"]]);
}

#[test]
fn test_groupby_size_column_is_int64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let df = DataFrame::new(vec![key]).unwrap();
    let counts = df.group_by("k").unwrap().size().unwrap();
    assert_eq!(
        counts.column("size").unwrap().dtype(),
        &arrow::datatypes::DataType::Int64
    );
}

#[test]
fn test_groupby_key_name_collision_deduplicated() {
    // The aggregation output column must not collide with the group key name.
    let key = Series::from("size", vec!["a", "a", "b"]);
    let df = DataFrame::new(vec![key]).unwrap();
    let counts = df.group_by("size").unwrap().size().unwrap();
    let names = counts.column_names();
    assert_eq!(names, vec!["size", "size_agg"]);
}

#[test]
fn test_groupby_unsupported_dtype_errors() {
    let key = Series::new(
        "k",
        std::sync::Arc::new(arrow::array::LargeStringArray::from(vec!["a", "b"])),
    );
    let df = DataFrame::new(vec![key]).unwrap();
    let err = df.group_by("k").unwrap_err();
    assert!(matches!(err, RusticFramesError::OperationNotSupported(_)));
}

#[test]
fn test_groupby_timestamp_ns_100ns_apart_are_distinct_groups() {
    use arrow::datatypes::TimeUnit;
    let t = 1_700_000_000_000_000_000i64;
    let ts = ts_series("ts", TimeUnit::Nanosecond, vec![t, t + 100, t + 100]);
    let df = DataFrame::new(vec![ts, Series::from("v", vec![1i32, 2, 3])]).unwrap();
    let counts = df.group_by("ts").unwrap().size().unwrap();
    assert_eq!(counts.shape().0, 2);
    assert_eq!(counts.row(0).unwrap()[1], "1");
    assert_eq!(counts.row(1).unwrap()[1], "2");
}

#[test]
fn test_groupby_min_max_int64_exact_above_2_pow_53() {
    let base = 1i64 << 53;
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "a"]),
        Series::from("v", vec![base + 3, base + 1, base + 2]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let min = g.min("v").unwrap();
    let max = g.max("v").unwrap();
    assert_eq!(
        min.column("v_min").unwrap().dtype(),
        &arrow::datatypes::DataType::Int64
    );
    assert_eq!(min.row(0).unwrap()[1], (base + 1).to_string());
    assert_eq!(max.row(0).unwrap()[1], (base + 3).to_string());
}

#[test]
fn test_groupby_min_max_uint_and_small_ints() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2]),
        Series::from("u", vec![5u8, 3, 9]),
        Series::from("s", vec![-5i16, 3, 9]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(
        sorted_rows(&g.min("u").unwrap()),
        vec![vec!["1", "3"], vec!["2", "9"]]
    );
    assert_eq!(
        sorted_rows(&g.max("s").unwrap()),
        vec![vec!["1", "3"], vec!["2", "9"]]
    );
}

#[test]
fn test_groupby_min_keeps_date_format() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a"]),
        Series::from_date32("d", vec![19702, 19701]).with_date_format("DD/MM/YYYY"),
    ])
    .unwrap();
    let min = df.group_by("k").unwrap().min("d").unwrap();
    assert_eq!(min.row(0).unwrap()[1], "10/12/2023");
}

#[test]
fn test_groupby_numeric_key_order_is_numeric() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![2.5f64, -1.0, 10.0, 0.0, -0.5]),
        Series::from("v", vec![1i32, 1, 1, 1, 1]),
    ])
    .unwrap();
    let counts = df.group_by("k").unwrap().size().unwrap();
    let keys: Vec<String> = (0..counts.shape().0)
        .map(|i| counts.row(i).unwrap()[0].clone())
        .collect();
    assert_eq!(keys, vec!["-1", "-0.5", "0", "2.5", "10"]);
}
