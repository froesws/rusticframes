//! Characterization of the group-by, pinned before its internals change.
//!
//! These tests describe what `group_by` and its aggregations do today, in
//! the corners a rewrite could silently change: special key values, group
//! order, nulls and NaN in the aggregated column, the order in which values
//! are summed, empty inputs, and the parallel path.

use crate::{DataFrame, Series};
use std::collections::BTreeMap;

// All rows of a DataFrame, formatted, in output order.
fn rows(df: &DataFrame) -> Vec<Vec<String>> {
    (0..df.shape().0).map(|i| df.row(i).unwrap()).collect()
}

fn as_str(rows: &[[&str; 2]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

#[test]
fn test_float_keys_nan_is_one_group_last_and_zeros_merge() {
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
    let counts = df.group_by("k").unwrap().count().unwrap();
    // The zero group shows its first row's key (-0.0).
    assert_eq!(
        rows(&counts),
        as_str(&[
            ["-inf", "1"],
            ["-0", "2"],
            ["1.5", "2"],
            ["inf", "1"],
            ["NaN", "2"]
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
    let keys: Vec<String> = rows(&df.group_by("k").unwrap().count().unwrap())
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
    // count counts rows, whatever the other columns hold.
    assert_eq!(rows(&g.count().unwrap()), as_str(&[["a", "2"], ["b", "2"]]));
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

#[test]
fn test_nan_values_propagate_into_sum_and_mean() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "b"]),
        Series::from("v", vec![1.0f64, f64::NAN, 2.0]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        as_str(&[["a", "NaN"], ["b", "2"]])
    );
    assert_eq!(
        rows(&g.mean("v").unwrap()),
        as_str(&[["a", "NaN"], ["b", "2"]])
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
    assert_eq!(g.count().unwrap().shape(), (0, 2));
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
    assert_eq!(keys(g.count().unwrap()), expected);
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
    let counts = df.group_by("d").unwrap().count().unwrap();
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

    // (rows, sum in row order, valid count, min, max) per key.
    let mut reference: BTreeMap<i64, (usize, f64, usize, f64, f64)> = BTreeMap::new();
    for (k, v) in keys.iter().zip(&vals) {
        let Some(k) = k else { continue };
        let e = reference
            .entry(*k)
            .or_insert((0, 0.0, 0, f64::INFINITY, f64::NEG_INFINITY));
        e.0 += 1;
        if let Some(v) = v {
            e.1 += v;
            e.2 += 1;
            e.3 = e.3.min(*v);
            e.4 = e.4.max(*v);
        }
    }

    let g = df.group_by("k").unwrap();
    let (count, sum, mean) = (
        g.count().unwrap(),
        g.sum("v").unwrap(),
        g.mean("v").unwrap(),
    );
    let (min, max) = (g.min("v").unwrap(), g.max("v").unwrap());
    assert_eq!(count.shape().0, reference.len());
    for (i, (k, (c, s, valid, lo, hi))) in reference.iter().enumerate() {
        assert_eq!(
            count.row(i).unwrap(),
            [k.to_string(), c.to_string()],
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
// (`df.groupby([...]).sum()/count()/mean()/min()/max()`).
// ---------------------------------------------------------------------------

fn rows_of(df: &DataFrame) -> Vec<Vec<String>> {
    rows(df)
}

fn vv(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

fn names(df: &DataFrame) -> Vec<String> {
    df.columns().iter().map(|c| c.name().to_string()).collect()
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
        rows_of(&g.count().unwrap()),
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
        sum.select("a").unwrap().dtype(),
        df.select("a").unwrap().dtype()
    );
    assert_eq!(
        sum.select("b").unwrap().dtype(),
        df.select("b").unwrap().dtype()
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
        rows_of(&g.count().unwrap()),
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
    let counts = df.group_by_columns(&["a", "b"]).unwrap().count().unwrap();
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

#[test]
fn test_null_in_any_key_drops_the_row() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![Some(1i32), None, Some(1), Some(2), None]),
        Series::from("b", vec![Some("x"), Some("x"), None, Some("x"), None]),
        Series::from("v", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap();
    let g = df.group_by_columns(&["a", "b"]).unwrap();
    assert_eq!(
        rows_of(&g.sum("v").unwrap()),
        vv(&[&["1", "x", "1"], &["2", "x", "4"]])
    );
    assert_eq!(
        rows_of(&g.count().unwrap()),
        vv(&[&["1", "x", "1"], &["2", "x", "1"]])
    );
}

#[test]
fn test_nan_key_forms_groups_and_sorts_last() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![f64::NAN, 1.0, f64::NAN, f64::NAN]),
        Series::from("b", vec![1i32, 1, 1, 2]),
        Series::from("v", vec![1i32, 2, 3, 4]),
    ])
    .unwrap();
    let sum = df.group_by_columns(&["a", "b"]).unwrap().sum("v").unwrap();
    assert_eq!(
        rows_of(&sum),
        vv(&[&["1", "1", "2"], &["NaN", "1", "4"], &["NaN", "2", "4"]])
    );
}

#[test]
fn test_key_column_named_like_the_aggregate() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2]),
        Series::from("v_sum", vec![1i32, 1, 1]),
        Series::from("count", vec![5i32, 5, 5]),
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
    let count = df
        .group_by_columns(&["k", "count"])
        .unwrap()
        .count()
        .unwrap();
    assert_eq!(names(&count), ["k", "count", "count_agg"]);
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
    assert_eq!(g.count().unwrap().shape(), (0, 3));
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
        rows_of(&one.count().unwrap()),
        rows_of(&many.count().unwrap())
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
        (single.count().unwrap(), both.count().unwrap()),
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
