//! `GroupByOptions::dropna` is on by default, as in pandas: a row with a
//! missing key (null, or NaN in a float key column when `nan_is_null`) in
//! any key column is not in the result. `dropna(false)` keeps the missing
//! keys as a last group keyed by null, as before. Eager, lazy and streamed
//! group-bys agree bit for bit, however the rows are cut into morsels.

use super::streaming::{check, compare, on_each_pool, parquet_file};
use crate::lazy::execute::collect_in;
use crate::lazy::stream::Morsels;
use crate::lazy::{OptimizeOptions, scan_parquet};
use crate::test_util::{assert_bit_identical, rows};
use crate::{AggExpr, DataFrame, GroupByOptions, Series, col, lit, read_parquet};

const NAN: f64 = f64::NAN;

// Eight rows: `k` (float) is missing in rows 1 (NaN), 2 (null), 4 (NaN) and
// 6 (null); `s` (string) in rows 3 and 6.
//   row: 0    1    2     3     4    5    6     7
//   k:   1.0  NaN  null  2.0   NaN  1.0  null  2.0
//   s:   x    x    y     null  y    x    null  y
//   v:   1    2    3     4     5    6    7     8
fn frame() -> DataFrame {
    DataFrame::new(vec![
        Series::from(
            "k",
            vec![
                Some(1.0),
                Some(NAN),
                None,
                Some(2.0),
                Some(NAN),
                Some(1.0),
                None,
                Some(2.0),
            ],
        ),
        Series::from(
            "s",
            vec![
                Some("x"),
                Some("x"),
                Some("y"),
                None,
                Some("y"),
                Some("x"),
                None,
                Some("y"),
            ],
        ),
        Series::from("v", vec![1i64, 2, 3, 4, 5, 6, 7, 8]),
    ])
    .unwrap()
}

// The frame `times` times over.
fn repeated(times: usize) -> DataFrame {
    DataFrame::concat(&vec![frame(); times]).unwrap()
}

fn vv(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

fn keep() -> GroupByOptions {
    GroupByOptions::new().dropna(false)
}

fn aggs() -> Vec<AggExpr> {
    vec![
        AggExpr::size(),
        AggExpr::count("v"),
        AggExpr::sum("v"),
        AggExpr::mean("v"),
        AggExpr::min("v"),
        AggExpr::max("v"),
    ]
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_dropna_is_on_by_default() {
    assert!(GroupByOptions::default().dropna);
    assert!(GroupByOptions::new().dropna);
    assert!(GroupByOptions::default().nan_is_null);
    assert!(!keep().dropna);
    assert_eq!(GroupByOptions::new(), GroupByOptions::default());
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_default_group_by_drops_null_and_nan_keys() {
    let df = frame();
    // NaN and null keys are missing: rows 1, 2, 4 and 6 are out.
    for g in [
        df.group_by("k").unwrap(),
        df.group_by_columns(&["k"]).unwrap(),
        df.group_by_with(&["k"], GroupByOptions::default()).unwrap(),
    ] {
        assert_eq!(rows(&g.sum("v").unwrap()), vv(&[&["1", "7"], &["2", "12"]]));
        assert_eq!(rows(&g.size().unwrap()), vv(&[&["1", "2"], &["2", "2"]]));
    }
    // Strings: null is missing.
    let g = df.group_by("s").unwrap();
    assert_eq!(rows(&g.sum("v").unwrap()), vv(&[&["x", "9"], &["y", "16"]]));
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_default_aggregates_cover_only_the_kept_rows() {
    let df = frame();
    let out = df.group_by("k").unwrap().agg(&aggs()).unwrap();
    assert_eq!(out.shape().0, 2);
    let want = df
        .filter(col("k").is_not_null() & col("k").eq(col("k")))
        .unwrap()
        .group_by_with(&["k"], keep())
        .unwrap()
        .agg(&aggs())
        .unwrap();
    assert_bit_identical(&out, &want);
    assert_eq!(rows(&out)[0][1], "2");
}

#[test]
fn test_dropna_false_keeps_the_missing_keys_as_the_last_group() {
    let df = frame();
    let g = df.group_by_with(&["k"], keep()).unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        vv(&[&["1", "7"], &["2", "12"], &["null", "17"]])
    );
    assert_eq!(
        rows(&g.size().unwrap()),
        vv(&[&["1", "2"], &["2", "2"], &["null", "4"]])
    );
    let g = df.group_by_with(&["s"], keep()).unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        vv(&[&["x", "9"], &["y", "16"], &["null", "11"]])
    );
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_default_group_by_on_several_keys_drops_a_row_missing_any_key() {
    let df = frame();
    // Rows 1 to 4 and 6 have a missing key; rows 0, 5 (1, x) and 7 (2, y) stay.
    for g in [
        df.group_by_columns(&["k", "s"]).unwrap(),
        df.group_by_with(&["k", "s"], GroupByOptions::default())
            .unwrap(),
    ] {
        assert_eq!(
            rows(&g.sum("v").unwrap()),
            vv(&[&["1", "x", "7"], &["2", "y", "8"]])
        );
        assert_eq!(
            rows(&g.size().unwrap()),
            vv(&[&["1", "x", "2"], &["2", "y", "1"]])
        );
    }
    let g = df.group_by_with(&["k", "s"], keep()).unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        vv(&[
            &["1", "x", "7"],
            &["2", "y", "8"],
            &["2", "null", "4"],
            &["null", "x", "2"],
            &["null", "y", "8"],
            &["null", "null", "7"],
        ])
    );
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_default_dropna_with_nan_as_a_key_drops_only_the_nulls() {
    let df = frame();
    let g = df
        .group_by_with(&["k"], GroupByOptions::new().nan_is_null(false))
        .unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        vv(&[&["1", "7"], &["2", "12"], &["NaN", "7"]])
    );
    let g = df.group_by_with(&["k"], keep().nan_is_null(false)).unwrap();
    assert_eq!(
        rows(&g.sum("v").unwrap()),
        vv(&[&["1", "7"], &["2", "12"], &["NaN", "7"], &["null", "10"]])
    );
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_default_group_by_of_keys_that_are_all_missing_is_empty_with_the_schema() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![None, Some(NAN), None]),
        Series::from("v", vec![1i64, 2, 3]),
    ])
    .unwrap();
    let kept = df
        .group_by_with(&["k"], keep())
        .unwrap()
        .agg(&aggs())
        .unwrap();
    assert_eq!(kept.shape().0, 1);
    let g = df.group_by("k").unwrap();
    let out = g.agg(&aggs()).unwrap();
    assert_eq!(out.shape(), (0, kept.shape().1));
    for (got, want) in out.columns().iter().zip(kept.columns()) {
        assert_eq!(got.name(), want.name());
        assert_eq!(got.dtype(), want.dtype());
    }
    assert_eq!(g.size().unwrap().shape().0, 0);
    compare(&df.lazy().group_by("k").agg(&aggs()), Ok(out));
    // And a frame without rows.
    let none = df.head(0);
    let out = none.group_by("k").unwrap().agg(&aggs()).unwrap();
    assert_eq!(out.shape(), (0, kept.shape().1));
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_lazy_group_by_drops_missing_keys_by_default() {
    for df in [frame(), repeated(6)] {
        for keys in [&["k"][..], &["s"], &["k", "s"]] {
            let eager = df.group_by_columns(keys).unwrap().agg(&aggs());
            assert!(eager.as_ref().unwrap().shape().0 <= 2);
            check(&df.lazy().group_by_columns(keys).agg(&aggs()), eager);
            for options in [
                GroupByOptions::default(),
                GroupByOptions::new().nan_is_null(false),
                keep(),
                keep().nan_is_null(false),
            ] {
                check(
                    &df.lazy().group_by_with(keys, options).agg(&aggs()),
                    df.group_by_with(keys, options).unwrap().agg(&aggs()),
                );
            }
        }
        // The single aggregations of the lazy group-by.
        check(
            &df.lazy().group_by("k").size(),
            df.group_by("k").unwrap().size(),
        );
        check(
            &df.lazy().group_by("s").sum("v"),
            df.group_by("s").unwrap().sum("v"),
        );
    }
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_a_filter_over_a_default_group_by_on_the_key_gives_the_eager_frame() {
    let df = repeated(3);
    for p in [
        col("k").is_null(),
        col("k").is_not_null(),
        col("k").gt(lit(1.0)),
        col("s").is_null(),
        col("s").eq(lit("x")),
    ] {
        for key in ["k", "s"] {
            let eager = df
                .group_by(key)
                .and_then(|g| g.size())
                .and_then(|d| d.filter(p.clone()));
            compare(&df.lazy().group_by(key).size().filter(p.clone()), eager);
            let eager = df
                .group_by_with(&[key], keep())
                .and_then(|g| g.size())
                .and_then(|d| d.filter(p.clone()));
            compare(
                &df.lazy()
                    .group_by_with(&[key], keep())
                    .size()
                    .filter(p.clone()),
                eager,
            );
        }
    }
}

// Whatever the morsel cut and the pool, the merge of partial group-bys
// drops the missing keys, with every rewrite and with none.
#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_streamed_default_group_by_drops_missing_keys_in_every_morsel_cut() {
    let df = repeated(3);
    for keys in [&["k"][..], &["s"], &["k", "s"]] {
        let eager = df.group_by_columns(keys).unwrap().agg(&aggs()).unwrap();
        assert!(eager.shape().0 <= 2);
        for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
            for rows in 1..=24 {
                for chunk_rows in [1, 4] {
                    let morsels = Morsels { rows, chunk_rows };
                    let plan = df.lazy().group_by_columns(keys).agg(&aggs());
                    for got in on_each_pool(|| collect_in(&plan.plan, options, morsels)) {
                        assert_bit_identical(&got.unwrap(), &eager);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_streamed_parquet_group_by_drops_missing_keys_by_default() {
    let df = repeated(3);
    for (group_rows, offset_index) in [(3, true), (7, false), (24, true)] {
        let file = parquet_file(&df, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let read = read_parquet(path).unwrap();
        for keys in [&["k"][..], &["s"], &["k", "s"]] {
            let eager = read.group_by_columns(keys).unwrap().agg(&aggs()).unwrap();
            assert!(eager.shape().0 <= 2);
            check(
                &scan_parquet(path)
                    .unwrap()
                    .group_by_columns(keys)
                    .agg(&aggs()),
                Ok(eager),
            );
            for options in [
                keep(),
                keep().nan_is_null(false),
                GroupByOptions::new().nan_is_null(false),
            ] {
                check(
                    &scan_parquet(path)
                        .unwrap()
                        .group_by_with(keys, options)
                        .agg(&aggs()),
                    read.group_by_with(keys, options).unwrap().agg(&aggs()),
                );
            }
        }
    }
}

#[test]
#[ignore = "M5: dropna default not implemented yet"]
fn test_explain_prints_dropna_only_when_it_is_off() {
    let df = frame();
    let explain = |options| df.lazy().group_by_with(&["k"], options).size().explain();
    let head = |text: String| text.lines().next().unwrap().to_string();
    assert_eq!(
        head(explain(GroupByOptions::new())),
        "AGGREGATE BY [k] [size()]"
    );
    assert_eq!(
        head(explain(GroupByOptions::new().dropna(true))),
        "AGGREGATE BY [k] [size()]"
    );
    assert_eq!(
        head(explain(keep())),
        "AGGREGATE BY [k] [size()] (dropna=false)"
    );
    assert_eq!(
        head(explain(GroupByOptions::new().nan_is_null(false))),
        "AGGREGATE BY [k] [size()] (nan_is_null=false)"
    );
    assert_eq!(
        head(explain(keep().nan_is_null(false))),
        "AGGREGATE BY [k] [size()] (dropna=false, nan_is_null=false)"
    );
    assert_eq!(
        head(df.lazy().group_by("k").size().explain()),
        "AGGREGATE BY [k] [size()]"
    );
}
