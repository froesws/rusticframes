//! Predicate pushdown into every input of a concat, and below a group-by
//! when the predicate reads only group keys that are not floats. Plans are
//! printed with this rule alone; results are checked under every setting.

use super::check_all_optimized;
use super::predicate::{assert_pushed, df, pushed};
use crate::lazy::LazyFrame;
use crate::{AggExpr, DataFrame, Expr, GroupByOptions, Series, col, lit, lit_date};

const DF: &str = "DATAFRAME [a, b, c, d] (5 rows)";

#[test]
fn test_a_filter_goes_into_every_concat_input() {
    let df = df();
    let (p, q) = (col("b").gt(lit(0.0)), col("c").eq(lit("x")));
    let lf = LazyFrame::concat(&[df.lazy(), df.lazy().sort_by_asc("a")])
        .filter(p.clone())
        .filter(q.clone());
    let eager = DataFrame::concat(&[df.clone(), df.sort_by_asc("a").unwrap()])
        .and_then(|d| d.filter(p.clone()))
        .and_then(|d| d.filter(q.clone()));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "CONCAT\n  FILTER c == 'x'\n    FILTER b > 0.0\n      {DF}\n  \
             SORT BY [a ASC]\n    FILTER c == 'x'\n      FILTER b > 0.0\n        {DF}\n"
        ),
    );
}

#[test]
fn test_concat_inputs_may_order_their_columns_differently() {
    let df = df();
    let p = col("c").eq(lit("x")) & col("a").gt(lit(1));
    let swapped = [col("d"), col("c"), col("b"), col("a")];
    let lf = LazyFrame::concat(&[df.lazy(), df.lazy().select(swapped.clone())]).filter(p.clone());
    let eager = DataFrame::concat(&[df.clone(), df.select(swapped).unwrap()])
        .and_then(|d| d.filter(p.clone()));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "CONCAT\n  FILTER (c == 'x') & (a > 1)\n    {DF}\n  \
             SELECT [d, c, b, a]\n    FILTER (c == 'x') & (a > 1)\n      {DF}\n"
        ),
    );
}

#[test]
fn test_a_concat_of_one_plan_twice_filters_each_use() {
    let df = df();
    let p = col("d").is_not_null();
    let shared = df.lazy().sort_by_desc("b");
    let lf = LazyFrame::concat(&[shared.clone(), shared]).filter(p.clone());
    let sorted = df.sort_by_desc("b").unwrap();
    let eager = DataFrame::concat(&[sorted.clone(), sorted]).and_then(|d| d.filter(p.clone()));
    let once = format!("SORT BY [b DESC]\n    FILTER d is not null\n      {DF}\n");
    assert_pushed(&lf, eager, &format!("CONCAT\n  {once}  {once}"));
}

#[test]
fn test_a_concat_input_that_may_fail_keeps_the_filter_above_it() {
    let df = df();
    let p = col("b").gt(lit(0.0));
    // `a + 1` overflows on the row with `i32::MAX`, whose `b` is -0.0: the
    // filter would remove it.
    let bumped = [(col("a") + lit(1)).alias("a")];
    let lf =
        LazyFrame::concat(&[df.lazy(), df.lazy().with_columns(bumped.clone())]).filter(p.clone());
    let eager = df
        .with_columns(bumped)
        .and_then(|w| DataFrame::concat(&[df.clone(), w]))
        .and_then(|d| d.filter(p.clone()));
    assert!(eager.is_err());
    assert_pushed(
        &lf,
        eager,
        &format!(
            "CONCAT\n  FILTER b > 0.0\n    {DF}\n  \
             FILTER b > 0.0\n    WITH_COLUMNS [a + 1 AS a]\n      {DF}\n"
        ),
    );
}

#[test]
fn test_concat_pushdown_matches_eager_for_every_dtype() {
    let p = col("f64").neq(lit(0.0)) | col("d").gt(lit_date(1994, 8, 25));
    let q = col("s").starts_with("PROMO") | col("b");
    let lazy = |df: &DataFrame| {
        LazyFrame::concat(&[df.lazy(), df.lazy().head(3), df.lazy().sort_by_desc("i64")])
            .filter(p.clone())
            .filter(q.clone())
    };
    let plan = pushed(&lazy(&super::fixture()));
    assert!(plan.starts_with("CONCAT"), "{plan}");
    check_all_optimized(lazy, |df| {
        DataFrame::concat(&[df.clone(), df.head(3), df.sort_by_desc("i64")?])
            .and_then(|d| d.filter(p.clone()))
            .and_then(|d| d.filter(q.clone()))
    });
}

#[test]
fn test_a_filter_on_a_group_key_runs_before_the_group_by() {
    let df = df();
    let p = col("c").eq(lit("x"));
    assert_pushed(
        &df.lazy().group_by("c").mean("b").filter(p.clone()),
        df.group_by("c")
            .and_then(|g| g.mean("b"))
            .and_then(|d| d.filter(p.clone())),
        &format!("AGGREGATE BY [c] [mean(b)]\n  FILTER c == 'x'\n    {DF}\n"),
    );
    // Through a group-by and a concat of two of them.
    let grouped = df.lazy().group_by("a").size();
    let q = col("a").gt(lit(1));
    let eager_grouped = df.group_by("a").and_then(|g| g.size()).unwrap();
    let once = format!("AGGREGATE BY [a] [size()]\n    FILTER a > 1\n      {DF}\n");
    assert_pushed(
        &LazyFrame::concat(&[grouped.clone(), grouped]).filter(q.clone()),
        DataFrame::concat(&[eager_grouped.clone(), eager_grouped]).and_then(|d| d.filter(q)),
        &format!("CONCAT\n  {once}  {once}"),
    );
}

#[test]
fn test_the_null_key_group_is_kept_or_dropped_the_same_way() {
    let df = df();
    for dropna in [false, true] {
        let options = GroupByOptions::new().dropna(dropna);
        let suffix = if dropna { "" } else { " (dropna=false)" };
        let cases = [
            ("c", col("c").is_null()),
            ("c", col("c").is_not_null()),
            ("a", col("a").is_null()),
        ];
        for (key, p) in cases {
            let lf = df
                .lazy()
                .group_by_with(&[key], options)
                .size()
                .filter(p.clone());
            let eager = df
                .group_by_with(&[key], options)
                .and_then(|g| g.size())
                .and_then(|d| d.filter(p.clone()));
            assert_pushed(
                &lf,
                eager,
                &format!("AGGREGATE BY [{key}] [size()]{suffix}\n  FILTER {p}\n    {DF}\n"),
            );
        }
    }
}

#[test]
fn test_a_filter_on_some_keys_of_a_multi_key_group_by_passes() {
    let df = df();
    let aggs = [
        AggExpr::mean("b").alias("m"),
        AggExpr::size(),
        AggExpr::max("b"),
    ];
    let p = col("c").eq(lit("x")) & col("d").is_not_null();
    let q = col("a").gt(lit(1));
    let lf = df
        .lazy()
        .group_by_columns(&["c", "d", "a"])
        .agg(&aggs)
        .filter(p.clone())
        .filter(q.clone());
    let eager = df
        .group_by_columns(&["c", "d", "a"])
        .and_then(|g| g.agg(&aggs))
        .and_then(|d| d.filter(p.clone()))
        .and_then(|d| d.filter(q.clone()));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "AGGREGATE BY [c, d, a] [mean(b) AS m, size(), max(b)]\n  \
             FILTER a > 1\n    FILTER (c == 'x') & d is not null\n      {DF}\n"
        ),
    );
}

#[test]
fn test_a_filter_on_a_float_key_stays() {
    let df = df();
    // `b` holds NaN and -0.0; with a float key, a predicate on it could
    // differ between rows of one group.
    let p = col("b").gt(lit(0.0));
    assert_pushed(
        &df.lazy().group_by("b").size().filter(p.clone()),
        df.group_by("b")
            .and_then(|g| g.size())
            .and_then(|d| d.filter(p.clone())),
        &format!("FILTER b > 0.0\n  AGGREGATE BY [b] [size()]\n    {DF}\n"),
    );
    // With a float and a non-float key: only the non-float one passes.
    let q = col("c").neq(lit("y"));
    for nan_is_null in [false, true] {
        let options = GroupByOptions::new().nan_is_null(nan_is_null);
        let suffix = if nan_is_null {
            ""
        } else {
            " (nan_is_null=false)"
        };
        let lf = df
            .lazy()
            .group_by_with(&["c", "b"], options)
            .size()
            .filter(p.clone())
            .filter(q.clone());
        let eager = df
            .group_by_with(&["c", "b"], options)
            .and_then(|g| g.size())
            .and_then(|d| d.filter(p.clone()))
            .and_then(|d| d.filter(q.clone()));
        assert_pushed(
            &lf,
            eager,
            &format!(
                "FILTER b > 0.0\n  AGGREGATE BY [c, b] [size()]{suffix}\n    \
                 FILTER c != 'y'\n      {DF}\n"
            ),
        );
    }
}

#[test]
fn test_a_filter_on_an_aggregate_stays() {
    let df = df();
    let p = col("m").gt(lit(1.0));
    let mean = [AggExpr::mean("b").alias("m")];
    assert_pushed(
        &df.lazy().group_by("c").agg(&mean).filter(p.clone()),
        df.group_by("c")
            .and_then(|g| g.agg(&mean))
            .and_then(|d| d.filter(p.clone())),
        &format!("FILTER m > 1.0\n  AGGREGATE BY [c] [mean(b) AS m]\n    {DF}\n"),
    );
    // An aggregate whose name equals a key's gets `_agg`; the key keeps
    // its name (here `a` renamed `size`, read under its old name below
    // the select).
    let renamed = [col("a").alias("size"), col("b")];
    let (key, value) = (col("size").gt(lit(1)), col("size_agg").lt(lit(3)));
    let lazy = |p: &Expr| {
        df.lazy()
            .select(renamed.clone())
            .group_by("size")
            .size()
            .filter(p.clone())
    };
    let eager = |p: &Expr| {
        df.select(renamed.clone())
            .and_then(|d| d.group_by("size")?.size())
            .and_then(|d| d.filter(p.clone()))
    };
    let grouped = "AGGREGATE BY [size] [size()]";
    assert_pushed(
        &lazy(&value).filter(key.clone()),
        eager(&value).and_then(|d| d.filter(key.clone())),
        &format!(
            "FILTER size_agg < 3\n  {grouped}\n    SELECT [a AS size, b]\n      \
             FILTER a > 1\n        {DF}\n"
        ),
    );
    // A predicate reading a key and an aggregate stays.
    let mixed = key | value;
    assert_pushed(
        &lazy(&mixed),
        eager(&mixed),
        &format!(
            "FILTER (size > 1) | (size_agg < 3)\n  {grouped}\n    \
             SELECT [a AS size, b]\n      {DF}\n"
        ),
    );
}

#[test]
fn test_a_filter_on_a_count_stays() {
    let df = df();
    let p = col("b_count").gt(lit(1));
    let eager = df
        .group_by("c")
        .and_then(|g| g.count("b"))
        .and_then(|d| d.filter(p.clone()));
    let kept = eager.as_ref().unwrap().shape().0;
    let groups = df.group_by("c").unwrap().size().unwrap().shape().0;
    assert!(0 < kept && kept < groups, "{kept} of {groups} groups kept");
    assert_pushed(
        &df.lazy().group_by("c").count("b").filter(p.clone()),
        eager,
        &format!("FILTER b_count > 1\n  AGGREGATE BY [c] [count(b)]\n    {DF}\n"),
    );
    // An input column already named `v_count`: the filter reads the count.
    let df = DataFrame::new(vec![
        Series::from("k", vec!["x", "y", "x"]),
        Series::from("v", vec![Some(1.0), None, Some(2.0)]),
        Series::from("v_count", vec![0i64, 9, 0]),
    ])
    .unwrap();
    let p = col("v_count").gt(lit(1));
    let eager = df
        .group_by("k")
        .and_then(|g| g.count("v"))
        .and_then(|d| d.filter(p.clone()));
    let out = eager.as_ref().unwrap();
    assert_eq!(out.column_names(), ["k", "v_count"]);
    assert_eq!(out.shape().0, 1);
    assert_eq!(out.row(0).unwrap(), ["x", "2"]);
    assert_pushed(
        &df.lazy().group_by("k").count("v").filter(p.clone()),
        eager,
        "FILTER v_count > 1\n  AGGREGATE BY [k] [count(v)]\n    DATAFRAME [k, v, v_count] (3 rows)\n",
    );
}

// Keys `k` (two groups) and an `i64` value column whose sum overflows in
// group "x".
fn overflowing() -> DataFrame {
    DataFrame::new(vec![
        Series::from("k", vec!["x", "y", "x"]),
        Series::from("v", vec![i64::MAX, 5, 1]),
        Series::from("f", vec![0.5, 1.5, 2.5]),
    ])
    .unwrap()
}

#[test]
fn test_a_group_by_that_may_fail_stops_the_filter() {
    let df = overflowing();
    let p = col("k").eq(lit("y"));
    // The sum overflows in group "x", which the filter would remove.
    let lf = df.lazy().group_by("k").sum("v").filter(p.clone());
    let eager = df
        .group_by("k")
        .and_then(|g| g.sum("v"))
        .and_then(|d| d.filter(p.clone()));
    assert!(eager.is_err());
    let built = "DATAFRAME [k, v, f] (3 rows)";
    assert_pushed(
        &lf,
        eager,
        &format!("FILTER k == 'y'\n  AGGREGATE BY [k] [sum(v)]\n    {built}\n"),
    );
    // Even when no group overflows.
    let small = df.head(0);
    let lf = small.lazy().group_by("k").sum("v").filter(p.clone());
    let eager = small
        .group_by("k")
        .and_then(|g| g.sum("v"))
        .and_then(|d| d.filter(p.clone()));
    assert_pushed(
        &lf,
        eager,
        "FILTER k == 'y'\n  AGGREGATE BY [k] [sum(v)]\n    DATAFRAME [k, v, f] (0 rows)\n",
    );
    // A float sum cannot fail.
    let lf = df.lazy().group_by("k").sum("f").filter(p.clone());
    let eager = df
        .group_by("k")
        .and_then(|g| g.sum("f"))
        .and_then(|d| d.filter(p.clone()));
    assert_pushed(
        &lf,
        eager,
        &format!("AGGREGATE BY [k] [sum(f)]\n  FILTER k == 'y'\n    {built}\n"),
    );
}

// Keys `k` and a boolean column (with a null) to sum.
fn flags() -> DataFrame {
    DataFrame::new(vec![
        Series::from("k", vec!["x", "y", "x", "y"]),
        Series::from("b", vec![Some(true), Some(true), None, Some(false)]),
    ])
    .unwrap()
}

#[test]
fn test_a_filter_on_the_key_above_a_boolean_sum_matches_eager() {
    let p = col("k").eq(lit("y"));
    super::check_optimized(
        &flags().lazy().group_by("k").sum("b").filter(p.clone()),
        flags()
            .group_by("k")
            .and_then(|g| g.sum("b"))
            .and_then(|d| d.filter(p.clone())),
    );
}

#[test]
#[ignore = "M5: boolean sum pushdown not implemented yet"]
fn test_a_filter_on_the_key_moves_below_a_boolean_sum() {
    let df = flags();
    let p = col("k").eq(lit("y"));
    // Counting true values cannot overflow, so nothing stops the filter.
    assert_pushed(
        &df.lazy().group_by("k").sum("b").filter(p.clone()),
        df.group_by("k")
            .and_then(|g| g.sum("b"))
            .and_then(|d| d.filter(p.clone())),
        "AGGREGATE BY [k] [sum(b)]\n  FILTER k == 'y'\n    DATAFRAME [k, b] (4 rows)\n",
    );
}

#[test]
fn test_group_by_pushdown_matches_eager_for_every_key_dtype() {
    let cases = [
        ("i32", col("i32").gt(lit(0))),
        ("u8", col("u8").is_in([1, 2])),
        ("s", col("s").starts_with("PROMO") | col("s").is_null()),
        ("b", col("b")),
        ("d", col("d").gt(lit_date(1994, 8, 25))),
    ];
    for (key, p) in cases {
        for dropna in [false, true] {
            let options = GroupByOptions::new().dropna(dropna);
            let aggs = [AggExpr::mean("i32"), AggExpr::sum("f64"), AggExpr::size()];
            let lazy = |df: &DataFrame| {
                df.lazy()
                    .group_by_with(&[key], options)
                    .agg(&aggs)
                    .filter(p.clone())
            };
            let eager = |df: &DataFrame| {
                df.group_by_with(&[key], options)
                    .and_then(|g| g.agg(&aggs))
                    .and_then(|d| d.filter(p.clone()))
            };
            let plan = pushed(&lazy(&super::fixture()));
            assert!(plan.starts_with("AGGREGATE"), "{key}: {plan}");
            check_all_optimized(lazy, eager);
        }
    }
}
