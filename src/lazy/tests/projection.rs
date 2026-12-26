//! Projection pushdown: every node carries only the columns its consumers
//! need. Plans are printed with this rule alone, so later rules do not
//! change the expected text; results are checked under every setting.

use super::{assert_rewritten_by, check_optimized, rewritten_by};
use crate::lazy::{LazyFrame, OptimizeOptions};
use crate::{AggExpr, DataFrame, Series, col, lit};
use arrow::array::Date32Array;
use std::sync::Arc;

pub(super) fn df() -> DataFrame {
    let dates = Date32Array::from(vec![Some(9000), None, Some(9100), Some(9000)]);
    DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 3, 4]),
        Series::from("b", vec![Some(0.5), None, Some(-0.0), Some(f64::NAN)]),
        Series::from("c", vec![Some("x"), Some("y"), Some("x"), None]),
        Series::new("d", Arc::new(dates)).with_date_format("DD/MM/YYYY"),
    ])
    .unwrap()
}

fn right() -> DataFrame {
    DataFrame::new(vec![
        Series::from("k", vec![2i32, 4, 4]),
        Series::from("v", vec![1.5, 2.5, 3.5]),
        Series::from("w", vec!["x", "z", "x"]),
    ])
    .unwrap()
}

const PROJECTION: OptimizeOptions = OptimizeOptions::none().projection_pushdown(true);

// The plan `lf` runs with projection pushdown alone.
pub(super) fn pruned(lf: &LazyFrame) -> String {
    rewritten_by(PROJECTION, lf)
}

// Asserts the pruned plan's text, and that every setting gives `eager`.
#[track_caller]
pub(super) fn assert_pruned(
    lf: &LazyFrame,
    eager: Result<DataFrame, crate::RusticFramesError>,
    expected: &str,
) {
    assert_rewritten_by(PROJECTION, lf, eager, expected);
}

#[test]
fn test_a_frame_source_keeps_only_the_needed_columns() {
    let df = df();
    for df in [df.clone(), df.head(1), df.head(0)] {
        let rows = df.shape().0;
        let s = if rows == 1 { "" } else { "s" };
        assert_pruned(
            &df.lazy().select([col("d"), col("a")]),
            df.select([col("d"), col("a")]),
            &format!("SELECT [d, a]\n  DATAFRAME [a, d] ({rows} row{s})\n"),
        );
    }
    // Every column needed: nothing changes.
    let lf = df.lazy().filter(col("a").gt(lit(1)));
    assert_eq!(pruned(&lf), lf.explain());
    let lf = df.lazy().with_columns([(col("b") * lit(2.0)).alias("e")]);
    assert_eq!(pruned(&lf), lf.explain());
}

#[test]
fn test_filter_sort_top_k_and_head_need_their_own_columns() {
    let df = df();
    assert_pruned(
        &df.lazy().filter(col("b").gt(lit(0.0))).select([col("a")]),
        df.filter(col("b").gt(lit(0.0)))
            .and_then(|d| d.select([col("a")])),
        "SELECT [a]\n  FILTER b > 0.0\n    DATAFRAME [a, b] (4 rows)\n",
    );
    assert_pruned(
        &df.lazy().sort_by_desc("c").head(2).select([col("a")]),
        df.sort_by_desc("c")
            .and_then(|d| d.head(2).select([col("a")])),
        "SELECT [a]\n  HEAD 2\n    SORT BY [c DESC]\n      DATAFRAME [a, c] (4 rows)\n",
    );
    let by = [("b", true), ("d", false)];
    assert_pruned(
        &df.lazy().top_k(&by, 2).select([col("c")]),
        df.top_k(&by, 2).and_then(|d| d.select([col("c")])),
        "SELECT [c]\n  TOP_K 2 BY [b ASC, d DESC]\n    DATAFRAME [b, c, d] (4 rows)\n",
    );
}

#[test]
fn test_identity_selects_are_removed() {
    let df = df();
    // Exactly the input's columns, in order: gone.
    assert_pruned(
        &df.lazy().select([col("a"), col("c")]),
        df.select([col("a"), col("c")]),
        "DATAFRAME [a, c] (4 rows)\n",
    );
    let all = [col("a"), col("b"), col("c"), col("d")];
    assert_pruned(
        &df.lazy().select(all.clone()),
        df.select(all),
        "DATAFRAME [a, b, c, d] (4 rows)\n",
    );
    // Another order, or an alias, is not an identity.
    assert_pruned(
        &df.lazy().select([col("c"), col("a")]),
        df.select([col("c"), col("a")]),
        "SELECT [c, a]\n  DATAFRAME [a, c] (4 rows)\n",
    );
    assert_pruned(
        &df.lazy().select([col("a").alias("a")]),
        df.select([col("a").alias("a")]),
        "SELECT [a AS a]\n  DATAFRAME [a] (4 rows)\n",
    );
    // A bare column nobody reads is dropped from a select, which can
    // make it an identity.
    assert_pruned(
        &df.lazy()
            .select([col("a"), col("b"), col("c")])
            .filter(col("a").gt(lit(1)))
            .select([col("a"), col("b")]),
        df.select([col("a"), col("b"), col("c")])
            .and_then(|d| d.filter(col("a").gt(lit(1))))
            .and_then(|d| d.select([col("a"), col("b")])),
        "FILTER a > 1\n  DATAFRAME [a, b] (4 rows)\n",
    );
    assert_pruned(
        &df.lazy()
            .select([col("c"), col("a"), col("b")])
            .select([col("b") * lit(2.0)]),
        df.select([col("c"), col("a"), col("b")])
            .and_then(|d| d.select([col("b") * lit(2.0)])),
        "SELECT [b * 2.0]\n  DATAFRAME [b] (4 rows)\n",
    );
}

#[test]
fn test_with_columns_keeps_replaced_columns_in_place() {
    let df = df();
    let exprs = [
        (col("a") * lit(10)).alias("a"),
        (col("b") * lit(2.0)).alias("e"),
    ];
    assert_pruned(
        &df.lazy()
            .with_columns(exprs.clone())
            .select([col("e"), col("a")]),
        df.with_columns(exprs)
            .and_then(|d| d.select([col("e"), col("a")])),
        "SELECT [e, a]\n  WITH_COLUMNS [a * 10 AS a, b * 2.0 AS e]\n    DATAFRAME [a, b] (4 rows)\n",
    );
    // Nobody reads the input's `a`, but it is replaced, so it stays where
    // the new `a` goes (without it `a` would move to the end).
    let replace = [(col("b") * lit(2.0)).alias("a")];
    assert_pruned(
        &df.lazy()
            .with_columns(replace.clone())
            .select([col("c"), col("a")]),
        df.with_columns(replace.clone())
            .and_then(|d| d.select([col("c"), col("a")])),
        "SELECT [c, a]\n  WITH_COLUMNS [b * 2.0 AS a]\n    DATAFRAME [a, b, c] (4 rows)\n",
    );
    // At the root the column order is the result's.
    let lf = df.lazy().with_columns(replace.clone()).head(2);
    assert_eq!(pruned(&lf), lf.explain());
    check_optimized(&lf, df.with_columns(replace).map(|d| d.head(2)));
}

#[test]
fn test_an_unused_failing_expression_still_runs_on_its_columns() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, i32::MAX]),
        Series::from("b", vec![0.5, 1.5]),
        Series::from("c", vec!["x", "y"]),
    ])
    .unwrap();
    let overflow = [(col("a") + lit(1)).alias("x")];
    let eager = df.with_columns(overflow.clone());
    assert!(matches!(
        eager,
        Err(crate::RusticFramesError::ArithmeticOverflow(_))
    ));
    assert_pruned(
        &df.lazy().with_columns(overflow.clone()).select([col("b")]),
        eager,
        "SELECT [b]\n  WITH_COLUMNS [a + 1 AS x]\n    DATAFRAME [a, b] (2 rows)\n",
    );
}

#[test]
fn test_group_by_needs_its_keys_and_aggregated_columns() {
    let df = df();
    assert_pruned(
        &df.lazy().group_by("c").sum("b"),
        df.group_by("c").and_then(|g| g.sum("b")),
        "AGGREGATE BY [c] [sum(b)]\n  DATAFRAME [b, c] (4 rows)\n",
    );
    assert_pruned(
        &df.lazy().group_by_columns(&["d", "a"]).size(),
        df.group_by_columns(&["d", "a"]).and_then(|g| g.size()),
        "AGGREGATE BY [d, a] [size()]\n  DATAFRAME [a, d] (4 rows)\n",
    );
    let aggs = [AggExpr::mean("b"), AggExpr::max("a")];
    assert_pruned(
        &df.lazy().group_by("c").agg(&aggs).select([col("c")]),
        df.group_by("c")
            .and_then(|g| g.agg(&aggs))
            .and_then(|d| d.select([col("c")])),
        "SELECT [c]\n  AGGREGATE BY [c] [mean(b), max(a)]\n    DATAFRAME [a, b, c] (4 rows)\n",
    );
}

#[test]
fn test_count_needs_its_column() {
    let df = df();
    assert_pruned(
        &df.lazy().group_by("c").count("b"),
        df.group_by("c").and_then(|g| g.count("b")),
        "AGGREGATE BY [c] [count(b)]\n  DATAFRAME [b, c] (4 rows)\n",
    );
    // Every mode reads the column, which must exist.
    let all = [
        AggExpr::count_with("a", crate::CountMode::All),
        AggExpr::size(),
    ];
    assert_pruned(
        &df.lazy().group_by("d").agg(&all),
        df.group_by("d").and_then(|g| g.agg(&all)),
        "AGGREGATE BY [d] [count(a, mode=all), size()]\n  DATAFRAME [a, d] (4 rows)\n",
    );
}

#[test]
fn test_an_input_named_like_the_count_is_not_needed() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["x", "y", "x"]),
        Series::from("v", vec![Some(1.0), None, Some(2.0)]),
        Series::from("v_count", vec![7i64, 8, 9]),
    ])
    .unwrap();
    assert_pruned(
        &df.lazy().group_by("k").count("v"),
        df.group_by("k").and_then(|g| g.count("v")),
        "AGGREGATE BY [k] [count(v)]\n  DATAFRAME [k, v] (3 rows)\n",
    );
}

#[test]
fn test_joins_prune_both_sides() {
    let (df, right) = (df(), right());
    let lazies = [
        ("INNER", LazyFrame::join_inner as fn(&_, &_, &_, &_) -> _),
        ("LEFT", LazyFrame::join_left),
        ("OUTER", LazyFrame::join_outer),
    ];
    let eagers = [
        DataFrame::join_inner as fn(&_, &_, &_, &_) -> _,
        DataFrame::join_left,
        DataFrame::join_outer,
    ];
    for ((how, lazy), eager) in lazies.into_iter().zip(eagers) {
        assert_pruned(
            &lazy(&df.lazy(), &right.lazy(), "a", "k").select([col("c"), col("v")]),
            eager(&df, &right, "a", "k").and_then(|d| d.select([col("c"), col("v")])),
            &format!(
                "SELECT [c, v]\n  JOIN {how} ON [a = k]\n    \
                 DATAFRAME [a, c] (4 rows)\n    DATAFRAME [k, v] (3 rows)\n"
            ),
        );
    }
    // Several keys, all kept even when nobody reads them.
    assert_pruned(
        &df.lazy()
            .join_inner_on(&right.lazy(), &["a", "c"], &["k", "w"])
            .select([col("d")]),
        df.join_inner_on(&right, &["a", "c"], &["k", "w"])
            .and_then(|d| d.select([col("d")])),
        "SELECT [d]\n  JOIN INNER ON [a = k, c = w]\n    \
         DATAFRAME [a, c, d] (4 rows)\n    DATAFRAME [k, w] (3 rows)\n",
    );
    // A self-join: the shared source is pruned for each use.
    let lf = df.lazy();
    assert_pruned(
        &lf.join_inner(&lf, "a", "a")
            .select([col("b"), col("b_right")]),
        df.join_inner(&df, "a", "a")
            .and_then(|d| d.select([col("b"), col("b_right")])),
        "SELECT [b, b_right]\n  JOIN INNER ON [a = a]\n    \
         DATAFRAME [a, b] (4 rows)\n    DATAFRAME [a, b] (4 rows)\n",
    );
}

#[test]
fn test_a_join_is_not_pruned_where_that_would_rename_a_column() {
    // The right `v` is `v_right` because the left side has a `v`.
    let left = DataFrame::new(vec![
        Series::from("a", vec![2i32, 3, 4, 4]),
        Series::from("v", vec![0.0, 1.0, 2.0, 3.0]),
        Series::from("b", vec![true, false, true, false]),
    ])
    .unwrap();
    let right = right();
    let join = || left.lazy().join_inner(&right.lazy(), "a", "k");
    let eager = || left.join_inner(&right, "a", "k");
    // Without the left `v` the right one would be named `v`: no pruning.
    assert_pruned(
        &join().select([col("a"), col("v_right")]),
        eager().and_then(|d| d.select([col("a"), col("v_right")])),
        "SELECT [a, v_right]\n  JOIN INNER ON [a = k]\n    \
         DATAFRAME [a, v, b] (4 rows)\n    DATAFRAME [k, v, w] (3 rows)\n",
    );
    // With both needed, the names are safe.
    assert_pruned(
        &join().select([col("v"), col("v_right")]),
        eager().and_then(|d| d.select([col("v"), col("v_right")])),
        "SELECT [v, v_right]\n  JOIN INNER ON [a = k]\n    \
         DATAFRAME [a, v] (4 rows)\n    DATAFRAME [k, v] (3 rows)\n",
    );
    // `_right2`: the left side has `v` and `v_right`.
    let left2 = left.with_columns([col("v").alias("v_right")]).unwrap();
    assert_pruned(
        &left2
            .lazy()
            .join_inner(&right.lazy(), "a", "k")
            .select([col("a"), col("v_right2")]),
        left2
            .join_inner(&right, "a", "k")
            .and_then(|d| d.select([col("a"), col("v_right2")])),
        "SELECT [a, v_right2]\n  JOIN INNER ON [a = k]\n    \
         DATAFRAME [a, v, b, v_right] (4 rows)\n    DATAFRAME [k, v, w] (3 rows)\n",
    );
}

#[test]
fn test_concat_inputs_give_exactly_the_needed_columns() {
    let df = df();
    // The filter needs `a` too, so its input gets a select of `b`.
    assert_pruned(
        &LazyFrame::concat(&[df.lazy(), df.lazy().filter(col("a").gt(lit(1)))]).select([col("b")]),
        df.filter(col("a").gt(lit(1)))
            .and_then(|f| DataFrame::concat(&[df.clone(), f]))
            .and_then(|d| d.select([col("b")])),
        "CONCAT\n  DATAFRAME [b] (4 rows)\n  SELECT [b]\n    \
         FILTER a > 1\n      DATAFRAME [a, b] (4 rows)\n",
    );
    let bump = [(col("a") + lit(1)).alias("a")];
    assert_pruned(
        &LazyFrame::concat(&[df.lazy(), df.lazy().with_columns(bump.clone())]).select([col("c")]),
        df.with_columns(bump)
            .and_then(|w| DataFrame::concat(&[df.clone(), w]))
            .and_then(|d| d.select([col("c")])),
        "CONCAT\n  DATAFRAME [c] (4 rows)\n  SELECT [c]\n    \
         WITH_COLUMNS [a + 1 AS a]\n      DATAFRAME [a, c] (4 rows)\n",
    );
    // Inputs with their columns in another order keep that order.
    let reordered = [col("d"), col("c"), col("b"), col("a")];
    assert_pruned(
        &LazyFrame::concat(&[df.lazy(), df.lazy().select(reordered.clone())])
            .select([col("a"), col("c")]),
        df.select(reordered)
            .and_then(|r| DataFrame::concat(&[df.clone(), r]))
            .and_then(|d| d.select([col("a"), col("c")])),
        "CONCAT\n  DATAFRAME [a, c] (4 rows)\n  SELECT [c, a]\n    DATAFRAME [a, c] (4 rows)\n",
    );
}

#[test]
fn test_a_source_needed_only_for_its_row_count_keeps_its_first_column() {
    let (df, right) = (df(), right());
    for df in [df.clone(), df.head(1), df.head(0)] {
        let rows = df.shape().0;
        let s = if rows == 1 { "" } else { "s" };
        assert_pruned(
            &df.lazy().select([lit(1).alias("one")]),
            df.select([lit(1).alias("one")]),
            &format!("SELECT [1 AS one]\n  DATAFRAME [a] ({rows} row{s})\n"),
        );
    }
    assert_pruned(
        &df.lazy().filter(lit(true)).select([lit("z")]),
        df.filter(lit(true)).and_then(|d| d.select([lit("z")])),
        "SELECT ['z']\n  FILTER true\n    DATAFRAME [a] (4 rows)\n",
    );
    assert_pruned(
        &LazyFrame::concat(&[df.lazy(), df.lazy().head(2)]).select([lit(0.5)]),
        DataFrame::concat(&[df.clone(), df.head(2)]).and_then(|d| d.select([lit(0.5)])),
        "SELECT [0.5]\n  CONCAT\n    DATAFRAME [a] (4 rows)\n    HEAD 2\n      \
         DATAFRAME [a] (4 rows)\n",
    );
    assert_pruned(
        &df.lazy()
            .join_inner(&right.lazy(), "a", "k")
            .select([lit(1)]),
        df.join_inner(&right, "a", "k")
            .and_then(|d| d.select([lit(1)])),
        "SELECT [1]\n  JOIN INNER ON [a = k]\n    DATAFRAME [a] (4 rows)\n    \
         DATAFRAME [k] (3 rows)\n",
    );
}

// TPC-H Q3's shape over in-memory tables: three filtered sources, two
// joins, a computed revenue, a group-by, then sort and head.
#[test]
fn test_tpch_q3_shape_reads_only_the_needed_columns() {
    let customer = DataFrame::new(vec![
        Series::from("c_custkey", vec![1i64, 2, 3]),
        Series::from("c_name", vec!["ann", "bob", "cy"]),
        Series::from("c_mktsegment", vec!["BUILDING", "AUTO", "BUILDING"]),
        Series::from("c_acctbal", vec![10.0, 20.0, 30.0]),
    ])
    .unwrap();
    let orders = DataFrame::new(vec![
        Series::from("o_orderkey", vec![10i64, 11, 12, 13]),
        Series::from("o_custkey", vec![1i64, 3, 2, 1]),
        Series::from("o_orderdate", vec![5i32, 7, 6, 9]),
        Series::from("o_shippriority", vec![0i32, 1, 0, 0]),
        Series::from("o_comment", vec!["a", "b", "c", "d"]),
    ])
    .unwrap();
    let lineitem = DataFrame::new(vec![
        Series::from("l_orderkey", vec![10i64, 10, 11, 13, 12]),
        Series::from("l_quantity", vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        Series::from("l_extendedprice", vec![100.0, 200.0, 300.0, 400.0, 500.0]),
        Series::from("l_discount", vec![0.1, 0.0, 0.05, 0.2, 0.0]),
        Series::from("l_shipdate", vec![9i32, 6, 9, 10, 8]),
    ])
    .unwrap();
    let revenue = (col("l_extendedprice") * (lit(1.0) - col("l_discount"))).alias("revenue");
    let keys = ["o_orderkey", "o_orderdate", "o_shippriority"];
    let by = [("revenue_sum", false), ("o_orderdate", true)];
    let lf = customer
        .lazy()
        .filter(col("c_mktsegment").eq(lit("BUILDING")))
        .join_inner(
            &orders.lazy().filter(col("o_orderdate").lt(lit(8))),
            "c_custkey",
            "o_custkey",
        )
        .join_inner(
            &lineitem.lazy().filter(col("l_shipdate").gt(lit(7))),
            "o_orderkey",
            "l_orderkey",
        )
        .with_columns([revenue.clone()])
        .group_by_columns(&keys)
        .sum("revenue")
        .sort_by_columns(&by)
        .head(10);
    let eager = customer
        .filter(col("c_mktsegment").eq(lit("BUILDING")))
        .and_then(|c| {
            c.join_inner(
                &orders.filter(col("o_orderdate").lt(lit(8)))?,
                "c_custkey",
                "o_custkey",
            )
        })
        .and_then(|co| {
            co.join_inner(
                &lineitem.filter(col("l_shipdate").gt(lit(7)))?,
                "o_orderkey",
                "l_orderkey",
            )
        })
        .and_then(|j| j.with_columns([revenue]))
        .and_then(|j| j.group_by_columns(&keys)?.sum("revenue"))
        .and_then(|g| g.sort_by_columns(&by))
        .map(|s| s.head(10));
    assert_pruned(
        &lf,
        eager,
        "HEAD 10\n\
         \x20 SORT BY [revenue_sum DESC, o_orderdate ASC]\n\
         \x20   AGGREGATE BY [o_orderkey, o_orderdate, o_shippriority] [sum(revenue)]\n\
         \x20     WITH_COLUMNS [l_extendedprice * (1.0 - l_discount) AS revenue]\n\
         \x20       JOIN INNER ON [o_orderkey = l_orderkey]\n\
         \x20         JOIN INNER ON [c_custkey = o_custkey]\n\
         \x20           FILTER c_mktsegment == 'BUILDING'\n\
         \x20             DATAFRAME [c_custkey, c_mktsegment] (3 rows)\n\
         \x20           FILTER o_orderdate < 8\n\
         \x20             DATAFRAME [o_orderkey, o_custkey, o_orderdate, o_shippriority] (4 rows)\n\
         \x20         FILTER l_shipdate > 7\n\
         \x20           DATAFRAME [l_orderkey, l_extendedprice, l_discount, l_shipdate] (5 rows)\n",
    );
}
