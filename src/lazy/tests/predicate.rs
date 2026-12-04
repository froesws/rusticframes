//! Predicate pushdown through `select_exprs`, `with_columns`, sorts and
//! other filters. Plans are printed with this rule alone, so other rules
//! do not change the expected text; results are checked under every
//! setting.

use super::{check_all_optimized, check_optimized, on_small_stack, within};
use crate::lazy::plan::LogicalPlan;
use crate::lazy::{LazyFrame, OptimizeOptions};
use crate::{DataFrame, Expr, RusticFramesError, Series, col, lit, lit_date};
use arrow::array::Date32Array;
use std::sync::Arc;

pub(super) fn df() -> DataFrame {
    let dates = Date32Array::from(vec![Some(9000), None, Some(9100), Some(9000), Some(8000)]);
    DataFrame::new(vec![
        Series::from(
            "a",
            vec![Some(3i32), Some(1), None, Some(i32::MAX), Some(2)],
        ),
        Series::from(
            "b",
            vec![Some(0.5), None, Some(f64::NAN), Some(-0.0), Some(7.5)],
        ),
        Series::from("c", vec![Some("x"), Some("y"), Some("x"), None, Some("x")]),
        Series::new("d", Arc::new(dates)).with_date_format("DD/MM/YYYY"),
    ])
    .unwrap()
}

// The plan `lf` runs with predicate pushdown alone.
pub(super) fn pushed(lf: &LazyFrame) -> String {
    lf.explain_optimized_with(OptimizeOptions::none().predicate_pushdown(true))
        .unwrap()
}

// Asserts the pushed-down plan's text, and that every setting gives
// `eager`.
#[track_caller]
pub(super) fn assert_pushed(
    lf: &LazyFrame,
    eager: Result<DataFrame, RusticFramesError>,
    expected: &str,
) {
    assert_eq!(pushed(lf), expected, "plan as built:\n{}", lf.explain());
    check_optimized(lf, eager);
}

const DF: &str = "DATAFRAME [a, b, c, d] (5 rows)";

#[test]
fn test_a_filter_moves_below_a_sort() {
    let df = df();
    let p = col("b").gt(lit(0.0));
    assert_pushed(
        &df.lazy().sort_by_desc("c").filter(p.clone()),
        df.sort_by_desc("c").and_then(|d| d.filter(p.clone())),
        &format!("SORT BY [c DESC]\n  FILTER b > 0.0\n    {DF}\n"),
    );
    // Through several sorts; a predicate without columns too.
    let by = [("b", false), ("a", true)];
    let lf = df
        .lazy()
        .sort_by_asc("a")
        .sort_by_columns(&by)
        .filter(lit(false));
    assert_pushed(
        &lf,
        df.sort_by_asc("a")
            .and_then(|d| d.sort_by_columns(&by))
            .and_then(|d| d.filter(lit(false))),
        &format!("SORT BY [b DESC, a ASC]\n  SORT BY [a ASC]\n    FILTER false\n      {DF}\n"),
    );
    // Every dtype, nulls, NaN and -0.0 under every sort option.
    for options in [
        crate::SortOptions::new(),
        crate::SortOptions::new()
            .nulls_last(false)
            .nan_is_null(false),
    ] {
        let by = [("f64", true), ("s", false)];
        let p = col("f64").neq(lit(0.0)) | col("d").gt(lit_date(1994, 8, 25));
        check_all_optimized(
            |df| {
                df.lazy()
                    .sort_by_columns_with(&by, options)
                    .filter(p.clone())
            },
            |df| {
                df.sort_by_columns_with(&by, options)
                    .and_then(|d| d.filter(p.clone()))
            },
        );
    }
}

#[test]
fn test_filters_pass_each_other_in_order() {
    let df = df();
    let (p, q) = (col("b").gt(lit(0.0)), col("c").eq(lit("x")));
    // Both below the sort, the first applied lowest, still two filters
    // (merging them is another rule).
    assert_pushed(
        &df.lazy()
            .sort_by_asc("a")
            .filter(p.clone())
            .filter(q.clone()),
        df.sort_by_asc("a")
            .and_then(|d| d.filter(p.clone()))
            .and_then(|d| d.filter(q.clone())),
        &format!("SORT BY [a ASC]\n  FILTER c == 'x'\n    FILTER b > 0.0\n      {DF}\n"),
    );
}

#[test]
fn test_a_filter_that_may_fail_stays_and_stops_the_others() {
    let df = df();
    let p = col("b").gt(lit(0.0));
    let q = col("d").is_not_null();
    // `a + 1` overflows on the row with `i32::MAX`, whose `b` is -0.0:
    // below `p`, it would not fail.
    let f = (col("a") + lit(1)).gt(lit(0));
    let lf = df
        .lazy()
        .sort_by_asc("c")
        .filter(q.clone())
        .filter(f.clone())
        .filter(p.clone());
    let eager = df
        .sort_by_asc("c")
        .and_then(|d| d.filter(q.clone()))
        .and_then(|d| d.filter(f.clone()))
        .and_then(|d| d.filter(p.clone()));
    assert!(
        matches!(eager, Err(RusticFramesError::ArithmeticOverflow(_))),
        "{eager:?}"
    );
    assert_pushed(
        &lf,
        eager,
        &format!(
            "FILTER b > 0.0\n  FILTER (a + 1) > 0\n    SORT BY [c ASC]\n      \
             FILTER d is not null\n        {DF}\n"
        ),
    );
    // `%` may divide by zero: it stays too, and keeps `p` above it.
    let rem = (lit(7) % col("a")).eq(lit(1));
    let lf = df
        .lazy()
        .sort_by_asc("c")
        .filter(rem.clone())
        .filter(p.clone());
    assert_pushed(
        &lf,
        df.sort_by_asc("c")
            .and_then(|d| d.filter(rem.clone()))
            .and_then(|d| d.filter(p.clone())),
        &format!("FILTER b > 0.0\n  FILTER (7 % a) == 1\n    SORT BY [c ASC]\n      {DF}\n"),
    );
    // Float arithmetic cannot fail: it moves.
    let float = (col("b") * lit(2.0)).lt(lit(3.0));
    assert_pushed(
        &df.lazy().sort_by_asc("c").filter(float.clone()),
        df.sort_by_asc("c").and_then(|d| d.filter(float.clone())),
        &format!("SORT BY [c ASC]\n  FILTER (b * 2.0) < 3.0\n    {DF}\n"),
    );
}

#[test]
fn test_a_filter_passes_bare_and_renamed_columns_of_a_select() {
    let df = df();
    let exprs = || [col("a"), col("b").alias("x"), col("c")];
    let p = col("x").gt(lit(0.0)) & col("c").eq(lit("x"));
    assert_pushed(
        &df.lazy().select_exprs(exprs()).filter(p.clone()),
        df.select_exprs(exprs()).and_then(|d| d.filter(p.clone())),
        &format!("SELECT [a, b AS x, c]\n  FILTER (b > 0.0) & (c == 'x')\n    {DF}\n"),
    );
    // Swapped names follow the column, not the name.
    let swap = || [col("a").alias("b"), col("b").alias("a")];
    let p = col("a").lt(lit(1.0)) | col("b").eq(lit(2));
    assert_pushed(
        &df.lazy().select_exprs(swap()).filter(p.clone()),
        df.select_exprs(swap()).and_then(|d| d.filter(p.clone())),
        &format!("SELECT [a AS b, b AS a]\n  FILTER (b < 1.0) | (a == 2)\n    {DF}\n"),
    );
    // Through a chain of selects, renamed twice, and a sort.
    let lf = df
        .lazy()
        .select_exprs([col("d"), col("b")])
        .sort_by_asc("b")
        .select_exprs([col("d").alias("day")])
        .filter(col("day").gt(lit_date(1994, 8, 1)));
    assert_pushed(
        &lf,
        df.select_exprs([col("d"), col("b")])
            .and_then(|d| d.sort_by_asc("b"))
            .and_then(|d| d.select_exprs([col("d").alias("day")]))
            .and_then(|d| d.filter(col("day").gt(lit_date(1994, 8, 1)))),
        &format!(
            "SELECT [d AS day]\n  SORT BY [b ASC]\n    SELECT [d, b]\n      \
             FILTER d > 1994-08-01\n        {DF}\n"
        ),
    );
}

#[test]
fn test_a_filter_on_a_computed_column_stays_above_a_select() {
    let df = df();
    let exprs = || [col("a"), (col("b") * lit(2.0)).alias("y")];
    // `y` is computed: the filter stays.
    let p = col("y").gt(lit(1.0));
    assert_pushed(
        &df.lazy().select_exprs(exprs()).filter(p.clone()),
        df.select_exprs(exprs()).and_then(|d| d.filter(p.clone())),
        &format!("FILTER y > 1.0\n  SELECT [a, b * 2.0 AS y]\n    {DF}\n"),
    );
    // Mixed: one predicate passes, the other stays, in their order.
    let q = col("a").gt(lit(1));
    assert_pushed(
        &df.lazy()
            .select_exprs(exprs())
            .filter(p.clone())
            .filter(q.clone()),
        df.select_exprs(exprs())
            .and_then(|d| d.filter(p.clone()))
            .and_then(|d| d.filter(q.clone())),
        &format!("FILTER y > 1.0\n  SELECT [a, b * 2.0 AS y]\n    FILTER a > 1\n      {DF}\n"),
    );
    // An expression that may fail keeps every filter above the select,
    // and its overflow (at the row `a > 3` removes) is still raised.
    let exprs = || [col("a"), (col("a") + lit(1)).alias("y")];
    let q = col("a").lt(lit(3));
    let eager = df.select_exprs(exprs()).and_then(|d| d.filter(q.clone()));
    assert!(
        matches!(eager, Err(RusticFramesError::ArithmeticOverflow(_))),
        "{eager:?}"
    );
    assert_pushed(
        &df.lazy().select_exprs(exprs()).filter(q.clone()),
        eager,
        &format!("FILTER a < 3\n  SELECT [a, a + 1 AS y]\n    {DF}\n"),
    );
}

#[test]
fn test_a_filter_passes_with_columns_that_it_does_not_read() {
    let df = df();
    let new = || [(col("b") * lit(2.0)).alias("e"), col("c").alias("f")];
    let p = col("a").gt(lit(1)) & col("d").is_not_null();
    assert_pushed(
        &df.lazy().with_columns(new()).filter(p.clone()),
        df.with_columns(new()).and_then(|d| d.filter(p.clone())),
        &format!(
            "WITH_COLUMNS [b * 2.0 AS e, c AS f]\n  FILTER (a > 1) & d is not null\n    {DF}\n"
        ),
    );
    // A produced column, new or replacing an input column, keeps the
    // filter above.
    for p in [col("e").gt(lit(0.0)), col("f").eq(lit("x"))] {
        assert_pushed(
            &df.lazy().with_columns(new()).filter(p.clone()),
            df.with_columns(new()).and_then(|d| d.filter(p.clone())),
            &format!("FILTER {p}\n  WITH_COLUMNS [b * 2.0 AS e, c AS f]\n    {DF}\n"),
        );
    }
    let replace = || [(col("b") * lit(2.0)).alias("b")];
    let p = col("b").gt(lit(1.0));
    assert_pushed(
        &df.lazy().with_columns(replace()).filter(p.clone()),
        df.with_columns(replace()).and_then(|d| d.filter(p.clone())),
        &format!("FILTER b > 1.0\n  WITH_COLUMNS [b * 2.0 AS b]\n    {DF}\n"),
    );
}

#[test]
fn test_with_columns_that_may_fail_keeps_its_rows() {
    let df = df();
    // `a * 2` overflows on the row with `i32::MAX`, which `b > 0.0`
    // removes: the plan as built fails there, and so must every
    // optimized plan, with the same row in the message.
    let new = || [(col("a") * lit(2)).alias("e")];
    let p = col("b").gt(lit(0.0));
    let eager = df.with_columns(new()).and_then(|d| d.filter(p.clone()));
    assert!(
        matches!(eager, Err(RusticFramesError::ArithmeticOverflow(_))),
        "{eager:?}"
    );
    assert_pushed(
        &df.lazy().with_columns(new()).filter(p.clone()),
        eager,
        &format!("FILTER b > 0.0\n  WITH_COLUMNS [a * 2 AS e]\n    {DF}\n"),
    );
    // `%` too, even where it would not fail.
    let new = || [(col("a") % lit(2)).alias("e")];
    let p = col("b").gt(lit(0.0));
    assert_pushed(
        &df.lazy().with_columns(new()).filter(p.clone()),
        df.with_columns(new()).and_then(|d| d.filter(p.clone())),
        &format!("FILTER b > 0.0\n  WITH_COLUMNS [a % 2 AS e]\n    {DF}\n"),
    );
    // Next to an expression that cannot fail, the same filter moves.
    let new = || [(col("b") * lit(2.0)).alias("e")];
    assert_pushed(
        &df.lazy().with_columns(new()).filter(p.clone()),
        df.with_columns(new()).and_then(|d| d.filter(p.clone())),
        &format!("WITH_COLUMNS [b * 2.0 AS e]\n  FILTER b > 0.0\n    {DF}\n"),
    );
}

#[test]
fn test_head_and_top_k_stop_every_filter() {
    let df = df();
    let p = col("b").gt(lit(0.0));
    // Filtering first would keep other rows.
    assert_pushed(
        &df.lazy().head(3).filter(p.clone()),
        df.head(3).filter(p.clone()),
        &format!("FILTER b > 0.0\n  HEAD 3\n    {DF}\n"),
    );
    let by = [("a", false)];
    assert_pushed(
        &df.lazy().top_k(&by, 2).filter(p.clone()),
        df.top_k(&by, 2).and_then(|d| d.filter(p.clone())),
        &format!("FILTER b > 0.0\n  TOP_K 2 BY [a DESC]\n    {DF}\n"),
    );
    // Below the head, it moves on.
    let lf = df
        .lazy()
        .sort_by_asc("a")
        .filter(col("c").is_not_null())
        .head(2)
        .filter(p.clone());
    assert_pushed(
        &lf,
        df.sort_by_asc("a")
            .and_then(|d| d.filter(col("c").is_not_null()))
            .and_then(|d| d.head(2).filter(p.clone())),
        &format!(
            "FILTER b > 0.0\n  HEAD 2\n    SORT BY [a ASC]\n      \
             FILTER c is not null\n        {DF}\n"
        ),
    );
}

#[test]
fn test_pushed_filters_keep_every_dtype_and_edge_case() {
    // Over the fixture, its first row and no rows.
    let exprs = || {
        [
            col("s").alias("name"),
            col("f64"),
            col("d").alias("day"),
            col("i64"),
            col("f32"),
        ]
    };
    let preds: Vec<Expr> = vec![
        col("name").starts_with("PROMO") | col("name").is_null(),
        col("f64").lt_eq(lit(0.0)),
        col("day").neq(lit_date(1994, 8, 25)),
        col("i64").is_in([10i64, 20]),
        col("f32").gt(lit(-1.0)) & col("w").gt(lit(0.0)),
    ];
    let lazy = |df: &DataFrame, p: &Expr| {
        df.lazy()
            .select_exprs(exprs())
            .with_columns([(col("f64") * lit(2.0)).alias("w")])
            .sort_by_desc("f64")
            .filter(p.clone())
    };
    let eager = |df: &DataFrame, p: &Expr| {
        df.select_exprs(exprs())
            .and_then(|d| d.with_columns([(col("f64") * lit(2.0)).alias("w")]))
            .and_then(|d| d.sort_by_desc("f64"))
            .and_then(|d| d.filter(p.clone()))
    };
    let fixture = super::fixture();
    let select = "SELECT [s AS name, f64, d AS day, i64, f32]";
    let source = "DATAFRAME [i32, i64, u8, f32, f64, s, b, d] (8 rows)";
    assert_eq!(
        pushed(&lazy(&fixture, &preds[1])),
        format!(
            "SORT BY [f64 DESC]\n  WITH_COLUMNS [f64 * 2.0 AS w]\n    {select}\n      \
             FILTER f64 <= 0.0\n        {source}\n"
        )
    );
    // `w` is computed: that predicate stops at `with_columns`.
    assert_eq!(
        pushed(&lazy(&fixture, &preds[4])),
        format!(
            "SORT BY [f64 DESC]\n  FILTER (f32 > -1.0) & (w > 0.0)\n    \
             WITH_COLUMNS [f64 * 2.0 AS w]\n      {select}\n        {source}\n"
        )
    );
    for p in &preds {
        assert!(eager(&fixture, p).is_ok(), "{p}");
        check_all_optimized(|df| lazy(df, p), |df| eager(df, p));
    }
}

#[test]
fn test_a_deep_chain_pushes_down_on_a_small_stack() {
    on_small_stack(|| {
        let df = df();
        // 50_000 sorts, each followed by a filter: every filter ends up
        // at the bottom.
        let mut lf = df.lazy();
        for i in 0..50_000 {
            lf = lf
                .sort_by_asc(if i % 2 == 0 { "a" } else { "c" })
                .filter(col("a").gt(lit(i64::from(i) - 50_000)));
        }
        let want = df
            .filter(col("a").is_not_null())
            .and_then(|d| d.sort_by_asc("a"))
            .and_then(|d| d.sort_by_asc("c"))
            .unwrap();
        let o = OptimizeOptions::none().predicate_pushdown(true);
        crate::test_util::assert_bit_identical(&lf.collect_with(o).unwrap(), &want);
        crate::test_util::assert_bit_identical(&lf.collect().unwrap(), &want);
        let plan = super::optimized(&lf, o).plan;
        // The top 50_000 nodes are the sorts.
        let mut node = &plan;
        for _ in 0..50_000 {
            let crate::lazy::plan::LogicalPlan::Sort { input, .. } = &**node else {
                panic!("not a sort");
            };
            node = input;
        }
        assert!(matches!(
            &**node,
            crate::lazy::plan::LogicalPlan::Filter { .. }
        ));
    });
}

#[test]
#[ignore = "M3: predicate pushdown is quadratic in chain length"]
fn test_predicate_pushdown_is_linear_in_chain_length() {
    // 20_000 selects that swap `a` and `b`, each followed by a filter on
    // `a`: every filter passes every select below it, renamed at each.
    // In a debug build, the whole test takes about 1.5 s with a linear
    // rewrite and about two minutes with a quadratic one.
    within(std::time::Duration::from_secs(15), 256 * 1024, || {
        const N: usize = 20_000;
        let df = DataFrame::new(vec![
            Series::from("a", vec![1i32, 5, 3]),
            Series::from("b", vec![4i32, 2, 6]),
            Series::from("c", vec!["x", "y", "z"]),
        ])
        .unwrap();
        let swap = || [col("b").alias("a"), col("a").alias("b"), col("c")];
        // Thresholds below every value: every row stays.
        let threshold = |i: usize| i64::try_from(i).unwrap() - 100_000;
        let mut lf = df.lazy();
        for i in 0..N {
            lf = lf
                .select_exprs(swap())
                .filter(col("a").gt(lit(threshold(i))));
        }
        let o = OptimizeOptions::none().predicate_pushdown(true);
        let plan = super::optimized(&lf, o).plan;
        // The selects on top, then the filters, then the frame.
        let mut node = &plan;
        for _ in 0..N {
            let LogicalPlan::Select { input, .. } = &**node else {
                panic!("not a select");
            };
            node = input;
        }
        // The last filter is on top; the one after `i` selects reads `a`
        // as `b` if `i` is odd.
        for i in (0..N).rev() {
            let LogicalPlan::Filter { input, predicate } = &**node else {
                panic!("not a filter");
            };
            let column = if (i + 1) % 2 == 0 { "a" } else { "b" };
            assert_eq!(
                predicate.to_string(),
                format!("{column} > {}", threshold(i))
            );
            node = input;
        }
        assert!(matches!(&**node, LogicalPlan::DataFrameScan { .. }));
        // An even number of swaps.
        crate::test_util::assert_bit_identical(&lf.collect_with(o).unwrap(), &df);
    });
}
