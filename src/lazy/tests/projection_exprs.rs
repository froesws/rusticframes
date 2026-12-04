//! Projection pushdown dropping the `select_exprs` and `with_columns`
//! expressions nobody needs, unless they can fail on values. Plans are
//! printed with projection pushdown alone; results are checked under every
//! setting.

use super::check_all_optimized;
use super::projection::{assert_pruned, df, pruned};
use crate::{RusticFramesError, col, lit};

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_an_unused_select_expression_is_dropped() {
    let df = df();
    let exprs = [
        col("a"),
        (col("b") * lit(2.0)).alias("b2"),
        col("c").eq(lit("x")).alias("cx"),
        col("d").is_null(),
    ];
    // Only `cx` is needed: the other expressions go, and the outer select
    // then repeats its input's columns.
    assert_pruned(
        &df.lazy()
            .select_exprs(exprs.clone())
            .select_exprs([col("cx")]),
        df.select_exprs(exprs.clone())
            .and_then(|d| d.select_exprs([col("cx")])),
        "SELECT [c == 'x' AS cx]\n  DATAFRAME [c] (4 rows)\n",
    );
    // A filter on a computed column keeps it.
    let p = col("b2").gt(lit(0.0));
    assert_pruned(
        &df.lazy()
            .select_exprs(exprs.clone())
            .filter(p.clone())
            .select_exprs([col("a")]),
        df.select_exprs(exprs)
            .and_then(|d| d.filter(p.clone()))
            .and_then(|d| d.select_exprs([col("a")])),
        "SELECT [a]\n  FILTER b2 > 0.0\n    SELECT [a, b * 2.0 AS b2]\n      \
         DATAFRAME [a, b] (4 rows)\n",
    );
}

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_an_unused_select_expression_that_may_fail_stays() {
    let df = df();
    // `a * 1000000000` overflows on the third row (`a` is 1, 2, 3, 4);
    // `b2` cannot fail and goes.
    let exprs = [
        col("c"),
        (col("a") * lit(1_000_000_000)).alias("big"),
        (col("b") * lit(2.0)).alias("b2"),
    ];
    let eager = df
        .select_exprs(exprs.clone())
        .and_then(|d| d.select_exprs([col("c")]));
    assert!(matches!(
        eager,
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    let expected =
        "SELECT [c]\n  SELECT [c, a * 1000000000 AS big]\n    DATAFRAME [a, c] (4 rows)\n";
    assert_pruned(
        &df.lazy()
            .select_exprs(exprs.clone())
            .select_exprs([col("c")]),
        eager,
        expected,
    );
    // Without the overflowing row it still runs, and the result is the
    // eager one.
    let two = df.head(2);
    assert_pruned(
        &two.lazy()
            .select_exprs(exprs.clone())
            .select_exprs([col("c")]),
        two.select_exprs(exprs)
            .and_then(|d| d.select_exprs([col("c")])),
        &expected.replace("(4 rows)", "(2 rows)"),
    );
}

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_float_arithmetic_is_dropped_but_integer_arithmetic_stays() {
    let df = df();
    let exprs = [
        (col("b") * lit(2.0)).alias("b2"),
        (col("a") + lit(1)).alias("a1"),
        (col("a") / lit(2)).alias("half"),
    ];
    assert_pruned(
        &df.lazy()
            .with_columns(exprs.clone())
            .select_exprs([col("c")]),
        df.with_columns(exprs)
            .and_then(|d| d.select_exprs([col("c")])),
        "SELECT [c]\n  WITH_COLUMNS [a + 1 AS a1]\n    DATAFRAME [a, c] (4 rows)\n",
    );
}

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_a_remainder_always_stays() {
    let df = df();
    // `a % 2` cannot divide by zero here, but `%` counts as fallible
    // whatever the divisor.
    let two = [(col("a") % lit(2)).alias("r"), col("d").is_null()];
    assert_pruned(
        &df.lazy().with_columns(two.clone()).select_exprs([col("c")]),
        df.with_columns(two)
            .and_then(|d| d.select_exprs([col("c")])),
        "SELECT [c]\n  WITH_COLUMNS [a % 2 AS r]\n    DATAFRAME [a, c] (4 rows)\n",
    );
    // An integer one divides by zero on the first row, though nobody reads
    // its column.
    let int = [(col("a") % (col("a") - lit(1))).alias("r")];
    let eager = df
        .with_columns(int.clone())
        .and_then(|d| d.select_exprs([col("c")]));
    assert!(matches!(eager, Err(RusticFramesError::DivisionByZero)));
    assert_pruned(
        &df.lazy().with_columns(int).select_exprs([col("c")]),
        eager,
        "SELECT [c]\n  WITH_COLUMNS [a % (a - 1) AS r]\n    DATAFRAME [a, c] (4 rows)\n",
    );
}

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_a_with_columns_left_without_expressions_is_removed() {
    let df = df();
    let exprs = [
        (col("b") * lit(2.0)).alias("b2"),
        col("c").is_null().alias("no_c"),
    ];
    let p = col("a").gt(lit(1));
    assert_pruned(
        &df.lazy()
            .with_columns(exprs.clone())
            .filter(p.clone())
            .select_exprs([col("a"), col("d")]),
        df.with_columns(exprs)
            .and_then(|d| d.filter(p.clone()))
            .and_then(|d| d.select_exprs([col("a"), col("d")])),
        "FILTER a > 1\n  DATAFRAME [a, d] (4 rows)\n",
    );
}

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_an_expression_that_replaces_a_column_stays() {
    let df = df();
    // `b` is replaced (in place) and nobody reads it, but the input still
    // carries its old `b` for the select below the root; dropping the
    // expression would let the old values through. `e` is appended and
    // dropped.
    let exprs = [
        (col("b") * lit(2.0)).alias("b"),
        (col("b") * lit(3.0)).alias("e"),
    ];
    let lf = df
        .lazy()
        .with_columns(exprs.clone())
        .select_exprs([col("a")]);
    let eager = df
        .with_columns(exprs.clone())
        .and_then(|d| d.select_exprs([col("a")]));
    assert_pruned(
        &lf,
        eager,
        "SELECT [a]\n  WITH_COLUMNS [b * 2.0 AS b]\n    DATAFRAME [a, b] (4 rows)\n",
    );
    // Head at the root: every column is needed, nothing is dropped.
    let lf = df.lazy().with_columns(exprs.clone()).head(2);
    assert_eq!(pruned(&lf), lf.explain());
}

#[test]
#[ignore = "M3: pruning of unused expressions not implemented yet"]
fn test_pruning_matches_eager_for_every_dtype() {
    let exprs = [
        col("i32"),
        (col("f64") * lit(0.5)).alias("f"),
        (col("i64") + lit(1)).alias("i"),
        col("s").starts_with("PROMO").alias("promo"),
        col("d").is_not_null().alias("has_d"),
        (col("i32") % lit(2)).alias("odd"),
        (col("f32") / lit(0.0)).alias("inf"),
    ];
    let lazy = |df: &crate::DataFrame| {
        df.lazy()
            .with_columns(exprs.clone())
            .select_exprs(exprs.clone())
            .filter(col("promo") | col("has_d"))
            .select_exprs([col("i32"), col("f")])
    };
    let plan = pruned(&lazy(&super::fixture()));
    // Nobody reads `inf`, and a float division cannot fail.
    assert!(!plan.contains("AS inf"), "{plan}");
    check_all_optimized(lazy, |df| {
        df.with_columns(exprs.clone())
            .and_then(|d| d.select_exprs(exprs.clone()))
            .and_then(|d| d.filter(col("promo") | col("has_d")))
            .and_then(|d| d.select_exprs([col("i32"), col("f")]))
    });
}
