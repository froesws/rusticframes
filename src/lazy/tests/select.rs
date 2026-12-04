//! Lazy `select_exprs` and `with_columns`.

use super::{assert_same, check, fixture};
use crate::{DataFrame, Expr, RusticFramesError, Series, col, lit, lit_date};

// Valid expression lists over the fixture: plain columns, arithmetic,
// comparisons, string and date predicates, literals, renames and
// replacements of existing columns.
fn lists() -> Vec<Vec<Expr>> {
    vec![
        vec![col("i32")],
        vec![col("s"), col("d"), col("i32"), col("b")],
        vec![
            (col("i32") * lit(2)).alias("i32x2"),
            (col("f64") / lit(4.0)).alias("q"),
            col("i64") - lit(1),
        ],
        vec![
            (col("i64") + col("i64")).alias("i64"),
            col("f32").alias("u8"),
        ],
        vec![
            col("s").starts_with("PROMO").alias("promo"),
            col("b").is_null(),
            col("s").is_in(["b", "O'Brien"]),
        ],
        vec![
            col("d").gt(lit_date(1994, 8, 1)).alias("late"),
            col("d").alias("when"),
        ],
        vec![
            col("u8").is_in([1, 255]).alias("u8_in"),
            col("i32") % lit(2),
        ],
        vec![(col("f64") * (lit(1.0) - col("f64"))).alias("revenue")],
        vec![col("i32").between(lit(-1), lit(3)) & !col("b")],
        // Literals only: repeated to the input's row count.
        vec![lit(1).alias("one")],
        vec![lit("x").alias("tag"), lit(2.5).alias("f"), lit(true)],
        vec![lit_date(2020, 1, 2).alias("day")],
        // Nothing.
        vec![],
    ]
}

// Lists the eager methods reject: unknown column, type errors, mixed
// integer widths and duplicate result names.
fn bad_lists() -> Vec<Vec<Expr>> {
    vec![
        vec![col("nope")],
        vec![col("i32"), col("i32") + col("nope")],
        vec![col("s") + lit(1)],
        vec![col("i32") + col("i64")],
        vec![!col("s")],
        vec![col("i32").alias("x"), col("f64").alias("x")],
        vec![lit(1).alias("x"), lit(2).alias("x")],
    ]
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_select_exprs_matches_eager() {
    for exprs in lists() {
        assert!(fixture().select_exprs(exprs.clone()).is_ok(), "{exprs:?}");
        check(
            |df| df.lazy().select_exprs(exprs.clone()),
            |df| df.select_exprs(exprs.clone()),
        );
    }
    // The same column twice is a duplicate name.
    check(
        |df| df.lazy().select_exprs([col("i32"), col("i32")]),
        |df| df.select_exprs([col("i32"), col("i32")]),
    );
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_with_columns_matches_eager() {
    for exprs in lists() {
        assert!(fixture().with_columns(exprs.clone()).is_ok(), "{exprs:?}");
        check(
            |df| df.lazy().with_columns(exprs.clone()),
            |df| df.with_columns(exprs.clone()),
        );
    }
    // Replaced in place, every expression seeing the original column.
    let swap = [col("f64").alias("i32"), col("i32").alias("f64")];
    check(
        |df| df.lazy().with_columns(swap.clone()),
        |df| df.with_columns(swap.clone()),
    );
    let out = fixture().lazy().with_columns(swap).collect().unwrap();
    assert_eq!(out.column_names(), fixture().column_names());
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_errors_match_eager() {
    for exprs in bad_lists() {
        assert!(fixture().select_exprs(exprs.clone()).is_err(), "{exprs:?}");
        check(
            |df| df.lazy().select_exprs(exprs.clone()),
            |df| df.select_exprs(exprs.clone()),
        );
        check(
            |df| df.lazy().with_columns(exprs.clone()),
            |df| df.with_columns(exprs.clone()),
        );
        let schema_err = fixture().lazy().select_exprs(exprs.clone()).schema();
        let eager_err = fixture().select_exprs(exprs.clone()).unwrap_err();
        assert_eq!(
            format!("{:?}", schema_err.unwrap_err()),
            format!("{eager_err:?}")
        );
    }
    assert!(matches!(
        fixture()
            .lazy()
            .select_exprs([col("s"), col("s")])
            .collect(),
        Err(RusticFramesError::DuplicateColumnName(_))
    ));
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_empty_lists() {
    // An empty selection is the (0, 0) frame, whatever the input.
    let out = fixture().lazy().select_exprs([]).collect().unwrap();
    assert_eq!(out.shape(), (0, 0));
    assert_eq!(
        fixture()
            .lazy()
            .select_exprs([])
            .schema()
            .unwrap()
            .fields()
            .len(),
        0
    );
    // No new columns leave the frame as it is.
    assert_same(&fixture().lazy().with_columns([]), Ok(fixture()));
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_chains_match_the_eager_chain() {
    check(
        |df| {
            df.lazy()
                .filter(col("i32").is_not_null())
                .with_columns([(col("i32") * lit(10)).alias("t"), lit("k").alias("s")])
                .filter(col("t").gt(lit(0)))
                .select_exprs([col("t"), col("s"), col("d")])
        },
        |df| {
            df.filter(col("i32").is_not_null())?
                .with_columns([(col("i32") * lit(10)).alias("t"), lit("k").alias("s")])?
                .filter(col("t").gt(lit(0)))?
                .select_exprs([col("t"), col("s"), col("d")])
        },
    );
    // A column dropped by a select is gone for the next step.
    check(
        |df| {
            df.lazy()
                .select_exprs([col("i32")])
                .with_columns([col("i64") + lit(1)])
        },
        |df| {
            df.select_exprs([col("i32")])?
                .with_columns([col("i64") + lit(1)])
        },
    );
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_values_that_depend_on_data_fail_at_collect_like_eager() {
    let df = DataFrame::new(vec![Series::from("x", vec![1i32, i32::MAX])]).unwrap();
    let overflow = [(col("x") + lit(1)).alias("y")];
    let eager = df.with_columns(overflow.clone());
    assert!(matches!(
        eager,
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    assert_same(&df.lazy().with_columns(overflow.clone()), eager);
    assert_eq!(
        df.lazy()
            .select_exprs(overflow)
            .schema()
            .unwrap()
            .field(0)
            .name(),
        "y"
    );
}

#[test]
#[ignore = "M2: lazy select_exprs and with_columns not implemented yet"]
fn test_explain() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 3]),
        Series::from("s", vec!["x", "y", "z"]),
    ])
    .unwrap();
    assert_eq!(
        df.lazy()
            .select_exprs([col("a"), (col("a") * lit(2)).alias("b"), lit("O'Brien")])
            .explain(),
        "SELECT [a, a * 2 AS b, 'O''Brien']\n  DATAFRAME [a, s] (3 rows)\n"
    );
    assert_eq!(
        df.lazy()
            .with_columns([(col("a") + lit(1.0)).alias("a"), col("s").is_null()])
            .explain(),
        "WITH_COLUMNS [a + 1.0 AS a, s is null]\n  DATAFRAME [a, s] (3 rows)\n"
    );
    assert_eq!(
        df.lazy().select_exprs([]).explain(),
        "SELECT []\n  DATAFRAME [a, s] (3 rows)\n"
    );
    assert_eq!(
        df.lazy()
            .with_columns([lit_date(1995, 3, 15).alias("day")])
            .filter(col("day").gt(col("a")))
            .select_exprs([col("nope")])
            .explain(),
        "SELECT [nope]\n  \
         FILTER day > a\n    \
         WITH_COLUMNS [1995-03-15 AS day]\n      \
         DATAFRAME [a, s] (3 rows)\n"
    );
}
