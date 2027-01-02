//! Lazy joins: the nine `join_*` methods.

use super::{assert_same, check, fixture};
use crate::lazy::LazyFrame;
use crate::{DataFrame, Expr, JoinOptions, RusticFramesError, Series, col, lit};

pub(super) type EagerJoin = fn(
    &DataFrame,
    &DataFrame,
    &[&str],
    &[&str],
    JoinOptions,
) -> Result<DataFrame, RusticFramesError>;
pub(super) type LazyJoin = fn(&LazyFrame, &LazyFrame, &[&str], &[&str], JoinOptions) -> LazyFrame;

pub(super) const JOINS: [(&str, LazyJoin, EagerJoin); 3] = [
    (
        "inner",
        LazyFrame::join_inner_with,
        DataFrame::join_inner_with,
    ),
    ("left", LazyFrame::join_left_with, DataFrame::join_left_with),
    (
        "outer",
        LazyFrame::join_outer_with,
        DataFrame::join_outer_with,
    ),
];

// The right side's columns: keys shared by name with the left side (so
// they and `f64` get the `_right` suffix) and keys under other names.
pub(super) fn right_exprs() -> Vec<Expr> {
    vec![
        col("i32"),
        col("s"),
        col("f64"),
        col("d").alias("rd"),
        col("i64").alias("r"),
        col("b").alias("rb"),
    ]
}

// Single and multi-column keys: integers, strings, floats with null, NaN
// and -0.0, dates, booleans, all with duplicates.
pub(super) const KEYS: [(&[&str], &[&str]); 7] = [
    (&["i32"], &["i32"]),
    (&["s"], &["s"]),
    (&["f64"], &["f64"]),
    (&["d"], &["rd"]),
    (&["i64"], &["r"]),
    (&["i32", "s"], &["i32", "s"]),
    (&["b", "f64", "d"], &["rb", "f64", "rd"]),
];

pub(super) fn every_join_options() -> Vec<JoinOptions> {
    let mut out = Vec::new();
    for nulls_equal in [true, false] {
        for nan_is_null in [true, false] {
            for sort_outer in [true, false] {
                out.push(JoinOptions {
                    nulls_equal,
                    nan_is_null,
                    sort_outer,
                });
            }
        }
    }
    out
}

/// The default options but for outer joins, which are left in the order
/// their rows are found in, so that they stream.
pub(super) fn streamed_join_options() -> JoinOptions {
    JoinOptions {
        sort_outer: false,
        ..JoinOptions::new()
    }
}

#[test]
fn test_joins_with_options_match_eager() {
    for (left_on, right_on) in KEYS {
        for options in every_join_options() {
            for (how, lazy, eager) in JOINS {
                let full = fixture();
                assert!(
                    eager(
                        &full,
                        &full.select(right_exprs()).unwrap(),
                        left_on,
                        right_on,
                        options
                    )
                    .is_ok(),
                    "{how} {left_on:?}"
                );
                // The right side is a plan of its own over the same input.
                check(
                    |df| {
                        lazy(
                            &df.lazy(),
                            &df.lazy().select(right_exprs()),
                            left_on,
                            right_on,
                            options,
                        )
                    },
                    |df| eager(df, &df.select(right_exprs())?, left_on, right_on, options),
                );
                // One side with fewer rows (or none) than the other.
                check(
                    |df| {
                        lazy(
                            &df.lazy(),
                            &full.lazy().select(right_exprs()),
                            left_on,
                            right_on,
                            options,
                        )
                    },
                    |df| eager(df, &full.select(right_exprs())?, left_on, right_on, options),
                );
                check(
                    |df| {
                        lazy(
                            &full.lazy(),
                            &df.lazy().select(right_exprs()),
                            left_on,
                            right_on,
                            options,
                        )
                    },
                    |df| {
                        eager(
                            &full,
                            &df.select(right_exprs())?,
                            left_on,
                            right_on,
                            options,
                        )
                    },
                );
            }
        }
    }
}

#[test]
fn test_sugar_matches_eager() {
    let right = |df: &DataFrame| df.select(right_exprs());
    let lazy_right = |df: &DataFrame| df.lazy().select(right_exprs());
    for (l, r) in [("i32", "i32"), ("s", "s"), ("d", "rd"), ("f64", "f64")] {
        check(
            |df| df.lazy().join_inner(&lazy_right(df), l, r),
            |df| df.join_inner(&right(df)?, l, r),
        );
        check(
            |df| df.lazy().join_left(&lazy_right(df), l, r),
            |df| df.join_left(&right(df)?, l, r),
        );
        check(
            |df| df.lazy().join_outer(&lazy_right(df), l, r),
            |df| df.join_outer(&right(df)?, l, r),
        );
    }
    let (l, r): (&[&str], &[&str]) = (&["i32", "d"], &["i32", "rd"]);
    check(
        |df| df.lazy().join_inner_on(&lazy_right(df), l, r),
        |df| df.join_inner_on(&right(df)?, l, r),
    );
    check(
        |df| df.lazy().join_left_on(&lazy_right(df), l, r),
        |df| df.join_left_on(&right(df)?, l, r),
    );
    check(
        |df| df.lazy().join_outer_on(&lazy_right(df), l, r),
        |df| df.join_outer_on(&right(df)?, l, r),
    );
}

#[test]
fn test_sugar_builds_the_with_plan() {
    let (a, b) = (fixture().lazy(), fixture().lazy().select(right_exprs()));
    let d = JoinOptions::default();
    assert_eq!(
        a.join_inner(&b, "s", "s").explain(),
        a.join_inner_with(&b, &["s"], &["s"], d).explain()
    );
    assert_eq!(
        a.join_left(&b, "s", "s").explain(),
        a.join_left_with(&b, &["s"], &["s"], d).explain()
    );
    assert_eq!(
        a.join_outer(&b, "s", "s").explain(),
        a.join_outer_with(&b, &["s"], &["s"], d).explain()
    );
    let (l, r): (&[&str], &[&str]) = (&["i32", "s"], &["i32", "s"]);
    assert_eq!(
        a.join_inner_on(&b, l, r).explain(),
        a.join_inner_with(&b, l, r, d).explain()
    );
    assert_eq!(
        a.join_left_on(&b, l, r).explain(),
        a.join_left_with(&b, l, r, d).explain()
    );
    assert_eq!(
        a.join_outer_on(&b, l, r).explain(),
        a.join_outer_with(&b, l, r, d).explain()
    );
}

#[test]
fn test_a_plan_on_both_sides() {
    // A self-join: the same plan is the left and the right input.
    for (how, lazy, eager) in JOINS {
        for options in every_join_options() {
            check(
                |df| {
                    let lf = df.lazy().filter(col("i32").is_not_null());
                    lazy(&lf, &lf, &["i32"], &["i32"], options)
                },
                |df| {
                    let f = df.filter(col("i32").is_not_null())?;
                    eager(&f, &f, &["i32"], &["i32"], options)
                },
            );
        }
        let lf = fixture().lazy();
        let out = lazy(&lf, &lf, &["s"], &["s"], JoinOptions::default());
        assert_same(
            &out,
            eager(
                &fixture(),
                &fixture(),
                &["s"],
                &["s"],
                JoinOptions::default(),
            ),
        );
        // The right side's non-key columns get the `_right` suffix.
        let names = out.collect().unwrap().column_names().join(",");
        assert!(names.contains("i32_right"), "{how}: {names}");
    }
    // Joins of joins share subplans too.
    let lf = fixture().lazy();
    let twice = lf
        .join_inner(&lf, "i32", "i32")
        .select([col("i32"), col("s")]);
    let eager = fixture()
        .join_inner(&fixture(), "i32", "i32")
        .and_then(|d| d.select([col("i32"), col("s")]));
    assert_same(
        &twice.join_left(&twice, "s", "s"),
        eager.and_then(|d| d.join_left(&d, "s", "s")),
    );
}

#[test]
fn test_errors_match_eager() {
    let right = fixture().select(right_exprs()).unwrap();
    let bad: [(&[&str], &[&str]); 5] = [
        (&["nope"], &["i32"]),
        (&["i32"], &["nope"]),
        // Key dtypes that differ.
        (&["s"], &["i32"]),
        (&["d"], &["i32"]),
        // Key lists of different lengths.
        (&["i32", "s"], &["i32"]),
    ];
    for (left_on, right_on) in bad {
        for (_, lazy, eager) in JOINS {
            let options = JoinOptions::default();
            let e = eager(&fixture(), &right, left_on, right_on, options);
            assert!(e.is_err(), "{left_on:?} {right_on:?}");
            let lf = lazy(&fixture().lazy(), &right.lazy(), left_on, right_on, options);
            assert_same(&lf, e);
            assert_eq!(
                format!("{:?}", lf.schema().unwrap_err()),
                format!(
                    "{:?}",
                    eager(&fixture(), &right, left_on, right_on, options).unwrap_err()
                )
            );
        }
    }
    // The left input is evaluated first, so its error is the one reported,
    // as in the eager chain that computes the left side first.
    let left = fixture().lazy().filter(col("left_typo").gt(lit(0)));
    let right = fixture().lazy().filter(col("right_typo").gt(lit(0)));
    let err = left.join_inner(&right, "i32", "i32").collect().unwrap_err();
    let eager = fixture().filter(col("left_typo").gt(lit(0))).unwrap_err();
    assert_eq!(format!("{err:?}"), format!("{eager:?}"));
    // A sound left input and a failing right one: the right one's error.
    let ok = fixture().lazy();
    let err = ok.join_inner(&right, "i32", "i32").schema().unwrap_err();
    let eager = fixture().filter(col("right_typo").gt(lit(0))).unwrap_err();
    assert_eq!(format!("{err:?}"), format!("{eager:?}"));
    assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
}

#[test]
fn test_explain() {
    let left = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        Series::from("c", vec!["x", "y"]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("b", vec![1i32]),
        Series::from("d", vec!["x"]),
    ])
    .unwrap();
    let (l, r) = (left.lazy(), right.lazy());
    let inputs = "  DATAFRAME [a, c] (2 rows)\n  DATAFRAME [b, d] (1 row)\n";
    assert_eq!(
        l.join_inner(&r, "a", "b").explain(),
        format!("JOIN INNER ON [a = b]\n{inputs}")
    );
    assert_eq!(
        l.join_left(&r, "a", "b").explain(),
        format!("JOIN LEFT ON [a = b]\n{inputs}")
    );
    assert_eq!(
        l.join_outer(&r, "a", "b").explain(),
        format!("JOIN OUTER ON [a = b]\n{inputs}")
    );
    assert_eq!(
        l.join_left_on(&r, &["a", "c"], &["b", "d"]).explain(),
        format!("JOIN LEFT ON [a = b, c = d]\n{inputs}")
    );
    let explain = |options| {
        l.join_left_with(&r, &["a", "c"], &["b", "d"], options)
            .explain()
    };
    assert_eq!(
        explain(JoinOptions::new().nan_is_null(false)),
        format!("JOIN LEFT ON [a = b, c = d] (nan_is_null=false)\n{inputs}")
    );
    assert_eq!(
        explain(JoinOptions::new().nulls_equal(false)),
        format!("JOIN LEFT ON [a = b, c = d] (nulls_equal=false)\n{inputs}")
    );
    assert_eq!(
        explain(JoinOptions::new().nulls_equal(false).nan_is_null(false)),
        format!("JOIN LEFT ON [a = b, c = d] (nulls_equal=false, nan_is_null=false)\n{inputs}")
    );
    let (on_l, on_r): (&[&str], &[&str]) = (&["a"], &["b"]);
    let explain = |options| l.join_outer_with(&r, on_l, on_r, options).explain();
    assert_eq!(
        explain(JoinOptions::new()),
        format!("JOIN OUTER ON [a = b]\n{inputs}")
    );
    // Left input, then right input, each subtree indented under the join.
    let nested = l
        .filter(col("a").gt(lit(0)))
        .join_inner(&r.join_outer(&l, "b", "a").head(5), "a", "b")
        .sort_by_asc("a");
    assert_eq!(
        nested.explain(),
        "SORT BY [a ASC]\n  \
         JOIN INNER ON [a = b]\n    \
         FILTER a > 0\n      \
         DATAFRAME [a, c] (2 rows)\n    \
         HEAD 5\n      \
         JOIN OUTER ON [b = a]\n        \
         DATAFRAME [b, d] (1 row)\n        \
         DATAFRAME [a, c] (2 rows)\n"
    );
    // Not validated: key lists of different lengths are printed whole.
    assert_eq!(
        l.join_inner_on(&r, &["a", "c"], &["b"]).explain(),
        format!("JOIN INNER ON [[a, c] = [b]]\n{inputs}")
    );
    assert_eq!(
        l.join_inner_on(&r, &[], &[]).explain(),
        format!("JOIN INNER ON []\n{inputs}")
    );
}

#[test]
#[ignore = "M5: outer join order not implemented yet"]
fn test_explain_shows_sort_outer_when_it_is_off() {
    let df = DataFrame::new(vec![Series::from("a", vec![1i32, 2])]).unwrap();
    let lf = df.lazy();
    let explain = |options| lf.join_outer_with(&lf, &["a"], &["a"], options).explain();
    let inputs = "  DATAFRAME [a] (2 rows)\n".repeat(2);
    assert_eq!(
        explain(JoinOptions::new().sort_outer(true)),
        format!("JOIN OUTER ON [a = a]\n{inputs}")
    );
    assert_eq!(
        explain(JoinOptions::new().sort_outer(false)),
        format!("JOIN OUTER ON [a = a] (sort_outer=false)\n{inputs}")
    );
    assert_eq!(
        explain(JoinOptions::new().nulls_equal(false).sort_outer(false)),
        format!("JOIN OUTER ON [a = a] (nulls_equal=false, sort_outer=false)\n{inputs}")
    );
}
