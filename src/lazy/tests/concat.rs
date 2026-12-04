//! Lazy `concat`.

use super::{assert_same, check, fixture, inputs};
use crate::lazy::LazyFrame;
use crate::test_util::assert_bit_identical;
use crate::{DataFrame, RusticFramesError, Series, col, lit};

#[test]
#[ignore = "M2: lazy concat not implemented yet"]
fn test_concat_matches_eager() {
    // Any combination of the fixture, its first row and zero rows, in order.
    let frames = inputs();
    for a in &frames {
        for b in &frames {
            assert_same(
                &LazyFrame::concat(&[a.lazy(), b.lazy()]),
                DataFrame::concat(&[a.clone(), b.clone()]),
            );
        }
    }
    assert_same(
        &LazyFrame::concat(&frames.iter().map(DataFrame::lazy).collect::<Vec<_>>()),
        DataFrame::concat(&frames),
    );
    // One frame, and each input a plan of its own.
    check(
        |df| LazyFrame::concat(&[df.lazy()]),
        |df| DataFrame::concat(std::slice::from_ref(df)),
    );
    check(
        |df| {
            LazyFrame::concat(&[
                df.lazy().filter(col("b")),
                df.lazy().sort_by_desc("i32"),
                df.lazy().filter(col("i32").gt(lit(0))).head(2),
            ])
        },
        |df| {
            DataFrame::concat(&[
                df.filter(col("b"))?,
                df.sort_by_desc("i32")?,
                df.filter(col("i32").gt(lit(0)))?.head(2),
            ])
        },
    );
}

#[test]
#[ignore = "M2: lazy concat not implemented yet"]
fn test_columns_are_matched_by_name_like_eager() {
    // The second frame's columns in another order: the first frame's order
    // wins.
    let reordered = |df: &DataFrame| df.select_exprs(df.column_names().into_iter().rev().map(col));
    check(
        |df| {
            LazyFrame::concat(&[
                df.lazy(),
                df.lazy()
                    .select_exprs(df.column_names().into_iter().rev().map(col)),
            ])
        },
        |df| DataFrame::concat(&[df.clone(), reordered(df)?]),
    );
}

#[test]
#[ignore = "M2: lazy concat not implemented yet"]
fn test_no_frames() {
    let lf = LazyFrame::concat(&[]);
    assert_same(&lf, DataFrame::concat(&[]));
    assert_eq!(lf.collect().unwrap().shape(), (0, 0));
    assert_eq!(lf.schema().unwrap().fields().len(), 0);
    assert_eq!(lf.explain(), "CONCAT\n");
}

#[test]
#[ignore = "M2: lazy concat not implemented yet"]
fn test_a_plan_used_twice() {
    let lf = fixture().lazy().filter(col("i32").is_not_null());
    let twice = LazyFrame::concat(&[lf.clone(), lf.clone()]);
    let once = fixture().filter(col("i32").is_not_null()).unwrap();
    assert_same(&twice, DataFrame::concat(&[once.clone(), once.clone()]));
    // Concat of concats.
    let four = LazyFrame::concat(&[twice.clone(), twice]);
    let expected = DataFrame::concat(&[once.clone(), once.clone(), once.clone(), once]).unwrap();
    assert_bit_identical(&four.collect().unwrap(), &expected);
}

#[test]
#[ignore = "M2: lazy concat not implemented yet"]
fn test_errors_match_eager() {
    type Lazy = fn(&DataFrame) -> LazyFrame;
    type Eager = fn(&DataFrame) -> Result<DataFrame, RusticFramesError>;
    let cases: [(Lazy, Eager); 4] = [
        // Different column names.
        (
            |df| LazyFrame::concat(&[df.lazy(), df.lazy().select_exprs([col("i32")])]),
            |df| DataFrame::concat(&[df.clone(), df.select_exprs([col("i32")])?]),
        ),
        // A column with another dtype.
        (
            |df| LazyFrame::concat(&[df.lazy(), df.lazy().with_columns([lit(1.5).alias("i32")])]),
            |df| DataFrame::concat(&[df.clone(), df.with_columns([lit(1.5).alias("i32")])?]),
        ),
        // A failing input: its own error, inputs evaluated in order.
        (
            |df| LazyFrame::concat(&[df.lazy().filter(col("x1")), df.lazy().filter(col("x2"))]),
            |df| DataFrame::concat(&[df.filter(col("x1"))?, df.filter(col("x2"))?]),
        ),
        (
            |df| LazyFrame::concat(&[df.lazy(), df.lazy().filter(col("x2"))]),
            |df| DataFrame::concat(&[df.clone(), df.filter(col("x2"))?]),
        ),
    ];
    for (lazy, eager) in cases {
        assert!(eager(&fixture()).is_err());
        check(lazy, eager);
        assert_eq!(
            format!("{:?}", lazy(&fixture()).schema().unwrap_err()),
            format!("{:?}", eager(&fixture()).unwrap_err())
        );
    }
    let mismatch = LazyFrame::concat(&[
        fixture().lazy(),
        fixture().lazy().with_columns([lit("x").alias("i64")]),
    ]);
    assert!(matches!(
        mismatch.collect(),
        Err(RusticFramesError::TypeMismatch(_))
    ));
}

#[test]
#[ignore = "M2: lazy concat not implemented yet"]
fn test_explain() {
    let a = DataFrame::new(vec![Series::from("x", vec![1i32, 2])]).unwrap();
    let b = DataFrame::new(vec![Series::from("y", vec![3i32])]).unwrap();
    // Inputs in order, each indented under CONCAT; nothing validated.
    assert_eq!(
        LazyFrame::concat(&[a.lazy(), b.lazy().filter(col("y").gt(lit(0))), a.lazy()]).explain(),
        "CONCAT\n  \
         DATAFRAME [x] (2 rows)\n  \
         FILTER y > 0\n    \
         DATAFRAME [y] (1 row)\n  \
         DATAFRAME [x] (2 rows)\n"
    );
    assert_eq!(
        LazyFrame::concat(&[a.lazy()]).head(1).explain(),
        "HEAD 1\n  CONCAT\n    DATAFRAME [x] (2 rows)\n"
    );
}
