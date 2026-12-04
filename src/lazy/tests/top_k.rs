//! Lazy `top_k` and `top_k_with`.

use super::{assert_same, check, fixture};
use crate::{DataFrame, LazyFrame, RusticFramesError, Series, SortOptions, col, lit};

const BYS: [&[(&str, bool)]; 6] = [
    &[("i32", false)],
    &[("f64", true)],
    &[("f32", false), ("i64", true)],
    &[("s", true), ("d", false)],
    &[("b", false), ("u8", true), ("f64", false)],
    &[("d", true), ("s", false), ("f32", true), ("i32", false)],
];

fn every_sort_options() -> Vec<SortOptions> {
    let mut out = Vec::new();
    for nulls_last in [true, false] {
        for nan_is_null in [true, false] {
            out.push(
                SortOptions::new()
                    .nulls_last(nulls_last)
                    .nan_is_null(nan_is_null),
            );
        }
    }
    out
}

// 80 rows: the fixture in several row orders, so the eager top_k has both
// paths to take (selection for k < 80 / 8, a full sort above), with ties
// between copies.
fn big() -> DataFrame {
    let df = fixture();
    let mut parts = vec![df.clone()];
    for c in ["i32", "s", "f64", "d", "u8", "b", "i64", "f32", "i32"] {
        let ascending = parts.len() % 2 == 0;
        parts.push(df.sort_by(c, ascending).unwrap());
    }
    let big = DataFrame::concat(&parts).unwrap();
    assert_eq!(big.shape().0, 80);
    big
}

#[test]
#[ignore = "M2: lazy top_k not implemented yet"]
fn test_top_k_matches_eager_around_every_threshold() {
    let big = big();
    for by in BYS {
        assert!(big.top_k(by, 1).is_ok(), "{by:?}");
        // 0, 1, below 80 / 8, at it, above it, all rows, more than all.
        for k in [0, 1, 5, 9, 10, 11, 40, 79, 80, 81, 1000] {
            assert_same(&big.lazy().top_k(by, k), big.top_k(by, k));
            for options in every_sort_options() {
                assert_same(
                    &big.lazy().top_k_with(by, k, options),
                    big.top_k_with(by, k, options),
                );
            }
        }
        for k in [0, 1, 2, 8, 9] {
            check(|df| df.lazy().top_k(by, k), |df| df.top_k(by, k));
        }
    }
}

#[test]
#[ignore = "M2: lazy top_k not implemented yet"]
fn test_top_k_is_top_k_with_default_options() {
    let lf = fixture().lazy();
    for by in BYS {
        assert_eq!(
            lf.top_k(by, 3).explain(),
            lf.top_k_with(by, 3, SortOptions::default()).explain()
        );
    }
}

#[test]
#[ignore = "M2: lazy top_k not implemented yet"]
fn test_top_k_after_other_steps_matches_the_eager_chain() {
    let big = big();
    let lazy = big
        .lazy()
        .filter(col("i32").is_not_null())
        .with_columns([(col("f64") * lit(2.0)).alias("f2")])
        .top_k(&[("f2", false), ("s", true)], 7)
        .select_exprs([col("f2"), col("s")]);
    let eager = big
        .filter(col("i32").is_not_null())
        .and_then(|d| d.with_columns([(col("f64") * lit(2.0)).alias("f2")]))
        .and_then(|d| d.top_k(&[("f2", false), ("s", true)], 7))
        .and_then(|d| d.select_exprs([col("f2"), col("s")]));
    assert_same(&lazy, eager);
}

#[test]
#[ignore = "M2: lazy top_k not implemented yet"]
fn test_errors_match_eager() {
    type Lazy = fn(&DataFrame) -> LazyFrame;
    type Eager = fn(&DataFrame) -> Result<DataFrame, RusticFramesError>;
    let cases: [(Lazy, Eager); 3] = [
        (|df| df.lazy().top_k(&[], 3), |df| df.top_k(&[], 3)),
        (
            |df| df.lazy().top_k(&[("nope", true)], 3),
            |df| df.top_k(&[("nope", true)], 3),
        ),
        // Even for k = 0 the keys are checked.
        (
            |df| df.lazy().top_k(&[("i32", true), ("nope", true)], 0),
            |df| df.top_k(&[("i32", true), ("nope", true)], 0),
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
}

#[test]
#[ignore = "M2: lazy top_k not implemented yet"]
fn test_explain() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 3]),
        Series::from("b", vec![0.5, 1.5, 2.5]),
    ])
    .unwrap();
    let base = "DATAFRAME [a, b] (3 rows)\n";
    assert_eq!(
        df.lazy().top_k(&[("a", false), ("b", true)], 10).explain(),
        format!("TOP_K 10 BY [a DESC, b ASC]\n  {base}")
    );
    let explain = |options| df.lazy().top_k_with(&[("b", true)], 0, options).explain();
    assert_eq!(
        explain(SortOptions::new()),
        format!("TOP_K 0 BY [b ASC]\n  {base}")
    );
    assert_eq!(
        explain(SortOptions::new().nulls_last(false)),
        format!("TOP_K 0 BY [b ASC] (nulls_last=false)\n  {base}")
    );
    assert_eq!(
        explain(SortOptions::new().nan_is_null(false)),
        format!("TOP_K 0 BY [b ASC] (nan_is_null=false)\n  {base}")
    );
    assert_eq!(
        explain(SortOptions::new().nulls_last(false).nan_is_null(false)),
        format!("TOP_K 0 BY [b ASC] (nulls_last=false, nan_is_null=false)\n  {base}")
    );
    // A sort followed by a head stays two nodes: the plan is printed as built.
    assert_eq!(
        df.lazy().sort_by_desc("a").head(2).explain(),
        format!("HEAD 2\n  SORT BY [a DESC]\n    {base}")
    );
    assert_eq!(
        df.lazy().top_k(&[], 1).explain(),
        format!("TOP_K 1 BY []\n  {base}")
    );
}
