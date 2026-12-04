//! Lazy `sort_by*` and `head`.

use super::{assert_same, check, fixture};
use crate::test_util::assert_bit_identical;
use crate::{DataFrame, RusticFramesError, Series, SortOptions, col, lit};

const COLUMNS: [&str; 8] = ["i32", "i64", "u8", "f32", "f64", "s", "b", "d"];

// Single and multi-column keys over every dtype, with ties (so stability
// shows), nulls, NaN and -0.0.
const BYS: [&[(&str, bool)]; 8] = [
    &[("i32", true)],
    &[("f64", false)],
    &[("f32", true), ("i32", false)],
    &[("s", false), ("d", true)],
    &[("b", true), ("f64", true), ("u8", false)],
    &[("d", false), ("s", true), ("f32", false), ("i64", true)],
    &[("u8", true), ("b", false)],
    &[("i64", false), ("i64", true)],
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

#[test]
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_sort_by_columns_matches_eager_for_every_option() {
    for by in BYS {
        assert!(fixture().sort_by_columns(by).is_ok(), "{by:?}");
        check(
            |df| df.lazy().sort_by_columns(by),
            |df| df.sort_by_columns(by),
        );
        for options in every_sort_options() {
            check(
                |df| df.lazy().sort_by_columns_with(by, options),
                |df| df.sort_by_columns_with(by, options),
            );
        }
    }
}

#[test]
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_single_column_sorts_match_eager() {
    for c in COLUMNS {
        check(|df| df.lazy().sort_by_asc(c), |df| df.sort_by_asc(c));
        check(|df| df.lazy().sort_by_desc(c), |df| df.sort_by_desc(c));
        for ascending in [true, false] {
            check(
                |df| df.lazy().sort_by(c, ascending),
                |df| df.sort_by(c, ascending),
            );
            // The sugar builds the same plan as its general form.
            let lf = fixture().lazy();
            assert_eq!(
                lf.sort_by(c, ascending).explain(),
                lf.sort_by_columns_with(&[(c, ascending)], SortOptions::default())
                    .explain()
            );
        }
        let lf = fixture().lazy();
        assert_eq!(lf.sort_by_asc(c).explain(), lf.sort_by(c, true).explain());
        assert_eq!(lf.sort_by_desc(c).explain(), lf.sort_by(c, false).explain());
    }
}

#[test]
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_sort_is_stable_like_eager() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![2i32, 1, 2, 1, 2, 1]),
        Series::from("row", vec![0i32, 1, 2, 3, 4, 5]),
    ])
    .unwrap();
    for ascending in [true, false] {
        let out = df.lazy().sort_by("k", ascending).collect().unwrap();
        assert_bit_identical(&out, &df.sort_by("k", ascending).unwrap());
    }
    let out = df.lazy().sort_by_asc("k").collect().unwrap();
    let rows: Vec<String> = (0..6)
        .map(|i| out.select("row").unwrap().value_at(i).unwrap())
        .collect();
    assert_eq!(rows, ["1", "3", "5", "0", "2", "4"]);
}

#[test]
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_head_matches_eager() {
    for n in [0, 1, 3, 7, 8, 9, 100] {
        check(|df| df.lazy().head(n), |df| Ok(df.head(n)));
        check(
            |df| df.lazy().filter(col("i32").is_not_null()).head(n),
            |df| Ok(df.filter(col("i32").is_not_null())?.head(n)),
        );
    }
    let empty = DataFrame::new(vec![]).unwrap();
    assert_same(&empty.lazy().head(3), Ok(empty.head(3)));
}

#[test]
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_sort_then_head_is_top_k() {
    // What M3 will rewrite into a TopK node: the same rows in the same order.
    for by in BYS {
        for options in every_sort_options() {
            for k in [0, 1, 3, 8, 20] {
                check(
                    |df| df.lazy().sort_by_columns_with(by, options).head(k),
                    |df| df.top_k_with(by, k, options),
                );
            }
        }
    }
}

#[test]
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_errors_match_eager() {
    type Lazy = fn(&DataFrame) -> crate::LazyFrame;
    type Eager = fn(&DataFrame) -> Result<DataFrame, RusticFramesError>;
    let cases: [(Lazy, Eager); 4] = [
        (
            |df| df.lazy().sort_by_columns(&[]),
            |df| df.sort_by_columns(&[]),
        ),
        (
            |df| df.lazy().sort_by_asc("nope"),
            |df| df.sort_by_asc("nope"),
        ),
        (
            |df| df.lazy().sort_by_columns(&[("i32", true), ("nope", false)]),
            |df| df.sort_by_columns(&[("i32", true), ("nope", false)]),
        ),
        // A head over a failing step fails with that step's error.
        (
            |df| df.lazy().sort_by_desc("nope").head(1),
            |df| Ok(df.sort_by_desc("nope")?.head(1)),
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
#[ignore = "M2: lazy sort and head not implemented yet"]
fn test_explain() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 3]),
        Series::from("b", vec![0.5, 1.5, 2.5]),
    ])
    .unwrap();
    let base = "DATAFRAME [a, b] (3 rows)\n";
    assert_eq!(
        df.lazy().sort_by_asc("a").explain(),
        format!("SORT BY [a ASC]\n  {base}")
    );
    assert_eq!(
        df.lazy()
            .sort_by_columns(&[("a", true), ("b", false)])
            .explain(),
        format!("SORT BY [a ASC, b DESC]\n  {base}")
    );
    let explain = |options| {
        df.lazy()
            .sort_by_columns_with(&[("b", false)], options)
            .explain()
    };
    assert_eq!(
        explain(SortOptions::new()),
        format!("SORT BY [b DESC]\n  {base}")
    );
    assert_eq!(
        explain(SortOptions::new().nulls_last(false)),
        format!("SORT BY [b DESC] (nulls_last=false)\n  {base}")
    );
    assert_eq!(
        explain(SortOptions::new().nan_is_null(false)),
        format!("SORT BY [b DESC] (nan_is_null=false)\n  {base}")
    );
    assert_eq!(
        explain(SortOptions::new().nulls_last(false).nan_is_null(false)),
        format!("SORT BY [b DESC] (nulls_last=false, nan_is_null=false)\n  {base}")
    );
    assert_eq!(df.lazy().head(10).explain(), format!("HEAD 10\n  {base}"));
    assert_eq!(
        df.lazy()
            .sort_by_desc("a")
            .head(0)
            .filter(col("a").gt(lit(1)))
            .explain(),
        format!("FILTER a > 1\n  HEAD 0\n    SORT BY [a DESC]\n      {base}")
    );
    // Not validated.
    assert_eq!(
        df.lazy().sort_by_columns(&[]).explain(),
        format!("SORT BY []\n  {base}")
    );
}
