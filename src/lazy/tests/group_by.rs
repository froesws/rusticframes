//! Lazy group-by: `group_by`, `group_by_columns`, `group_by_with` and the
//! `LazyGroupBy` aggregates.

use super::{assert_same, check, fixture};
use crate::lazy::LazyFrame;
use crate::{AggExpr, AggOptions, DataFrame, GroupByOptions, RusticFramesError, Series, col, lit};
use arrow::datatypes::DataType;

const KEYS: [&[&str]; 7] = [
    &["i32"],
    &["f64"],
    &["s"],
    &["b"],
    &["d"],
    &["u8", "s"],
    &["s", "f32", "d"],
];

const NUMERIC: [&str; 5] = ["i32", "i64", "u8", "f32", "f64"];

fn every_group_by_options() -> Vec<GroupByOptions> {
    let mut out = Vec::new();
    for dropna in [false, true] {
        for nan_is_null in [false, true] {
            out.push(
                GroupByOptions::new()
                    .dropna(dropna)
                    .nan_is_null(nan_is_null),
            );
        }
    }
    out
}

// Every aggregate of every numeric column, with both `skipna` values.
fn numeric_aggs() -> Vec<AggExpr> {
    let mut out = vec![AggExpr::size()];
    for c in NUMERIC {
        for skipna in [true, false] {
            let options = AggOptions::new().skipna(skipna);
            out.push(AggExpr::sum_with(c, options).alias(&format!("{c}_sum_{skipna}")));
            out.push(AggExpr::mean_with(c, options).alias(&format!("{c}_mean_{skipna}")));
        }
        out.push(AggExpr::min(c));
        out.push(AggExpr::max(c));
    }
    out
}

#[test]
fn test_agg_matches_eager_for_every_option() {
    let aggs = numeric_aggs();
    for keys in KEYS {
        for options in every_group_by_options() {
            // All aggregates at once; the key columns are among them, so the
            // `_agg` suffix shows up too.
            let valid = aggs
                .iter()
                .filter(|a| {
                    fixture()
                        .group_by_with(keys, options)
                        .and_then(|g| g.agg(std::slice::from_ref(a)))
                        .is_ok()
                })
                .cloned()
                .collect::<Vec<_>>();
            assert_eq!(valid.len(), aggs.len(), "{keys:?}");
            check(
                |df| df.lazy().group_by_with(keys, options).agg(&aggs),
                |df| df.group_by_with(keys, options)?.agg(&aggs),
            );
            // One at a time, with the default names.
            for c in NUMERIC {
                for skipna in [true, false] {
                    let o = AggOptions::new().skipna(skipna);
                    check(
                        |df| df.lazy().group_by_with(keys, options).sum_with(c, o),
                        |df| df.group_by_with(keys, options)?.sum_with(c, o),
                    );
                    check(
                        |df| df.lazy().group_by_with(keys, options).mean_with(c, o),
                        |df| df.group_by_with(keys, options)?.mean_with(c, o),
                    );
                }
            }
        }
    }
}

#[test]
fn test_sugar_matches_eager() {
    for c in NUMERIC {
        check(
            |df| df.lazy().group_by("s").sum(c),
            |df| df.group_by("s")?.sum(c),
        );
        check(
            |df| df.lazy().group_by("s").mean(c),
            |df| df.group_by("s")?.mean(c),
        );
        check(
            |df| df.lazy().group_by("d").min(c),
            |df| df.group_by("d")?.min(c),
        );
        check(
            |df| df.lazy().group_by("b").max(c),
            |df| df.group_by("b")?.max(c),
        );
        let keys = ["b", "i32"];
        check(
            |df| df.lazy().group_by_columns(&keys).sum(c),
            |df| df.group_by_columns(&keys)?.sum(c),
        );
        check(
            |df| df.lazy().group_by_columns(&keys).mean(c),
            |df| df.group_by_columns(&keys)?.mean(c),
        );
    }
    for key in ["i32", "i64", "u8", "f32", "f64", "s", "b", "d"] {
        check(
            |df| df.lazy().group_by(key).size(),
            |df| df.group_by(key)?.size(),
        );
    }
    // A key aggregated: the `_agg` suffix.
    check(
        |df| df.lazy().group_by("i32").sum("i32"),
        |df| df.group_by("i32")?.sum("i32"),
    );
}

#[test]
fn test_sugar_is_agg_of_one() {
    let skip = AggOptions::new().skipna(false);
    type Sugar = fn(&crate::lazy::LazyGroupBy) -> LazyFrame;
    let pairs: [(Sugar, AggExpr); 7] = [
        (|g| g.size(), AggExpr::size()),
        (|g| g.sum("f64"), AggExpr::sum("f64")),
        (
            |g| g.sum_with("f64", AggOptions::new().skipna(false)),
            AggExpr::sum_with("f64", skip),
        ),
        (|g| g.mean("f32"), AggExpr::mean("f32")),
        (
            |g| g.mean_with("f32", AggOptions::new().skipna(false)),
            AggExpr::mean_with("f32", skip),
        ),
        (|g| g.min("i64"), AggExpr::min("i64")),
        (|g| g.max("u8"), AggExpr::max("u8")),
    ];
    for (sugar, agg) in pairs {
        let grouped = fixture().lazy().group_by_columns(&["s", "b"]);
        let one = grouped.agg(&[agg]);
        assert_eq!(sugar(&grouped).explain(), one.explain());
        assert_same(&sugar(&grouped), one.collect());
        // group_by(c) is group_by_columns(&[c]).
        let single = fixture().lazy().group_by("s");
        assert_eq!(
            sugar(&single).explain(),
            sugar(&fixture().lazy().group_by_columns(&["s"])).explain()
        );
    }
}

#[test]
fn test_single_aggregates_fail_like_agg_of_one() {
    // Keys named like the aggregate's default name and its `_agg` variant,
    // so the output name clashes, over an aggregate that also fails on its
    // own (unsupported dtype, unknown column): every form must give the
    // error of `agg(&[one])`, which checks names first.
    let df = DataFrame::new(vec![
        Series::from("s", vec!["a", "b", "a"]),
        Series::from("s_sum", vec![1i32, 2, 1]),
        Series::from("s_sum_agg", vec![1i32, 2, 1]),
        Series::from("s_mean", vec![1i32, 2, 1]),
        Series::from("s_mean_agg", vec![1i32, 2, 1]),
        Series::from("nope_min", vec![1i32, 2, 1]),
        Series::from("nope_min_agg", vec![1i32, 2, 1]),
        Series::from("s_max", vec![1i32, 2, 1]),
        Series::from("s_max_agg", vec![1i32, 2, 1]),
        Series::from("size", vec![1i32, 2, 1]),
        Series::from("size_agg", vec![1i32, 2, 1]),
    ])
    .unwrap();
    let skip = AggOptions::new().skipna(false);
    type Eager =
        fn(&crate::dataframe::groupby::GroupedDataFrame) -> Result<DataFrame, RusticFramesError>;
    type Sugar = fn(&crate::lazy::LazyGroupBy) -> LazyFrame;
    let cases: [(&[&str], Eager, Sugar, AggExpr, &str); 7] = [
        (
            &["s_sum", "s_sum_agg"],
            |g| g.sum("s"),
            |g| g.sum("s"),
            AggExpr::sum("s"),
            "s_sum_agg",
        ),
        (
            &["s_sum", "s_sum_agg"],
            |g| g.sum_with("s", AggOptions::new().skipna(false)),
            |g| g.sum_with("s", AggOptions::new().skipna(false)),
            AggExpr::sum_with("s", skip),
            "s_sum_agg",
        ),
        (
            &["s_mean", "s_mean_agg"],
            |g| g.mean("s"),
            |g| g.mean("s"),
            AggExpr::mean("s"),
            "s_mean_agg",
        ),
        (
            &["s_mean", "s_mean_agg"],
            |g| g.mean_with("s", AggOptions::new().skipna(false)),
            |g| g.mean_with("s", AggOptions::new().skipna(false)),
            AggExpr::mean_with("s", skip),
            "s_mean_agg",
        ),
        (
            &["nope_min", "nope_min_agg"],
            |g| g.min("nope"),
            |g| g.min("nope"),
            AggExpr::min("nope"),
            "nope_min_agg",
        ),
        (
            &["s_max", "s_max_agg"],
            |g| g.max("s"),
            |g| g.max("s"),
            AggExpr::max("s"),
            "s_max_agg",
        ),
        (
            &["size", "size_agg"],
            |g| g.size(),
            |g| g.size(),
            AggExpr::size(),
            "size_agg",
        ),
    ];
    for (keys, eager, sugar, agg, name) in cases {
        let grouped = df.group_by_columns(keys).unwrap();
        let single = eager(&grouped);
        let of_one = grouped.agg(std::slice::from_ref(&agg));
        assert_eq!(format!("{single:?}"), format!("{of_one:?}"), "{agg}");
        assert!(
            matches!(&single, Err(RusticFramesError::DuplicateColumnName(n)) if n == name),
            "{agg}: {single:?}"
        );
        assert_same(&sugar(&df.lazy().group_by_columns(keys)), single);
    }
}

#[test]
fn test_schema() {
    let df = fixture();
    let lf = df.lazy().group_by("s").agg(&[
        AggExpr::sum("i32"),
        AggExpr::sum("u8"),
        AggExpr::sum("f32"),
        AggExpr::mean("i32"),
        AggExpr::size(),
        AggExpr::min("d"),
    ]);
    let schema = lf.schema().unwrap();
    let dtypes: Vec<&DataType> = schema.fields().iter().map(|f| f.data_type()).collect();
    let eager = df
        .group_by("s")
        .unwrap()
        .agg(&[
            AggExpr::sum("i32"),
            AggExpr::sum("u8"),
            AggExpr::sum("f32"),
            AggExpr::mean("i32"),
            AggExpr::size(),
            AggExpr::min("d"),
        ])
        .unwrap();
    let eager_dtypes: Vec<&DataType> = eager.columns().iter().map(|c| c.dtype()).collect();
    assert_eq!(dtypes, eager_dtypes);
    // Int32 sums widen to Int64, unsigned ones to UInt64.
    assert_eq!(dtypes[1], &DataType::Int64);
    assert_eq!(dtypes[2], &DataType::UInt64);
    // Known on zero rows.
    assert_eq!(
        df.head(0)
            .lazy()
            .group_by("s")
            .sum("i32")
            .schema()
            .unwrap()
            .field(1)
            .data_type(),
        &DataType::Int64
    );
    assert_same(&lf, Ok(eager));
}

#[test]
fn test_errors_match_eager() {
    type Agg = fn(&DataFrame) -> LazyFrame;
    type Eager = fn(&DataFrame) -> Result<DataFrame, RusticFramesError>;
    let cases: [(Agg, Eager); 9] = [
        // No key, a key twice, an unknown key.
        (
            |df| df.lazy().group_by_columns(&[]).size(),
            |df| df.group_by_columns(&[])?.size(),
        ),
        (
            |df| df.lazy().group_by_columns(&["s", "s"]).size(),
            |df| df.group_by_columns(&["s", "s"])?.size(),
        ),
        (
            |df| df.lazy().group_by("nope").size(),
            |df| df.group_by("nope")?.size(),
        ),
        // An unknown or unsupported aggregated column.
        (
            |df| df.lazy().group_by("s").sum("nope"),
            |df| df.group_by("s")?.sum("nope"),
        ),
        (
            |df| df.lazy().group_by("i32").sum("s"),
            |df| df.group_by("i32")?.sum("s"),
        ),
        (
            |df| df.lazy().group_by("i32").mean("b"),
            |df| df.group_by("i32")?.mean("b"),
        ),
        // No aggregate, two outputs with one name, an alias equal to a key.
        (
            |df| df.lazy().group_by("s").agg(&[]),
            |df| df.group_by("s")?.agg(&[]),
        ),
        (
            |df| {
                df.lazy()
                    .group_by("s")
                    .agg(&[AggExpr::size(), AggExpr::size()])
            },
            |df| df.group_by("s")?.agg(&[AggExpr::size(), AggExpr::size()]),
        ),
        (
            |df| {
                df.lazy()
                    .group_by("s")
                    .agg(&[AggExpr::sum("i32").alias("s")])
            },
            |df| df.group_by("s")?.agg(&[AggExpr::sum("i32").alias("s")]),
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
    assert!(matches!(
        fixture().lazy().group_by_columns(&[]).size().collect(),
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_chains_match_the_eager_chain() {
    // A Q1-like shape: derived columns, filter, many aggregates, then a
    // filter on an aggregate.
    let aggs = [
        AggExpr::sum("f64").alias("sum_f"),
        AggExpr::sum("rev").alias("sum_rev"),
        AggExpr::mean("i64").alias("avg_i"),
        AggExpr::size().alias("n"),
    ];
    check(
        |df| {
            df.lazy()
                .with_columns([(col("f64") * (lit(1.0) - col("f64"))).alias("rev")])
                .filter(col("i32").is_not_null())
                .group_by_columns(&["b", "s"])
                .agg(&aggs)
                .filter(col("n").gt(lit(0)))
        },
        |df| {
            df.with_columns([(col("f64") * (lit(1.0) - col("f64"))).alias("rev")])?
                .filter(col("i32").is_not_null())?
                .group_by_columns(&["b", "s"])?
                .agg(&aggs)?
                .filter(col("n").gt(lit(0)))
        },
    );
}

#[test]
fn test_explain() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "b"]),
        Series::from("j", vec![1i32, 2]),
        Series::from("v", vec![0.5, 1.5]),
    ])
    .unwrap();
    let base = "  DATAFRAME [k, j, v] (2 rows)\n";
    assert_eq!(
        df.lazy().group_by("k").sum("v").explain(),
        format!("AGGREGATE BY [k] [sum(v)]\n{base}")
    );
    assert_eq!(
        df.lazy()
            .group_by_columns(&["k", "j"])
            .agg(&[
                AggExpr::sum_with("v", AggOptions::new().skipna(false)),
                AggExpr::size(),
                AggExpr::mean("v").alias("avg_v"),
                AggExpr::min("v"),
                AggExpr::max("v"),
            ])
            .explain(),
        format!(
            "AGGREGATE BY [k, j] [sum(v, skipna=false), size(), mean(v) AS avg_v, min(v), max(v)]\n{base}"
        )
    );
    let explain = |options| df.lazy().group_by_with(&["k"], options).size().explain();
    assert_eq!(
        explain(GroupByOptions::new()),
        format!("AGGREGATE BY [k] [size()]\n{base}")
    );
    assert_eq!(
        explain(GroupByOptions::new().dropna(true)),
        format!("AGGREGATE BY [k] [size()] (dropna=true)\n{base}")
    );
    assert_eq!(
        explain(GroupByOptions::new().nan_is_null(false)),
        format!("AGGREGATE BY [k] [size()] (nan_is_null=false)\n{base}")
    );
    assert_eq!(
        explain(GroupByOptions::new().dropna(true).nan_is_null(false)),
        format!("AGGREGATE BY [k] [size()] (dropna=true, nan_is_null=false)\n{base}")
    );
    // Nothing is validated: no key, no aggregate, unknown names.
    assert_eq!(
        df.lazy().group_by_columns(&[]).agg(&[]).explain(),
        format!("AGGREGATE BY [] []\n{base}")
    );
    assert_eq!(
        df.lazy()
            .filter(col("j").gt(lit(1)))
            .group_by("nope")
            .mean("v")
            .explain(),
        format!("AGGREGATE BY [nope] [mean(v)]\n  FILTER j > 1\n  {base}")
    );
}

#[test]
fn test_size_matches_eager() {
    for keys in KEYS {
        for options in every_group_by_options() {
            check(
                |df| df.lazy().group_by_with(keys, options).size(),
                |df| df.group_by_with(keys, options)?.size(),
            );
            let aggs = [
                AggExpr::size(),
                AggExpr::sum("i32"),
                AggExpr::size().alias("n"),
            ];
            check(
                |df| df.lazy().group_by_with(keys, options).agg(&aggs),
                |df| df.group_by_with(keys, options)?.agg(&aggs),
            );
        }
    }
    let lf = fixture().lazy().group_by("s").size();
    assert_eq!(
        lf.explain(),
        "AGGREGATE BY [s] [size()]\n  DATAFRAME [i32, i64, u8, f32, f64, s, b, d] (8 rows)\n"
    );
    let schema = lf.schema().unwrap();
    assert_eq!(schema.field(1).name(), "size");
    assert_eq!(schema.field(1).data_type(), &DataType::Int64);
    assert_eq!(
        fixture()
            .lazy()
            .group_by("s")
            .agg(&[AggExpr::size()])
            .collect()
            .unwrap(),
        lf.collect().unwrap()
    );
}

const COLUMNS: [&str; 8] = ["i32", "i64", "u8", "f32", "f64", "s", "b", "d"];

#[test]
fn test_count_matches_eager() {
    use crate::CountMode;
    for keys in KEYS {
        for options in every_group_by_options() {
            for c in COLUMNS {
                check(
                    |df| df.lazy().group_by_with(keys, options).count(c),
                    |df| df.group_by_with(keys, options)?.count(c),
                );
                for mode in [CountMode::Valid, CountMode::Null, CountMode::All] {
                    check(
                        |df| df.lazy().group_by_with(keys, options).count_with(c, mode),
                        |df| df.group_by_with(keys, options)?.count_with(c, mode),
                    );
                }
            }
            let aggs = [
                AggExpr::count("f64"),
                AggExpr::count_with("f32", CountMode::Null),
                AggExpr::count_with("s", CountMode::All).alias("n"),
                AggExpr::size(),
                AggExpr::count("d"),
            ];
            check(
                |df| df.lazy().group_by_with(keys, options).agg(&aggs),
                |df| df.group_by_with(keys, options)?.agg(&aggs),
            );
        }
    }
    // Unknown columns fail like the eager group-by, after the names.
    check(
        |df| df.lazy().group_by("s").count("nope"),
        |df| df.group_by("s")?.count("nope"),
    );
    let twice = [AggExpr::count("nope"), AggExpr::count("nope")];
    check(
        |df| df.lazy().group_by("s").agg(&twice),
        |df| df.group_by("s")?.agg(&twice),
    );
    let lf = fixture().lazy().group_by("s").agg(&[
        AggExpr::count("f64"),
        AggExpr::count_with("b", CountMode::Null).alias("m"),
    ]);
    assert_eq!(
        lf.explain(),
        "AGGREGATE BY [s] [count(f64), count(b, mode=null) AS m]\n  \
         DATAFRAME [i32, i64, u8, f32, f64, s, b, d] (8 rows)\n"
    );
    let schema = lf.schema().unwrap();
    assert_eq!(schema.field(1).name(), "f64_count");
    assert_eq!(schema.field(1).data_type(), &DataType::Int64);
    assert_eq!(schema.field(2).data_type(), &DataType::Int64);
    // The sugar is `agg` of one.
    let g = fixture().lazy().group_by("s");
    assert_eq!(
        g.count("f64").explain(),
        g.agg(&[AggExpr::count("f64")]).explain()
    );
    assert_eq!(
        g.count_with("f64", CountMode::All).explain(),
        g.agg(&[AggExpr::count_with("f64", CountMode::All)])
            .explain()
    );
}

#[test]
#[ignore = "M5: Arrow count of NaN not implemented yet"]
fn test_count_with_options_matches_eager() {
    use crate::CountMode;
    let arrow = AggOptions::new().skipna(false);
    for keys in KEYS {
        for options in every_group_by_options() {
            for c in COLUMNS {
                for mode in [CountMode::Valid, CountMode::Null, CountMode::All] {
                    check(
                        |df| {
                            df.lazy()
                                .group_by_with(keys, options)
                                .count_with_options(c, mode, arrow)
                        },
                        |df| {
                            df.group_by_with(keys, options)?
                                .count_with_options(c, mode, arrow)
                        },
                    );
                }
            }
        }
    }
    let g = fixture().lazy().group_by("s");
    let lf = g.count_with_options("f64", CountMode::Null, arrow);
    assert_eq!(
        lf.explain(),
        "AGGREGATE BY [s] [count(f64, skipna=false, mode=null)]\n  \
         DATAFRAME [i32, i64, u8, f32, f64, s, b, d] (8 rows)\n"
    );
    assert_eq!(
        lf.explain(),
        g.agg(&[AggExpr::count_with_options("f64", CountMode::Null, arrow)])
            .explain()
    );
}
