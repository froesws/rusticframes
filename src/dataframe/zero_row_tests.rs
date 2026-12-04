//! Characterization: every eager operation gives a zero-row input the
//! column names, dtypes and date formats it gives a non-empty one, and the
//! same type-level errors.
//!
//! `LazyFrame::schema` relies on this: it runs the plan's eager operations
//! on zero-row frames to learn the result schema without reading data.

use crate::{
    AggExpr, AggOptions, DataFrame, Expr, GroupByOptions, JoinOptions, RusticFramesError, Series,
    SortOptions, col, lit, lit_date,
};
use std::sync::Arc;

// One column per dtype the operations treat differently, with nulls, NaN
// and -0.0, and a date column with a date format.
fn fixture() -> DataFrame {
    let dates = arrow::array::Date32Array::from(vec![Some(9000), None, Some(9100), Some(9000)]);
    DataFrame::new(vec![
        Series::from("i32", vec![Some(3i32), None, Some(-1), Some(3)]),
        Series::from("i64", vec![Some(10i64), Some(20), None, Some(10)]),
        Series::from("u8", vec![Some(1u8), Some(2), Some(3), None]),
        Series::from("f32", vec![Some(1.5f32), Some(f32::NAN), None, Some(-0.0)]),
        Series::from("f64", vec![Some(0.25), None, Some(f64::NAN), Some(-0.0)]),
        Series::from("s", vec![Some("PROMO x"), Some("b"), None, Some("PROMO y")]),
        Series::from("b", vec![Some(true), None, Some(false), Some(true)]),
        Series::new("d", Arc::new(dates)).with_date_format("DD/MM/YYYY"),
    ])
    .unwrap()
}

#[track_caller]
fn same_schema(what: &str, full: &DataFrame, empty: &DataFrame) {
    assert_eq!(full.column_names(), empty.column_names(), "{what}: names");
    for (f, e) in full.columns().iter().zip(empty.columns()) {
        assert_eq!(f.dtype(), e.dtype(), "{what}: dtype of {}", f.name());
        assert_eq!(
            f.date_format,
            e.date_format,
            "{what}: date format of {}",
            f.name()
        );
    }
}

// `op` over the fixture and over its zero-row head: same schema, or errors
// of the same variant and message.
#[track_caller]
fn check(what: &str, op: impl Fn(&DataFrame) -> Result<DataFrame, RusticFramesError>) {
    let df = fixture();
    match (op(&df), op(&df.head(0))) {
        (Ok(full), Ok(empty)) => same_schema(what, &full, &empty),
        (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}"),
        (a, b) => panic!("{what}: {a:?} on data vs {b:?} on zero rows"),
    }
}

fn exprs() -> Vec<Expr> {
    let numeric = ["i32", "i64", "u8", "f32", "f64"];
    let mut out = Vec::new();
    for l in numeric {
        for r in numeric {
            out.push(col(l) + col(r));
            out.push(col(l) - col(r));
            out.push(col(l) * col(r));
            out.push(col(l) / col(r));
            out.push(col(l).lt(col(r)));
        }
        out.push(col(l) + lit(1));
        out.push(col(l) * lit(1.5));
        out.push(lit(2) - col(l));
        out.push(col(l) / lit(2));
        out.push(col(l).eq(lit(3)));
        out.push(col(l).gt_eq(lit(0.5)));
        out.push(col(l).is_in([1, 2]));
        out.push(col(l).between(lit(0), lit(2)));
    }
    out.extend([
        col("i32") % lit(2),
        col("i64") % col("i32"),
        col("f64") % lit(0.5),
        col("s").eq(lit("b")),
        col("s").lt(col("s")),
        col("s").starts_with("PROMO"),
        col("s").is_in(["b", "x"]),
        col("d").gt(lit_date(1995, 3, 15)),
        col("d").eq(col("d")),
        col("b") & col("b"),
        col("b") | col("i32").gt(lit(0)),
        !col("b"),
        !col("i32").is_null(),
        col("f64").is_not_null(),
        lit(1),
        lit(1.5),
        lit("x"),
        lit(true),
        lit_date(2020, 1, 2),
        lit(1) + lit(2.5),
        (col("i32") * (lit(1.0) - col("f64"))).alias("revenue"),
        col("d").alias("when"),
        col("s").alias("i32"),
    ]);
    out
}

#[test]
fn test_filter_keeps_the_schema_on_zero_rows() {
    let predicates = [
        col("i32").gt(lit(0)),
        col("s").starts_with("PROMO") & col("f64").is_null(),
        col("d").lt(lit_date(1995, 1, 1)),
        col("b"),
        lit(true),
        col("u8").is_in([1, 3]),
        // Errors: not a boolean, unknown column.
        col("i32"),
        col("i32") + lit(1),
        col("nope").gt(lit(1)),
    ];
    for p in predicates {
        check(&format!("filter {p}"), |df| df.filter(p.clone()));
    }
}

#[test]
fn test_select_exprs_and_with_columns_keep_the_schema_on_zero_rows() {
    for e in exprs() {
        check(&format!("select_exprs [{e}]"), |df| {
            df.select_exprs([e.clone()])
        });
        check(&format!("with_columns [{e}]"), |df| {
            df.with_columns([e.clone().alias("new")])
        });
    }
    check("select_exprs all", |df| {
        df.select_exprs(
            exprs()
                .into_iter()
                .enumerate()
                .map(|(i, e)| e.alias(&format!("e{i}"))),
        )
    });
    check("select_exprs []", |df| df.select_exprs([]));
    check("with_columns []", |df| df.with_columns([]));
}

#[test]
fn test_expression_type_errors_are_the_same_on_zero_rows() {
    let errors = [
        col("s") + lit(1),
        col("s") * col("i32"),
        col("b") + col("b"),
        col("d") + lit(1),
        col("i32") & col("b"),
        !col("s"),
        col("i32").starts_with("x"),
        col("s").gt(lit(1)),
        col("nope"),
        col("i32") + col("nope"),
        col("i32").alias("a").alias("a"),
    ];
    for e in errors {
        check(&format!("select_exprs [{e}]"), |df| {
            df.select_exprs([e.clone()])
        });
    }
    check("duplicate names", |df| {
        df.select_exprs([col("i32"), col("i64").alias("i32")])
    });
    check("duplicate new names", |df| {
        df.with_columns([lit(1).alias("x"), lit(2).alias("x")])
    });
}

#[test]
fn test_group_by_aggregates_keep_the_schema_on_zero_rows() {
    let columns = ["i32", "i64", "u8", "f32", "f64", "s", "b", "d"];
    let keys: [&[&str]; 6] = [
        &["i32"],
        &["f64"],
        &["s"],
        &["b"],
        &["d"],
        &["s", "f32", "d"],
    ];
    for dropna in [false, true] {
        for nan_is_null in [false, true] {
            let options = GroupByOptions::new()
                .dropna(dropna)
                .nan_is_null(nan_is_null);
            for keys in keys {
                for c in columns {
                    let aggs = [
                        AggExpr::count(),
                        AggExpr::sum(c),
                        AggExpr::sum_with(c, AggOptions::new().skipna(false)),
                        AggExpr::mean(c),
                        AggExpr::mean_with(c, AggOptions::new().skipna(false)),
                        AggExpr::min(c),
                        AggExpr::max(c),
                    ];
                    for agg in aggs {
                        check(&format!("group_by {keys:?} {options:?} {agg}"), |df| {
                            df.group_by_with(keys, options)?
                                .agg(std::slice::from_ref(&agg))
                        });
                    }
                }
            }
        }
    }
    check("group_by unknown key", |df| df.group_by("nope")?.count());
    check("group_by no key", |df| df.group_by_columns(&[])?.count());
}

#[test]
fn test_sort_and_top_k_keep_the_schema_on_zero_rows() {
    let bys: [&[(&str, bool)]; 6] = [
        &[("i32", true)],
        &[("f64", false), ("s", true)],
        &[("d", true), ("b", false), ("u8", true)],
        &[("f32", false)],
        &[("nope", true)],
        &[],
    ];
    for by in bys {
        for nulls_last in [false, true] {
            for nan_is_null in [false, true] {
                let options = SortOptions::new()
                    .nulls_last(nulls_last)
                    .nan_is_null(nan_is_null);
                check(&format!("sort {by:?} {options:?}"), |df| {
                    df.sort_by_columns_with(by, options)
                });
                for k in [0, 1, 3, 100] {
                    check(&format!("top_k {k} {by:?} {options:?}"), |df| {
                        df.top_k_with(by, k, options)
                    });
                }
            }
        }
    }
}

#[test]
fn test_joins_keep_the_schema_on_zero_rows() {
    // The right side shares key and value names with the left one, so the
    // `_right` renaming is exercised.
    let right = |df: &DataFrame| {
        df.select_exprs([
            col("i32"),
            col("s"),
            col("f64"),
            col("d").alias("rd"),
            col("i64").alias("r"),
        ])
    };
    let keys: [(&[&str], &[&str]); 6] = [
        (&["i32"], &["i32"]),
        (&["s"], &["s"]),
        (&["i32", "s"], &["i32", "s"]),
        (&["f64"], &["f64"]),
        (&["d"], &["rd"]),
        (&["i64"], &["r"]),
    ];
    for (left_on, right_on) in keys {
        for nulls_equal in [false, true] {
            for nan_is_null in [false, true] {
                let options = JoinOptions::new()
                    .nulls_equal(nulls_equal)
                    .nan_is_null(nan_is_null);
                let what = format!("{left_on:?} = {right_on:?} {options:?}");
                type Join = fn(
                    &DataFrame,
                    &DataFrame,
                    &[&str],
                    &[&str],
                    JoinOptions,
                ) -> Result<DataFrame, RusticFramesError>;
                let joins: [(&str, Join); 3] = [
                    ("inner", DataFrame::join_inner_with),
                    ("left", DataFrame::join_left_with),
                    ("outer", DataFrame::join_outer_with),
                ];
                for (how, join) in joins {
                    // Either side, or both, without rows.
                    check(&format!("join {how} {what} both"), |df| {
                        join(df, &right(df)?, left_on, right_on, options)
                    });
                    check(&format!("join {how} {what} left empty"), |df| {
                        let full = fixture();
                        join(df, &right(&full)?, left_on, right_on, options)
                    });
                    check(&format!("join {how} {what} right empty"), |df| {
                        let full = fixture();
                        join(&full, &right(df)?, left_on, right_on, options)
                    });
                }
            }
        }
    }
    check("join unknown key", |df| df.join_inner(df, "nope", "i32"));
    check("join key types", |df| df.join_inner(df, "s", "i32"));
}

#[test]
fn test_concat_and_head_keep_the_schema_on_zero_rows() {
    check("concat two", |df| {
        DataFrame::concat(&[df.clone(), df.clone()])
    });
    check("concat with the full frame", |df| {
        DataFrame::concat(&[df.clone(), fixture()])
    });
    check("concat type mismatch", |df| {
        DataFrame::concat(&[df.clone(), df.with_columns([lit(1.5).alias("i32")])?])
    });
    check("concat column mismatch", |df| {
        DataFrame::concat(&[df.clone(), df.select_exprs([col("i32")])?])
    });
    for n in [0, 1, 10] {
        check(&format!("head {n}"), |df| Ok(df.head(n)));
    }
}
