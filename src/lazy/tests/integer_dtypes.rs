//! Arithmetic in every integer dtype in lazy plans: the eager result bit for
//! bit, in whole steps and streamed, over frames and Parquet scans, the
//! dtypes in the plan's schema, and the errors of the eager chain.

use super::streaming::{check, parquet_file};
use super::{assert_same, assert_schema_matches};
use crate::lazy::optimize::analysis::may_fail;
use crate::lazy::scan_parquet;
use crate::{
    AggExpr, DataFrame, Expr, LazyFrame, RusticFramesError, Series, col, lit, read_parquet,
};
use arrow::array::{ArrayRef, Int64Array};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use std::sync::Arc;

const INTEGERS: [(&str, DataType); 8] = [
    ("i8", DataType::Int8),
    ("i16", DataType::Int16),
    ("i32", DataType::Int32),
    ("i64", DataType::Int64),
    ("u8", DataType::UInt8),
    ("u16", DataType::UInt16),
    ("u32", DataType::UInt32),
    ("u64", DataType::UInt64),
];

// A column of each integer dtype, 30 rows from 1 to 11 with nulls at
// different rows of each, and a key.
fn frame() -> DataFrame {
    let column = |(c, (name, dtype)): (usize, &(&str, DataType))| {
        let value = move |i: usize| (i % (6 + c) != 4).then_some((i * (c + 3) % 11 + 1) as i64);
        let ints: ArrayRef = Arc::new(Int64Array::from_iter((0..30).map(value)));
        Series::new(*name, cast(&ints, dtype).unwrap())
    };
    let mut columns: Vec<Series> = INTEGERS.iter().enumerate().map(column).collect();
    columns.push(Series::from(
        "k",
        (0..30).map(|i| i % 4).collect::<Vec<_>>(),
    ));
    DataFrame::new(columns).unwrap()
}

// `+`, `*` and `%` of every two columns, but `%` of a signed one with the
// UInt64 (they meet in Float64), and `-` from a literal.
fn expressions() -> Vec<Expr> {
    let mut out = Vec::new();
    for (l, left) in &INTEGERS {
        out.push(lit(100) - col(l));
        for (r, right) in &INTEGERS {
            out.extend([col(l) + col(r), col(l) * col(r)]);
            let unsigned = [left, right].map(|t| t.is_unsigned_integer());
            let wide = [left, right].contains(&&DataType::UInt64);
            if !wide || unsigned == [true, true] {
                out.push(col(l) % col(r));
            }
        }
    }
    out
}

fn eager(df: &DataFrame) -> Result<DataFrame, RusticFramesError> {
    df.filter((col("u8") * lit(3)).gt(col("i8") + lit(5)))?
        .select(expressions())
}

fn lazy(lf: LazyFrame) -> LazyFrame {
    lf.filter((col("u8") * lit(3)).gt(col("i8") + lit(5)))
        .select(expressions())
}

#[test]
#[ignore = "M5: integer dtype coverage not implemented yet"]
fn test_integer_arithmetic_collects_and_streams_like_eager() {
    let df = frame();
    assert!(eager(&df).unwrap().shape().0 > 5);
    let lf = lazy(df.clone().lazy());
    assert_same(&lf, eager(&df));
    assert_schema_matches(&lf, &lf.collect().unwrap());
    check(&lf, eager(&df));
}

#[test]
#[ignore = "M5: integer dtype coverage not implemented yet"]
fn test_integer_arithmetic_over_a_parquet_scan() {
    let file = parquet_file(&frame(), 8, true);
    let path = file.path.to_str().unwrap();
    let df = read_parquet(path).unwrap();
    let lf = lazy(scan_parquet(path).unwrap());
    assert_same(&lf, eager(&df));
    check(&lf, eager(&df));
}

#[test]
#[ignore = "M5: integer dtype coverage not implemented yet"]
fn test_group_by_of_computed_integers_over_a_parquet_scan() {
    let file = parquet_file(&frame(), 8, true);
    let path = file.path.to_str().unwrap();
    let df = read_parquet(path).unwrap();
    for (name, _) in &INTEGERS {
        let computed = || [(col(name) * lit(3) + col(name)).alias("x")];
        let aggs = [
            AggExpr::sum("x").alias("sum"),
            AggExpr::min("x").alias("min"),
            AggExpr::max("x").alias("max"),
            AggExpr::count("x").alias("count"),
        ];
        let want = df
            .filter(col("u16").gt(lit(2)))
            .and_then(|d| d.with_columns(computed()))
            .and_then(|d| d.group_by("k")?.agg(&aggs));
        let scan = scan_parquet(path).unwrap();
        let lf = scan
            .filter(col("u16").gt(lit(2)))
            .with_columns(computed())
            .group_by("k")
            .agg(&aggs);
        assert!(want.is_ok(), "{name}: {want:?}");
        check(&lf, want);
    }
}

// The common type of each pair, read from the plan without running it.
#[test]
#[ignore = "M5: integer dtype coverage not implemented yet"]
fn test_schema_and_explain_of_integer_arithmetic() {
    let lf = frame().lazy().select([
        col("i8") + col("i8"),
        col("u8") - lit(1),
        col("i8") * col("u8"),
        col("u8") % col("u16"),
        col("u16") + col("u32"),
        col("u32") * col("u64"),
        col("i16") - col("i8"),
    ]);
    let schema = lf.schema().unwrap();
    let dtypes: Vec<&DataType> = schema.fields().iter().map(|f| f.data_type()).collect();
    let want = [
        DataType::Int8,
        DataType::UInt8,
        DataType::Int16,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Int16,
    ];
    assert_eq!(dtypes, want.iter().collect::<Vec<_>>());
    assert_eq!(
        lf.explain(),
        "SELECT [i8 + i8, u8 - 1, i8 * u8, u8 % u16, u16 + u32, u32 * u64, i16 - i8]\n  \
         DATAFRAME [i8, i16, i32, i64, u8, u16, u32, u64, k] (30 rows)\n"
    );
}

// An overflow in any row that reaches the operation is the eager error, and
// one in a row the filter drops is none: no rewrite moves the operation.
#[test]
#[ignore = "M5: integer dtype coverage not implemented yet"]
fn test_integer_overflow_in_a_plan_is_the_eager_error() {
    for (name, dtype) in &INTEGERS {
        let input = frame().head(0);
        assert!(may_fail(&(col(name) - col(name)), &input), "{name}");
        let max = match dtype {
            DataType::UInt64 => u64::MAX as i128,
            _ => {
                let bits = 8 * dtype.primitive_width().unwrap() as u32;
                (1i128 << (bits - u32::from(dtype.is_signed_integer()))) - 1
            }
        };
        let limit = Series::from("v", vec![max.to_string(); 20]);
        let df = DataFrame::new(vec![
            Series::from("a", (0..20).collect::<Vec<i32>>()),
            Series::new("v", cast(limit.data(), dtype).unwrap()),
            Series::new(
                "one",
                cast(
                    &Int64Array::from((0..20).map(|i| i64::from(i >= 12)).collect::<Vec<_>>()),
                    dtype,
                )
                .unwrap(),
            ),
        ])
        .unwrap();
        for (keep, fails) in [(18, true), (12, false)] {
            let filter = || col("a").lt(lit(keep));
            let sum = || [col("v") + col("one")];
            let want = df.filter(filter()).and_then(|d| d.select(sum()));
            if fails {
                let error = format!("{:?}", want.as_ref().unwrap_err());
                let text = format!("{max} + 1 overflows {dtype:?} at index 12");
                assert_eq!(error, format!("ArithmeticOverflow(\"{text}\")"));
            } else {
                assert!(want.is_ok(), "{want:?}");
            }
            check(&df.clone().lazy().filter(filter()).select(sum()), want);
        }
    }
}
