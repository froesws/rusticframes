//! Operands of two numeric dtypes in lazy plans: the eager result bit for
//! bit, in whole steps and streamed, over frames and Parquet scans, with the
//! promoted dtypes in the plan's schema.

use super::streaming::{check, parquet_file};
use super::{assert_same, assert_schema_matches};
use crate::lazy::optimize::analysis::may_fail;
use crate::lazy::scan_parquet;
use crate::{DataFrame, Expr, LazyFrame, RusticFramesError, Series, col, lit, read_parquet};
use arrow::array::{ArrayRef, Int64Array};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use std::sync::Arc;

const NUMBERS: [(&str, DataType); 10] = [
    ("i8", DataType::Int8),
    ("i16", DataType::Int16),
    ("i32", DataType::Int32),
    ("i64", DataType::Int64),
    ("u8", DataType::UInt8),
    ("u16", DataType::UInt16),
    ("u32", DataType::UInt32),
    ("u64", DataType::UInt64),
    ("f32", DataType::Float32),
    ("f64", DataType::Float64),
];

// A column of each numeric dtype, 24 rows of small values with nulls at
// different rows of each.
fn frame() -> DataFrame {
    let column = |c: usize, (name, dtype): &(&str, DataType)| {
        let values = (0..24).map(|i| (i % (5 + c) != 3).then_some(((i * (c + 3)) % 11) as i64));
        let ints: ArrayRef = Arc::new(Int64Array::from_iter(values));
        Series::new(*name, cast(&ints, dtype).unwrap())
    };
    let columns = NUMBERS.iter().enumerate().map(|(c, n)| column(c, n));
    DataFrame::new(columns.collect()).unwrap()
}

// Every comparison, `+` and `/` of two columns of `frame` that evaluates.
fn expressions() -> Vec<Expr> {
    let first = frame().head(1);
    let mut out = Vec::new();
    for (l, _) in &NUMBERS {
        for (r, _) in &NUMBERS {
            out.extend([
                col(l).lt(col(r)),
                col(l).eq(col(r)),
                col(l) / col(r),
                col(l) * col(r) + col(l),
            ]);
        }
    }
    let all = out.len();
    out.retain(|e| e.evaluate(&first).is_ok());
    // Only `*` and `+` have pairs without a supported common type.
    assert!(out.len() > all * 9 / 10, "{} of {all}", out.len());
    out
}

fn eager(df: &DataFrame) -> Result<DataFrame, RusticFramesError> {
    df.filter(col("i32").lt_eq(col("f64")))?
        .select(expressions())
}

fn lazy(lf: LazyFrame) -> LazyFrame {
    lf.filter(col("i32").lt_eq(col("f64")))
        .select(expressions())
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_mixed_numeric_operands_collect_and_stream_like_eager() {
    let df = frame();
    let lf = lazy(df.clone().lazy());
    assert!(eager(&df).unwrap().shape().0 > 5);
    assert_same(&lf, eager(&df));
    check(&lf, eager(&df));
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_mixed_numeric_operands_over_a_parquet_scan() {
    let file = parquet_file(&frame(), 8, true);
    let path = file.path.to_str().unwrap();
    let df = read_parquet(path).unwrap();
    let lf = lazy(scan_parquet(path).unwrap());
    assert_same(&lf, eager(&df));
    check(&lf, eager(&df));
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_schema_and_explain_of_mixed_operands() {
    let lf = frame().lazy().filter(col("i32").lt(col("i64"))).select([
        col("i32") + col("i64"),
        col("i8") * col("i32"),
        col("i16") - col("u16"),
        col("i64") + col("u64"),
        col("i16") + col("f32"),
        col("i32") + col("f32"),
        col("f32") / col("f64"),
        col("i32").gt(col("f64")),
    ]);
    let schema = lf.schema().unwrap();
    let dtypes: Vec<&DataType> = schema.fields().iter().map(|f| f.data_type()).collect();
    let want = [
        DataType::Int64,
        DataType::Int32,
        DataType::Int32,
        DataType::Float64,
        DataType::Float32,
        DataType::Float64,
        DataType::Float64,
        DataType::Boolean,
    ];
    assert_eq!(dtypes, want.iter().collect::<Vec<_>>());
    assert_schema_matches(&lf, &lf.collect().unwrap());
    // The expressions are printed as written, without casts.
    assert_eq!(
        lf.explain(),
        "SELECT [i32 + i64, i8 * i32, i16 - u16, i64 + u64, i16 + f32, i32 + f32, f32 / f64, \
         i32 > f64]\n  \
         FILTER i32 < i64\n    \
         DATAFRAME [i8, i16, i32, i64, u8, u16, u32, u64, f32, f64] (24 rows)\n"
    );
}

// The optimizer moves only steps that cannot fail on values: a promoted
// integer operation can overflow, a promoted float one cannot.
#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_may_fail_follows_the_common_type() {
    let input = frame().head(0);
    assert!(may_fail(&(col("i32") + col("i64")), &input));
    assert!(may_fail(&(col("i8") * col("u16")), &input));
    assert!(!may_fail(&(col("i64") + col("u64")), &input));
    assert!(!may_fail(&(col("i32") - col("f32")), &input));
    assert!(!may_fail(&col("i32").lt(col("u64")), &input));
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_a_promoted_overflow_is_the_eager_error() {
    let df = DataFrame::new(vec![
        Series::from("a", (0..20).collect::<Vec<i32>>()),
        Series::from("b", (0..20).map(|i| i64::MAX - 12 + i % 2).collect()),
    ])
    .unwrap();
    let keep = || col("a").gt(lit(2));
    let eager = df
        .filter(keep())
        .and_then(|d| d.select([col("a") + col("b")]));
    assert!(matches!(
        eager,
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    check(
        &df.lazy().filter(keep()).select([col("a") + col("b")]),
        eager,
    );
}
