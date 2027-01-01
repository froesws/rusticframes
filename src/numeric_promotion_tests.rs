//! Operands of two different dtypes in `Series` comparison, `Series`
//! arithmetic and expressions: which pairs are errors, and with which
//! message.

use crate::{BinaryOp, CompareOptions, DataFrame, Expr, RusticFramesError, Series, col};
use arrow::array::{Array, ArrayRef, Int64Array, Scalar};
use arrow::compute::cast;
use arrow::datatypes::{DataType, TimeUnit};
use std::sync::Arc;

const NUMBERS: [DataType; 10] = [
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::UInt8,
    DataType::UInt16,
    DataType::UInt32,
    DataType::UInt64,
    DataType::Float32,
    DataType::Float64,
];

const COMPARISONS: [(BinaryOp, &str); 6] = [
    (BinaryOp::Eq, "=="),
    (BinaryOp::NotEq, "!="),
    (BinaryOp::Lt, "<"),
    (BinaryOp::LtEq, "<="),
    (BinaryOp::Gt, ">"),
    (BinaryOp::GtEq, ">="),
];

const ARITHMETIC: [(BinaryOp, &str); 5] = [
    (BinaryOp::Add, "+"),
    (BinaryOp::Sub, "-"),
    (BinaryOp::Mul, "*"),
    (BinaryOp::Div, "/"),
    (BinaryOp::Rem, "%"),
];

// Dtypes that are not integers or floats the crate supports.
fn not_numbers() -> Vec<DataType> {
    vec![
        DataType::Utf8,
        DataType::Boolean,
        DataType::Date32,
        DataType::Date64,
        DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Decimal128(10, 2),
        DataType::Float16,
    ]
}

// The values 1, null and 0 as `dtype`.
fn sample(dtype: &DataType) -> ArrayRef {
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(0)]));
    let via = match dtype {
        DataType::Date32 => cast(&ints, &DataType::Int32).unwrap(),
        _ => ints,
    };
    cast(&via, dtype).unwrap()
}

fn series(name: &str, dtype: &DataType) -> Series {
    Series::new(name, sample(dtype))
}

fn binary(op: BinaryOp, left: Expr, right: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn arithmetic(op: BinaryOp, a: &Series, b: &Series) -> Result<Series, RusticFramesError> {
    match op {
        BinaryOp::Add => a.add(b),
        BinaryOp::Sub => a.subtract(b),
        BinaryOp::Mul => a.multiply(b),
        BinaryOp::Div => a.divide(b),
        BinaryOp::Rem => a.modulo(b),
        _ => unreachable!("not arithmetic"),
    }
}

fn err_text<T: std::fmt::Debug>(r: Result<T, RusticFramesError>) -> String {
    format!("{:?}", r.unwrap_err())
}

// Every pair of a number and another dtype, in both orders.
fn mixed_kinds() -> Vec<(DataType, DataType)> {
    let mut out = Vec::new();
    for number in NUMBERS {
        for other in not_numbers() {
            out.push((number.clone(), other.clone()));
            out.push((other, number.clone()));
        }
    }
    out
}

fn frame(l: &DataType, r: &DataType) -> DataFrame {
    DataFrame::new(vec![series("a", l), series("b", r)]).unwrap()
}

#[test]
fn test_comparing_a_number_with_another_kind_is_an_error() {
    for (l, r) in mixed_kinds() {
        let (a, b) = (series("a", &l), series("b", &r));
        let df = frame(&l, &r);
        for (op, symbol) in COMPARISONS {
            // `Series` reports Arrow's error, against a column or a scalar.
            let want = format!(
                "Arrow(InvalidArgumentError(\"Invalid comparison operation: {l} {symbol} {r}\"))"
            );
            let options = CompareOptions::new();
            let column = a.compare_with(op, b.data(), options);
            assert_eq!(err_text(column), want);
            let scalar = a.compare_with(op, Scalar::new(b.data().slice(0, 1)), options);
            assert_eq!(err_text(scalar), want);
            let want = format!("TypeMismatch(\"cannot compare {l} with {r} using {symbol}\")");
            let expr = binary(op, col("a"), col("b")).evaluate(&df);
            assert_eq!(err_text(expr), want);
        }
    }
}

#[test]
fn test_arithmetic_on_a_number_and_another_kind_is_an_error() {
    for (l, r) in mixed_kinds() {
        let (a, b) = (series("a", &l), series("b", &r));
        let df = frame(&l, &r);
        for (op, symbol) in ARITHMETIC {
            let want = err_text::<()>(Err(RusticFramesError::TypeMismatch(format!(
                "{symbol} not supported between {l:?} and {r:?}"
            ))));
            assert_eq!(err_text(arithmetic(op, &a, &b)), want);
            let expr = binary(op, col("a"), col("b")).evaluate(&df);
            assert_eq!(err_text(expr), want);
        }
    }
}

// Arithmetic runs in Int32, Int64, Float32 and Float64 only (`%` in the
// integer ones), so a pair whose common type is another one stays an error
// that names the operands' own dtypes.
#[test]
fn test_arithmetic_without_a_supported_common_type_is_an_error() {
    use DataType::*;
    let narrow = [
        (Int8, Int16),
        (Int8, UInt8),
        (Int16, UInt8),
        (UInt8, UInt16),
        (UInt8, UInt32),
        (UInt8, UInt64),
        (UInt16, UInt32),
        (UInt16, UInt64),
        (UInt32, UInt64),
    ];
    let floats = [
        (Int8, UInt64),
        (Int64, UInt64),
        (Int16, Float32),
        (Int32, Float32),
        (Int64, Float64),
        (UInt64, Float64),
        (Float32, Float64),
    ];
    let check = |l: &DataType, r: &DataType, op, symbol: &str| {
        let want = format!("TypeMismatch(\"{symbol} not supported between {l:?} and {r:?}\")");
        let (a, b) = (series("a", l), series("b", r));
        assert_eq!(err_text(arithmetic(op, &a, &b)), want);
        // `/` of two integers is a true division in expressions.
        if op != BinaryOp::Div {
            let expr = binary(op, col("a"), col("b")).evaluate(&frame(l, r));
            assert_eq!(err_text(expr), want);
        }
    };
    for (l, r) in narrow {
        for (op, symbol) in ARITHMETIC {
            check(&l, &r, op, symbol);
            check(&r, &l, op, symbol);
        }
    }
    for (l, r) in floats {
        check(&l, &r, BinaryOp::Rem, "%");
        check(&r, &l, BinaryOp::Rem, "%");
    }
}
