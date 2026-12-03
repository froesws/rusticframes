//! Column expressions.
//!
//! An [`Expr`] describes a computation over the columns of a [`DataFrame`]
//! without running it: `col("price")`, `lit(1.5)`, and (in later
//! milestones) arithmetic, comparisons and aggregations built from them.
//! [`Expr::evaluate`] runs it against a DataFrame and returns a [`Series`].
//! Expressions are the building block of the lazy API: a query becomes a
//! tree of expressions that can be inspected and rewritten before any data
//! is touched.
//!
//! # Naming
//!
//! A column expression keeps the column's name, a literal is named
//! `"literal"`, and [`Expr::alias`] sets any name. An arithmetic expression
//! is named after its operands, `"{left} {op} {right}"`: each operand
//! appears under its own result name, except that a literal appears as its
//! value (dates as `YYYY-MM-DD`) and an operand that is itself arithmetic
//! is wrapped in parentheses. `col("price") * (lit(1.0) - col("disc"))` is
//! named `"price * (1 - disc)"`.
//!
//! # Arithmetic
//!
//! `+ - * / %` combine two expressions and evaluate with the matching
//! [`Series`] method, so the same rules apply: both sides must have the
//! same type, nulls propagate, overflow is
//! [`RusticFramesError::ArithmeticOverflow`], a zero divisor is
//! [`RusticFramesError::DivisionByZero`] and `%` is integer-only.
//!
//! The one convenience is literal coercion. When exactly one side is a
//! literal and the other side is numeric, the literal is converted to the
//! other side's type, so `col("qty") * lit(2)` works on an `Int32` column.
//! The conversion must be lossless: `2.5` for an `Int32` column, or
//! `3_000_000_000` for an `Int32` column, is a
//! [`RusticFramesError::TypeMismatch`], never a truncation. When both sides
//! are literals, an `Int64` literal combined with a `Float64` literal
//! becomes `Float64`.

use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Float64Array, Int64Array, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use std::ops::{Add, Div, Mul, Rem, Sub};
use std::sync::Arc;

/// A constant value used in an expression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Literal {
    /// 64-bit signed integer (Rust integer literals become this).
    Int64(i64),
    /// 64-bit float.
    Float64(f64),
    /// UTF-8 string.
    Utf8(String),
    /// Boolean.
    Boolean(bool),
    /// Date as days since 1970-01-01.
    Date32(i32),
}

impl From<i64> for Literal {
    fn from(v: i64) -> Self {
        Literal::Int64(v)
    }
}

impl From<i32> for Literal {
    fn from(v: i32) -> Self {
        Literal::Int64(v.into())
    }
}

impl From<f64> for Literal {
    fn from(v: f64) -> Self {
        Literal::Float64(v)
    }
}

impl From<bool> for Literal {
    fn from(v: bool) -> Self {
        Literal::Boolean(v)
    }
}

impl From<&str> for Literal {
    fn from(v: &str) -> Self {
        Literal::Utf8(v.to_string())
    }
}

impl From<String> for Literal {
    fn from(v: String) -> Self {
        Literal::Utf8(v)
    }
}

/// A binary arithmetic operator, the `op` of [`Expr::Binary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder (`%`), integers only.
    Rem,
}

impl BinaryOp {
    // The symbol used in result names.
    fn symbol(self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::Div => "/",
            BinaryOp::Rem => "%",
        }
    }
}

/// An expression over the columns of a DataFrame.
///
/// Build one with [`col`], [`lit`] and [`lit_date`], combine them with
/// `+ - * / %`, then run it with [`Expr::evaluate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Expr {
    /// A column, by name.
    Column(Arc<str>),
    /// A constant, repeated for every row.
    Literal(Literal),
    /// Another expression under a new name.
    Alias {
        /// The renamed expression.
        expr: Box<Expr>,
        /// The new name.
        name: Arc<str>,
    },
    /// Element-wise arithmetic between two expressions.
    Binary {
        /// The operator.
        op: BinaryOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
}

/// Refers to the column called `name`.
pub fn col(name: &str) -> Expr {
    Expr::Column(name.into())
}

/// A constant: integers become `Int64`, floats `Float64`, `&str`/`String`
/// `Utf8`, `bool` `Boolean`.
pub fn lit(value: impl Into<Literal>) -> Expr {
    Expr::Literal(value.into())
}

/// A `Date32` constant for a calendar date (proleptic Gregorian).
///
/// # Panics
///
/// If the month is not in `1..=12` or the day does not exist in that month.
pub fn lit_date(year: i32, month: u32, day: u32) -> Expr {
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days_in_month = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => 0,
    };
    assert!(
        (1..=days_in_month).contains(&day),
        "invalid date: {year}-{month:02}-{day:02}"
    );
    Expr::Literal(Literal::Date32(days_from_civil(year, month, day)))
}

// Days since 1970-01-01 for a valid proleptic Gregorian date (Howard
// Hinnant's `days_from_civil`).
fn days_from_civil(year: i32, month: u32, day: u32) -> i32 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month as i32;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i32 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

impl Expr {
    /// Gives the expression's result a new name.
    #[must_use]
    pub fn alias(self, name: &str) -> Expr {
        Expr::Alias {
            expr: Box::new(self),
            name: name.into(),
        }
    }

    /// Evaluates the expression against `df`, producing one value per row.
    ///
    /// Returns [`RusticFramesError::ColumnNotFound`] if it refers to a
    /// column `df` does not have.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 2])]).unwrap();
    /// assert_eq!(col("x").alias("y").evaluate(&df).unwrap().name(), "y");
    /// assert_eq!(lit(1.5).evaluate(&df).unwrap().len(), 2);
    /// ```
    ///
    /// Arithmetic, here TPC-H's revenue; the result is named after its
    /// operands:
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("price", vec![100.0, 200.0]),
    ///     Series::from("disc", vec![0.1, 0.25]),
    /// ])
    /// .unwrap();
    /// let revenue = (col("price") * (lit(1.0) - col("disc"))).evaluate(&df).unwrap();
    /// assert_eq!(revenue.name(), "price * (1 - disc)");
    /// assert_eq!(revenue.value_at(1).unwrap(), "150");
    /// ```
    pub fn evaluate(&self, df: &DataFrame) -> Result<Series, RusticFramesError> {
        match self {
            Expr::Column(name) => Ok(df.select(name)?.clone()),
            Expr::Literal(value) => Ok(Series::new("literal", repeat(value, df.shape().0))),
            Expr::Alias { expr, name } => {
                let s = expr.evaluate(df)?;
                // `derived` keeps the series' other metadata (date format).
                Ok(s.derived(name.as_ref(), s.data().clone()))
            }
            Expr::Binary { op, left, right } => evaluate_binary(*op, left, right, df),
        }
    }
}

macro_rules! impl_operator {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait for Expr {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary {
                    op: BinaryOp::$op,
                    left: Box::new(self),
                    right: Box::new(rhs),
                }
            }
        }
    };
}

impl_operator!(Add, add, Add);
impl_operator!(Sub, sub, Sub);
impl_operator!(Mul, mul, Mul);
impl_operator!(Div, div, Div);
impl_operator!(Rem, rem, Rem);

// Evaluates `left op right` against `df`, applying literal coercion.
fn evaluate_binary(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let len = df.shape().0;
    let (l, r) = match (left, right) {
        (Expr::Literal(a), Expr::Literal(b)) => match (a, b) {
            (Literal::Int64(_), Literal::Float64(_)) => (
                literal_series(a, Some(&DataType::Float64), len)?,
                literal_series(b, None, len)?,
            ),
            (Literal::Float64(_), Literal::Int64(_)) => (
                literal_series(a, None, len)?,
                literal_series(b, Some(&DataType::Float64), len)?,
            ),
            _ => (literal_series(a, None, len)?, literal_series(b, None, len)?),
        },
        (Expr::Literal(a), other) => {
            let r = other.evaluate(df)?;
            let l = literal_series(a, coercion_target(a, &r), len)?;
            (l, r)
        }
        (other, Expr::Literal(b)) => {
            let l = other.evaluate(df)?;
            let r = literal_series(b, coercion_target(b, &l), len)?;
            (l, r)
        }
        _ => (left.evaluate(df)?, right.evaluate(df)?),
    };
    let result = match op {
        BinaryOp::Add => l.add(&r),
        BinaryOp::Sub => l.subtract(&r),
        BinaryOp::Mul => l.multiply(&r),
        BinaryOp::Div => l.divide(&r),
        BinaryOp::Rem => l.modulo(&r),
    }?;
    let name = format!(
        "{} {} {}",
        operand_name(left),
        op.symbol(),
        operand_name(right)
    );
    Ok(result.derived(name, result.data().clone()))
}

// The type a literal is converted to, if it is combined with `other`: only
// number literals are converted, and only to a numeric type.
fn coercion_target<'a>(value: &Literal, other: &'a Series) -> Option<&'a DataType> {
    let numeric = matches!(
        other.dtype(),
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
    );
    let number = matches!(value, Literal::Int64(_) | Literal::Float64(_));
    (numeric && number).then_some(other.dtype())
}

// The literal repeated `len` times, converted to `target` if given.
fn literal_series(
    value: &Literal,
    target: Option<&DataType>,
    len: usize,
) -> Result<Series, RusticFramesError> {
    let data = match target {
        None => repeat(value, len),
        Some(dtype) => {
            let mismatch = || {
                RusticFramesError::TypeMismatch(format!(
                    "literal {} cannot be converted to {dtype} without losing information",
                    literal_display(value)
                ))
            };
            // Check the conversion on one value, then convert the column.
            let one = cast(&repeat(value, 1), dtype).map_err(|_| mismatch())?;
            if !round_trips(value, &one) {
                return Err(mismatch());
            }
            cast(&repeat(value, len), dtype)?
        }
    };
    Ok(Series::new("literal", data))
}

// Whether `converted` (one value, a conversion of `value`) converts back to
// exactly `value`. NaN counts as equal to itself.
fn round_trips(value: &Literal, converted: &ArrayRef) -> bool {
    match value {
        Literal::Int64(v) => cast(converted, &DataType::Int64).is_ok_and(|back| {
            let back = back.as_primitive::<Int64Type>();
            back.is_valid(0) && back.value(0) == *v
        }),
        Literal::Float64(v) => cast(converted, &DataType::Float64).is_ok_and(|back| {
            let back = back.as_primitive::<Float64Type>();
            back.is_valid(0) && (back.value(0) == *v || (v.is_nan() && back.value(0).is_nan()))
        }),
        _ => false,
    }
}

// An operand as written in a result name: a literal by value, nested
// arithmetic in parentheses, anything else by its result name.
fn operand_name(expr: &Expr) -> String {
    match expr {
        Expr::Literal(value) => literal_display(value),
        Expr::Column(name) => name.to_string(),
        Expr::Alias { name, .. } => name.to_string(),
        Expr::Binary { op, left, right } => format!(
            "({} {} {})",
            operand_name(left),
            op.symbol(),
            operand_name(right)
        ),
    }
}

fn literal_display(value: &Literal) -> String {
    match value {
        Literal::Int64(v) => v.to_string(),
        Literal::Float64(v) => v.to_string(),
        Literal::Utf8(v) => v.clone(),
        Literal::Boolean(v) => v.to_string(),
        Literal::Date32(days) => {
            let (y, m, d) = civil_from_days(*days);
            format!("{y:04}-{m:02}-{d:02}")
        }
    }
}

// The calendar date of a day count since 1970-01-01 (Howard Hinnant's
// `civil_from_days`, the inverse of `days_from_civil`).
fn civil_from_days(days: i32) -> (i32, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i32::from(month <= 2);
    (year, month, day)
}

// An array holding `value` `len` times.
fn repeat(value: &Literal, len: usize) -> ArrayRef {
    match value {
        Literal::Int64(v) => Arc::new(Int64Array::from(vec![*v; len])),
        Literal::Float64(v) => Arc::new(Float64Array::from(vec![*v; len])),
        Literal::Utf8(v) => Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
            v.as_str(),
            len,
        ))),
        Literal::Boolean(v) => Arc::new(BooleanArray::from(vec![*v; len])),
        Literal::Date32(v) => Arc::new(Date32Array::from(vec![*v; len])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;
    use arrow::datatypes::DataType;

    fn sample() -> DataFrame {
        DataFrame::new(vec![
            Series::from("a", vec![Some(1i32), None, Some(3)]),
            Series::from("b", vec!["x", "y", "z"]),
        ])
        .unwrap()
    }

    fn values(s: &Series) -> Vec<String> {
        (0..s.len()).map(|i| s.value_at(i).unwrap()).collect()
    }

    #[test]
    fn test_col_returns_the_column() {
        let df = sample();
        let s = col("a").evaluate(&df).unwrap();
        assert_eq!(s.name(), "a");
        assert_eq!(s.data(), df.select("a").unwrap().data());
    }

    #[test]
    fn test_unknown_column_is_an_error() {
        let err = col("nope").evaluate(&sample()).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(ref c) if c == "nope"));
    }

    #[test]
    fn test_literals_repeat_for_every_row() {
        let df = sample();
        let cases: Vec<(Expr, DataType, &str)> = vec![
            (lit(1.5), DataType::Float64, "1.5"),
            (lit(7), DataType::Int64, "7"),
            (lit(7i64), DataType::Int64, "7"),
            (lit("MAIL"), DataType::Utf8, "MAIL"),
            (lit(String::from("SHIP")), DataType::Utf8, "SHIP"),
            (lit(true), DataType::Boolean, "true"),
        ];
        for (expr, dtype, shown) in cases {
            let s = expr.evaluate(&df).unwrap();
            assert_eq!(s.name(), "literal");
            assert_eq!(s.dtype(), &dtype);
            assert_eq!(s.data().null_count(), 0);
            assert_eq!(values(&s), [shown; 3]);
        }
    }

    #[test]
    fn test_date_literals() {
        let s = lit_date(1994, 1, 1).evaluate(&sample()).unwrap();
        assert_eq!(s.dtype(), &DataType::Date32);
        assert_eq!(values(&s), ["1994-01-01"; 3]);
        assert_eq!(lit_date(1970, 1, 1), Expr::Literal(Literal::Date32(0)));
        assert_eq!(
            lit_date(2024, 2, 29),
            Expr::Literal(Literal::Date32(19_782))
        );
        assert_eq!(lit_date(1969, 12, 31), Expr::Literal(Literal::Date32(-1)));
    }

    #[test]
    #[should_panic(expected = "invalid date")]
    fn test_impossible_date_panics() {
        let _ = lit_date(2023, 2, 29);
    }

    #[test]
    fn test_literal_over_an_empty_frame_is_empty() {
        let empty = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
        assert_eq!(lit(1.5).evaluate(&empty).unwrap().len(), 0);
    }

    #[test]
    fn test_alias_renames_without_changing_values() {
        let df = sample();
        let s = col("b").alias("mode").evaluate(&df).unwrap();
        assert_eq!(s.name(), "mode");
        assert_eq!(values(&s), ["x", "y", "z"]);
        let one = lit(1).alias("one").evaluate(&df).unwrap();
        assert_eq!(one.name(), "one");
        // With nested aliases, the outermost name wins.
        let twice = col("a").alias("x").alias("y").evaluate(&df).unwrap();
        assert_eq!(twice.name(), "y");
    }

    #[test]
    fn test_expressions_compare_structurally() {
        assert_eq!(col("a"), col("a"));
        assert_ne!(col("a"), col("b"));
        assert_eq!(lit(1), lit(1i64));
        assert_ne!(lit(1), lit(1.0));
        assert_eq!(col("a").alias("x"), col("a").alias("x"));
    }

    fn numbers() -> DataFrame {
        DataFrame::new(vec![
            Series::from("i", vec![Some(7i64), None, Some(-9), Some(4)]),
            Series::from("j", vec![Some(2i64), Some(5), Some(4), None]),
            Series::from("x", vec![Some(7.5f64), None, Some(-9.0), Some(4.0)]),
            Series::from("y", vec![Some(2.0f64), Some(5.0), Some(4.0), None]),
        ])
        .unwrap()
    }

    fn eval(expr: Expr, df: &DataFrame) -> Vec<String> {
        values(&expr.evaluate(df).unwrap())
    }

    #[test]
    fn test_int64_operators() {
        let df = numbers();
        assert_eq!(eval(col("i") + col("j"), &df), ["9", "null", "-5", "null"]);
        assert_eq!(eval(col("i") - col("j"), &df), ["5", "null", "-13", "null"]);
        assert_eq!(
            eval(col("i") * col("j"), &df),
            ["14", "null", "-36", "null"]
        );
        assert_eq!(eval(col("i") / col("j"), &df), ["3", "null", "-2", "null"]);
        assert_eq!(eval(col("i") % col("j"), &df), ["1", "null", "-1", "null"]);
    }

    #[test]
    fn test_float64_operators() {
        let df = numbers();
        assert_eq!(
            eval(col("x") + col("y"), &df),
            ["9.5", "null", "-5", "null"]
        );
        assert_eq!(
            eval(col("x") - col("y"), &df),
            ["5.5", "null", "-13", "null"]
        );
        assert_eq!(
            eval(col("x") * col("y"), &df),
            ["15", "null", "-36", "null"]
        );
        assert_eq!(
            eval(col("x") / col("y"), &df),
            ["3.75", "null", "-2.25", "null"]
        );
    }

    #[test]
    fn test_rem_on_floats_is_a_type_mismatch() {
        let err = (col("x") % col("y")).evaluate(&numbers()).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
        let err = (col("x") % lit(2.0)).evaluate(&numbers()).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
    }

    #[test]
    fn test_literal_on_either_side() {
        let df = numbers();
        assert_eq!(eval(col("i") + lit(1), &df), ["8", "null", "-8", "5"]);
        assert_eq!(eval(lit(10) - col("i"), &df), ["3", "null", "19", "6"]);
        assert_eq!(eval(col("x") * lit(2.0), &df), ["15", "null", "-18", "8"]);
        assert_eq!(
            eval(lit(1.0) / col("y"), &df),
            ["0.5", "0.2", "0.25", "null"]
        );
        assert_eq!(eval(col("i") % lit(5), &df), ["2", "null", "-4", "4"]);
    }

    #[test]
    fn test_literal_is_coerced_to_the_column_type() {
        let df = DataFrame::new(vec![
            Series::from("a32", vec![Some(1i32), None, Some(3)]),
            Series::from("f32", vec![Some(1.5f32), None, Some(2.5)]),
            Series::from("f64", vec![Some(1.5f64), None, Some(2.5)]),
            Series::from("u8", vec![1u8, 2, 3]),
        ])
        .unwrap();
        // Int64 literal, Int32 column.
        let s = (col("a32") + lit(10)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Int32);
        assert_eq!(values(&s), ["11", "null", "13"]);
        // A whole Float64 literal also fits an Int32 column.
        let s = (col("a32") * lit(2.0)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Int32);
        assert_eq!(values(&s), ["2", "null", "6"]);
        // Float32 column.
        let s = (col("f32") * lit(2.0)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float32);
        assert_eq!(values(&s), ["3", "null", "5"]);
        let s = (lit(1) + col("f32")).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float32);
        assert_eq!(values(&s), ["2.5", "null", "3.5"]);
        // Float64 column with an Int64 literal.
        let s = (col("f64") + lit(1)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["2.5", "null", "3.5"]);
    }

    #[test]
    fn test_lossy_literal_conversions_are_rejected() {
        let df = DataFrame::new(vec![
            Series::from("a32", vec![1i32, 2]),
            Series::from("f", vec![1.0f64, 2.0]),
            Series::from("u", vec![1u8, 2]),
        ])
        .unwrap();
        let cases = [
            (col("a32") + lit(2.5), "2.5", "Int32"),
            (col("a32") + lit(3_000_000_000i64), "3000000000", "Int32"),
            (lit(3_000_000_000i64) + col("a32"), "3000000000", "Int32"),
            (
                col("f") + lit((1i64 << 53) + 1),
                "9007199254740993",
                "Float64",
            ),
            (col("u") + lit(-1), "-1", "UInt8"),
        ];
        for (expr, literal, dtype) in cases {
            let err = expr.evaluate(&df).unwrap_err();
            assert!(
                matches!(err, RusticFramesError::TypeMismatch(ref m)
                    if m.contains(literal) && m.contains(dtype)),
                "{err:?}"
            );
        }
    }

    #[test]
    fn test_two_literals() {
        let df = numbers();
        let s = (lit(1) + lit(2.5)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["3.5"; 4]);
        let s = (lit(2.5) * lit(2)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["5"; 4]);
        let s = (lit(7) % lit(4)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Int64);
        assert_eq!(values(&s), ["3"; 4]);
        // Not convertible: both keep their types and the Series rules apply.
        let err = (lit("a") + lit(1)).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
        // Lossy: the Int64 literal does not fit a Float64 exactly.
        let err = (lit((1i64 << 53) + 1) + lit(1.0))
            .evaluate(&df)
            .unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
    }

    #[test]
    fn test_column_against_column_keeps_the_series_rules() {
        let df = DataFrame::new(vec![
            Series::from("a", vec![1i32, 2]),
            Series::from("b", vec![1i64, 2]),
            Series::from("s", vec!["p", "q"]),
        ])
        .unwrap();
        let err = (col("a") + col("b")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
        let err = (col("s") + col("s")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
        // A string literal is not coerced to a numeric column.
        let err = (col("a") + lit("1")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
        let err = (col("nope") + lit(1)).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
    }

    #[test]
    fn test_overflow_and_division_by_zero_propagate() {
        let df = DataFrame::new(vec![
            Series::from("big", vec![i64::MAX, 1]),
            Series::from("zero", vec![0i64, 0]),
            Series::from("small", vec![Some(i32::MAX), None]),
            Series::from("fzero", vec![0.0f64, 1.0]),
        ])
        .unwrap();
        let err = (col("big") + lit(1)).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ArithmeticOverflow(_)));
        let err = (col("small") + lit(1)).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ArithmeticOverflow(_)));
        let err = (col("big") / col("zero")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::DivisionByZero));
        let err = (col("big") % lit(0)).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::DivisionByZero));
        let err = (lit(1.0) / col("fzero")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::DivisionByZero));
    }

    #[test]
    fn test_result_names() {
        let df = DataFrame::new(vec![
            Series::from("a", vec![1i64, 2]),
            Series::from("price", vec![10.0f64, 20.0]),
            Series::from("disc", vec![0.5f64, 0.25]),
        ])
        .unwrap();
        let name = |e: Expr| e.evaluate(&df).unwrap().name().to_string();
        assert_eq!(name(col("a") + lit(1)), "a + 1");
        assert_eq!(name(lit(1) + col("a")), "1 + a");
        assert_eq!(name(col("a") - col("a")), "a - a");
        assert_eq!(name(col("a") * lit(2)), "a * 2");
        assert_eq!(name(col("price") / lit(2.5)), "price / 2.5");
        assert_eq!(name(col("a") % lit(2)), "a % 2");
        assert_eq!(name(lit(1.0) - lit(0.5)), "1 - 0.5");
        // Nested arithmetic is wrapped in parentheses.
        assert_eq!(
            name(col("price") * (lit(1.0) - col("disc"))),
            "price * (1 - disc)"
        );
        assert_eq!(
            name((col("a") + lit(1)) * (col("a") - lit(1))),
            "(a + 1) * (a - 1)"
        );
        assert_eq!(name((col("a") + lit(1)) * lit(2)), "(a + 1) * 2");
        // An alias operand is written as its alias, without parentheses.
        assert_eq!(name(col("a").alias("n") + lit(1)), "n + 1");
        assert_eq!(name((col("a") + lit(1)).alias("n") * lit(2)), "n * 2");
        // An outer alias overrides everything.
        assert_eq!(name((col("a") + lit(1)).alias("next")), "next");
    }

    #[test]
    fn test_literal_operands_are_named_by_value() {
        let df = numbers();
        let name = |e: Expr| e.evaluate(&df).unwrap().name().to_string();
        assert_eq!(name(lit(-3) + lit(1)), "-3 + 1");
        assert_eq!(name(lit(1.5) + lit(1.0)), "1.5 + 1");
        // Strings, booleans and dates cannot be added, so check how they
        // are written as operands directly.
        assert_eq!(operand_name(&lit("a")), "a");
        assert_eq!(operand_name(&lit(true)), "true");
        assert_eq!(operand_name(&lit_date(1994, 1, 1)), "1994-01-01");
        assert_eq!(operand_name(&lit_date(1969, 12, 31)), "1969-12-31");
        assert_eq!(operand_name(&lit_date(2024, 2, 29)), "2024-02-29");
        assert_eq!(
            operand_name(&(lit_date(1994, 1, 1) - lit_date(1969, 12, 31))),
            "(1994-01-01 - 1969-12-31)"
        );
    }

    #[test]
    fn test_nested_expression_tpch_revenue() {
        let df = DataFrame::new(vec![
            Series::from("price", vec![Some(100.0f64), Some(200.0), None, Some(50.0)]),
            Series::from("disc", vec![0.1f64, 0.25, 0.0, 0.0]),
            Series::from("tax", vec![0.0f64, 0.5, 0.0, 1.0]),
        ])
        .unwrap();
        let revenue = col("price") * (lit(1.0) - col("disc"));
        let s = revenue.evaluate(&df).unwrap();
        assert_eq!(s.name(), "price * (1 - disc)");
        assert_eq!(values(&s), ["90", "150", "null", "50"]);
        let charge = col("price") * (lit(1.0) - col("disc")) * (lit(1.0) + col("tax"));
        let s = charge.alias("charge").evaluate(&df).unwrap();
        assert_eq!(s.name(), "charge");
        assert_eq!(values(&s), ["90", "225", "null", "100"]);
    }

    #[test]
    fn test_arithmetic_over_an_empty_frame() {
        let empty = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
        let s = (col("a") + lit(1)).evaluate(&empty).unwrap();
        assert_eq!(s.len(), 0);
        assert_eq!(s.dtype(), &DataType::Int32);
    }

    #[test]
    fn test_operators_build_structural_nodes() {
        let e = col("a") + lit(1);
        assert_eq!(
            e,
            Expr::Binary {
                op: BinaryOp::Add,
                left: Box::new(col("a")),
                right: Box::new(lit(1)),
            }
        );
        assert_ne!(col("a") + lit(1), col("a") - lit(1));
        assert_eq!(
            col("a") % lit(2),
            Expr::Binary {
                op: BinaryOp::Rem,
                left: Box::new(col("a")),
                right: Box::new(lit(2)),
            }
        );
        assert!(matches!(
            col("a") * col("b") / col("c"),
            Expr::Binary {
                op: BinaryOp::Div,
                ..
            }
        ));
    }
}
