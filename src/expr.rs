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
//!
//! # Comparisons
//!
//! [`Expr::eq`], [`Expr::neq`], [`Expr::lt`], [`Expr::lt_eq`],
//! [`Expr::gt`] and [`Expr::gt_eq`] give a boolean mask, null where either
//! side is null, named like arithmetic (`col("a").gt(lit(1))` is `"a > 1"`).
//! Column against column needs the same type, otherwise
//! [`RusticFramesError::TypeMismatch`]; so does a literal of another kind
//! (a string against a number). A number literal next to a numeric column
//! is converted to the column's type when that is lossless, as in
//! arithmetic. When it is not (`2.5` against an `Int32` column) the
//! comparison is still correct: it runs in `Float64`, where integers above
//! 2^53 compare approximately. String, boolean and date literals are used
//! as they are.
//!
//! NaN follows IEEE and pandas, not Arrow's total order: on float operands
//! every comparison involving NaN is `false`, except `!=`, which is `true`
//! (so `NaN == NaN` is `false`). Nulls stay null.

use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Float64Array, Int64Array, Scalar,
    StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float32Type, Float64Type, Int64Type};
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

/// A binary operator, the `op` of [`Expr::Binary`]: arithmetic or a
/// comparison.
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
    /// Equal (`==`).
    Eq,
    /// Not equal (`!=`).
    NotEq,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    LtEq,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    GtEq,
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
            BinaryOp::Eq => "==",
            BinaryOp::NotEq => "!=",
            BinaryOp::Lt => "<",
            BinaryOp::LtEq => "<=",
            BinaryOp::Gt => ">",
            BinaryOp::GtEq => ">=",
        }
    }

    // Whether the operator compares (and so yields a boolean mask).
    fn is_comparison(self) -> bool {
        matches!(
            self,
            BinaryOp::Eq
                | BinaryOp::NotEq
                | BinaryOp::Lt
                | BinaryOp::LtEq
                | BinaryOp::Gt
                | BinaryOp::GtEq
        )
    }
}

/// An expression over the columns of a DataFrame.
///
/// Build one with [`col`], [`lit`] and [`lit_date`], combine them with
/// `+ - * / %` and the comparison methods ([`Expr::gt`], [`Expr::eq`], ...),
/// then run it with [`Expr::evaluate`].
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
    /// Element-wise arithmetic or comparison between two expressions.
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

    // A comparison node `self op other`.
    fn compare(self, op: BinaryOp, other: Expr) -> Expr {
        Expr::Binary {
            op,
            left: Box::new(self),
            right: Box::new(other),
        }
    }

    /// `self == other`, as a boolean mask (null where either side is null).
    ///
    /// See the module docs for literal coercion and NaN. The name is the
    /// polars one, hence the `should_implement_trait` allowance.
    #[must_use]
    #[allow(clippy::should_implement_trait)] // polars-compatible name
    pub fn eq(self, other: Expr) -> Expr {
        self.compare(BinaryOp::Eq, other)
    }

    /// `self != other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn neq(self, other: Expr) -> Expr {
        self.compare(BinaryOp::NotEq, other)
    }

    /// `self < other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn lt(self, other: Expr) -> Expr {
        self.compare(BinaryOp::Lt, other)
    }

    /// `self <= other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn lt_eq(self, other: Expr) -> Expr {
        self.compare(BinaryOp::LtEq, other)
    }

    /// `self > other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn gt(self, other: Expr) -> Expr {
        self.compare(BinaryOp::Gt, other)
    }

    /// `self >= other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn gt_eq(self, other: Expr) -> Expr {
        self.compare(BinaryOp::GtEq, other)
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
    ///
    /// Comparisons give a boolean mask; a number literal is converted to
    /// the column's type, or the comparison runs in `Float64` when it
    /// cannot be:
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("qty", vec![Some(10i32), Some(30), None])])
    ///     .unwrap();
    /// let small = col("qty").lt(lit(24)).evaluate(&df).unwrap();
    /// assert_eq!(small.name(), "qty < 24");
    /// assert_eq!(small.value_at(0).unwrap(), "true");
    /// assert_eq!(small.value_at(1).unwrap(), "false");
    /// assert_eq!(small.value_at(2).unwrap(), "null");
    /// let below = col("qty").lt(lit(10.5)).evaluate(&df).unwrap();
    /// assert_eq!(below.value_at(0).unwrap(), "true");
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
    if op.is_comparison() {
        return evaluate_comparison(op, left, right, df);
    }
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
        _ => unreachable!("comparisons are evaluated by `evaluate_comparison`"),
    }?;
    let name = format!(
        "{} {} {}",
        operand_name(left),
        op.symbol(),
        operand_name(right)
    );
    Ok(result.derived(name, result.data().clone()))
}

// Evaluates a comparison `left op right` into a boolean mask.
fn evaluate_comparison(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let len = df.shape().0;
    // The column side first: a literal on the left is turned around.
    let mask = match (left, right) {
        (Expr::Literal(a), Expr::Literal(b)) => {
            compare_with_literal(op, &literal_column(a, len), b, len)?
        }
        (Expr::Literal(a), other) => compare_with_literal(flip(op), &other.evaluate(df)?, a, len)?,
        (other, Expr::Literal(b)) => compare_with_literal(op, &other.evaluate(df)?, b, len)?,
        _ => compare_columns(op, &left.evaluate(df)?, &right.evaluate(df)?)?,
    };
    let name = format!(
        "{} {} {}",
        operand_name(left),
        op.symbol(),
        operand_name(right)
    );
    Ok(Series::new(name, Arc::new(mask)))
}

fn literal_column(value: &Literal, len: usize) -> Series {
    Series::new("literal", repeat(value, len))
}

// The operator that gives the same result with the operands swapped.
fn flip(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::LtEq => BinaryOp::GtEq,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::GtEq => BinaryOp::LtEq,
        other => other,
    }
}

// Applies the Series comparison for `op`; `rhs` is a Scalar or an array.
fn apply_comparison(
    op: BinaryOp,
    lhs: &Series,
    rhs: impl crate::IntoDatum,
) -> Result<BooleanArray, RusticFramesError> {
    let result = match op {
        BinaryOp::Eq => lhs.equal(rhs),
        BinaryOp::NotEq => lhs.not_equal(rhs),
        BinaryOp::Lt => lhs.less_than(rhs),
        BinaryOp::LtEq => lhs.less_than_or_equal(rhs),
        BinaryOp::Gt => lhs.greater_than(rhs),
        BinaryOp::GtEq => lhs.greater_than_or_equal(rhs),
        _ => unreachable!("only comparison operators reach here"),
    }?;
    result
        .as_primitive::<BooleanArray>()
        .cloned()
        .ok_or_else(|| crate::expected_array("BooleanArray"))
}

fn type_mismatch(op: BinaryOp, left: &DataType, right: &DataType) -> RusticFramesError {
    RusticFramesError::TypeMismatch(format!(
        "cannot compare {left} with {right} using {}",
        op.symbol()
    ))
}

// `left op right` for two columns of the same type.
fn compare_columns(
    op: BinaryOp,
    left: &Series,
    right: &Series,
) -> Result<BooleanArray, RusticFramesError> {
    if left.dtype() != right.dtype() {
        return Err(type_mismatch(op, left.dtype(), right.dtype()));
    }
    let mask = apply_comparison(op, left, right.data().clone())?;
    let nan = match (nan_mask(left.data()), nan_mask(right.data())) {
        (Some(a), Some(b)) => Some(arrow::compute::or(&a, &b)?),
        (a, b) => a.or(b),
    };
    Ok(nan.map_or(mask.clone(), |nan| apply_nan(op, mask, &nan)))
}

// `column op value`, converting the literal (or, if that would lose
// information, the column) so that both sides have one type.
fn compare_with_literal(
    op: BinaryOp,
    column: &Series,
    value: &Literal,
    len: usize,
) -> Result<BooleanArray, RusticFramesError> {
    let mut column = column.clone();
    let mut scalar = repeat(value, 1);
    if let Some(dtype) = coercion_target(value, &column).cloned() {
        let converted = cast(&scalar, &dtype).ok().filter(|c| round_trips(value, c));
        match converted {
            Some(converted) => scalar = converted,
            None => {
                // Not representable in the column's type: compare in Float64.
                let as_float = Literal::Float64(match value {
                    Literal::Int64(v) => *v as f64,
                    Literal::Float64(v) => *v,
                    _ => unreachable!("only number literals are converted"),
                });
                column = column.derived(column.name(), cast(column.data(), &DataType::Float64)?);
                scalar = repeat(&as_float, 1);
            }
        }
    }
    if column.dtype() != scalar.data_type() {
        return Err(type_mismatch(op, column.dtype(), scalar.data_type()));
    }
    let mask = apply_comparison(op, &column, Scalar::new(scalar.clone()))?;
    // Only a NaN literal can add NaNs beyond the column's own.
    let nan = match nan_mask(&scalar) {
        Some(_) => Some(BooleanArray::from(vec![true; len])),
        None => nan_mask(column.data()),
    };
    Ok(nan.map_or(mask.clone(), |nan| apply_nan(op, mask, &nan)))
}

// Which elements of a float array are NaN (null elements are not), or
// `None` for other types and for float arrays without any NaN.
fn nan_mask(array: &ArrayRef) -> Option<BooleanArray> {
    let flags: Vec<bool> = match array.data_type() {
        DataType::Float32 => array
            .as_primitive::<Float32Type>()
            .iter()
            .map(|v| v.is_some_and(f32::is_nan))
            .collect(),
        DataType::Float64 => array
            .as_primitive::<Float64Type>()
            .iter()
            .map(|v| v.is_some_and(f64::is_nan))
            .collect(),
        _ => return None,
    };
    flags.contains(&true).then(|| BooleanArray::from(flags))
}

// Arrow orders NaN above every number; IEEE says every comparison with NaN
// is false, except `!=`. Rewrites the values where `nan` is set, keeping
// the nulls.
fn apply_nan(op: BinaryOp, mask: BooleanArray, nan: &BooleanArray) -> BooleanArray {
    let keep = !nan.values();
    let mut values = mask.values() & &keep;
    if op == BinaryOp::NotEq {
        values = &values | nan.values();
    }
    BooleanArray::new(values, mask.nulls().cloned())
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

    // ---- comparisons ----

    const OPS: [&str; 6] = ["==", "!=", "<", "<=", ">", ">="];

    // The six comparisons of `left` with `right`, each as "a,b,c" values.
    fn six(left: Expr, right: Expr, df: &DataFrame) -> Vec<String> {
        [
            left.clone().eq(right.clone()),
            left.clone().neq(right.clone()),
            left.clone().lt(right.clone()),
            left.clone().lt_eq(right.clone()),
            left.clone().gt(right.clone()),
            left.gt_eq(right),
        ]
        .into_iter()
        .map(|e| eval(e, df).join(","))
        .collect()
    }

    fn days(y: i32, m: u32, d: u32) -> i32 {
        match lit_date(y, m, d) {
            Expr::Literal(Literal::Date32(days)) => days,
            _ => unreachable!(),
        }
    }

    fn compare_frame() -> DataFrame {
        DataFrame::new(vec![
            Series::from("i", vec![Some(1i64), Some(2), Some(3), None]),
            Series::from("j", vec![Some(3i64), Some(2), Some(1), Some(1)]),
            Series::from("x", vec![Some(1.5f64), Some(2.0), None, Some(3.0)]),
            Series::from("y", vec![Some(2.0f64), Some(2.0), Some(1.0), Some(1.0)]),
            Series::from(
                "s",
                vec![Some("apple"), Some("banana"), None, Some("cherry")],
            ),
            Series::from(
                "t",
                vec![Some("banana"), Some("banana"), Some("a"), Some("a")],
            ),
            Series::new(
                "d",
                Arc::new(Date32Array::from(vec![
                    Some(days(1993, 12, 31)),
                    Some(days(1994, 1, 1)),
                    None,
                    Some(days(1995, 1, 1)),
                ])),
            ),
            Series::new(
                "ts",
                Arc::new(arrow::array::TimestampMillisecondArray::from(vec![
                    0i64, 1, 2, 3,
                ])),
            ),
            Series::from("a32", vec![Some(1i32), Some(2), None, Some(3)]),
            Series::from("f32", vec![Some(0.5f32), Some(1.5), None, Some(0.5)]),
            Series::from("u8", vec![1u8, 2, 3, 4]),
        ])
        .unwrap()
    }

    // Results for rows [below, equal, null, above] the compared value.
    const PATTERN: [&str; 6] = [
        "false,true,null,false",
        "true,false,null,true",
        "true,false,null,false",
        "true,true,null,false",
        "false,false,null,true",
        "false,true,null,true",
    ];

    #[test]
    fn test_comparison_methods_build_structural_nodes() {
        let build: [fn(Expr, Expr) -> Expr; 6] = [
            Expr::eq,
            Expr::neq,
            Expr::lt,
            Expr::lt_eq,
            Expr::gt,
            Expr::gt_eq,
        ];
        let ops = [
            BinaryOp::Eq,
            BinaryOp::NotEq,
            BinaryOp::Lt,
            BinaryOp::LtEq,
            BinaryOp::Gt,
            BinaryOp::GtEq,
        ];
        for ((f, op), symbol) in build.into_iter().zip(ops).zip(OPS) {
            let e = f(col("a"), lit(1));
            assert_eq!(
                e,
                Expr::Binary {
                    op,
                    left: Box::new(col("a")),
                    right: Box::new(lit(1)),
                }
            );
            assert_eq!(operand_name(&e), format!("(a {symbol} 1)"));
        }
        assert_ne!(col("a").lt(lit(1)), col("a").lt_eq(lit(1)));
    }

    #[test]
    fn test_int64_comparisons() {
        let df = compare_frame();
        // The null is the last row of `i`.
        assert_eq!(
            six(col("i"), lit(2), &df),
            [
                "false,true,false,null",
                "true,false,true,null",
                "true,false,false,null",
                "true,true,false,null",
                "false,false,true,null",
                "false,true,true,null",
            ]
        );
        let s = col("i").gt(lit(2)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Boolean);
    }

    #[test]
    fn test_float64_comparisons() {
        assert_eq!(six(col("x"), lit(2.0), &compare_frame()), PATTERN);
    }

    #[test]
    fn test_utf8_comparisons() {
        assert_eq!(six(col("s"), lit("banana"), &compare_frame()), PATTERN);
    }

    #[test]
    fn test_date32_comparisons() {
        let df = compare_frame();
        assert_eq!(six(col("d"), lit_date(1994, 1, 1), &df), PATTERN);
    }

    #[test]
    fn test_comparison_with_a_literal_on_either_side() {
        let df = compare_frame();
        // `2 < i` is `i > 2`.
        assert_eq!(
            eval(lit(2).lt(col("i")), &df),
            ["false", "false", "true", "null"]
        );
        assert_eq!(
            eval(lit(2.0).gt_eq(col("x")), &df),
            ["true", "true", "null", "false"]
        );
        assert_eq!(
            eval(lit("banana").neq(col("s")), &df),
            ["true", "false", "null", "true"]
        );
        assert_eq!(
            eval(lit_date(1994, 1, 1).lt_eq(col("d")), &df),
            ["false", "true", "null", "true"]
        );
        // The result is named in the written order.
        let s = lit(2).lt(col("i")).evaluate(&df).unwrap();
        assert_eq!(s.name(), "2 < i");
        // Two literals.
        assert_eq!(eval(lit(1).lt(lit(2)), &df), ["true"; 4]);
        assert_eq!(eval(lit(1).eq(lit(1.0)), &df), ["true"; 4]);
        assert_eq!(eval(lit("a").gt(lit("b")), &df), ["false"; 4]);
    }

    #[test]
    fn test_nulls_give_null() {
        let df = compare_frame();
        // A null on either side gives null; only the last row of `i` is null.
        assert_eq!(
            eval(col("i").eq(col("j")), &df),
            ["false", "true", "false", "null"]
        );
        assert_eq!(
            eval(col("j").neq(col("i")), &df),
            ["true", "false", "true", "null"]
        );
        let s = col("i").lt(lit(2)).evaluate(&df).unwrap();
        assert_eq!(s.data().null_count(), 1);
    }

    #[test]
    fn test_literal_is_converted_to_the_column_type() {
        let df = compare_frame();
        // Int32 column, Int64 literal.
        assert_eq!(six(col("a32"), lit(2), &df), PATTERN);
        // A whole Float64 literal fits an Int32 column too.
        assert_eq!(six(col("a32"), lit(2.0), &df), PATTERN);
        // Float32 column, Float64 literal: 0.5 is exact in Float32.
        assert_eq!(
            six(col("f32"), lit(0.5), &df),
            [
                "true,false,null,true",
                "false,true,null,false",
                "false,false,null,false",
                "true,false,null,true",
                "false,true,null,false",
                "true,true,null,true",
            ]
        );
        // Float32 column, Int64 literal.
        assert_eq!(
            eval(col("f32").lt(lit(1)), &df),
            ["true", "false", "null", "true"]
        );
    }

    #[test]
    fn test_lossy_literal_falls_back_to_float64() {
        let df = compare_frame();
        // 2.5 is not an Int32: the comparison runs in Float64 instead of
        // failing or truncating the literal to 2.
        assert_eq!(
            six(col("a32"), lit(2.5), &df),
            [
                "false,false,null,false",
                "true,true,null,true",
                "true,true,null,false",
                "true,true,null,false",
                "false,false,null,true",
                "false,false,null,true",
            ]
        );
        assert_eq!(
            eval(lit(2.5).gt(col("a32")), &df),
            ["true", "true", "null", "false"]
        );
        // 0.1 is not exact in Float32 either: 0.5f32 > 0.1 is still true.
        assert_eq!(
            eval(col("f32").gt(lit(0.1)), &df),
            ["true", "true", "null", "true"]
        );
        // Out of range for the column type, so Float64 again.
        let tiny = DataFrame::new(vec![
            Series::from("i8", vec![1i8, 2, 3]),
            Series::from("u", vec![1u8, 2, 3]),
        ])
        .unwrap();
        assert_eq!(eval(col("i8").lt(lit(300)), &tiny), ["true"; 3]);
        assert_eq!(eval(col("u").gt(lit(-1)), &tiny), ["true"; 3]);
        // A whole Float64 literal keeps the exact integer comparison.
        let big =
            DataFrame::new(vec![Series::from("b", vec![1i64 << 53, (1i64 << 53) + 1])]).unwrap();
        assert_eq!(
            eval(col("b").eq(lit(9_007_199_254_740_992.0)), &big),
            ["true", "false"]
        );
    }

    #[test]
    fn test_column_against_column_with_equal_types() {
        let df = compare_frame();
        assert_eq!(
            six(col("i"), col("j"), &df),
            [
                "false,true,false,null",
                "true,false,true,null",
                "true,false,false,null",
                "true,true,false,null",
                "false,false,true,null",
                "false,true,true,null",
            ]
        );
        assert_eq!(
            eval(col("x").lt(col("y")), &df),
            ["true", "false", "null", "false"]
        );
        assert_eq!(
            eval(col("s").gt_eq(col("t")), &df),
            ["false", "true", "null", "true"]
        );
        assert_eq!(
            eval(col("d").eq(col("d")), &df),
            ["true", "true", "null", "true"]
        );
    }

    #[test]
    fn test_column_against_column_with_different_types_is_a_type_mismatch() {
        let df = compare_frame();
        let pairs = [
            ("i", "a32"), // Int64 against Int32
            ("i", "x"),   // Int64 against Float64
            ("s", "i"),   // string against number
            ("d", "ts"),  // Date32 against Timestamp
            ("d", "i"),   // date against number
            ("f32", "x"), // Float32 against Float64
        ];
        for (l, r) in pairs {
            for e in [
                col(l).eq(col(r)),
                col(l).neq(col(r)),
                col(l).lt(col(r)),
                col(l).lt_eq(col(r)),
                col(l).gt(col(r)),
                col(l).gt_eq(col(r)),
            ] {
                let err = e.evaluate(&df).unwrap_err();
                assert!(
                    matches!(err, RusticFramesError::TypeMismatch(_)),
                    "{l} {r} {err:?}"
                );
            }
        }
        let err = col("nope").eq(col("i")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
    }

    #[test]
    fn test_literal_of_another_kind_is_a_type_mismatch() {
        let df = compare_frame();
        for e in [
            col("i").eq(lit("1")),
            col("s").eq(lit(1)),
            col("i").lt(lit(true)),
            col("d").gt(lit(1)),
            col("i").gt_eq(lit_date(1994, 1, 1)),
            col("d").eq(lit("1994-01-01")),
        ] {
            let err = e.evaluate(&df).unwrap_err();
            assert!(matches!(err, RusticFramesError::TypeMismatch(_)), "{err:?}");
        }
    }

    fn nan_frame() -> DataFrame {
        let nan = f64::NAN;
        let nan32 = f32::NAN;
        DataFrame::new(vec![
            Series::from(
                "n",
                vec![Some(1.0f64), Some(nan), None, Some(3.0), Some(nan)],
            ),
            Series::from(
                "m",
                vec![Some(nan), Some(nan), Some(2.0f64), Some(3.0), None],
            ),
            Series::from(
                "n32",
                vec![Some(1.0f32), Some(nan32), None, Some(3.0), Some(nan32)],
            ),
            Series::from(
                "m32",
                vec![Some(nan32), Some(nan32), Some(2.0f32), Some(3.0), None],
            ),
        ])
        .unwrap()
    }

    #[test]
    fn test_nan_against_a_literal_follows_ieee() {
        let df = nan_frame();
        let expected = [
            "false,false,null,false,false", // ==
            "true,true,null,true,true",     // !=
            "true,false,null,false,false",  // <
            "true,false,null,false,false",  // <=
            "false,false,null,true,false",  // >
            "false,false,null,true,false",  // >=
        ];
        assert_eq!(six(col("n"), lit(2.0), &df), expected);
        assert_eq!(six(col("n32"), lit(2.0), &df), expected);
        // The literal on the left reads the same way.
        assert_eq!(
            eval(lit(2.0).gt(col("n")), &df),
            ["true", "false", "null", "false", "false"]
        );
        // A NaN literal: nothing compares, everything differs.
        let against_nan = [
            "false,false,null,false,false",
            "true,true,null,true,true",
            "false,false,null,false,false",
            "false,false,null,false,false",
            "false,false,null,false,false",
            "false,false,null,false,false",
        ];
        assert_eq!(six(col("n"), lit(f64::NAN), &df), against_nan);
        assert_eq!(six(col("n32"), lit(f64::NAN), &df), against_nan);
        assert_eq!(six(lit(f64::NAN), col("n"), &df), against_nan);
        // Integers have no NaN: a NaN literal against an Int64 column.
        let ints = DataFrame::new(vec![Series::from("i", vec![1i64, 2])]).unwrap();
        assert_eq!(eval(col("i").lt(lit(f64::NAN)), &ints), ["false", "false"]);
        assert_eq!(eval(col("i").neq(lit(f64::NAN)), &ints), ["true", "true"]);
    }

    #[test]
    fn test_nan_in_column_against_column_follows_ieee() {
        let df = nan_frame();
        let expected = [
            "false,false,null,true,null",  // ==
            "true,true,null,false,null",   // !=
            "false,false,null,false,null", // <
            "false,false,null,true,null",  // <=
            "false,false,null,false,null", // >
            "false,false,null,true,null",  // >=
        ];
        assert_eq!(six(col("n"), col("m"), &df), expected);
        assert_eq!(six(col("n32"), col("m32"), &df), expected);
        // NaN against itself.
        assert_eq!(
            eval(col("n").eq(col("n")), &df),
            ["true", "false", "null", "true", "false"]
        );
        assert_eq!(
            eval(col("n").neq(col("n")), &df),
            ["false", "true", "null", "false", "true"]
        );
    }

    #[test]
    fn test_comparison_result_names() {
        let df = DataFrame::new(vec![
            Series::from("a", vec![1i64, 2]),
            Series::from("b", vec![2i64, 1]),
            Series::new("d", Arc::new(Date32Array::from(vec![0, 1]))),
        ])
        .unwrap();
        let name = |e: Expr| e.evaluate(&df).unwrap().name().to_string();
        assert_eq!(name(col("a").gt(lit(1))), "a > 1");
        assert_eq!(name(col("a").eq(col("b"))), "a == b");
        assert_eq!(name(col("a").neq(col("b"))), "a != b");
        assert_eq!(name(col("a").lt(lit(2.0))), "a < 2");
        assert_eq!(name(col("a").lt_eq(lit(2))), "a <= 2");
        assert_eq!(name(col("a").gt_eq(col("b"))), "a >= b");
        assert_eq!(name(lit(1).lt(col("a"))), "1 < a");
        assert_eq!(
            name(col("d").gt_eq(lit_date(1994, 1, 1))),
            "d >= 1994-01-01"
        );
        // Arithmetic operands are parenthesised, aliases written as is.
        assert_eq!(
            name((col("a") + lit(1)).lt(col("b") * lit(2))),
            "(a + 1) < (b * 2)"
        );
        assert_eq!(name(col("a").alias("n").gt(lit(1))), "n > 1");
        assert_eq!(name(col("a").gt(lit(1)).alias("big")), "big");
        // A comparison is an operand of another comparison.
        assert_eq!(name(col("a").gt(lit(1)).eq(lit(true))), "(a > 1) == true");
        assert_eq!(
            eval(col("a").gt(lit(1)).eq(lit(true)), &df),
            ["false", "true"]
        );
    }

    #[test]
    fn test_comparison_over_an_empty_frame() {
        let empty = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
        for e in [
            col("a").lt(lit(2)),
            col("a").lt(lit(2.5)),
            col("a").eq(col("a")),
        ] {
            let s = e.evaluate(&empty).unwrap();
            assert_eq!(s.len(), 0);
            assert_eq!(s.dtype(), &DataType::Boolean);
        }
    }
}
