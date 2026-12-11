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
//! value (dates as `YYYY-MM-DD`, whole floats with a decimal point so that
//! `2.0` and `2` differ) and an operand that is itself arithmetic is
//! wrapped in parentheses. `col("price") * (lit(1.0) - col("disc"))` is
//! named `"price * (1.0 - disc)"`.
//!
//! # Arithmetic
//!
//! `+ - * % /` combine two expressions and evaluate with the matching
//! [`Series`] method, so the same rules apply: both sides must have the
//! same type, nulls propagate, overflow is
//! [`RusticFramesError::ArithmeticOverflow`], a zero divisor in `%` is
//! [`RusticFramesError::DivisionByZero`] and `%` is integer-only. Series
//! arithmetic supports `Int32`, `Int64`, `Float32` and `Float64`, so other
//! integer widths give [`RusticFramesError::TypeMismatch`].
//!
//! `/` is pandas' true division instead: two integer operands (of any
//! widths) are both converted to `Float64`, the result is `Float64`, and a
//! zero divisor gives `inf`, `-inf` or `NaN` rather than an error.
//!
//! The one convenience is literal coercion. When exactly one side is a
//! literal and the other side is numeric, an `Int64` literal is converted
//! to the other side's type, so `col("qty") * lit(2)` works on an `Int32`
//! column. The conversion must be lossless: `3_000_000_000` for an `Int32`
//! column is a [`RusticFramesError::TypeMismatch`], never a truncation. A
//! `Float64` literal next to a `Float32` column is rounded to the nearest
//! `f32` (numpy 2's weak scalars) and the operation runs in `Float32`, so
//! `col("f32") * lit(0.1)` is `Float32`. A `Float64` literal is never
//! converted to an integer type: next to an integer column the column is
//! converted to `Float64` and the operation runs there, so `Int32`
//! `col("qty") * lit(2.0)` is `Float64`. When both sides are literals, an
//! `Int64` literal combined with a `Float64` literal becomes `Float64`. A
//! literal with an alias (`lit(1).alias("one")`) is coerced like the bare
//! literal; the alias only changes the name.
//!
//! # Comparisons
//!
//! [`Expr::eq`], [`Expr::neq`], [`Expr::lt`], [`Expr::lt_eq`],
//! [`Expr::gt`] and [`Expr::gt_eq`] give a boolean mask, null where either
//! side is null, named like arithmetic (`col("a").gt(lit(1))` is `"a > 1"`).
//! Column against column needs the same type, otherwise
//! [`RusticFramesError::TypeMismatch`]; so does a literal of another kind
//! (a string against a number). An `Int64` literal next to a numeric column
//! is converted to the column's type when that is lossless, as in
//! arithmetic. When it is not (`300` against an `Int8` column) the
//! comparison is still correct: it runs in `Float64`, where integers above
//! 2^53 compare approximately. A `Float64` literal next to an integer
//! column always runs the comparison in `Float64`, as pandas does, and one
//! next to a `Float32` column is rounded to `f32` first. String,
//! boolean and date literals are used as they are.
//!
//! NaN follows IEEE and pandas, not Arrow's total order: on float operands
//! every comparison involving NaN is `false`, except `!=`, which is `true`
//! (so `NaN == NaN` is `false`). Nulls stay null.
//!
//! Signed zero follows IEEE and pandas too: `-0.0` and `+0.0` are equal and
//! neither is less than the other, whereas Arrow's total order puts `-0.0`
//! first. Float operands are normalised (`-0.0 + 0.0 == 0.0`) before they
//! are compared.

use crate::calendar::{civil_from_days, days_from_civil, days_in_month};
use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Float64Array, Int64Array, PrimitiveArray,
    Scalar, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{
    DataType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use std::fmt;
use std::ops::{Add, BitAnd, BitOr, Div, Mul, Not, Rem, Sub};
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

/// A binary operator, the `op` of [`Expr::Binary`]: arithmetic, a
/// comparison or a logical combination.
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
    /// Logical AND (`&`) of two boolean masks, with null (Kleene) logic.
    And,
    /// Logical OR (`|`) of two boolean masks, with null (Kleene) logic.
    Or,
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
            BinaryOp::And => "&",
            BinaryOp::Or => "|",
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
/// `+ - * / %`, the comparison methods ([`Expr::gt`], [`Expr::eq`], ...) and
/// the logic and membership methods ([`Expr::and`], [`Expr::is_in`], ...),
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
    /// Element-wise arithmetic, comparison or logic between two expressions.
    Binary {
        /// The operator.
        op: BinaryOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// Logical negation of a boolean mask; nulls stay null.
    Not(Box<Expr>),
    /// Whether each value is one of a list of literals.
    IsIn {
        /// The expression whose values are looked up.
        expr: Box<Expr>,
        /// The accepted values.
        values: Vec<Literal>,
    },
    /// Whether each value is null.
    IsNull(Box<Expr>),
    /// Whether each value is not null.
    IsNotNull(Box<Expr>),
    /// Whether each string starts with a prefix (null stays null).
    StartsWith {
        /// The string expression.
        expr: Box<Expr>,
        /// The prefix to look for.
        prefix: String,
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
/// If the month is not in `1..=12` or the day does not exist in that month,
/// or if the date is outside the `Date32` range (a day count that does not
/// fit an `i32`, about years -5877641 to 5881580).
pub fn lit_date(year: i32, month: u32, day: u32) -> Expr {
    let year = i64::from(year);
    assert!(
        (1..=12).contains(&month) && (1..=days_in_month(year, month)).contains(&day),
        "invalid date: {year}-{month:02}-{day:02}"
    );
    let days = i32::try_from(days_from_civil(year, month, day))
        .unwrap_or_else(|_| panic!("lit_date: date out of Date32 range"));
    Expr::Literal(Literal::Date32(days))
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

    /// Logical AND with another boolean expression, with null (Kleene)
    /// logic: `false & null` is `false`, `true & null` is null. The same as
    /// the `&` operator.
    #[must_use]
    pub fn and(self, other: Expr) -> Expr {
        self.compare(BinaryOp::And, other)
    }

    /// Logical OR with another boolean expression, with null (Kleene)
    /// logic: `true | null` is `true`, `false | null` is null. The same as
    /// the `|` operator.
    #[must_use]
    pub fn or(self, other: Expr) -> Expr {
        self.compare(BinaryOp::Or, other)
    }

    /// Logical NOT of a boolean expression; nulls stay null. The same as
    /// the `!` operator.
    #[must_use]
    #[allow(clippy::should_implement_trait)] // polars-compatible name
    pub fn not(self) -> Expr {
        Expr::Not(Box::new(self))
    }

    /// Whether `low <= self <= high`, inclusive on both ends. It is
    /// `self.gt_eq(low).and(self.lt_eq(high))`, so it follows their rules.
    #[must_use]
    pub fn between(self, low: Expr, high: Expr) -> Expr {
        self.clone().gt_eq(low).and(self.lt_eq(high))
    }

    /// Whether each value is one of `values`, as a boolean mask without
    /// nulls (a null value is never found, as in pandas `isin`).
    ///
    /// The literals must all be of one kind, except that `Int64` and
    /// `Float64` may be mixed (the lookup then runs in `Float64`, and an
    /// integer that is not exact there is a
    /// [`RusticFramesError::TypeMismatch`]). Numbers compare by exact value
    /// across integer and float widths. An empty list matches nothing.
    #[must_use]
    pub fn is_in<I, V>(self, values: I) -> Expr
    where
        I: IntoIterator<Item = V>,
        V: Into<Literal>,
    {
        Expr::IsIn {
            expr: Box::new(self),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// Whether each value is null, as a boolean mask without nulls.
    #[must_use]
    pub fn is_null(self) -> Expr {
        Expr::IsNull(Box::new(self))
    }

    /// Whether each value is not null, as a boolean mask without nulls.
    #[must_use]
    pub fn is_not_null(self) -> Expr {
        Expr::IsNotNull(Box::new(self))
    }

    /// Whether each string starts with `prefix` (null stays null). A
    /// non-string expression is a [`RusticFramesError::TypeMismatch`].
    #[must_use]
    pub fn starts_with(self, prefix: &str) -> Expr {
        Expr::StartsWith {
            expr: Box::new(self),
            prefix: prefix.to_string(),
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
    /// assert_eq!(revenue.name(), "price * (1.0 - disc)");
    /// assert_eq!(revenue.value_at(1).unwrap(), "150");
    /// ```
    ///
    /// Comparisons give a boolean mask; an integer literal is converted to
    /// the column's type, or the comparison runs in `Float64` when it
    /// cannot be (and always for a float literal next to an integer
    /// column):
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
    ///
    /// Conditions combine with `&`, `|` and `!` (null logic as in SQL), and
    /// `between`, `is_in`, `is_null` and `starts_with` build masks too:
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("mode", vec!["MAIL", "SHIP", "AIR", "MAIL"]),
    ///     Series::from("disc", vec![0.04, 0.06, 0.06, 0.09]),
    /// ])
    /// .unwrap();
    /// let keep = col("mode").is_in(["MAIL", "SHIP"]) & col("disc").between(lit(0.05), lit(0.07));
    /// let mask = keep.evaluate(&df).unwrap();
    /// assert_eq!(mask.name(), "mode in ('MAIL', 'SHIP') & ((disc >= 0.05) & (disc <= 0.07))");
    /// assert_eq!(df.filter_by_mask(&mask).unwrap().shape().0, 1);
    /// ```
    pub fn evaluate(&self, df: &DataFrame) -> Result<Series, RusticFramesError> {
        match self {
            Expr::Column(name) => Ok(df.column(name)?.clone()),
            Expr::Literal(value) => Ok(Series::new("literal", repeat(value, df.shape().0))),
            Expr::Alias { expr, name } => {
                let s = expr.evaluate(df)?;
                // `derived` keeps the series' other metadata (date format).
                Ok(s.derived(name.as_ref(), s.data().clone()))
            }
            Expr::Binary { op, left, right } => evaluate_binary(*op, left, right, df),
            Expr::Not(inner) => evaluate_not(inner, df).map(|s| named(self, s)),
            Expr::IsIn { expr, values } => evaluate_is_in(expr, values, df).map(|s| named(self, s)),
            Expr::IsNull(inner) => evaluate_null(inner, true, df).map(|s| named(self, s)),
            Expr::IsNotNull(inner) => evaluate_null(inner, false, df).map(|s| named(self, s)),
            Expr::StartsWith { expr, prefix } => {
                evaluate_starts_with(expr, prefix, df).map(|s| named(self, s))
            }
        }
    }
}

// The sub-expressions of an expression, for the optimizer's walks: the
// one place that lists which fields of each kind are sub-expressions.
impl Expr {
    /// The direct sub-expressions, left to right.
    pub(crate) fn children(&self) -> [Option<&Expr>; 2] {
        match self {
            Expr::Column(_) | Expr::Literal(_) => [None, None],
            Expr::Alias { expr, .. }
            | Expr::Not(expr)
            | Expr::IsIn { expr, .. }
            | Expr::IsNull(expr)
            | Expr::IsNotNull(expr)
            | Expr::StartsWith { expr, .. } => [Some(expr), None],
            Expr::Binary { left, right, .. } => [Some(left), Some(right)],
        }
    }

    /// A copy with each direct sub-expression `c` replaced by `f(c)`,
    /// called left to right; the node's own fields are cloned.
    pub(crate) fn map_children(&self, mut f: impl FnMut(&Expr) -> Expr) -> Expr {
        let mut new = |e: &Expr| Box::new(f(e));
        match self {
            Expr::Column(_) | Expr::Literal(_) => self.clone(),
            Expr::Alias { expr, name } => Expr::Alias {
                expr: new(expr),
                name: Arc::clone(name),
            },
            Expr::Binary { op, left, right } => {
                let left = new(left);
                let right = new(right);
                Expr::Binary {
                    op: *op,
                    left,
                    right,
                }
            }
            Expr::Not(e) => Expr::Not(new(e)),
            Expr::IsIn { expr, values } => Expr::IsIn {
                expr: new(expr),
                values: values.clone(),
            },
            Expr::IsNull(e) => Expr::IsNull(new(e)),
            Expr::IsNotNull(e) => Expr::IsNotNull(new(e)),
            Expr::StartsWith { expr, prefix } => Expr::StartsWith {
                expr: new(expr),
                prefix: prefix.clone(),
            },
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
impl_operator!(BitAnd, bitand, And);
impl_operator!(BitOr, bitor, Or);

impl Not for Expr {
    type Output = Expr;

    fn not(self) -> Expr {
        Expr::not(self)
    }
}

/// The expression as text, as `LazyFrame::explain` prints it: `a > 1`,
/// `price * (1.0 - disc) AS revenue`, `mode in ('MAIL', 'SHIP')`.
///
/// This is not the result name ([`Expr::evaluate`] keeps naming results as
/// the module docs describe): strings are quoted (a `'` inside is doubled),
/// aliases show as `AS name` instead of replacing the expression, and an
/// operand that is itself arithmetic, a comparison, a logical combination
/// or an alias is wrapped in parentheses.
///
/// # Examples
///
/// ```
/// use rusticframes::{col, lit, lit_date};
///
/// let revenue = (col("price") * (lit(1.0) - col("disc"))).alias("revenue");
/// assert_eq!(revenue.to_string(), "price * (1.0 - disc) AS revenue");
/// let late = col("shipped").gt(lit_date(1995, 3, 15)) & col("name").eq(lit("O'Brien"));
/// assert_eq!(late.to_string(), "(shipped > 1995-03-15) & (name == 'O''Brien')");
/// assert_eq!((!col("x").is_null()).to_string(), "!(x is null)");
/// ```
impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Column(name) => f.write_str(name),
            Expr::Literal(value) => f.write_str(&literal_text(value)),
            Expr::Alias { expr, name } => write!(f, "{expr} AS {name}"),
            Expr::Binary { op, left, right } => {
                write!(f, "{} {} {}", Operand(left), op.symbol(), Operand(right))
            }
            Expr::Not(inner) => match inner.as_ref() {
                Expr::Column(_) | Expr::Literal(_) | Expr::Not(_) => write!(f, "!{inner}"),
                _ => write!(f, "!({inner})"),
            },
            Expr::IsIn { expr, values } => {
                write!(f, "{} in (", Operand(expr))?;
                for (i, value) in values.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(&literal_text(value))?;
                }
                f.write_str(")")
            }
            Expr::IsNull(inner) => write!(f, "{} is null", Operand(inner)),
            Expr::IsNotNull(inner) => write!(f, "{} is not null", Operand(inner)),
            Expr::StartsWith { expr, prefix } => {
                write!(f, "{} starts with {}", Operand(expr), quoted(prefix))
            }
        }
    }
}

// An operand of a binary or postfix expression as `Display` prints it:
// wrapped in parentheses when it is itself binary or an alias.
struct Operand<'a>(&'a Expr);

impl fmt::Display for Operand<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Expr::Binary { .. } | Expr::Alias { .. } => write!(f, "({})", self.0),
            other => write!(f, "{other}"),
        }
    }
}

// A literal as `Display` prints it: like `literal_display`, with strings in
// single quotes.
fn literal_text(value: &Literal) -> String {
    match value {
        Literal::Utf8(v) => quoted(v),
        other => literal_display(other),
    }
}

// `text` in single quotes, with each `'` inside doubled (SQL style).
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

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
    if matches!(op, BinaryOp::And | BinaryOp::Or) {
        return evaluate_logic(op, left, right, df);
    }
    let len = df.shape().0;
    let (l, r) = match (literal_of(left), literal_of(right)) {
        (Some(a), Some(b)) => match (a, b) {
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
        (Some(a), None) => {
            let (r, l) = literal_operands(right.evaluate(df)?, a, len)?;
            (l, r)
        }
        (None, Some(b)) => literal_operands(left.evaluate(df)?, b, len)?,
        (None, None) => (left.evaluate(df)?, right.evaluate(df)?),
    };
    let result = match op {
        BinaryOp::Add => l.add(&r),
        BinaryOp::Sub => l.subtract(&r),
        BinaryOp::Mul => l.multiply(&r),
        BinaryOp::Div => true_divide(&l, &r),
        BinaryOp::Rem => l.modulo(&r),
        _ => unreachable!("comparisons and logic are evaluated separately"),
    }?;
    let name = binary_name(op, left, right);
    Ok(result.derived(name, result.data().clone()))
}

// The result name of `left op right`, e.g. `price * (1.0 - disc)`.
fn binary_name(op: BinaryOp, left: &Expr, right: &Expr) -> String {
    format!(
        "{} {} {}",
        operand_name(left),
        op.symbol(),
        operand_name(right)
    )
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
    let mask = match (literal_of(left), literal_of(right)) {
        (Some(a), Some(b)) => compare_with_literal(op, &literal_column(a, len), b)?,
        (Some(a), None) => compare_with_literal(flip(op), &right.evaluate(df)?, a)?,
        (None, Some(b)) => compare_with_literal(op, &left.evaluate(df)?, b)?,
        (None, None) => compare_columns(op, &left.evaluate(df)?, &right.evaluate(df)?)?,
    };
    let name = binary_name(op, left, right);
    Ok(Series::new(name, Arc::new(mask)))
}

// The literal an operand is, looking through aliases: `lit(1).alias("one")`
// is coerced like `lit(1)`.
pub(crate) fn literal_of(expr: &Expr) -> Option<&Literal> {
    match expr {
        Expr::Literal(value) => Some(value),
        Expr::Alias { expr, .. } => literal_of(expr),
        _ => None,
    }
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
    apply_comparison(op, left, right.data().clone())
}

// `column op value`, converting the literal (or, if that would lose
// information, the column) so that both sides have one type.
fn compare_with_literal(
    op: BinaryOp,
    column: &Series,
    value: &Literal,
) -> Result<BooleanArray, RusticFramesError> {
    let mut column = column.clone();
    let mut scalar = repeat(value, 1);
    if let Some(dtype) = coerced_type(value, column.dtype()) {
        if column.dtype() != &dtype {
            column = column.derived(column.name(), cast(column.data(), &dtype)?);
        }
        let weak = is_weak_float(value, &dtype);
        let converted = cast(&scalar, &dtype)
            .ok()
            .filter(|c| weak || round_trips(value, c));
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
    apply_comparison(op, &column, Scalar::new(scalar))
}

// Evaluates `left & right` or `left | right` (Kleene logic).
fn evaluate_logic(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let (l, r) = (left.evaluate(df)?, right.evaluate(df)?);
    let result = match op {
        BinaryOp::And => l.and(&r),
        BinaryOp::Or => l.or(&r),
        _ => unreachable!("only logical operators reach here"),
    }?;
    let name = binary_name(op, left, right);
    Ok(result.derived(name, result.data().clone()))
}

// Evaluates `!inner`.
fn evaluate_not(inner: &Expr, df: &DataFrame) -> Result<Series, RusticFramesError> {
    inner.evaluate(df)?.not()
}

// Evaluates `inner in values`.
fn evaluate_is_in(
    inner: &Expr,
    values: &[Literal],
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let s = inner.evaluate(df)?;
    if values.is_empty() {
        let none = BooleanArray::from(vec![false; s.len()]);
        return Ok(Series::new(s.name(), Arc::new(none)));
    }
    s.is_in(&literal_list(values)?)
}

// The literals of an `is_in` list as one series: one kind, except that
// Int64 and Float64 mix into Float64.
fn literal_list(values: &[Literal]) -> Result<Series, RusticFramesError> {
    let data: ArrayRef = match &values[0] {
        Literal::Int64(_) | Literal::Float64(_) => {
            if values.iter().all(|v| matches!(v, Literal::Int64(_))) {
                let ints = values.iter().map(|v| match v {
                    Literal::Int64(i) => *i,
                    _ => unreachable!(),
                });
                Arc::new(Int64Array::from_iter_values(ints))
            } else {
                let mut floats = Vec::with_capacity(values.len());
                for v in values {
                    floats.push(match v {
                        Literal::Float64(f) => *f,
                        Literal::Int64(_) => {
                            let one = literal_series(v, Some(&DataType::Float64), 1)?;
                            one.data().as_primitive::<Float64Type>().value(0)
                        }
                        _ => return Err(mixed_kinds()),
                    });
                }
                Arc::new(Float64Array::from(floats))
            }
        }
        Literal::Utf8(_) => Arc::new(StringArray::from_iter_values(all_of(
            values,
            |v| match v {
                Literal::Utf8(s) => Some(s.as_str()),
                _ => None,
            },
        )?)),
        Literal::Boolean(_) => Arc::new(BooleanArray::from(all_of(values, |v| match v {
            Literal::Boolean(b) => Some(*b),
            _ => None,
        })?)),
        Literal::Date32(_) => Arc::new(Date32Array::from(all_of(values, |v| match v {
            Literal::Date32(d) => Some(*d),
            _ => None,
        })?)),
    };
    Ok(Series::new("values", data))
}

// `pick` of every literal of an `is_in` list, or the mixed-kinds error if
// it rejects one.
fn all_of<'a, T>(
    values: &'a [Literal],
    pick: impl Fn(&'a Literal) -> Option<T>,
) -> Result<Vec<T>, RusticFramesError> {
    values
        .iter()
        .map(pick)
        .collect::<Option<_>>()
        .ok_or_else(mixed_kinds)
}

// The error of an `is_in` list mixing kinds (other than Int64 with Float64).
fn mixed_kinds() -> RusticFramesError {
    RusticFramesError::TypeMismatch(
        "is_in values must be of one kind (Int64 and Float64 may be mixed)".to_string(),
    )
}

// Evaluates `inner is null` (or `is not null` if `null` is false).
fn evaluate_null(inner: &Expr, null: bool, df: &DataFrame) -> Result<Series, RusticFramesError> {
    let s = inner.evaluate(df)?;
    if null { s.is_null() } else { s.is_not_null() }
}

// Evaluates `inner starts with prefix`.
fn evaluate_starts_with(
    inner: &Expr,
    prefix: &str,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let s = inner.evaluate(df)?;
    if s.dtype() != &DataType::Utf8 {
        return Err(RusticFramesError::TypeMismatch(format!(
            "starts_with needs strings, but '{}' is {}",
            s.name(),
            s.dtype()
        )));
    }
    let prefix = Scalar::new(StringArray::from(vec![prefix]));
    let mask = arrow::compute::kernels::comparison::starts_with(s.data(), &prefix)?;
    Ok(Series::new(s.name(), Arc::new(mask)))
}

// The type a number literal and a column of type `dtype` are combined in,
// or `None` if the literal is used as it is (not a number, or the column is
// not numeric). An `Int64` literal becomes the column's type (the caller
// checks that this loses nothing). A `Float64` literal never becomes an
// integer type: next to an integer column both sides are `Float64`, as in
// pandas.
fn coerced_type(value: &Literal, dtype: &DataType) -> Option<DataType> {
    let integer = crate::dtype::is_integer(dtype);
    let float = crate::dtype::is_float(dtype);
    match value {
        Literal::Int64(_) if integer || float => Some(dtype.clone()),
        Literal::Float64(_) if integer => Some(DataType::Float64),
        Literal::Float64(_) if float => Some(dtype.clone()),
        _ => None,
    }
}

// Whether `value` is a float literal next to a `Float32` column: it adopts
// the column's type by rounding to the nearest `f32`, whatever it loses
// (numpy 2's weak scalars).
fn is_weak_float(value: &Literal, dtype: &DataType) -> bool {
    matches!(value, Literal::Float64(_)) && dtype == &DataType::Float32
}

// `column` and the literal `value` (repeated to `len`) as two series of one
// type, following `coerced_type`.
fn literal_operands(
    column: Series,
    value: &Literal,
    len: usize,
) -> Result<(Series, Series), RusticFramesError> {
    let Some(dtype) = coerced_type(value, column.dtype()) else {
        return Ok((column, literal_series(value, None, len)?));
    };
    let literal = literal_series(value, Some(&dtype), len)?;
    if column.dtype() == &dtype {
        return Ok((column, literal));
    }
    let data = cast(column.data(), &dtype)?;
    Ok((column.derived(column.name(), data), literal))
}

// `left / right` as pandas' true division: two integer operands (of any
// widths) are divided as `Float64`, and a zero divisor gives inf or NaN
// instead of an error. Other operands follow `Series::divide`.
fn true_divide(left: &Series, right: &Series) -> Result<Series, RusticFramesError> {
    let (left, right) = if left.dtype().is_integer() && right.dtype().is_integer() {
        let as_float = |s: &Series| -> Result<Series, RusticFramesError> {
            Ok(s.derived(s.name(), cast(s.data(), &DataType::Float64)?))
        };
        (as_float(left)?, as_float(right)?)
    } else {
        (left.clone(), right.clone())
    };
    if left.len() == right.len() && left.dtype() == right.dtype() && left.dtype().is_floating() {
        let quotient = arrow::compute::kernels::numeric::div(left.data(), right.data())?;
        return Ok(left.derived(left.name(), quotient));
    }
    left.divide(&right)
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
            // Convert one value (and check it), then repeat the result.
            let one = cast(&repeat(value, 1), dtype).map_err(|_| mismatch())?;
            if !is_weak_float(value, dtype) && !round_trips(value, &one) {
                return Err(mismatch());
            }
            repeat_array(&one, len)?
        }
    };
    Ok(Series::new("literal", data))
}

// A one-element array repeated `len` times.
fn repeat_array(one: &ArrayRef, len: usize) -> Result<ArrayRef, RusticFramesError> {
    macro_rules! fill {
        ($t:ty) => {
            Arc::new(PrimitiveArray::<$t>::from_value(
                one.as_primitive::<$t>().value(0),
                len,
            )) as ArrayRef
        };
    }
    Ok(match one.data_type() {
        DataType::Int8 => fill!(Int8Type),
        DataType::Int16 => fill!(Int16Type),
        DataType::Int32 => fill!(Int32Type),
        DataType::Int64 => fill!(Int64Type),
        DataType::UInt8 => fill!(UInt8Type),
        DataType::UInt16 => fill!(UInt16Type),
        DataType::UInt32 => fill!(UInt32Type),
        DataType::UInt64 => fill!(UInt64Type),
        DataType::Float32 => fill!(Float32Type),
        DataType::Float64 => fill!(Float64Type),
        _ => {
            let indices = arrow::array::UInt32Array::from(vec![0u32; len]);
            arrow::compute::take(one, &indices, None)?
        }
    })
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
        Expr::Not(inner) => format!("!{}", operand_name(inner)),
        Expr::IsIn { expr, values } => {
            let list: Vec<String> = values.iter().map(literal_quoted).collect();
            format!("{} in ({})", operand_name(expr), list.join(", "))
        }
        Expr::IsNull(inner) => format!("{} is null", operand_name(inner)),
        Expr::IsNotNull(inner) => format!("{} is not null", operand_name(inner)),
        Expr::StartsWith { expr, prefix } => {
            format!("{} starts with '{prefix}'", operand_name(expr))
        }
    }
}

// A literal as written in a list: like `literal_display`, with strings in
// single quotes.
fn literal_quoted(value: &Literal) -> String {
    match value {
        Literal::Utf8(v) => format!("'{v}'"),
        other => literal_display(other),
    }
}

// `series` renamed to the result name of `expr`.
fn named(expr: &Expr, series: Series) -> Series {
    series.derived(operand_name(expr), series.data().clone())
}

fn literal_display(value: &Literal) -> String {
    match value {
        Literal::Int64(v) => v.to_string(),
        Literal::Float64(v) => {
            let text = v.to_string();
            // A whole float keeps a decimal point, so `2.0` and `2` differ.
            if v.is_finite() && !text.contains('.') {
                format!("{text}.0")
            } else {
                text
            }
        }
        Literal::Utf8(v) => v.clone(),
        Literal::Boolean(v) => v.to_string(),
        Literal::Date32(days) => {
            let (y, m, d) = civil_from_days(i64::from(*days));
            format!("{y:04}-{m:02}-{d:02}")
        }
    }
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

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Expr {}
    impl Sealed for &str {}
    impl Sealed for String {}
    impl Sealed for &String {}
}

/// What a `select` list can hold: an [`Expr`], or a column name (`&str` or
/// `String`), which selects that column like [`col`]. A bare string is never
/// a text value: use [`lit`] for that.
///
/// The items of one list have the same type, so a list that mixes names and
/// expressions writes the names with [`col`]. This trait is sealed.
pub trait SelectItem: sealed::Sealed {
    #[doc(hidden)]
    fn into_expr(self) -> Expr;
}

impl SelectItem for Expr {
    fn into_expr(self) -> Expr {
        self
    }
}

impl SelectItem for &str {
    fn into_expr(self) -> Expr {
        todo!("column names in select")
    }
}

impl SelectItem for String {
    fn into_expr(self) -> Expr {
        todo!("column names in select")
    }
}

impl SelectItem for &String {
    fn into_expr(self) -> Expr {
        todo!("column names in select")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::values;
    use arrow::array::Array;
    use arrow::datatypes::DataType;

    fn sample() -> DataFrame {
        DataFrame::new(vec![
            Series::from("a", vec![Some(1i32), None, Some(3)]),
            Series::from("b", vec!["x", "y", "z"]),
        ])
        .unwrap()
    }

    #[test]
    fn test_col_returns_the_column() {
        let df = sample();
        let s = col("a").evaluate(&df).unwrap();
        assert_eq!(s.name(), "a");
        assert_eq!(s.data(), df.column("a").unwrap().data());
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
    fn test_leap_day_of_a_leap_century() {
        // 2000 is divisible by 400, so it has a 29th of February.
        assert_eq!(
            lit_date(2000, 2, 29),
            Expr::Literal(Literal::Date32(11_016))
        );
    }

    #[test]
    #[should_panic(expected = "invalid date: 1900-02-29")]
    fn test_leap_day_of_a_common_century_panics() {
        // 1900 is divisible by 100 but not by 400.
        let _ = lit_date(1900, 2, 29);
    }

    #[test]
    #[should_panic(expected = "lit_date: date out of Date32 range")]
    fn test_date_beyond_date32_panics_cleanly() {
        let _ = lit_date(i32::MAX, 1, 1);
    }

    #[test]
    #[should_panic(expected = "lit_date: date out of Date32 range")]
    fn test_date_before_date32_panics_cleanly() {
        let _ = lit_date(i32::MIN, 12, 31);
    }

    #[test]
    fn test_extreme_dates_are_named_and_compared() {
        let df = DataFrame::new(vec![Series::new(
            "d",
            Arc::new(Date32Array::from(vec![i32::MIN, 0, i32::MAX])),
        )])
        .unwrap();
        let max = Expr::Literal(Literal::Date32(i32::MAX));
        let min = Expr::Literal(Literal::Date32(i32::MIN));
        let s = col("d").lt(max.clone()).evaluate(&df).unwrap();
        assert_eq!(s.name(), "d < 5881580-07-11");
        assert_eq!(values(&s), ["true", "true", "false"]);
        let s = col("d").gt_eq(min.clone()).evaluate(&df).unwrap();
        assert_eq!(s.name(), "d >= -5877641-06-23");
        assert_eq!(values(&s), ["true"; 3]);
        assert_eq!(operand_name(&max), "5881580-07-11");
        assert_eq!(operand_name(&min), "-5877641-06-23");
        // The dates at both ends round-trip through lit_date.
        assert_eq!(lit_date(5_881_580, 7, 11), max);
        assert_eq!(lit_date(-5_877_641, 6, 23), min);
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
    fn test_literal_coercion_looks_through_aliases() {
        let df = DataFrame::new(vec![
            Series::from("i", vec![1i32, 2]),
            Series::from("f", vec![0.5f32, 1.0]),
        ])
        .unwrap();
        let check = |e: Expr, dtype: DataType, name: &str, expected: [&str; 2]| {
            let s = e.evaluate(&df).unwrap();
            assert_eq!(s.dtype(), &dtype, "{name}");
            assert_eq!(s.name(), name);
            assert_eq!(values(&s), expected);
        };
        // The same as `col("i") + lit(1)`, named after the alias.
        check(
            col("i") + lit(1).alias("one"),
            DataType::Int32,
            "i + one",
            ["2", "3"],
        );
        check(
            lit(1).alias("one") + col("i"),
            DataType::Int32,
            "one + i",
            ["2", "3"],
        );
        check(
            col("i") + lit(1).alias("one").alias("uno"),
            DataType::Int32,
            "i + uno",
            ["2", "3"],
        );
        // A float literal: Float64 next to an integer column, f32 next to Float32.
        check(
            lit(2.5).alias("x") * col("i"),
            DataType::Float64,
            "x * i",
            ["2.5", "5"],
        );
        check(
            col("i") / lit(2).alias("two"),
            DataType::Float64,
            "i / two",
            ["0.5", "1"],
        );
        check(
            col("f") * lit(0.1).alias("tenth"),
            DataType::Float32,
            "f * tenth",
            ["0.05", "0.1"],
        );
        // Comparisons.
        check(
            col("i").lt(lit(2).alias("two")),
            DataType::Boolean,
            "i < two",
            ["true", "false"],
        );
        check(
            lit(2.5).alias("x").gt(col("i")),
            DataType::Boolean,
            "x > i",
            ["true", "true"],
        );
        check(
            col("f").eq(lit(0.1).alias("tenth")),
            DataType::Boolean,
            "f == tenth",
            ["false", "false"],
        );
        // Two aliased literals.
        check(
            lit(1).alias("a") + lit(2.5).alias("b"),
            DataType::Float64,
            "a + b",
            ["3.5", "3.5"],
        );
        // An aliased literal is still a literal when alone.
        let s = lit(1).alias("one").evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Int64);
        // An aliased column is still a column.
        let s = (col("i") + col("i").alias("j") + lit(1).alias("one"))
            .evaluate(&df)
            .unwrap();
        assert_eq!(values(&s), ["3", "5"]);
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
    fn test_float_literal_is_never_coerced_to_an_integer() {
        let df1 = DataFrame::new(vec![
            Series::from("i", vec![3i32, 1]),
            Series::from("u", vec![3u8, 1]),
        ])
        .unwrap();
        let float = |e: Expr, expected: [&str; 2]| {
            let s = e.evaluate(&df1).unwrap();
            assert_eq!(s.dtype(), &DataType::Float64);
            assert_eq!(values(&s), expected);
        };
        float(col("i") / lit(2.0), ["1.5", "0.5"]);
        float(col("i") * lit(2.0), ["6", "2"]);
        float(lit(2.0) * col("i"), ["6", "2"]);
        float(col("i") + lit(2.5), ["5.5", "3.5"]);
        float(lit(10.5) - col("i"), ["7.5", "9.5"]);
        float(col("u") * lit(2.0), ["6", "2"]);
        float(col("u") + lit(0.5), ["3.5", "1.5"]);
        // Comparisons run in Float64 too (as in pandas): 2^53 + 1 is not
        // representable there.
        let big = &DataFrame::new(vec![Series::from("big", vec![(1i64 << 53) + 1])]).unwrap();
        assert_eq!(
            eval(col("big").gt(lit(9_007_199_254_740_992.0)), big),
            ["false"]
        );
        assert_eq!(
            eval(col("big").eq(lit(9_007_199_254_740_992.0)), big),
            ["true"]
        );
        assert_eq!(
            eval(lit(9_007_199_254_740_992.0).lt(col("big")), big),
            ["false"]
        );
        let b2 =
            &DataFrame::new(vec![Series::from("b2", vec![1i64 << 53, (1i64 << 53) + 1])]).unwrap();
        assert_eq!(
            eval(col("b2").eq(lit(9_007_199_254_740_992.0)), b2),
            ["true", "true"]
        );
        // An Int64 literal still becomes the column's integer type.
        let s = (col("i") + lit(1)).evaluate(&df1).unwrap();
        assert_eq!(s.dtype(), &DataType::Int32);
        // And a lossy one is still an error in arithmetic.
        let err = (col("i") + lit(3_000_000_000i64))
            .evaluate(&df1)
            .unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
    }

    #[test]
    fn test_division_is_true_division() {
        let df = numbers();
        // Two integer columns divide as Float64, like pandas.
        let s = (col("i") / col("j")).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["3.5", "null", "-2.25", "null"]);
        // An integer literal does not make it integer division either.
        let ints = DataFrame::new(vec![
            Series::from("a", vec![Some(7i32), None, Some(-9)]),
            Series::from("w", vec![2i64, 2, 2]),
        ])
        .unwrap();
        let s = (col("a") / lit(2)).evaluate(&ints).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["3.5", "null", "-4.5"]);
        let s = (lit(1) / col("a")).evaluate(&ints).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(
            values(&s),
            ["0.14285714285714285", "null", "-0.1111111111111111"]
        );
        // Integer widths may differ for a division.
        let s = (col("a") / col("w")).evaluate(&ints).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["3.5", "null", "-4.5"]);
        let s = (lit(7) / lit(2)).evaluate(&ints).unwrap();
        assert_eq!(s.dtype(), &DataType::Float64);
        assert_eq!(values(&s), ["3.5"; 3]);
        // Rem and the other operators stay integer.
        let s = (col("a") % lit(2)).evaluate(&ints).unwrap();
        assert_eq!(s.dtype(), &DataType::Int32);
        // A zero divisor is inf, -inf or NaN, not an error (pandas).
        let zeros = DataFrame::new(vec![
            Series::from("n", vec![1i64, -1, 0]),
            Series::from("z", vec![0i64, 0, 0]),
            Series::from("f", vec![1.0f64, -2.0, 0.0]),
            Series::from("fz", vec![0.0f64, 0.0, 0.0]),
        ])
        .unwrap();
        assert_eq!(eval(col("n") / col("z"), &zeros), ["inf", "-inf", "NaN"]);
        assert_eq!(eval(col("n") / lit(0), &zeros), ["inf", "-inf", "NaN"]);
        assert_eq!(eval(col("f") / col("fz"), &zeros), ["inf", "-inf", "NaN"]);
        assert_eq!(eval(lit(1.0) / col("fz"), &zeros), ["inf", "inf", "inf"]);
        // Integer modulo by zero is still an error.
        let err = (col("n") % lit(0)).evaluate(&zeros).unwrap_err();
        assert!(matches!(err, RusticFramesError::DivisionByZero));
    }

    #[test]
    fn test_whole_float_literals_are_named_with_a_decimal_point() {
        let df = DataFrame::new(vec![
            Series::from("a", vec![1i64, 2]),
            Series::from("price", vec![10.0f64, 20.0]),
            Series::from("disc", vec![0.5f64, 0.25]),
        ])
        .unwrap();
        let name = |e: Expr| e.evaluate(&df).unwrap().name().to_string();
        assert_eq!(name(col("a") / lit(2.0)), "a / 2.0");
        assert_eq!(name(col("a") / lit(2)), "a / 2");
        assert_eq!(name(col("a").lt(lit(2.0))), "a < 2.0");
        assert_eq!(name(lit(1.0) - lit(0.5)), "1.0 - 0.5");
        assert_eq!(name(lit(1.5) + lit(1.0)), "1.5 + 1.0");
        assert_eq!(name(col("price") / lit(0.05)), "price / 0.05");
        assert_eq!(
            name(col("price") * (lit(1.0) - col("disc"))),
            "price * (1.0 - disc)"
        );
        assert_eq!(operand_name(&lit(-3.0)), "-3.0");
        assert_eq!(operand_name(&lit(f64::NAN)), "NaN");
        assert_eq!(operand_name(&lit(f64::INFINITY)), "inf");
    }

    #[test]
    fn test_float_literal_is_rounded_to_a_float32_column() {
        let df = DataFrame::new(vec![
            Series::from("f", vec![Some(0.1f32), Some(0.5), None]),
            Series::from("h", vec![0.5f32, 1.0, 2.0]),
        ])
        .unwrap();
        // numpy 2: the literal becomes float32, and so does the result.
        let s = (col("h") * lit(0.1)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float32);
        assert_eq!(values(&s), ["0.05", "0.1", "0.2"]);
        let s = (lit(0.1) + col("f")).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float32);
        assert_eq!(values(&s), ["0.2", "0.6", "null"]);
        // 0.1f32 equals the literal 0.1 once that is rounded to f32.
        assert_eq!(eval(col("f").eq(lit(0.1)), &df), ["true", "false", "null"]);
        assert_eq!(eval(col("f").neq(lit(0.1)), &df), ["false", "true", "null"]);
        assert_eq!(eval(col("f").lt(lit(0.1)), &df), ["false", "false", "null"]);
        assert_eq!(
            eval(col("f").gt_eq(lit(0.1)), &df),
            ["true", "true", "null"]
        );
        assert_eq!(eval(lit(0.1).eq(col("f")), &df), ["true", "false", "null"]);
        // Out of f32 range the literal rounds to infinity.
        assert_eq!(eval(col("h").lt(lit(1e300)), &df), ["true"; 3]);
        // An Int64 literal keeps the lossless rule.
        let s = (col("h") + lit(1)).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Float32);
        let err = (col("h") + lit((1i64 << 24) + 1))
            .evaluate(&df)
            .unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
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
        let err = (col("big") % lit(0)).evaluate(&df).unwrap_err();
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
        // Nested arithmetic is wrapped in parentheses.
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
    fn test_signed_zero_is_equal_to_zero() {
        // IEEE and pandas: -0.0 == 0.0, and neither is below the other.
        // ==, !=, <, <=, >, >=
        let zero = [
            "true,true",
            "false,false",
            "false,false",
            "true,true",
            "false,false",
            "true,true",
        ];
        let df = DataFrame::new(vec![
            Series::from("f", vec![-0.0f64, 0.0]),
            Series::from("g", vec![0.0f64, -0.0]),
            Series::from("f32", vec![-0.0f32, 0.0]),
            Series::from("g32", vec![0.0f32, -0.0]),
        ])
        .unwrap();
        // Column against a literal, either sign, either side.
        for (column, literal, flipped) in [
            (col("f"), lit(0.0), lit(0.0)),
            (col("f"), lit(-0.0), lit(-0.0)),
            (col("g"), lit(0.0), lit(-0.0)),
            (col("f32"), lit(0.0), lit(-0.0)),
            (col("g32"), lit(-0.0), lit(0.0)),
        ] {
            assert_eq!(six(column.clone(), literal, &df), zero);
            assert_eq!(six(flipped, column, &df), zero);
        }
        // Column against column.
        assert_eq!(six(col("f"), col("g"), &df), zero);
        assert_eq!(six(col("g"), col("f"), &df), zero);
        assert_eq!(six(col("f32"), col("g32"), &df), zero);
        assert_eq!(six(col("f"), col("f"), &df), zero);
    }

    #[test]
    fn test_signed_zero_leaves_other_values_alone() {
        let nan = f64::NAN;
        let df = DataFrame::new(vec![
            Series::from(
                "f",
                vec![Some(-0.0f64), Some(nan), None, Some(-1.0), Some(1.0)],
            ),
            Series::from(
                "g",
                vec![Some(0.0f64), Some(0.0), Some(0.0), Some(0.0), None],
            ),
        ])
        .unwrap();
        assert_eq!(
            six(col("f"), lit(0.0), &df),
            [
                "true,false,null,false,false",
                "false,true,null,true,true",
                "false,false,null,true,false",
                "true,false,null,true,false",
                "false,false,null,false,true",
                "true,false,null,false,true",
            ]
        );
        assert_eq!(
            six(col("f"), col("g"), &df),
            [
                "true,false,null,false,null",
                "false,true,null,true,null",
                "false,false,null,true,null",
                "true,false,null,true,null",
                "false,false,null,false,null",
                "true,false,null,false,null",
            ]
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

    // ---- logic and membership ----

    const T: Option<bool> = Some(true);
    const F: Option<bool> = Some(false);
    const N: Option<bool> = None;

    // `p` and `q` hold every combination of true, false and null.
    fn logic_frame() -> DataFrame {
        DataFrame::new(vec![
            Series::from("p", vec![T, T, T, F, F, F, N, N, N]),
            Series::from("q", vec![T, F, N, T, F, N, T, F, N]),
            Series::from("i", vec![1i64, 2, 3, 4, 5, 6, 7, 8, 9]),
        ])
        .unwrap()
    }

    fn set_frame() -> DataFrame {
        DataFrame::new(vec![
            Series::from("s", vec![Some("MAIL"), Some("SHIP"), Some("AIR"), None]),
            Series::from("a32", vec![Some(1i32), Some(2), Some(3), None]),
            Series::from("i", vec![1i64, 2, 3, 4]),
            Series::from("x", vec![Some(1.5f64), Some(2.0), Some(3.0), None]),
            Series::from("b", vec![Some(true), Some(false), None, Some(true)]),
            Series::new(
                "d",
                Arc::new(Date32Array::from(vec![
                    Some(days(1994, 1, 1)),
                    Some(days(1995, 1, 1)),
                    None,
                    Some(0),
                ])),
            ),
        ])
        .unwrap()
    }

    #[test]
    fn test_logic_and_membership_methods_build_structural_nodes() {
        assert_eq!(
            col("a").and(col("b")),
            Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(col("a")),
                right: Box::new(col("b")),
            }
        );
        assert_eq!(
            col("a").or(col("b")),
            Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(col("a")),
                right: Box::new(col("b")),
            }
        );
        assert_eq!(col("a").not(), Expr::Not(Box::new(col("a"))));
        assert_eq!(
            col("a").is_in([1, 2]),
            Expr::IsIn {
                expr: Box::new(col("a")),
                values: vec![Literal::Int64(1), Literal::Int64(2)],
            }
        );
        assert_eq!(
            col("a").is_in(["x", "y"]),
            col("a").is_in(vec![String::from("x"), String::from("y")])
        );
        assert_eq!(
            col("a").is_in([1.5, 2.5]),
            Expr::IsIn {
                expr: Box::new(col("a")),
                values: vec![Literal::Float64(1.5), Literal::Float64(2.5)],
            }
        );
        assert_eq!(col("a").is_null(), Expr::IsNull(Box::new(col("a"))));
        assert_eq!(col("a").is_not_null(), Expr::IsNotNull(Box::new(col("a"))));
        assert_eq!(
            col("a").starts_with("PROMO"),
            Expr::StartsWith {
                expr: Box::new(col("a")),
                prefix: "PROMO".to_string(),
            }
        );
        assert_ne!(col("a").is_null(), col("a").is_not_null());
    }

    #[test]
    fn test_logic_operators_equal_the_methods() {
        assert_eq!(col("a") & col("b"), col("a").and(col("b")));
        assert_eq!(col("a") | col("b"), col("a").or(col("b")));
        assert_eq!(!col("a"), col("a").not());
        // `&` binds tighter than `|`, as for booleans.
        assert_eq!(
            col("a") | col("b") & !col("c"),
            col("a").or(col("b").and(col("c").not()))
        );
        assert_eq!(
            col("a").gt(lit(1)) & col("b").lt(lit(2)),
            col("a").gt(lit(1)).and(col("b").lt(lit(2)))
        );
    }

    #[test]
    fn test_between_is_built_from_comparisons() {
        assert_eq!(
            col("x").between(lit(1), lit(5)),
            col("x").clone().gt_eq(lit(1)).and(col("x").lt_eq(lit(5)))
        );
        assert_eq!(
            col("x").between(lit(1), lit(5)),
            Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(col("x").gt_eq(lit(1))),
                right: Box::new(col("x").lt_eq(lit(5))),
            }
        );
    }

    #[test]
    fn test_new_variants_are_named_as_operands() {
        assert_eq!(operand_name(&col("a").not()), "!a");
        assert_eq!(operand_name(&col("a").gt(lit(1)).not()), "!(a > 1)");
        assert_eq!(operand_name(&col("a").is_null()), "a is null");
        assert_eq!(operand_name(&col("a").is_not_null()), "a is not null");
        assert_eq!(operand_name(&col("a").is_in([1, 2])), "a in (1, 2)");
        assert_eq!(operand_name(&col("a").is_in(["x", "y"])), "a in ('x', 'y')");
        assert_eq!(operand_name(&col("a").is_in([1.5])), "a in (1.5)");
        assert_eq!(operand_name(&col("a").is_in(Vec::<i64>::new())), "a in ()");
        assert_eq!(
            operand_name(&(col("a") + lit(1)).is_in([3])),
            "(a + 1) in (3)"
        );
        assert_eq!(
            operand_name(&col("a").starts_with("PROMO")),
            "a starts with 'PROMO'"
        );
        assert_eq!(operand_name(&(col("a") & col("b"))), "(a & b)");
    }

    #[test]
    fn test_kleene_truth_tables() {
        let df = logic_frame();
        assert_eq!(
            eval(col("p").and(col("q")), &df),
            [
                "true", "false", "null", "false", "false", "false", "null", "false", "null"
            ]
        );
        assert_eq!(
            eval(col("p").or(col("q")), &df),
            [
                "true", "true", "true", "true", "false", "null", "true", "null", "null"
            ]
        );
        assert_eq!(
            eval(col("p").not(), &df),
            [
                "false", "false", "false", "true", "true", "true", "null", "null", "null"
            ]
        );
        // The result has the type of a mask.
        let s = col("p").and(col("q")).evaluate(&df).unwrap();
        assert_eq!(s.dtype(), &DataType::Boolean);
    }

    #[test]
    fn test_logic_operators_evaluate_like_the_methods() {
        let df = logic_frame();
        assert_eq!(
            eval(col("p") & col("q"), &df),
            eval(col("p").and(col("q")), &df)
        );
        assert_eq!(
            eval(col("p") | col("q"), &df),
            eval(col("p").or(col("q")), &df)
        );
        assert_eq!(eval(!col("p"), &df), eval(col("p").not(), &df));
        assert_eq!(
            eval(!(col("p") & col("q")) | col("q"), &df),
            [
                "true", "true", "null", "true", "true", "true", "true", "true", "null"
            ]
        );
    }

    #[test]
    fn test_logic_with_literals_and_comparisons() {
        let df = logic_frame();
        assert_eq!(eval(col("p") & lit(true), &df), eval(col("p"), &df));
        assert_eq!(eval(lit(false) & col("p"), &df), ["false"; 9]);
        assert_eq!(eval(col("p") | lit(true), &df), ["true"; 9]);
        assert_eq!(
            eval(col("i").gt(lit(2)) & col("i").lt(lit(5)), &df),
            [
                "false", "false", "true", "true", "false", "false", "false", "false", "false"
            ]
        );
        assert_eq!(
            eval(!col("i").lt(lit(8)), &df),
            [
                "false", "false", "false", "false", "false", "false", "false", "true", "true"
            ]
        );
    }

    #[test]
    fn test_logic_result_names() {
        let df = logic_frame();
        let name = |e: Expr| e.evaluate(&df).unwrap().name().to_string();
        assert_eq!(name(col("p") & col("q")), "p & q");
        assert_eq!(name(col("p") | col("q")), "p | q");
        assert_eq!(name(!col("p")), "!p");
        assert_eq!(name(!col("p").alias("n")), "!n");
        assert_eq!(
            name(col("i").gt(lit(1)) & col("i").lt(lit(5))),
            "(i > 1) & (i < 5)"
        );
        assert_eq!(name(!col("i").gt(lit(1))), "!(i > 1)");
        assert_eq!(name((col("p") | col("q")) & col("p")), "(p | q) & p");
        assert_eq!(name((col("p") & col("q")).alias("both")), "both");
    }

    #[test]
    fn test_logic_needs_boolean_operands() {
        let df = logic_frame();
        for e in [
            col("i").and(col("p")),
            col("p").or(col("i")),
            col("i") & col("i"),
            col("i").not(),
            !col("i"),
            col("p") & lit(1),
            col("p") | lit("x"),
        ] {
            let err = e.evaluate(&df).unwrap_err();
            assert!(matches!(err, RusticFramesError::TypeMismatch(_)), "{err:?}");
        }
        let err = (col("nope") & col("p")).evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
    }

    #[test]
    fn test_between_is_inclusive() {
        let df = DataFrame::new(vec![
            Series::from(
                "x",
                vec![
                    Some(0.04f64),
                    Some(0.05),
                    Some(0.06),
                    Some(0.07),
                    Some(0.08),
                    None,
                ],
            ),
            Series::from(
                "n",
                vec![Some(1i32), Some(2), Some(3), Some(4), Some(5), None],
            ),
        ])
        .unwrap();
        let s = col("x")
            .between(lit(0.05), lit(0.07))
            .evaluate(&df)
            .unwrap();
        assert_eq!(s.name(), "(x >= 0.05) & (x <= 0.07)");
        assert_eq!(
            values(&s),
            ["false", "true", "true", "true", "false", "null"]
        );
        // Literals are coerced per comparison: an Int32 column.
        assert_eq!(
            eval(col("n").between(lit(2), lit(4)), &df),
            ["false", "true", "true", "true", "false", "null"]
        );
        // An empty range matches nothing.
        assert_eq!(
            eval(col("n").between(lit(4), lit(2)), &df),
            ["false", "false", "false", "false", "false", "null"]
        );
    }

    #[test]
    fn test_is_in_with_strings() {
        let df = set_frame();
        let s = col("s").is_in(["MAIL", "SHIP"]).evaluate(&df).unwrap();
        assert_eq!(s.name(), "s in ('MAIL', 'SHIP')");
        assert_eq!(s.dtype(), &DataType::Boolean);
        // A null value is not in a list of literals.
        assert_eq!(values(&s), ["true", "true", "false", "false"]);
        assert_eq!(s.data().null_count(), 0);
        assert_eq!(
            eval(col("s").is_in(vec![String::from("AIR")]), &df),
            ["false", "false", "true", "false"]
        );
    }

    #[test]
    fn test_is_in_with_numbers() {
        let df = set_frame();
        let s = col("a32").is_in([2, 3, 9]).evaluate(&df).unwrap();
        assert_eq!(s.name(), "a32 in (2, 3, 9)");
        assert_eq!(values(&s), ["false", "true", "true", "false"]);
        assert_eq!(s.data().null_count(), 0);
        assert_eq!(
            eval(col("i").is_in([2i64, 4]), &df),
            ["false", "true", "false", "true"]
        );
        // Whole floats match integers by value.
        assert_eq!(
            eval(col("i").is_in([2.0, 4.0]), &df),
            ["false", "true", "false", "true"]
        );
        assert_eq!(
            eval(col("x").is_in([2.0, 3.0]), &df),
            ["false", "true", "true", "false"]
        );
        // An expression can be looked up too.
        let s = (col("i") + lit(1)).is_in([3]).evaluate(&df).unwrap();
        assert_eq!(s.name(), "(i + 1) in (3)");
        assert_eq!(values(&s), ["false", "true", "false", "false"]);
    }

    #[test]
    fn test_is_in_with_mixed_integers_and_floats() {
        let df = set_frame();
        let s = col("x")
            .is_in(vec![Literal::Int64(2), Literal::Float64(1.5)])
            .evaluate(&df)
            .unwrap();
        assert_eq!(s.name(), "x in (2, 1.5)");
        assert_eq!(values(&s), ["true", "true", "false", "false"]);
        assert_eq!(
            eval(
                col("i").is_in(vec![Literal::Float64(2.0), Literal::Int64(4)]),
                &df
            ),
            ["false", "true", "false", "true"]
        );
        // An integer that is not exact as a Float64 is not rounded.
        let err = col("x")
            .is_in(vec![Literal::Int64((1 << 53) + 1), Literal::Float64(1.5)])
            .evaluate(&df)
            .unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
    }

    #[test]
    fn test_is_in_with_booleans_and_dates() {
        let df = set_frame();
        assert_eq!(
            eval(col("b").is_in([true]), &df),
            ["true", "false", "false", "true"]
        );
        let jan94 = Literal::Date32(days(1994, 1, 1));
        let s = col("d")
            .is_in(vec![jan94, Literal::Date32(0)])
            .evaluate(&df)
            .unwrap();
        assert_eq!(s.name(), "d in (1994-01-01, 1970-01-01)");
        assert_eq!(values(&s), ["true", "false", "false", "true"]);
    }

    #[test]
    fn test_is_in_with_an_empty_list() {
        let df = set_frame();
        for e in [col("s"), col("a32"), col("d"), col("x")] {
            let s = e.is_in(Vec::<i64>::new()).evaluate(&df).unwrap();
            assert_eq!(s.dtype(), &DataType::Boolean);
            assert_eq!(s.data().null_count(), 0);
            assert_eq!(values(&s), ["false"; 4]);
        }
        let s = col("s").is_in(Vec::<&str>::new()).evaluate(&df).unwrap();
        assert_eq!(s.name(), "s in ()");
        let err = col("nope")
            .is_in(Vec::<i64>::new())
            .evaluate(&df)
            .unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
    }

    #[test]
    fn test_is_in_type_errors() {
        let df = set_frame();
        let cases = [
            // Values of different kinds.
            col("i").is_in(vec![Literal::Int64(1), Literal::Utf8("a".into())]),
            col("s").is_in(vec![Literal::Utf8("a".into()), Literal::Int64(1)]),
            col("s").is_in(vec![Literal::Utf8("a".into()), Literal::Boolean(true)]),
            col("b").is_in(vec![Literal::Boolean(true), Literal::Float64(1.0)]),
            col("d").is_in(vec![Literal::Date32(0), Literal::Int64(1)]),
            // Values that do not fit the column.
            col("s").is_in([1, 2]),
            col("i").is_in(["a"]),
            col("d").is_in([1]),
            col("i").is_in([true]),
        ];
        for e in cases {
            let err = e.evaluate(&df).unwrap_err();
            assert!(matches!(err, RusticFramesError::TypeMismatch(_)), "{err:?}");
        }
    }

    #[test]
    fn test_is_in_mixed_kinds_error_message() {
        let df = set_frame();
        let int = Literal::Int64(1);
        let float = Literal::Float64(1.0);
        let text = Literal::Utf8("a".into());
        let flag = Literal::Boolean(true);
        let date = Literal::Date32(0);
        let cases = [
            vec![int.clone(), text.clone()],
            vec![float.clone(), flag.clone()],
            vec![int.clone(), float.clone(), date.clone()],
            vec![text.clone(), int.clone()],
            vec![text.clone(), flag.clone()],
            vec![flag.clone(), float.clone()],
            vec![flag.clone(), text.clone()],
            vec![date.clone(), int.clone()],
            vec![date.clone(), text.clone()],
        ];
        for values in cases {
            let err = col("i").is_in(values.clone()).evaluate(&df).unwrap_err();
            assert!(
                matches!(
                    &err,
                    RusticFramesError::TypeMismatch(m)
                        if m == "is_in values must be of one kind (Int64 and Float64 may be mixed)"
                ),
                "{values:?}: {err:?}"
            );
        }
    }

    #[test]
    fn test_is_null_and_is_not_null() {
        let df = set_frame();
        let s = col("a32").is_null().evaluate(&df).unwrap();
        assert_eq!(s.name(), "a32 is null");
        assert_eq!(s.dtype(), &DataType::Boolean);
        assert_eq!(s.data().null_count(), 0);
        assert_eq!(values(&s), ["false", "false", "false", "true"]);
        let s = col("a32").is_not_null().evaluate(&df).unwrap();
        assert_eq!(s.name(), "a32 is not null");
        assert_eq!(values(&s), ["true", "true", "true", "false"]);
        assert_eq!(
            eval(col("s").is_null(), &df),
            ["false", "false", "false", "true"]
        );
        // Nulls produced by an expression count.
        let s = (col("a32") + lit(1)).is_null().evaluate(&df).unwrap();
        assert_eq!(s.name(), "(a32 + 1) is null");
        assert_eq!(values(&s), ["false", "false", "false", "true"]);
        assert_eq!(eval(lit(1).is_null(), &df), ["false"; 4]);
        assert_eq!(eval(lit(1).is_not_null(), &df), ["true"; 4]);
        let err = col("nope").is_null().evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
    }

    #[test]
    fn test_starts_with() {
        let df = DataFrame::new(vec![
            Series::from(
                "t",
                vec![
                    Some("PROMO ANODIZED TIN"),
                    Some("STANDARD PROMO"),
                    Some("promo plated"),
                    None,
                    Some("PROMO"),
                ],
            ),
            Series::from("i", vec![1i64, 2, 3, 4, 5]),
        ])
        .unwrap();
        let s = col("t").starts_with("PROMO").evaluate(&df).unwrap();
        assert_eq!(s.name(), "t starts with 'PROMO'");
        assert_eq!(s.dtype(), &DataType::Boolean);
        assert_eq!(values(&s), ["true", "false", "false", "null", "true"]);
        assert_eq!(
            eval(col("t").starts_with(""), &df),
            ["true", "true", "true", "null", "true"]
        );
        assert_eq!(
            eval(col("t").starts_with("PROMO ANODIZED TIN EXTRA"), &df),
            ["false", "false", "false", "null", "false"]
        );
        assert_eq!(eval(lit("PROMO X").starts_with("PROMO"), &df), ["true"; 5]);
        assert_eq!(
            eval(col("t").starts_with("PROMO") | col("i").gt(lit(3)), &df),
            ["true", "false", "false", "true", "true"]
        );
        let err = col("i").starts_with("1").evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
        let err = col("nope").starts_with("1").evaluate(&df).unwrap_err();
        assert!(matches!(err, RusticFramesError::ColumnNotFound(_)));
    }

    #[test]
    fn test_tpch_style_predicate_end_to_end() {
        let date = |y, m, d| Some(days(y, m, d));
        let df = DataFrame::new(vec![
            Series::new(
                "d",
                Arc::new(Date32Array::from(vec![
                    date(1994, 3, 1),
                    date(1993, 12, 31),
                    date(1995, 1, 1),
                    date(1994, 6, 1),
                    date(1994, 6, 1),
                    date(1994, 6, 1),
                    date(1994, 6, 1),
                    date(1994, 6, 1),
                    date(1994, 6, 1),
                    None,
                    None,
                    date(1994, 6, 1),
                ])),
            ),
            Series::from(
                "disc",
                vec![
                    Some(0.06f64),
                    Some(0.06),
                    Some(0.06),
                    Some(0.04),
                    Some(0.05),
                    Some(0.07),
                    Some(0.08),
                    Some(0.06),
                    Some(0.06),
                    Some(0.06),
                    Some(0.08),
                    None,
                ],
            ),
            Series::from(
                "qty",
                vec![10i32, 10, 10, 10, 10, 10, 10, 24, 23, 10, 10, 10],
            ),
        ])
        .unwrap();
        let predicate = col("d").gt_eq(lit_date(1994, 1, 1))
            & col("d").lt(lit_date(1995, 1, 1))
            & col("disc").between(lit(0.05), lit(0.07))
            & col("qty").lt(lit(24));
        let mask = predicate.evaluate(&df).unwrap();
        assert_eq!(
            mask.name(),
            "(((d >= 1994-01-01) & (d < 1995-01-01)) & ((disc >= 0.05) & (disc <= 0.07))) & (qty < 24)"
        );
        // A null date or discount gives null, unless another term is false.
        assert_eq!(
            values(&mask),
            [
                "true", "false", "false", "false", "true", "true", "false", "false", "true",
                "null", "false", "null"
            ]
        );
        let kept = df.filter_by_mask(&mask).unwrap();
        assert_eq!(kept.shape().0, 4);
    }

    #[test]
    fn test_logic_over_an_empty_frame() {
        let empty = DataFrame::new(vec![
            Series::from("a", Vec::<i32>::new()),
            Series::from("t", Vec::<&str>::new()),
        ])
        .unwrap();
        for e in [
            col("a").gt(lit(1)) & col("a").lt(lit(5)),
            !col("a").gt(lit(1)),
            col("a").is_in([1]),
            col("a").is_in(Vec::<i64>::new()),
            col("a").is_null(),
            col("t").starts_with("x"),
        ] {
            let s = e.evaluate(&empty).unwrap();
            assert_eq!(s.len(), 0);
            assert_eq!(s.dtype(), &DataType::Boolean);
        }
    }

    // Checks `Display` against the exact expected text.
    fn shows(e: Expr, expected: &str) {
        assert_eq!(e.to_string(), expected, "{e:?}");
    }

    #[test]
    fn test_display_columns_and_literals() {
        shows(col("l_shipdate"), "l_shipdate");
        shows(col("col A"), "col A");
        shows(lit(7), "7");
        shows(lit(-3i64), "-3");
        shows(lit(1.5), "1.5");
        shows(lit(-0.25), "-0.25");
        // A whole float keeps its decimal point, so `2.0` and `2` differ.
        shows(lit(2.0), "2.0");
        shows(lit(-0.0), "-0.0");
        shows(lit(f64::NAN), "NaN");
        shows(lit(f64::INFINITY), "inf");
        shows(lit(true), "true");
        shows(lit(false), "false");
        shows(lit_date(1995, 3, 15), "1995-03-15");
        shows(lit_date(1969, 12, 31), "1969-12-31");
    }

    #[test]
    fn test_display_quotes_strings_and_doubles_quotes() {
        shows(lit("BUILDING"), "'BUILDING'");
        shows(lit("O'Brien"), "'O''Brien'");
        shows(lit("''"), "''''''");
        shows(lit(""), "''");
        shows(
            col("c_mktsegment").eq(lit("BUILDING")),
            "c_mktsegment == 'BUILDING'",
        );
    }

    #[test]
    fn test_display_binary_operators() {
        shows(col("a") + col("b"), "a + b");
        shows(col("a") - lit(1), "a - 1");
        shows(col("a") * lit(2.0), "a * 2.0");
        shows(col("a") / col("b"), "a / b");
        shows(col("a") % lit(3), "a % 3");
        shows(col("a").eq(lit(1)), "a == 1");
        shows(col("a").neq(lit(1)), "a != 1");
        shows(col("a").lt(lit(1)), "a < 1");
        shows(col("a").lt_eq(lit(1)), "a <= 1");
        shows(col("a").gt(lit(1)), "a > 1");
        shows(col("a").gt_eq(lit(1)), "a >= 1");
        shows(col("p") & col("q"), "p & q");
        shows(col("p") | col("q"), "p | q");
        shows(
            col("l_shipdate").gt(lit_date(1995, 3, 15)),
            "l_shipdate > 1995-03-15",
        );
    }

    #[test]
    fn test_display_wraps_nested_operands_in_parentheses() {
        // The top level has no parentheses; a binary operand always has them.
        shows(
            col("l_extendedprice") * (lit(1.0) - col("l_discount")),
            "l_extendedprice * (1.0 - l_discount)",
        );
        shows((col("a") + col("b")) * col("c"), "(a + b) * c");
        shows(col("a") + col("b") + col("c"), "(a + b) + c");
        shows(
            (col("a") - col("b")) / (col("c") - col("d")),
            "(a - b) / (c - d)",
        );
        shows(col("x").between(lit(1), lit(5)), "(x >= 1) & (x <= 5)");
        shows(
            col("mode").is_in(["MAIL", "SHIP"]) & col("disc").between(lit(0.05), lit(0.07)),
            "mode in ('MAIL', 'SHIP') & ((disc >= 0.05) & (disc <= 0.07))",
        );
    }

    #[test]
    fn test_display_aliases() {
        // At the top level the aliased expression is not wrapped.
        shows(
            (col("l_extendedprice") * (lit(1.0) - col("l_discount"))).alias("revenue"),
            "l_extendedprice * (1.0 - l_discount) AS revenue",
        );
        shows(col("a").alias("b"), "a AS b");
        shows(lit("x").alias("tag"), "'x' AS tag");
        shows(col("a").alias("x").alias("y"), "a AS x AS y");
        // As an operand it is wrapped.
        shows(col("a").alias("x") + lit(1), "(a AS x) + 1");
        shows(lit(1).alias("one") + col("i"), "(1 AS one) + i");
        shows(
            (col("a") + col("b")).alias("s").gt(lit(0)),
            "(a + b AS s) > 0",
        );
        shows(col("a").alias("x").is_null(), "(a AS x) is null");
        shows(!col("p").alias("q"), "!(p AS q)");
    }

    #[test]
    fn test_display_not() {
        shows(!col("flag"), "!flag");
        shows(!lit(true), "!true");
        shows(!!col("flag"), "!!flag");
        shows(!col("a").gt(lit(1)), "!(a > 1)");
        shows(!(col("p") & col("q")), "!(p & q)");
        // The postfix forms are wrapped too, so `!` never reads as binding
        // only to their operand.
        shows(!col("x").is_null(), "!(x is null)");
        shows(!col("x").is_in([1, 2]), "!(x in (1, 2))");
        shows(!col("t").starts_with("A"), "!(t starts with 'A')");
        // And a negation under a postfix form stays unwrapped.
        shows((!col("flag")).is_null(), "!flag is null");
        shows(!col("p") & col("q"), "!p & q");
    }

    #[test]
    fn test_display_membership_nulls_and_prefixes() {
        shows(col("x").is_in([1, 2]), "x in (1, 2)");
        shows(col("x").is_in([1.0, 2.5]), "x in (1.0, 2.5)");
        shows(
            col("x").is_in(["MAIL", "O'Brien"]),
            "x in ('MAIL', 'O''Brien')",
        );
        shows(col("x").is_in([true]), "x in (true)");
        shows(col("x").is_in(Vec::<i64>::new()), "x in ()");
        shows(
            Expr::IsIn {
                expr: Box::new(col("d")),
                values: vec![Literal::Date32(0), Literal::Date32(1)],
            },
            "d in (1970-01-01, 1970-01-02)",
        );
        shows((col("a") + lit(1)).is_in([2]), "(a + 1) in (2)");
        shows(col("x").is_null(), "x is null");
        shows(col("x").is_not_null(), "x is not null");
        shows((col("a") + col("b")).is_not_null(), "(a + b) is not null");
        shows(
            col("p_type").starts_with("PROMO"),
            "p_type starts with 'PROMO'",
        );
        shows(col("t").starts_with("it's"), "t starts with 'it''s'");
        shows(col("t").starts_with(""), "t starts with ''");
        shows(
            col("x").is_null() | col("y").is_not_null(),
            "x is null | y is not null",
        );
    }

    #[test]
    fn test_display_is_not_the_result_name() {
        // `Display` is a separate printer: result names stay as they were.
        let df = DataFrame::new(vec![
            Series::from("s", vec!["O'Brien", "x"]),
            Series::from("a", vec![1i64, 2]),
        ])
        .unwrap();
        let cases = [
            (
                col("s").eq(lit("O'Brien")),
                "s == O'Brien",
                "s == 'O''Brien'",
            ),
            (col("a").alias("x") + lit(1), "x + 1", "(a AS x) + 1"),
            (col("a").alias("x"), "x", "a AS x"),
            (col("s").is_in(["x"]), "s in ('x')", "s in ('x')"),
            (lit("x"), "literal", "'x'"),
        ];
        for (e, name, text) in cases {
            assert_eq!(e.evaluate(&df).unwrap().name(), name);
            assert_eq!(e.to_string(), text);
        }
    }
}
