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
//! [`Series`] method, so the same rules apply: two different numeric types
//! are converted to their common type as in pandas (see
//! [`crate::series::arithmetic`]), nulls propagate, overflow is
//! [`RusticFramesError::ArithmeticOverflow`], a zero divisor in `%` is
//! [`RusticFramesError::DivisionByZero`] and `%` is integer-only. The result
//! has the operands' type, narrow or unsigned ones included: `UInt8` columns
//! add up to a `UInt8` one, and a sum above 255 or a negative difference is an
//! overflow error, where pandas and numpy wrap.
//!
//! `/` is pandas' true division instead: two integer operands (of any
//! widths) are both converted to `Float64`, two operands with a float are
//! divided in their common type, and a zero divisor gives `inf`, `-inf` or
//! `NaN` rather than an error.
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
//! literal; the alias only changes the name. Only a bare or aliased literal is
//! "weak" (adapts to the column type): a constant sub-expression such as
//! `lit(1.0) - lit(0.5)` is evaluated as a full `Float64` column and so
//! promotes, and `col("f32") * (lit(1.0) - lit(0.5))` is `Float64` (pandas
//! would keep `float32`), as `col("i32") + (lit(1) + lit(2))` is `Int64`
//! (pandas keeps `int32`).
//!
//! Other differences from pandas that remain: `Float32` column `+ lit(16777217)` is a
//! [`RusticFramesError::TypeMismatch`] (numpy 2 rounds the literal), and a
//! `Float32` column compared with that literal runs in `Float64`, so
//! `16777216f32 != 16777217` where numpy says equal; an `Int64` literal that
//! does not fit the column's type is compared in `Float64` (approximate above
//! 2^53); and signed `%` `UInt64` is an error (pandas returns `float64`).
//!
//! # Comparisons
//!
//! [`Expr::eq`], [`Expr::neq`], [`Expr::lt`], [`Expr::lt_eq`],
//! [`Expr::gt`] and [`Expr::gt_eq`] give a boolean mask, null where either
//! side is null, named like arithmetic (`col("a").gt(lit(1))` is `"a > 1"`).
//! Column against column needs the same type or two numeric ones, which
//! compare as in pandas (integers by exact value, see
//! [`crate::series::comparison`]); anything else is a
//! [`RusticFramesError::TypeMismatch`], and so is a literal of another kind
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
use crate::dtype::common_numeric_type;
use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Float64Array, Int64Array, PrimitiveArray,
    Scalar, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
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

// `left op right` for two columns of the same type, or of two numeric types.
fn compare_columns(
    op: BinaryOp,
    left: &Series,
    right: &Series,
) -> Result<BooleanArray, RusticFramesError> {
    if left.dtype() != right.dtype() && common_numeric_type(left.dtype(), right.dtype()).is_none() {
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
// widths) are divided as `Float64`, two other operands of different numeric
// types in their common type (a float one), and a zero divisor gives inf or
// NaN instead of an error. Other operands follow `Series::divide`.
fn true_divide(left: &Series, right: &Series) -> Result<Series, RusticFramesError> {
    let common = if left.dtype().is_integer() && right.dtype().is_integer() {
        Some(DataType::Float64)
    } else {
        common_numeric_type(left.dtype(), right.dtype())
    };
    let (left, right) = match common {
        Some(common) => (left.cast_to(&common)?, right.cast_to(&common)?),
        None => (left.clone(), right.clone()),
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
    Ok(crate::dtype::with_primitive_type!(
        one.data_type(),
        number,
        |T| {
            let value = one.as_primitive::<T>().value(0);
            Arc::new(PrimitiveArray::<T>::from_value(value, len)) as ArrayRef
        },
        {
            let indices = arrow::array::UInt32Array::from(vec![0u32; len]);
            arrow::compute::take(one, &indices, None)?
        }
    ))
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
        col(self)
    }
}

impl SelectItem for String {
    fn into_expr(self) -> Expr {
        col(&self)
    }
}

impl SelectItem for &String {
    fn into_expr(self) -> Expr {
        col(self)
    }
}

#[cfg(test)]
mod tests;
