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

use crate::calendar::{days_from_civil, days_in_month};
use crate::series::comparison::cmp_op;
use crate::{DataFrame, RusticFramesError, Series};
use std::ops::{Add, BitAnd, BitOr, Div, Mul, Not, Rem, Sub};
use std::sync::Arc;

mod display;
mod eval;
#[cfg(test)]
use arrow::array::Date32Array;
use display::named;
#[cfg(test)]
use display::operand_name;
pub(crate) use eval::literal_of;
use eval::{
    evaluate_binary, evaluate_is_in, evaluate_not, evaluate_null, evaluate_starts_with, repeat,
};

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
        cmp_op(self).is_some()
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

    // The node `self op other`.
    fn binary(self, op: BinaryOp, other: Expr) -> Expr {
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
        self.binary(BinaryOp::Eq, other)
    }

    /// `self != other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn neq(self, other: Expr) -> Expr {
        self.binary(BinaryOp::NotEq, other)
    }

    /// `self < other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn lt(self, other: Expr) -> Expr {
        self.binary(BinaryOp::Lt, other)
    }

    /// `self <= other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn lt_eq(self, other: Expr) -> Expr {
        self.binary(BinaryOp::LtEq, other)
    }

    /// `self > other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn gt(self, other: Expr) -> Expr {
        self.binary(BinaryOp::Gt, other)
    }

    /// `self >= other`, as a boolean mask (null where either side is null).
    #[must_use]
    pub fn gt_eq(self, other: Expr) -> Expr {
        self.binary(BinaryOp::GtEq, other)
    }

    /// Logical AND with another boolean expression, with null (Kleene)
    /// logic: `false & null` is `false`, `true & null` is null. The same as
    /// the `&` operator.
    #[must_use]
    pub fn and(self, other: Expr) -> Expr {
        self.binary(BinaryOp::And, other)
    }

    /// Logical OR with another boolean expression, with null (Kleene)
    /// logic: `true | null` is `true`, `false | null` is null. The same as
    /// the `|` operator.
    #[must_use]
    pub fn or(self, other: Expr) -> Expr {
        self.binary(BinaryOp::Or, other)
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
    /// The expression under any aliases: `col("a")` for
    /// `col("a").alias("b")`, and itself for one that is not an alias.
    pub(crate) fn unaliased(&self) -> &Expr {
        let mut e = self;
        while let Expr::Alias { expr, .. } = e {
            e = expr;
        }
        e
    }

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
                self.binary(BinaryOp::$op, rhs)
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
