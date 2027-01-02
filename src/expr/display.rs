//! Text forms of an expression: its `Display` (as `explain` prints it) and
//! the result names of evaluated expressions.

use super::{BinaryOp, Expr, Literal};
use crate::Series;
use crate::calendar::civil_from_days;
use std::fmt;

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

// The result name of `left op right`, e.g. `price * (1.0 - disc)`.
pub(super) fn binary_name(op: BinaryOp, left: &Expr, right: &Expr) -> String {
    format!(
        "{} {} {}",
        operand_name(left),
        op.symbol(),
        operand_name(right)
    )
}

// An operand as written in a result name: a literal by value, nested
// arithmetic in parentheses, anything else by its result name.
pub(super) fn operand_name(expr: &Expr) -> String {
    match expr {
        Expr::Literal(value) => literal_display(value),
        Expr::Column(name) => name.to_string(),
        Expr::Alias { name, .. } => name.to_string(),
        Expr::Binary { op, left, right } => format!("({})", binary_name(*op, left, right)),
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
pub(super) fn named(expr: &Expr, series: Series) -> Series {
    series.derived(operand_name(expr), series.data().clone())
}

pub(super) fn literal_display(value: &Literal) -> String {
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
