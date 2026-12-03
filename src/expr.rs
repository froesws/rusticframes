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
//! `"literal"`, and [`Expr::alias`] sets any name.

use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{ArrayRef, BooleanArray, Date32Array, Float64Array, Int64Array, StringArray};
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

/// An expression over the columns of a DataFrame.
///
/// Build one with [`col`], [`lit`] and [`lit_date`], then run it with
/// [`Expr::evaluate`].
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
    pub fn evaluate(&self, df: &DataFrame) -> Result<Series, RusticFramesError> {
        match self {
            Expr::Column(name) => Ok(df.select(name)?.clone()),
            Expr::Literal(value) => Ok(Series::new("literal", repeat(value, df.shape().0))),
            Expr::Alias { expr, name } => {
                let s = expr.evaluate(df)?;
                // `derived` keeps the series' other metadata (date format).
                Ok(s.derived(name.as_ref(), s.data().clone()))
            }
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
}
