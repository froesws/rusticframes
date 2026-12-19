//! Expression-driven column operations: [`DataFrame::with_columns`] and
//! [`DataFrame::select`].

use crate::{DataFrame, Expr, RusticFramesError, SelectItem, Series};
use std::collections::HashSet;

impl DataFrame {
    /// Adds or replaces columns computed from expressions.
    ///
    /// Every expression is evaluated against the original frame, never
    /// against columns added by the same call. A result whose name already
    /// exists replaces that column in place (as pandas `assign`); any other
    /// is appended, in the order given. Two expressions producing the same
    /// name are a `DuplicateColumnName` error. An empty list returns a copy
    /// of the frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 2]),
    ///     Series::from("b", vec![10i32, 20]),
    /// ])
    /// .unwrap();
    /// // Both expressions see the original "a".
    /// let out = df
    ///     .with_columns([(col("a") * lit(2)).alias("a"), (col("a") + lit(1)).alias("c")])
    ///     .unwrap();
    /// assert_eq!(out.column_names(), vec!["a", "b", "c"]);
    /// assert_eq!(out.row(0).unwrap(), vec!["2", "10", "2"]);
    /// ```
    pub fn with_columns<I: IntoIterator<Item = Expr>>(
        &self,
        exprs: I,
    ) -> Result<DataFrame, RusticFramesError> {
        let mut new_columns = Vec::new();
        let mut seen = HashSet::new();
        for expr in exprs {
            let series = expr.evaluate(self)?;
            if !seen.insert(series.name().to_string()) {
                return Err(RusticFramesError::DuplicateColumnName(
                    series.name().to_string(),
                ));
            }
            new_columns.push(series);
        }

        let mut columns: Vec<Series> = self.columns.clone();
        for series in new_columns {
            match columns.iter().position(|c| c.name() == series.name()) {
                Some(i) => columns[i] = series,
                None => columns.push(series),
            }
        }
        DataFrame::new(columns)
    }

    /// Builds a new frame holding exactly the evaluated expressions, in
    /// order, each named after its result. An item may also be a column name
    /// (see [`SelectItem`]).
    ///
    /// Duplicate output names are a `DuplicateColumnName` error; a bare
    /// literal is repeated to the frame's row count. An empty list gives
    /// what `DataFrame::new(vec![])` gives: a frame of shape `(0, 0)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("price", vec![100.0, 200.0]),
    ///     Series::from("disc", vec![0.1, 0.25]),
    /// ])
    /// .unwrap();
    /// let out = df
    ///     .select([
    ///         (col("price") * (lit(1.0) - col("disc"))).alias("revenue"),
    ///         lit("x").alias("tag"),
    ///     ])
    ///     .unwrap();
    /// assert_eq!(out.column_names(), vec!["revenue", "tag"]);
    /// assert_eq!(out.row(1).unwrap(), vec!["150", "x"]);
    ///
    /// // Names alone select those columns, in the order given.
    /// let out = df.select(["disc", "price"]).unwrap();
    /// assert_eq!(out.column_names(), vec!["disc", "price"]);
    /// ```
    pub fn select<I>(&self, exprs: I) -> Result<DataFrame, RusticFramesError>
    where
        I: IntoIterator,
        I::Item: SelectItem,
    {
        let columns = exprs
            .into_iter()
            .map(|item| item.into_expr().evaluate(self))
            .collect::<Result<Vec<_>, _>>()?;
        DataFrame::new(columns)
    }
}

#[cfg(test)]
mod tests;
