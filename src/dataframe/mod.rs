//! DataFrame — the primary tabular data structure.
//!
//! A `DataFrame` is an ordered collection of named [`Series`] (columns),
//! all of equal length. It supports column management, row access,
//! filtering, sorting, grouping, and aggregation. Use [`DataFrame::new`] to
//! construct one, or [`crate::read_csv`] / [`crate::read_parquet`] to load
//! from files.

use crate::{RusticFramesError, Series};
use std::fmt;

pub mod concat;
pub mod expr_ops;
pub mod filter;
pub mod groupby;
pub mod join;
pub(crate) mod keys;
pub mod shuffle;
pub mod sort;

#[cfg(test)]
mod unit_test;

#[cfg(test)]
mod groupby_tests;

#[cfg(test)]
mod agg_tests;

#[cfg(test)]
mod zero_row_tests;

#[cfg(test)]
mod join_tests;

#[cfg(test)]
mod sort_tests;

/// A tabular collection of named, equal-length columns ([`Series`]).
///
/// Use [`DataFrame::new`] to construct one from `Vec<Series>`.
/// Supports column management, row access, filtering, sorting, and grouping.
///
/// # Examples
///
/// ```
/// use rusticframes::{DataFrame, Series};
///
/// let a = Series::from("a", vec![1i32, 2, 3]);
/// let b = Series::from("b", vec!["x", "y", "z"]);
/// let df = DataFrame::new(vec![a, b]).unwrap();
/// assert_eq!(df.shape(), (3, 2));
/// ```
#[derive(Debug, Clone)]
pub struct DataFrame {
    columns: Vec<Series>,
}

impl PartialEq for DataFrame {
    fn eq(&self, other: &Self) -> bool {
        self.columns == other.columns
    }
}

impl DataFrame {
    /// Creates a new `DataFrame` from a vector of `Series`.
    ///
    /// All `Series` must have the same length. Column names must be unique.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3]);
    /// let b = Series::from("b", vec![4.0, 5.0, 6.0]);
    /// let df = DataFrame::new(vec![a, b]).unwrap();
    /// assert_eq!(df.shape(), (3, 2));
    /// ```
    pub fn new(columns: Vec<Series>) -> Result<Self, RusticFramesError> {
        if columns.is_empty() {
            return Ok(DataFrame { columns });
        }

        let first_len = columns[0].len();
        if !columns.iter().all(|s| s.len() == first_len) {
            return Err(RusticFramesError::MismatchedColumnLengths);
        }
        let mut names = std::collections::HashSet::with_capacity(columns.len());
        for s in &columns {
            if !names.insert(s.name()) {
                return Err(RusticFramesError::DuplicateColumnName(s.name().to_string()));
            }
        }

        Ok(DataFrame { columns })
    }

    /// Gathers the rows at `idx` from every column. Null index slots give
    /// null values; out-of-bounds indices are an error.
    pub(crate) fn take(
        &self,
        idx: &arrow::array::UInt32Array,
    ) -> Result<DataFrame, RusticFramesError> {
        let arrays: Vec<&dyn arrow::array::Array> =
            self.columns.iter().map(|s| s.data().as_ref()).collect();
        let taken = crate::utils::take_all(&arrays, idx)?;
        let columns = self
            .columns
            .iter()
            .zip(taken)
            .map(|(series, built)| series.with_data(built))
            .collect();
        DataFrame::new(columns)
    }

    /// [`DataFrame::take`] of plain row indices (each below `u32::MAX`).
    pub(crate) fn take_indices(&self, indices: &[usize]) -> Result<DataFrame, RusticFramesError> {
        self.take(&crate::utils::indices_to_u32(indices)?)
    }

    /// Returns the shape as `(rows, columns)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// assert_eq!(df.shape(), (3, 1));
    /// ```
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        if self.columns.is_empty() {
            (0, 0)
        } else {
            (self.columns[0].len(), self.columns.len())
        }
    }

    /// The first `n` rows (all of them when `n >= len`), like pandas `head`.
    ///
    /// Columns keep their names, dtypes and date formats; the arrays are
    /// sliced, not copied.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 2, 3])]).unwrap();
    /// assert_eq!(df.head(2).shape(), (2, 1));
    /// assert_eq!(df.head(10).shape(), (3, 1));
    /// assert_eq!(df.head(0).column_names(), ["x"]);
    /// ```
    #[must_use]
    pub fn head(&self, n: usize) -> DataFrame {
        let n = n.min(self.shape().0);
        let columns = self
            .columns
            .iter()
            .map(|s| s.with_data(s.data().slice(0, n)))
            .collect();
        // Same columns, all cut to the same length: still a valid frame.
        DataFrame { columns }
    }

    /// Returns a vector of all column names in order.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("x", vec![1i32]);
    /// let b = Series::from("y", vec![2i32]);
    /// let df = DataFrame::new(vec![a, b]).unwrap();
    /// assert_eq!(df.column_names(), vec!["x", "y"]);
    /// ```
    pub fn column_names(&self) -> Vec<&str> {
        self.columns.iter().map(|s| s.name()).collect()
    }

    /// Returns `true` if a column with the given name exists.
    ///
    /// Prefer this over `column_names().contains(...)` to avoid
    /// allocating a Vec on every check.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("x", vec![1i32]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// assert!(df.has_column("x"));
    /// assert!(!df.has_column("y"));
    /// ```
    #[inline]
    pub fn has_column(&self, name: &str) -> bool {
        self.columns.iter().any(|s| s.name() == name)
    }

    /// Selects a column by name. Returns [`RusticFramesError::ColumnNotFound`] if missing.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let col = df.select("a").unwrap();
    /// assert_eq!(col.len(), 3);
    /// ```
    pub fn select(&self, name: &str) -> Result<&Series, RusticFramesError> {
        self.columns
            .iter()
            .find(|s| s.name() == name)
            .ok_or_else(|| RusticFramesError::ColumnNotFound(name.to_string()))
    }

    /// Returns a reference to all columns in order.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// assert_eq!(df.columns().len(), 1);
    /// ```
    #[inline]
    pub fn columns(&self) -> &[Series] {
        &self.columns
    }

    /// Returns a single row as `Vec<String>`. Index out of range returns an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![10i32]);
    /// let b = Series::from("b", vec!["hello"]);
    /// let df = DataFrame::new(vec![a, b]).unwrap();
    /// let row = df.row(0).unwrap();
    /// assert_eq!(row, vec!["10", "hello"]);
    /// ```
    pub fn row(&self, index: usize) -> Result<Vec<String>, RusticFramesError> {
        if index >= self.shape().0 {
            return Err(RusticFramesError::IndexOutOfBounds(index));
        }

        let ncols = self.columns.len();
        let mut row = Vec::with_capacity(ncols);
        for series in &self.columns {
            row.push(series.value_to_string(index));
        }
        Ok(row)
    }

    /// Returns multiple rows by index. Fails if any index is out of range.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let rows = df.rows(&[0, 2]).unwrap();
    /// assert_eq!(rows.len(), 2);
    /// ```
    pub fn rows(&self, indices: &[usize]) -> Result<Vec<Vec<String>>, RusticFramesError> {
        let (n_rows, _) = self.shape();
        for &idx in indices {
            if idx >= n_rows {
                return Err(RusticFramesError::IndexOutOfBounds(idx));
            }
        }

        // Format column by column so each Series dispatches its dtype once.
        let col_strings: Vec<Vec<String>> = self
            .columns
            .iter()
            .map(|series| series.format_values(indices))
            .collect();
        let mut rows = Vec::with_capacity(indices.len());
        let ncols = self.columns.len();
        for r in 0..indices.len() {
            let mut row = Vec::with_capacity(ncols);
            for col in &col_strings {
                row.push(col[r].clone());
            }
            rows.push(row);
        }
        Ok(rows)
    }

    /// Adds a new column. Must have the same row count and a unique name.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let b = Series::from("b", vec![3.0, 4.0]);
    /// let df2 = df.add_column(b).unwrap();
    /// assert_eq!(df2.shape(), (2, 2));
    /// ```
    pub fn add_column(&self, series: Series) -> Result<DataFrame, RusticFramesError> {
        if series.len() != self.shape().0 {
            return Err(RusticFramesError::MismatchedColumnLengths);
        }

        if self.has_column(series.name()) {
            return Err(RusticFramesError::DuplicateColumnName(
                series.name().to_string(),
            ));
        }

        // The invariants (equal lengths, unique names) were validated above,
        // so the DataFrame can be constructed without re-validating.
        let mut new_columns = Vec::with_capacity(self.columns.len() + 1);
        new_columns.extend(self.columns.iter().cloned());
        new_columns.push(series);
        Ok(DataFrame {
            columns: new_columns,
        })
    }

    /// Removes a column by name. Returns error if the column does not exist.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32]);
    /// let b = Series::from("b", vec![2i32]);
    /// let df = DataFrame::new(vec![a, b]).unwrap();
    /// let df2 = df.remove_column("a").unwrap();
    /// assert_eq!(df2.shape(), (1, 1));
    /// ```
    pub fn remove_column(&self, name: &str) -> Result<DataFrame, RusticFramesError> {
        let new_columns: Vec<Series> = self
            .columns
            .iter()
            .filter(|s| s.name() != name)
            .cloned()
            .collect();

        if new_columns.len() == self.columns.len() {
            return Err(RusticFramesError::ColumnNotFound(name.to_string()));
        }

        Ok(DataFrame {
            columns: new_columns,
        })
    }

    /// Renames a column. Fails if `old_name` is missing or `new_name` is taken.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("old", vec![1i32]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let df2 = df.rename_column("old", "new").unwrap();
    /// assert_eq!(df2.column_names(), vec!["new"]);
    /// ```
    pub fn rename_column(
        &self,
        old_name: &str,
        new_name: &str,
    ) -> Result<DataFrame, RusticFramesError> {
        if !self.has_column(old_name) {
            return Err(RusticFramesError::ColumnNotFound(old_name.to_string()));
        }

        if self.has_column(new_name) && old_name != new_name {
            return Err(RusticFramesError::DuplicateColumnName(new_name.to_string()));
        }

        let new_columns: Vec<Series> = self
            .columns
            .iter()
            .map(|s| {
                if s.name() == old_name {
                    s.derived(new_name, s.data().clone())
                } else {
                    s.clone()
                }
            })
            .collect();

        // Length and uniqueness were validated above.
        Ok(DataFrame {
            columns: new_columns,
        })
    }
}

// Writes a horizontal table border such as `┌──┬──┐`, with a junction
// between columns so it lines up with the `│` separators of the rows.
fn write_border(
    f: &mut fmt::Formatter<'_>,
    col_widths: &[usize],
    left: &str,
    mid: &str,
    right: &str,
) -> fmt::Result {
    write!(f, "{left}")?;
    for (i, width) in col_widths.iter().enumerate() {
        if i > 0 {
            write!(f, "{mid}")?;
        }
        write!(f, "─{:─<width$}─", "")?;
    }
    writeln!(f, "{right}")
}

impl fmt::Display for DataFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const HEAD: usize = 5;
        const TAIL: usize = 5;
        let (n_rows, n_cols) = self.shape();

        if n_cols == 0 {
            return write!(f, "DataFrame (0 columns, 0 rows)");
        }

        let rows_to_display: Vec<usize> = if n_rows > HEAD + TAIL {
            (0..HEAD).chain(n_rows - TAIL..n_rows).collect()
        } else {
            (0..n_rows).collect()
        };

        // Format each displayed cell once; the strings are reused for both
        // the column-width pass and the rendering pass.
        let cells: Vec<Vec<String>> = self
            .columns
            .iter()
            .map(|series| series.format_values(&rows_to_display))
            .collect();

        let mut col_widths: Vec<usize> = self
            .columns
            .iter()
            .map(|s| s.name().chars().count())
            .collect();
        for (i, col_cells) in cells.iter().enumerate() {
            if let Some(max) = col_cells.iter().map(|c| c.chars().count()).max() {
                col_widths[i] = col_widths[i].max(max);
            }
        }

        write_border(f, &col_widths, "┌", "┬", "┐")?;

        write!(f, "│")?;
        for (i, series) in self.columns.iter().enumerate() {
            write!(f, " {:^width$} │", series.name(), width = col_widths[i])?;
        }
        writeln!(f)?;

        write_border(f, &col_widths, "├", "┼", "┤")?;

        let write_row = |f: &mut fmt::Formatter<'_>, row_idx: usize| -> fmt::Result {
            write!(f, "│")?;
            for (j, col_cells) in cells.iter().enumerate() {
                write!(
                    f,
                    " {:<width$} │",
                    col_cells[row_idx],
                    width = col_widths[j]
                )?;
            }
            writeln!(f)
        };

        if n_rows > HEAD + TAIL {
            for i in 0..HEAD {
                write_row(f, i)?;
            }
            write!(f, "│")?;
            for width in &col_widths {
                write!(f, " {:^width$} │", "...", width = *width)?;
            }
            writeln!(f)?;
            for i in HEAD..HEAD + TAIL {
                write_row(f, i)?;
            }
        } else {
            for i in 0..n_rows {
                write_row(f, i)?;
            }
        }

        write_border(f, &col_widths, "└", "┴", "┘")?;

        write!(f, "Shape: ({}, {})", n_rows, n_cols)?;

        Ok(())
    }
}
