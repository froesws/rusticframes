//! Vertical concatenation of DataFrames: [`DataFrame::concat`].
//!
//! Columns are matched by name and the result keeps the column order of the
//! first frame. Unlike `pandas.concat`, nothing is filled in or converted:
//! every frame must have the same set of column names and the same data
//! type for each of them.

use crate::DataFrame;
use crate::error::RusticFramesError;
use arrow::array::Array;

impl DataFrame {
    /// Stacks `frames` vertically, rows of the first frame first.
    ///
    /// Returns [`RusticFramesError::SchemaMismatch`] if the frames do not
    /// all have the same column names, and
    /// [`RusticFramesError::TypeMismatch`] if a column's data type differs
    /// between frames. An empty slice gives an empty `DataFrame`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = DataFrame::new(vec![Series::from("x", vec![1i32, 2])]).unwrap();
    /// let b = DataFrame::new(vec![Series::from("x", vec![3i32])]).unwrap();
    /// let all = DataFrame::concat(&[a, b]).unwrap();
    /// assert_eq!(all.shape(), (3, 1));
    /// ```
    pub fn concat(frames: &[DataFrame]) -> Result<DataFrame, RusticFramesError> {
        let Some(first) = frames.first() else {
            return DataFrame::new(Vec::new());
        };
        let names = first.column_names();
        // Check every frame before copying anything.
        for (i, frame) in frames.iter().enumerate().skip(1) {
            if frame.shape().1 != names.len() || !names.iter().all(|n| frame.has_column(n)) {
                return Err(RusticFramesError::SchemaMismatch(format!(
                    "frame {i} has columns {:?}, expected {:?}",
                    frame.column_names(),
                    names
                )));
            }
            for base in first.columns() {
                let other = frame.column(base.name())?;
                if other.dtype() != base.dtype() {
                    return Err(RusticFramesError::TypeMismatch(format!(
                        "column '{}' is {:?} in frame {i} but {:?} in frame 0",
                        base.name(),
                        other.dtype(),
                        base.dtype()
                    )));
                }
            }
        }
        let columns = first
            .columns()
            .iter()
            .map(|base| {
                let parts = frames
                    .iter()
                    .map(|f| f.column(base.name()).map(|s| s.data().as_ref()))
                    .collect::<Result<Vec<&dyn Array>, _>>()?;
                // `derived` keeps the first frame's name and date format.
                Ok(base.derived(base.name(), arrow::compute::concat(&parts)?))
            })
            .collect::<Result<Vec<_>, RusticFramesError>>()?;
        DataFrame::new(columns)
    }
}

#[cfg(test)]
mod tests;
