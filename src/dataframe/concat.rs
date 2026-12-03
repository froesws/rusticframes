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
                let other = frame.select(base.name())?;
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
                    .map(|f| f.select(base.name()).map(|s| s.data().as_ref()))
                    .collect::<Result<Vec<&dyn Array>, _>>()?;
                // `derived` keeps the first frame's name and date format.
                Ok(base.derived(base.name(), arrow::compute::concat(&parts)?))
            })
            .collect::<Result<Vec<_>, RusticFramesError>>()?;
        DataFrame::new(columns)
    }
}

#[cfg(test)]
mod tests {
    use crate::{DataFrame, RusticFramesError, Series};

    fn values(df: &DataFrame, col: &str) -> Vec<String> {
        let s = df.select(col).unwrap();
        (0..s.len()).map(|i| s.value_at(i).unwrap()).collect()
    }

    fn frame(ids: Vec<i64>, names: Vec<Option<&'static str>>) -> DataFrame {
        DataFrame::new(vec![Series::from("id", ids), Series::from("name", names)]).unwrap()
    }

    #[test]
    fn test_rows_are_stacked_in_order() {
        let a = frame(vec![1, 2], vec![Some("a"), Some("b")]);
        let b = frame(vec![3], vec![Some("c")]);
        let c = frame(vec![4, 5], vec![Some("d"), Some("e")]);
        let all = DataFrame::concat(&[a, b, c]).unwrap();
        assert_eq!(all.shape(), (5, 2));
        assert_eq!(values(&all, "id"), ["1", "2", "3", "4", "5"]);
        assert_eq!(values(&all, "name"), ["a", "b", "c", "d", "e"]);
    }

    #[test]
    fn test_columns_are_matched_by_name() {
        let a = frame(vec![1], vec![Some("a")]);
        let b = DataFrame::new(vec![
            Series::from("name", vec!["b"]),
            Series::from("id", vec![2i64]),
        ])
        .unwrap();
        let all = DataFrame::concat(&[a, b]).unwrap();
        assert_eq!(all.column_names(), vec!["id", "name"]);
        assert_eq!(values(&all, "id"), ["1", "2"]);
        assert_eq!(values(&all, "name"), ["a", "b"]);
    }

    #[test]
    fn test_different_column_sets_are_rejected() {
        let a = frame(vec![1], vec![Some("a")]);
        let missing = DataFrame::new(vec![Series::from("id", vec![2i64])]).unwrap();
        let extra = DataFrame::new(vec![
            Series::from("id", vec![2i64]),
            Series::from("name", vec!["b"]),
            Series::from("other", vec![0i32]),
        ])
        .unwrap();
        for bad in [missing, extra] {
            let err = DataFrame::concat(&[a.clone(), bad]).unwrap_err();
            assert!(
                matches!(err, RusticFramesError::SchemaMismatch(_)),
                "{err:?}"
            );
        }
    }

    #[test]
    fn test_different_column_types_are_rejected() {
        let a = frame(vec![1], vec![Some("a")]);
        let b = DataFrame::new(vec![
            Series::from("id", vec![2i32]),
            Series::from("name", vec!["b"]),
        ])
        .unwrap();
        let err = DataFrame::concat(&[a, b]).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)), "{err:?}");
    }

    #[test]
    fn test_nulls_and_empty_frames() {
        let a = frame(vec![1], vec![None]);
        let empty = frame(vec![], vec![]);
        let b = frame(vec![2], vec![Some("b")]);
        let all = DataFrame::concat(&[empty.clone(), a, empty, b]).unwrap();
        assert_eq!(values(&all, "id"), ["1", "2"]);
        assert_eq!(values(&all, "name"), ["null", "b"]);
    }

    #[test]
    fn test_no_frames_and_one_frame() {
        assert_eq!(DataFrame::concat(&[]).unwrap().shape(), (0, 0));
        let a = frame(vec![1, 2], vec![Some("a"), None]);
        let same = DataFrame::concat(std::slice::from_ref(&a)).unwrap();
        assert_eq!(same.column_names(), a.column_names());
        assert_eq!(values(&same, "id"), values(&a, "id"));
        assert_eq!(values(&same, "name"), values(&a, "name"));
    }

    #[test]
    fn test_dates_keep_the_first_frames_format() {
        let a = DataFrame::new(vec![
            Series::from_date32("d", vec![19701]).with_date_format("DD/MM/YYYY"),
        ])
        .unwrap();
        let b = DataFrame::new(vec![Series::from_date32("d", vec![19702])]).unwrap();
        let all = DataFrame::concat(&[a, b]).unwrap();
        assert_eq!(values(&all, "d"), ["10/12/2023", "11/12/2023"]);
    }
}
