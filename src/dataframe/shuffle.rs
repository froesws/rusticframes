//! Random row permutation for `DataFrame`.
//!
//! Implements Fisher-Yates shuffle to randomly reorder rows
//! while preserving row cohesion — every value in a row stays
//! with its original row-mates.

use crate::{DataFrame, RusticFramesError};
use rand::RngExt;

impl DataFrame {
    /// Randomly shuffles all rows using the Fisher-Yates algorithm.
    ///
    /// Row cohesion is preserved — values within a row stay together,
    /// only the order of rows changes. The shuffle is in-place in
    /// terms of a new [`DataFrame`] being returned; the original is
    /// not mutated.
    ///
    /// Uses [`rand::rng`] (the thread-local generator) as the randomness source.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("x", vec![1i32, 2, 3]);
    /// let b = Series::from("y", vec!["a", "b", "c"]);
    /// let df = DataFrame::new(vec![a, b]).unwrap();
    /// let shuffled = df.shuffle().unwrap();
    /// assert_eq!(shuffled.shape(), (3, 2));
    /// ```
    pub fn shuffle(&self) -> Result<DataFrame, RusticFramesError> {
        let (n_rows, _) = self.shape();
        if n_rows <= 1 {
            return Ok(self.clone());
        }

        let mut indices: Vec<usize> = (0..n_rows).collect();
        let mut rng = rand::rng();
        let len = indices.len();
        for i in (1..len).rev() {
            let j = rng.random_range(0..=i);
            indices.swap(i, j);
        }

        let index_array = crate::utils::indices_to_u32(&indices)?;
        let mut shuffled_columns = Vec::with_capacity(self.columns.len());
        for series in &self.columns {
            let built = crate::utils::take_rows(series.data().as_ref(), &index_array)?;
            shuffled_columns.push(series.with_data(built));
        }

        DataFrame::new(shuffled_columns)
    }
}

#[cfg(test)]
mod tests {
    use crate::{DataFrame, Series};

    #[test]
    fn test_shuffle_preserves_shape() {
        let a = Series::from("x", vec![1i32, 2, 3, 4, 5]);
        let b = Series::from("y", vec!["a", "b", "c", "d", "e"]);
        let df = DataFrame::new(vec![a, b]).unwrap();
        let shuffled = df.shuffle().unwrap();
        assert_eq!(df.shape(), shuffled.shape());
        assert_eq!(df.column_names(), shuffled.column_names());
    }

    #[test]
    fn test_shuffle_preserves_row_cohesion() {
        let a = Series::from("id", vec![1i32, 2, 3, 4, 5]);
        let b = Series::from("label", vec!["a", "b", "c", "d", "e"]);
        let df = DataFrame::new(vec![a, b]).unwrap();

        let original_rows: Vec<Vec<String>> =
            (0..df.shape().0).map(|i| df.row(i).unwrap()).collect();

        let shuffled = df.shuffle().unwrap();
        for i in 0..shuffled.shape().0 {
            let row = shuffled.row(i).unwrap();
            assert!(
                original_rows.contains(&row),
                "Row not found in original: {:?}",
                row
            );
        }
    }

    #[test]
    fn test_shuffle_single_row() {
        let a = Series::from("x", vec![42i32]);
        let df = DataFrame::new(vec![a]).unwrap();
        let shuffled = df.shuffle().unwrap();
        assert_eq!(shuffled.shape(), (1, 1));
        assert_eq!(shuffled.row(0).unwrap()[0], "42");
    }

    #[test]
    fn test_shuffle_empty_dataframe() {
        let df = DataFrame::new(vec![]).unwrap();
        let shuffled = df.shuffle().unwrap();
        assert_eq!(shuffled.shape(), (0, 0));
    }

    #[test]
    fn test_shuffle_zero_rows() {
        let a: Series = Series::from("x", Vec::<i32>::new());
        let df = DataFrame::new(vec![a]).unwrap();
        let shuffled = df.shuffle().unwrap();
        assert_eq!(shuffled.shape(), (0, 1));
    }

    #[test]
    fn test_shuffle_single_column() {
        let a = Series::from("x", vec![1i32, 2, 3, 4, 5, 6, 7, 8]);
        let df = DataFrame::new(vec![a]).unwrap();
        let shuffled = df.shuffle().unwrap();
        assert_eq!(shuffled.shape(), df.shape());
        let mut orig: Vec<String> = (0..df.shape().0)
            .map(|i| df.row(i).unwrap()[0].clone())
            .collect();
        let mut shuf: Vec<String> = (0..shuffled.shape().0)
            .map(|i| shuffled.row(i).unwrap()[0].clone())
            .collect();
        orig.sort();
        shuf.sort();
        assert_eq!(orig, shuf);
    }

    #[test]
    fn test_shuffle_with_bool_column() {
        let a = Series::from("num", vec![1i32, 2, 3]);
        let b = Series::from("flag", vec![true, false, true]);
        let df = DataFrame::new(vec![a, b]).unwrap();
        let shuffled = df.shuffle().unwrap();
        assert_eq!(shuffled.shape(), (3, 2));

        let orig_rows: Vec<Vec<String>> = (0..df.shape().0).map(|i| df.row(i).unwrap()).collect();
        for i in 0..shuffled.shape().0 {
            assert!(orig_rows.contains(&shuffled.row(i).unwrap()));
        }
    }
}
