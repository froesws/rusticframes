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

        self.take_indices(&indices)
    }
}

#[cfg(test)]
mod tests;
