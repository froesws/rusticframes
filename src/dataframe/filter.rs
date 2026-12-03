//! Boolean-mask filtering for `DataFrame`.

use crate::utils::{indices_to_u32, take_rows};
use crate::{DataFrame, Expr, RusticFramesError, Series};
use arrow::array::Array;

impl DataFrame {
    /// Filters rows using a boolean mask `Series`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3, 4]);
    /// let mask = Series::from("mask", vec![true, false, true, false]);
    /// let df = DataFrame::new(vec![a]).unwrap();
    /// let filtered = df.filter_by_mask(&mask).unwrap();
    /// assert_eq!(filtered.shape(), (2, 1));
    /// ```
    pub fn filter_by_mask(&self, mask: &Series) -> Result<DataFrame, RusticFramesError> {
        if mask.len() != self.shape().0 {
            return Err(RusticFramesError::MismatchedColumnLengths);
        }

        let mask_array = mask
            .data()
            .as_any()
            .downcast_ref::<arrow::array::BooleanArray>()
            .ok_or_else(|| {
                RusticFramesError::TypeMismatch("Filter mask must be boolean".to_string())
            })?;

        let mut indices: Vec<usize> = Vec::with_capacity(mask_array.len());
        indices.extend(
            (0..mask_array.len()).filter(|&i| mask_array.is_valid(i) && mask_array.value(i)),
        );

        let index_array = indices_to_u32(&indices)?;
        let mut filtered_columns = Vec::with_capacity(self.columns.len());
        for series in &self.columns {
            let built = take_rows(series.data().as_ref(), &index_array)?;
            filtered_columns.push(series.with_data(built));
        }

        DataFrame::new(filtered_columns)
    }

    /// Keeps the rows for which `predicate` is true.
    ///
    /// The predicate is evaluated against `self` and must give a boolean
    /// column, otherwise `TypeMismatch`. Rows where it is false or null are
    /// dropped, as in pandas. Columns keep their order, names and dtypes.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("qty", vec![10i32, 30, 50]),
    ///     Series::from("mode", vec!["MAIL", "AIR", "SHIP"]),
    /// ])
    /// .unwrap();
    /// let out = df.filter(col("qty").lt(lit(40)) & col("mode").neq(lit("AIR"))).unwrap();
    /// assert_eq!(out.shape(), (1, 2));
    /// assert_eq!(out.row(0).unwrap(), vec!["10", "MAIL"]);
    /// ```
    pub fn filter(&self, predicate: Expr) -> Result<DataFrame, RusticFramesError> {
        let mask = predicate.evaluate(self)?;
        if mask.dtype() != &arrow::datatypes::DataType::Boolean {
            return Err(RusticFramesError::TypeMismatch(format!(
                "Filter predicate must be boolean, got {}",
                mask.dtype()
            )));
        }
        self.filter_by_mask(&mask)
    }
}

#[cfg(test)]
mod tests {
    use crate::{DataFrame, RusticFramesError, Series, col, lit};

    fn rows(df: &DataFrame) -> Vec<Vec<String>> {
        (0..df.shape().0).map(|i| df.row(i).unwrap()).collect()
    }

    fn sample() -> DataFrame {
        DataFrame::new(vec![
            Series::from("a", vec![1i32, 2, 3, 4]),
            Series::from("b", vec![10.0, 20.0, 30.0, 40.0]),
        ])
        .unwrap()
    }

    #[test]
    fn filter_simple_comparison() {
        let out = sample().filter(col("a").gt(lit(2))).unwrap();
        assert_eq!(out.column_names(), vec!["a", "b"]);
        assert_eq!(out.select("a").unwrap(), &Series::from("a", vec![3i32, 4]));
        assert_eq!(
            out.select("b").unwrap(),
            &Series::from("b", vec![30.0, 40.0])
        );
    }

    #[test]
    fn filter_compound_and_or() {
        let df = sample();
        let and = df
            .filter(col("a").gt(lit(1)) & col("b").lt(lit(40.0)))
            .unwrap();
        assert_eq!(and.select("a").unwrap(), &Series::from("a", vec![2i32, 3]));
        let or = df
            .filter(col("a").eq(lit(1)) | col("b").gt_eq(lit(40.0)))
            .unwrap();
        assert_eq!(or.select("a").unwrap(), &Series::from("a", vec![1i32, 4]));
    }

    #[test]
    fn filter_drops_null_rows() {
        let df = DataFrame::new(vec![
            Series::from("x", vec![Some(1i32), None, Some(3), None]),
            Series::from("id", vec![0i32, 1, 2, 3]),
        ])
        .unwrap();
        // null > 0 is null, which is dropped; so is its negation.
        let out = df.filter(col("x").gt(lit(0))).unwrap();
        assert_eq!(
            out.select("id").unwrap(),
            &Series::from("id", vec![0i32, 2])
        );
        let neg = df.filter(!col("x").gt(lit(0))).unwrap();
        assert_eq!(neg.shape().0, 0);
        let nulls = df.filter(col("x").is_null()).unwrap();
        assert_eq!(
            nulls.select("id").unwrap(),
            &Series::from("id", vec![1i32, 3])
        );
    }

    #[test]
    fn filter_nan_follows_pandas() {
        let df = DataFrame::new(vec![
            Series::from("x", vec![0.5, f64::NAN, 2.0]),
            Series::from("id", vec![0i32, 1, 2]),
        ])
        .unwrap();
        // NaN > 1.0 is false: the NaN row is dropped.
        let gt = df.filter(col("x").gt(lit(1.0))).unwrap();
        assert_eq!(gt.select("id").unwrap(), &Series::from("id", vec![2i32]));
        // NaN != 1.0 is true: the NaN row is kept.
        let neq = df.filter(col("x").neq(lit(1.0))).unwrap();
        assert_eq!(
            neq.select("id").unwrap(),
            &Series::from("id", vec![0i32, 1, 2])
        );
    }

    #[test]
    fn filter_non_boolean_predicate_is_type_mismatch() {
        let err = sample().filter(col("a") + lit(1)).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)), "{err:?}");
        let err = sample().filter(col("b")).unwrap_err();
        assert!(matches!(err, RusticFramesError::TypeMismatch(_)), "{err:?}");
    }

    #[test]
    fn filter_unknown_column_is_column_not_found() {
        let err = sample().filter(col("nope").gt(lit(1))).unwrap_err();
        assert!(
            matches!(err, RusticFramesError::ColumnNotFound(_)),
            "{err:?}"
        );
    }

    #[test]
    fn filter_literal_predicates() {
        let df = sample();
        assert_eq!(df.filter(lit(true)).unwrap(), df);
        let none = df.filter(lit(false)).unwrap();
        assert_eq!(none.shape(), (0, 2));
        assert_eq!(none.column_names(), vec!["a", "b"]);
    }

    #[test]
    fn filter_empty_frame_keeps_schema() {
        let df = DataFrame::new(vec![
            Series::from("a", Vec::<i32>::new()),
            Series::from("s", Vec::<&str>::new()),
        ])
        .unwrap();
        let out = df.filter(col("a").gt(lit(0))).unwrap();
        assert_eq!(out.shape(), (0, 2));
        assert_eq!(out.column_names(), vec!["a", "s"]);
        assert_eq!(
            out.select("a").unwrap().dtype(),
            df.select("a").unwrap().dtype()
        );
        assert_eq!(
            out.select("s").unwrap().dtype(),
            df.select("s").unwrap().dtype()
        );
    }

    #[test]
    fn filter_carries_all_columns_along() {
        let df = DataFrame::new(vec![
            Series::from("k", vec![1i32, 2, 3]),
            Series::from("s", vec!["x", "y", "z"]),
            Series::from_date32("d", vec![100, 200, 300]),
            Series::from("f", vec![1.5, 2.5, 3.5]),
            Series::from("flag", vec![true, false, true]),
        ])
        .unwrap();
        let out = df.filter(col("k").neq(lit(2))).unwrap();
        assert_eq!(out.column_names(), vec!["k", "s", "d", "f", "flag"]);
        for name in out.column_names() {
            assert_eq!(
                out.select(name).unwrap().dtype(),
                df.select(name).unwrap().dtype(),
                "{name}"
            );
        }
        assert_eq!(
            rows(&out),
            vec![rows(&df)[0].clone(), rows(&df)[2].clone(),]
        );
        assert_eq!(
            out.select("d").unwrap().is_date(),
            df.select("d").unwrap().is_date()
        );
    }
}
