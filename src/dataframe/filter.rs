//! Boolean-mask filtering for `DataFrame`.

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

        // Arrow's filter kernel keeps the rows whose mask value is true (a
        // null counts as false); the predicate is prepared once and applied
        // to every column, in parallel with the `rayon` feature.
        let predicate = arrow::compute::FilterBuilder::new(mask_array)
            .optimize()
            .build();
        let apply = |s: &Series| -> Result<Series, RusticFramesError> {
            Ok(s.with_data(predicate.filter(s.data().as_ref())?))
        };
        #[cfg(feature = "rayon")]
        let columns: Vec<Series> =
            if self.columns().len() > 1 && mask_array.len() >= crate::utils::PAR_MIN_LEN {
                use rayon::prelude::*;
                self.columns()
                    .par_iter()
                    .map(apply)
                    .collect::<Result<_, _>>()?
            } else {
                self.columns().iter().map(apply).collect::<Result<_, _>>()?
            };
        #[cfg(not(feature = "rayon"))]
        let columns: Vec<Series> = self.columns().iter().map(apply).collect::<Result<_, _>>()?;
        DataFrame::new(columns)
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

    // A frame long enough for the parallel paths (70 001 rows, not a
    // multiple of 64) with one column of each kind, nulls, NaN and a date
    // format.
    fn long_frame() -> DataFrame {
        let n = 70_001usize;
        DataFrame::new(vec![
            Series::from("i", (0..n as i64).collect::<Vec<_>>()),
            Series::from(
                "s",
                (0..n)
                    .map(|i| (i % 11 != 0).then(|| ["MAIL", "SHIP", "", "AIR REG"][i % 4]))
                    .collect::<Vec<_>>(),
            ),
            Series::from(
                "f",
                (0..n)
                    .map(|i| match i % 13 {
                        0 => None,
                        1 => Some(f64::NAN),
                        _ => Some(i as f64 / 3.0),
                    })
                    .collect::<Vec<_>>(),
            ),
            Series::from_date32("d", (0..n as i32).map(|i| 9_000 + i % 4_000).collect())
                .with_date_format("%d/%m/%Y"),
            Series::from(
                "b",
                (0..n)
                    .map(|i| (i % 7 != 0).then_some(i % 3 == 0))
                    .collect::<Vec<_>>(),
            ),
        ])
        .unwrap()
    }

    // Masks with nulls, all true, all false and all null, on the long
    // frame and on a slice of it starting mid-word: the kept rows equal the
    // rows of the input where the mask is true, and every column keeps its
    // dtype and date format.
    #[test]
    fn filter_long_and_sliced_frames_by_mask() {
        let full = long_frame();
        let n = full.shape().0;
        let sliced = DataFrame::new(
            full.columns()
                .iter()
                .map(|c| c.with_data(c.data().slice(5, n - 1_000)))
                .collect(),
        )
        .unwrap();
        for df in [&full, &sliced] {
            let len = df.shape().0;
            let all_rows = rows(df);
            let masks: [Vec<Option<bool>>; 4] = [
                (0..len)
                    .map(|i| (i % 5 != 0).then_some(i % 3 != 1))
                    .collect(),
                vec![Some(true); len],
                vec![Some(false); len],
                vec![None; len],
            ];
            for mask in masks {
                let out = df.filter_by_mask(&Series::from("m", mask.clone())).unwrap();
                let want: Vec<Vec<String>> = (0..len)
                    .filter(|&i| mask[i] == Some(true))
                    .map(|i| all_rows[i].clone())
                    .collect();
                assert_eq!(rows(&out), want);
                for name in df.column_names() {
                    let (a, b) = (out.select(name).unwrap(), df.select(name).unwrap());
                    assert_eq!(a.dtype(), b.dtype(), "{name}");
                    assert_eq!(a.is_date(), b.is_date(), "{name}");
                }
            }
        }
    }

    // Row selection by index (sorts, joins and shuffles use it) on the long
    // frame: any order, repeats, and the date format kept.
    #[test]
    fn take_long_frame_by_indices() {
        let df = long_frame();
        let n = df.shape().0;
        let all_rows = rows(&df);
        let indices: Vec<usize> = (0..n)
            .map(|i| (i * 7_919 + 13) % n)
            .chain([0, 0, n - 1])
            .collect();
        let out = df.take_indices(&indices).unwrap();
        let want: Vec<Vec<String>> = indices.iter().map(|&i| all_rows[i].clone()).collect();
        assert_eq!(rows(&out), want);
        assert_eq!(out.column_names(), df.column_names());
        assert!(out.select("d").unwrap().is_date());
    }
}
