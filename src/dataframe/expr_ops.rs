//! Expression-driven column operations: [`DataFrame::with_columns`] and
//! [`DataFrame::select_exprs`].

use crate::{DataFrame, Expr, RusticFramesError};

impl DataFrame {
    /// Adds or replaces columns computed from expressions.
    ///
    /// Every expression is evaluated against the original frame, never
    /// against columns added by the same call. A result whose name already
    /// exists replaces that column in place (as pandas `assign`); any other
    /// is appended, in the order given. Two expressions producing the same
    /// name are a `DuplicateColumnName` error. An empty list returns a copy
    /// of the frame.
    pub fn with_columns<I: IntoIterator<Item = Expr>>(
        &self,
        exprs: I,
    ) -> Result<DataFrame, RusticFramesError> {
        let _ = exprs;
        todo!("M1: with_columns")
    }

    /// Builds a new frame holding exactly the evaluated expressions, in
    /// order, each named after its result.
    ///
    /// Duplicate output names are a `DuplicateColumnName` error; a bare
    /// literal is repeated to the frame's row count. An empty list gives
    /// what `DataFrame::new(vec![])` gives: a frame of shape `(0, 0)`.
    pub fn select_exprs<I: IntoIterator<Item = Expr>>(
        &self,
        exprs: I,
    ) -> Result<DataFrame, RusticFramesError> {
        let _ = exprs;
        todo!("M1: select_exprs")
    }
}

#[cfg(test)]
mod tests {
    use crate::{DataFrame, RusticFramesError, Series, col, lit};

    fn sample() -> DataFrame {
        DataFrame::new(vec![
            Series::from("a", vec![1i32, 2, 3]),
            Series::from("b", vec![10.0, 20.0, 30.0]),
            Series::from("s", vec!["x", "y", "z"]),
        ])
        .unwrap()
    }

    fn empty() -> DataFrame {
        DataFrame::new(vec![
            Series::from("a", Vec::<i32>::new()),
            Series::from("s", Vec::<&str>::new()),
        ])
        .unwrap()
    }

    fn values(df: &DataFrame, name: &str) -> Vec<String> {
        let s = df.select(name).unwrap();
        (0..s.len()).map(|i| s.value_at(i).unwrap()).collect()
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_appends_arithmetic_column() {
        let out = sample()
            .with_columns([(col("a") * lit(2)).alias("a2")])
            .unwrap();
        assert_eq!(out.column_names(), vec!["a", "b", "s", "a2"]);
        assert_eq!(values(&out, "a2"), vec!["2", "4", "6"]);
        assert_eq!(out.select("a").unwrap(), sample().select("a").unwrap());
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_replaces_in_place_keeping_position() {
        let out = sample()
            .with_columns([(col("b") + lit(1.0)).alias("b")])
            .unwrap();
        assert_eq!(out.column_names(), vec!["a", "b", "s"]);
        assert_eq!(values(&out, "b"), vec!["11", "21", "31"]);
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_evaluates_against_the_original_frame() {
        let out = sample()
            .with_columns([
                (col("a") * lit(2)).alias("a"),
                (col("a") + lit(1)).alias("b"),
            ])
            .unwrap();
        assert_eq!(out.column_names(), vec!["a", "b", "s"]);
        assert_eq!(values(&out, "a"), vec!["2", "4", "6"]);
        // "b" is built from the old "a" (1, 2, 3), not from the doubled one.
        assert_eq!(values(&out, "b"), vec!["2", "3", "4"]);
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_appends_in_the_order_given() {
        let out = sample()
            .with_columns([lit(1).alias("z"), lit(2).alias("y")])
            .unwrap();
        assert_eq!(out.column_names(), vec!["a", "b", "s", "z", "y"]);
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_names_by_alias_or_by_default() {
        let out = sample()
            .with_columns([col("a") * lit(2), col("b").gt(lit(15.0)).alias("big")])
            .unwrap();
        assert_eq!(out.column_names(), vec!["a", "b", "s", "a * 2", "big"]);
        assert_eq!(values(&out, "big"), vec!["false", "true", "true"]);
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_duplicate_output_names_are_an_error() {
        let err = sample()
            .with_columns([lit(1).alias("n"), lit(2).alias("n")])
            .unwrap_err();
        assert!(
            matches!(&err, RusticFramesError::DuplicateColumnName(n) if n == "n"),
            "{err:?}"
        );
        // Two replacements of the same existing column collide too.
        let err = sample()
            .with_columns([lit(1).alias("a"), lit(2).alias("a")])
            .unwrap_err();
        assert!(
            matches!(err, RusticFramesError::DuplicateColumnName(_)),
            "{err:?}"
        );
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_unknown_column_is_column_not_found() {
        let err = sample().with_columns([col("nope") + lit(1)]).unwrap_err();
        assert!(
            matches!(err, RusticFramesError::ColumnNotFound(_)),
            "{err:?}"
        );
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_on_empty_frame_has_zero_rows() {
        let out = empty()
            .with_columns([(col("a") + lit(1)).alias("b"), lit(5).alias("c")])
            .unwrap();
        assert_eq!(out.shape(), (0, 4));
        assert_eq!(out.column_names(), vec!["a", "s", "b", "c"]);
    }

    #[test]
    #[ignore = "M1: with_columns not implemented yet"]
    fn with_columns_empty_list_returns_a_copy() {
        let df = sample();
        assert_eq!(df.with_columns(Vec::new()).unwrap(), df);
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_keeps_order_and_subset() {
        let out = sample()
            .select_exprs([col("s"), (col("a") * lit(10)).alias("a10"), col("a")])
            .unwrap();
        assert_eq!(out.column_names(), vec!["s", "a10", "a"]);
        assert_eq!(out.shape(), (3, 3));
        assert_eq!(values(&out, "a10"), vec!["10", "20", "30"]);
        assert_eq!(out.select("s").unwrap(), sample().select("s").unwrap());
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_names_by_alias_or_by_default() {
        let out = sample()
            .select_exprs([col("a") + lit(1), col("b").alias("beta")])
            .unwrap();
        assert_eq!(out.column_names(), vec!["a + 1", "beta"]);
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_broadcasts_a_literal() {
        let out = sample()
            .select_exprs([col("a"), lit(7).alias("seven"), lit("k").alias("tag")])
            .unwrap();
        assert_eq!(out.shape(), (3, 3));
        assert_eq!(values(&out, "seven"), vec!["7", "7", "7"]);
        assert_eq!(values(&out, "tag"), vec!["k", "k", "k"]);
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_duplicate_output_names_are_an_error() {
        let err = sample().select_exprs([col("a"), col("a")]).unwrap_err();
        assert!(
            matches!(&err, RusticFramesError::DuplicateColumnName(n) if n == "a"),
            "{err:?}"
        );
        let err = sample()
            .select_exprs([col("a"), col("b").alias("a")])
            .unwrap_err();
        assert!(
            matches!(err, RusticFramesError::DuplicateColumnName(_)),
            "{err:?}"
        );
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_unknown_column_is_column_not_found() {
        let err = sample().select_exprs([col("nope")]).unwrap_err();
        assert!(
            matches!(err, RusticFramesError::ColumnNotFound(_)),
            "{err:?}"
        );
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_on_empty_frame_has_zero_rows() {
        let out = empty()
            .select_exprs([col("s"), lit(1).alias("one")])
            .unwrap();
        assert_eq!(out.shape(), (0, 2));
        assert_eq!(out.column_names(), vec!["s", "one"]);
    }

    #[test]
    #[ignore = "M1: select_exprs not implemented yet"]
    fn select_exprs_empty_list_matches_dataframe_new_of_nothing() {
        // `DataFrame::new(vec![])` is the (0, 0) frame; so is an empty
        // selection, whatever the row count of the source.
        let expected = DataFrame::new(vec![]).unwrap();
        assert_eq!(expected.shape(), (0, 0));
        let out = sample().select_exprs(Vec::new()).unwrap();
        assert_eq!(out, expected);
        assert_eq!(out.shape(), (0, 0));
    }
}
