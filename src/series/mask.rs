//! Combinators for boolean masks.
//!
//! Masks produced by comparisons can be combined with [`Series::and`],
//! [`Series::or`] and [`Series::not`] to build a single filter, instead of
//! applying one `filter_by_mask` per condition. Nulls follow three-valued
//! (Kleene) logic, as in SQL, Arrow and pandas' nullable `boolean` dtype:
//! `false AND null = false`, `true OR null = true`, otherwise a null operand
//! gives null. [`crate::DataFrame::filter_by_mask`] drops rows whose mask
//! is null.

use crate::error::RusticFramesError;
use crate::series::Series;

impl Series {
    /// Element-wise logical AND of two boolean masks of the same length.
    ///
    /// Returns [`RusticFramesError::TypeMismatch`] if either operand is not
    /// boolean, and [`RusticFramesError::MismatchedColumnLengths`] if the
    /// lengths differ.
    pub fn and(&self, other: &Series) -> Result<Series, RusticFramesError> {
        todo!("M0: mask combinators ({} & {})", self.name(), other.name())
    }

    /// Element-wise logical OR of two boolean masks of the same length.
    ///
    /// Same errors as [`Series::and`].
    pub fn or(&self, other: &Series) -> Result<Series, RusticFramesError> {
        todo!("M0: mask combinators ({} | {})", self.name(), other.name())
    }

    /// Element-wise logical NOT of a boolean mask; nulls stay null.
    ///
    /// Returns [`RusticFramesError::TypeMismatch`] if the series is not
    /// boolean.
    pub fn not(&self) -> Result<Series, RusticFramesError> {
        todo!("M0: mask combinators (!{})", self.name())
    }
}

#[cfg(test)]
mod tests {
    use crate::{DataFrame, RusticFramesError, Series};

    const T: Option<bool> = Some(true);
    const F: Option<bool> = Some(false);
    const N: Option<bool> = None;

    fn mask(name: &str, values: &[Option<bool>]) -> Series {
        Series::from(name, values.to_vec())
    }

    fn values(s: &Series) -> Vec<String> {
        (0..s.len()).map(|i| s.value_at(i).unwrap()).collect()
    }

    // Every combination of {true, false, null} on the left and right.
    fn truth_table_operands() -> (Series, Series) {
        (
            mask("a", &[T, T, T, F, F, F, N, N, N]),
            mask("b", &[T, F, N, T, F, N, T, F, N]),
        )
    }

    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_and_follows_kleene_logic() {
        let (a, b) = truth_table_operands();
        assert_eq!(
            values(&a.and(&b).unwrap()),
            [
                "true", "false", "null", "false", "false", "false", "null", "false", "null"
            ]
        );
    }

    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_or_follows_kleene_logic() {
        let (a, b) = truth_table_operands();
        assert_eq!(
            values(&a.or(&b).unwrap()),
            [
                "true", "true", "true", "true", "false", "null", "true", "null", "null"
            ]
        );
    }

    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_not_keeps_nulls() {
        let a = mask("a", &[T, F, N]);
        assert_eq!(values(&a.not().unwrap()), ["false", "true", "null"]);
    }

    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_result_names_describe_the_expression() {
        let (a, b) = (mask("a", &[T]), mask("b", &[F]));
        assert_eq!(a.and(&b).unwrap().name(), "a & b");
        assert_eq!(a.or(&b).unwrap().name(), "a | b");
        assert_eq!(a.not().unwrap().name(), "!a");
    }

    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_non_boolean_operands_are_rejected() {
        let a = mask("a", &[T, F]);
        let ints = Series::from("i", vec![1i32, 0]);
        assert!(matches!(
            a.and(&ints),
            Err(RusticFramesError::TypeMismatch(_))
        ));
        assert!(matches!(
            ints.or(&a),
            Err(RusticFramesError::TypeMismatch(_))
        ));
        assert!(matches!(
            ints.not(),
            Err(RusticFramesError::TypeMismatch(_))
        ));
    }

    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_length_mismatch_is_rejected() {
        let (a, b) = (mask("a", &[T, F]), mask("b", &[T]));
        assert!(matches!(
            a.and(&b),
            Err(RusticFramesError::MismatchedColumnLengths)
        ));
        assert!(matches!(
            a.or(&b),
            Err(RusticFramesError::MismatchedColumnLengths)
        ));
    }

    // The point of the combinators: one filter for a compound condition,
    // equal to chaining one filter per condition. Null mask rows are dropped.
    #[test]
    #[ignore = "M0: mask combinators not implemented yet"]
    fn test_combined_mask_filters_like_chained_filters() {
        let x = Series::from("x", vec![Some(1i32), Some(5), Some(8), None, Some(12)]);
        let df = DataFrame::new(vec![x]).unwrap();
        let x = df.select("x").unwrap();

        let gt = x.greater_than(crate::Numeric::int32(2)).unwrap();
        let lt = x.less_than(crate::Numeric::int32(10)).unwrap();
        let combined = df.filter_by_mask(&gt.and(&lt).unwrap()).unwrap();
        let chained = df
            .filter_by_mask(&gt)
            .unwrap()
            .filter_by_mask(
                &df.filter_by_mask(&gt)
                    .unwrap()
                    .select("x")
                    .unwrap()
                    .less_than(crate::Numeric::int32(10))
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(values(combined.select("x").unwrap()), ["5", "8"]);
        assert_eq!(
            values(combined.select("x").unwrap()),
            values(chained.select("x").unwrap())
        );

        let outside = df
            .filter_by_mask(&gt.and(&lt).unwrap().not().unwrap())
            .unwrap();
        assert_eq!(values(outside.select("x").unwrap()), ["1", "12"]);
    }
}
