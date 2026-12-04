//! Set membership: [`Series::is_in`].
//!
//! Follows pandas' `isin`: the result is a boolean mask without nulls; a
//! null in the series matches only if `values` also holds a null, and NaN
//! matches NaN. Values are compared like join keys: numbers of any integer
//! or float width by exact value, while strings, booleans and each temporal
//! type only match their own kind.

use crate::error::RusticFramesError;
use crate::series::Series;
use crate::utils::{KeyColumn, KeyDomain, NumKey, key_domain};
use ahash::AHashSet;
use arrow::array::{Array, BooleanArray};
use std::sync::Arc;

impl Series {
    /// Whether each element is one of `values`, as a boolean mask.
    ///
    /// Returns [`RusticFramesError::TypeMismatch`] when `values` cannot be
    /// compared with this series (e.g. strings against numbers, or `Date32`
    /// against `Timestamp`).
    pub fn is_in(&self, values: &Series) -> Result<Series, RusticFramesError> {
        let domain = key_domain(self.dtype());
        if domain == KeyDomain::Unsupported || domain != key_domain(values.dtype()) {
            return Err(RusticFramesError::TypeMismatch(format!(
                "is_in cannot look up {:?} values in {:?} '{}'",
                values.dtype(),
                self.dtype(),
                self.name()
            )));
        }
        // A null element matches only if `values` holds a null (pandas isin).
        let null_matches = values.data().null_count() > 0;
        let hits: Vec<bool> = match (
            KeyColumn::from_series(self)?,
            KeyColumn::from_series(values)?,
        ) {
            (KeyColumn::Str(own), KeyColumn::Str(wanted)) => {
                let wanted: AHashSet<&str> = wanted.iter().flatten().collect();
                own.iter()
                    .map(|v| v.map_or(null_matches, |v| wanted.contains(v)))
                    .collect()
            }
            // Exact join keys: numbers compare by value across widths, NaN
            // matches NaN and -0.0 matches 0.0.
            (KeyColumn::Num(own), KeyColumn::Num(wanted)) => {
                let wanted: AHashSet<NumKey> = wanted.into_iter().flatten().collect();
                own.into_iter()
                    .map(|k| k.map_or(null_matches, |k| wanted.contains(&k)))
                    .collect()
            }
            _ => unreachable!("the key domains were checked to be equal"),
        };
        Ok(Series::new(self.name(), Arc::new(BooleanArray::from(hits))))
    }
}

#[cfg(test)]
mod tests {
    use crate::{DataFrame, RusticFramesError, Series};
    use arrow::array::Array;

    fn values(s: &Series) -> Vec<String> {
        (0..s.len()).map(|i| s.value_at(i).unwrap()).collect()
    }

    #[test]
    fn test_integers() {
        let s = Series::from("x", vec![1i32, 2, 3, 4]);
        let r = s.is_in(&Series::from("v", vec![4i32, 2])).unwrap();
        assert_eq!(values(&r), ["false", "true", "false", "true"]);
    }

    #[test]
    fn test_strings() {
        let s = Series::from("mode", vec![Some("MAIL"), Some("SHIP"), Some("AIR"), None]);
        let r = s.is_in(&Series::from("v", vec!["MAIL", "SHIP"])).unwrap();
        assert_eq!(values(&r), ["true", "true", "false", "false"]);
    }

    #[test]
    fn test_result_is_a_named_mask_without_nulls() {
        let s = Series::from("x", vec![Some(1i64), None, Some(3)]);
        let r = s.is_in(&Series::from("v", vec![3i64])).unwrap();
        assert_eq!(r.name(), "x");
        assert_eq!(r.dtype(), &arrow::datatypes::DataType::Boolean);
        assert_eq!(r.len(), 3);
        assert_eq!(r.data().null_count(), 0);
    }

    #[test]
    fn test_null_matches_only_a_null_value() {
        let s = Series::from("x", vec![Some(1i32), None]);
        let without = s.is_in(&Series::from("v", vec![1i32])).unwrap();
        assert_eq!(values(&without), ["true", "false"]);
        let with = s.is_in(&Series::from("v", vec![None::<i32>])).unwrap();
        assert_eq!(values(&with), ["false", "true"]);
    }

    #[test]
    fn test_nan_matches_nan() {
        let s = Series::from("x", vec![1.0f64, f64::NAN, -0.0]);
        let r = s.is_in(&Series::from("v", vec![f64::NAN, 0.0])).unwrap();
        assert_eq!(values(&r), ["false", "true", "true"]);
    }

    #[test]
    fn test_numbers_of_different_types_compare_exactly() {
        let big = 1i64 << 53;
        let s = Series::from("x", vec![2i64, 3, big + 1]);
        let floats = Series::from("v", vec![2.0f64, 2.5, big as f64]);
        assert_eq!(
            values(&s.is_in(&floats).unwrap()),
            ["true", "false", "false"]
        );
        let small = Series::from("v", vec![3i8]);
        assert_eq!(
            values(&s.is_in(&small).unwrap()),
            ["false", "true", "false"]
        );
    }

    #[test]
    fn test_dates() {
        let s = Series::from_date32("d", vec![19701, 19702, 19703]);
        let r = s
            .is_in(&Series::from_date32("v", vec![19703, 19701]))
            .unwrap();
        assert_eq!(values(&r), ["true", "false", "true"]);
    }

    #[test]
    fn test_empty_values_match_nothing() {
        let s = Series::from("x", vec![1i32, 2]);
        let r = s.is_in(&Series::from("v", Vec::<i32>::new())).unwrap();
        assert_eq!(values(&r), ["false", "false"]);
    }

    #[test]
    fn test_incompatible_domains_are_rejected() {
        let ints = Series::from("x", vec![1i32]);
        let strs = Series::from("v", vec!["1"]);
        assert!(matches!(
            ints.is_in(&strs),
            Err(RusticFramesError::TypeMismatch(_))
        ));
        assert!(matches!(
            strs.is_in(&ints),
            Err(RusticFramesError::TypeMismatch(_))
        ));
        let days = Series::from_date32("d", vec![1]);
        let millis = Series::from_timestamp_ms("t", vec![1]);
        assert!(matches!(
            days.is_in(&millis),
            Err(RusticFramesError::TypeMismatch(_))
        ));
    }

    // TPC-H Q12 style: one filter for `l_shipmode IN ('MAIL', 'SHIP')`.
    #[test]
    fn test_filters_a_dataframe() {
        let df = DataFrame::new(vec![
            Series::from("mode", vec!["MAIL", "AIR", "SHIP", "RAIL", "MAIL"]),
            Series::from("qty", vec![1i32, 2, 3, 4, 5]),
        ])
        .unwrap();
        let mask = df
            .select("mode")
            .unwrap()
            .is_in(&Series::from("v", vec!["MAIL", "SHIP"]))
            .unwrap();
        let kept = df.filter_by_mask(&mask).unwrap();
        assert_eq!(values(kept.select("qty").unwrap()), ["1", "3", "5"]);
    }
}
