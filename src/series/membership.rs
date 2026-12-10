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

// Longest `is_in` string list that is scanned instead of hashed.
const SCAN_MAX: usize = 8;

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
        let hits = match (
            KeyColumn::from_series(self)?,
            KeyColumn::from_series(values)?,
        ) {
            (KeyColumn::Str(own), KeyColumn::Str(wanted)) => {
                // Compare raw bytes: a short list is scanned (length first),
                // a longer one hashed.
                let mut list: Vec<&[u8]> = wanted.iter().flatten().map(str::as_bytes).collect();
                list.sort_unstable();
                list.dedup();
                let set: AHashSet<&[u8]> = if list.len() > SCAN_MAX {
                    list.iter().copied().collect()
                } else {
                    AHashSet::new()
                };
                let offsets = own.value_offsets();
                let data = own.value_data();
                let nulls = own.nulls().filter(|n| n.null_count() > 0);
                crate::utils::collect_mask(own.len(), |i| {
                    if nulls.is_some_and(|n| n.is_null(i)) {
                        return null_matches;
                    }
                    let v = &data[offsets[i] as usize..offsets[i + 1] as usize];
                    if list.len() > SCAN_MAX {
                        set.contains(v)
                    } else {
                        list.iter().any(|w| w.len() == v.len() && *w == v)
                    }
                })
            }
            // Exact join keys: numbers compare by value across widths, NaN
            // matches NaN and -0.0 matches 0.0.
            (KeyColumn::Num(own), KeyColumn::Num(wanted)) => {
                let wanted: AHashSet<NumKey> = wanted.into_iter().flatten().collect();
                crate::utils::collect_mask(own.len(), |i| {
                    own[i].map_or(null_matches, |k| wanted.contains(&k))
                })
            }
            _ => unreachable!("the key domains were checked to be equal"),
        };
        Ok(Series::new(
            self.name(),
            Arc::new(BooleanArray::new(hits, None)),
        ))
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

    // A mask computed row by row from `wanted`, for long and sliced inputs.
    fn reference(own: &[Option<String>], wanted: &[Option<&str>]) -> Vec<String> {
        own.iter()
            .map(|v| wanted.contains(&v.as_deref()).to_string())
            .collect()
    }

    fn string_series(name: &str, values: &[Option<String>]) -> Series {
        Series::new(
            name,
            std::sync::Arc::new(arrow::array::StringArray::from(values.to_vec())),
        )
    }

    // Short lists, a list longer than eight values with duplicates, the
    // empty string and nulls; 70 001 rows (not a multiple of 64, and long
    // enough for parallel code), and the same column sliced.
    #[test]
    fn test_long_and_sliced_string_columns() {
        let n = 70_001usize;
        let own: Vec<Option<String>> = (0..n)
            .map(|i| match i % 37 {
                0 => None,
                1 => Some(String::new()),
                k => Some(format!("v{}", (i * 7 + k) % 23)),
            })
            .collect();
        let lists: [&[Option<&str>]; 5] = [
            &[Some("v1"), Some("v2")],
            &[Some("v3"), None],
            &[Some(""), Some("v22")],
            &[
                Some("v0"),
                Some("v4"),
                Some("v5"),
                Some("v7"),
                Some("v9"),
                Some("v11"),
                Some("v13"),
                Some("v15"),
                Some("v17"),
                Some("v4"),
                Some("nope"),
            ],
            &[
                Some("a"),
                Some("b"),
                Some("c"),
                Some("d"),
                Some("e"),
                Some("f"),
                Some("g"),
                Some("h"),
                Some("v8"),
                None,
            ],
        ];
        let col = string_series("s", &own);
        for wanted in lists {
            let w = string_series(
                "w",
                &wanted
                    .iter()
                    .map(|v| v.map(str::to_string))
                    .collect::<Vec<_>>(),
            );
            let got = col.is_in(&w).unwrap();
            assert_eq!(got.data().null_count(), 0);
            assert_eq!(values(&got), reference(&own, wanted), "{wanted:?}");
            // A slice of the column, starting mid-word.
            let (offset, len) = (5usize, 66_000usize);
            let sliced = Series::new("s", col.data().slice(offset, len));
            assert_eq!(
                values(&sliced.is_in(&w).unwrap()),
                reference(&own[offset..offset + len], wanted),
                "sliced {wanted:?}"
            );
        }
    }

    #[test]
    fn test_long_and_sliced_numeric_columns() {
        let n = 70_001usize;
        let own: Vec<Option<i64>> = (0..n)
            .map(|i| (i % 29 != 0).then_some((i as i64 * 13) % 101 - 50))
            .collect();
        let col = Series::from("x", own.clone());
        let wanted = Series::from("v", vec![Some(-50i64), Some(0), Some(7), None]);
        let want = |rows: &[Option<i64>]| -> Vec<String> {
            rows.iter()
                .map(|v| matches!(v, None | Some(-50) | Some(0) | Some(7)).to_string())
                .collect()
        };
        assert_eq!(values(&col.is_in(&wanted).unwrap()), want(&own));
        let sliced = Series::new("x", col.data().slice(3, 65_600));
        assert_eq!(
            values(&sliced.is_in(&wanted).unwrap()),
            want(&own[3..3 + 65_600])
        );
    }
}
