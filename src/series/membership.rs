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
mod tests;
