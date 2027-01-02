//! Set membership: [`Series::is_in`].
//!
//! Follows pandas' `isin`: the result is a boolean mask without nulls; a
//! null in the series matches only if `values` also holds a null, and NaN
//! matches NaN. Values are compared like join keys: numbers of any integer
//! or float width by exact value, while strings, booleans and each temporal
//! type only match their own kind.

use crate::dataframe::keys::value_range;
use crate::dtype::with_primitive_type;
use crate::error::RusticFramesError;
use crate::kernels::agg::Kernels;
use crate::series::Series;
use crate::utils::{KeyColumn, KeyDomain, NumKey, key_domain};
use ahash::AHashSet;
use arrow::array::{Array, ArrowPrimitiveType, BooleanArray, PrimitiveArray};
use arrow::buffer::BooleanBuffer;
use std::sync::Arc;

// Longest `is_in` string list that is scanned instead of hashed.
const SCAN_MAX: usize = 8;

// Integer and temporal values are looked up in a bitmap of their range when
// it has at most this many bits per row of both columns: the size of a
// 64-bit column of as many rows, so less than hashing the values takes.
const RANGE_BITS: u128 = 64;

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
        if let Some(hits) = range_hits(self, values, null_matches)? {
            return Ok(Series::new(
                self.name(),
                Arc::new(BooleanArray::new(hits, None)),
            ));
        }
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

// `is_in` for integer or temporal columns (of any two integer types, or of
// one temporal type) whose `wanted` values lie close enough together for a
// bitmap of their range; `None` for any other input.
fn range_hits(
    own: &Series,
    wanted: &Series,
    null_matches: bool,
) -> Result<Option<BooleanBuffer>, RusticFramesError> {
    // Only integers and temporals can hit the bitmap; skip building it.
    let own_fits = with_primitive_type!(
        own.dtype(),
        int | temporal,
        |T| Some(std::mem::size_of::<<T as ArrowPrimitiveType>::Native>()),
        None
    );
    if own_fits.is_none() {
        return Ok(None);
    }
    let max_bits = (own.len() as u128 + wanted.len() as u128) * RANGE_BITS;
    let set = with_primitive_type!(
        wanted.dtype(),
        int | temporal,
        |T| RangeSet::new(wanted.primitive::<T>()?, max_bits),
        None
    );
    let Some(set) = set else {
        return Ok(None);
    };
    Ok(with_primitive_type!(
        own.dtype(),
        int | temporal,
        |T| Some(set.hits(own.primitive::<T>()?, null_matches)),
        None
    ))
}

// A set of integers: bit `v - lo` of `bits` is set for each value `v`.
struct RangeSet {
    lo: i128,
    // The offset of the largest value.
    top: i128,
    bits: Vec<u64>,
}

impl RangeSet {
    // The valid values of `arr`; `None` when it has none or their range
    // takes more than `max_bits` bits.
    fn new<T>(arr: &PrimitiveArray<T>, max_bits: u128) -> Option<RangeSet>
    where
        T: ArrowPrimitiveType,
        T::Native: Kernels + Into<i128>,
    {
        let (lo, hi) = value_range(arr)?;
        let top = hi - lo;
        if top as u128 >= max_bits {
            return None;
        }
        // Divide before narrowing: the quotient fits the bitmap, the offset
        // itself may not fit a 32-bit `usize`.
        let mut bits = vec![0u64; (top as u128 / 64) as usize + 1];
        let mut insert = |v: T::Native| {
            let at = (Into::<i128>::into(v) - lo) as u128;
            bits[(at / 64) as usize] |= 1 << (at % 64);
        };
        match arr.nulls().filter(|n| n.null_count() > 0) {
            None => arr.values().iter().for_each(|&v| insert(v)),
            Some(nulls) => {
                for row in nulls.valid_indices() {
                    insert(arr.value(row));
                }
            }
        }
        Some(RangeSet { lo, top, bits })
    }

    // Whether each value of `arr` is in the set, `null_matches` for a null.
    fn hits<T>(&self, arr: &PrimitiveArray<T>, null_matches: bool) -> BooleanBuffer
    where
        T: ArrowPrimitiveType,
        T::Native: Into<i128>,
    {
        let values = arr.values();
        let nulls = arr.nulls().filter(|n| n.null_count() > 0);
        crate::utils::collect_mask(values.len(), |i| {
            if nulls.is_some_and(|n| n.is_null(i)) {
                return null_matches;
            }
            let at = values[i].into() - self.lo;
            (0..=self.top).contains(&at)
                && self.bits[(at as u128 / 64) as usize] >> (at as u128 % 64) & 1 == 1
        })
    }
}

#[cfg(test)]
mod tests;
