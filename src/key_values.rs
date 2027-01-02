//! The key model of joins, group-bys and membership tests: every numeric,
//! temporal or boolean value as an exact, totally ordered [`NumKey`], key
//! domains, and key columns extracted once per column.

use crate::kernels::agg::{Kernels, min_max};
use crate::kernels::simd_level;
use arrow::array::Array;

/// Join/group-by key for numeric, temporal and boolean columns.
///
/// Keys are totally ordered and compare equal exactly when the source values
/// are equal as numbers: every integer (up to the full `i64`/`u64` range) is
/// encoded exactly, and a float equals an integer key only when it holds that
/// exact integer value (`Int64 1 == Float64 1.0`, but `2^53 + 1` never merges
/// with `2^53`).
pub(crate) type NumKey = u128;

// Layout of a `NumKey` (128 bits, ascending order == numeric order):
//
// * lower band  `[0, 2^63)`: floats below `-2^63` (incl. `-inf`), encoded with
//   their IEEE total-order key, which is `< 2^63` for negative values.
// * middle band: values in `[-2^63, 2^64)`, encoded as
//   `(floor(v) + 2^63 + 1) << 63 | frac_bits`, where `frac_bits` is the bit
//   pattern of the fractional part (`0` for integers, `< 2^62` otherwise;
//   positive float bit patterns are monotonic).
// * upper band: floats `>= 2^64` (incl. `+inf`), then NaN, offset above the
//   middle band by their raw (positive) bit patterns.
const FRAC_BITS: u32 = 63;
const UPPER_BASE: u128 = ((3u128 << 63) + 1) << FRAC_BITS;

#[inline]
pub(crate) fn int_key(v: i128) -> NumKey {
    debug_assert!((-(1i128 << 63)..(1i128 << 64)).contains(&v));
    ((v + (1i128 << 63) + 1) as u128) << FRAC_BITS
}

/// The integer whose key is `key`, if it is one: `int_key`'s inverse,
/// `None` for the keys of other floats, NaN and [`NA_KEY`].
#[inline]
pub(crate) fn key_int(key: NumKey) -> Option<i128> {
    let middle = (1u128 << FRAC_BITS)..UPPER_BASE;
    (middle.contains(&key) && key.trailing_zeros() >= FRAC_BITS)
        .then(|| (key >> FRAC_BITS) as i128 - (1i128 << 63) - 1)
}

#[inline]
pub(crate) fn f64_key(v: f64) -> NumKey {
    const LO: f64 = -9_223_372_036_854_775_808.0; // -2^63
    const HI: f64 = 18_446_744_073_709_551_616.0; // 2^64
    if v.is_nan() {
        return UPPER_BASE + u128::from(f64::NAN.to_bits());
    }
    if v < LO {
        // Negative: the IEEE total-order key is `!bits`, which is < 2^63.
        return u128::from(!v.to_bits());
    }
    if v >= HI {
        return UPPER_BASE + u128::from(v.to_bits());
    }
    let fl = v.floor();
    // Exact: `v - floor(v)` never rounds, and `-0.0` becomes `+0.0`.
    let frac = v - fl;
    int_key(fl as i128) | u128::from(frac.to_bits())
}

/// Key of a missing value (null, and NaN when it counts as missing): above
/// every key a value can have, NaN's included.
pub(crate) const NA_KEY: NumKey = NumKey::MAX;

/// The key every NaN is canonicalized to.
pub(crate) fn nan_key() -> NumKey {
    f64_key(f64::NAN)
}

// Fills `keys` with the `NumKey`s of one primitive array type, converting
// each value with `convert`. Columns longer than `PAR_MIN_LEN` take the
// parallel path when the `rayon` feature is enabled.
pub(crate) fn fill_keys<T>(
    col: &crate::Series,
    keys: &mut [Option<NumKey>],
    convert: impl Fn(T::Native) -> NumKey + Sync,
) -> Result<(), crate::error::RusticFramesError>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Copy + Send,
{
    use arrow::array::PrimitiveArray;
    let arr = col.downcast::<PrimitiveArray<T>>()?;
    #[cfg(feature = "rayon")]
    {
        if keys.len() >= crate::utils::PAR_MIN_LEN {
            use rayon::prelude::*;
            keys.par_chunks_mut(1024)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let start = ci * 1024;
                    for (l, slot) in chunk.iter_mut().enumerate() {
                        let i = start + l;
                        *slot = arr.is_valid(i).then(|| convert(arr.value(i)));
                    }
                });
            return Ok(());
        }
    }
    for (i, slot) in keys.iter_mut().enumerate() {
        *slot = arr.is_valid(i).then(|| convert(arr.value(i)));
    }
    Ok(())
}

/// The family a key column belongs to. Two join keys must share a domain:
/// numbers match numbers (any integer or float width), while booleans,
/// strings and each temporal type/unit only match themselves. Comparing
/// e.g. `Date32` (days) with `Timestamp(Second)` raw values would silently
/// match unrelated instants, so such joins are rejected instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum KeyDomain {
    Str,
    Number,
    Bool,
    Date32,
    Date64,
    Timestamp(arrow::datatypes::TimeUnit),
    Unsupported,
}

pub(crate) fn key_domain(dtype: &arrow::datatypes::DataType) -> KeyDomain {
    use arrow::datatypes::DataType;
    match dtype {
        DataType::Utf8 => KeyDomain::Str,
        dtype if crate::dtype::is_number(dtype) => KeyDomain::Number,
        DataType::Boolean => KeyDomain::Bool,
        DataType::Date32 => KeyDomain::Date32,
        DataType::Date64 => KeyDomain::Date64,
        // Timestamps are stored as UTC instants, so the timezone does not
        // affect equality; the unit does.
        DataType::Timestamp(unit, _) => KeyDomain::Timestamp(*unit),
        _ => KeyDomain::Unsupported,
    }
}

/// Extracts a column's values as `Option<NumKey>` keys in one typed pass.
///
/// Used by join and groupby operations so the dtype dispatch and downcast
/// happen once per column instead of once per row. Integers, dates and
/// timestamps are encoded exactly (no precision loss across the full
/// `i64`/`u64` range); floats share the same ordered key space, so
/// `Int32 1 == Int64 1 == Float64 1.0`. `-0.0` is normalized to `+0.0` and
/// NaN is canonicalized so NaN matches NaN. Ascending key order is ascending
/// numeric order.
///
/// With the `rayon` feature enabled, columns longer than
/// [`PAR_MIN_LEN`](crate::utils::PAR_MIN_LEN) are extracted in parallel.
pub(crate) fn numeric_keys(
    col: &crate::Series,
) -> Result<Vec<Option<NumKey>>, crate::error::RusticFramesError> {
    use arrow::datatypes::{DataType, Float32Type, Float64Type};

    let mut keys = vec![None; col.len()];
    match col.dtype() {
        DataType::Float64 => fill_keys::<Float64Type>(col, &mut keys, f64_key)?,
        DataType::Float32 => fill_keys::<Float32Type>(col, &mut keys, |v| f64_key(v.into()))?,
        DataType::Boolean => {
            // BooleanArray is not a PrimitiveArray, so it is handled inline.
            let arr = col.downcast::<arrow::array::BooleanArray>()?;
            for (i, slot) in keys.iter_mut().enumerate() {
                *slot = arr.is_valid(i).then(|| int_key(i128::from(arr.value(i))));
            }
        }
        // Integers, dates and timestamps: the exact key of the raw value.
        dtype => crate::dtype::with_primitive_type!(
            dtype,
            int | temporal,
            |T| fill_keys::<T>(col, &mut keys, |v| int_key(v.into()))?,
            return Err(crate::error::RusticFramesError::TypeMismatch(format!(
                "numeric key extraction not supported for {dtype:?}"
            )))
        ),
    }
    Ok(keys)
}

/// The values of a join/group-by key column, extracted once: borrowed
/// strings, or exact numeric keys for every other supported dtype.
///
/// The dtype dispatch happens here, once per column; the per-row code that
/// consumes it stays generic over the key type.
pub(crate) enum KeyColumn<'a> {
    /// A `Utf8` column, borrowed.
    Str(&'a arrow::array::StringArray),
    /// Any other key dtype, as exact [`NumKey`]s (see [`numeric_keys`]).
    Num(Vec<Option<NumKey>>),
}

impl<'a> KeyColumn<'a> {
    /// Extracts the keys of `col`; dtypes without key semantics give the
    /// error of [`numeric_keys`].
    pub(crate) fn from_series(
        col: &'a crate::Series,
    ) -> Result<Self, crate::error::RusticFramesError> {
        if col.dtype() == &arrow::datatypes::DataType::Utf8 {
            Ok(KeyColumn::Str(col.downcast::<arrow::array::StringArray>()?))
        } else {
            Ok(KeyColumn::Num(numeric_keys(col)?))
        }
    }
}

/// Smallest and largest valid value of an integer or temporal array, as
/// `i128`; `None` when it has no valid value.
pub(crate) fn value_range<T>(arr: &arrow::array::PrimitiveArray<T>) -> Option<(i128, i128)>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Kernels + Into<i128>,
{
    let level = simd_level();
    let lo = min_max(level, arr, false)?;
    let hi = min_max(level, arr, true)?;
    Some((lo.into(), hi.into()))
}

#[cfg(test)]
mod tests;
