//! Shared helpers for row selection via Arrow kernels and for key conversion
//! used by join and groupby operations.
//!
//! `take_rows` selects rows by index through `arrow::compute::take`, which
//! supports every Arrow array type and handles null propagation, removing the
//! need for per-type builder dispatch at each call site (filter, sort,
//! shuffle, join, and null handling).

use arrow::array::Array;
use std::sync::Arc;

/// Minimum column length (in elements) for the parallel kernels to kick in.
/// Below this threshold the rayon overhead outweighs the gains, so the
/// scalar paths run instead.
#[cfg(feature = "rayon")]
pub(crate) const PAR_MIN_LEN: usize = 65_536;

/// Builds an index array of `u32` values for use with [`take_rows`].
/// Returns an error instead of silently truncating indices above `u32::MAX`.
pub(crate) fn indices_to_u32(
    indices: &[usize],
) -> Result<arrow::array::UInt32Array, crate::error::RusticFramesError> {
    let mut out = Vec::with_capacity(indices.len());
    for &i in indices {
        out.push(
            u32::try_from(i).map_err(|_| crate::error::RusticFramesError::IndexOutOfBounds(i))?,
        );
    }
    Ok(arrow::array::UInt32Array::from(out))
}

/// Builds an index array from optional indices. `None` entries become null
/// slots, and `take` propagates null index slots to null output values.
pub(crate) fn opt_indices_to_u32(
    indices: &[Option<usize>],
) -> Result<arrow::array::UInt32Array, crate::error::RusticFramesError> {
    let mut out = Vec::with_capacity(indices.len());
    for &oi in indices {
        match oi {
            Some(i) => out
                .push(Some(u32::try_from(i).map_err(|_| {
                    crate::error::RusticFramesError::IndexOutOfBounds(i)
                })?)),
            None => out.push(None),
        }
    }
    Ok(arrow::array::UInt32Array::from(out))
}

/// A bit-packed mask of `f(i)` for `i` in `0..len`. With the `rayon`
/// feature and at least `PAR_MIN_LEN` rows, fixed blocks of 64-bit words are
/// filled in parallel; every bit depends on its row only, so the result is
/// the same with any number of threads.
pub(crate) fn collect_mask(
    len: usize,
    f: impl Fn(usize) -> bool + Sync,
) -> arrow::buffer::BooleanBuffer {
    let word = |w: usize| -> u64 {
        let start = w * 64;
        let end = (start + 64).min(len);
        let mut bits = 0u64;
        for i in start..end {
            bits |= u64::from(f(i)) << (i - start);
        }
        bits
    };
    let n_words = len.div_ceil(64);
    #[cfg(feature = "rayon")]
    let words: Vec<u64> = if len >= PAR_MIN_LEN {
        use rayon::prelude::*;
        (0..n_words)
            .into_par_iter()
            .with_min_len(256)
            .map(word)
            .collect()
    } else {
        (0..n_words).map(word).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let words: Vec<u64> = (0..n_words).map(word).collect();
    arrow::buffer::BooleanBuffer::new(arrow::buffer::Buffer::from_vec(words), 0, len)
}

/// The rows of `arr` that hold a value: neither null nor, in a float
/// column (however many dictionary or run-end encodings wrap the floats),
/// NaN, the missing values of pandas' `isna`. Without `skipna` NaN is a
/// value, as in Arrow, and only nulls are missing. `None` when every row
/// holds a value.
pub(crate) fn not_missing(arr: &dyn Array, skipna: bool) -> Option<arrow::buffer::NullBuffer> {
    use arrow::array::{AsArray, PrimitiveArray, RunArray};
    use arrow::buffer::{BooleanBuffer, NullBuffer};
    use arrow::datatypes::{
        ArrowNativeType, ArrowPrimitiveType, DataType, Float16Type, Float32Type, Float64Type,
        Int16Type, Int32Type, Int64Type, RunEndIndexType,
    };
    // The nulls of `a` and the rows that are not `kept`.
    fn and(a: Option<&NullBuffer>, kept: BooleanBuffer) -> Option<NullBuffer> {
        NullBuffer::union(a, Some(&NullBuffer::new(kept))).filter(|n| n.null_count() > 0)
    }
    fn with_nan<T: ArrowPrimitiveType>(
        a: &PrimitiveArray<T>,
        is_nan: fn(T::Native) -> bool,
    ) -> Option<NullBuffer> {
        let values = a.values();
        and(
            a.nulls(),
            BooleanBuffer::collect_bool(values.len(), |i| !is_nan(values[i])),
        )
    }
    // Every row of a run is missing when the run's value is. The rows are
    // visited in order, so the current run only moves forward.
    fn runs<R: RunEndIndexType>(a: &RunArray<R>) -> Option<NullBuffer> {
        let valid = not_missing(a.values().as_ref(), true)?;
        if a.is_empty() {
            return None;
        }
        let (ends, offset) = (a.run_ends().values(), a.run_ends().offset());
        let mut run = a.get_physical_index(0);
        let kept = BooleanBuffer::collect_bool(a.len(), |i| {
            while ends[run].as_usize() <= offset + i {
                run += 1;
            }
            valid.is_valid(run)
        });
        and(None, kept)
    }
    // The dtype under every encoding.
    fn leaf(dtype: &DataType) -> &DataType {
        match dtype {
            DataType::Dictionary(_, values) => leaf(values),
            DataType::RunEndEncoded(_, values) => leaf(values.data_type()),
            other => other,
        }
    }
    let nulls = || arr.logical_nulls().filter(|n| n.null_count() > 0);
    // `dtype::is_float` leaves Float16 out: no kernel supports it.
    let has_nan = matches!(
        leaf(arr.data_type()),
        DataType::Float16 | DataType::Float32 | DataType::Float64
    );
    if !(skipna && has_nan) {
        return nulls();
    }
    match arr.data_type() {
        DataType::Float16 => with_nan(arr.as_primitive::<Float16Type>(), |v| v.is_nan()),
        DataType::Float32 => with_nan(arr.as_primitive::<Float32Type>(), f32::is_nan),
        DataType::Float64 => with_nan(arr.as_primitive::<Float64Type>(), f64::is_nan),
        DataType::Dictionary(..) => {
            let dict = arr.as_any_dictionary();
            let own = dict.keys().nulls().filter(|n| n.null_count() > 0);
            let Some(valid) = not_missing(dict.values().as_ref(), true) else {
                return own.cloned();
            };
            // Null keys may hold anything; they are missing through `own`.
            let keys = dict.normalized_keys();
            and(
                own,
                BooleanBuffer::collect_bool(keys.len(), |i| valid.is_valid(keys[i])),
            )
        }
        DataType::RunEndEncoded(ends, _) => match ends.data_type() {
            DataType::Int16 => runs(arr.as_run::<Int16Type>()),
            DataType::Int32 => runs(arr.as_run::<Int32Type>()),
            _ => runs(arr.as_run::<Int64Type>()),
        },
        _ => nulls(),
    }
}

/// Selects rows from an array by index using the Arrow `take` kernel.
/// Null index slots produce null values; out-of-bounds indices are an error.
pub(crate) fn take_rows(
    arr: &dyn arrow::array::Array,
    indices: &arrow::array::UInt32Array,
) -> Result<Arc<dyn arrow::array::Array>, crate::error::RusticFramesError> {
    arrow::compute::take(arr, indices, None).map_err(crate::error::RusticFramesError::from)
}

/// `f` of every column's array, as a series with that column's name and
/// date format, in column order. With the `rayon` feature, several columns
/// and at least `PAR_MIN_LEN` `rows`, the columns are mapped in parallel
/// (each one by the same sequential kernel).
pub(crate) fn map_columns<S, F>(
    columns: &[S],
    rows: usize,
    f: F,
) -> Result<Vec<crate::Series>, crate::error::RusticFramesError>
where
    S: std::borrow::Borrow<crate::Series> + Sync,
    F: Fn(&dyn Array) -> Result<arrow::array::ArrayRef, crate::error::RusticFramesError> + Sync,
{
    let apply = |s: &S| {
        let s = s.borrow();
        Ok(s.with_data(f(s.data().as_ref())?))
    };
    #[cfg(feature = "rayon")]
    if columns.len() > 1 && rows >= PAR_MIN_LEN {
        use rayon::prelude::*;
        return columns.par_iter().map(apply).collect();
    }
    #[cfg(not(feature = "rayon"))]
    let _ = rows;
    columns.iter().map(apply).collect()
}

/// Error helper: produces a consistent `TypeMismatch` with the expected array name.
///
/// # Examples
///
/// ```
/// use rusticframes::expected_array;
///
/// let err = expected_array("Int32Array");
/// assert!(format!("{}", err).contains("Expected Int32Array"));
/// ```
#[cold]
#[inline(never)]
pub fn expected_array(expected_type_name: &str) -> crate::error::RusticFramesError {
    crate::error::RusticFramesError::TypeMismatch(format!("Expected {}", expected_type_name))
}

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
fn int_key(v: i128) -> NumKey {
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
fn f64_key(v: f64) -> NumKey {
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
fn fill_keys<T>(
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

#[cfg(test)]
mod key_tests {
    use super::*;

    fn keys(s: &crate::Series) -> Vec<Option<NumKey>> {
        numeric_keys(s).unwrap()
    }

    #[test]
    fn test_int64_keys_above_2_pow_53_stay_distinct() {
        let base = 1i64 << 53;
        let s = crate::Series::from("id", vec![base, base + 1, i64::MAX, i64::MAX - 1]);
        let k = keys(&s);
        assert_ne!(k[0], k[1]);
        assert_ne!(k[2], k[3]);
    }

    #[test]
    fn test_uint64_keys_full_range_distinct_and_ordered() {
        let s = crate::Series::from("id", vec![0u64, u64::MAX - 1, u64::MAX]);
        let k = keys(&s);
        assert!(k[0] < k[1] && k[1] < k[2]);
    }

    #[test]
    fn test_float_and_int_keys_unify_only_on_exact_values() {
        let i = keys(&crate::Series::from("i", vec![1i64, -3, (1i64 << 53) + 1]));
        let f = keys(&crate::Series::from(
            "f",
            vec![1.0f64, -3.0, (1i64 << 53) as f64],
        ));
        assert_eq!(i[0], f[0]);
        assert_eq!(i[1], f[1]);
        assert_ne!(i[2], f[2]);
    }

    #[test]
    fn test_key_order_matches_numeric_order() {
        let vals = [
            f64::NEG_INFINITY,
            -1e300,
            -9_223_372_036_854_775_808.0,
            -2.5,
            -1.0,
            -0.5,
            0.0,
            0.25,
            0.5,
            1.0,
            1.5,
            9_007_199_254_740_992.0,
            1.8e19,
            1e300,
            f64::INFINITY,
            f64::NAN,
        ];
        let k: Vec<NumKey> = vals.iter().map(|&v| f64_key(v)).collect();
        for w in k.windows(2) {
            assert!(w[0] < w[1], "{w:?}");
        }
        assert_eq!(f64_key(-0.0), f64_key(0.0));
        assert_eq!(f64_key(f64::NAN), f64_key(-f64::NAN));
        assert!(int_key(i64::MIN.into()) < f64_key(-2.5));
        assert!(int_key(u64::MAX.into()) < f64_key(1.9e19));
    }

    #[test]
    fn test_key_domain_rejects_mixed_temporal_units() {
        use arrow::datatypes::{DataType, TimeUnit};
        assert_eq!(key_domain(&DataType::Int32), key_domain(&DataType::Float64));
        assert_ne!(key_domain(&DataType::Date32), key_domain(&DataType::Date64));
        assert_ne!(
            key_domain(&DataType::Date32),
            key_domain(&DataType::Timestamp(TimeUnit::Second, None))
        );
        assert_eq!(
            key_domain(&DataType::Timestamp(TimeUnit::Second, None)),
            key_domain(&DataType::Timestamp(TimeUnit::Second, Some("UTC".into())))
        );
        assert_ne!(key_domain(&DataType::Boolean), key_domain(&DataType::Int8));
    }
}

#[cfg(all(test, feature = "rayon"))]
mod rayon_tests {
    use super::*;
    use arrow::datatypes::Float64Type;

    #[test]
    fn test_fill_keys_above_parallel_threshold_matches_reference() {
        let len = 200_000usize;
        let vals: Vec<Option<f64>> = (0..len)
            .map(|i| match i % 11 {
                0 => None,
                1 => Some(0.0),
                2 => Some(-0.0),
                3 => Some(f64::NAN),
                _ => Some((i % 1000) as f64 - 500.0),
            })
            .collect();
        let col = crate::Series::from("x", vals.clone());
        let mut keys = vec![None; len];
        fill_keys::<Float64Type>(&col, &mut keys, f64_key).unwrap();
        let expected: Vec<Option<NumKey>> = vals.iter().map(|v| v.map(f64_key)).collect();
        assert_eq!(keys, expected);
    }

    #[test]
    fn test_fill_keys_below_parallel_threshold_matches_reference() {
        let vals: Vec<Option<f64>> = vec![Some(1.5), None, Some(-3.0), Some(f64::NAN)];
        let col = crate::Series::from("x", vals.clone());
        let mut keys = vec![None; vals.len()];
        fill_keys::<Float64Type>(&col, &mut keys, f64_key).unwrap();
        let expected: Vec<Option<NumKey>> = vals.iter().map(|v| v.map(f64_key)).collect();
        assert_eq!(keys, expected);
    }
}
