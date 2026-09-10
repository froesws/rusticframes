//! Shared helpers for row selection via Arrow kernels and for key conversion
//! used by join and groupby operations.
//!
//! [`take_rows`] selects rows by index through `arrow::compute::take`, which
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

/// Lossless-ish numeric conversion to `f64` for aggregation. std only
/// provides `From<i32>`/`From<f32>` for `f64`, so `i64` needs a manual
/// (precision-losing) conversion with `as`.
pub(crate) trait ToF64 {
    fn to_f64(self) -> f64;
}

impl ToF64 for i32 {
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl ToF64 for i64 {
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl ToF64 for f32 {
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl ToF64 for f64 {
    fn to_f64(self) -> f64 {
        self
    }
}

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

/// Builds an index array from plain indices where any index `>= sentinel`
/// becomes a null slot (used by outer joins for right-only rows).
pub(crate) fn indices_to_u32_with_sentinel(
    indices: &[usize],
    sentinel: usize,
) -> Result<arrow::array::UInt32Array, crate::error::RusticFramesError> {
    let mut out = Vec::with_capacity(indices.len());
    for &i in indices {
        if i < sentinel {
            out.push(Some(u32::try_from(i).map_err(|_| {
                crate::error::RusticFramesError::IndexOutOfBounds(i)
            })?));
        } else {
            out.push(None);
        }
    }
    Ok(arrow::array::UInt32Array::from(out))
}

/// Selects rows from an array by index using the Arrow `take` kernel.
/// Null index slots produce null values; out-of-bounds indices are an error.
pub(crate) fn take_rows(
    arr: &dyn arrow::array::Array,
    indices: &arrow::array::UInt32Array,
) -> Result<Arc<dyn arrow::array::Array>, crate::error::RusticFramesError> {
    arrow::compute::take(arr, indices, None).map_err(crate::error::RusticFramesError::from)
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

// Encodes a float value as a totally ordered `u64` key (IEEE 754 total
// order): negatives map before positives, `-0.0` is normalized to `+0.0`,
// and every NaN encoding collapses to the canonical NaN so `NaN == NaN` as
// a key. The mapping is injective for every distinct f64 value.
fn f64_total_order_key(v: f64) -> u64 {
    let bits = if v == 0.0 {
        0u64
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    };
    if bits & (1u64 << 63) == 0 {
        bits ^ (1u64 << 63)
    } else {
        !bits
    }
}

// Vectorized equivalent of `f64_total_order_key`, processing four values
// per chunk. The bit-twiddling is expressed with the mask operations that
// `wide`'s unsigned types provide (no full arithmetic on `u64x4`).
#[cfg(feature = "simd")]
fn simd_f64_total_order_keys(values: &[f64]) -> Vec<u64> {
    use wide::{f64x4, u64x4};

    const LANES: usize = 4;
    let len = values.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;
    let mut out = Vec::with_capacity(len);

    for i in 0..num_chunks {
        let offset = i * LANES;
        let v = f64x4::from(&values[offset..offset + LANES]);
        let mut bits = v.to_bits();
        let zero_mask = v.simd_eq(f64x4::splat(0.0));
        bits = zero_mask.select(u64x4::splat(0), bits);
        let nan_mask = v.simd_ne(v);
        bits = nan_mask.select(u64x4::splat(f64::NAN.to_bits()), bits);
        let is_neg = bits
            .unbounded_shr_scalar(63)
            .simd_eq(u64x4::splat(1));
        let key = is_neg.select(!bits, bits ^ u64x4::splat(1u64 << 63));
        let arr: [u64; LANES] = key.into();
        out.extend_from_slice(&arr);
    }

    for &v in &values[remainder_start..] {
        out.push(f64_total_order_key(v));
    }

    out
}

// Fills `keys` with the total-order u64 keys of one primitive array type,
// converting each value with `convert`. Columns longer than `PAR_MIN_LEN`
// take the parallel path when the `rayon` feature is enabled.
fn fill_keys<T>(
    col: &crate::Series,
    keys: &mut [Option<u64>],
    convert: impl Fn(T::Native) -> u64 + Sync,
) -> Result<(), crate::error::RusticFramesError>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Copy + Send,
{
    use arrow::array::PrimitiveArray;
    let arr = col
        .as_primitive::<PrimitiveArray<T>>()
        .ok_or_else(|| expected_array("primitive array"))?;
    #[cfg(feature = "rayon")]
    {
        if keys.len() >= crate::utils::PAR_MIN_LEN {
            use rayon::prelude::*;
            keys.par_chunks_mut(1024).enumerate().for_each(|(ci, chunk)| {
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

/// Extracts a column's values as `Option<u64>` keys in one typed pass.
///
/// Used by join and groupby operations so the dtype dispatch and downcast
/// happen once per column instead of once per row. All numeric keys are
/// compared in the `f64` domain: integers, floats, dates, timestamps, and
/// booleans unify (`Int32 1 == Int64 1 == Float64 1.0 == true`). The mapping
/// is injective for each distinct f64 value, `-0.0` is normalized to `+0.0`,
/// and NaN is canonicalized so NaN matches NaN. Values above 2^53 lose
/// precision when converted to f64 and may merge.
///
/// With the `rayon` feature enabled, columns longer than
/// [`PAR_MIN_LEN`](crate::utils::PAR_MIN_LEN) are extracted in parallel.
pub(crate) fn numeric_keys(
    col: &crate::Series,
) -> Result<Vec<Option<u64>>, crate::error::RusticFramesError> {
    use arrow::datatypes::{
        DataType, Date32Type, Date64Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    };

    let mut keys = vec![None; col.len()];
    match col.dtype() {
        DataType::Int8 => {
            fill_keys::<Int8Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::Int16 => {
            fill_keys::<Int16Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::Int32 => {
            fill_keys::<Int32Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::Int64 => {
            fill_keys::<Int64Type>(col, &mut keys, |v| f64_total_order_key(v as f64))?
        }
        DataType::UInt8 => {
            fill_keys::<UInt8Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::UInt16 => {
            fill_keys::<UInt16Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::UInt32 => {
            fill_keys::<UInt32Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::UInt64 => {
            fill_keys::<UInt64Type>(col, &mut keys, |v| f64_total_order_key(v as f64))?
        }
        DataType::Date32 => {
            fill_keys::<Date32Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::Date64 => {
            fill_keys::<Date64Type>(col, &mut keys, |v| f64_total_order_key(v as f64))?
        }
        DataType::Timestamp(unit, _) => match unit {
            arrow::datatypes::TimeUnit::Second => {
                fill_keys::<TimestampSecondType>(col, &mut keys, |v| {
                    f64_total_order_key(v as f64)
                })?
            }
            arrow::datatypes::TimeUnit::Millisecond => {
                fill_keys::<TimestampMillisecondType>(col, &mut keys, |v| {
                    f64_total_order_key(v as f64)
                })?
            }
            arrow::datatypes::TimeUnit::Microsecond => {
                fill_keys::<TimestampMicrosecondType>(col, &mut keys, |v| {
                    f64_total_order_key(v as f64)
                })?
            }
            arrow::datatypes::TimeUnit::Nanosecond => {
                fill_keys::<TimestampNanosecondType>(col, &mut keys, |v| {
                    f64_total_order_key(v as f64)
                })?
            }
        },
        DataType::Float64 => {
            #[cfg(feature = "simd")]
            {
                let arr = col
                    .as_primitive::<arrow::array::Float64Array>()
                    .ok_or_else(|| expected_array("Float64Array"))?;
                if arr.null_count() == 0 {
                    let simd = simd_f64_total_order_keys(arr.values());
                    for (slot, v) in keys.iter_mut().zip(simd) {
                        *slot = Some(v);
                    }
                    return Ok(keys);
                }
            }
            fill_keys::<Float64Type>(col, &mut keys, f64_total_order_key)?
        }
        DataType::Float32 => {
            fill_keys::<Float32Type>(col, &mut keys, |v| f64_total_order_key(f64::from(v)))?
        }
        DataType::Boolean => {
            // BooleanArray is not a PrimitiveArray, so it is handled inline.
            let arr = col
                .as_primitive::<arrow::array::BooleanArray>()
                .ok_or_else(|| expected_array("BooleanArray"))?;
            for (i, slot) in keys.iter_mut().enumerate() {
                *slot = arr.is_valid(i).then(|| {
                    f64_total_order_key(if arr.value(i) { 1.0 } else { 0.0 })
                });
            }
        }
        _ => {
            return Err(crate::error::RusticFramesError::TypeMismatch(format!(
                "numeric key extraction not supported for {:?}",
                col.dtype()
            )));
        }
    }
    Ok(keys)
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
        fill_keys::<Float64Type>(&col, &mut keys, f64_total_order_key).unwrap();
        let expected: Vec<Option<u64>> = vals
            .iter()
            .map(|v| v.map(f64_total_order_key))
            .collect();
        assert_eq!(keys, expected);
    }

    #[test]
    fn test_fill_keys_below_parallel_threshold_matches_reference() {
        let vals: Vec<Option<f64>> = vec![Some(1.5), None, Some(-3.0), Some(f64::NAN)];
        let col = crate::Series::from("x", vals.clone());
        let mut keys = vec![None; vals.len()];
        fill_keys::<Float64Type>(&col, &mut keys, f64_total_order_key).unwrap();
        let expected: Vec<Option<u64>> = vals
            .iter()
            .map(|v| v.map(f64_total_order_key))
            .collect();
        assert_eq!(keys, expected);
    }
}

#[cfg(all(test, feature = "simd"))]
mod simd_tests {
    use super::{f64_total_order_key, simd_f64_total_order_keys};

    #[test]
    fn test_simd_f64_total_order_keys_matches_scalar() {
        let values: Vec<f64> = (0..100)
            .map(|i| i as f64 - 50.0)
            .chain([
                0.0,
                -0.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                9_007_199_254_740_993.0,
                f64::MIN_POSITIVE,
            ])
            .collect();
        let scalar: Vec<u64> = values
            .iter()
            .map(|&v| f64_total_order_key(v))
            .collect();
        let simd = simd_f64_total_order_keys(&values);
        assert_eq!(simd, scalar);
    }

    #[test]
    fn test_simd_f64_total_order_keys_chunk_boundaries() {
        for len in [0usize, 1, 3, 4, 5, 8, 9, 1000] {
            let values: Vec<f64> = (0..len).map(|i| (i as f64 - 500.0) / 3.0).collect();
            let scalar: Vec<u64> = values
                .iter()
                .map(|&v| f64_total_order_key(v))
                .collect();
            let simd = simd_f64_total_order_keys(&values);
            assert_eq!(simd, scalar, "len {len}");
        }
    }
}
