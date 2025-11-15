//! Shared helpers for row selection via Arrow kernels and for key conversion
//! used by join and groupby operations.
//!
//! [`take_rows`] selects rows by index through `arrow::compute::take`, which
//! supports every Arrow array type and handles null propagation, removing the
//! need for per-type builder dispatch at each call site (filter, sort,
//! shuffle, join, and null handling).

use arrow::array::Array;
use std::sync::Arc;

/// Builds an index array of `u32` values for use with [`take_rows`].
pub(crate) fn indices_to_u32(indices: &[usize]) -> arrow::array::UInt32Array {
    arrow::array::UInt32Array::from_iter(indices.iter().map(|&i| i as u32))
}

/// Builds an index array from optional indices. `None` entries become null
/// slots, and `take` propagates null index slots to null output values.
pub(crate) fn opt_indices_to_u32(indices: &[Option<usize>]) -> arrow::array::UInt32Array {
    arrow::array::UInt32Array::from_iter(indices.iter().map(|oi| oi.map(|i| i as u32)))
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

// Extracts the values of one primitive array type into `keys` in a single
// typed pass, converting each value to i64 with `convert`.
fn extract_keys<T>(
    col: &crate::Series,
    keys: &mut Vec<Option<i64>>,
    convert: impl Fn(T::Native) -> i64,
) -> Result<(), crate::error::RusticFramesError>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Copy,
{
    use arrow::array::PrimitiveArray;
    let arr = col
        .as_primitive::<PrimitiveArray<T>>()
        .ok_or_else(|| expected_array("primitive array"))?;
    for i in 0..col.len() {
        keys.push(if arr.is_valid(i) {
            Some(convert(arr.value(i)))
        } else {
            None
        });
    }
    Ok(())
}

/// Extracts a column's values as `Option<i64>` keys in one typed pass.
///
/// Used by join and groupby operations so the dtype dispatch and downcast
/// happen once per column instead of once per row. Float keys use their raw
/// IEEE 754 bits reinterpreted as `i64`, which is collision-free: two
/// distinct float values always produce distinct keys. Negative zero (-0.0)
/// is normalized to positive zero so `-0.0 == +0.0` in keys. Distinct NaN
/// encodings remain distinct keys.
pub(crate) fn numeric_keys(
    col: &crate::Series,
) -> Result<Vec<Option<i64>>, crate::error::RusticFramesError> {
    use arrow::datatypes::{
        DataType, Date32Type, Date64Type, Float32Type, Float64Type, Int32Type, Int64Type,
        TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType,
    };

    let mut keys = Vec::with_capacity(col.len());
    match col.dtype() {
        DataType::Int32 => extract_keys::<Int32Type>(col, &mut keys, |v| v as i64)?,
        DataType::Int64 => extract_keys::<Int64Type>(col, &mut keys, |v| v)?,
        DataType::Date32 => extract_keys::<Date32Type>(col, &mut keys, |v| v as i64)?,
        DataType::Date64 => extract_keys::<Date64Type>(col, &mut keys, |v| v)?,
        DataType::Timestamp(unit, _) => match unit {
            arrow::datatypes::TimeUnit::Second => {
                extract_keys::<TimestampSecondType>(col, &mut keys, |v| v)?
            }
            arrow::datatypes::TimeUnit::Millisecond => {
                extract_keys::<TimestampMillisecondType>(col, &mut keys, |v| v)?
            }
            arrow::datatypes::TimeUnit::Microsecond => {
                extract_keys::<TimestampMicrosecondType>(col, &mut keys, |v| v)?
            }
            arrow::datatypes::TimeUnit::Nanosecond => {
                extract_keys::<TimestampNanosecondType>(col, &mut keys, |v| v)?
            }
        },
        DataType::Float64 => extract_keys::<Float64Type>(col, &mut keys, |v| {
            let bits = if v == 0.0 && v.is_sign_negative() {
                0u64
            } else {
                v.to_bits()
            };
            bits as i64
        })?,
        DataType::Float32 => extract_keys::<Float32Type>(col, &mut keys, |v| {
            let bits = if v == 0.0 && v.is_sign_negative() {
                0u32
            } else {
                v.to_bits()
            };
            u64::from(bits) as i64
        })?,
        DataType::Boolean => {
            // BooleanArray is not a PrimitiveArray, so it is handled inline.
            let arr = col
                .as_primitive::<arrow::array::BooleanArray>()
                .ok_or_else(|| expected_array("BooleanArray"))?;
            for i in 0..col.len() {
                keys.push(if arr.is_valid(i) {
                    Some(arr.value(i) as i64)
                } else {
                    None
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
