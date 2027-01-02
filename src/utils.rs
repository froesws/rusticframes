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
pub(crate) const PAR_MIN_LEN: usize = 65_536;

/// `f` over each of `items`, one task each with the `rayon` feature when
/// `parallel`, results in the items' order. Every item runs, whatever the
/// others give: when `f` returns a `Result` or an `Option`, collecting the
/// results finds the first failure in order, for any thread count.
pub(crate) fn par_map<T: Send, R: Send>(
    items: Vec<T>,
    parallel: bool,
    f: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    #[cfg(feature = "rayon")]
    if parallel {
        use rayon::prelude::*;
        return items.into_par_iter().map(&f).collect();
    }
    #[cfg(not(feature = "rayon"))]
    let _ = parallel;
    items.into_iter().map(f).collect()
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

#[allow(unused_imports)] // temporary: tests still import the key model from here
pub(crate) use crate::key_values::*;

#[cfg(test)]
mod tests;
