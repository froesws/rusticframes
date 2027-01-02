//! Per-group kernels: sums, extremes and the NaN handling that `agg`
//! shares between the whole-frame and the partial (streamed) paths.

use super::{AggExpr, AggKind};
use crate::dataframe::keys::Groups;
use crate::dtype::{unsupported, with_primitive_type};
use crate::kernels::agg::Elem;
use crate::{RusticFramesError, Series};
use arrow::array::{ArrayRef, PrimitiveArray};
use arrow::datatypes::{ArrowPrimitiveType, DataType, Float32Type, Float64Type};
use std::sync::Arc;

// Per-group sums of the valid values of a float column, accumulated in f64 in
// row order. With `skipna`, NaN values are skipped like nulls; otherwise they
// propagate.
//
// The first pass adds every valid value. NaN propagates through addition, so
// a group whose sum is not NaN holds no NaN, and when no group sum is NaN
// that pass is the answer: data without NaN costs one check per group.
// Otherwise, with `skipna`, `group_sums_skipnan` sums again.
pub(super) fn group_sums<T>(groups: &Groups, arr: &PrimitiveArray<T>, skipna: bool) -> Vec<f64>
where
    T: ArrowPrimitiveType,
    T::Native: Elem,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    groups.for_each_valid(arr, |g, row| sums[g] += values[row].to_f64());
    if skipna && has_nan(&sums) {
        return group_sums_skipnan(groups, arr).0;
    }
    sums
}

// Whether any of `sums` is NaN. A fold without early exit, so it compiles
// to vector compares: the check costs little even with a million groups.
fn has_nan(sums: &[f64]) -> bool {
    sums.iter().fold(false, |any, s| any | s.is_nan())
}

// Per-group sums and counts of the valid, non-NaN values. Every other value
// is added in the same order as in `group_sums`, and skipping a value is the
// same as adding `+0.0` to a sum that starts at `+0.0` (so is never `-0.0`):
// the sums are bit-identical to those of the column with every NaN made null.
fn group_sums_skipnan<T>(groups: &Groups, arr: &PrimitiveArray<T>) -> (Vec<f64>, Vec<usize>)
where
    T: ArrowPrimitiveType,
    T::Native: Elem,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    let mut counts = vec![0usize; groups.len()];
    groups.for_each_valid(arr, |g, row| {
        let v = values[row].to_f64();
        if !v.is_nan() {
            sums[g] += v;
            counts[g] += 1;
        }
    });
    (sums, counts)
}

// Exact per-group sums of the valid values of an integer column. `None`
// when a group total does not fit the result type `W` (`i64` for signed
// columns, `u64` for unsigned ones).
//
// When the largest magnitude in the column times the largest group size
// fits `W`, no partial total can overflow `W`, so the groups accumulate in
// `W` directly. Otherwise they accumulate in `i128`, where no partial total
// can overflow, so the row order never matters.
pub(super) fn group_sums_exact<T, W>(groups: &Groups, arr: &PrimitiveArray<T>) -> Option<Vec<W>>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128> + Into<W> + Copy,
    W: Copy + Default + std::ops::Add<Output = W> + TryFrom<i128>,
{
    let values = arr.values();
    let max_abs = values
        .iter()
        .map(|&v| Into::<i128>::into(v).unsigned_abs())
        .max()
        .unwrap_or(0);
    let max_count = groups.counts.iter().copied().max().unwrap_or(0) as u128;
    let bounded = max_abs
        .checked_mul(max_count)
        .and_then(|bound| i128::try_from(bound).ok())
        .is_some_and(|bound| W::try_from(bound).is_ok());
    if bounded {
        let mut sums = vec![W::default(); groups.len()];
        groups.for_each_valid(arr, |g, row| sums[g] = sums[g] + values[row].into());
        return Some(sums);
    }
    let mut sums = vec![0i128; groups.len()];
    groups.for_each_valid(arr, |g, row| sums[g] += Into::<i128>::into(values[row]));
    sums.into_iter().map(|s| W::try_from(s).ok()).collect()
}

// The per-group sums and counts of the valid values that `mean` divides,
// in f64, in row order, NaN skipped with `skipna` as in `group_sums`.
pub(super) fn group_sum_counts<T>(
    groups: &Groups,
    arr: &PrimitiveArray<T>,
    skipna: bool,
) -> (Vec<f64>, Vec<usize>)
where
    T: ArrowPrimitiveType,
    T::Native: Elem,
{
    let values = arr.values();
    let mut sums = vec![0.0f64; groups.len()];
    let mut counts = vec![0usize; groups.len()];
    groups.for_each_valid(arr, |g, row| {
        sums[g] += values[row].to_f64();
        counts[g] += 1;
    });
    if skipna && has_nan(&sums) {
        (sums, counts) = group_sums_skipnan(groups, arr);
    }
    (sums, counts)
}

// Row of the minimum (or maximum, with `is_max`) of each group among the
// valid rows of `arr`, compared by `value`, which gives `None` for a row to
// skip (NaN). A group without a value has `None`; ties keep the first row.
fn group_arg_extremes<V: PartialOrd + Copy>(
    groups: &Groups,
    arr: &dyn arrow::array::Array,
    is_max: bool,
    value: impl Fn(usize) -> Option<V>,
) -> Vec<Option<usize>> {
    let mut best: Vec<Option<(usize, V)>> = vec![None; groups.len()];
    groups.for_each_valid(arr, |g, row| {
        let Some(v) = value(row) else {
            return;
        };
        let better = match best[g] {
            None => true,
            Some((_, b)) => {
                if is_max {
                    v > b
                } else {
                    v < b
                }
            }
        };
        if better {
            best[g] = Some((row, v));
        }
    });
    best.into_iter().map(|b| b.map(|(row, _)| row)).collect()
}

// The winning row of each group for `min` or, with `is_max`, `max` of
// `column`: numbers, dates and timestamps by native value, booleans (false
// first) and strings (by bytes, which is code point order).
fn group_winners(
    groups: &Groups,
    column: &Series,
    is_max: bool,
) -> Result<Vec<Option<usize>>, RusticFramesError> {
    use arrow::array::{BooleanArray, StringArray};
    match column.dtype() {
        DataType::Boolean => {
            let a = column.downcast::<BooleanArray>()?;
            Ok(group_arg_extremes(groups, a, is_max, |row| {
                Some(a.value(row))
            }))
        }
        DataType::Utf8 => {
            let a = column.downcast::<StringArray>()?;
            Ok(group_arg_extremes(groups, a, is_max, |row| {
                Some(a.value(row))
            }))
        }
        dtype => with_primitive_type!(
            dtype,
            number | temporal,
            |T| {
                let a = column.primitive::<T>()?;
                let values = a.values();
                Ok(group_arg_extremes(groups, a, is_max, |row| {
                    let v = values[row];
                    (!v.is_nan()).then_some(v)
                }))
            },
            Err(unsupported(if is_max { "max()" } else { "min()" }, dtype))
        ),
    }
}

// The value of `column` in the row `group_winners` picks for each group,
// gathered with `take`, so it keeps the column's dtype (no `i64` precision
// loss, dates stay dates); null for a group without a valid value.
pub(super) fn group_extremes(
    groups: &Groups,
    column: &Series,
    is_max: bool,
) -> Result<ArrayRef, RusticFramesError> {
    let winners = group_winners(groups, column, is_max)?;
    let idx = crate::utils::opt_indices_to_u32(&winners)?;
    crate::utils::take_rows(column.data().as_ref(), &idx)
}

// The column `column` of an aggregate `agg`, with NaN for the nulls of a
// `min` or `max` of a float column, unless `all_missing_null`: a null there
// is a group without a value (the winners skip NaN and nulls), which
// pandas gives NaN. Other columns are returned as they are.
pub(super) fn with_nan_for_all_missing(column: Series, agg: &AggExpr) -> Series {
    use arrow::array::{Array, AsArray};
    fn fill<T: ArrowPrimitiveType>(a: &PrimitiveArray<T>, nan: T::Native) -> ArrayRef {
        let values = a.values();
        Arc::new(PrimitiveArray::<T>::from_iter_values(
            (0..a.len()).map(|i| if a.is_null(i) { nan } else { values[i] }),
        ))
    }
    if !matches!(agg.kind, AggKind::Min | AggKind::Max)
        || agg.options.all_missing_null
        || column.data().null_count() == 0
    {
        return column;
    }
    let data = match column.dtype() {
        DataType::Float32 => fill(
            column.data().as_ref().as_primitive::<Float32Type>(),
            f32::NAN,
        ),
        DataType::Float64 => fill(
            column.data().as_ref().as_primitive::<Float64Type>(),
            f64::NAN,
        ),
        _ => return column,
    };
    column.with_data(data)
}

// `keys` with every NaN turned into null, for float arrays that hold a NaN;
// `None` when there is nothing to change.
pub(super) fn nan_as_null(keys: &arrow::array::ArrayRef) -> Option<arrow::array::ArrayRef> {
    use arrow::array::{Array, AsArray};
    use arrow::buffer::{BooleanBuffer, NullBuffer};
    fn convert<T: ArrowPrimitiveType>(
        a: &PrimitiveArray<T>,
        is_nan: fn(T::Native) -> bool,
    ) -> Option<arrow::array::ArrayRef> {
        let values = a.values();
        if !values.iter().any(|&v| is_nan(v)) {
            return None;
        }
        let not_nan = BooleanBuffer::collect_bool(values.len(), |i| !is_nan(values[i]));
        let nulls = NullBuffer::union(a.nulls(), Some(&NullBuffer::new(not_nan)));
        Some(Arc::new(PrimitiveArray::<T>::new(values.clone(), nulls)))
    }
    match keys.data_type() {
        DataType::Float32 => convert(keys.as_primitive::<Float32Type>(), f32::is_nan),
        DataType::Float64 => convert(keys.as_primitive::<Float64Type>(), f64::is_nan),
        _ => None,
    }
}
