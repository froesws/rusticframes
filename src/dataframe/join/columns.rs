//! Step 3 of a join: the output columns gathered from the row pairs, the
//! outer key overlay and the names of the right-side columns.

use super::{JoinOptions, JoinType};
use crate::dataframe::sort::ascending_order;
use crate::dtype::{common_numeric_type, is_integer};
use crate::utils::{indices_to_u32, take_rows};
use crate::{DataFrame, RusticFramesError, Series, SortOptions};
use arrow::array::{Array, AsArray, UInt32Array};
use arrow::datatypes::DataType;

// Returns a deduplicated column name for a right-side join column. Appends
// `_right` if the name already exists in the left DataFrame or in a right
// column emitted earlier, incrementing a numeric suffix (`_right2`, ...)
// until unique. This convention is chosen over `_x`/`_y` suffixes for
// clarity in join results.
fn right_column_name(left_names: &[&str], emitted_right: &[String], right_name: &str) -> String {
    let exists = |name: &str| left_names.contains(&name) || emitted_right.iter().any(|n| n == name);
    if !exists(right_name) {
        return right_name.to_string();
    }
    let mut suffix: usize = 2;
    let mut candidate = format!("{}_right", right_name);
    while exists(&candidate) {
        candidate = format!("{}_right{}", right_name, suffix);
        suffix += 1;
    }
    candidate
}

// Common output type for an outer-join key column whose two sides have
// different (but join-compatible) types. Two integers give the numeric
// promotion's type, except that a signed/`UInt64` mix goes to `Int64`
// (values that do not fit make the cast fail rather than wrap), so that an
// integer key stays one; any float side gives `Float64`, also where the
// promotion stops at `Float32`. Temporal keys with the same unit but
// different timezones keep the left type.
fn common_key_type(left: &DataType, right: &DataType) -> DataType {
    if left == right {
        return left.clone();
    }
    match common_numeric_type(left, right) {
        None => left.clone(),
        Some(common) if is_integer(&common) => common,
        Some(_) if is_integer(left) && is_integer(right) => DataType::Int64,
        Some(_) => DataType::Float64,
    }
}

// For outer joins, overlays right-key values onto the left key column for
// right-only rows (`left_present` is false there). The zip kernel keeps the
// left value where `left_present` and takes the right one otherwise; a
// matched row keeps its left key even when that is null (a null key can
// match a NaN one). When the key types differ
// (e.g. Int32 vs Int64), both sides are first cast to a common type.
fn overlay_outer_key(
    new_columns: &mut [Series],
    key_pos: usize,
    left_on: &str,
    right_key: &Series,
    right_idx_array: &arrow::array::UInt32Array,
    left_present: &arrow::array::BooleanArray,
) -> Result<(), RusticFramesError> {
    let left_taken = new_columns[key_pos].data();
    let right_taken = take_rows(right_key.data().as_ref(), right_idx_array)?;
    let target = common_key_type(left_taken.data_type(), right_taken.data_type());
    let strict = arrow::compute::CastOptions {
        safe: false,
        ..Default::default()
    };
    let cast = |a: &arrow::array::ArrayRef| -> Result<arrow::array::ArrayRef, RusticFramesError> {
        if a.data_type() == &target {
            Ok(a.clone())
        } else if let (DataType::Timestamp(u1, _), DataType::Timestamp(u2, _)) =
            (a.data_type(), &target)
            && u1 == u2
        {
            // Same unit, different timezone: identical UTC values, so only
            // the type label changes (a cast would need tz parsing).
            let data = a
                .to_data()
                .into_builder()
                .data_type(target.clone())
                .build()?;
            Ok(arrow::array::make_array(data))
        } else {
            Ok(arrow::compute::cast_with_options(a, &target, &strict)?)
        }
    };
    let left_taken = &cast(left_taken)?;
    let right_taken = cast(&right_taken)?;
    let overlaid = arrow::compute::kernels::zip::zip(left_present, left_taken, &right_taken)?;
    new_columns[key_pos] = new_columns[key_pos].derived(left_on, overlaid);
    Ok(())
}

// Appends the right-side columns (excluding the key columns), renaming
// collisions with `_right`.
fn append_right_columns(
    right: &DataFrame,
    right_on: &[&str],
    left_names: &[&str],
    right_idx_array: &arrow::array::UInt32Array,
    new_columns: &mut Vec<Series>,
) -> Result<(), RusticFramesError> {
    let kept: Vec<&Series> = right
        .columns()
        .iter()
        .filter(|col| !right_on.contains(&col.name()))
        .collect();
    let taken = crate::utils::map_columns(&kept, right_idx_array.len(), |a| {
        take_rows(a, right_idx_array)
    })?;
    let mut emitted_right: Vec<String> = Vec::with_capacity(taken.len());
    for built in taken {
        let out_name = right_column_name(left_names, &emitted_right, built.name());
        emitted_right.push(out_name.clone());
        new_columns.push(built.derived(&out_name, built.data().clone()));
    }
    Ok(())
}

// Step 3 of `join_impl` for an outer join whose rows are sorted by key: the
// joined frame of the row pairs `lefts` and `rights` (in the order of step
// 2) in pandas' order. That is by the joined key columns, the first one
// first, each ascending with its missing keys last, but first in a timestamp
// column (pandas sorts `datetime64` keys as integers, and NaT is the
// smallest one). Pairs with equal keys keep their order: left rows in order,
// each with its right rows in theirs.
//
// The pairs are put in order once the key columns are joined, so the other
// columns are gathered once.
pub(super) fn sorted_outer_columns(
    left: &DataFrame,
    right: &DataFrame,
    (left_on, right_on): (&[&str], &[&str]),
    options: JoinOptions,
    mut lefts: UInt32Array,
    mut rights: UInt32Array,
) -> Result<DataFrame, RusticFramesError> {
    let rows = lefts.len();
    if rows >= u32::MAX as usize {
        return Err(RusticFramesError::IndexOutOfBounds(rows));
    }
    let only = |df: &DataFrame, names: &[&str]| {
        let columns = names.iter().map(|name| df.column(name).cloned());
        DataFrame::new(columns.collect::<Result<_, _>>()?)
    };
    let (left_keys, right_keys) = (only(left, left_on)?, only(right, right_on)?);
    let how = JoinType::Outer;
    let mut keys = join_columns(
        &left_keys,
        &right_keys,
        left_on,
        right_on,
        how,
        &lefts,
        &rights,
    )?;
    let by: Vec<(&Series, SortOptions)> = (keys.columns().iter())
        .map(|key| {
            let nulls_last = !matches!(key.dtype(), DataType::Timestamp(..));
            let missing = SortOptions::new().nulls_last(nulls_last);
            (key, missing.nan_is_null(options.nan_is_null))
        })
        .collect();
    let order = ascending_order(&by, rows)?;
    if !order.is_sorted() {
        let order = indices_to_u32(&order)?;
        keys = keys.take(&order)?;
        for side in [&mut lefts, &mut rights] {
            let sorted = arrow::compute::take(side, &order, None)?;
            *side = sorted.as_primitive().clone();
        }
    }
    // As a left join, which leaves the key columns to the left side's.
    let how = JoinType::Left;
    let mut joined = join_columns(left, right, left_on, right_on, how, &lefts, &rights)?;
    for column in &mut joined.columns {
        if let Some(i) = left_on.iter().position(|name| *name == column.name()) {
            *column = keys.columns()[i].clone();
        }
    }
    Ok(joined)
}

// Step 3 of `join_impl`: the joined frame whose i-th row joins left
// row `left_idx[i]` (none when null: a right-only row of an outer join)
// with right row `right_idx[i]` (none when null). The keys must have been
// checked as `check_keys` checks them.
pub(super) fn join_columns(
    left: &DataFrame,
    right: &DataFrame,
    left_on: &[&str],
    right_on: &[&str],
    join_type: JoinType,
    left_idx_array: &arrow::array::UInt32Array,
    right_idx_array: &arrow::array::UInt32Array,
) -> Result<DataFrame, RusticFramesError> {
    let left_names = left.column_names();
    let mut new_columns: Vec<Series> =
        Vec::with_capacity(left.columns().len() + right.columns().len());

    new_columns.extend(left.take(left_idx_array)?.columns);

    if join_type == JoinType::Outer {
        let left_present: arrow::array::BooleanArray = (0..left_idx_array.len())
            .map(|i| Some(left_idx_array.is_valid(i)))
            .collect();
        for (&left_name, &right_name) in left_on.iter().zip(right_on) {
            let key_pos = left
                .columns()
                .iter()
                .position(|c| c.name() == left_name)
                .ok_or_else(|| RusticFramesError::ColumnNotFound(left_name.to_string()))?;
            overlay_outer_key(
                &mut new_columns,
                key_pos,
                left_name,
                right.column(right_name)?,
                right_idx_array,
                &left_present,
            )?;
        }
    }

    append_right_columns(
        right,
        right_on,
        &left_names,
        right_idx_array,
        &mut new_columns,
    )?;

    DataFrame::new(new_columns)
}
