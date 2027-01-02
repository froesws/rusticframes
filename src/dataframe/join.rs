//! Join operations for `DataFrame`.
//!
//! Supports inner, left, and outer joins on one key column per side, or on
//! several (`join_inner_on`, `join_left_on`, `join_outer_on`: the i-th left
//! key is compared with the i-th right key, and rows match when every pair
//! matches). Colliding column names are automatically renamed with a `_right` suffix.
//!
//! Both key columns must belong to the same key domain: strings, numbers
//! (any integer or float width), booleans, or one exact temporal type
//! (`Date32`, `Date64`, or `Timestamp` with the same unit; the timezone is
//! ignored since timestamps are stored in UTC). Any other combination
//! returns a [`RusticFramesError::TypeMismatch`]; cast one side first.
//!
//! Numeric keys compare by exact value (see `utils::numeric_keys`):
//! `Int32 1`, `Int64 1`, and `Float64 1.0` match each other, NaN matches
//! NaN, and integers never lose precision (IDs above 2^53 stay distinct).
//!
//! A missing key matches a missing key on the other side, as in pandas
//! `merge` (which merges None with None and NaN with NaN). In a float key
//! column null and NaN are the same missing value, so they match each
//! other; they never match a number. With several keys this applies to each
//! key column separately: a row matches when, in every key column, both keys
//! are equal or both are missing. Left and outer joins still keep rows
//! without a match.
//!
//! Inner and left joins give the left rows in order, each with its matching
//! right rows in theirs. Outer joins sort their rows by key, as pandas does
//! (see [`DataFrame::join_outer`]).
//!
//! [`JoinOptions`] (with the `join_*_with` methods) changes this:
//! `nulls_equal: false` makes a null key match nothing, and
//! `nan_is_null: false` makes NaN a value that matches only NaN.
//! `sort_outer: false` leaves an outer join's rows unsorted.
//!
//! # Examples
//!
//! ```
//! use rusticframes::DataFrame;
//! use rusticframes::Series;
//!
//! let left = DataFrame::new(vec![
//!     Series::from("id", vec![1i32, 2, 3]),
//!     Series::from("name", vec!["a", "b", "c"]),
//! ]).unwrap();
//!
//! let right = DataFrame::new(vec![
//!     Series::from("id", vec![1i32, 2, 4]),
//!     Series::from("score", vec![10i32, 20, 40]),
//! ]).unwrap();
//!
//! let joined = left.join_inner(&right, "id", "id").unwrap();
//! assert_eq!(joined.shape(), (2, 3)); // id, name, score
//! ```
pub(crate) mod build;

use super::sort::ascending_order;
use crate::utils::{KeyColumn, KeyDomain, NA_KEY, indices_to_u32, key_domain, nan_key, take_rows};
use crate::{DataFrame, RusticFramesError, Series, SortOptions};
use arrow::array::{Array, AsArray, UInt32Array};
use arrow::datatypes::DataType;
use build::{JoinBuild, RowPairs};

/// Options for [`DataFrame::join_inner_with`], [`DataFrame::join_left_with`]
/// and [`DataFrame::join_outer_with`].
///
/// The default is pandas `merge`: missing keys match each other, NaN is the
/// same missing value as null, and outer joins are sorted by key.
///
/// Build it with [`JoinOptions::new`] (or `default()`) and one method per
/// field; the methods are `const`, so options can be constants.
///
/// # Examples
///
/// ```
/// use rusticframes::JoinOptions;
///
/// const STRICT: JoinOptions = JoinOptions::new().nulls_equal(false).nan_is_null(false);
/// assert!(!STRICT.nulls_equal && !STRICT.nan_is_null);
/// assert_eq!(JoinOptions::new(), JoinOptions::default());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct JoinOptions {
    /// A null key matches the null keys of the other side (the default).
    /// When `false` a null key matches nothing, not even another null; left
    /// and outer joins still keep the unmatched rows.
    pub nulls_equal: bool,
    /// Treat NaN in float key columns as null (the default): it follows the
    /// `nulls_equal` rule, so it matches null and NaN, or nothing. When
    /// `false`, NaN is a value: it matches NaN and never matches null.
    pub nan_is_null: bool,
    /// Sort the rows of an outer join by their keys (the default), as pandas
    /// `merge(how="outer")` does; see [`DataFrame::join_outer`] for the exact
    /// order. When `false` they come in the order the join finds them, which
    /// is cheaper: the left rows in order, each with its matching right rows
    /// in theirs, then the right rows without a match in theirs. Inner and
    /// left joins ignore it: they always keep the left rows' order.
    pub sort_outer: bool,
}

impl Default for JoinOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl JoinOptions {
    /// The default options (pandas' behaviour); the same as
    /// [`JoinOptions::default`].
    #[must_use]
    pub const fn new() -> Self {
        JoinOptions {
            nulls_equal: true,
            nan_is_null: true,
            sort_outer: true,
        }
    }

    /// Sets [`JoinOptions::nulls_equal`]: whether a missing key matches the
    /// missing keys of the other side (`true`, the default, as in pandas).
    #[must_use]
    pub const fn nulls_equal(mut self, nulls_equal: bool) -> Self {
        self.nulls_equal = nulls_equal;
        self
    }

    /// Sets [`JoinOptions::nan_is_null`]: treat NaN keys as missing (`true`,
    /// the default) or as a value that only matches NaN (`false`).
    #[must_use]
    pub const fn nan_is_null(mut self, nan_is_null: bool) -> Self {
        self.nan_is_null = nan_is_null;
        self
    }

    /// Sets [`JoinOptions::sort_outer`]: sort an outer join's rows by their
    /// keys (`true`, the default, as in pandas) or leave them in the order of
    /// the left rows, then of the unmatched right rows (`false`).
    #[must_use]
    pub const fn sort_outer(mut self, sort_outer: bool) -> Self {
        self.sort_outer = sort_outer;
        self
    }
}

/// Which rows a join keeps: the three join methods, and the kind of a lazy
/// join node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinType {
    /// Matched rows only.
    Inner,
    /// Every row of both sides.
    Outer,
    /// Every left row.
    Left,
}

impl JoinType {
    /// The kind as `explain` prints it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            JoinType::Inner => "INNER",
            JoinType::Left => "LEFT",
            JoinType::Outer => "OUTER",
        }
    }
}

// Stable counting sort of `(bucket, value)` entries: returns `offsets` and
// `values` such that `values[offsets[b]..offsets[b + 1]]` are the values of
// bucket `b` in the order `entries` yields them. `counts[b]` must be the
// number of entries of bucket `b`; its buffer becomes the write cursors.
fn bucket(
    mut counts: Vec<usize>,
    entries: impl Iterator<Item = (usize, u32)>,
) -> (Vec<usize>, Vec<u32>) {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0);
    let mut total = 0;
    for c in &mut counts {
        let n = *c;
        *c = total;
        total += n;
        offsets.push(total);
    }
    let mut cursor = counts;
    let mut values = vec![0u32; total];
    for (b, value) in entries {
        let c = &mut cursor[b];
        values[*c] = value;
        *c += 1;
    }
    (offsets, values)
}

// The keys of one join column. In numeric keys, NaN becomes null when
// `nan_is_null`; then nulls become one `NA_KEY` when `nulls_equal` (so they
// match each other and nothing else) and stay `None`, which matches nothing,
// otherwise. String nulls are handled by `JoinBuild`.
fn join_keys(col: &Series, options: JoinOptions) -> Result<KeyColumn<'_>, RusticFramesError> {
    Ok(match KeyColumn::from_series(col)? {
        // Only float columns hold NaN keys, and only nulls become `NA_KEY`:
        // integer keys without nulls skip the rewrite pass.
        KeyColumn::Num(keys)
            if !(options.nan_is_null && col.dtype().is_floating())
                && !(options.nulls_equal && col.data().null_count() > 0) =>
        {
            KeyColumn::Num(keys)
        }
        KeyColumn::Num(mut keys) => {
            let nan = nan_key();
            for key in &mut keys {
                if options.nan_is_null && *key == Some(nan) {
                    *key = None;
                }
                if options.nulls_equal && key.is_none() {
                    *key = Some(NA_KEY);
                }
            }
            KeyColumn::Num(keys)
        }
        str_keys => str_keys,
    })
}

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

// A join builds its left side, not its right side, when the right side
// has more than `SWAP_RATIO` times as many rows.
pub(crate) const SWAP_RATIO: usize = 2;

// The row pairs of an inner or left join from `build`, a build of its
// left side (of `left_len` rows) probed with its right side `right`.
// Probing yields the pairs in right-row order; a counting sort by left row
// (stable, so each left row's right rows stay ascending) gives exactly the
// pairs of the unswapped join: left-row order, right rows ascending within
// a left row, and no right row for an unmatched left row of a left join.
fn swapped_pairs(
    build: &JoinBuild,
    right: &DataFrame,
    left_len: usize,
    join_type: JoinType,
) -> Result<RowPairs, RusticFramesError> {
    debug_assert!(join_type != JoinType::Outer);
    // Right rows in `lefts`, the left rows they match in `rights`.
    let pairs = probe_blocks(build, right)?;
    let mut counts = vec![0usize; left_len];
    for &l in &pairs.rights {
        counts[l as usize] += 1;
    }
    let entries = pairs.rights.iter().zip(&pairs.lefts);
    let (starts, sorted_rights) = bucket(counts, entries.map(|(&l, &r)| (l as usize, r)));
    let keep_unmatched = join_type == JoinType::Left;
    Ok(RowPairs::collect(left_len, keep_unmatched, |l| {
        &sorted_rights[starts[l]..starts[l + 1]]
    }))
}

// Common output type for an outer-join key column whose two sides have
// different (but join-compatible) types. Integers widen to the smallest
// type holding both sides; a signed/`UInt64` mix goes to `Int64` (values
// that do not fit make the cast fail rather than wrap); any float side
// gives `Float64`. Temporal keys with the same unit but different timezones
// keep the left type.
fn common_key_type(left: &DataType, right: &DataType) -> DataType {
    use DataType::*;
    if left == right {
        return left.clone();
    }
    // (is_signed, bit width) for integer types.
    let int_info = |t: &DataType| match t {
        Int8 => Some((true, 8)),
        Int16 => Some((true, 16)),
        Int32 => Some((true, 32)),
        Int64 => Some((true, 64)),
        UInt8 => Some((false, 8)),
        UInt16 => Some((false, 16)),
        UInt32 => Some((false, 32)),
        UInt64 => Some((false, 64)),
        _ => None,
    };
    match (int_info(left), int_info(right)) {
        (Some((ls, lw)), Some((rs, rw))) => {
            let signed = ls || rs;
            // An unsigned side needs one extra bit when stored as signed.
            let need = |s: bool, w: u32| if signed && !s { w * 2 } else { w };
            let width = need(ls, lw).max(need(rs, rw));
            match (signed, width) {
                (true, 8) => Int8,
                (true, 16) => Int16,
                (true, 32) => Int32,
                (true, _) => Int64,
                (false, 8) => UInt8,
                (false, 16) => UInt16,
                (false, 32) => UInt32,
                (false, _) => UInt64,
            }
        }
        (None, None) if !left.is_numeric() => left.clone(),
        _ => Float64,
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

// Checks the key names of a join: as many on each side, at least one, and
// none twice on a side (the left side first). The first of
// [`check_keys`]' checks, for a build that does not know its left side.
fn check_key_names(left_on: &[&str], right_on: &[&str]) -> Result<(), RusticFramesError> {
    if left_on.is_empty() || left_on.len() != right_on.len() {
        return Err(RusticFramesError::OperationNotSupported(format!(
            "join needs the same non-zero number of keys on both sides, got {} and {}",
            left_on.len(),
            right_on.len()
        )));
    }
    for (side, names) in [("left", left_on), ("right", right_on)] {
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(RusticFramesError::OperationNotSupported(format!(
                    "join got {side} key column {name:?} twice"
                )));
            }
        }
    }
    Ok(())
}

// Checks the keys of a join of `left` with `right` on `left_on` and
// `right_on` and returns the key column pairs. The first problem is the
// error: the names (`check_key_names`), then each pair in order: its left
// column, its right column and their key domain; then, with several keys,
// the rows of both sides together.
fn check_keys<'l, 'r>(
    left: &'l DataFrame,
    right: &'r DataFrame,
    left_on: &[&str],
    right_on: &[&str],
) -> Result<Vec<(&'l Series, &'r Series)>, RusticFramesError> {
    check_key_names(left_on, right_on)?;
    let mut pairs = Vec::with_capacity(left_on.len());
    for (&l, &r) in left_on.iter().zip(right_on) {
        let (left_col, right_col) = (left.column(l)?, right.column(r)?);
        // Keys must belong to the same domain. Mixing e.g. Utf8 with
        // numbers, or Date32 (days) with Timestamp (raw units), would
        // otherwise produce empty or silently wrong matches.
        let left_domain = key_domain(left_col.dtype());
        if left_domain == KeyDomain::Unsupported || left_domain != key_domain(right_col.dtype()) {
            return Err(RusticFramesError::TypeMismatch(format!(
                "incompatible join keys: left {:?} vs right {:?} (cast one side to a common type first)",
                left_col.dtype(),
                right_col.dtype()
            )));
        }
        pairs.push((left_col, right_col));
    }
    let rows = left.shape().0 + right.shape().0;
    if pairs.len() > 1 && rows >= u32::MAX as usize {
        return Err(RusticFramesError::OperationNotSupported(format!(
            "multi-column joins support fewer than {} rows in total, got {rows}",
            u32::MAX
        )));
    }
    Ok(pairs)
}

// Core join engine: pairs matching rows from two DataFrames according to the
// join type and builds the joined columns from the pairs.
//
// 1. Check the keys (`check_keys`).
// 2. Build the right side (`JoinBuild`) and probe it with the left side in
//    blocks: each left row with its matching right rows, in right-row
//    order, or, for Left/Outer, with none. For Outer, then the right rows
//    nothing matched, with no left row. For Inner/Left joins whose right
//    side is more than `SWAP_RATIO` times longer, build the left side
//    instead, probe it with the right side and sort the pairs back into
//    this order (`swapped_pairs`).
// 3. Take the columns (`join_columns`): left columns (null without a left
//    row), outer key overlay, right columns renamed on collision. An outer
//    join is first put in key order, unless `sort_outer` is off
//    (`sorted_outer_columns`).
//
// Complexity: O(L + R) to build and probe, plus O(output), plus the sort of
// an outer join's rows. Memory:
// proportional to the output row count.
fn join_impl(
    left: &DataFrame,
    right: &DataFrame,
    left_on: &[&str],
    right_on: &[&str],
    join_type: JoinType,
    options: JoinOptions,
) -> Result<DataFrame, RusticFramesError> {
    check_keys(left, right, left_on, right_on)?;
    let (left_len, right_len) = (left.shape().0, right.shape().0);
    // Row indices are `u32`, and `u32::MAX` is no row in a build (which
    // also checks its own side).
    for rows in [left_len, right_len] {
        if rows >= u32::MAX as usize {
            return Err(RusticFramesError::IndexOutOfBounds(rows));
        }
    }

    // The right side is built (`JoinBuild`) and the left side probes it,
    // or, for inner and left joins with a much longer right side, the left
    // side is built and the right side probes it (the matching relation is
    // symmetric; `swapped_pairs` restores the output order).
    let swap = join_type != JoinType::Outer && right_len / SWAP_RATIO > left_len;
    let (left_idx_array, right_idx_array) = if swap {
        let room = build::room(right_len);
        let how = JoinType::Inner;
        let build = JoinBuild::with_room(left, right_on, left_on, how, options, room)?;
        swapped_pairs(&build, right, left_len, join_type)?.into_arrays()
    } else {
        let room = build::room(left_len);
        let build = JoinBuild::with_room(right, left_on, right_on, join_type, options, room)?;
        let pairs = probe_blocks(&build, left)?;
        match join_type {
            JoinType::Outer => pairs.with_unmatched(build.unmatched_rows()),
            _ => pairs.into_arrays(),
        }
    };
    if join_type == JoinType::Outer && options.sort_outer {
        let on = (left_on, right_on);
        return sorted_outer_columns(left, right, on, options, left_idx_array, right_idx_array);
    }
    join_columns(
        left,
        right,
        left_on,
        right_on,
        join_type,
        &left_idx_array,
        &right_idx_array,
    )
}

// The row pairs of the left side `left` against `build`, probed in blocks
// of `kernels::BLOCK` rows (`kernels::map_blocks`: in parallel with the
// `rayon` feature past `PAR_MIN_LEN` rows) and stacked in block order, so
// they do not depend on the number of threads.
fn probe_blocks(build: &JoinBuild, left: &DataFrame) -> Result<RowPairs, RusticFramesError> {
    let len = left.shape().0;
    let parts = crate::kernels::map_blocks(len, |rows| {
        if rows.len() == len {
            return Ok((0, build.pairs(left)?));
        }
        let columns = left
            .columns()
            .iter()
            .map(|s| s.with_data(s.data().slice(rows.start, rows.len())))
            .collect();
        let part = DataFrame::new(columns)?;
        Ok((rows.start, build.pairs(&part)?))
    });
    Ok(RowPairs::stack(
        parts
            .into_iter()
            .collect::<Result<_, RusticFramesError>>()?,
    ))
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
fn sorted_outer_columns(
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
fn join_columns(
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

impl DataFrame {
    /// Inner join: returns only rows where the join key matches in both DataFrames.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("id", vec![1i32, 2, 3]),
    ///     Series::from("name", vec!["a", "b", "c"]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("id", vec![1i32, 2]),
    ///     Series::from("val", vec![10i32, 20]),
    /// ]).unwrap();
    /// let joined = left.join_inner(&right, "id", "id").unwrap();
    /// assert_eq!(joined.shape(), (2, 3));
    /// ```
    pub fn join_inner(
        &self,
        other: &DataFrame,
        left_on: &str,
        right_on: &str,
    ) -> Result<DataFrame, RusticFramesError> {
        self.join_inner_on(other, &[left_on], &[right_on])
    }

    /// Outer join: returns all rows from both DataFrames, sorted by key.
    ///
    /// The order is that of pandas `merge(how="outer")`: ascending by the
    /// joined key columns, the first one first. Strings compare by code
    /// point, `false` comes before `true` and `-0.0` ties with `0.0`. Rows
    /// with equal keys keep the order of the left rows, each with its
    /// matching right rows in theirs. Missing keys (null, and NaN in float
    /// columns) come last, but first in a timestamp key column, as pandas
    /// sorts NaT before every `datetime64`; dates, which are Python objects
    /// in pandas, have them last.
    ///
    /// An integer key column joined with a float one is sorted as the
    /// `Float64` column it becomes, so integers above 2^53 that round to one
    /// value tie.
    ///
    /// [`DataFrame::join_outer_with`] with [`JoinOptions::sort_outer`] off
    /// skips the sort, which makes the join take about 2x as long for
    /// single numeric keys, up to about 2.5x for strings and about 3.5x for
    /// two keys (1M rows probing 500k, 1.29M rows out). The rows are then
    /// the left ones in order, and the unmatched right ones.
    ///
    /// # Errors
    ///
    /// A sorted outer join whose output reaches `u32::MAX` rows returns
    /// [`RusticFramesError::IndexOutOfBounds`], as its sort uses `u32` row
    /// numbers; with `sort_outer` off there is no limit on the output's
    /// length (each input must still have fewer than `u32::MAX` rows).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("id", vec![1i32, 2]),
    ///     Series::from("name", vec!["a", "b"]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("id", vec![2i32, 3]),
    ///     Series::from("val", vec![20i32, 30]),
    /// ]).unwrap();
    /// let joined = left.join_outer(&right, "id", "id").unwrap();
    /// assert_eq!(joined.shape(), (3, 3));
    ///
    /// // The rows are in key order, whichever side they come from.
    /// let other = DataFrame::new(vec![Series::from("id", vec![3i32, 0, 1])]).unwrap();
    /// let joined = left.join_outer(&other, "id", "id").unwrap();
    /// let ids: Vec<_> = (0..4).map(|i| joined.row(i).unwrap()[0].clone()).collect();
    /// assert_eq!(ids, ["0", "1", "2", "3"]);
    /// ```
    pub fn join_outer(
        &self,
        other: &DataFrame,
        left_on: &str,
        right_on: &str,
    ) -> Result<DataFrame, RusticFramesError> {
        self.join_outer_on(other, &[left_on], &[right_on])
    }

    /// Left join: returns all rows from the left DataFrame.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("id", vec![1i32, 2, 3]),
    ///     Series::from("name", vec!["a", "b", "c"]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("id", vec![1i32, 3]),
    ///     Series::from("val", vec![10i32, 30]),
    /// ]).unwrap();
    /// let joined = left.join_left(&right, "id", "id").unwrap();
    /// assert_eq!(joined.shape(), (3, 3));
    /// ```
    pub fn join_left(
        &self,
        other: &DataFrame,
        left_on: &str,
        right_on: &str,
    ) -> Result<DataFrame, RusticFramesError> {
        self.join_left_on(other, &[left_on], &[right_on])
    }

    /// Inner join on several key columns per side.
    ///
    /// `left_on[i]` is compared with `right_on[i]`; a row pair matches when
    /// every pair of keys matches. The slices must have the same non-empty
    /// length and must not repeat a column on either side (otherwise
    /// [`RusticFramesError::OperationNotSupported`] is returned), and each pair follows the
    /// single-key rules: same key domain or a
    /// [`RusticFramesError::TypeMismatch`], numeric keys compared by exact
    /// value across widths, and a missing key (null, or NaN in a float column)
    /// matching a missing key in the same key column, as in pandas `merge`.
    /// Output layout, `_right`
    /// renaming and row order are those of [`DataFrame::join_inner`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 1, 2]),
    ///     Series::from("b", vec!["x", "y", "x"]),
    ///     Series::from("l", vec![10i32, 20, 30]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 2]),
    ///     Series::from("b", vec!["x", "y"]),
    ///     Series::from("r", vec![100i32, 200]),
    /// ]).unwrap();
    /// let joined = left.join_inner_on(&right, &["a", "b"], &["a", "b"]).unwrap();
    /// assert_eq!(joined.shape(), (1, 4)); // a, b, l, r
    /// ```
    pub fn join_inner_on(
        &self,
        right: &DataFrame,
        left_on: &[&str],
        right_on: &[&str],
    ) -> Result<DataFrame, RusticFramesError> {
        self.join_inner_with(right, left_on, right_on, JoinOptions::default())
    }

    /// Inner join on several key columns per side, with [`JoinOptions`].
    ///
    /// [`DataFrame::join_inner_on`] is this with `JoinOptions::default()`.
    /// With `nulls_equal: false` a null key matches nothing; with
    /// `nan_is_null: false` NaN is a value that matches NaN and never null.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, JoinOptions, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("k", vec![Some(1i32), None]),
    ///     Series::from("l", vec![10i32, 20]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("k", vec![None, Some(1i32)]),
    ///     Series::from("r", vec![100i32, 200]),
    /// ]).unwrap();
    /// let default = left.join_inner_with(&right, &["k"], &["k"], JoinOptions::default()).unwrap();
    /// assert_eq!(default.shape().0, 2); // 1 matches 1, null matches null
    /// let strict = JoinOptions::new().nulls_equal(false);
    /// let joined = left.join_inner_with(&right, &["k"], &["k"], strict).unwrap();
    /// assert_eq!(joined.shape().0, 1);
    /// ```
    pub fn join_inner_with(
        &self,
        right: &DataFrame,
        left_on: &[&str],
        right_on: &[&str],
        options: JoinOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        join_impl(self, right, left_on, right_on, JoinType::Inner, options)
    }

    /// Left join on several key columns per side; see
    /// [`DataFrame::join_inner_on`] for the key rules and
    /// [`DataFrame::join_left`] for the output layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 1, 2]),
    ///     Series::from("b", vec!["x", "y", "x"]),
    ///     Series::from("l", vec![10i32, 20, 30]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 2]),
    ///     Series::from("b", vec!["x", "y"]),
    ///     Series::from("r", vec![100i32, 200]),
    /// ]).unwrap();
    /// let joined = left.join_left_on(&right, &["a", "b"], &["a", "b"]).unwrap();
    /// assert_eq!(joined.shape(), (3, 4)); // a, b, l, r
    /// ```
    pub fn join_left_on(
        &self,
        right: &DataFrame,
        left_on: &[&str],
        right_on: &[&str],
    ) -> Result<DataFrame, RusticFramesError> {
        self.join_left_with(right, left_on, right_on, JoinOptions::default())
    }

    /// Left join on several key columns per side, with [`JoinOptions`]; see
    /// [`DataFrame::join_inner_with`] for the options. Left rows without a
    /// match (including null-key rows when `nulls_equal` is `false`) are
    /// kept.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, JoinOptions, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("k", vec![Some(1i32), None]),
    ///     Series::from("l", vec![10i32, 20]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("k", vec![None, Some(1i32)]),
    ///     Series::from("r", vec![100i32, 200]),
    /// ]).unwrap();
    /// let strict = JoinOptions::new().nulls_equal(false);
    /// let joined = left.join_left_with(&right, &["k"], &["k"], strict).unwrap();
    /// assert_eq!(joined.shape().0, 2);
    /// assert_eq!(joined.row(1).unwrap(), ["null", "20", "null"]);
    /// ```
    pub fn join_left_with(
        &self,
        right: &DataFrame,
        left_on: &[&str],
        right_on: &[&str],
        options: JoinOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        join_impl(self, right, left_on, right_on, JoinType::Left, options)
    }

    /// Outer join on several key columns per side; see
    /// [`DataFrame::join_inner_on`] for the key rules and
    /// [`DataFrame::join_outer`] for the output layout and the order of the
    /// rows. Every left key
    /// column is filled from its right counterpart for right-only rows.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 1, 2]),
    ///     Series::from("b", vec!["x", "y", "x"]),
    ///     Series::from("l", vec![10i32, 20, 30]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 2]),
    ///     Series::from("b", vec!["x", "y"]),
    ///     Series::from("r", vec![100i32, 200]),
    /// ]).unwrap();
    /// let joined = left.join_outer_on(&right, &["a", "b"], &["a", "b"]).unwrap();
    /// assert_eq!(joined.shape(), (4, 4)); // a, b, l, r
    /// ```
    pub fn join_outer_on(
        &self,
        right: &DataFrame,
        left_on: &[&str],
        right_on: &[&str],
    ) -> Result<DataFrame, RusticFramesError> {
        self.join_outer_with(right, left_on, right_on, JoinOptions::default())
    }

    /// Outer join on several key columns per side, with [`JoinOptions`]; see
    /// [`DataFrame::join_inner_with`] for the options on missing keys.
    /// Unmatched rows of both sides are kept. Missing keys that match nothing
    /// (`nulls_equal: false`) are sorted like the others, and NaN as a value
    /// (`nan_is_null: false`) comes after every number and before null;
    /// `sort_outer: false` skips the sort (see [`DataFrame::join_outer`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, JoinOptions, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("k", vec![Some(1i32), None]),
    ///     Series::from("l", vec![10i32, 20]),
    /// ]).unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("k", vec![None, Some(1i32)]),
    ///     Series::from("r", vec![100i32, 200]),
    /// ]).unwrap();
    /// let strict = JoinOptions::new().nulls_equal(false);
    /// let joined = left.join_outer_with(&right, &["k"], &["k"], strict).unwrap();
    /// assert_eq!(joined.shape().0, 3); // 1/1, left null, right null
    ///
    /// // Unsorted: the left rows, then the unmatched right ones.
    /// let left = DataFrame::new(vec![Series::from("k", vec![2i32, 1])]).unwrap();
    /// let right = DataFrame::new(vec![Series::from("k", vec![0i32, 1])]).unwrap();
    /// let found = JoinOptions::new().sort_outer(false);
    /// let joined = left.join_outer_with(&right, &["k"], &["k"], found).unwrap();
    /// let keys: Vec<_> = (0..3).map(|i| joined.row(i).unwrap()[0].clone()).collect();
    /// assert_eq!(keys, ["2", "1", "0"]);
    /// ```
    pub fn join_outer_with(
        &self,
        right: &DataFrame,
        left_on: &[&str],
        right_on: &[&str],
        options: JoinOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        join_impl(self, right, left_on, right_on, JoinType::Outer, options)
    }
}
