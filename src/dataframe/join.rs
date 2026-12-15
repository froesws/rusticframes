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
//! [`JoinOptions`] (with the `join_*_with` methods) changes this:
//! `nulls_equal: false` makes a null key match nothing, and
//! `nan_is_null: false` makes NaN a value that matches only NaN.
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

use crate::utils::{
    KeyColumn, KeyDomain, NA_KEY, NumKey, indices_to_u32_with_sentinel, key_domain, nan_key,
    opt_indices_to_u32, take_rows,
};
use crate::{DataFrame, RusticFramesError, Series};
use ahash::AHashMap as HashMap;
use arrow::array::Array;
use arrow::datatypes::DataType;

/// Options for [`DataFrame::join_inner_with`], [`DataFrame::join_left_with`]
/// and [`DataFrame::join_outer_with`].
///
/// The default is pandas `merge`: missing keys match each other, and NaN is
/// the same missing value as null.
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

// Aligned join output: left row index per output row, and the matching
// right row index (`None` for unmatched Left/Outer output rows).
type JoinIndexLists = (Vec<usize>, Vec<Option<usize>>);

// Typed join map for key-lookup performance. Numeric keys are exact
// total-order `NumKey`s (see `numeric_keys`); string keys are borrowed from
// the right column, so no `String` is allocated. Each distinct key maps to a
// slot, and the rows of every slot are stored contiguously in row order
// (`RowSlots`), so building and dropping the map allocate a few flat vectors
// rather than one vector per distinct key.
enum JoinMap<'a> {
    Int(RowSlots<NumKey>),
    // The distinct strings, and the rows whose key is null (they match
    // each other).
    Str(RowSlots<&'a str>, Vec<usize>),
}

// The rows of each distinct key: slot `s` holds the rows
// `rows[offsets[s]..offsets[s + 1]]`, ascending.
struct RowSlots<K> {
    slot_of: HashMap<K, u32>,
    offsets: Vec<usize>,
    rows: Vec<usize>,
}

// Stable counting sort of `(bucket, value)` entries: returns `offsets` and
// `values` such that `values[offsets[b]..offsets[b + 1]]` are the values of
// bucket `b` in the order `entries` yields them. `counts[b]` must be the
// number of entries of bucket `b`; its buffer becomes the write cursors.
fn bucket(
    mut counts: Vec<usize>,
    entries: impl Iterator<Item = (usize, usize)>,
) -> (Vec<usize>, Vec<usize>) {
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
    let mut values = vec![0usize; total];
    for (b, value) in entries {
        let c = &mut cursor[b];
        values[*c] = value;
        *c += 1;
    }
    (offsets, values)
}

impl<K: std::hash::Hash + Eq> RowSlots<K> {
    // `keys` yields one key per row; `None` rows belong to no slot.
    fn build(keys: impl Iterator<Item = Option<K>>, len: usize) -> Self {
        let mut slot_of: HashMap<K, u32> = HashMap::with_capacity(len);
        let mut row_slot: Vec<u32> = Vec::with_capacity(len);
        let mut counts: Vec<usize> = Vec::new();
        for key in keys {
            let slot = match key {
                Some(k) => {
                    let next = counts.len() as u32;
                    let slot = *slot_of.entry(k).or_insert(next);
                    if slot == next {
                        counts.push(0);
                    }
                    counts[slot as usize] += 1;
                    slot
                }
                None => u32::MAX,
            };
            row_slot.push(slot);
        }
        let in_slots = row_slot
            .iter()
            .enumerate()
            .filter(|&(_, &slot)| slot != u32::MAX);
        let (offsets, rows) = bucket(counts, in_slots.map(|(row, &slot)| (slot as usize, row)));
        RowSlots {
            slot_of,
            offsets,
            rows,
        }
    }

    fn get<Q>(&self, key: &Q) -> Option<&[usize]>
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        let s = *self.slot_of.get(key)? as usize;
        Some(&self.rows[self.offsets[s]..self.offsets[s + 1]])
    }
}

impl<'a> JoinMap<'a> {
    fn lookup_int(&self, key: NumKey) -> Option<&[usize]> {
        match self {
            JoinMap::Int(map) => map.get(&key),
            JoinMap::Str(..) => None,
        }
    }

    // `None` is a null key, which matches the null keys of the map.
    fn lookup_str(&self, key: Option<&str>) -> Option<&[usize]> {
        match (self, key) {
            (JoinMap::Str(map, _), Some(key)) => map.get(key),
            (JoinMap::Str(_, na), None) => Some(na.as_slice()).filter(|rows| !rows.is_empty()),
            (JoinMap::Int(_), _) => None,
        }
    }

    fn build(col: &'a Series, options: JoinOptions) -> Result<Self, RusticFramesError> {
        match join_keys(col, options)? {
            KeyColumn::Str(arr) => {
                let na = if options.nulls_equal {
                    (0..arr.len()).filter(|&i| arr.is_null(i)).collect()
                } else {
                    Vec::new()
                };
                Ok(JoinMap::Str(RowSlots::build(arr.iter(), arr.len()), na))
            }
            KeyColumn::Num(keys) => Ok(JoinMap::from_num_keys(&keys)),
        }
    }

    // Map of the rows of each distinct key. Missing keys have already been
    // mapped to `NA_KEY` (see `join_keys`), so they form a key like any other.
    fn from_num_keys(keys: &[Option<NumKey>]) -> Self {
        JoinMap::Int(RowSlots::build(keys.iter().copied(), keys.len()))
    }
}

// The keys of one join column. In numeric keys, NaN becomes null when
// `nan_is_null`; then nulls become one `NA_KEY` when `nulls_equal` (so they
// match each other and nothing else) and stay `None`, which matches nothing,
// otherwise. String nulls are handled by `JoinMap` and `pair_ids`.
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

// Right rows matching left row `i`; a missing key matches missing keys.
fn matches<'m>(keys: &KeyColumn, i: usize, map: &'m JoinMap) -> Option<&'m [usize]> {
    match keys {
        KeyColumn::Str(arr) => map.lookup_str(arr.is_valid(i).then(|| arr.value(i))),
        KeyColumn::Num(keys) => keys[i].and_then(|k| map.lookup_int(k)),
    }
}

// Appends the output pairs of left rows `rows` to the index lists: one pair
// per matching right row, or a single (left, None) pair for Left/Outer
// joins when there is no match.
fn probe_rows(
    left_keys: &KeyColumn,
    first_row: usize,
    right_map: &JoinMap,
    join_type: JoinType,
    rows: std::ops::Range<usize>,
    out_left: &mut Vec<usize>,
    out_right: &mut Vec<Option<usize>>,
) {
    for i in rows {
        let row = first_row + i;
        match matches(left_keys, i, right_map) {
            Some(ridx) => {
                for &r in ridx {
                    out_left.push(row);
                    out_right.push(Some(r));
                }
            }
            None if join_type != JoinType::Inner => {
                out_left.push(row);
                out_right.push(None);
            }
            None => {}
        }
    }
}

// The keys a join probes its map with: already extracted (composite ids),
// or a key column whose keys are extracted chunk by chunk while probing, so
// a long probe side never holds all its keys at once.
enum ProbeKeys<'a> {
    Keys(KeyColumn<'a>),
    Column(&'a Series, JoinOptions),
}

impl ProbeKeys<'_> {
    fn len(&self) -> usize {
        match self {
            ProbeKeys::Keys(keys) => keys.len(),
            ProbeKeys::Column(col, _) => col.len(),
        }
    }

    // Probes rows `rows` (row numbers of the whole probe side).
    fn probe(
        &self,
        right_map: &JoinMap,
        join_type: JoinType,
        rows: std::ops::Range<usize>,
        out_left: &mut Vec<usize>,
        out_right: &mut Vec<Option<usize>>,
    ) -> Result<(), RusticFramesError> {
        match self {
            ProbeKeys::Keys(keys) => {
                probe_rows(keys, 0, right_map, join_type, rows, out_left, out_right);
            }
            ProbeKeys::Column(col, options) => {
                let part = col.with_data(col.data().slice(rows.start, rows.len()));
                let keys = join_keys(&part, *options)?;
                let local = 0..rows.len();
                probe_rows(
                    &keys, rows.start, right_map, join_type, local, out_left, out_right,
                );
            }
        }
        Ok(())
    }
}

// Scans the left keys against the right JoinMap and produces the
// aligned index lists, in left-row order. For Outer joins, unseen right
// rows are appended with a sentinel left index (the left length, producing
// nulls in left columns).
//
// With the `rayon` feature enabled and a left side of at least
// `PAR_MIN_LEN` rows, blocks of `kernels::BLOCK` left rows are probed in
// parallel (`kernels::map_blocks`) and their lists concatenated in block
// order, so the result does not depend on the number of threads.
fn build_index_lists(
    left_keys: &ProbeKeys,
    right_len: usize,
    right_map: &JoinMap,
    join_type: JoinType,
) -> Result<JoinIndexLists, RusticFramesError> {
    let left_len = left_keys.len();
    #[cfg(feature = "rayon")]
    let parallel = left_len >= crate::utils::PAR_MIN_LEN;
    #[cfg(not(feature = "rayon"))]
    let parallel = false;
    let (mut out_left_indices, mut out_right_indices): JoinIndexLists = if parallel {
        // Block lists grow from empty and the result is sized from them:
        // reserving a block's or the left side's length up front maps
        // memory a selective join never uses.
        let parts = crate::kernels::map_blocks(left_len, |rows| {
            let (mut l, mut r) = (Vec::new(), Vec::new());
            left_keys.probe(right_map, join_type, rows, &mut l, &mut r)?;
            Ok((l, r))
        })
        .into_iter()
        .collect::<Result<Vec<JoinIndexLists>, RusticFramesError>>()?;
        let total = parts.iter().map(|p| p.0.len()).sum();
        let (mut out_l, mut out_r) = (Vec::with_capacity(total), Vec::with_capacity(total));
        for (l, r) in parts {
            out_l.extend_from_slice(&l);
            out_r.extend_from_slice(&r);
        }
        (out_l, out_r)
    } else {
        let (mut out_l, mut out_r) = (Vec::with_capacity(left_len), Vec::with_capacity(left_len));
        left_keys.probe(right_map, join_type, 0..left_len, &mut out_l, &mut out_r)?;
        (out_l, out_r)
    };

    if join_type == JoinType::Outer {
        append_unseen_right_rows(
            right_len,
            left_len,
            &mut out_left_indices,
            &mut out_right_indices,
        );
    }

    Ok((out_left_indices, out_right_indices))
}

// A join builds its map on the left side when the right side has more than
// `SWAP_RATIO` times as many rows.
pub(crate) const SWAP_RATIO: usize = 2;

// `build_index_lists` for a map built on the left side and the right keys
// probed against it (inner and left joins only). Probing yields the pairs
// in right-row order; a counting sort by left row (stable, so each left
// row's right rows stay ascending) gives exactly the lists of the
// unswapped join: left-row order, right rows ascending within a left row,
// and (left, None) for an unmatched left row of a left join.
fn swapped_index_lists(
    right_keys: &ProbeKeys,
    left_len: usize,
    left_map: &JoinMap,
    join_type: JoinType,
) -> Result<JoinIndexLists, RusticFramesError> {
    debug_assert!(join_type != JoinType::Outer);
    let (rights, lefts) = build_index_lists(right_keys, left_len, left_map, JoinType::Inner)?;
    let left_of = |l: &Option<usize>| l.expect("inner pairs are matched");
    let mut counts = vec![0usize; left_len];
    for l in &lefts {
        counts[left_of(l)] += 1;
    }
    let pairs = lefts.iter().zip(&rights).map(|(l, &r)| (left_of(l), r));
    let (starts, sorted_rights) = bucket(counts, pairs);
    let capacity = rights.len()
        + if join_type == JoinType::Left {
            left_len
        } else {
            0
        };
    let mut out_left = Vec::with_capacity(capacity);
    let mut out_right = Vec::with_capacity(capacity);
    for l in 0..left_len {
        let matched = &sorted_rights[starts[l]..starts[l + 1]];
        if matched.is_empty() {
            if join_type == JoinType::Left {
                out_left.push(l);
                out_right.push(None);
            }
            continue;
        }
        for &r in matched {
            out_left.push(l);
            out_right.push(Some(r));
        }
    }
    Ok((out_left, out_right))
}

// For outer joins: appends the right rows that no left row matched, using
// the left-length sentinel so left columns become null for them.
fn append_unseen_right_rows(
    right_len: usize,
    left_len: usize,
    out_left_indices: &mut Vec<usize>,
    out_right_indices: &mut Vec<Option<usize>>,
) {
    let mut seen_right: Vec<bool> = vec![false; right_len];
    for &o in out_right_indices.iter() {
        if let Some(idx) = o {
            seen_right[idx] = true;
        }
    }
    for (j, is_seen) in seen_right.iter().enumerate() {
        if !is_seen {
            out_left_indices.push(left_len);
            out_right_indices.push(Some(j));
        }
    }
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

// Core join engine: pairs matching rows from two DataFrames according to the join type,
// builds aligned index lists, and constructs new columns from the resulting row indices.
//
// Algorithm overview:
// 1. Build a JoinMap from the right-side key column (numeric or string), or,
//    for Inner/Left joins whose right side is more than `SWAP_RATIO` times
//    longer, from the left-side one.
// 2. Scan the left DataFrame. For each matching right row, emit (left_idx, Some(right_idx)).
//    For Inner: skip unmatched left rows. For Left/Outer: emit (left_idx, None).
//    With the map on the left side, scan the right keys instead and sort the
//    pairs back into this order (`swapped_index_lists`).
// 3. For Outer: track which right rows were seen. Append unseen right rows with
//    sentinel left index `left.shape().0` (producing null in left columns).
// 4. Build left columns using the left-index list (sentinels become null).
// 5. For Outer: overlay right-key values onto the key column for right-only rows.
// 6. Append right columns (excluding the key column, renaming collisions with `_right`).
//
// Complexity: O(L + R) for hash-map build/lookup. O(L * M) worst case if every left
// row matches M right rows (one-to-many join). Memory: proportional to output row count.
fn join_impl(
    left: &DataFrame,
    right: &DataFrame,
    left_on: &[&str],
    right_on: &[&str],
    join_type: JoinType,
    options: JoinOptions,
) -> Result<DataFrame, RusticFramesError> {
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
    let mut key_pairs: Vec<(&Series, &Series)> = Vec::with_capacity(left_on.len());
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
        key_pairs.push((left_col, right_col));
    }

    // One key pair joins on the columns directly; several are first folded
    // into one composite id per row. The map is built on the right side, or,
    // for inner and left joins with a much longer right side, on the left
    // side (the matching relation is symmetric; `swapped_index_lists`
    // restores the output order).
    let (left_len, right_len) = (left.shape().0, right.shape().0);
    let swap = join_type != JoinType::Outer && right_len / SWAP_RATIO > left_len;
    let (probe_keys, map) = match key_pairs[..] {
        [(left_col, right_col)] => {
            let (probe_col, build_col) = if swap {
                (right_col, left_col)
            } else {
                (left_col, right_col)
            };
            (
                ProbeKeys::Column(probe_col, options),
                JoinMap::build(build_col, options)?,
            )
        }
        _ => {
            let (left_ids, right_ids) = composite_ids(&key_pairs, options)?;
            let (probe_ids, build_ids) = if swap {
                (right_ids, left_ids)
            } else {
                (left_ids, right_ids)
            };
            (
                ProbeKeys::Keys(KeyColumn::Num(probe_ids)),
                JoinMap::from_num_keys(&build_ids),
            )
        }
    };

    let (out_left_indices, out_right_indices) = if swap {
        swapped_index_lists(&probe_keys, left_len, &map, join_type)?
    } else {
        build_index_lists(&probe_keys, right_len, &map, join_type)?
    };

    // Left indices >= left_len are sentinels for right-only rows (outer join):
    // they become null slots in the index array, producing nulls in left columns.
    let left_idx_array = indices_to_u32_with_sentinel(&out_left_indices, left_len)?;
    let right_idx_array = opt_indices_to_u32(&out_right_indices)?;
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

// Steps 4 to 6 of `join_impl`: the joined frame whose i-th row joins left
// row `left_idx[i]` (none when null: a right-only row of an outer join)
// with right row `right_idx[i]` (none when null). The keys must have been
// checked as `join_impl` checks them.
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

// Ids of the distinct values of one key pair, shared by both sides so equal
// values (under the join's exact comparison) get the same id. Null keys share
// one id of their own when `nulls_equal`, and get none (they match nothing)
// otherwise. Returns the left ids, the right ids and the number of ids.
type PairIds = (Vec<Option<u32>>, Vec<Option<u32>>, u64);

// Numbers the distinct keys of both sides in order of appearance.
fn assign_ids<K: std::hash::Hash + Eq>(
    left: impl IntoIterator<Item = Option<K>>,
    right: impl IntoIterator<Item = Option<K>>,
    capacity: usize,
    nulls_equal: bool,
) -> PairIds {
    // Only present keys are hashed. With `nulls_equal`, `None` (a null key)
    // is a key like any other here: it takes the next id when first seen.
    let mut seen: HashMap<K, u32> = HashMap::with_capacity(capacity);
    let mut null_id: Option<u32> = None;
    let mut n_ids: u32 = 0;
    let mut ids = |keys: Vec<Option<K>>| -> Vec<Option<u32>> {
        keys.into_iter()
            .map(|key| {
                let next = n_ids;
                let id = match key {
                    Some(key) => *seen.entry(key).or_insert(next),
                    None if nulls_equal => *null_id.get_or_insert(next),
                    None => return None,
                };
                n_ids += u32::from(id == next);
                Some(id)
            })
            .collect()
    };
    let left_ids = ids(left.into_iter().collect());
    let right_ids = ids(right.into_iter().collect());
    (left_ids, right_ids, u64::from(n_ids))
}

fn pair_ids(
    left: &Series,
    right: &Series,
    options: JoinOptions,
) -> Result<PairIds, RusticFramesError> {
    let capacity = left.len() + right.len();
    let eq = options.nulls_equal;
    if let Some(ids) = dense_pair_ids(left, right, eq)? {
        return Ok(ids);
    }
    match (join_keys(left, options)?, join_keys(right, options)?) {
        (KeyColumn::Str(l), KeyColumn::Str(r)) => Ok(assign_ids(l.iter(), r.iter(), capacity, eq)),
        (KeyColumn::Num(l), KeyColumn::Num(r)) => Ok(assign_ids(l, r, capacity, eq)),
        _ => Err(crate::expected_array("matching key columns")),
    }
}

// `pair_ids` of two integer or temporal key columns whose values (both
// sides together) span fewer values than the two sides have rows: a value's
// id is its offset from the smallest value, and the null id comes after
// them, so no key is hashed. Ids are only compared for equality, so this
// numbering joins exactly the rows the hashed one does. `None` for other
// columns (floats among them: their NaN and -0.0 rules need the hashed
// keys).
fn dense_pair_ids(
    left: &Series,
    right: &Series,
    nulls_equal: bool,
) -> Result<Option<PairIds>, RusticFramesError> {
    let total = left.len() + right.len();
    let (Some(l), Some(r)) = (int_range(left)?, int_range(right)?) else {
        return Ok(None);
    };
    let (lo, hi) = match (l, r) {
        (None, None) => (0, -1), // no valid key on either side
        (Some(a), None) | (None, Some(a)) => a,
        (Some(a), Some(b)) => (a.0.min(b.0), a.1.max(b.1)),
    };
    let n_values = (hi - lo + 1) as u128;
    if n_values >= total as u128 {
        return Ok(None);
    }
    let null_id = nulls_equal.then_some(n_values as u32);
    Ok(Some((
        int_offsets(left, lo, null_id)?,
        int_offsets(right, lo, null_id)?,
        n_values as u64 + 1,
    )))
}

// `Some(range)` of an integer or temporal column (`None` inside when it has
// no valid value); `None` for any other column.
fn int_range(col: &Series) -> Result<Option<Option<(i128, i128)>>, RusticFramesError> {
    Ok(crate::dtype::with_primitive_type!(
        col.dtype(),
        int | temporal,
        |T| Some(super::keys::value_range(col.primitive::<T>()?)),
        None
    ))
}

// Every row's value minus `lo`, or `null_id` for a null.
fn int_offsets(
    col: &Series,
    lo: i128,
    null_id: Option<u32>,
) -> Result<Vec<Option<u32>>, RusticFramesError> {
    fn offsets<T>(
        arr: &arrow::array::PrimitiveArray<T>,
        lo: i128,
        null_id: Option<u32>,
    ) -> Vec<Option<u32>>
    where
        T: arrow::datatypes::ArrowPrimitiveType,
        T::Native: Into<i128> + Copy,
    {
        arr.iter()
            .map(|v| v.map_or(null_id, |v| Some((Into::<i128>::into(v) - lo) as u32)))
            .collect()
    }
    Ok(crate::dtype::with_primitive_type!(
        col.dtype(),
        int | temporal,
        |T| offsets(col.primitive::<T>()?, lo, null_id),
        unreachable!("int_range accepted the column")
    ))
}

// Composite join keys of the left and the right rows.
type CompositeKeys = (Vec<Option<NumKey>>, Vec<Option<NumKey>>);

// Folds several key pairs into one composite key per row on each side:
// rows get equal composite keys exactly when, in every key column, their
// keys are equal or both missing. Each pair's ids are combined
// with the running composite as `composite * n_ids + id`, and the composite
// is renumbered densely before the next pair, so the arithmetic stays below
// 2^64 however many keys there are.
fn composite_ids(
    pairs: &[(&Series, &Series)],
    options: JoinOptions,
) -> Result<CompositeKeys, RusticFramesError> {
    let total = pairs[0].0.len() + pairs[0].1.len();
    if total >= u32::MAX as usize {
        return Err(RusticFramesError::OperationNotSupported(format!(
            "multi-column joins support fewer than {} rows in total, got {total}",
            u32::MAX
        )));
    }
    let (mut left_ids, mut right_ids, _) = pair_ids(pairs[0].0, pairs[0].1, options)?;
    for (k, &(left_col, right_col)) in pairs.iter().enumerate().skip(1) {
        let (l, r, n) = pair_ids(left_col, right_col, options)?;
        let combine = |acc: &[Option<u32>], ids: &[Option<u32>]| -> Vec<Option<u64>> {
            acc.iter()
                .zip(ids)
                .map(|(a, b)| Some(u64::from((*a)?) * n + u64::from((*b)?)))
                .collect()
        };
        let (cl, cr) = (combine(&left_ids, &l), combine(&right_ids, &r));
        if k + 1 == pairs.len() {
            let widen = |c: Vec<Option<u64>>| c.into_iter().map(|k| k.map(NumKey::from)).collect();
            return Ok((widen(cl), widen(cr)));
        }
        let capacity = cl.len() + cr.len();
        // A `None` here is a row that cannot match: it stays `None`.
        (left_ids, right_ids, _) = assign_ids(cl, cr, capacity, false);
    }
    unreachable!("composite_ids needs at least two key pairs")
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

    /// Outer join: returns all rows from both DataFrames.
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
    /// [`DataFrame::join_outer`] for the output layout. Every left key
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
    /// [`DataFrame::join_inner_with`] for the options. Unmatched rows of
    /// both sides are kept.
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
