//! Join operations for `DataFrame`.
//!
//! Supports inner, left, and outer joins on a single key column per side.
//! Colliding column names are automatically renamed with a `_right` suffix.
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
use crate::utils::{
    KeyDomain, NumKey, indices_to_u32_with_sentinel, key_domain, numeric_keys, opt_indices_to_u32,
    take_rows,
};
use crate::{DataFrame, RusticFramesError, Series};
use ahash::AHashMap as HashMap;
use arrow::array::Array;
use arrow::datatypes::DataType;

// Enum representing the three supported join strategies.
#[derive(Clone, Copy, PartialEq)]
enum JoinType {
    Inner,
    Outer,
    Left,
}

// Aligned join output: left row index per output row, and the matching
// right row index (`None` for unmatched Left/Outer output rows).
type JoinIndexLists = (Vec<usize>, Vec<Option<usize>>);

// Typed join map for key-lookup performance. Numeric keys are exact
// total-order `NumKey`s (see `numeric_keys`) and avoid allocating a String
// per row. String keys fall back to a `HashMap<String, Vec<usize>>`. This is
// the same dual-HashMap pattern used in `groupby.rs::GroupedDataFrame`.
enum JoinMap {
    Int(HashMap<NumKey, Vec<usize>>),
    Str(HashMap<String, Vec<usize>>),
}

impl JoinMap {
    fn lookup_int(&self, key: NumKey) -> Option<&Vec<usize>> {
        match self {
            JoinMap::Int(map) => map.get(&key),
            JoinMap::Str(_) => None,
        }
    }

    fn lookup_str(&self, key: &str) -> Option<&Vec<usize>> {
        match self {
            JoinMap::Str(map) => map.get(key),
            JoinMap::Int(_) => None,
        }
    }

    fn build(col: &Series) -> Result<Self, RusticFramesError> {
        let len = col.len();
        if col.dtype() == &DataType::Utf8 {
            let arr = col
                .data()
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .ok_or_else(|| crate::expected_array("StringArray"))?;
            // Borrow the &str keys from the array and materialize owned
            // Strings only for the distinct keys.
            let mut borrowed: HashMap<&str, Vec<usize>> = HashMap::with_capacity(len);
            for i in 0..len {
                if arr.is_valid(i) {
                    borrowed.entry(arr.value(i)).or_default().push(i);
                }
            }
            Ok(JoinMap::Str(
                borrowed
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
            ))
        } else {
            let keys = numeric_keys(col)?;
            let mut map: HashMap<NumKey, Vec<usize>> = HashMap::with_capacity(len);
            for (i, key) in keys.iter().enumerate() {
                if let Some(k) = key {
                    map.entry(*k).or_default().push(i);
                }
            }
            Ok(JoinMap::Int(map))
        }
    }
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

// Shared emission core: builds the flat output pairs for one left row —
// one pair per matching right row, or a single (left, None) pair for
// Left/Outer joins when there is no match.
fn row_output(
    left_idx: usize,
    matched: Option<&[usize]>,
    join_type: JoinType,
) -> Vec<(usize, Option<usize>)> {
    match matched {
        Some(ridx_list) => ridx_list.iter().map(|&r| (left_idx, Some(r))).collect(),
        None => {
            if join_type == JoinType::Inner {
                Vec::new()
            } else {
                vec![(left_idx, None)]
            }
        }
    }
}

// Emits join output index pairs into the sequential index lists.
fn emit_match(
    left_idx: usize,
    matched: Option<&[usize]>,
    join_type: JoinType,
    out_left: &mut Vec<usize>,
    out_right: &mut Vec<Option<usize>>,
) {
    for (l, r) in row_output(left_idx, matched, join_type) {
        out_left.push(l);
        out_right.push(r);
    }
}

// Scans the left key column against the right JoinMap and produces the
// aligned index lists. Key extraction happens once per column type, not
// once per row. For Outer joins, unseen right rows are appended with a
// sentinel left index (`left.shape().0`, producing nulls in left columns).
//
// With the `rayon` feature enabled and a left side longer than
// `PAR_MIN_LEN`, the row lookups run in parallel and the output lists are
// reassembled in left-row order.
fn build_index_lists(
    left: &DataFrame,
    left_col: &Series,
    right: &DataFrame,
    right_map: &JoinMap,
    join_type: JoinType,
) -> Result<JoinIndexLists, RusticFramesError> {
    #[cfg(feature = "rayon")]
    {
        if let Some((mut out_left_indices, mut out_right_indices)) =
            par_match_pairs(left, left_col, right_map, join_type)?
        {
            if join_type == JoinType::Outer {
                append_unseen_right_rows(
                    right.shape().0,
                    left.shape().0,
                    &mut out_left_indices,
                    &mut out_right_indices,
                );
            }
            return Ok((out_left_indices, out_right_indices));
        }
    }

    let mut out_left_indices: Vec<usize> = Vec::with_capacity(left.shape().0);
    let mut out_right_indices: Vec<Option<usize>> = Vec::with_capacity(left.shape().0);

    if left_col.dtype() == &DataType::Utf8 {
        let arr = left_col
            .data()
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .ok_or_else(|| crate::expected_array("StringArray"))?;
        for i in 0..arr.len() {
            let matched = if arr.is_valid(i) {
                right_map.lookup_str(arr.value(i)).map(|v| v.as_slice())
            } else {
                None
            };
            emit_match(
                i,
                matched,
                join_type,
                &mut out_left_indices,
                &mut out_right_indices,
            );
        }
    } else {
        let keys = numeric_keys(left_col)?;
        for (i, key) in keys.iter().enumerate() {
            let matched = key
                .and_then(|k| right_map.lookup_int(k))
                .map(|v| v.as_slice());
            emit_match(
                i,
                matched,
                join_type,
                &mut out_left_indices,
                &mut out_right_indices,
            );
        }
    }

    if join_type == JoinType::Outer {
        append_unseen_right_rows(
            right.shape().0,
            left.shape().0,
            &mut out_left_indices,
            &mut out_right_indices,
        );
    }

    Ok((out_left_indices, out_right_indices))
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

// Parallel variant of the left scan: each left row's matches are looked up
// concurrently and flattened back into left-row order (rayon's
// `flat_map_iter` preserves order). Returns `None` when the left side is
// shorter than `PAR_MIN_LEN`, signalling the caller to use the sequential
// scan.
#[cfg(feature = "rayon")]
fn par_match_pairs(
    left: &DataFrame,
    left_col: &Series,
    right_map: &JoinMap,
    join_type: JoinType,
) -> Result<Option<JoinIndexLists>, RusticFramesError> {
    use rayon::prelude::*;
    let left_len = left.shape().0;
    if left_len < crate::utils::PAR_MIN_LEN {
        return Ok(None);
    }
    let pairs: Vec<(usize, Option<usize>)> = if left_col.dtype() == &DataType::Utf8 {
        let arr = left_col
            .data()
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .ok_or_else(|| crate::expected_array("StringArray"))?;
        (0..left_len)
            .into_par_iter()
            .flat_map_iter(|i| {
                let matched: Vec<usize> = if arr.is_valid(i) {
                    right_map
                        .lookup_str(arr.value(i))
                        .cloned()
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let matched_opt = if matched.is_empty() {
                    None
                } else {
                    Some(matched.as_slice())
                };
                row_output(i, matched_opt, join_type)
            })
            .collect()
    } else {
        let keys = numeric_keys(left_col)?;
        (0..left_len)
            .into_par_iter()
            .flat_map_iter(|i| {
                let matched: Vec<usize> = keys[i]
                    .and_then(|k| right_map.lookup_int(k))
                    .cloned()
                    .unwrap_or_default();
                let matched_opt = if matched.is_empty() {
                    None
                } else {
                    Some(matched.as_slice())
                };
                row_output(i, matched_opt, join_type)
            })
            .collect()
    };
    let (out_left, out_right): (Vec<usize>, Vec<Option<usize>>) = pairs.into_iter().unzip();
    Ok(Some((out_left, out_right)))
}

// For outer joins, overlays right-key values onto the left key column for
// right-only rows. The zip kernel keeps the left value where present and
// falls back to the right value otherwise.
fn overlay_outer_key(
    new_columns: &mut [Series],
    key_pos: usize,
    left_on: &str,
    right_key: &Series,
    right_idx_array: &arrow::array::UInt32Array,
) -> Result<(), RusticFramesError> {
    let left_taken = new_columns[key_pos].data();
    let right_taken = take_rows(right_key.data().as_ref(), right_idx_array)?;
    let mask = arrow::compute::is_not_null(left_taken.as_ref())?;
    let overlaid = arrow::compute::kernels::zip::zip(&mask, left_taken, &right_taken)?;
    new_columns[key_pos] = new_columns[key_pos].derived(left_on, overlaid);
    Ok(())
}

// Appends the right-side columns (excluding the key column), renaming
// collisions with `_right`.
fn append_right_columns(
    right: &DataFrame,
    right_on: &str,
    left_names: &[&str],
    right_idx_array: &arrow::array::UInt32Array,
    new_columns: &mut Vec<Series>,
) -> Result<(), RusticFramesError> {
    let mut emitted_right: Vec<String> = Vec::with_capacity(right.columns().len());
    for col in right.columns() {
        if col.name() == right_on {
            continue;
        }
        let out_name = right_column_name(left_names, &emitted_right, col.name());
        let built = take_rows(col.data().as_ref(), right_idx_array)?;
        emitted_right.push(out_name.clone());
        new_columns.push(col.derived(&out_name, built));
    }
    Ok(())
}

// Core join engine: pairs matching rows from two DataFrames according to the join type,
// builds aligned index lists, and constructs new columns from the resulting row indices.
//
// Algorithm overview:
// 1. Build a JoinMap from the right-side key column (numeric or string).
// 2. Scan the left DataFrame. For each matching right row, emit (left_idx, Some(right_idx)).
//    For Inner: skip unmatched left rows. For Left/Outer: emit (left_idx, None).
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
    left_on: &str,
    right_on: &str,
    join_type: JoinType,
) -> Result<DataFrame, RusticFramesError> {
    let right_col = right.select(right_on)?;
    let left_col = left.select(left_on)?;

    // Keys must belong to the same domain. Mixing e.g. Utf8 with numbers,
    // or Date32 (days) with Timestamp (raw units), would otherwise produce
    // empty or silently wrong matches.
    let left_domain = key_domain(left_col.dtype());
    let right_domain = key_domain(right_col.dtype());
    if left_domain == KeyDomain::Unsupported || left_domain != right_domain {
        return Err(RusticFramesError::TypeMismatch(format!(
            "incompatible join keys: left {:?} vs right {:?} (cast one side to a common type first)",
            left_col.dtype(),
            right_col.dtype()
        )));
    }
    let right_map = JoinMap::build(right_col)?;

    let left_names = left.column_names();
    let (out_left_indices, out_right_indices) =
        build_index_lists(left, left_col, right, &right_map, join_type)?;

    let left_rows = left.shape().0;
    let mut new_columns: Vec<Series> =
        Vec::with_capacity(left.columns().len() + right.columns().len());

    // Left indices >= left_rows are sentinels for right-only rows (outer join):
    // they become null slots in the index array, producing nulls in left columns.
    let left_idx_array = indices_to_u32_with_sentinel(&out_left_indices, left_rows)?;
    let right_idx_array = opt_indices_to_u32(&out_right_indices)?;

    for col in left.columns() {
        let built = take_rows(col.data().as_ref(), &left_idx_array)?;
        new_columns.push(col.with_data(built));
    }

    if join_type == JoinType::Outer {
        let key_pos = left
            .columns()
            .iter()
            .position(|c| c.name() == left_on)
            .ok_or_else(|| RusticFramesError::ColumnNotFound(left_on.to_string()))?;
        let right_key = right.select(right_on)?;
        overlay_outer_key(
            &mut new_columns,
            key_pos,
            left_on,
            right_key,
            &right_idx_array,
        )?;
    }

    append_right_columns(
        right,
        right_on,
        &left_names,
        &right_idx_array,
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
        join_impl(self, other, left_on, right_on, JoinType::Inner)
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
        join_impl(self, other, left_on, right_on, JoinType::Outer)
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
        join_impl(self, other, left_on, right_on, JoinType::Left)
    }
}
