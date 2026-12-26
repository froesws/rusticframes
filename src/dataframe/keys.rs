//! Dense integer ids for key columns.
//!
//! Every row of a key column gets the id of its distinct key, numbered
//! `0..n` in key order (numeric keys ascending, booleans false before true,
//! strings by bytes). Missing keys (null, and NaN in float columns, unless
//! NaN is kept as a value) form one group numbered after all the others, or,
//! when `dropna` is set, get `NO_GROUP`. Numeric keys are hashed as exact total-order keys (see
//! `utils::numeric_keys`), string keys as borrowed `&str`.

use crate::kernels::agg::{Kernels, min_max};
use crate::kernels::simd_level;
use crate::utils::{KeyColumn, KeyDomain, key_domain, nan_key};
use crate::{RusticFramesError, Series};
use ahash::AHashMap as HashMap;
use arrow::array::Array;
use std::hash::Hash;

/// Group id of rows that belong to no group (a missing key with `dropna`).
pub(crate) const NO_GROUP: u32 = u32::MAX;

/// Dense group ids of the rows of a frame.
#[derive(Debug, Clone)]
pub(crate) struct Groups {
    /// Group of every row, numbered in key order, the missing-key group
    /// last; `NO_GROUP` for rows that belong to no group.
    pub(crate) ids: Vec<u32>,
    /// First row of each group.
    pub(crate) firsts: Vec<usize>,
    /// Number of rows in each group.
    pub(crate) counts: Vec<usize>,
}

impl Groups {
    // Numbers the distinct keys in order of first appearance while hashing,
    // then renumbers them in key order, so ids follow the sorted keys. A
    // `None` key is the missing key: it gets a group ordered after all the
    // others, or `NO_GROUP` when `dropna` is set.
    pub(crate) fn from_keys<K, I>(
        keys: I,
        len: usize,
        dropna: bool,
    ) -> Result<Groups, RusticFramesError>
    where
        K: Hash + Eq + Ord + Copy,
        I: Iterator<Item = Option<K>>,
    {
        if len >= NO_GROUP as usize {
            return Err(RusticFramesError::OperationNotSupported(format!(
                "group_by supports fewer than {NO_GROUP} rows, got {len}"
            )));
        }
        // Only present keys are hashed, and numbered in order of first
        // appearance; rows with the missing key get `NO_GROUP` for now.
        let mut seen: HashMap<K, u32> = HashMap::new();
        let mut distinct: Vec<K> = Vec::new();
        let mut first_rows: Vec<usize> = Vec::new();
        let mut ids: Vec<u32> = Vec::with_capacity(len);
        for (row, key) in keys.enumerate() {
            let id = match key {
                None => NO_GROUP,
                Some(key) => *seen.entry(key).or_insert_with(|| {
                    distinct.push(key);
                    first_rows.push(row);
                    (distinct.len() - 1) as u32
                }),
            };
            ids.push(id);
        }
        drop(seen);

        // `order[rank]` is the first-appearance id of the group with that
        // rank in key order; `rank_of` is its inverse. Keys that first
        // appear in key order (a sorted key column) need no sort.
        let order: Vec<u32> = if distinct.is_sorted() {
            (0..distinct.len() as u32).collect()
        } else {
            let mut sorted: Vec<(K, u32)> = distinct.into_iter().zip(0..).collect();
            sorted.sort_unstable_by_key(|&(key, _)| key);
            sorted.into_iter().map(|(_, id)| id).collect()
        };
        let mut rank_of = vec![0u32; order.len()];
        for (rank, &id) in order.iter().enumerate() {
            rank_of[id as usize] = rank as u32;
        }
        // Unless `dropna` is set, the missing key's rows form the last group.
        let missing_first = if dropna {
            None
        } else {
            ids.iter().position(|&id| id == NO_GROUP)
        };
        let mut counts = vec![0usize; order.len() + usize::from(missing_first.is_some())];
        if missing_first.is_some() {
            let missing = order.len() as u32;
            for id in &mut ids {
                *id = if *id == NO_GROUP {
                    missing
                } else {
                    rank_of[*id as usize]
                };
                counts[*id as usize] += 1;
            }
        } else {
            for id in &mut ids {
                if *id != NO_GROUP {
                    *id = rank_of[*id as usize];
                    counts[*id as usize] += 1;
                }
            }
        }
        let firsts = order
            .iter()
            .map(|&id| first_rows[id as usize])
            .chain(missing_first)
            .collect();
        Ok(Groups {
            ids,
            firsts,
            counts,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.firsts.len()
    }

    // Rows of each group that are valid in `valid`: all of them when it is
    // `None`.
    pub(crate) fn valid_counts(&self, valid: Option<&arrow::buffer::NullBuffer>) -> Vec<usize> {
        let Some(valid) = valid else {
            return self.counts.clone();
        };
        let mut counts = vec![0usize; self.len()];
        for (row, &id) in self.ids.iter().enumerate() {
            if id != NO_GROUP && valid.is_valid(row) {
                counts[id as usize] += 1;
            }
        }
        counts
    }

    // Calls `f(group, row)` for every row that belongs to a group and holds
    // a valid value in `arr`, in row order.
    #[inline(always)]
    pub(crate) fn for_each_valid(&self, arr: &dyn Array, mut f: impl FnMut(usize, usize)) {
        match arr.nulls().filter(|n| n.null_count() > 0) {
            None => {
                for (row, &id) in self.ids.iter().enumerate() {
                    if id != NO_GROUP {
                        f(id as usize, row);
                    }
                }
            }
            Some(nulls) => {
                for (row, &id) in self.ids.iter().enumerate() {
                    if id != NO_GROUP && nulls.is_valid(row) {
                        f(id as usize, row);
                    }
                }
            }
        }
    }
}

/// Dense group ids of a key column; errors for dtypes without grouping
/// semantics. Nulls, and NaN when `nan_is_null`, are the missing key.
/// `room` is the number of rows a direct table of integer keys may be
/// sized for (see `dense_int_ids`): the column's length, or more for keys
/// that stand for more rows.
pub(crate) fn dense_ids(
    col: &Series,
    dropna: bool,
    nan_is_null: bool,
    room: usize,
) -> Result<Groups, RusticFramesError> {
    let len = col.len();
    if key_domain(col.dtype()) == KeyDomain::Unsupported {
        // These dtypes have no meaningful grouping semantics.
        return Err(RusticFramesError::OperationNotSupported(format!(
            "group_by not supported for {:?}",
            col.dtype()
        )));
    }
    if let Some(groups) = dense_int_ids(col, dropna, room)? {
        return Ok(groups);
    }
    match KeyColumn::from_series(col)? {
        KeyColumn::Str(arr) => Groups::from_keys(arr.iter(), len, dropna),
        KeyColumn::Num(keys) if nan_is_null && col.dtype().is_floating() => {
            let nan = nan_key();
            let keys = keys.into_iter().map(|k| k.filter(|&k| k != nan));
            Groups::from_keys(keys, len, dropna)
        }
        KeyColumn::Num(keys) => Groups::from_keys(keys.into_iter(), len, dropna),
    }
}

/// `dense_ids` of an integer or temporal column whose values span a range
/// of at most `DENSE_RANGE_FACTOR` times `room` rows: every value indexes a
/// table directly, so no key is hashed. `None` for any other column.
///
/// Integer key order is numeric order, so the ids, first rows and counts
/// are exactly those of `Groups::from_keys` on the same column.
fn dense_int_ids(
    col: &Series,
    dropna: bool,
    room: usize,
) -> Result<Option<Groups>, RusticFramesError> {
    crate::dtype::with_primitive_type!(
        col.dtype(),
        int | temporal,
        |T| dense_int_ids_of(col.primitive::<T>()?, dropna, room),
        Ok(None)
    )
}

const DENSE_RANGE_FACTOR: usize = 2;

/// Smallest and largest valid value of an integer or temporal array, as
/// `i128`; `None` when it has no valid value.
pub(super) fn value_range<T>(arr: &arrow::array::PrimitiveArray<T>) -> Option<(i128, i128)>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Kernels + Into<i128>,
{
    let level = simd_level();
    let lo = min_max(level, arr, false)?;
    let hi = min_max(level, arr, true)?;
    Some((lo.into(), hi.into()))
}

fn dense_int_ids_of<T>(
    arr: &arrow::array::PrimitiveArray<T>,
    dropna: bool,
    room: usize,
) -> Result<Option<Groups>, RusticFramesError>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Kernels + Into<i128>,
{
    let len = arr.len();
    if len >= NO_GROUP as usize {
        return Ok(None); // `from_keys` reports the error
    }
    let Some((lo, hi)) = value_range(arr) else {
        return Ok(None); // no valid value
    };
    let values = arr.values();
    let nulls = arr.nulls().filter(|n| n.null_count() > 0);
    let valid = |row: usize| nulls.is_none_or(|n| n.is_valid(row));
    let range = (hi - lo) as u128 + 1;
    if range > (room.max(len).max(1) as u128) * DENSE_RANGE_FACTOR as u128 {
        return Ok(None);
    }
    let slot = |v: T::Native| (Into::<i128>::into(v) - lo) as usize;
    // First row of every present value, then each value's rank in key order.
    let mut table = vec![u32::MAX; range as usize];
    let mut missing_first = None;
    for (row, &v) in values.iter().enumerate() {
        if valid(row) {
            let t = &mut table[slot(v)];
            if *t == u32::MAX {
                *t = row as u32;
            }
        } else if missing_first.is_none() {
            missing_first = Some(row);
        }
    }
    let mut firsts = Vec::new();
    for t in &mut table {
        if *t != u32::MAX {
            firsts.push(*t as usize);
            *t = (firsts.len() - 1) as u32;
        }
    }
    let n_present = firsts.len();
    let missing_first = if dropna { None } else { missing_first };
    let missing_id = if missing_first.is_some() {
        n_present as u32
    } else {
        NO_GROUP
    };
    let mut counts = vec![0usize; n_present + usize::from(missing_first.is_some())];
    let mut ids = Vec::with_capacity(len);
    for (row, &v) in values.iter().enumerate() {
        let id = if valid(row) {
            table[slot(v)]
        } else {
            missing_id
        };
        if id != NO_GROUP {
            counts[id as usize] += 1;
        }
        ids.push(id);
    }
    firsts.extend(missing_first);
    Ok(Some(Groups {
        ids,
        firsts,
        counts,
    }))
}

/// Groups of the combinations of two key columns' groups: `a` major, `b`
/// minor, so ids follow the lexicographic order of the key pairs. A row
/// with `NO_GROUP` in either column belongs to no group; the missing-key
/// group is already the last id of its column, so it orders last within its
/// tie group.
pub(crate) fn combine_ids(a: &Groups, b: &Groups) -> Result<Groups, RusticFramesError> {
    let n_b = b.len() as u64;
    // Ids are below 2^32, so `id_a * n_b + id_b` cannot overflow a u64.
    let keys =
        a.ids.iter().zip(&b.ids).map(|(&ia, &ib)| {
            (ia != NO_GROUP && ib != NO_GROUP).then(|| ia as u64 * n_b + ib as u64)
        });
    Groups::from_keys(keys, a.ids.len(), true)
}
