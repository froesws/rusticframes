//! Dense integer ids for key columns.
//!
//! Every row of a key column gets the id of its distinct key, numbered
//! `0..n` in key order (numeric keys ascending with NaN last, booleans
//! false before true, strings by bytes). Rows with a null key get
//! `NO_GROUP`. Numeric keys are hashed as exact total-order keys (see
//! `utils::numeric_keys`), string keys as borrowed `&str`.

use crate::utils::numeric_keys;
use crate::{RusticFramesError, Series};
use ahash::AHashMap as HashMap;
use arrow::array::Array;
use arrow::datatypes::DataType;
use std::hash::Hash;

/// Group id of rows whose key is null: they belong to no group.
pub(crate) const NO_GROUP: u32 = u32::MAX;

/// Dense group ids of the rows of a frame.
#[derive(Debug, Clone)]
pub(crate) struct Groups {
    /// Group of every row, numbered in key order; `NO_GROUP` for null keys.
    pub(crate) ids: Vec<u32>,
    /// First row of each group.
    pub(crate) firsts: Vec<usize>,
    /// Number of rows in each group.
    pub(crate) counts: Vec<usize>,
}

impl Groups {
    // Numbers the distinct keys in order of first appearance while hashing,
    // then renumbers them in key order, so ids follow the sorted keys.
    pub(crate) fn from_keys<K, I>(keys: I, len: usize) -> Result<Groups, RusticFramesError>
    where
        K: Hash + Eq + Ord + Copy,
        I: Iterator<Item = Option<K>>,
    {
        if len >= NO_GROUP as usize {
            return Err(RusticFramesError::OperationNotSupported(format!(
                "group_by supports fewer than {NO_GROUP} rows, got {len}"
            )));
        }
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
        // rank in key order; `rank_of` is its inverse.
        let mut order: Vec<u32> = (0..distinct.len() as u32).collect();
        order.sort_unstable_by_key(|&id| distinct[id as usize]);
        let mut rank_of = vec![0u32; distinct.len()];
        for (rank, &id) in order.iter().enumerate() {
            rank_of[id as usize] = rank as u32;
        }
        let mut counts = vec![0usize; distinct.len()];
        for id in &mut ids {
            if *id != NO_GROUP {
                *id = rank_of[*id as usize];
                counts[*id as usize] += 1;
            }
        }
        let firsts = order.iter().map(|&id| first_rows[id as usize]).collect();
        Ok(Groups {
            ids,
            firsts,
            counts,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.firsts.len()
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
/// semantics.
pub(crate) fn dense_ids(col: &Series) -> Result<Groups, RusticFramesError> {
    let len = col.len();
    let is_numeric = matches!(
        col.dtype(),
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(_, _)
            | DataType::Float32
            | DataType::Float64
            | DataType::Boolean
    );
    if is_numeric {
        let keys = numeric_keys(col)?;
        Groups::from_keys(keys.into_iter(), len)
    } else if let Some(arr) = col
        .data()
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
    {
        Groups::from_keys(arr.iter(), len)
    } else {
        // Remaining dtypes have no meaningful grouping semantics.
        Err(RusticFramesError::OperationNotSupported(format!(
            "group_by not supported for {:?}",
            col.dtype()
        )))
    }
}

/// Groups of the combinations of two key columns' groups: `a` major, `b`
/// minor, so ids follow the lexicographic order of the key pairs. A row
/// with `NO_GROUP` in either column belongs to no group.
pub(crate) fn combine_ids(a: &Groups, b: &Groups) -> Result<Groups, RusticFramesError> {
    let n_b = b.len() as u64;
    // Ids are below 2^32, so `id_a * n_b + id_b` cannot overflow a u64.
    let keys =
        a.ids.iter().zip(&b.ids).map(|(&ia, &ib)| {
            (ia != NO_GROUP && ib != NO_GROUP).then(|| ia as u64 * n_b + ib as u64)
        });
    Groups::from_keys(keys, a.ids.len())
}
