//! Joins built once and probed in parts, for the streaming executor.
//!
//! [`JoinBuild::new`] numbers the keys of a join's right side once and
//! groups the right rows by key. [`JoinBuild::probe`] then joins any part
//! of the left side with it, and [`JoinBuild::unmatched`] gives, for an
//! outer join, the right rows that no part matched. A left side cut into
//! consecutive parts, probed part by part and stacked in order (then, for
//! an outer join, the unmatched rows), gives what the eager join gives
//! over the whole left side, bit for bit: the same rows in the same order
//! (each left row's matches in right-row order; for an outer join, then
//! the right rows without a match in right-row order), names, dtypes and
//! values, taken and cast by the eager join's code. An outer join whose
//! rows are sorted by key (`JoinOptions::sort_outer`, the default) is not
//! joined in parts: this is the order its rows are sorted from. Keys match as in the
//! eager join: by exact value, null and NaN as [`JoinOptions`] says.
//!
//! The eager join probes a build of its right side in blocks, or, when
//! the right side is much longer, builds its left side, probes it with the
//! right side and puts the pairs back in this order.
//!
//! A part fails as the eager join would over that part's rows (an outer
//! join's key that does not fit the keys' common type), and
//! [`JoinBuild::fits`] says whether the eager join would fail on the size
//! of the whole left side (`u32::MAX` rows or more); callers then join the
//! whole input eagerly for the eager result or error.

use super::{JoinOptions, JoinType, check_key_names, check_keys, join_columns, join_keys};
use crate::dataframe::keys::value_range;
use crate::kernels::agg::Kernels;
use crate::utils::{KeyColumn, NA_KEY, NumKey, key_int};
use crate::{DataFrame, RusticFramesError, Series};
use ahash::AHashMap as HashMap;
use arrow::array::{Array, ArrowPrimitiveType, BooleanBufferBuilder, PrimitiveArray, UInt32Array};
use arrow::buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The id of a key that matches nothing, and the composite key of a row
/// with such a key.
const NONE: u32 = u32::MAX;
const NO_KEY: u64 = u64::MAX;

/// Integer and temporal keys are numbered by their offset from the
/// smallest one, without hashing, when they span at most this many times
/// as many values as the right side has rows (or the build's room, see
/// [`JoinBuild::with_room`]); composite
/// keys index the rows' table directly when they are as few.
const ROOM: usize = 4;

/// The most values a direct table may span however short the right side
/// (4 MiB of `u32`): TPC-H joins on keys numbered up to 200,000 per scale
/// factor, and a table is much faster to probe than a hash map.
const MIN_TABLE: usize = 1 << 20;

/// The room of the build of a join whose other side has `rows` rows in
/// all (see [`JoinBuild::with_room`]): [`ROOM`] times as many values, up to
/// [`MIN_TABLE`], so a short join does not fill a table far longer than
/// both its sides.
pub(crate) fn room(rows: usize) -> usize {
    ROOM.saturating_mul(rows).min(MIN_TABLE)
}

/// A join's right side, its keys numbered and its rows grouped by key (see
/// the [module documentation](self)).
pub(crate) struct JoinBuild<'a> {
    right: &'a DataFrame,
    left_on: Vec<String>,
    right_on: Vec<String>,
    how: JoinType,
    options: JoinOptions,
    // How each right key column numbers its keys, in key order.
    keys: Vec<KeyIds<'a>>,
    // How the ids of the key columns after the first fold into one key
    // per row.
    folds: Vec<Fold>,
    slots: Slots,
    // For an outer join, the right rows some part matched, a bit each.
    matched: Vec<AtomicU64>,
    // A part's columns without rows, for the unmatched rows.
    template: OnceLock<DataFrame>,
    // The rows probed so far.
    probed: AtomicUsize,
}

// How a right key column numbers its keys: each key that can match gets an
// id below `n`, and `null` is the id of the null key (`NONE` when nulls
// match nothing).
struct KeyIds<'a> {
    numbering: Numbering<'a>,
    null: u32,
    n: u64,
}

enum Numbering<'a> {
    // Integer or temporal values, by their offset from the smallest one,
    // `lo`, up to `top`: the offset itself is the id when `ids` is `None`
    // (the null key is `top + 1`), else `ids` numbers the offsets by first
    // appearance (the null key is the number of right rows).
    Ints {
        lo: i128,
        top: u64,
        ids: Option<HashMap<u64, u32>>,
    },
    // The keys `join_keys` gives (so null and NaN already follow the
    // options), by first appearance.
    Num(HashMap<NumKey, u32>),
    // Strings by first appearance; the null key is numbered with them.
    Str(HashMap<&'a str, u32>),
}

// The step that adds a key column's ids (`n` of them) to the composite
// key of the columns before it: when the composite keys so far times `n`
// would not fit a `u64`, they are numbered first (by first appearance on
// the right; a left key that is not there matches nothing).
struct Fold {
    renumber: Option<HashMap<u64, u32>>,
    n: u64,
    // How many composite keys there are after it.
    width: u64,
}

// The right rows of each composite key, in row order. A key is its own
// slot unless `slot_of` numbers them.
struct Slots {
    slot_of: Option<HashMap<u64, u32>>,
    rows: SlotRows,
}

enum SlotRows {
    // Each slot has one row at most: `rows[s]` (`NONE`: none).
    One(Vec<u32>),
    // The rows of slot `s` are `rows[offsets[s]..offsets[s + 1]]`.
    Many { offsets: Vec<u32>, rows: Vec<u32> },
}

/// Row pairs of a join: left row `lefts[i]` with right row `rights[i]`,
/// none where `valid` (when there) is unset.
#[derive(Default)]
pub(crate) struct RowPairs {
    pub(crate) lefts: Vec<u32>,
    pub(crate) rights: Vec<u32>,
    pub(crate) valid: Option<BooleanBuffer>,
}

impl RowPairs {
    /// Each of the `rows` rows `0..rows` with the rows `matches` gives for
    /// it, in that order, or, when `keep_unmatched`, with none when it
    /// gives none.
    pub(crate) fn collect<'m>(
        rows: usize,
        keep_unmatched: bool,
        mut matches: impl FnMut(usize) -> &'m [u32],
    ) -> RowPairs {
        let (mut lefts, mut rights) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        // The validity of `rights`, once a row has no match.
        let mut valid: Option<BooleanBufferBuilder> = None;
        for i in 0..rows {
            let matches = matches(i);
            if matches.is_empty() {
                if keep_unmatched {
                    let valid = valid.get_or_insert_with(|| {
                        let mut v = BooleanBufferBuilder::new(rows.max(rights.len() + 1));
                        v.append_n(rights.len(), true);
                        v
                    });
                    valid.append(false);
                    lefts.push(i as u32);
                    rights.push(0);
                }
                continue;
            }
            lefts.extend(std::iter::repeat_n(i as u32, matches.len()));
            rights.extend_from_slice(matches);
            if let Some(valid) = &mut valid {
                valid.append_n(matches.len(), true);
            }
        }
        RowPairs {
            lefts,
            rights,
            valid: valid.map(|mut v| v.finish()),
        }
    }

    /// The left and right row indices, null where a row has none.
    pub(crate) fn into_arrays(self) -> (UInt32Array, UInt32Array) {
        self.with_unmatched(Vec::new())
    }

    /// [`RowPairs::into_arrays`] followed by the right rows `unmatched`,
    /// each with no left row (an outer join's unmatched rows).
    pub(crate) fn with_unmatched(mut self, unmatched: Vec<u32>) -> (UInt32Array, UInt32Array) {
        let (n, extra) = (self.lefts.len(), unmatched.len());
        let valid = |matched: Option<&BooleanBuffer>, unmatched: bool| {
            let mut v = BooleanBufferBuilder::new(n + extra);
            match matched {
                Some(b) => v.append_buffer(b),
                None => v.append_n(n, true),
            }
            v.append_n(extra, unmatched);
            NullBuffer::new(v.finish())
        };
        let left_nulls = (extra > 0).then(|| valid(None, false));
        let right_nulls = match self.valid {
            Some(b) if extra > 0 => Some(valid(Some(&b), true)),
            b => b.map(NullBuffer::new),
        };
        self.lefts.resize(n + extra, 0);
        self.rights.extend(unmatched);
        let lefts = UInt32Array::new(ScalarBuffer::from(self.lefts), left_nulls);
        let rights = UInt32Array::new(ScalarBuffer::from(self.rights), right_nulls);
        (lefts, rights)
    }

    /// The pairs of consecutive parts of a left side, each with the row
    /// its part starts at, stacked in order.
    pub(crate) fn stack(parts: Vec<(usize, RowPairs)>) -> RowPairs {
        if let [(0, _)] = parts[..] {
            return parts.into_iter().next().expect("one part").1;
        }
        let total = parts.iter().map(|(_, p)| p.lefts.len()).sum();
        let (mut lefts, mut rights) = (Vec::with_capacity(total), Vec::with_capacity(total));
        let mut valid = (parts.iter().any(|(_, p)| p.valid.is_some()))
            .then(|| BooleanBufferBuilder::new(total));
        for (start, part) in parts {
            let start = start as u32;
            lefts.extend(part.lefts.iter().map(|&l| l + start));
            rights.extend_from_slice(&part.rights);
            if let Some(valid) = &mut valid {
                match &part.valid {
                    Some(b) => valid.append_buffer(b),
                    None => valid.append_n(part.lefts.len(), true),
                }
            }
        }
        RowPairs {
            lefts,
            rights,
            valid: valid.map(|mut v| v.finish()),
        }
    }
}

impl<'a> JoinBuild<'a> {
    /// The right side `right` of a join of kind `how` on the key columns
    /// `left_on` (of the left side) and `right_on` (of `right`), with
    /// `options`. Fails when the keys are not as the eager join wants them
    /// (as many on each side, columns of `right` with join semantics) or
    /// when `right` has too many rows to be indexed with `u32`.
    pub(crate) fn new(
        right: &'a DataFrame,
        left_on: &[&str],
        right_on: &[&str],
        how: JoinType,
        options: JoinOptions,
    ) -> Result<JoinBuild<'a>, RusticFramesError> {
        Self::with_room(right, left_on, right_on, how, options, MIN_TABLE)
    }

    /// [`JoinBuild::new`] whose keys index a direct table when they span
    /// up to `room` values however short the right side ([`MIN_TABLE`] for
    /// `new`, whose left side is not known yet; see [`room`]).
    pub(crate) fn with_room(
        right: &'a DataFrame,
        left_on: &[&str],
        right_on: &[&str],
        how: JoinType,
        options: JoinOptions,
        room: usize,
    ) -> Result<JoinBuild<'a>, RusticFramesError> {
        check_key_names(left_on, right_on)?;
        let rows = right.shape().0;
        if rows >= NONE as usize {
            return Err(RusticFramesError::IndexOutOfBounds(rows));
        }
        let mut keys = Vec::with_capacity(right_on.len());
        let mut folded: Option<(Vec<u64>, u64)> = None;
        let mut folds = Vec::new();
        for name in right_on {
            let (numbering, ids) = KeyIds::number(right.column(name)?, options, rows, room)?;
            folded = Some(match folded {
                None => (widen(&ids), numbering.n),
                Some((keys, n)) => {
                    let (fold, keys) = Fold::build(keys, n, &ids, numbering.n);
                    let n = fold.width;
                    folds.push(fold);
                    (keys, n)
                }
            });
            keys.push(numbering);
        }
        let (row_keys, n) = folded.expect("at least one key");
        let slots = Slots::build(&row_keys, n, room);
        let matched = match how {
            JoinType::Outer => (0..rows.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            _ => Vec::new(),
        };
        Ok(JoinBuild {
            right,
            left_on: left_on.iter().map(|s| s.to_string()).collect(),
            right_on: right_on.iter().map(|s| s.to_string()).collect(),
            how,
            options,
            keys,
            folds,
            slots,
            matched,
            template: OnceLock::new(),
            probed: AtomicUsize::new(0),
        })
    }

    /// The join of `left` (a part of the left side) with the right side,
    /// as the eager join gives its rows; for an outer join, without the
    /// right rows that match nothing (see [`JoinBuild::unmatched`]). Fails
    /// as the eager join over these rows fails.
    pub(crate) fn probe(&self, left: &DataFrame) -> Result<DataFrame, RusticFramesError> {
        #[cfg(test)]
        PARTS_PROBED.fetch_add(1, Ordering::Relaxed);
        let _ = self.template.get_or_init(|| left.head(0));
        self.probed.fetch_add(left.shape().0, Ordering::Relaxed);
        let (lefts, rights) = self.pairs(left)?.into_arrays();
        self.columns(left, &lefts, &rights)
    }

    /// The row pairs of [`JoinBuild::probe`]: each row of `left` (a part of
    /// the left side) with the right rows it matches, in right-row order,
    /// or, unless the join is inner, with none when it matches nothing.
    /// For an outer join, marks the right rows matched.
    pub(crate) fn pairs(&self, left: &DataFrame) -> Result<RowPairs, RusticFramesError> {
        let keys = self.left_keys(left)?;
        let pairs = RowPairs::collect(keys.len(), self.how != JoinType::Inner, |i| {
            let matches = self.slots.rows_of(keys[i]);
            if !self.matched.is_empty() {
                for &r in matches {
                    let bit = 1u64 << (r % 64);
                    let word = &self.matched[r as usize / 64];
                    if word.load(Ordering::Relaxed) & bit == 0 {
                        word.fetch_or(bit, Ordering::Relaxed);
                    }
                }
            }
            matches
        });
        Ok(pairs)
    }

    /// For an outer join, after every part was probed: the right rows no
    /// part matched, in right-row order, with nulls for the left columns,
    /// as the eager outer join gives them after the matched rows; `None`
    /// for other joins. Fails as the eager join over these rows fails, or
    /// when no part was probed (the left columns are not known).
    pub(crate) fn unmatched(&self) -> Result<Option<DataFrame>, RusticFramesError> {
        if self.how != JoinType::Outer {
            return Ok(None);
        }
        let Some(template) = self.template.get() else {
            return Err(RusticFramesError::OperationNotSupported(
                "an outer join's unmatched rows before any part was probed".to_string(),
            ));
        };
        let (lefts, rights) = RowPairs::default().with_unmatched(self.unmatched_rows());
        self.columns(template, &lefts, &rights).map(Some)
    }

    /// For an outer join, the right rows that no pair matched so far, in
    /// right-row order.
    pub(crate) fn unmatched_rows(&self) -> Vec<u32> {
        (0..self.right.shape().0 as u32)
            .filter(|&r| {
                self.matched[r as usize / 64].load(Ordering::Relaxed) & (1u64 << (r % 64)) == 0
            })
            .collect()
    }

    /// Whether the eager join of the rows probed so far with the right side
    /// would not fail on their number: they must be fewer than `u32::MAX`
    /// (which is no row index), and a join on several keys must have fewer
    /// than `u32::MAX` rows on both sides together.
    pub(crate) fn fits(&self) -> bool {
        let probed = self.probed.load(Ordering::Relaxed);
        let limit = u32::MAX as usize;
        probed < limit && (self.keys.len() == 1 || probed + self.right.shape().0 < limit)
    }

    /// Whether the composite keys of the right rows were numbered again on
    /// the way, as they would not fit a `u64` (for the tests).
    #[cfg(test)]
    fn renumbers(&self) -> bool {
        self.folds.iter().any(|f| f.renumber.is_some())
    }

    /// Counts `rows` rows as probed so far (for the tests).
    #[cfg(test)]
    fn set_probed(&self, rows: usize) {
        self.probed.store(rows, Ordering::Relaxed);
    }

    // The joined frame of `left`'s rows `lefts` (null: none) and the right
    // rows `rights` (null: none).
    fn columns(
        &self,
        left: &DataFrame,
        lefts: &UInt32Array,
        rights: &UInt32Array,
    ) -> Result<DataFrame, RusticFramesError> {
        let left_on: Vec<&str> = self.left_on.iter().map(String::as_str).collect();
        let right_on: Vec<&str> = self.right_on.iter().map(String::as_str).collect();
        join_columns(
            left, self.right, &left_on, &right_on, self.how, lefts, rights,
        )
    }

    // The composite key of each row of `left`, `NO_KEY` for a row whose
    // keys cannot match.
    fn left_keys(&self, left: &DataFrame) -> Result<Vec<u64>, RusticFramesError> {
        let left_on: Vec<&str> = self.left_on.iter().map(String::as_str).collect();
        let right_on: Vec<&str> = self.right_on.iter().map(String::as_str).collect();
        let pairs = check_keys(left, self.right, &left_on, &right_on)?;
        let mut folded: Option<Vec<u64>> = None;
        for (j, (&(col, _), numbering)) in pairs.iter().zip(&self.keys).enumerate() {
            let ids = numbering.ids_of(col, self.options)?;
            folded = Some(match folded {
                None => widen(&ids),
                Some(keys) => self.folds[j - 1].apply(keys, &ids),
            });
        }
        Ok(folded.expect("at least one key"))
    }
}

/// Parts probed so far by every join in the process, for the tests to
/// check that a join was streamed (it only grows, so concurrent tests can
/// only add to it).
#[cfg(test)]
static PARTS_PROBED: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn parts_probed() -> usize {
    PARTS_PROBED.load(Ordering::Relaxed)
}

// Ids as composite keys of one column.
fn widen(ids: &[u32]) -> Vec<u64> {
    ids.iter()
        .map(|&id| if id == NONE { NO_KEY } else { u64::from(id) })
        .collect()
}

impl<'a> KeyIds<'a> {
    // The numbering of the right key column `col` (of `rows` rows, in a
    // build with room `room`) and the id of each of its rows.
    fn number(
        col: &'a Series,
        options: JoinOptions,
        rows: usize,
        room: usize,
    ) -> Result<(KeyIds<'a>, Vec<u32>), RusticFramesError> {
        let ranged = crate::dtype::with_primitive_type!(
            col.dtype(),
            int | temporal,
            |T| int_ids(col.primitive::<T>()?, options, rows, room),
            None
        );
        if let Some(found) = ranged {
            return Ok(found);
        }
        Ok(match join_keys(col, options)? {
            KeyColumn::Str(arr) => {
                let mut map: HashMap<&'a str, u32> = HashMap::with_capacity(rows);
                let mut null = NONE;
                let mut n = 0u32;
                let mut ids = Vec::with_capacity(arr.len());
                for i in 0..arr.len() {
                    let id = match arr.is_valid(i) {
                        true => *map.entry(arr.value(i)).or_insert(n),
                        false if options.nulls_equal && null == NONE => n,
                        false if options.nulls_equal => null,
                        false => NONE,
                    };
                    if id == n {
                        n += 1;
                        if !arr.is_valid(i) {
                            null = id;
                        }
                    }
                    ids.push(id);
                }
                let numbering = KeyIds {
                    numbering: Numbering::Str(map),
                    null,
                    n: u64::from(n),
                };
                (numbering, ids)
            }
            KeyColumn::Num(keys) => {
                let mut map: HashMap<NumKey, u32> = HashMap::with_capacity(rows);
                let ids = keys
                    .iter()
                    .map(|key| match key {
                        Some(key) => {
                            let next = map.len() as u32;
                            *map.entry(*key).or_insert(next)
                        }
                        None => NONE,
                    })
                    .collect();
                let n = map.len() as u64;
                let numbering = KeyIds {
                    numbering: Numbering::Num(map),
                    null: NONE,
                    n,
                };
                (numbering, ids)
            }
        })
    }

    // The id of each row of the left key column `col` (`NONE` for a key
    // the right column does not have).
    fn ids_of(&self, col: &Series, options: JoinOptions) -> Result<Vec<u32>, RusticFramesError> {
        match &self.numbering {
            Numbering::Ints { lo, top, ids } => {
                let (lo, top, ids) = (*lo, *top, ids.as_ref());
                let typed = crate::dtype::with_primitive_type!(
                    col.dtype(),
                    int | temporal,
                    |T| Some(int_probe(col.primitive::<T>()?, lo, top, ids, self.null)),
                    None
                );
                if let Some(ids) = typed {
                    return Ok(ids);
                }
                let id = |key: &Option<NumKey>| match *key {
                    None => NONE,
                    Some(NA_KEY) => self.null,
                    Some(key) => key_int(key).map_or(NONE, |v| offset_id(v, lo, top, ids)),
                };
                match join_keys(col, options)? {
                    KeyColumn::Num(keys) => Ok(keys.iter().map(id).collect()),
                    KeyColumn::Str(_) => Err(crate::expected_array("matching key columns")),
                }
            }
            Numbering::Num(map) => match join_keys(col, options)? {
                KeyColumn::Num(keys) => Ok(keys
                    .iter()
                    .map(|key| key.and_then(|k| map.get(&k).copied()).unwrap_or(NONE))
                    .collect()),
                KeyColumn::Str(_) => Err(crate::expected_array("matching key columns")),
            },
            Numbering::Str(map) => match join_keys(col, options)? {
                KeyColumn::Str(arr) => Ok((0..arr.len())
                    .map(|i| match arr.is_valid(i) {
                        true => map.get(arr.value(i)).copied().unwrap_or(NONE),
                        false => self.null,
                    })
                    .collect()),
                KeyColumn::Num(_) => Err(crate::expected_array("matching key columns")),
            },
        }
    }
}

// The numbering of an integer or temporal right key column of `rows` rows
// (in a build with room `room`), by offset from its smallest value, and
// each row's id. `None` when it has no valid value.
fn int_ids<'a, T>(
    arr: &PrimitiveArray<T>,
    options: JoinOptions,
    rows: usize,
    room: usize,
) -> Option<(KeyIds<'a>, Vec<u32>)>
where
    T: ArrowPrimitiveType,
    T::Native: Kernels + Into<i128>,
{
    let (lo, hi) = value_range(arr)?;
    // Integer and temporal values differ by less than 2^64.
    let top = (hi - lo) as u64;
    let offset = |v: T::Native| (Into::<i128>::into(v) - lo) as u64;
    let nulls = arr.nulls().filter(|n| n.null_count() > 0);
    let valid = |row: usize| nulls.is_none_or(|n| n.is_valid(row));
    if top < (ROOM * rows).max(room) as u64 && top < u64::from(NONE) - 1 {
        let null = if options.nulls_equal {
            top as u32 + 1
        } else {
            NONE
        };
        let ids = (arr.values().iter().enumerate())
            .map(|(row, &v)| if valid(row) { offset(v) as u32 } else { null })
            .collect();
        let numbering = KeyIds {
            numbering: Numbering::Ints { lo, top, ids: None },
            null,
            n: top + 2,
        };
        return Some((numbering, ids));
    }
    let null = if options.nulls_equal {
        rows as u32
    } else {
        NONE
    };
    let mut map: HashMap<u64, u32> = HashMap::with_capacity(rows);
    let ids = (arr.values().iter().enumerate())
        .map(|(row, &v)| match valid(row) {
            true => {
                let next = map.len() as u32;
                *map.entry(offset(v)).or_insert(next)
            }
            false => null,
        })
        .collect();
    let numbering = KeyIds {
        numbering: Numbering::Ints {
            lo,
            top,
            ids: Some(map),
        },
        null,
        n: rows as u64 + 1,
    };
    Some((numbering, ids))
}

// The ids of an integer or temporal left key column against a right one
// numbered by offset from `lo` (up to `top`, through `ids` if any), `null`
// for a null.
fn int_probe<T>(
    arr: &PrimitiveArray<T>,
    lo: i128,
    top: u64,
    ids: Option<&HashMap<u64, u32>>,
    null: u32,
) -> Vec<u32>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128>,
{
    let id = |v: T::Native| offset_id(Into::<i128>::into(v), lo, top, ids);
    match arr.nulls().filter(|n| n.null_count() > 0) {
        None => arr.values().iter().map(|&v| id(v)).collect(),
        Some(nulls) => arr
            .values()
            .iter()
            .zip(nulls.iter())
            .map(|(&v, valid)| if valid { id(v) } else { null })
            .collect(),
    }
}

// The id of the integer `v` in a numbering by offset from `lo`, up to
// `top`.
#[inline]
fn offset_id(v: i128, lo: i128, top: u64, ids: Option<&HashMap<u64, u32>>) -> u32 {
    let off = v - lo;
    if !(0..=i128::from(top)).contains(&off) {
        return NONE;
    }
    match ids {
        None => off as u32,
        Some(ids) => ids.get(&(off as u64)).copied().unwrap_or(NONE),
    }
}

impl Fold {
    // The fold of a key column's ids (`n` of them) into the right rows'
    // composite keys so far (`width` of them), and the new keys.
    fn build(keys: Vec<u64>, width: u64, ids: &[u32], n: u64) -> (Fold, Vec<u64>) {
        let fits = width.checked_mul(n).is_some_and(|w| w < NO_KEY);
        let (renumber, keys) = if fits {
            (None, keys)
        } else {
            let mut map: HashMap<u64, u32> = HashMap::with_capacity(keys.len());
            let keys = keys
                .iter()
                .map(|&key| match key {
                    NO_KEY => NO_KEY,
                    key => {
                        let next = map.len() as u32;
                        u64::from(*map.entry(key).or_insert(next))
                    }
                })
                .collect();
            (Some(map), keys)
        };
        // Renumbered keys are fewer than `u32::MAX`, and so are the ids.
        let before = renumber.as_ref().map_or(width, |m| m.len() as u64);
        let fold = Fold {
            renumber,
            n,
            width: before * n,
        };
        let keys = fold.mix(keys, ids);
        (fold, keys)
    }

    // The left rows' composite keys after this fold.
    fn apply(&self, keys: Vec<u64>, ids: &[u32]) -> Vec<u64> {
        let keys = match &self.renumber {
            None => keys,
            Some(map) => keys
                .iter()
                .map(|key| map.get(key).map_or(NO_KEY, |&k| u64::from(k)))
                .collect(),
        };
        self.mix(keys, ids)
    }

    fn mix(&self, mut keys: Vec<u64>, ids: &[u32]) -> Vec<u64> {
        for (key, &id) in keys.iter_mut().zip(ids) {
            *key = match (*key, id) {
                (NO_KEY, _) | (_, NONE) => NO_KEY,
                (key, id) => key * self.n + u64::from(id),
            };
        }
        keys
    }
}

impl Slots {
    // The right rows of each of the `width` composite keys `keys` (one per
    // right row), in a build with room `room`.
    fn build(keys: &[u64], width: u64, room: usize) -> Slots {
        // A range numbering's null key comes after its `span` values.
        let room = (ROOM * keys.len()).max(room) as u64 + 1;
        let direct = width <= room && width < u64::from(NONE);
        let (slot_of, slots, n) = if direct {
            let slots: Vec<u32> = keys
                .iter()
                .map(|&k| if k == NO_KEY { NONE } else { k as u32 })
                .collect();
            (None, slots, width as usize)
        } else {
            let mut map: HashMap<u64, u32> = HashMap::with_capacity(keys.len());
            let slots: Vec<u32> = keys
                .iter()
                .map(|&key| match key {
                    NO_KEY => NONE,
                    key => {
                        let next = map.len() as u32;
                        *map.entry(key).or_insert(next)
                    }
                })
                .collect();
            let n = map.len();
            (Some(map), slots, n)
        };
        let rows = SlotRows::one(&slots, n).unwrap_or_else(|| SlotRows::many(&slots, n));
        Slots { slot_of, rows }
    }

    // The right rows of composite key `key`, in row order.
    fn rows_of(&self, key: u64) -> &[u32] {
        if key == NO_KEY {
            return &[];
        }
        let slot = match &self.slot_of {
            None => key as usize,
            Some(map) => match map.get(&key) {
                Some(&s) => s as usize,
                None => return &[],
            },
        };
        match &self.rows {
            SlotRows::One(rows) => match rows.get(slot) {
                Some(row) if *row != NONE => std::slice::from_ref(row),
                _ => &[],
            },
            SlotRows::Many { offsets, rows } => match offsets.get(slot + 1) {
                Some(&end) => &rows[offsets[slot] as usize..end as usize],
                None => &[],
            },
        }
    }
}

impl SlotRows {
    // The row of each of the `n` slots of the rows' `slots`, when no two
    // rows share one.
    fn one(slots: &[u32], n: usize) -> Option<SlotRows> {
        let mut rows = vec![NONE; n];
        for (row, &s) in slots.iter().enumerate() {
            if s != NONE {
                let at = &mut rows[s as usize];
                if *at != NONE {
                    return None;
                }
                *at = row as u32;
            }
        }
        Some(SlotRows::One(rows))
    }

    // The rows of each of the `n` slots of the rows' `slots`, by a stable
    // counting sort.
    fn many(slots: &[u32], n: usize) -> SlotRows {
        let mut offsets = vec![0u32; n + 1];
        for &s in slots {
            if s != NONE {
                offsets[s as usize + 1] += 1;
            }
        }
        for s in 1..=n {
            offsets[s] += offsets[s - 1];
        }
        let mut rows = vec![0u32; offsets[n] as usize];
        for (row, &s) in slots.iter().enumerate() {
            if s != NONE {
                let at = &mut offsets[s as usize];
                rows[*at as usize] = row as u32;
                *at += 1;
            }
        }
        // Each slot's cursor ended where the next slot starts.
        offsets.copy_within(0..n, 1);
        offsets[0] = 0;
        SlotRows::Many { offsets, rows }
    }
}

#[cfg(test)]
mod tests;
