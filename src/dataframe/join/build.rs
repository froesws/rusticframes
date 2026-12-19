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
//! values, taken and cast by the eager join's code. Keys match as in the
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
mod tests {
    use super::{JoinBuild, JoinOptions, JoinType};
    use crate::dataframe::tests::join_reference::{RefHow, reference_join};
    use crate::test_util::{Lcg, assert_bit_identical};
    use crate::{DataFrame, RusticFramesError, Series};
    use arrow::array::{
        ArrayRef, BooleanArray, Date32Array, Float64Array, Int32Array, Int64Array, StringArray,
        TimestampNanosecondArray, UInt8Array, UInt64Array,
    };
    use std::ops::Range;
    use std::sync::Arc;

    const HOWS: [JoinType; 3] = [JoinType::Inner, JoinType::Left, JoinType::Outer];

    // Rows `range` of `df`.
    fn rows(df: &DataFrame, range: Range<usize>) -> DataFrame {
        let columns = df
            .columns()
            .iter()
            .map(|s| s.with_data(s.data().slice(range.start, range.len())))
            .collect();
        DataFrame::new(columns).unwrap()
    }

    // Ways to cut `n` rows: whole, one row a part, two and three rows a
    // part, and uneven parts with empty ones.
    fn cuts(n: usize) -> Vec<Vec<usize>> {
        vec![
            vec![],
            (1..n).collect(),
            (2..n).step_by(2).collect(),
            (3..n).step_by(3).collect(),
            vec![0, 1.min(n), 1.min(n), 5.min(n), n],
        ]
    }

    // `left` cut before each row of `cuts`, each part joined with `right`
    // built once, stacked in order, then the unmatched rows of an outer
    // join.
    fn in_parts(
        left: &DataFrame,
        right: &DataFrame,
        on: (&[&str], &[&str]),
        how: JoinType,
        options: JoinOptions,
        cuts: &[usize],
    ) -> Result<DataFrame, RusticFramesError> {
        let build = JoinBuild::new(right, on.0, on.1, how, options)?;
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(left.shape().0);
        let mut parts = bounds
            .windows(2)
            .map(|w| build.probe(&rows(left, w[0]..w[1])))
            .collect::<Result<Vec<_>, _>>()?;
        parts.extend(build.unmatched()?);
        assert!(build.fits());
        DataFrame::concat(&parts)
    }

    // The independent reference join, not the eager join: the eager join
    // may share its engine with `JoinBuild`.
    fn reference(
        left: &DataFrame,
        right: &DataFrame,
        on: (&[&str], &[&str]),
        how: JoinType,
        options: JoinOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        let how = match how {
            JoinType::Inner => RefHow::Inner,
            JoinType::Left => RefHow::Left,
            JoinType::Outer => RefHow::Outer,
        };
        reference_join(left, right, on.0, on.1, how, options)
    }

    fn every_option() -> Vec<JoinOptions> {
        let mut out = Vec::new();
        for nulls_equal in [true, false] {
            for nan_is_null in [true, false] {
                out.push(
                    JoinOptions::new()
                        .nulls_equal(nulls_equal)
                        .nan_is_null(nan_is_null),
                );
            }
        }
        out
    }

    // Asserts that `left` joined with `right` in parts, however it is cut,
    // is the reference join bit for bit, with every kind and option, or fails
    // when the reference join fails.
    #[track_caller]
    fn check(left: &DataFrame, right: &DataFrame, on: (&[&str], &[&str])) {
        for options in every_option() {
            for how in HOWS {
                let want = reference(left, right, on, how, options);
                for cut in cuts(left.shape().0) {
                    let got = in_parts(left, right, on, how, options, &cut);
                    let what = format!("{how:?} on {on:?}, {options:?}, cut before {cut:?}");
                    match (&got, &want) {
                        (Ok(got), Ok(want)) => {
                            let same =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    assert_bit_identical(got, want)
                                }));
                            assert!(same.is_ok(), "{what}: the frames differ (see above)");
                        }
                        (Err(_), Err(_)) => {}
                        (got, want) => {
                            panic!("{what}: {got:?}, but the reference join gives {want:?}")
                        }
                    }
                }
            }
        }
    }

    // One key column `name` of each kind, from logical keys (`None`: null)
    // below `card`: `card` itself is NaN in a float column, `card + 1` is
    // -0.0, `card + 2` a fraction.
    fn key(kind: &str, name: &str, keys: &[Option<u64>], card: u64) -> Series {
        let ints = |f: fn(u64) -> i64| keys.iter().map(|k| k.map(f)).collect::<Vec<_>>();
        let floats = || {
            keys.iter()
                .map(|k| {
                    k.map(|v| match v {
                        v if v == card => f64::NAN,
                        v if v == card + 1 => -0.0,
                        v if v == card + 2 => 0.5,
                        v => v as f64,
                    })
                })
                .collect::<Float64Array>()
        };
        let array: ArrayRef = match kind {
            "i32" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as i32))
                    .collect::<Int32Array>(),
            ),
            "i64" => Arc::new(Int64Array::from(ints(|v| v as i64))),
            "u8" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as u8))
                    .collect::<UInt8Array>(),
            ),
            // Far apart: numbered through a hash of their offsets.
            "wide" => Arc::new(Int64Array::from(ints(|v| (v as i64 - 3) * 1_000_000_007))),
            "u64" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v + (1 << 63)))
                    .collect::<UInt64Array>(),
            ),
            // The whole range of each type.
            "u64max" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| [0, u64::MAX, 1, 1 << 63][v as usize % 4]))
                    .collect::<UInt64Array>(),
            ),
            "i64max" => Arc::new(Int64Array::from(ints(|v| {
                [i64::MIN, i64::MAX, -1, 0][v as usize % 4]
            }))),
            "f64" => Arc::new(floats()),
            "str" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| format!("k{v}")))
                    .collect::<StringArray>(),
            ),
            "date" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as i32 + 9000))
                    .collect::<Date32Array>(),
            ),
            "bool" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v % 2 == 0))
                    .collect::<BooleanArray>(),
            ),
            "ts" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as i64 * 1000))
                    .collect::<TimestampNanosecondArray>()
                    .with_timezone(if name.ends_with('r') { "+02:00" } else { "UTC" }),
            ),
            _ => unreachable!("no key kind {kind}"),
        };
        Series::new(name, array)
    }

    // `n` logical keys below `card + 3` (with the float specials), some
    // missing, from `rng`.
    fn logical(rng: &mut Lcg, n: usize, card: u64) -> Vec<Option<u64>> {
        (0..n)
            .map(|_| (rng.below(8) != 0).then(|| rng.below(card + 3)))
            .collect()
    }

    // A left and a right frame with key columns of the kinds `kinds` (left,
    // right), named `l0, l1, ...` and `r0, r1, ...`, and payload columns,
    // one shared by name.
    fn frames(
        seed: u64,
        kinds: &[(&str, &str)],
        n: (usize, usize),
        card: u64,
    ) -> (DataFrame, DataFrame) {
        let mut rng = Lcg(seed);
        let side = |rng: &mut Lcg, rows: usize, right: bool| {
            let mut columns: Vec<Series> = kinds
                .iter()
                .enumerate()
                .map(|(i, (l, r))| {
                    let keys = logical(rng, rows, card);
                    let (kind, name) = if right {
                        (r, format!("r{i}r"))
                    } else {
                        (l, format!("l{i}"))
                    };
                    key(kind, &name, &keys, card)
                })
                .collect();
            let payload: Vec<Option<String>> = (0..rows)
                .map(|i| (i % 5 != 3).then(|| format!("{}{i}", if right { "r" } else { "l" })))
                .collect();
            columns.push(Series::new("p", Arc::new(StringArray::from(payload))));
            columns.push(Series::from("row", (0..rows as i64).collect::<Vec<_>>()));
            DataFrame::new(columns).unwrap()
        };
        let left = side(&mut rng, n.0, false);
        let right = side(&mut rng, n.1, true);
        (left, right)
    }

    fn names(prefix: &str, n: usize, suffix: &str) -> Vec<String> {
        (0..n).map(|i| format!("{prefix}{i}{suffix}")).collect()
    }

    #[track_caller]
    fn check_kinds(kinds: &[(&str, &str)]) {
        let left_on = names("l", kinds.len(), "");
        let right_on = names("r", kinds.len(), "r");
        let left_on: Vec<&str> = left_on.iter().map(String::as_str).collect();
        let right_on: Vec<&str> = right_on.iter().map(String::as_str).collect();
        for (seed, n, card) in [
            (1, (13, 9), 4),
            (2, (9, 14), 6),
            (3, (0, 5), 3),
            (4, (6, 0), 3),
        ] {
            let (left, right) = frames(seed, kinds, n, card);
            check(&left, &right, (&left_on, &right_on));
        }
    }

    #[test]
    fn test_single_keys_of_every_kind_join_in_parts_like_the_reference() {
        let kinds = [
            "i32", "i64", "u8", "wide", "u64", "u64max", "i64max", "f64", "str", "date", "bool",
            "ts",
        ];
        for kind in kinds {
            check_kinds(&[(kind, kind)]);
        }
    }

    #[test]
    fn test_keys_of_other_dtypes_join_in_parts_like_the_reference() {
        // Integer widths, floats against integers both ways (a fraction or
        // NaN matches no integer), integers against far apart ones.
        for kinds in [
            ("i32", "i64"),
            ("u8", "i32"),
            ("f64", "i32"),
            ("i32", "f64"),
            ("f64", "wide"),
            ("i64", "wide"),
            ("wide", "i32"),
            ("i64max", "u64max"),
            ("u64max", "f64"),
            ("u64", "i64"),
        ] {
            check_kinds(&[kinds]);
        }
    }

    #[test]
    fn test_several_keys_join_in_parts_like_the_reference() {
        check_kinds(&[("i32", "i64"), ("str", "str")]);
        check_kinds(&[("f64", "f64"), ("date", "date"), ("bool", "bool")]);
        check_kinds(&[("wide", "wide"), ("f64", "i32"), ("ts", "ts")]);
    }

    #[test]
    fn test_keys_whose_ids_overflow_join_in_parts_like_the_reference() {
        // Four integer keys spanning 300,000 values each: their composite
        // ids pass 2^64, so they are numbered again on the way.
        let span = |i: i64| vec![0, 299_999, i % 7, (i * 3) % 7, 5, 299_999, 0, 2];
        let frame = |names: [&str; 4], shift: i64| {
            let mut columns: Vec<Series> = names
                .iter()
                .zip(0i64..)
                .map(|(name, i)| Series::from(name, span(i + shift)))
                .collect();
            columns.push(Series::from("v", (0..8i64).collect::<Vec<_>>()));
            DataFrame::new(columns).unwrap()
        };
        let left = frame(["a", "b", "c", "d"], 0);
        let right = frame(["w", "x", "y", "z"], 1);
        let build = JoinBuild::new(
            &right,
            &["a", "b", "c", "d"],
            &["w", "x", "y", "z"],
            JoinType::Inner,
            JoinOptions::new(),
        )
        .unwrap();
        assert!(build.renumbers(), "the ids were never numbered again");
        check(
            &left,
            &right,
            (&["a", "b", "c", "d"], &["w", "x", "y", "z"]),
        );
        check(
            &left,
            &right,
            (&["a", "b", "c", "d"], &["x", "w", "z", "y"]),
        );
    }

    #[test]
    fn test_duplicate_keys_join_in_parts_like_the_reference() {
        // Many right rows per key, then none at all.
        let left = DataFrame::new(vec![
            Series::from(
                "k",
                vec![Some(1i64), Some(2), None, Some(1), Some(3), Some(1)],
            ),
            Series::from("v", vec![1i32, 2, 3, 4, 5, 6]),
        ])
        .unwrap();
        let right = DataFrame::new(vec![
            Series::from("k", vec![Some(1i64), None, Some(1), Some(4), Some(1), None]),
            Series::from("v", vec![10i32, 20, 30, 40, 50, 60]),
        ])
        .unwrap();
        check(&left, &right, (&["k"], &["k"]));
        check(&left, &rows(&right, 0..0), (&["k"], &["k"]));
    }

    #[test]
    fn test_outer_join_parts_fail_where_the_reference_fails() {
        // A UInt64 key above i64::MAX against Int64 keys: the outer join's
        // key column is Int64, which cannot hold it, matched or not.
        for big_on_left in [true, false] {
            let big = Series::from("k", vec![1u64, 1 << 63, 2]);
            let small = Series::from("k", vec![2i64, 1, 3]);
            let (l, r) = if big_on_left {
                (big, small)
            } else {
                (small, big)
            };
            let left = DataFrame::new(vec![l, Series::from("a", vec![1i32, 2, 3])]).unwrap();
            let right = DataFrame::new(vec![r, Series::from("b", vec![1i32, 2, 3])]).unwrap();
            check(&left, &right, (&["k"], &["k"]));
            let on: (&[&str], &[&str]) = (&["k"], &["k"]);
            assert!(reference(&left, &right, on, JoinType::Outer, JoinOptions::new()).is_err());
        }
    }

    #[test]
    fn test_a_join_build_stops_at_the_eager_joins_row_limit() {
        // The eager join fails from `u32::MAX` rows on a side, as `u32::MAX`
        // is no row index.
        let right = DataFrame::new(vec![Series::from("k", vec![1i32, 2])]).unwrap();
        let build =
            JoinBuild::new(&right, &["k"], &["k"], JoinType::Inner, JoinOptions::new()).unwrap();
        build.set_probed(u32::MAX as usize - 1);
        assert!(build.fits());
        build.set_probed(u32::MAX as usize);
        assert!(!build.fits());
    }

    #[test]
    fn test_the_parts_of_a_long_join_fit() {
        let right = DataFrame::new(vec![Series::from("k", vec![1i32, 2])]).unwrap();
        let left = DataFrame::new(vec![Series::from("k", vec![2i32; 100])]).unwrap();
        for on in [vec!["k"], vec!["k", "k2"]] {
            let (left, right) = match on.len() {
                1 => (left.clone(), right.clone()),
                _ => (
                    left.with_columns([crate::col("k").alias("k2")]).unwrap(),
                    right.with_columns([crate::col("k").alias("k2")]).unwrap(),
                ),
            };
            let build =
                JoinBuild::new(&right, &on, &on, JoinType::Inner, JoinOptions::new()).unwrap();
            assert!(build.fits());
            build.probe(&left).unwrap();
            assert!(build.fits());
            // As if the parts had held more rows than `u32` indexes.
            build.set_probed(u32::MAX as usize - 1);
            assert_eq!(build.fits(), on.len() == 1);
            build.set_probed(u32::MAX as usize + 1);
            assert!(!build.fits());
        }
    }
}
