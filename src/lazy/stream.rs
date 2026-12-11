//! The streaming executor: a chain of filters, `select`s and
//! `with_columns` over one source, and a group-by after it, run as a
//! pipeline over morsels.
//!
//! A pipeline's source is a Parquet scan, decoded a chunk of row groups at
//! a time, or a frame in memory (a `DataFrame` source or the result of a
//! step that needs its whole input, such as a join). The source is cut
//! into morsels of [`MORSEL_ROWS`] rows, counted from the first row (of the
//! frame, or of each Parquet chunk); each morsel goes through the whole
//! chain on one task, by the same eager calls (`execute::apply`). Every
//! step of the chain computes each row from that row alone.
//!
//! A pipeline ends in one of two ways ([`End`]). Its morsels' rows are
//! stacked in morsel order by a [`Collector`]: the result is the eager
//! chain's bit for bit, whatever the thread count or the order in which
//! morsels finish. Or, when the chain ends in a group-by, each morsel is
//! aggregated on its own task (`groupby::partial`), and the partials are
//! merged in morsel order (`groupby::merge`): the eager group-by's groups,
//! keys and exact aggregates, and float sums and means that differ from
//! the eager ones only in their last digits. These depend on the morsel
//! boundaries, which are fixed by the source, not on threads or timing.
//!
//! Errors are not reported from the morsels: an eager error message can
//! name a row by its index in the whole input, and which error the eager
//! chain reports depends on the order of its steps over all rows (a
//! `select` evaluates its expressions one after the other over every row).
//! So as soon as a morsel fails the pipeline stops, and the chain runs
//! again eagerly over the whole input, which gives the eager error, the
//! only one ever reported. The same goes for a Parquet chunk that cannot be
//! decoded, and for a group-by whose partials cannot be merged (a morsel's
//! or a group's integer sum that does not fit its type).
//!
//! A chain that ends in a group-by always streams. Other chains stream
//! only with a filter: without one every row goes through, and the eager
//! steps share the columns they do not change (a `select` of columns, the
//! columns `with_columns` keeps) where collecting morsels would copy them.
//!
//! Morsels run a window at a time (a Parquet chunk, or as many rows of a
//! frame): with the `rayon` feature, the morsels of a window run in
//! parallel on the current pool (`ThreadPool::install` chooses it) while
//! the next window is read and the results of the last one are appended;
//! without it the same code runs on the calling thread.

use super::execute::{apply, strs};
use super::plan::LogicalPlan;
use super::sink::Collector;
use crate::dataframe::groupby::{merge, partial};
use crate::io::parquet::{read_scan, scan_chunks};
use crate::{DataFrame, RusticFramesError};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows per morsel (measured on TPC-H q1 and q6 at SF1: faster than
/// 262,144 rows or whole row groups of 1,048,576).
pub(super) const MORSEL_ROWS: usize = 65_536;

/// Consecutive Parquet row groups are decoded together until they hold at
/// least this many rows (one row group as pandas and `tpchgen` write
/// them), so that small row groups do not make tiny decoding tasks; a
/// frame's morsels run in windows of as many rows.
const CHUNK_ROWS: usize = 1_048_576;

/// A morsel's integer group keys are numbered with a direct table, not
/// hashed, when their range is at most twice this many times the morsel's
/// input rows (see `keys::dense_ids`), however many rows its steps keep:
/// a table of 2 MiB at most for a whole morsel, where the eager group-by
/// sizes its table for its whole input. Hashing a morsel's keys costs
/// more than a table of this size (TPC-H q10 groups the rows of a join
/// by `o_custkey`, which spans 150,000 values).
const TABLE_ROOM: usize = 4;

/// How a pipeline cuts its input: [`Morsels::DEFAULT`] outside tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct Morsels {
    /// Rows per morsel.
    pub(super) rows: usize,
    /// Minimum rows of a chunk of Parquet row groups decoded together, and
    /// rows of a window of a frame's morsels.
    pub(super) chunk_rows: usize,
}

impl Morsels {
    /// The sizes `collect` uses.
    pub(super) const DEFAULT: Morsels = Morsels {
        rows: MORSEL_ROWS,
        chunk_rows: CHUNK_ROWS,
    };
}

/// Whether `node` is a step of a pipeline: one that computes each output
/// row from one input row, and so can run on any slice of its input.
pub(super) fn streams(node: &LogicalPlan) -> bool {
    matches!(
        node,
        LogicalPlan::Filter { .. } | LogicalPlan::Select { .. } | LogicalPlan::WithColumns { .. }
    )
}

/// What a pipeline ends in.
#[derive(Clone, Copy)]
pub(super) enum End<'a> {
    /// The rows its steps keep, stacked in order.
    Collect,
    /// The group-by of those rows by this `Aggregate` node.
    Aggregate(&'a LogicalPlan),
}

impl End<'_> {
    // Whether a pipeline of `ops` ending here streams. Without a filter
    // a chain keeps every row, and collecting its morsels would copy the
    // columns that the eager steps share; a group-by never keeps its rows.
    fn streams(self, ops: &[&LogicalPlan]) -> bool {
        match self {
            End::Collect => ops
                .iter()
                .any(|op| matches!(op, LogicalPlan::Filter { .. })),
            End::Aggregate(_) => true,
        }
    }
}

/// `ops` (pipeline steps, in the order they apply) over `input`, then
/// `end`: the eager chain's result or error.
pub(super) fn over_frame(
    input: DataFrame,
    ops: &[&LogicalPlan],
    end: End,
    morsels: Morsels,
) -> Result<DataFrame, RusticFramesError> {
    let ranges = morsel_ranges(input.shape().0, morsels.rows);
    if ranges.len() > 1 && end.streams(ops) {
        let window = (morsels.chunk_rows / morsels.rows).max(1);
        let windows: Vec<&[Range<usize>]> = ranges.chunks(window).collect();
        let load = |w: usize| {
            let ranges: &[Range<usize>] = windows.get(w)?;
            Some(ranges.iter().map(|r| slice(&input, r.clone())).collect())
        };
        if let Some(df) = drive(windows.len(), load, input.shape().0, ops, end) {
            return Ok(df);
        }
    }
    eagerly(input, ops, end)
}

/// `ops` (pipeline steps, in the order they apply) over the Parquet scan
/// `scan`, then `end`: the eager chain's result or error over `read_scan`.
pub(super) fn over_scan(
    scan: &LogicalPlan,
    ops: &[&LogicalPlan],
    end: End,
    morsels: Morsels,
) -> Result<DataFrame, RusticFramesError> {
    let LogicalPlan::ParquetScan {
        path,
        schema,
        projection,
    } = scan
    else {
        unreachable!("over_scan reads a Parquet scan")
    };
    let projection = projection.as_deref();
    let eager = || eagerly(read_scan(path, schema, projection)?, ops, end);
    if !end.streams(ops) {
        return eager();
    }
    // The checks `read_scan` makes first (the file opens, its schema has
    // not changed), with its errors.
    let chunks = scan_chunks(path, schema, projection, morsels.chunk_rows)?;
    if chunks.rows() <= morsels.rows || chunks.schema().fields().is_empty() {
        return eager();
    }
    let load = |i: usize| chunks.read(i, morsels.rows);
    match drive(chunks.len(), load, chunks.rows(), ops, end) {
        Some(df) => Ok(df),
        None => eager(),
    }
}

// The eager chain: each step over the whole result of the one before,
// then `end`.
fn eagerly(
    input: DataFrame,
    ops: &[&LogicalPlan],
    end: End,
) -> Result<DataFrame, RusticFramesError> {
    let rows = steps(input, ops)?;
    match end {
        End::Collect => Ok(rows),
        End::Aggregate(node) => apply(node, vec![rows]),
    }
}

// Each of `ops` over the whole result of the one before.
fn steps(input: DataFrame, ops: &[&LogicalPlan]) -> Result<DataFrame, RusticFramesError> {
    ops.iter().try_fold(input, |df, op| apply(op, vec![df]))
}

// The `windows` windows of morsels `load` gives (`None`: it cannot), of
// `rows` rows in all, through `ops` and into `end`. `None` as soon as a
// window cannot be loaded, a morsel fails or the results cannot be
// collected or merged.
fn drive(
    windows: usize,
    load: impl Fn(usize) -> Option<Vec<DataFrame>> + Sync,
    rows: usize,
    ops: &[&LogicalPlan],
    end: End,
) -> Option<DataFrame> {
    match end {
        End::Collect => {
            let mut sink: Option<Collector> = None;
            pump(
                windows,
                load,
                ops,
                |df, _| Some(df),
                |frames| collect(&mut sink, frames, rows),
            )?;
            sink?.finish()
        }
        End::Aggregate(node) => {
            let LogicalPlan::Aggregate {
                keys,
                options,
                aggs,
                ..
            } = node
            else {
                unreachable!("an aggregate pipeline ends in an `Aggregate` node")
            };
            let keys = strs(keys);
            let partial = |df: DataFrame, rows: usize| {
                partial(&df, &keys, *options, aggs, TABLE_ROOM * rows).ok()
            };
            let mut parts = Vec::new();
            pump(windows, load, ops, partial, |done| {
                parts.extend(done);
                true
            })?;
            merge(&parts, &keys, *options, aggs).ok()
        }
    }
}

// Runs the morsels of each window `load` gives through `ops`, then `part`,
// and gives `append` their parts in morsel order: while the morsels of a
// window run, the next window is loaded and the parts of the last one
// are appended. `None` as soon as a window cannot be loaded, a morsel or
// its part fails, or `append` returns `false`.
fn pump<P: Send>(
    windows: usize,
    load: impl Fn(usize) -> Option<Vec<DataFrame>> + Sync,
    ops: &[&LogicalPlan],
    part: impl Fn(DataFrame, usize) -> Option<P> + Sync,
    mut append: impl FnMut(Vec<P>) -> bool + Send,
) -> Option<()> {
    let failed = AtomicBool::new(false);
    let mut done: Vec<P> = Vec::new();
    let mut next = load(0);
    for w in 0..windows {
        let morsels = next.take()?;
        let last = std::mem::take(&mut done);
        let ((ran, appended), ahead) = join(
            || {
                join(
                    || run_morsels(morsels, ops, &part, &failed),
                    || append(last),
                )
            },
            || if w + 1 < windows { load(w + 1) } else { None },
        );
        if !appended {
            return None;
        }
        done = ran?;
        next = ahead;
    }
    append(done).then_some(())
}

// Appends `frames` to `sink`, which the first frame starts, for `rows`
// rows at most; `false` if they cannot be collected.
fn collect(sink: &mut Option<Collector>, frames: Vec<DataFrame>, rows: usize) -> bool {
    let Some(first) = frames.first() else {
        return true;
    };
    sink.get_or_insert_with(|| Collector::new(first, rows))
        .append(frames)
}

// The morsels of `len` rows: ranges of `rows` rows, the last one shorter.
fn morsel_ranges(len: usize, rows: usize) -> Vec<Range<usize>> {
    (0..len.div_ceil(rows))
        .map(|m| m * rows..((m + 1) * rows).min(len))
        .collect()
}

// `inputs` (morsels) through `ops`, then `part`, one task each, parts in
// order. `None` if any fails (and then `failed` is set, so the tasks not
// yet started do nothing).
fn run_morsels<P: Send>(
    inputs: Vec<DataFrame>,
    ops: &[&LogicalPlan],
    part: &(impl Fn(DataFrame, usize) -> Option<P> + Sync),
    failed: &AtomicBool,
) -> Option<Vec<P>> {
    let morsel = |input: DataFrame| -> Option<P> {
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        #[cfg(test)]
        MORSELS_RUN.fetch_add(1, Ordering::Relaxed);
        let rows = input.shape().0;
        let out = steps(input, ops).ok().and_then(|df| part(df, rows));
        if out.is_none() {
            failed.store(true, Ordering::Relaxed);
        }
        out
    };
    #[cfg(feature = "rayon")]
    let outputs: Vec<Option<P>> = {
        use rayon::prelude::*;
        inputs.into_par_iter().map(morsel).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let outputs: Vec<Option<P>> = inputs.into_iter().map(morsel).collect();
    outputs.into_iter().collect()
}

// Rows `range` of `df`, sharing its arrays.
fn slice(df: &DataFrame, range: Range<usize>) -> DataFrame {
    let columns = df
        .columns()
        .iter()
        .map(|s| s.with_data(s.data().slice(range.start, range.len())))
        .collect();
    DataFrame::new(columns).expect("slices of one frame's columns")
}

// `(a(), b())`: in parallel with `rayon`.
fn join<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    #[cfg(feature = "rayon")]
    {
        rayon::join(a, b)
    }
    #[cfg(not(feature = "rayon"))]
    (a(), b())
}

/// Morsels started so far by every pipeline in the process, for the tests
/// to check that a plan was streamed (it only grows, so concurrent tests
/// can only add to it).
#[cfg(test)]
static MORSELS_RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(super) fn morsels_run() -> usize {
    MORSELS_RUN.load(Ordering::Relaxed)
}
