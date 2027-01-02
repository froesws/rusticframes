//! The streaming executor: a chain of filters, `select`s, `with_columns`
//! and joins over one source, and a group-by, a sort, a top-k or a head
//! after it, run as a pipeline over morsels.
//!
//! A pipeline's source is a Parquet scan, decoded a chunk of row groups at
//! a time, or a frame in memory (a `DataFrame` source or the result of a
//! step that needs its whole input, such as a sort). The source is cut
//! into morsels of [`MORSEL_ROWS`] rows, counted from the first row (of the
//! frame, or of each Parquet chunk); each morsel goes through the whole
//! chain on one task, by the same eager calls (`execute::apply`). Every
//! step of the chain computes each row from that row alone, but a join,
//! which joins each morsel with its right input's rows (see [`over`]):
//! its build ([`JoinBuild`]) is made once, and gives each morsel's rows in
//! the eager join's order; an outer join's unmatched right rows come
//! after every morsel's, as in the eager join with `sort_outer` off (with it
//! on, an outer join is never a step of a chain).
//!
//! A pipeline ends in one of five ways ([`End`]). Its morsels' rows are
//! stacked in morsel order by a [`Collector`]: the result is the eager
//! chain's bit for bit, whatever the thread count or the order in which
//! morsels finish. A head stacks only the first rows it keeps, and when
//! no step of the chain can fail on values (and at most one is a join,
//! whose left input cannot reach the eager join's row limit), it stops
//! once the morsels of a window give them: the windows after it are not
//! run, and those of a Parquet scan not read (but the next one, read while
//! the window runs, whose errors are then ignored). So a corrupt page
//! past the rows a head needs may not fail the query. When a step can
//! fail, every morsel runs, for the eager error. Or, when the chain ends in a sort, each morsel's rows
//! are sorted on its task by the eager sort, stacked in morsel order, and
//! merged by their keys, then by position (`merge_sorted_runs`): rows with
//! equal keys keep their morsel's order, and a morsel's rows come after an
//! earlier morsel's, so the result is the eager sort's, bit for bit. A
//! top-k keeps only each morsel's first `k` rows by the eager top-k (the
//! only ones of the morsel that can be in the result), stacked in morsel
//! order, then takes the eager top-k of those, which breaks ties by
//! morsel, then by row: the eager top-k's rows. Or, when the chain ends in
//! a group-by, each morsel is
//! aggregated on its own task (`groupby::partial`), and the partials are
//! merged in morsel order (`groupby::merge`): the eager group-by's groups,
//! keys and exact aggregates, and float sums and means that are rounded
//! differently from the eager ones (more than the last digits, when values
//! cancel or overflow). These depend on the morsel boundaries, which are
//! fixed by the source, not on threads or timing.
//!
//! A chain over a Parquet scan that starts with a filter may apply it while
//! the chunks are read (see [`ReadFilter`]): once the filter has dropped
//! most rows of a chunk in runs of at least a morsel, as a filter on the
//! column a file is sorted by does, the next chunks decode the columns the
//! filter reads first, run it over each morsel of them, and decode the
//! other columns only for the rows it keeps, skipping the pages that hold
//! none. The morsels are still cut from the rows of the file, so each is
//! the same as when the filter runs as a step: results, float sums
//! included, do not change. A page that holds no kept row is then
//! not decoded, so a corrupt one may not fail the query, as with a column
//! the query does not read. That holds only for a chunk read filter-first
//! (never the first two chunks), for a page of a column the filter does
//! not read, and when the page header is intact.
//!
//! A scan gives string columns with few distinct values as dictionaries,
//! which filters answer once per value; they are decoded before they leave
//! the pipeline or reach a step that needs the text (see
//! [`strings`]).
//!
//! Errors are not reported from the morsels: an eager error message can
//! name a row by its index in the whole input, and which error the eager
//! chain reports depends on the order of its steps over all rows (a
//! `select` evaluates its expressions one after the other over every row).
//! So as soon as a morsel fails the pipeline stops, and the chain runs
//! again eagerly over the whole input, which gives the eager error, the
//! only one ever reported. The same goes for a Parquet chunk that cannot be
//! decoded, and for a group-by whose partials cannot be merged (a morsel's
//! or a group's integer sum that does not fit its type). A join's right
//! input runs before the pipeline, so before the steps under the join's
//! left input: a plan with a join that fails is run again without
//! streaming (`execute::collect_in`).
//!
//! A chain that ends in a group-by always streams, one that ends in a
//! top-k does when `k` is below a morsel's rows, and one that ends in a
//! head that stops early does over a Parquet scan, or with some step.
//! Other chains, a sort's included, stream only with a filter or a join: without one every row
//! goes through, and the eager steps share the columns they do not change
//! (a `select` of columns, the columns `with_columns` keeps) where
//! collecting morsels would copy them.
//!
//! Morsels run a window at a time (a Parquet chunk, or as many rows of a
//! frame): with the `rayon` feature, the morsels of a window run in
//! parallel on the current pool (`ThreadPool::install` chooses it) while
//! the next window is read and the results of the last one are appended;
//! without it the same code runs on the calling thread.

use super::execute::{apply, pairs, strs, zero_rows};
use super::optimize::analysis::{column_refs, node_may_fail};
use super::plan::LogicalPlan;
use super::sink::Collector;
use super::strings::{self, Strings};
use crate::dataframe::groupby::merge;
use crate::dataframe::join::build::JoinBuild;
use crate::dataframe::join::{JoinType, SWAP_RATIO};
use crate::io::parquet::{ScanChunks, read_scan, scan_chunks};
use crate::utils::par_map;
use crate::{DataFrame, Expr, RusticFramesError, Series};
use arrow::array::{Array, AsArray, BooleanArray};
use arrow::compute::{SlicesIterator, prep_null_mask_filter};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

mod pump;
mod window;
use pump::*;
use window::*;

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

/// A step of a pipeline as it runs.
#[derive(Clone, Copy)]
pub(super) enum Op<'a> {
    /// A filter, `select` or `with_columns`, by its eager call.
    Step(&'a LogicalPlan),
    /// A join (`node`) of the morsels with `right`, its right input's
    /// result, once `build` holds that built (`None` inside: it could not
    /// be built).
    Probe {
        node: &'a LogicalPlan,
        right: &'a DataFrame,
        build: &'a OnceLock<Option<JoinBuild<'a>>>,
    },
}

/// What a pipeline ends in.
#[derive(Clone, Copy)]
pub(super) enum End<'a> {
    /// The rows its steps keep, stacked in order.
    Collect,
    /// The group-by of those rows by this `Aggregate` node.
    Aggregate(&'a LogicalPlan),
    /// Those rows sorted by this `Sort` node.
    Sort(&'a LogicalPlan),
    /// The first rows of their sort by this `TopK` node.
    TopK(&'a LogicalPlan),
    /// Their first rows, as many as this `Head` node keeps. With `early`
    /// (as `execute` builds it), the pipeline stops once its first morsels
    /// have given them, where [`End::settled`] and [`End::sized`] find
    /// that this cannot hide an error.
    Head { node: &'a LogicalPlan, early: bool },
}

impl End<'_> {
    // Whether a pipeline of `ops` ending here, over morsels of `rows` rows
    // of a Parquet scan (`scan`) or a frame, streams. Without a filter or
    // a join a chain keeps every row, and collecting its morsels would copy
    // the columns that the eager steps share (a sort takes its rows from
    // the collected ones); a group-by never keeps its rows, a top-k keeps
    // at most `k` of a morsel's, and a head that stops early runs its
    // steps, and reads its scan, only for its first morsels.
    fn streams(self, ops: &[Op], rows: usize, scan: bool) -> bool {
        let filters = || {
            ops.iter()
                .any(|op| matches!(op, Op::Step(LogicalPlan::Filter { .. }) | Op::Probe { .. }))
        };
        match self {
            End::Collect | End::Sort(_) => filters(),
            End::Aggregate(_) => true,
            End::TopK(node) => {
                let LogicalPlan::TopK { k, .. } = node else {
                    unreachable!("a top-k pipeline ends in a `TopK` node")
                };
                *k < rows || filters()
            }
            End::Head { early, .. } => (early && (scan || !ops.is_empty())) || filters(),
        }
    }

    // This end over `ops`, whose input has the columns of `zero` (zero
    // rows; `None`: unknown): a head stops early only if no op can fail on
    // values, so that the rows after its own could give no error, and at
    // most one is a join (see `sized`).
    fn settled(self, ops: &[Op], zero: Option<&DataFrame>) -> Self {
        let End::Head { node, early: true } = self else {
            return self;
        };
        let joins = ops
            .iter()
            .filter(|op| matches!(op, Op::Probe { .. }))
            .count();
        let early = joins <= 1 && zero.is_some_and(|zero| !may_fail(ops, zero));
        End::Head { node, early }
    }

    // This end over `ops` and a source of `rows` rows: a head stops early
    // only if the eager join among `ops`, if any, cannot fail on the
    // number of its rows (its left input has at most the source's rows).
    fn sized(self, ops: &[Op], rows: usize) -> Self {
        match self {
            End::Head { node, early: true } => {
                let fits = ops.iter().all(|op| match op {
                    Op::Probe { right, .. } => {
                        rows.saturating_add(right.shape().0) < u32::MAX as usize
                    }
                    Op::Step(_) => true,
                });
                End::Head { node, early: fits }
            }
            end => end,
        }
    }
}

// Whether any of `ops`, over an input with the columns of `zero` (zero
// rows), can fail on values (`node_may_fail`, over the zero-row results
// of its inputs).
fn may_fail(ops: &[Op], zero: &DataFrame) -> bool {
    let mut rows = zero.clone();
    for op in ops {
        let (node, inputs) = match *op {
            Op::Step(node) => (node, vec![rows]),
            Op::Probe { node, right, .. } => (node, vec![rows, right.head(0)]),
        };
        if node_may_fail(node, &inputs.iter().collect::<Vec<_>>()) {
            return true;
        }
        rows = match apply(node, inputs) {
            Ok(rows) => rows,
            Err(_) => return true,
        };
    }
    false
}

/// Where a pipeline's morsels come from.
pub(super) enum Source<'a> {
    /// A frame: a `DataFrame` source, or the result of a step that needs
    /// its whole input.
    Frame(DataFrame),
    /// A Parquet scan.
    Scan(&'a LogicalPlan),
}

/// What a pipeline's morsels gave.
enum Outcome {
    /// The pipeline's result or error.
    Done(Result<DataFrame, RusticFramesError>),
    /// The rows that reached the join of op `at`, which the eager join
    /// builds on (see [`over`]): the pipeline stops there.
    Held { at: usize, left: DataFrame },
}

/// `ops` (filters, `select`s, `with_columns` and joins, in the order they
/// apply; `rights` holds the results of the joins' right inputs, in the
/// same order) over `source`, then `end`: the eager chain's result or
/// error. With `encode`, a scan may give strings as dictionaries, which stay
/// inside the pipeline (see [`strings`]).
///
/// A join streams once it is known to build on its right side, as the
/// eager join does unless its right side has more than [`SWAP_RATIO`]
/// times as many rows as its left one: the morsels' rows that reach the
/// join are held back until they are that many (the join is then built,
/// and they go on), or until the source ends: the held rows are then the
/// join's left input, which it joins eagerly, and the rest of the chain
/// streams over its result.
pub(super) fn over(
    source: Source,
    ops: &[&LogicalPlan],
    rights: Vec<DataFrame>,
    end: End,
    morsels: Morsels,
    encode: bool,
) -> Result<DataFrame, RusticFramesError> {
    over_loaded(source, None, ops, rights, end, morsels, encode)
}

/// How many windows of a Parquet scan [`over_scan_after`] reads ahead
/// while the pipeline's joins' right inputs run.
const READ_AHEAD: usize = 2;

/// [`over`] over the Parquet scan `scan`, with `rights` giving the results
/// of the joins' right inputs: while they run, the scan's first windows
/// are read (as the pipeline would read them, so results do not change),
/// in parallel with `rayon`.
pub(super) fn over_scan_after(
    scan: &LogicalPlan,
    ops: &[&LogicalPlan],
    rights: impl FnOnce() -> Result<Vec<DataFrame>, RusticFramesError> + Send,
    end: End,
    morsels: Morsels,
    encode: bool,
) -> Result<DataFrame, RusticFramesError> {
    let LogicalPlan::ParquetScan {
        path,
        schema,
        projection,
    } = scan
    else {
        unreachable!("over_scan_after reads a Parquet scan")
    };
    let chunks = match scan_chunks(path, schema, projection.as_deref(), morsels.chunk_rows) {
        Ok(chunks) if chunks.rows() > morsels.rows && !chunks.schema().fields().is_empty() => {
            encoded(chunks, encode)
        }
        _ => return over(Source::Scan(scan), ops, rights()?, end, morsels, encode),
    };
    let stop = AtomicBool::new(false);
    let read = || {
        let mut windows = Vec::new();
        while windows.len() < READ_AHEAD.min(chunks.len()) && !stop.load(Ordering::Relaxed) {
            match chunks.read(windows.len(), morsels.rows) {
                Some(window) => windows.push(window),
                None => break,
            }
        }
        windows
    };
    let (rights, read) = join(
        || {
            let rights = rights();
            stop.store(true, Ordering::Relaxed);
            rights
        },
        read,
    );
    let ahead = Ahead { chunks, read };
    over_loaded(
        Source::Scan(scan),
        Some(ahead),
        ops,
        rights?,
        end,
        morsels,
        encode,
    )
}

// `chunks`, read with their strings encoded if `encode`.
fn encoded(chunks: ScanChunks, encode: bool) -> ScanChunks {
    match encode {
        true => chunks.encode_strings(&strings::encoded_type()),
        false => chunks,
    }
}

/// A Parquet scan's chunks, and the morsels of its first windows, read.
struct Ahead {
    chunks: ScanChunks,
    read: Vec<Vec<DataFrame>>,
}

// `over`, with the scan's chunks, and its first windows, already read.
fn over_loaded(
    source: Source,
    ahead: Option<Ahead>,
    ops: &[&LogicalPlan],
    rights: Vec<DataFrame>,
    end: End,
    morsels: Morsels,
    encode: bool,
) -> Result<DataFrame, RusticFramesError> {
    let mut ahead = ahead;
    let mut rights = rights.into_iter();
    let rights: Vec<Option<DataFrame>> = ops
        .iter()
        .map(|op| match op {
            LogicalPlan::Join { .. } => rights.next(),
            _ => None,
        })
        .collect();
    let mut source = source;
    let mut start = 0;
    loop {
        let builds: Vec<OnceLock<Option<JoinBuild>>> =
            ops[start..].iter().map(|_| OnceLock::new()).collect();
        let steps: Vec<Op> = ops[start..]
            .iter()
            .zip(&rights[start..])
            .zip(&builds)
            .map(|((&node, right), build)| match right {
                Some(right) => Op::Probe { node, right, build },
                None => Op::Step(node),
            })
            .collect();
        let held = match source {
            Source::Frame(df) => over_frame(df, &steps, end, morsels),
            Source::Scan(scan) => over_scan(scan, ahead.take(), &steps, end, morsels, encode),
        };
        match held {
            Outcome::Done(result) => return result,
            Outcome::Held { at, left } => {
                let right = rights[start + at].clone().expect("a join has a right side");
                source = Source::Frame(apply(ops[start + at], vec![left, right])?);
                start += at + 1;
            }
        }
    }
}

/// `ops` (pipeline steps, in the order they apply) over `input`, then
/// `end`: the eager chain's result or error.
fn over_frame(input: DataFrame, ops: &[Op], end: End, morsels: Morsels) -> Outcome {
    let ranges = morsel_ranges(input.shape().0, morsels.rows);
    let end = end
        .settled(ops, Some(&input.head(0)))
        .sized(ops, input.shape().0);
    if ranges.len() > 1 && end.streams(ops, morsels.rows, false) {
        let window = (morsels.chunk_rows / morsels.rows).max(1);
        let windows: Vec<&[Range<usize>]> = ranges.chunks(window).collect();
        let load = |w: usize| {
            let ranges: &[Range<usize>] = windows.get(w)?;
            Some(Window::new(
                ranges.iter().map(|r| input.slice_rows(r.clone())).collect(),
            ))
        };
        let pipeline = Pipeline {
            windows: windows.len(),
            load,
            rows: input.shape().0,
            ops,
            strings: Strings::PLAIN,
        };
        if let Some(outcome) = pipeline.drive(end) {
            return outcome;
        }
    }
    Outcome::Done(eagerly(input, ops, end))
}

/// `ops` (pipeline steps, in the order they apply) over the Parquet scan
/// `scan` (its chunks, and first windows, possibly read `ahead`), then
/// `end`: the eager chain's result or error over `read_scan`.
fn over_scan(
    scan: &LogicalPlan,
    ahead: Option<Ahead>,
    ops: &[Op],
    end: End,
    morsels: Morsels,
    encode: bool,
) -> Outcome {
    let LogicalPlan::ParquetScan {
        path,
        schema,
        projection,
    } = scan
    else {
        unreachable!("over_scan reads a Parquet scan")
    };
    let projection = projection.as_deref();
    let eager =
        || Outcome::Done(read_scan(path, schema, projection).and_then(|df| eagerly(df, ops, end)));
    let end = end.settled(ops, zero_rows(scan, Vec::new()).ok().as_ref());
    if !end.streams(ops, morsels.rows, true) {
        return eager();
    }
    // The checks `read_scan` makes first (the file opens, its schema has
    // not changed), with its errors.
    let (chunks, read) = match ahead {
        Some(Ahead { chunks, read }) => (chunks, read),
        None => match scan_chunks(path, schema, projection, morsels.chunk_rows) {
            Ok(chunks) => (encoded(chunks, encode), Vec::new()),
            Err(e) => return Outcome::Done(Err(e)),
        },
    };
    if chunks.rows() <= morsels.rows || chunks.schema().fields().is_empty() {
        return eager();
    }
    let end = end.sized(ops, chunks.rows());
    let strings = Strings::new(chunks.encodes_strings());
    let filtered = ReadFilter::new(&chunks, ops, morsels.rows, strings);
    let read: Vec<Mutex<Option<Vec<DataFrame>>>> =
        read.into_iter().map(|w| Mutex::new(Some(w))).collect();
    let load = |i: usize| {
        let ahead = read.get(i).and_then(|w| w.lock().ok()?.take());
        match (&filtered, ahead) {
            (Some(filter), Some(morsels)) => Some(filter.whole(i, morsels)),
            (Some(filter), None) => filter.read(&chunks, i, morsels.rows),
            (None, Some(morsels)) => Some(Window::new(morsels)),
            (None, None) => Some(Window::new(chunks.read(i, morsels.rows)?)),
        }
    };
    let pipeline = Pipeline {
        windows: chunks.len(),
        load,
        rows: chunks.rows(),
        ops,
        strings,
    };
    pipeline.drive(end).unwrap_or_else(eager)
}

// The eager chain: each step over the whole result of the one before,
// then `end`.
fn eagerly(input: DataFrame, ops: &[Op], end: End) -> Result<DataFrame, RusticFramesError> {
    let rows = ops.iter().try_fold(input, |df, op| match *op {
        Op::Step(node) => apply(node, vec![df]),
        Op::Probe { node, right, .. } => apply(node, vec![df, right.clone()]),
    })?;
    match end {
        End::Collect => Ok(rows),
        End::Aggregate(node) | End::Sort(node) | End::TopK(node) | End::Head { node, .. } => {
            apply(node, vec![rows])
        }
    }
}

// Each of `ops` over the result of the one before, a morsel at a time (a
// join must be built).
fn steps(input: DataFrame, ops: &[Op], strings: Strings) -> Result<DataFrame, RusticFramesError> {
    ops.iter().try_fold(input, |df, op| match op {
        Op::Step(node) => strings.step(node, df),
        Op::Probe { node, build, .. } => match build.get() {
            Some(Some(build)) => strings.probe(build, left_keys(node), df),
            _ => unreachable!("a morsel reaches a join once it is built"),
        },
    })
}

// The left key columns of the join `node`.
fn left_keys(node: &LogicalPlan) -> &[Arc<str>] {
    let LogicalPlan::Join { left_on, .. } = node else {
        unreachable!("a probe is a join")
    };
    left_on
}

// The first join of `ops` from op `from` on that is not built, building
// those that can be at once: an outer join, or a join whose right side has
// fewer than `SWAP_RATIO` rows, builds on its right side whatever its left
// side.
fn unbuilt(ops: &[Op], from: usize) -> Option<usize> {
    (from..ops.len()).find(|&i| !builds(ops, i, 0))
}

// Whether the join of op `at` builds on its right side, given that `rows`
// rows reach it (or more), and is then built; `true` for any other op.
fn builds(ops: &[Op], at: usize, rows: usize) -> bool {
    let Op::Probe { node, right, build } = ops[at] else {
        return true;
    };
    let LogicalPlan::Join {
        left_on,
        right_on,
        how,
        options,
        ..
    } = node
    else {
        unreachable!("a probe is a join")
    };
    if let Some(built) = build.get() {
        return built.is_some();
    }
    if *how != JoinType::Outer && right.shape().0 / SWAP_RATIO > rows {
        return false;
    }
    build
        .get_or_init(|| JoinBuild::new(right, &strs(left_on), &strs(right_on), *how, *options).ok())
        .is_some()
}

// Once every morsel went through `ops[..upto]`: the rows of each outer
// join among them that no morsel matched, through the ops after it up to
// `upto`, with their number, in the joins' order (as the eager chain puts
// them after the joined rows). `None` if an op fails, or if the eager
// chain would fail on the number of rows a join was given.
fn tails(ops: &[Op], upto: usize, strings: Strings) -> Option<Vec<(DataFrame, usize)>> {
    let mut parts = Vec::new();
    for (i, op) in ops[..upto].iter().enumerate() {
        let Op::Probe { build, .. } = op else {
            continue;
        };
        let build = build.get()?.as_ref()?;
        let Some(rows) = build.unmatched().ok()? else {
            continue;
        };
        let n = rows.shape().0;
        if n > 0 {
            parts.push((steps(rows, &ops[i + 1..upto], strings).ok()?, n));
        }
    }
    let fit = ops[..upto].iter().all(|op| match op {
        Op::Probe { build, .. } => build
            .get()
            .is_some_and(|b| b.as_ref().is_some_and(JoinBuild::fits)),
        Op::Step(_) => true,
    });
    fit.then_some(parts)
}

// The morsels of `len` rows: ranges of `rows` rows, the last one shorter.
fn morsel_ranges(len: usize, rows: usize) -> Vec<Range<usize>> {
    (0..len.div_ceil(rows))
        .map(|m| m * rows..((m + 1) * rows).min(len))
        .collect()
}

/// `(a(), b())`: in parallel with `rayon`.
pub(super) fn join<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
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

/// Morsels sorted on their own so far by every streamed sort in the
/// process (see [`MORSELS_RUN`]).
#[cfg(test)]
static SORTED_MORSELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(super) fn sorted_morsels() -> usize {
    SORTED_MORSELS.load(Ordering::Relaxed)
}

/// Morsels that went through a streamed top-k so far, in the process (see
/// [`MORSELS_RUN`]).
#[cfg(test)]
static TOP_K_MORSELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(super) fn top_k_morsels() -> usize {
    TOP_K_MORSELS.load(Ordering::Relaxed)
}
