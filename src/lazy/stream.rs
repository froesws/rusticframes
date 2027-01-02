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
use crate::{DataFrame, Expr, RusticFramesError, Series};
use arrow::array::{Array, AsArray, BooleanArray};
use arrow::compute::{SlicesIterator, prep_null_mask_filter};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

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
                ranges.iter().map(|r| slice(&input, r.clone())).collect(),
            ))
        };
        if let Some(outcome) = drive(
            windows.len(),
            load,
            input.shape().0,
            ops,
            end,
            Strings::PLAIN,
        ) {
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
    drive(chunks.len(), load, chunks.rows(), ops, end, strings).unwrap_or_else(eager)
}

/// The morsels of a window of a pipeline's source, the pipeline's first
/// step (`first`, given each morsel's index in the window) when the window
/// has its own, and how many of the pipeline's first steps the morsels
/// have been through, `first` included.
pub(super) struct Window<'a> {
    morsels: Vec<Morsel>,
    first: Option<FirstStep<'a>>,
    done: usize,
}

type FirstStep<'a> = Box<dyn Fn(usize, DataFrame) -> Option<DataFrame> + Send + Sync + 'a>;

/// A morsel: rows of the source (`rows` of them), or what is left of them
/// after the pipeline's first steps.
struct Morsel {
    df: DataFrame,
    rows: usize,
}

impl Window<'_> {
    // Morsels straight from the source.
    fn new<'a>(morsels: Vec<DataFrame>) -> Window<'a> {
        Window {
            morsels: morsels
                .into_iter()
                .map(|df| Morsel {
                    rows: df.shape().0,
                    df,
                })
                .collect(),
            first: None,
            done: 0,
        }
    }
}

/// A pipeline's first step, a filter, applied while its Parquet scan reads
/// each chunk, when earlier chunks show it pays. A chunk is read whole and
/// filtered by its morsels, as without it, unless the filter dropped most
/// rows of an earlier chunk in long runs: then the columns the predicate
/// reads are decoded first, the predicate runs over each morsel of them,
/// and the other columns are decoded only for the rows it keeps, skipping
/// the pages without any. Either way each morsel is the source's morsel
/// filtered as the filter step filters it, by the same eager calls, so
/// morsels, results and errors do not change: a predicate that fails, or a
/// chunk that cannot be read, makes the pipeline run again eagerly, as any
/// failing morsel does. The choice depends only on the data, so it is the
/// same for any thread count.
struct ReadFilter<'a> {
    predicate: &'a Expr,
    // The columns the predicate reads and the others, as positions in the
    // scan's schema.
    tested: Vec<usize>,
    rest: Vec<usize>,
    // For each chunk, whether its other columns were read only for the
    // rows kept, and the runs of rows its filter kept and dropped, by
    // morsel.
    sparse: Vec<OnceLock<bool>>,
    runs: Vec<Mutex<Vec<(usize, Runs)>>>,
    // Rows of a morsel: dropped runs at least this long count as long.
    gap: usize,
    // Whether the chunks have encoded strings.
    strings: Strings,
}

impl<'a> ReadFilter<'a> {
    // The filter of `ops` (pipeline steps over `chunks`) that the scan can
    // apply: their first step, a filter of some of the scan's columns, not
    // of all of them, whose other columns take at least as many bytes in
    // the file.
    fn new(
        chunks: &ScanChunks,
        ops: &[Op<'a>],
        gap: usize,
        strings: Strings,
    ) -> Option<ReadFilter<'a>> {
        let Op::Step(LogicalPlan::Filter { predicate, .. }) = ops.first()? else {
            return None;
        };
        let schema = chunks.schema();
        let mut tested = column_refs(predicate)
            .iter()
            .map(|name| schema.index_of(name).ok())
            .collect::<Option<Vec<_>>>()?;
        tested.sort_unstable();
        let rest: Vec<usize> = (0..schema.fields().len())
            .filter(|c| !tested.contains(c))
            .collect();
        // Decoding the predicate's columns first only pays when the others
        // hold at least as many bytes.
        if tested.is_empty() || rest.is_empty() || chunks.bytes(&rest) < chunks.bytes(&tested) {
            return None;
        }
        Some(ReadFilter {
            predicate,
            tested,
            rest,
            sparse: (0..chunks.len()).map(|_| OnceLock::new()).collect(),
            runs: (0..chunks.len()).map(|_| Mutex::default()).collect(),
            gap,
            strings,
        })
    }

    // `df` (a morsel of chunk `i`, `m`-th in it, with at least the columns
    // the predicate reads) filtered as the filter step filters it, and its
    // mask, whose runs are noted. `None` if the predicate fails or is not
    // boolean.
    fn filter(&self, i: usize, m: usize, df: &DataFrame) -> Option<(DataFrame, Series)> {
        let (kept, mask) = self.strings.filter(self.predicate, df).ok()?;
        let runs = Runs::of(&mask, self.gap);
        self.runs[i].lock().ok()?.push((m, runs));
        Some((kept, mask))
    }

    // Whether chunk `j`'s filter dropped most of its rows in long runs.
    fn drops_runs(&self, j: usize) -> Option<bool> {
        let mut runs = self.runs[j].lock().ok()?.clone();
        runs.sort_unstable_by_key(|(m, _)| *m);
        let long = |gap: usize| if gap >= self.gap { gap } else { 0 };
        let (mut rows, mut open, mut skipped) = (0, 0, 0);
        for (_, r) in runs {
            rows += r.rows;
            match r.kept {
                None => open += r.rows,
                Some((lead, inner, trail)) => {
                    skipped += long(open + lead) + inner;
                    open = trail;
                }
            }
        }
        skipped += long(open);
        Some(2 * skipped > rows)
    }

    // Chunk `i`, read whole as `morsels`, with the filter to run over each
    // of them.
    fn whole(&'a self, i: usize, morsels: Vec<DataFrame>) -> Window<'a> {
        let _ = self.sparse[i].set(false);
        let mut window = Window::new(morsels);
        window.first = Some(Box::new(move |m, df| Some(self.filter(i, m, &df)?.0)));
        window.done = 1;
        window
    }

    // Chunk `i` of `chunks` in morsels of `rows` rows, with the filter to
    // run over each, or filtered. `None` when it cannot be read or the
    // predicate fails. Called for each chunk in order, each call after the
    // morsels of the chunk two before have run.
    fn read(&'a self, chunks: &ScanChunks, i: usize, rows: usize) -> Option<Window<'a>> {
        // The last chunk whose runs are known: the one before if it was
        // read sparse, else the one before it.
        let sparse = match i {
            0 => false,
            1 => *self.sparse[0].get()? && self.drops_runs(0)?,
            _ => match *self.sparse[i - 1].get()? {
                true => self.drops_runs(i - 1)?,
                false => self.drops_runs(i - 2)?,
            },
        };
        if !sparse {
            return Some(self.whole(i, chunks.read(i, rows)?));
        }
        let _ = self.sparse[i].set(true);
        let tested = chunks.read_columns(i, rows, &self.tested)?;
        // Each morsel's predicate columns filtered, with its mask and its
        // rows.
        let indexed: Vec<(usize, DataFrame)> = tested.into_iter().enumerate().collect();
        let filtered = each(indexed, |(m, df): (usize, DataFrame)| {
            let (kept, mask) = self.filter(i, m, &df)?;
            Some((kept, keep_mask(&mask), df.shape().0))
        })?;
        let keep: Vec<BooleanArray> = filtered.iter().map(|(_, k, _)| k.clone()).collect();
        let rest = chunks.read_selected(i, &self.rest, &keep)?;
        let mut start = 0;
        let morsels = filtered
            .into_iter()
            .map(|(kept, _, n)| {
                let len = kept.shape().0;
                let mut kept = kept.columns().iter();
                let mut rest = rest.iter();
                let columns: Vec<Series> = (0..chunks.schema().fields().len())
                    .map(|c| match self.tested.contains(&c) {
                        true => kept.next().cloned(),
                        false => rest.next().map(|s| s.with_data(s.data().slice(start, len))),
                    })
                    .collect::<Option<_>>()?;
                start += len;
                Some(Morsel {
                    df: DataFrame::new(columns).ok()?,
                    rows: n,
                })
            })
            .collect::<Option<_>>()?;
        Some(Window {
            morsels,
            first: None,
            done: 1,
        })
    }
}

/// The runs of rows a mask of `rows` rows keeps and drops: `None` if it
/// keeps none, else the rows it drops before the first kept one, the rows
/// it drops between kept ones in runs of at least `gap` rows, and the rows
/// it drops after the last kept one.
#[derive(Clone, Copy)]
struct Runs {
    rows: usize,
    kept: Option<(usize, usize, usize)>,
}

impl Runs {
    fn of(mask: &Series, gap: usize) -> Runs {
        let keep = keep_mask(mask);
        let rows = keep.len();
        let mut slices = SlicesIterator::new(&keep);
        let kept = slices.next().map(|(lead, mut end)| {
            let mut inner = 0;
            for (start, stop) in slices {
                if start - end >= gap {
                    inner += start - end;
                }
                end = stop;
            }
            (lead, inner, rows - end)
        });
        Runs { rows, kept }
    }
}

// `mask` (a boolean series) as a mask without nulls, a null as false.
fn keep_mask(mask: &Series) -> BooleanArray {
    let mask = mask.data().as_boolean();
    match mask.null_count() {
        0 => mask.clone(),
        _ => prep_null_mask_filter(mask),
    }
}

// `f` over each of `items`, in parallel with `rayon`, results in order;
// `None` if any gives `None`.
fn each<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> Option<R> + Sync) -> Option<Vec<R>> {
    #[cfg(feature = "rayon")]
    let out: Vec<Option<R>> = {
        use rayon::prelude::*;
        items.into_par_iter().map(&f).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let out: Vec<Option<R>> = items.into_iter().map(f).collect();
    out.into_iter().collect()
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

// The `windows` windows of morsels `load` gives (`None`: it cannot), of
// `rows` rows in all, through `ops` and into `end`. `None` as soon as a
// window cannot be loaded, a morsel fails or the results cannot be
// collected or merged.
fn drive<'a>(
    windows: usize,
    load: impl Fn(usize) -> Option<Window<'a>> + Sync,
    rows: usize,
    ops: &[Op],
    end: End,
    strings: Strings,
) -> Option<Outcome> {
    let pumped = match end {
        End::Collect => {
            let mut sink: Option<Collector> = None;
            let pumped = pump(
                windows,
                load,
                ops,
                strings,
                |df, _| strings.decode(df).ok(),
                |frames| collect(&mut sink, frames, rows),
                |_| false,
            )?;
            match pumped {
                Pumped::Done => return Some(Outcome::Done(Ok(sink?.finish()?))),
                held => held,
            }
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
                strings
                    .partial(df, &keys, *options, aggs, TABLE_ROOM * rows)
                    .ok()
            };
            let mut parts = Vec::new();
            let pumped = pump(
                windows,
                load,
                ops,
                strings,
                partial,
                |done| {
                    parts.extend(done);
                    true
                },
                |_| false,
            )?;
            match pumped {
                Pumped::Done => {
                    return Some(Outcome::Done(
                        Ok(merge(&parts, &keys, *options, aggs).ok()?),
                    ));
                }
                held => held,
            }
        }
        End::Sort(node) => {
            let LogicalPlan::Sort { by, options, .. } = node else {
                unreachable!("a sort pipeline ends in a `Sort` node")
            };
            let by = pairs(by);
            // Each morsel's rows, sorted.
            let sorted = |df: DataFrame, _| {
                #[cfg(test)]
                SORTED_MORSELS.fetch_add(1, Ordering::Relaxed);
                let df = strings.decode(df).ok()?;
                df.sort_by_columns_with(&by, *options).ok()
            };
            let mut sink: Option<Collector> = None;
            let mut runs: Vec<usize> = Vec::new();
            let pumped = pump(
                windows,
                load,
                ops,
                strings,
                sorted,
                |done| {
                    runs.extend(done.iter().map(|df| df.shape().0));
                    collect(&mut sink, done, rows)
                },
                |_| false,
            )?;
            match pumped {
                Pumped::Done => {
                    let sorted = sink?.finish()?;
                    let merged = sorted.merge_sorted_runs(&by, *options, &runs).ok()?;
                    return Some(Outcome::Done(Ok(merged)));
                }
                held => held,
            }
        }
        End::TopK(node) => {
            let LogicalPlan::TopK { by, k, options, .. } = node else {
                unreachable!("a top-k pipeline ends in a `TopK` node")
            };
            let (by, k) = (pairs(by), *k);
            // Each morsel's first `k` rows by the eager top-k, which are
            // all the rows of the morsel that can be in the result, with
            // the rows it had.
            let selected = |df: DataFrame, _| {
                #[cfg(test)]
                TOP_K_MORSELS.fetch_add(1, Ordering::Relaxed);
                let df = strings.decode(df).ok()?;
                let n = df.shape().0;
                let top = match n > k {
                    true => df.top_k_with(&by, k, *options).ok()?,
                    false => df,
                };
                Some((top, n))
            };
            let mut sink: Option<Collector> = None;
            let mut seen = 0usize;
            let pumped = pump(
                windows,
                load,
                ops,
                strings,
                selected,
                |done| {
                    let (frames, counts): (Vec<DataFrame>, Vec<usize>) = done.into_iter().unzip();
                    seen += counts.iter().sum::<usize>();
                    collect(&mut sink, frames, k.min(rows))
                },
                |_| false,
            )?;
            match pumped {
                Pumped::Done => {
                    // The eager top-k fails on more rows than `u32` indexes.
                    u32::try_from(seen).ok()?;
                    let top = sink?.finish()?.top_k_with(&by, k, *options).ok()?;
                    return Some(Outcome::Done(Ok(top)));
                }
                held => held,
            }
        }
        End::Head { node, early } => {
            let LogicalPlan::Head { n, .. } = node else {
                unreachable!("a head pipeline ends in a `Head` node")
            };
            let n = *n;
            // The rows still wanted, and the rows the morsels gave so far.
            let (mut wanted, mut given) = (n, 0usize);
            let mut sink: Option<Collector> = None;
            let pumped = pump(
                windows,
                load,
                ops,
                strings,
                |df, _| strings.decode(df).ok(),
                |frames| {
                    let first: Vec<DataFrame> = frames
                        .into_iter()
                        .map(|df| {
                            let first = df.head(wanted);
                            wanted -= first.shape().0;
                            first
                        })
                        .collect();
                    collect(&mut sink, first, n.min(rows))
                },
                |frames| {
                    given += frames.iter().map(|df| df.shape().0).sum::<usize>();
                    early && given >= n
                },
            )?;
            match pumped {
                Pumped::Done => return Some(Outcome::Done(Ok(sink?.finish()?))),
                held => held,
            }
        }
    };
    let Pumped::Held { at, frames } = pumped else {
        unreachable!("handled above")
    };
    let rows = frames.iter().map(|df| df.shape().0).sum();
    let mut left: Option<Collector> = None;
    if !collect(&mut left, frames, rows) {
        return None;
    }
    Some(Outcome::Held {
        at,
        left: left?.finish()?,
    })
}

// How `pump` ended.
enum Pumped {
    // Every morsel went through every op.
    Done,
    // The morsels' rows that reached the join of op `at`, in order: it
    // builds on its left side.
    Held { at: usize, frames: Vec<DataFrame> },
}

// What the morsels of a window gave: their parts, or their rows that
// reached a join not yet built.
enum Ran<P> {
    Parts(Vec<P>),
    Held(Vec<Morsel>),
}

// Runs the morsels of each window `load` gives through `ops`, then `part`,
// and gives `append` their parts in morsel order, then the parts of the
// outer joins' unmatched rows: while the morsels of a window run, the next
// window is loaded and the parts of the last one are appended. A join that
// does not build on its right side yet holds back the rows that reach it,
// until they are enough to (they then go on, before the next window), or
// until the source ends (`Pumped::Held`). `None` as soon as a window
// cannot be loaded, a morsel or its part fails, or `append` returns
// `false`. Once `enough`, given each window's parts in order, returns
// `true`, those parts are the last appended: the windows after them are
// not run (the next one has been loaded, or failed to be, meanwhile), and
// the unmatched rows not joined.
fn pump<'a, P: Send>(
    windows: usize,
    load: impl Fn(usize) -> Option<Window<'a>> + Sync,
    ops: &[Op],
    strings: Strings,
    part: impl Fn(DataFrame, usize) -> Option<P> + Sync,
    mut append: impl FnMut(Vec<P>) -> bool + Send,
    mut enough: impl FnMut(&[P]) -> bool,
) -> Option<Pumped> {
    let failed = AtomicBool::new(false);
    let mut done: Vec<P> = Vec::new();
    // The windows to run next, in order, and how many `load` gave.
    let mut ready: VecDeque<Window> = VecDeque::from([load(0)?]);
    let mut loaded = 1;
    // The first join not built, and the rows held before it.
    let mut held_at = unbuilt(ops, 0);
    let mut held: Vec<Morsel> = Vec::new();
    let hold = |df: DataFrame, rows: usize| {
        let df = strings.decode(df).ok()?;
        Some(Morsel { df, rows })
    };
    while let Some(window) = ready.pop_front() {
        let Window {
            morsels,
            first,
            done: ran_ops,
        } = window;
        let last = std::mem::take(&mut done);
        let more = ready.is_empty() && loaded < windows;
        let ((ran, appended), ahead) = join(
            || {
                join(
                    || match held_at {
                        None => {
                            run_morsels(morsels, first, &ops[ran_ops..], strings, &part, &failed)
                                .map(Ran::Parts)
                        }
                        Some(at) => {
                            run_morsels(morsels, first, &ops[ran_ops..at], strings, &hold, &failed)
                                .map(Ran::Held)
                        }
                    },
                    || append(last),
                )
            },
            || if more { load(loaded) } else { None },
        );
        if !appended {
            return None;
        }
        let ran = match ran {
            Some(Ran::Parts(parts)) if enough(&parts) => {
                return append(parts).then_some(Pumped::Done);
            }
            ran => ran,
        };
        if more {
            ready.push_back(ahead?);
            loaded += 1;
        }
        match ran? {
            Ran::Parts(parts) => done = parts,
            Ran::Held(morsels) => {
                held.extend(morsels);
                let at = held_at.expect("rows are held before a join");
                let rows = held.iter().map(|m| m.df.shape().0).sum();
                if builds(ops, at, rows) {
                    ready.push_front(Window {
                        morsels: std::mem::take(&mut held),
                        first: None,
                        done: at,
                    });
                    held_at = unbuilt(ops, at + 1);
                }
            }
        }
    }
    match held_at {
        None => {
            let tails = tails(ops, ops.len(), strings)?;
            for (df, rows) in tails {
                done.push(part(df, rows)?);
            }
            append(done).then_some(Pumped::Done)
        }
        Some(at) => {
            let mut frames: Vec<DataFrame> = held.into_iter().map(|m| m.df).collect();
            for (df, _) in tails(ops, at, strings)? {
                frames.push(strings.decode(df).ok()?);
            }
            (append(done)).then_some(Pumped::Held { at, frames })
        }
    }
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

// `inputs` (morsels) through `first`, if any, then `ops`, then `part`
// (given the rows the morsel had in the source), one task each, parts in
// order. `None` if any fails (and then `failed` is set, so the tasks not
// yet started do nothing).
fn run_morsels<P: Send>(
    inputs: Vec<Morsel>,
    first: Option<FirstStep>,
    ops: &[Op],
    strings: Strings,
    part: &(impl Fn(DataFrame, usize) -> Option<P> + Sync),
    failed: &AtomicBool,
) -> Option<Vec<P>> {
    let morsel = |(m, Morsel { df, rows }): (usize, Morsel)| -> Option<P> {
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        #[cfg(test)]
        MORSELS_RUN.fetch_add(1, Ordering::Relaxed);
        let input = match &first {
            Some(first) => first(m, df),
            None => Some(df),
        };
        let out = input
            .and_then(|df| steps(df, ops, strings).ok())
            .and_then(|df| part(df, rows));
        if out.is_none() {
            failed.store(true, Ordering::Relaxed);
        }
        out
    };
    #[cfg(feature = "rayon")]
    let outputs: Vec<Option<P>> = {
        use rayon::prelude::*;
        inputs.into_par_iter().enumerate().map(morsel).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let outputs: Vec<Option<P>> = inputs.into_iter().enumerate().map(morsel).collect();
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
