//! The streaming executor: a chain of filters, `select`s and
//! `with_columns` over one source runs as a pipeline over morsels.
//!
//! A pipeline's source is a Parquet scan, decoded a chunk of row groups at
//! a time, or a frame in memory (a `DataFrame` source or the result of a
//! step that needs its whole input, such as a join). The source is cut
//! into morsels of [`MORSEL_ROWS`] rows, counted from the first row (of the
//! frame, or of each Parquet chunk); each morsel goes through the whole
//! chain on one task, by the same eager calls (`execute::apply`), and the
//! results are concatenated in morsel order. Every step of the chain computes each row
//! from that row alone, so the result is the eager chain's bit for bit,
//! whatever the thread count or the order in which morsels finish.
//!
//! Errors are not reported from the morsels: an eager error message can
//! name a row by its index in the whole input, and which error the eager
//! chain reports depends on the order of its steps over all rows (a
//! `select` evaluates its expressions one after the other over every row).
//! So as soon as a morsel fails the pipeline stops, and the chain runs
//! again eagerly over the whole input, which gives the eager error, the
//! only one ever reported. The same goes for a Parquet chunk that cannot be
//! decoded.
//!
//! Only chains with a filter stream. Without one every row goes through,
//! and the eager steps share the columns they do not change (a `select`
//! of columns, the columns `with_columns` keeps) where collecting morsels
//! would copy them.
//!
//! With the `rayon` feature, morsels run in parallel on the current pool
//! (`ThreadPool::install` chooses it), and the next Parquet chunk is decoded
//! while the morsels of the current one run; without it the same code runs
//! on the calling thread.

use super::execute::apply;
use super::plan::LogicalPlan;
use crate::io::parquet::{ScanChunks, read_scan, scan_chunks};
use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{Array, ArrayRef};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows per morsel (measured on TPC-H q1 and q6 at SF1: faster than
/// 262,144 rows or whole row groups of 1,048,576).
pub(super) const MORSEL_ROWS: usize = 65_536;

/// Consecutive Parquet row groups are decoded together until they hold at
/// least this many rows (one row group as pandas and `tpchgen` write
/// them), so that small row groups do not make tiny decoding tasks.
const CHUNK_ROWS: usize = 1_048_576;

/// Collected columns are concatenated this many at a time, each part freed
/// once its column is whole, so concatenating needs memory for two more
/// columns rather than for a second copy of the result.
const CONCAT_COLUMNS: usize = 2;

/// How a pipeline cuts its input: [`Morsels::DEFAULT`] outside tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct Morsels {
    /// Rows per morsel.
    pub(super) rows: usize,
    /// Minimum rows of a chunk of Parquet row groups decoded together.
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

/// `ops` (pipeline steps, in the order they apply) over `input`: their
/// eager chain's result or error.
pub(super) fn over_frame(
    input: DataFrame,
    ops: &[&LogicalPlan],
    morsels: Morsels,
) -> Result<DataFrame, RusticFramesError> {
    let ranges = morsel_ranges(input.shape().0, morsels.rows);
    if ranges.len() > 1 && filters(ops) {
        let failed = AtomicBool::new(false);
        let slices = ranges.into_iter().map(|r| slice(&input, r)).collect();
        if let Some(df) = run_morsels(slices, ops, &failed).and_then(concat_morsels) {
            return Ok(df);
        }
    }
    eagerly(input, ops)
}

/// `ops` (pipeline steps, in the order they apply) over the Parquet scan
/// `scan`: the eager chain's result or error over `read_scan`.
pub(super) fn over_scan(
    scan: &LogicalPlan,
    ops: &[&LogicalPlan],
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
    let eager = || eagerly(read_scan(path, schema, projection)?, ops);
    if !filters(ops) {
        return eager();
    }
    // The checks `read_scan` makes first (the file opens, its schema has
    // not changed), with its errors.
    let chunks = scan_chunks(path, schema, projection, morsels.chunk_rows)?;
    if chunks.rows() <= morsels.rows || chunks.schema().fields().is_empty() {
        return eager();
    }
    match stream_chunks(&chunks, ops, morsels) {
        Some(df) => Ok(df),
        None => eager(),
    }
}

// Whether `ops` has a filter, without which a pipeline does not stream.
fn filters(ops: &[&LogicalPlan]) -> bool {
    ops.iter()
        .any(|op| matches!(op, LogicalPlan::Filter { .. }))
}

// The eager chain: each step over the whole result of the one before.
fn eagerly(input: DataFrame, ops: &[&LogicalPlan]) -> Result<DataFrame, RusticFramesError> {
    ops.iter().try_fold(input, |df, op| apply(op, vec![df]))
}

// The chunks of `chunks` through `ops`, each decoded straight into its
// morsels, the next chunk decoded while the morsels of the current one
// run. `None` as soon as a chunk cannot be decoded or a morsel fails.
fn stream_chunks(chunks: &ScanChunks, ops: &[&LogicalPlan], morsels: Morsels) -> Option<DataFrame> {
    let failed = AtomicBool::new(false);
    let mut outputs = Vec::new();
    let mut next = chunks.read(0, morsels.rows);
    for i in 0..chunks.len() {
        let current = next.take()?;
        let (done, ahead) = join(
            || run_morsels(current, ops, &failed),
            || chunks.read(i + 1, morsels.rows),
        );
        outputs.extend(done?);
        next = ahead;
    }
    concat_morsels(outputs)
}

// The morsels of `len` rows: ranges of `rows` rows, the last one shorter.
fn morsel_ranges(len: usize, rows: usize) -> Vec<Range<usize>> {
    (0..len.div_ceil(rows))
        .map(|m| m * rows..((m + 1) * rows).min(len))
        .collect()
}

// `inputs` (morsels) through `ops`, one task each, results in order.
// `None` if any fails (and then `failed` is set, so the tasks not yet
// started do nothing).
fn run_morsels(
    inputs: Vec<DataFrame>,
    ops: &[&LogicalPlan],
    failed: &AtomicBool,
) -> Option<Vec<DataFrame>> {
    let morsel = |input: DataFrame| -> Option<DataFrame> {
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        #[cfg(test)]
        MORSELS_RUN.fetch_add(1, Ordering::Relaxed);
        let out = eagerly(input, ops).ok();
        if out.is_none() {
            failed.store(true, Ordering::Relaxed);
        }
        out
    };
    map_in_order(inputs, morsel).into_iter().collect()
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

// The morsels' results stacked in order, column by column. `None` when
// they do not all have the same columns (names, dtypes and date formats),
// which a pipeline step never does, or a column cannot be concatenated.
fn concat_morsels(outputs: Vec<DataFrame>) -> Option<DataFrame> {
    let template: Vec<Series> = outputs.first()?.head(0).columns().to_vec();
    let same = |df: &DataFrame| {
        df.columns().len() == template.len()
            && df.columns().iter().zip(&template).all(|(s, t)| {
                s.name() == t.name() && s.dtype() == t.dtype() && s.date_format == t.date_format
            })
    };
    if !outputs.iter().all(same) {
        return None;
    }
    // The parts of each column; the frames go, so each column's parts are
    // freed as soon as it is concatenated.
    let mut parts: Vec<Vec<ArrayRef>> = vec![Vec::with_capacity(outputs.len()); template.len()];
    for df in outputs {
        for (column, s) in parts.iter_mut().zip(df.columns()) {
            column.push(Arc::clone(s.data()));
        }
    }
    let mut columns = Vec::with_capacity(template.len());
    let mut parts = parts.into_iter();
    let mut templates = template.iter();
    loop {
        let group: Vec<Vec<ArrayRef>> = parts.by_ref().take(CONCAT_COLUMNS).collect();
        if group.is_empty() {
            break;
        }
        let whole = map_in_order(group, |column| {
            let refs: Vec<&dyn Array> = column.iter().map(AsRef::as_ref).collect();
            arrow::compute::concat(&refs).ok()
        });
        for array in whole {
            let t = templates.next().expect("one template per column");
            columns.push(t.derived(t.name(), array?));
        }
    }
    DataFrame::new(columns).ok()
}

// `f` over `items`, results in item order: in parallel with `rayon`.
fn map_in_order<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        items.into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "rayon"))]
    items.into_iter().map(f).collect()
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
