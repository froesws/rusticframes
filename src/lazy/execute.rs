//! Running a logical plan with the eager API.
//!
//! [`apply`] is the only place that maps a node onto eager code: one public
//! eager method per node, called with the arguments the user gave. Both
//! [`collect`] and [`schema`] walk the plan with it, `schema` over zero-row
//! copies of the sources, so a plan's schema, its errors and its results
//! all come from the same eager code. With streaming on, `collect` runs
//! each chain of filters, `select`s, `with_columns` and joins (over their
//! left input), and each group-by, sort, top-k or head with the chain
//! under it, as a pipeline over morsels of its input (see
//! [`stream`](super::stream)), which still calls `apply`, once per morsel
//! and step, aggregates, sorts or selects each morsel's rows with the
//! eager code, and joins each with a table built once on the join's right
//! input. An outer join whose rows are sorted by key (`sort_outer`, the
//! default) is not part of a chain: like a concat it runs over its whole
//! inputs, and the chain above it starts from its result. A head stops once
//! it has its rows when no step under it can fail on values.

use super::optimize::{OptimizeOptions, optimize};
use super::plan::LogicalPlan;
use super::stream::{self, End, Morsels, Source, join};
use super::strings;
use crate::dataframe::join::JoinType;
use crate::io::batch_to_dataframe;
use crate::io::parquet::{read_scan, scan_schema};
use crate::{DataFrame, RusticFramesError};
use arrow::array::RecordBatch;
use arrow::datatypes::{Field, Schema, SchemaRef};
use std::sync::Arc;

// What a leaf gives the walk, and how the walk runs the plan.
#[derive(Clone, Copy)]
enum Mode {
    // The data itself, every node over its inputs' whole results.
    Data,
    // The data, with chains of pipeline steps over a source streamed in
    // morsels cut as `Morsels` says, their scans' strings encoded or not
    // (see `strings`).
    Stream(Morsels, bool),
    // A zero-row frame with the leaf's schema.
    Schema,
}

/// The result of `plan`, after validating the whole plan as built on zero
/// rows, so a type error or an unknown column anywhere fails before any
/// data is processed, with the error of the plan the user wrote; then the
/// plan is optimized with `options` and run.
pub(crate) fn collect(
    plan: &Arc<LogicalPlan>,
    options: OptimizeOptions,
) -> Result<DataFrame, RusticFramesError> {
    collect_in(plan, options, Morsels::DEFAULT)
}

/// [`collect`], with streamed pipelines (when `options` streams) cut as
/// `morsels` says: the tests use tiny morsels.
pub(super) fn collect_in(
    plan: &Arc<LogicalPlan>,
    options: OptimizeOptions,
    morsels: Morsels,
) -> Result<DataFrame, RusticFramesError> {
    debug_assert!(morsels.rows > 0 && morsels.chunk_rows > 0, "empty morsels");
    run(plan, Mode::Schema)?;
    let plan = optimize(plan, options);
    if !options.streaming {
        return run(&plan, Mode::Data);
    }
    let encode = strings::can_encode(&plan);
    match run(&plan, Mode::Stream(morsels, encode)) {
        // A streamed join runs its right input before the steps under it on
        // the left, so an error may not be the one the eager chain meets
        // first: run the plan again without streaming for that one.
        Err(_) if has_join(&plan) => run(&plan, Mode::Data),
        outcome => outcome,
    }
}

// Whether `plan` has a join, walked without recursion.
fn has_join(plan: &LogicalPlan) -> bool {
    let mut todo = vec![plan];
    while let Some(node) = todo.pop() {
        if matches!(node, LogicalPlan::Join { .. }) {
            return true;
        }
        todo.extend(node.inputs().into_iter().map(|i| &**i));
    }
    false
}

/// The names and dtypes of `plan`'s result, every field nullable.
pub(crate) fn schema(plan: &LogicalPlan) -> Result<SchemaRef, RusticFramesError> {
    let empty = run(plan, Mode::Schema)?;
    let fields: Vec<Field> = empty
        .columns()
        .iter()
        .map(|s| Field::new(s.name(), s.dtype().clone(), true))
        .collect();
    Ok(Arc::new(Schema::new(fields)))
}

// Post-order walk: the inputs from left to right, then the node, so the
// first error is the one the same eager chain gives. Iterative, with an
// explicit work list, so a plan of any depth runs in constant stack. A
// pipeline (`Mode::Stream`) runs where its last step would, after its
// source, and gives that step's result or the chain's first error.
fn run(plan: &LogicalPlan, mode: Mode) -> Result<DataFrame, RusticFramesError> {
    walk(plan, mode, 0)
}

/// How many walks deep (see [`walk`]) the inputs of a pipeline with joins
/// still run in walks of their own, in parallel: a plan of any depth runs
/// in bounded stack.
const MAX_NESTED: usize = 8;

// `run`, in a walk nested in `nested` others: a streamed pipeline with
// joins runs its source and its joins' right inputs (each a walk of its
// own) in parallel with `rayon`, while those are fewer than `MAX_NESTED`;
// a Parquet scan source reads ahead meanwhile. The result does not
// depend on their order; an error may, and makes `collect` run the plan
// again without streaming.
fn walk(plan: &LogicalPlan, mode: Mode, nested: usize) -> Result<DataFrame, RusticFramesError> {
    enum Step<'a> {
        // Run the node's inputs, then the node.
        Visit(&'a LogicalPlan),
        // The node's inputs are the last results; replace them by its own.
        Apply(&'a LogicalPlan),
        // The pipeline steps and joins `ops` (in the order they apply) and
        // its end over a Parquet scan, or over the last result but the
        // results of the joins' right inputs, after it: they all replace
        // them.
        Pipeline(Option<&'a LogicalPlan>, Vec<&'a LogicalPlan>, End<'a>),
    }
    let mut todo = vec![Step::Visit(plan)];
    let mut results: Vec<DataFrame> = Vec::new();
    while let Some(step) = todo.pop() {
        match step {
            Step::Visit(node) if node.inputs().is_empty() => results.push(leaf(node, mode)?),
            Step::Visit(node) if matches!(mode, Mode::Stream(..)) && ends_pipeline(node) => {
                let (end, top) = match node {
                    LogicalPlan::Aggregate { input, .. } => (End::Aggregate(node), &**input),
                    LogicalPlan::Sort { input, .. } => (End::Sort(node), &**input),
                    LogicalPlan::TopK { input, .. } => (End::TopK(node), &**input),
                    LogicalPlan::Head { input, .. } => (End::Head { node, early: true }, &**input),
                    _ => (End::Collect, node),
                };
                let (ops, source) = pipeline(top);
                let scan = matches!(source, LogicalPlan::ParquetScan { .. }).then_some(source);
                let rights: Vec<&LogicalPlan> = ops
                    .iter()
                    .filter_map(|op| match op {
                        LogicalPlan::Join { right, .. } => Some(&**right),
                        _ => None,
                    })
                    .collect();
                if !rights.is_empty() && nested < MAX_NESTED {
                    let inner = |plan: &LogicalPlan| walk(plan, mode, nested + 1);
                    let run_rights = || each(&rights, inner);
                    let (morsels, encode) = morsels(mode);
                    results.push(match scan {
                        Some(scan) => {
                            stream::over_scan_after(scan, &ops, run_rights, end, morsels, encode)
                        }
                        None => {
                            let (source, rights) = join(|| inner(source), run_rights);
                            stream::over(
                                Source::Frame(source?),
                                &ops,
                                rights?,
                                end,
                                morsels,
                                encode,
                            )
                        }
                    }?);
                    continue;
                }
                todo.push(Step::Pipeline(scan, ops, end));
                // The source first, then the right inputs in order.
                todo.extend(rights.into_iter().rev().map(Step::Visit));
                if scan.is_none() {
                    todo.push(Step::Visit(source));
                }
            }
            // A join that is not in a pipeline: its inputs in parallel.
            Step::Visit(node @ LogicalPlan::Join { left, right, .. })
                if matches!(mode, Mode::Stream(..)) && nested < MAX_NESTED =>
            {
                let inner = |plan: &LogicalPlan| walk(plan, mode, nested + 1);
                let (left, right) = join(|| inner(left), || inner(right));
                results.push(apply(node, vec![left?, right?])?);
            }
            Step::Visit(node) => {
                todo.push(Step::Apply(node));
                // Pushed in reverse, so the leftmost input runs first.
                todo.extend(node.inputs().into_iter().rev().map(|i| Step::Visit(i)));
            }
            Step::Apply(node) => {
                let inputs = results.split_off(results.len() - node.inputs().len());
                results.push(apply(node, inputs)?);
            }
            Step::Pipeline(scan, ops, end) => {
                let joins = ops
                    .iter()
                    .filter(|op| matches!(op, LogicalPlan::Join { .. }))
                    .count();
                let rights = results.split_off(results.len() - joins);
                let source = match scan {
                    Some(scan) => Source::Scan(scan),
                    None => Source::Frame(results.pop().expect("the pipeline's source ran")),
                };
                let (morsels, encode) = morsels(mode);
                results.push(stream::over(source, &ops, rights, end, morsels, encode)?);
            }
        }
    }
    Ok(results.pop().expect("the walk leaves the plan's result"))
}

// `f` over each of `plans`, in parallel with `rayon`. On an error it gives
// one of them: the first in order without `rayon`, but with it whichever
// `par_iter().collect()` meets. That does not matter: an error from a plan
// with a join runs the plan again in `Mode::Data`, so the user never sees
// this one.
fn each(
    plans: &[&LogicalPlan],
    f: impl Fn(&LogicalPlan) -> Result<DataFrame, RusticFramesError> + Sync,
) -> Result<Vec<DataFrame>, RusticFramesError> {
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        plans.par_iter().map(|plan| f(plan)).collect()
    }
    #[cfg(not(feature = "rayon"))]
    plans.iter().map(|plan| f(plan)).collect()
}

// Whether a pipeline ends at `node`: a pipeline step or a join (the last
// of a chain collected in order), a group-by, a sort, a top-k or a head.
fn ends_pipeline(node: &LogicalPlan) -> bool {
    in_pipeline(node)
        || matches!(
            node,
            LogicalPlan::Aggregate { .. }
                | LogicalPlan::Sort { .. }
                | LogicalPlan::TopK { .. }
                | LogicalPlan::Head { .. }
        )
}

// Whether `node` is a step of a pipeline over its first input: a pipeline
// step, or a join, which streams its left input; but not an outer join
// sorted by its keys, whose first row may come from the last row of either
// input.
fn in_pipeline(node: &LogicalPlan) -> bool {
    match node {
        LogicalPlan::Join { how, options, .. } => *how != JoinType::Outer || !options.sort_outer,
        _ => stream::streams(node),
    }
}

// The pipeline steps and joins that end at `top`, in the order they apply
// (none if `top` is neither), and the node below the first one, their
// source.
fn pipeline(top: &LogicalPlan) -> (Vec<&LogicalPlan>, &LogicalPlan) {
    let mut ops = Vec::new();
    let mut node = top;
    while in_pipeline(node) {
        ops.push(node);
        node = node.inputs()[0];
    }
    ops.reverse();
    (ops, node)
}

// The morsels of a streaming walk, and whether its scans encode strings.
fn morsels(mode: Mode) -> (Morsels, bool) {
    match mode {
        Mode::Stream(morsels, encode) => (morsels, encode),
        Mode::Data | Mode::Schema => unreachable!("only a streaming walk has pipelines"),
    }
}

// What a leaf gives the walk in `mode`.
fn leaf(node: &LogicalPlan, mode: Mode) -> Result<DataFrame, RusticFramesError> {
    match node {
        LogicalPlan::DataFrameScan { df } => Ok(match mode {
            Mode::Data | Mode::Stream(..) => df.clone(),
            Mode::Schema => df.head(0),
        }),
        LogicalPlan::ParquetScan {
            path,
            schema,
            projection,
        } => match mode {
            // The file must still have the schema the plan was checked
            // against, or the result could break the plan's promises
            // (`schema()`, and the validation `collect` did).
            Mode::Data | Mode::Stream(..) => read_scan(path, schema, projection.as_deref()),
            Mode::Schema => {
                let schema = scan_schema(schema, projection.as_deref())?;
                batch_to_dataframe(&schema, RecordBatch::new_empty(Arc::clone(&schema)))
            }
        },
        // An empty concat is the only inner node without inputs.
        _ => apply(node, Vec::new()),
    }
}

/// The zero-row result of `node` given the zero-row results of its inputs
/// (in [`LogicalPlan::inputs`] order): one step of [`schema`]'s walk, for
/// the optimizer.
pub(super) fn zero_rows(
    node: &LogicalPlan,
    inputs: Vec<DataFrame>,
) -> Result<DataFrame, RusticFramesError> {
    if node.inputs().is_empty() {
        leaf(node, Mode::Schema)
    } else {
        apply(node, inputs)
    }
}

/// The one eager call of an inner node, over its inputs' results (in
/// [`LogicalPlan::inputs`] order).
pub(super) fn apply(
    node: &LogicalPlan,
    inputs: Vec<DataFrame>,
) -> Result<DataFrame, RusticFramesError> {
    match node {
        LogicalPlan::Filter { predicate, .. } => inputs[0].filter(predicate.clone()),
        LogicalPlan::Select { exprs, .. } => inputs[0].select(exprs.iter().cloned()),
        LogicalPlan::WithColumns { exprs, .. } => inputs[0].with_columns(exprs.iter().cloned()),
        LogicalPlan::Aggregate {
            keys,
            options,
            aggs,
            ..
        } => inputs[0].group_by_with(&strs(keys), *options)?.agg(aggs),
        LogicalPlan::Sort { by, options, .. } => {
            inputs[0].sort_by_columns_with(&pairs(by), *options)
        }
        LogicalPlan::TopK { by, k, options, .. } => inputs[0].top_k_with(&pairs(by), *k, *options),
        LogicalPlan::Head { n, .. } => Ok(inputs[0].head(*n)),
        LogicalPlan::Join {
            left_on,
            right_on,
            how,
            options,
            ..
        } => {
            let join = match how {
                JoinType::Inner => DataFrame::join_inner_with,
                JoinType::Left => DataFrame::join_left_with,
                JoinType::Outer => DataFrame::join_outer_with,
            };
            join(
                &inputs[0],
                &inputs[1],
                &strs(left_on),
                &strs(right_on),
                *options,
            )
        }
        LogicalPlan::Concat { .. } => DataFrame::concat(&inputs),
        LogicalPlan::DataFrameScan { .. } | LogicalPlan::ParquetScan { .. } => {
            unreachable!("leaves are read by `run`")
        }
    }
}

/// Column names as the eager methods take them.
pub(super) fn strs(names: &[Arc<str>]) -> Vec<&str> {
    names.iter().map(AsRef::as_ref).collect()
}

/// `(column, ascending)` pairs as the eager sort methods take them.
pub(super) fn pairs(by: &[(Arc<str>, bool)]) -> Vec<(&str, bool)> {
    by.iter().map(|(name, asc)| (name.as_ref(), *asc)).collect()
}
