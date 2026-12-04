//! Projection pushdown: every node gets only the columns its consumers
//! need, so sources carry fewer columns and identity `select`s disappear.
//!
//! Required columns flow from the root (all of its columns) to the
//! sources. The rewritten subtree under a node that was asked for the set
//! `R` produces a frame that **contains** `R` and is otherwise a subset of
//! the node's own result as built: the same columns (names, dtypes,
//! values) in the same order, some of them missing. Extra columns are
//! allowed, so a node never has to drop what it cannot drop. The rows never
//! change, and no expression is evaluated on other rows, so values and
//! value errors are the plan's own.
//!
//! - `Filter`: `R` and the predicate's columns.
//! - `Sort`, `TopK`: `R` and the sort keys. `Head`: `R`.
//! - `Select`: an expression whose column nobody needs is dropped, unless
//!   it can fail on values (see [`may_fail`]): it must still run, on the
//!   same rows, to raise its error. The input must give the columns of
//!   the kept expressions. A select of bare columns that are exactly its
//!   input's columns, in order, is removed. (Dropping the unused bare
//!   columns keeps the pass idempotent: otherwise a select that asked for
//!   an unused column could be removed as an identity, and the next pass
//!   would prune further.)
//! - `WithColumns`: an expression whose column nobody needs is dropped
//!   when it cannot fail on values and appends its column. One that
//!   replaces an input column stays: the input may still carry that
//!   column as an extra, and without the expression its old values would
//!   be passed on under the name. Without expressions left, the node is
//!   removed. The input must give `R` minus the columns the kept
//!   expressions produce, plus their columns, plus every input column a
//!   kept expression replaces: a replaced column keeps its position only
//!   if it is there.
//! - `Aggregate`: the keys and the aggregated columns.
//! - `Join`: on each side, the columns `R` needs from it and the keys.
//!   The right side's column names depend on the left side's names and on
//!   the right side's earlier ones (`_right`, `_right2`), so the join is
//!   run on the pruned zero-row inputs first; if any column would get
//!   another name, neither side is pruned. After the inputs are rewritten
//!   the check is repeated on what they produce, and an input with extra
//!   columns that change a name gets a `Select` of the asked columns.
//! - `Concat`: `R` from every input, each of which must then produce
//!   exactly `R` (concat needs equal schemas), else it gets a `Select`.
//! - `DataFrameScan`: a frame of the needed columns.
//! - `ParquetScan`: a projection of the needed columns, in file order, so
//!   only those are read; none when every column is needed.
//!
//! A node asked for no column at all (only its row count matters, as under
//! `select_exprs([lit(1)])`) is asked for its first column instead: a
//! frame without columns has no rows.

use super::analysis::{column_refs, may_fail};
use super::schemas::Schemas;
use super::walk::{DownUp, rebuilt, transform_down_up};
use crate::lazy::plan::LogicalPlan;
use crate::{DataFrame, Expr, RusticFramesError};
use std::collections::HashSet;
use std::sync::Arc;

type Names = HashSet<Arc<str>>;

/// `plan` with every node pruned to the columns its consumers need.
pub(super) fn pushdown(plan: &Arc<LogicalPlan>) -> Result<Arc<LogicalPlan>, RusticFramesError> {
    let mut rule = Projection {
        schemas: Schemas::new(),
    };
    let root = names(&rule.schemas.of(plan)?).into_iter().collect();
    transform_down_up(plan, root, &mut rule)
}

struct Projection {
    schemas: Schemas,
}

// What `down` leaves for `up`.
enum State {
    Nothing,
    // A select: the expressions it keeps.
    Select(Vec<Expr>),
    // A with_columns: the expressions it keeps.
    WithColumns(Vec<Expr>),
    // A source: the columns asked of it.
    Source(Names),
    // A join: the columns asked of each input, in its order as built.
    Join {
        left: Vec<Arc<str>>,
        right: Vec<Arc<str>>,
    },
    // A concat: the columns asked of each input, in its order as built.
    Concat(Vec<Vec<Arc<str>>>),
}

impl DownUp for Projection {
    type Context = Names;
    type State = State;

    fn down(
        &mut self,
        node: &Arc<LogicalPlan>,
        mut required: Names,
    ) -> Result<(State, Vec<Names>), RusticFramesError> {
        if required.is_empty()
            && let Some(first) = self.schemas.of(node)?.columns().first()
        {
            required.insert(Arc::from(first.name()));
        }
        Ok(match &**node {
            LogicalPlan::DataFrameScan { .. } | LogicalPlan::ParquetScan { .. } => {
                (State::Source(required), Vec::new())
            }
            LogicalPlan::Filter { predicate, .. } => {
                required.extend(column_refs(predicate));
                (State::Nothing, vec![required])
            }
            LogicalPlan::Sort { by, .. } | LogicalPlan::TopK { by, .. } => {
                required.extend(by.iter().map(|(name, _)| Arc::clone(name)));
                (State::Nothing, vec![required])
            }
            LogicalPlan::Head { .. } => (State::Nothing, vec![required]),
            LogicalPlan::Select { input, exprs } => {
                let input = self.schemas.of(input)?;
                let mut kept = Vec::with_capacity(exprs.len());
                for e in exprs {
                    if required.contains(e.evaluate(&input)?.name()) || may_fail(e, &input) {
                        kept.push(e.clone());
                    }
                }
                let refs = kept.iter().flat_map(column_refs).collect();
                (State::Select(kept), vec![refs])
            }
            LogicalPlan::WithColumns { input, exprs } => {
                let input = self.schemas.of(input)?;
                let mut kept = Vec::with_capacity(exprs.len());
                let mut outputs = Vec::with_capacity(exprs.len());
                for e in exprs {
                    let name = Arc::<str>::from(e.evaluate(&input)?.name());
                    let appends = input.select(&name).is_err();
                    if !required.contains(&name) && appends && !may_fail(e, &input) {
                        continue;
                    }
                    kept.push(e.clone());
                    outputs.push(name);
                }
                let mut needed: Names = required
                    .into_iter()
                    .filter(|name| !outputs.contains(name))
                    .collect();
                needed.extend(kept.iter().flat_map(column_refs));
                needed.extend(
                    outputs
                        .into_iter()
                        .filter(|name| input.select(name).is_ok()),
                );
                (State::WithColumns(kept), vec![needed])
            }
            LogicalPlan::Aggregate { keys, aggs, .. } => {
                let mut needed: Names = keys.iter().cloned().collect();
                needed.extend(aggs.iter().filter_map(|a| a.column().cloned()));
                (State::Nothing, vec![needed])
            }
            LogicalPlan::Join {
                left,
                right,
                left_on,
                right_on,
                ..
            } => {
                let (left, right) = (self.schemas.of(left)?, self.schemas.of(right)?);
                let out = self.schemas.of(node)?;
                let width = left.columns().len();
                let right_columns = non_keys(&right, right_on);
                let mut asked_left = Vec::new();
                for (i, column) in left.columns().iter().enumerate() {
                    let name: Arc<str> = Arc::from(column.name());
                    if left_on.contains(&name) || required.contains(out.columns()[i].name()) {
                        asked_left.push(name);
                    }
                }
                let mut asked_right = Vec::new();
                for column in right.columns() {
                    let name: Arc<str> = Arc::from(column.name());
                    let needed = right_on.contains(&name) || {
                        let j = right_columns.iter().position(|n| **n == *name);
                        j.is_some_and(|j| required.contains(out.columns()[width + j].name()))
                    };
                    if needed {
                        asked_right.push(name);
                    }
                }
                let pruned = (pick(&left, &asked_left)?, pick(&right, &asked_right)?);
                if !self.names_kept(node, pruned.0, pruned.1)? {
                    asked_left = names(&left);
                    asked_right = names(&right);
                }
                let contexts = vec![
                    asked_left.iter().cloned().collect(),
                    asked_right.iter().cloned().collect(),
                ];
                let state = State::Join {
                    left: asked_left,
                    right: asked_right,
                };
                (state, contexts)
            }
            LogicalPlan::Concat { inputs } => {
                let mut asked = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let columns = names(&self.schemas.of(input)?);
                    asked.push(
                        columns
                            .into_iter()
                            .filter(|name| required.contains(name))
                            .collect::<Vec<_>>(),
                    );
                }
                let contexts = asked.iter().map(|a| a.iter().cloned().collect()).collect();
                (State::Concat(asked), contexts)
            }
        })
    }

    fn up(
        &mut self,
        node: &Arc<LogicalPlan>,
        state: State,
        mut inputs: Vec<Arc<LogicalPlan>>,
    ) -> Result<Arc<LogicalPlan>, RusticFramesError> {
        match (&**node, state) {
            (LogicalPlan::DataFrameScan { df }, State::Source(asked)) => {
                if df.columns().iter().all(|c| asked.contains(c.name())) {
                    return Ok(Arc::clone(node));
                }
                let kept = df
                    .columns()
                    .iter()
                    .filter(|c| asked.contains(c.name()))
                    .cloned()
                    .collect();
                Ok(Arc::new(LogicalPlan::DataFrameScan {
                    df: DataFrame::new(kept)?,
                }))
            }
            (
                LogicalPlan::ParquetScan {
                    path,
                    schema,
                    projection,
                },
                State::Source(asked),
            ) => {
                // What the scan reads now (all of the file, or its
                // projection from an earlier pass), in file order.
                let read: Vec<Arc<str>> = match projection {
                    Some(columns) => columns.clone(),
                    None => schema
                        .fields()
                        .iter()
                        .map(|f| Arc::from(f.name().as_str()))
                        .collect(),
                };
                if read.iter().all(|name| asked.contains(name)) {
                    return Ok(Arc::clone(node));
                }
                Ok(Arc::new(LogicalPlan::ParquetScan {
                    path: Arc::clone(path),
                    schema: Arc::clone(schema),
                    projection: Some(read.into_iter().filter(|n| asked.contains(n)).collect()),
                }))
            }
            (LogicalPlan::Select { exprs, .. }, State::Select(kept)) => {
                let input = inputs.pop().expect("a select has one input");
                let produced = names(&self.schemas.of(&input)?);
                let identity = kept.len() == produced.len()
                    && kept
                        .iter()
                        .zip(&produced)
                        .all(|(e, name)| matches!(e, Expr::Column(c) if c == name));
                if identity {
                    Ok(input)
                } else if kept.len() == exprs.len() {
                    Ok(rebuilt(node, vec![input]))
                } else {
                    Ok(Arc::new(LogicalPlan::Select { input, exprs: kept }))
                }
            }
            (LogicalPlan::WithColumns { exprs, .. }, State::WithColumns(kept)) => {
                let input = inputs.pop().expect("a with_columns has one input");
                if kept.is_empty() {
                    Ok(input)
                } else if kept.len() == exprs.len() {
                    Ok(rebuilt(node, vec![input]))
                } else {
                    Ok(Arc::new(LogicalPlan::WithColumns { input, exprs: kept }))
                }
            }
            (LogicalPlan::Join { .. }, State::Join { left, right }) => {
                let produced = (self.schemas.of(&inputs[0])?, self.schemas.of(&inputs[1])?);
                if !self.names_kept(node, produced.0, produced.1)? {
                    for (input, asked) in inputs.iter_mut().zip([left, right]) {
                        if names(&self.schemas.of(input)?) != asked {
                            *input = select(input, asked);
                        }
                    }
                }
                Ok(rebuilt(node, inputs))
            }
            (LogicalPlan::Concat { .. }, State::Concat(asked)) => {
                for (input, asked) in inputs.iter_mut().zip(asked) {
                    if names(&self.schemas.of(input)?) != asked {
                        *input = select(input, asked);
                    }
                }
                Ok(rebuilt(node, inputs))
            }
            _ => Ok(rebuilt(node, inputs)),
        }
    }
}

impl Projection {
    // Whether the join `node` over the zero-row inputs `left` and `right`
    // (subsets of its inputs as built) names every column it produces as
    // the join as built names the same input column.
    fn names_kept(
        &mut self,
        node: &Arc<LogicalPlan>,
        left: DataFrame,
        right: DataFrame,
    ) -> Result<bool, RusticFramesError> {
        let LogicalPlan::Join {
            left: built_left,
            right: built_right,
            right_on,
            ..
        } = &**node
        else {
            unreachable!("only joins are checked")
        };
        let out = self.schemas.of(node)?;
        let built_width = self.schemas.of(built_left)?.columns().len();
        let built_right = non_keys(&self.schemas.of(built_right)?, right_on);
        let width = left.columns().len();
        let right_columns = non_keys(&right, right_on);
        let Ok(pruned) = crate::lazy::execute::zero_rows(node, vec![left.clone(), right]) else {
            return Ok(false);
        };
        let left_kept = left
            .columns()
            .iter()
            .zip(pruned.columns())
            .all(|(input, output)| input.name() == output.name());
        let right_kept = right_columns.iter().enumerate().all(|(j, name)| {
            built_right.iter().position(|n| n == name).is_some_and(|b| {
                out.columns()[built_width + b].name() == pruned.columns()[width + j].name()
            })
        });
        Ok(left_kept && right_kept && pruned.columns().len() == width + right_columns.len())
    }
}

// The column names of `df`, in order.
fn names(df: &DataFrame) -> Vec<Arc<str>> {
    df.columns().iter().map(|c| Arc::from(c.name())).collect()
}

// The names of `df`'s columns that are not join keys, in order: the right
// input's columns a join appends, in that order.
fn non_keys(df: &DataFrame, keys: &[Arc<str>]) -> Vec<Arc<str>> {
    names(df)
        .into_iter()
        .filter(|name| !keys.contains(name))
        .collect()
}

// The columns `asked` of `df`, in `df`'s order.
fn pick(df: &DataFrame, asked: &[Arc<str>]) -> Result<DataFrame, RusticFramesError> {
    DataFrame::new(
        df.columns()
            .iter()
            .filter(|c| asked.iter().any(|a| **a == *c.name()))
            .cloned()
            .collect(),
    )
}

// A `Select` of the columns `asked` (in that order) over `input`.
fn select(input: &Arc<LogicalPlan>, asked: Vec<Arc<str>>) -> Arc<LogicalPlan> {
    Arc::new(LogicalPlan::Select {
        input: Arc::clone(input),
        exprs: asked.into_iter().map(Expr::Column).collect(),
    })
}
