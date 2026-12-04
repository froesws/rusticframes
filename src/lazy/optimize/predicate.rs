//! Predicate pushdown: filters move toward the sources, so the steps
//! between their place as built and their new place process fewer rows.
//!
//! Only predicates that cannot fail on values move (see
//! [`may_fail`](super::analysis::may_fail)), and only below steps that
//! cannot fail on values either: a step that can fail must see exactly the
//! rows it sees as built, or an error could appear or disappear. A filter
//! whose predicate can fail stays where it is and stops the predicates
//! above it. Moving a row-wise predicate below a step that keeps every row
//! as it is, in order (or keeps a subsequence of them), keeps the same
//! rows in the same order, so the result is the same.
//!
//! The predicates travel down from the root, each renamed to the column
//! names of the step it has reached. At each step:
//!
//! - `Filter` that cannot fail: its predicate joins the travelling ones
//!   (applied before them) and the node is removed. One that can fail
//!   keeps them above it.
//! - `Select` whose expressions cannot fail: a predicate passes when every
//!   column it reads is a bare column or a renamed one (`col(c)`,
//!   `col(c).alias(n)`), renamed back to the input's names.
//! - `WithColumns` whose expressions cannot fail: a predicate passes when
//!   it reads none of the columns the expressions produce.
//! - `Sort`: every predicate passes (the sort is stable).
//! - `Join`, inner: a predicate that reads only left columns goes to the
//!   left input, one that reads only right columns to the right input
//!   (renamed back from `_right` names). Left join: only the left-side
//!   predicates go down. Outer join: none.
//! - `Concat`: every predicate goes into every input (the inputs have the
//!   output's column names).
//! - `Aggregate` whose aggregates cannot fail: a predicate passes when every
//!   column it reads is a group key that is not a float. Such a predicate
//!   has the same value on every row of a group, so it keeps or removes
//!   whole groups, and the groups it keeps see the same rows in the same
//!   order. Float keys group NaN with null (with `nan_is_null`) and -0.0
//!   with 0.0, so a predicate on them can differ within a group.
//! - Anything else (`Head`, `TopK`, sources, a step that can fail): every
//!   predicate stays.
//!
//! Predicates that stay are put back as one filter each, in the order
//! they apply, right above the step that stopped them; merging them is
//! the filter merge's job.

use super::analysis::{column_refs, may_fail, node_may_fail, rename_columns};
use super::schemas::Schemas;
use super::walk::{DownUp, rebuilt, transform_down_up};
use crate::dataframe::join::JoinType;
use crate::lazy::plan::LogicalPlan;
use crate::{DataFrame, Expr, RusticFramesError};
use std::collections::HashMap;
use std::sync::Arc;

/// `plan` with its filters moved toward the sources.
pub(super) fn pushdown(plan: &Arc<LogicalPlan>) -> Result<Arc<LogicalPlan>, RusticFramesError> {
    let mut rule = Predicates {
        schemas: Schemas::new(),
    };
    transform_down_up(plan, Pending::default(), &mut rule)
}

struct Predicates {
    schemas: Schemas,
}

/// Predicates travelling down, in the column names of the node they have
/// reached. Stored from the last applied to the first, so that a filter
/// absorbed on the way (applied before all of them) is a push.
#[derive(Clone, Default)]
struct Pending(Vec<Expr>);

// What `down` leaves for `up`.
struct State {
    // The node itself is gone (an absorbed filter): `up` returns its input.
    removed: bool,
    // The predicates that stop at this node, put back above it.
    stay: Pending,
}

impl State {
    fn keep(stay: Pending) -> State {
        State {
            removed: false,
            stay,
        }
    }
}

impl DownUp for Predicates {
    type Context = Pending;
    type State = State;

    fn down(
        &mut self,
        node: &Arc<LogicalPlan>,
        mut pending: Pending,
    ) -> Result<(State, Vec<Pending>), RusticFramesError> {
        let inputs = node.inputs();
        // Every predicate stays, and the inputs start with none.
        let stop = |pending: Pending| {
            (
                State::keep(pending),
                inputs.iter().map(|_| Pending::default()).collect(),
            )
        };
        Ok(match &**node {
            LogicalPlan::Filter { input, predicate } => {
                if may_fail(predicate, &self.schemas.of(input)?) {
                    stop(pending)
                } else {
                    pending.0.push(predicate.clone());
                    let state = State {
                        removed: true,
                        stay: Pending::default(),
                    };
                    (state, vec![pending])
                }
            }
            LogicalPlan::Sort { .. } => (State::keep(Pending::default()), vec![pending]),
            LogicalPlan::Select { input, exprs } => {
                let frame = self.schemas.of(input)?;
                if node_may_fail(node, &[&frame]) {
                    return Ok(stop(pending));
                }
                // Output name -> input column, for the bare and renamed
                // columns.
                let mut sources: HashMap<Arc<str>, Arc<str>> = HashMap::new();
                for e in exprs {
                    if let Some(column) = bare_column(e) {
                        let name = Arc::from(e.evaluate(&frame)?.name());
                        sources.insert(name, Arc::clone(column));
                    }
                }
                let (pass, stay) =
                    pending.split(|p| column_refs(p).iter().all(|c| sources.contains_key(c)));
                let pass = pass.map(|p| rename_columns(p, &|c| Arc::clone(&sources[c])));
                (State::keep(stay), vec![pass])
            }
            LogicalPlan::WithColumns { input, exprs } => {
                let frame = self.schemas.of(input)?;
                if node_may_fail(node, &[&frame]) {
                    return Ok(stop(pending));
                }
                let mut outputs: Vec<Arc<str>> = Vec::with_capacity(exprs.len());
                for e in exprs {
                    outputs.push(Arc::from(e.evaluate(&frame)?.name()));
                }
                let (pass, stay) =
                    pending.split(|p| column_refs(p).iter().all(|c| !outputs.contains(c)));
                (State::keep(stay), vec![pass])
            }
            LogicalPlan::Join {
                left,
                right,
                right_on,
                how,
                ..
            } if *how != JoinType::Outer => {
                let (left_frame, right_frame) = (self.schemas.of(left)?, self.schemas.of(right)?);
                let out = self.schemas.of(node)?;
                let Some(origins) = origins(&left_frame, &right_frame, right_on, &out) else {
                    return Ok(stop(pending));
                };
                // Whether every column `p` reads comes from the left input
                // (`true`) or from the right one (`false`).
                let only = |p: &Expr, left: bool| {
                    column_refs(p).iter().all(|c| match origins.get(c) {
                        Some(Side::Left) => left,
                        Some(Side::Right(_)) => !left,
                        None => false,
                    })
                };
                let (to_left, rest) = pending.split(|p| only(p, true));
                let (to_right, stay) = if *how == JoinType::Inner {
                    rest.split(|p| only(p, false))
                } else {
                    (Pending::default(), rest)
                };
                let to_right = to_right.map(|p| {
                    rename_columns(p, &|c| match &origins[c] {
                        Side::Right(name) => Arc::clone(name),
                        Side::Left => unreachable!("a right-side predicate"),
                    })
                });
                (State::keep(stay), vec![to_left, to_right])
            }
            // With no input, nothing to push the predicates into.
            LogicalPlan::Concat { inputs } if !inputs.is_empty() => {
                (State::keep(Pending::default()), vec![pending; inputs.len()])
            }
            LogicalPlan::Aggregate { input, keys, .. } => {
                let frame = self.schemas.of(input)?;
                if node_may_fail(node, &[&frame]) {
                    return Ok(stop(pending));
                }
                // The keys a predicate may read: not floats. Keys keep
                // their names and dtypes in the output.
                let mut usable: Vec<&Arc<str>> = Vec::with_capacity(keys.len());
                for key in keys {
                    if !frame.select(key)?.dtype().is_floating() {
                        usable.push(key);
                    }
                }
                let (pass, stay) =
                    pending.split(|p| column_refs(p).iter().all(|c| usable.contains(&c)));
                (State::keep(stay), vec![pass])
            }
            LogicalPlan::DataFrameScan { .. }
            | LogicalPlan::ParquetScan { .. }
            | LogicalPlan::TopK { .. }
            | LogicalPlan::Head { .. }
            | LogicalPlan::Join { .. }
            | LogicalPlan::Concat { .. } => stop(pending),
        })
    }

    fn up(
        &mut self,
        node: &Arc<LogicalPlan>,
        state: State,
        mut inputs: Vec<Arc<LogicalPlan>>,
    ) -> Result<Arc<LogicalPlan>, RusticFramesError> {
        let mut plan = if state.removed {
            inputs.pop().expect("a filter has one input")
        } else {
            rebuilt(node, inputs)
        };
        // The first applied lowest.
        for predicate in state.stay.0.into_iter().rev() {
            plan = Arc::new(LogicalPlan::Filter {
                input: plan,
                predicate,
            });
        }
        Ok(plan)
    }
}

impl Pending {
    // The predicates `pass` accepts and the others, both in this order.
    fn split(self, pass: impl Fn(&Expr) -> bool) -> (Pending, Pending) {
        let (yes, no) = self.0.into_iter().partition(|p| pass(p));
        (Pending(yes), Pending(no))
    }

    fn map(self, f: impl Fn(&Expr) -> Expr) -> Pending {
        Pending(self.0.iter().map(f).collect())
    }
}

// The column `expr` passes on unchanged, under its own name or another:
// `c` for `col(c)` and `col(c).alias(n)`.
fn bare_column(expr: &Expr) -> Option<&Arc<str>> {
    let mut e = expr;
    loop {
        match e {
            Expr::Column(c) => return Some(c),
            Expr::Alias { expr, .. } => e = expr,
            _ => return None,
        }
    }
}

// Where a join's output column comes from.
enum Side {
    // The left input's column of the same name.
    Left,
    // The right input's column of this name.
    Right(Arc<str>),
}

// The origin of every output column of a join (inner or left) whose
// inputs and output have the zero-row frames `left`, `right` and `out`:
// the left input's columns first, under their own names, then the right
// input's columns that are not keys, in order, renamed or not. `None` if
// the output does not have that shape.
fn origins(
    left: &DataFrame,
    right: &DataFrame,
    right_on: &[Arc<str>],
    out: &DataFrame,
) -> Option<HashMap<Arc<str>, Side>> {
    let rights: Vec<&str> = right
        .columns()
        .iter()
        .map(|c| c.name())
        .filter(|name| !right_on.iter().any(|k| **k == **name))
        .collect();
    let width = left.columns().len();
    if out.columns().len() != width + rights.len() {
        return None;
    }
    let mut map = HashMap::with_capacity(out.columns().len());
    for (i, column) in out.columns().iter().enumerate() {
        let side = if i < width {
            if left.columns()[i].name() != column.name() {
                return None;
            }
            Side::Left
        } else {
            Side::Right(Arc::from(rights[i - width]))
        };
        map.insert(Arc::from(column.name()), side);
    }
    Some(map)
}
