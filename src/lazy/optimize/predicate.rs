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
//! - Anything else (`Head`, `TopK`, `Aggregate`, `Join`, `Concat`,
//!   sources, a step that can fail): every predicate stays.
//!
//! Predicates that stay are put back as one filter each, in the order
//! they apply, right above the step that stopped them; merging them is
//! the filter merge's job.

use super::analysis::{column_refs, may_fail, node_may_fail, rename_columns};
use super::schemas::Schemas;
use super::walk::{DownUp, rebuilt, transform_down_up};
use crate::lazy::plan::LogicalPlan;
use crate::{Expr, RusticFramesError};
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
#[derive(Default)]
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
            LogicalPlan::DataFrameScan { .. }
            | LogicalPlan::ParquetScan { .. }
            | LogicalPlan::Aggregate { .. }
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
