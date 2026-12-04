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
use std::collections::{BTreeMap, HashMap, HashSet};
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

// What `down` leaves for `up`.
struct State {
    // The node itself is gone (an absorbed filter): `up` returns its input.
    removed: bool,
    // The predicates that stop at this node, in this node's column names,
    // from the last applied to the first; put back above it.
    stay: Vec<Expr>,
}

impl State {
    fn keep(stay: Vec<Expr>) -> State {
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
        let stop = |mut pending: Pending| {
            (
                State::keep(pending.take_all()),
                inputs.iter().map(|_| Pending::default()).collect(),
            )
        };
        Ok(match &**node {
            LogicalPlan::Filter { input, predicate } => {
                if may_fail(predicate, &self.schemas.of(input)?) {
                    stop(pending)
                } else {
                    pending.push(predicate.clone());
                    let state = State {
                        removed: true,
                        stay: Vec::new(),
                    };
                    (state, vec![pending])
                }
            }
            LogicalPlan::Sort { .. } => (State::keep(Vec::new()), vec![pending]),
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
                let stay = pending.rename(|c| sources.get(c).cloned());
                (State::keep(stay), vec![pending])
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
                let stay = pending.stop_columns(&outputs);
                (State::keep(stay), vec![pending])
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
                let (stay, to_left, to_right) =
                    pending.split_join(&origins, *how == JoinType::Inner);
                (State::keep(stay), vec![to_left, to_right])
            }
            // With no input, nothing to push the predicates into.
            LogicalPlan::Concat { inputs } if !inputs.is_empty() => {
                (State::keep(Vec::new()), pending.copies(inputs.len()))
            }
            LogicalPlan::Aggregate { input, keys, .. } => {
                let frame = self.schemas.of(input)?;
                if node_may_fail(node, &[&frame]) {
                    return Ok(stop(pending));
                }
                // The keys a predicate may read: not floats. Keys keep
                // their names and dtypes in the output.
                let mut usable: HashSet<&Arc<str>> = HashSet::with_capacity(keys.len());
                for key in keys {
                    if !frame.select(key)?.dtype().is_floating() {
                        usable.insert(key);
                    }
                }
                let stay = pending.rename(|c| usable.contains(c).then(|| Arc::clone(c)));
                (State::keep(stay), vec![pending])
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
        for predicate in state.stay.into_iter().rev() {
            plan = Arc::new(LogicalPlan::Filter {
                input: plan,
                predicate,
            });
        }
        Ok(plan)
    }
}

/// Predicates travelling down, in the column names of the node they have
/// reached.
///
/// Each predicate is kept as it was absorbed, and each column it reads
/// points to a slot that holds that column's current name: renaming a
/// column renames it for every predicate at once, and a predicate is only
/// rewritten when it stops. Slots that come to name the same column (a
/// select passing one input column on under two names) are merged
/// (union-find). So a node costs time for the columns the predicates read
/// and for the predicates that stop there, not for every predicate passing
/// through it: a chain of `n` steps with a filter after each is rewritten
/// in about linear time.
#[derive(Default)]
struct Pending {
    // By number, in the order they were absorbed: a later number applies
    // earlier.
    predicates: BTreeMap<usize, Travelling>,
    next: usize,
    // The predicates that read no column.
    constants: Vec<usize>,
    // Union-find over the slots.
    parent: Vec<usize>,
    // For a root slot: the column's current name, and the predicates that
    // read it (some of which may be gone).
    name: Vec<Arc<str>>,
    readers: Vec<Vec<usize>>,
    // Current name -> root slot, for every column a predicate reads.
    slots: HashMap<Arc<str>, usize>,
}

struct Travelling {
    // In the column names of the node where it was absorbed.
    expr: Expr,
    // Each column `expr` reads, with its slot.
    columns: Vec<(Arc<str>, usize)>,
}

impl Pending {
    // Adds `predicate`, in the current names, as the first applied.
    fn push(&mut self, predicate: Expr) {
        let id = self.next;
        self.next += 1;
        let columns: Vec<(Arc<str>, usize)> = column_refs(&predicate)
            .into_iter()
            .map(|c| {
                let slot = self.slot(&c);
                self.readers[slot].push(id);
                (c, slot)
            })
            .collect();
        if columns.is_empty() {
            self.constants.push(id);
        }
        let travelling = Travelling {
            expr: predicate,
            columns,
        };
        self.predicates.insert(id, travelling);
    }

    // The root slot of the column currently named `name`, new if needed.
    fn slot(&mut self, name: &Arc<str>) -> usize {
        if let Some(slot) = self.slots.get(name) {
            return *slot;
        }
        let slot = self.parent.len();
        self.parent.push(slot);
        self.name.push(Arc::clone(name));
        self.readers.push(Vec::new());
        self.slots.insert(Arc::clone(name), slot);
        slot
    }

    fn find(&mut self, mut slot: usize) -> usize {
        while self.parent[slot] != slot {
            self.parent[slot] = self.parent[self.parent[slot]];
            slot = self.parent[slot];
        }
        slot
    }

    // Removes the predicate `id` and returns it in the current names.
    fn take(&mut self, id: usize) -> Expr {
        let travelling = self.predicates.remove(&id).expect("a travelling predicate");
        let mut names: HashMap<Arc<str>, Arc<str>> =
            HashMap::with_capacity(travelling.columns.len());
        for (column, slot) in &travelling.columns {
            let root = self.find(*slot);
            names.insert(Arc::clone(column), Arc::clone(&self.name[root]));
        }
        if names.iter().all(|(old, new)| old == new) {
            travelling.expr
        } else {
            rename_columns(&travelling.expr, &|c| Arc::clone(&names[c]))
        }
    }

    // Removes the predicates `ids` that are still here and returns them in
    // the current names, from the last applied to the first.
    fn take_some(&mut self, mut ids: Vec<usize>) -> Vec<Expr> {
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|id| self.predicates.contains_key(id));
        ids.into_iter().map(|id| self.take(id)).collect()
    }

    // Removes every predicate and returns them in the current names, from
    // the last applied to the first.
    fn take_all(&mut self) -> Vec<Expr> {
        let ids: Vec<usize> = self.predicates.keys().copied().collect();
        let all = ids.into_iter().map(|id| self.take(id)).collect();
        *self = Pending::default();
        all
    }

    // The predicates that read a column of `slots` (some may be gone).
    fn readers_of(&self, slots: &[usize]) -> Vec<usize> {
        slots
            .iter()
            .flat_map(|slot| self.readers[*slot].iter().copied())
            .collect()
    }

    // Forgets the columns of `slots`, which no predicate here reads any
    // more.
    fn drop_slots(&mut self, slots: &[usize]) {
        for slot in slots {
            self.readers[*slot] = Vec::new();
            let name = Arc::clone(&self.name[*slot]);
            self.slots.remove(&name);
        }
    }

    // Removes and returns the predicates that read a column named in
    // `names`.
    fn stop_columns(&mut self, names: &[Arc<str>]) -> Vec<Expr> {
        let dead: Vec<usize> = names
            .iter()
            .filter_map(|n| self.slots.get(n).copied())
            .collect();
        let stopped = self.take_some(self.readers_of(&dead));
        self.drop_slots(&dead);
        stopped
    }

    // Renames every column `c` the predicates read to `rename(c)`, after
    // removing and returning the predicates that read a column for which
    // it is `None`. Columns that get the same name become one.
    fn rename(&mut self, rename: impl Fn(&Arc<str>) -> Option<Arc<str>>) -> Vec<Expr> {
        let mut dead = Vec::new();
        let mut live = Vec::with_capacity(self.slots.len());
        for (name, slot) in &self.slots {
            match rename(name) {
                Some(new) => live.push((*slot, new)),
                None => dead.push(*slot),
            }
        }
        let stopped = self.take_some(self.readers_of(&dead));
        self.drop_slots(&dead);
        self.slots.clear();
        for (slot, new) in live {
            let slot = match self.slots.get(&new) {
                Some(&other) => self.union(slot, other),
                None => slot,
            };
            self.name[slot] = Arc::clone(&new);
            self.slots.insert(new, slot);
        }
        stopped
    }

    // Merges the root slots `a` and `b`; returns the new root.
    fn union(&mut self, a: usize, b: usize) -> usize {
        let (big, small) = if self.readers[a].len() >= self.readers[b].len() {
            (a, b)
        } else {
            (b, a)
        };
        let moved = std::mem::take(&mut self.readers[small]);
        self.readers[big].extend(moved);
        self.parent[small] = big;
        big
    }

    // Of the predicates `ids` (some may be gone), removes those that read
    // only columns of `side` (root slots) and returns them in the current
    // names, from the last applied to the first; the others are left.
    fn take_only(&mut self, mut ids: Vec<usize>, side: &HashSet<usize>) -> Vec<Expr> {
        ids.sort_unstable();
        ids.dedup();
        let mut only = Vec::new();
        for id in ids {
            let Some(travelling) = self.predicates.get(&id) else {
                continue;
            };
            let slots: Vec<usize> = travelling.columns.iter().map(|(_, s)| *s).collect();
            if slots.into_iter().all(|s| side.contains(&self.find(s))) {
                only.push(id);
            }
        }
        only.into_iter().map(|id| self.take(id)).collect()
    }

    // Splits the predicates at a join whose output columns come from
    // `origins`: those that stop there, then those for its left input and
    // for its right input (in that input's names). A predicate that reads
    // only left columns goes left, one that reads only right columns goes
    // right if `inner` (else it stays), and any other stays. For an inner
    // join, one side is moved out of this structure and the other side
    // keeps it, so that a long chain of joins does not rewrite every
    // predicate at every join. The side moved is the lighter one, where a
    // side weighs the entries in `readers` of its columns (the left side
    // also counts the constant predicates, which go left): column reads,
    // not predicates, and including those of predicates that already
    // stopped, since entries are never pruned. That weight is what moving
    // the side costs (`readers_of` scans those entries), so moving the
    // lighter side keeps the pass about linear. Stale entries never
    // travel: the moved side is rebuilt from its live predicates and the
    // slots of the dropped columns are emptied, so a stale entry only
    // stays on a side this structure keeps, which it biases the choice
    // towards keeping again.
    fn split_join(
        mut self,
        origins: &HashMap<Arc<str>, Side>,
        inner: bool,
    ) -> (Vec<Expr>, Pending, Pending) {
        let (mut left, mut right, mut unknown) = (Vec::new(), Vec::new(), Vec::new());
        for (name, slot) in &self.slots {
            match origins.get(name) {
                Some(Side::Left) => left.push(*slot),
                Some(Side::Right(_)) => right.push(*slot),
                None => unknown.push(*slot),
            }
        }
        let weight = |slots: &[usize], this: &Pending| -> usize {
            slots.iter().map(|s| this.readers[*s].len()).sum()
        };
        let to_input = |names: &HashMap<Arc<str>, Side>, c: &Arc<str>| match &names[c] {
            Side::Right(name) => Arc::clone(name),
            Side::Left => unreachable!("a right-side predicate"),
        };
        let right_set: HashSet<usize> = right.iter().copied().collect();
        let left_set: HashSet<usize> = left.iter().copied().collect();
        if !inner {
            // Left join: only the left-side predicates go down.
            let mut ids = self.readers_of(&right);
            ids.extend(self.readers_of(&unknown));
            let stay = self.take_some(ids);
            self.drop_slots(&right);
            self.drop_slots(&unknown);
            return (stay, self, Pending::default());
        }
        if weight(&right, &self) <= weight(&left, &self) + self.constants.len() {
            // Move the right-side predicates out; the rest is left's.
            let moved = self.take_only(self.readers_of(&right), &right_set);
            let mut ids = self.readers_of(&right);
            ids.extend(self.readers_of(&unknown));
            let stay = self.take_some(ids);
            self.drop_slots(&right);
            self.drop_slots(&unknown);
            let mut to_right = Pending::default();
            for p in moved {
                to_right.push(rename_columns(&p, &|c| to_input(origins, c)));
            }
            (stay, self, to_right)
        } else {
            // Move the left-side predicates out; the rest is right's.
            let mut ids = self.readers_of(&left);
            ids.append(&mut self.constants);
            let moved = self.take_only(ids, &left_set);
            let mut ids = self.readers_of(&left);
            ids.extend(self.readers_of(&unknown));
            let stay = self.take_some(ids);
            self.drop_slots(&left);
            self.drop_slots(&unknown);
            let mut to_left = Pending::default();
            for p in moved {
                to_left.push(p);
            }
            let none = self.rename(|c| match origins.get(c) {
                Some(Side::Right(name)) => Some(Arc::clone(name)),
                _ => None,
            });
            debug_assert!(none.is_empty(), "only right-side columns are left");
            (stay, to_left, self)
        }
    }

    // `n` structures with the same predicates, one per input of a concat
    // (whose inputs have its column names).
    fn copies(mut self, n: usize) -> Vec<Pending> {
        if n == 1 {
            return vec![self];
        }
        let all = self.take_all();
        (0..n)
            .map(|_| {
                let mut copy = Pending::default();
                for p in &all {
                    copy.push(p.clone());
                }
                copy
            })
            .collect()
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
