//! Rewriting a plan with constant stack, whatever its depth: the walks keep
//! their pending work in explicit lists, as `execute::run` does.

use crate::RusticFramesError;
use crate::lazy::plan::LogicalPlan;
use std::collections::HashMap;
use std::sync::Arc;

/// A rewrite that sends a context from each node down to its inputs, then
/// rebuilds the plan bottom-up from the rewritten inputs.
pub(super) trait DownUp {
    /// What a node receives from its parent (from the walk for the root).
    type Context;
    /// What `down` keeps for `up` at the same node.
    type State;

    /// Called before `node`'s inputs are rewritten: the state to keep and
    /// one context per input, in [`LogicalPlan::inputs`] order.
    fn down(
        &mut self,
        node: &Arc<LogicalPlan>,
        context: Self::Context,
    ) -> Result<(Self::State, Vec<Self::Context>), RusticFramesError>;

    /// Called after: the replacement of `node`, given its rewritten
    /// inputs. It may return one of them, removing the node.
    fn up(
        &mut self,
        node: &Arc<LogicalPlan>,
        state: Self::State,
        inputs: Vec<Arc<LogicalPlan>>,
    ) -> Result<Arc<LogicalPlan>, RusticFramesError>;
}

/// `plan` rewritten by `rule`: `down` on every node from the root, `up` on
/// every node after its inputs, inputs left to right. A subplan used twice
/// is visited twice (it may get different contexts), as `execute::run`
/// runs it twice.
pub(super) fn transform_down_up<R: DownUp>(
    plan: &Arc<LogicalPlan>,
    root: R::Context,
    rule: &mut R,
) -> Result<Arc<LogicalPlan>, RusticFramesError> {
    enum Step<'a, C, S> {
        Down(&'a Arc<LogicalPlan>, C),
        // The node, its state, and how many rewritten inputs it takes from
        // the top of `done`.
        Up(&'a Arc<LogicalPlan>, S, usize),
    }
    let mut todo = vec![Step::Down(plan, root)];
    let mut done: Vec<Arc<LogicalPlan>> = Vec::new();
    while let Some(step) = todo.pop() {
        match step {
            Step::Down(node, context) => {
                let (state, contexts) = rule.down(node, context)?;
                let inputs = node.inputs();
                assert_eq!(contexts.len(), inputs.len(), "one context per input");
                todo.push(Step::Up(node, state, inputs.len()));
                // Pushed in reverse, so the leftmost input is rewritten first.
                for (input, context) in inputs.into_iter().zip(contexts).rev() {
                    todo.push(Step::Down(input, context));
                }
            }
            Step::Up(node, state, n) => {
                let inputs = done.split_off(done.len() - n);
                done.push(rule.up(node, state, inputs)?);
            }
        }
    }
    Ok(done.pop().expect("the walk leaves the rewritten plan"))
}

/// `plan` rewritten bottom-up: `rule` gets each node with its inputs
/// already rewritten (in [`LogicalPlan::inputs`] order) and returns its
/// replacement ([`rebuilt`] keeps the node). Each node is rewritten once,
/// however many times it is used, so a shared subplan stays shared.
pub(super) fn transform_up(
    plan: &Arc<LogicalPlan>,
    mut rule: impl FnMut(
        &Arc<LogicalPlan>,
        Vec<Arc<LogicalPlan>>,
    ) -> Result<Arc<LogicalPlan>, RusticFramesError>,
) -> Result<Arc<LogicalPlan>, RusticFramesError> {
    // Old node -> its replacement. The old node is kept in the entry, so
    // its address cannot be reused while the map lives.
    let mut done: HashMap<*const LogicalPlan, (Arc<LogicalPlan>, Arc<LogicalPlan>)> =
        HashMap::new();
    // (node, inputs already pushed)
    let mut todo = vec![(Arc::clone(plan), false)];
    while let Some((node, expanded)) = todo.pop() {
        if done.contains_key(&Arc::as_ptr(&node)) {
            continue;
        }
        if expanded {
            let inputs = node
                .inputs()
                .into_iter()
                .map(|i| Arc::clone(&done[&Arc::as_ptr(i)].1))
                .collect();
            let new = rule(&node, inputs)?;
            done.insert(Arc::as_ptr(&node), (node, new));
        } else {
            let inputs: Vec<Arc<LogicalPlan>> = node.inputs().into_iter().cloned().collect();
            todo.push((node, true));
            todo.extend(inputs.into_iter().map(|i| (i, false)));
        }
    }
    Ok(Arc::clone(&done[&Arc::as_ptr(plan)].1))
}

/// `node` over `inputs`: `node` itself when they are its own inputs, else
/// a copy over them.
pub(super) fn rebuilt(node: &Arc<LogicalPlan>, inputs: Vec<Arc<LogicalPlan>>) -> Arc<LogicalPlan> {
    let same = node.inputs().len() == inputs.len()
        && node
            .inputs()
            .into_iter()
            .zip(&inputs)
            .all(|(old, new)| Arc::ptr_eq(old, new));
    if same {
        Arc::clone(node)
    } else {
        Arc::new(node.with_inputs(inputs))
    }
}
