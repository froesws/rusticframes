//! The zero-row result of every node a pass looks at, computed once.

use crate::lazy::execute;
use crate::lazy::plan::LogicalPlan;
use crate::{DataFrame, RusticFramesError};
use std::collections::HashMap;
use std::sync::Arc;

/// Zero-row frames of plan nodes (as built or rewritten), computed with
/// the executor's own zero-row step, iteratively, and memoized by node
/// address. Each entry keeps its node alive, so an address is never
/// reused for another node while the cache exists.
pub(super) struct Schemas {
    frames: HashMap<*const LogicalPlan, (Arc<LogicalPlan>, DataFrame)>,
}

impl Schemas {
    pub(super) fn new() -> Self {
        Schemas {
            frames: HashMap::new(),
        }
    }

    /// The zero-row result of `node` (a cheap clone: the arrays are
    /// shared). Computes the missing entries below it, inputs first.
    /// Errors only for an invalid plan, which `collect` rejects before
    /// optimizing.
    pub(super) fn of(&mut self, node: &Arc<LogicalPlan>) -> Result<DataFrame, RusticFramesError> {
        // (node, inputs already pushed)
        let mut todo = vec![(Arc::clone(node), false)];
        while let Some((n, expanded)) = todo.pop() {
            if self.frames.contains_key(&Arc::as_ptr(&n)) {
                continue;
            }
            if expanded {
                let inputs = n
                    .inputs()
                    .into_iter()
                    .map(|i| self.frames[&Arc::as_ptr(i)].1.clone())
                    .collect();
                let frame = execute::zero_rows(&n, inputs)?;
                self.frames.insert(Arc::as_ptr(&n), (n, frame));
            } else {
                let inputs: Vec<Arc<LogicalPlan>> = n.inputs().into_iter().cloned().collect();
                todo.push((n, true));
                todo.extend(inputs.into_iter().map(|i| (i, false)));
            }
        }
        Ok(self.frames[&Arc::as_ptr(node)].1.clone())
    }
}
