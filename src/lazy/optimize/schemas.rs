//! The zero-row result of every node a pass looks at, computed once.

use super::walk::{Memo, memo_up};
use crate::lazy::execute;
use crate::lazy::plan::LogicalPlan;
use crate::{DataFrame, RusticFramesError};
use std::sync::Arc;

/// Zero-row frames of plan nodes (as built or rewritten), computed with
/// the executor's own zero-row step, iteratively, and memoized by node
/// address (see [`Memo`]).
pub(super) struct Schemas {
    frames: Memo<DataFrame>,
}

impl Schemas {
    pub(super) fn new() -> Self {
        Schemas {
            frames: Memo::new(),
        }
    }

    /// The zero-row result of `node` (a cheap clone: the arrays are
    /// shared). Computes the missing entries below it, inputs first.
    /// Errors only for an invalid plan, which `collect` rejects before
    /// optimizing.
    pub(super) fn of(&mut self, node: &Arc<LogicalPlan>) -> Result<DataFrame, RusticFramesError> {
        memo_up(node, &mut self.frames, |n, inputs| {
            execute::zero_rows(n, inputs)
        })
    }
}
