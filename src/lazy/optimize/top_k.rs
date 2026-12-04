//! Top-k: a head of a sort becomes one top-k, and heads fold into the head
//! or top-k below them.
//!
//! - `head(n)` of `sort(by, options)` becomes `top_k(by, n, options)`,
//!   which is documented to give the first `n` rows of that sort, bit for
//!   bit and with the same errors, without sorting every row;
//! - `head(n)` of `head(m)` becomes `head(min(n, m))`;
//! - `head(n)` of `top_k(by, k, options)` becomes
//!   `top_k(by, min(n, k), options)`.
//!
//! None of these steps can fail on values, and their plan errors were
//! checked on the plan as built. The rewrite goes from the sources up, so
//! a chain of heads folds into one in a single pass.

use super::walk::{rebuilt, transform_up};
use crate::RusticFramesError;
use crate::lazy::plan::LogicalPlan;
use std::sync::Arc;

/// `plan` with every head of a sort, a head or a top-k folded into one
/// node.
pub(super) fn rewrite(plan: &Arc<LogicalPlan>) -> Result<Arc<LogicalPlan>, RusticFramesError> {
    transform_up(plan, |node, mut inputs| {
        let LogicalPlan::Head { n, .. } = &**node else {
            return Ok(rebuilt(node, inputs));
        };
        let n = *n;
        let input = inputs.pop().expect("a head has one input");
        let folded = match &*input {
            LogicalPlan::Sort { input, by, options } => LogicalPlan::TopK {
                input: Arc::clone(input),
                by: by.clone(),
                k: n,
                options: *options,
            },
            LogicalPlan::Head { input, n: m } => LogicalPlan::Head {
                input: Arc::clone(input),
                n: n.min(*m),
            },
            LogicalPlan::TopK {
                input,
                by,
                k,
                options,
            } => LogicalPlan::TopK {
                input: Arc::clone(input),
                by: by.clone(),
                k: n.min(*k),
                options: *options,
            },
            _ => return Ok(rebuilt(node, vec![input])),
        };
        Ok(Arc::new(folded))
    })
}
