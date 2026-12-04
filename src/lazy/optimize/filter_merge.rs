//! Filter merge: two adjacent filters become one, `filter(q)` then
//! `filter(p)` becoming `filter(q & p)`.
//!
//! Both keep the rows where every predicate is true (a null drops the row
//! either way, and Kleene `&` is true exactly where both sides are), in
//! their order, so the result is the same; the merged filter evaluates `p`
//! on the rows `q` removes too, so both must be unable to fail on values.
//!
//! A merged predicate is the conjunction of the operands of `&` found at
//! the top of the merged predicates, in the order they apply, grouped into
//! a balanced tree of at most [`MAX_CONJUNCTS`] operands: evaluating,
//! printing and dropping an expression recurse over its depth, which a
//! long chain of filters must not turn into a deep expression.

use super::analysis::node_may_fail;
use super::schemas::Schemas;
use super::walk::{rebuilt, transform_up};
use crate::lazy::plan::LogicalPlan;
use crate::{BinaryOp, Expr, RusticFramesError};
use std::sync::Arc;

/// The most operands of `&` one merged predicate has.
const MAX_CONJUNCTS: usize = 64;

/// `plan` with every pair of adjacent filters that may be merged merged,
/// from the sources up.
pub(super) fn merge(plan: &Arc<LogicalPlan>) -> Result<Arc<LogicalPlan>, RusticFramesError> {
    let mut schemas = Schemas::new();
    transform_up(plan, |node, mut inputs| {
        let LogicalPlan::Filter { predicate: p, .. } = &**node else {
            return Ok(rebuilt(node, inputs));
        };
        let input = inputs.pop().expect("a filter has one input");
        let LogicalPlan::Filter {
            input: below,
            predicate: q,
        } = &*input
        else {
            return Ok(rebuilt(node, vec![input]));
        };
        // Both filters see frames with the schema of `below`.
        let frame = schemas.of(below)?;
        if node_may_fail(node, &[&frame]) || node_may_fail(&input, &[&frame]) {
            return Ok(rebuilt(node, vec![input]));
        }
        let mut operands = conjuncts(q);
        operands.extend(conjuncts(p));
        if operands.len() > MAX_CONJUNCTS {
            return Ok(rebuilt(node, vec![input]));
        }
        Ok(Arc::new(LogicalPlan::Filter {
            input: Arc::clone(below),
            predicate: balanced(&operands),
        }))
    })
}

// The operands of the `&`s at the top of `expr`, left to right: `a`, `b`
// and `c` for `(a & b) & c` and for `a & (b & c)`. Stops early, with more
// than `MAX_CONJUNCTS` operands, for a larger conjunction.
fn conjuncts(expr: &Expr) -> Vec<&Expr> {
    let mut out = Vec::new();
    // Iterative, so a deep expression cannot overflow the stack here.
    let mut todo = vec![expr];
    while let Some(e) = todo.pop() {
        if out.len() > MAX_CONJUNCTS {
            break;
        }
        match e {
            Expr::Binary {
                op: BinaryOp::And,
                left,
                right,
            } => {
                todo.push(right);
                todo.push(left);
            }
            other => out.push(other),
        }
    }
    out
}

// The conjunction of `operands` (at least one), in order, as a balanced
// tree; the left half takes the extra operand, so three operands give
// `(a & b) & c`, as two merges in a row would.
fn balanced(operands: &[&Expr]) -> Expr {
    match operands {
        [one] => (*one).clone(),
        _ => {
            let (left, right) = operands.split_at(operands.len().div_ceil(2));
            balanced(left) & balanced(right)
        }
    }
}
