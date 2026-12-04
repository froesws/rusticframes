//! What the rules need to know about expressions.

use crate::Expr;
use std::sync::Arc;

/// The names of the columns `expr` reads, each once, in the order of their
/// first reference (left operand before right).
pub(crate) fn column_refs(expr: &Expr) -> Vec<Arc<str>> {
    let mut out: Vec<Arc<str>> = Vec::new();
    // Iterative, so a deep expression cannot overflow the stack here.
    let mut todo = vec![expr];
    while let Some(e) = todo.pop() {
        match e {
            Expr::Column(name) => {
                if !out.contains(name) {
                    out.push(Arc::clone(name));
                }
            }
            Expr::Literal(_) => {}
            Expr::Alias { expr, .. }
            | Expr::Not(expr)
            | Expr::IsIn { expr, .. }
            | Expr::IsNull(expr)
            | Expr::IsNotNull(expr)
            | Expr::StartsWith { expr, .. } => todo.push(expr),
            Expr::Binary { left, right, .. } => {
                // Right pushed first, so the left operand is visited first.
                todo.push(right);
                todo.push(left);
            }
        }
    }
    out
}
