//! What the rules need to know about expressions.

use crate::dataframe::groupby::AggKind;
use crate::lazy::plan::LogicalPlan;
use crate::{AggExpr, BinaryOp, DataFrame, Expr};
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

/// Whether evaluating `expr` on rows with the schema of `input` (a
/// zero-row frame) can fail because of the values: an integer `+`, `-` or
/// `*` can overflow, and `%` can divide by zero. Every other error of an
/// expression depends only on the schema, which `collect` has checked.
/// An expression that does not even evaluate on `input` counts as one
/// that may fail.
pub(crate) fn may_fail(expr: &Expr, input: &DataFrame) -> bool {
    // Iterative, so a deep expression cannot overflow the stack here.
    let mut todo = vec![expr];
    while let Some(e) = todo.pop() {
        // No `_` arm: a new kind of expression must be classified here.
        match e {
            Expr::Column(_) | Expr::Literal(_) => {}
            Expr::Alias { expr, .. }
            | Expr::Not(expr)
            | Expr::IsIn { expr, .. }
            | Expr::IsNull(expr)
            | Expr::IsNotNull(expr)
            | Expr::StartsWith { expr, .. } => todo.push(expr),
            Expr::Binary { op, left, right } => {
                let own = match op {
                    BinaryOp::Rem => true,
                    // Integer arithmetic checks for overflow; float
                    // arithmetic never fails.
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                        e.evaluate(input).map_or(true, |s| !s.dtype().is_floating())
                    }
                    // True division: integers are divided as floats, and
                    // a zero divisor gives inf or NaN.
                    BinaryOp::Div
                    | BinaryOp::Eq
                    | BinaryOp::NotEq
                    | BinaryOp::Lt
                    | BinaryOp::LtEq
                    | BinaryOp::Gt
                    | BinaryOp::GtEq
                    | BinaryOp::And
                    | BinaryOp::Or => false,
                };
                if own {
                    return true;
                }
                todo.push(left);
                todo.push(right);
            }
        }
    }
    false
}

/// Whether the aggregate `agg` over a frame with `input`'s schema can fail
/// because of the values: an integer sum can overflow.
pub(crate) fn agg_may_fail(agg: &AggExpr, input: &DataFrame) -> bool {
    match agg.kind() {
        AggKind::Count | AggKind::Mean | AggKind::Min | AggKind::Max => false,
        AggKind::Sum => agg
            .column()
            .is_none_or(|c| input.select(c).map_or(true, |s| !s.dtype().is_floating())),
    }
}

/// Whether running `node` over frames with the schemas of `inputs` (its
/// inputs' zero-row results, in [`LogicalPlan::inputs`] order) can fail
/// because of the values. Size limits (more rows than a `u32` index
/// reaches) are not counted: removing rows can only avoid them.
pub(crate) fn node_may_fail(node: &LogicalPlan, inputs: &[&DataFrame]) -> bool {
    match node {
        LogicalPlan::Filter { predicate, .. } => may_fail(predicate, inputs[0]),
        LogicalPlan::Select { exprs, .. } | LogicalPlan::WithColumns { exprs, .. } => {
            exprs.iter().any(|e| may_fail(e, inputs[0]))
        }
        LogicalPlan::Aggregate { aggs, .. } => aggs.iter().any(|a| agg_may_fail(a, inputs[0])),
        LogicalPlan::DataFrameScan { .. }
        | LogicalPlan::ParquetScan { .. }
        | LogicalPlan::Sort { .. }
        | LogicalPlan::TopK { .. }
        | LogicalPlan::Head { .. }
        | LogicalPlan::Join { .. }
        | LogicalPlan::Concat { .. } => false,
    }
}

/// `expr` with every column `c` it reads replaced by `rename(c)`.
pub(crate) fn rename_columns(expr: &Expr, rename: &impl Fn(&Arc<str>) -> Arc<str>) -> Expr {
    // Recursive over the expression's depth, as evaluating it is.
    let renamed = |e: &Expr| Box::new(rename_columns(e, rename));
    match expr {
        Expr::Column(c) => Expr::Column(rename(c)),
        Expr::Literal(_) => expr.clone(),
        Expr::Alias { expr, name } => Expr::Alias {
            expr: renamed(expr),
            name: Arc::clone(name),
        },
        Expr::Binary { op, left, right } => Expr::Binary {
            op: *op,
            left: renamed(left),
            right: renamed(right),
        },
        Expr::Not(e) => Expr::Not(renamed(e)),
        Expr::IsIn { expr, values } => Expr::IsIn {
            expr: renamed(expr),
            values: values.clone(),
        },
        Expr::IsNull(e) => Expr::IsNull(renamed(e)),
        Expr::IsNotNull(e) => Expr::IsNotNull(renamed(e)),
        Expr::StartsWith { expr, prefix } => Expr::StartsWith {
            expr: renamed(expr),
            prefix: prefix.clone(),
        },
    }
}
