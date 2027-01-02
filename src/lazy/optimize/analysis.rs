//! What the rules need to know about expressions.

use crate::dataframe::groupby::AggKind;
use crate::dataframe::join::JoinType;
use crate::expr::literal_of;
use crate::lazy::plan::LogicalPlan;
use crate::{AggExpr, BinaryOp, DataFrame, Expr, Series};
use arrow::datatypes::DataType;
use std::sync::Arc;

/// The names of the columns `expr` reads, each once, in the order of their
/// first reference (left operand before right).
pub(in crate::lazy) fn column_refs(expr: &Expr) -> Vec<Arc<str>> {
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
            // Reversed, so the left operand is visited first.
            _ => todo.extend(e.children().into_iter().rev().flatten()),
        }
    }
    out
}

/// Whether evaluating `expr` on rows with the schema of `input` (a
/// zero-row frame) can fail because of the values: an integer `+`, `-` or
/// `*` can overflow, and `%` can divide by zero. Every other error of an
/// expression depends only on the schema, which `collect` has checked.
/// A `+`, `-`, `*` or `%` whose operands do not even evaluate on
/// `input` counts as one that may fail; elsewhere a type error is not
/// looked for, since `collect` reports it before any rule runs.
pub(in crate::lazy) fn may_fail(expr: &Expr, input: &DataFrame) -> bool {
    // Iterative, so a deep expression cannot overflow the stack here.
    let mut todo = vec![expr];
    while let Some(e) = todo.pop() {
        // No `_` arm: a new kind of expression must be classified here.
        match e {
            Expr::Column(_) | Expr::Literal(_) => {}
            Expr::Alias { .. }
            | Expr::Not(_)
            | Expr::IsIn { .. }
            | Expr::IsNull(_)
            | Expr::IsNotNull(_)
            | Expr::StartsWith { .. } => todo.extend(e.children().into_iter().flatten()),
            Expr::Binary { op, left, right } => match op {
                BinaryOp::Rem => return true,
                // Integer arithmetic checks for overflow; float arithmetic
                // never fails. The whole operation, operands included, is
                // classified at once.
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                    if arithmetic_may_fail(e, input) {
                        return true;
                    }
                }
                // True division: integers are divided as floats, and a
                // zero divisor gives inf or NaN.
                BinaryOp::Div
                | BinaryOp::Eq
                | BinaryOp::NotEq
                | BinaryOp::Lt
                | BinaryOp::LtEq
                | BinaryOp::Gt
                | BinaryOp::GtEq
                | BinaryOp::And
                | BinaryOp::Or => {
                    todo.push(left);
                    todo.push(right);
                }
            },
        }
    }
    false
}

// [`may_fail`] for the `+`, `-` or `*` expression `expr`: whether it, or
// a `+`, `-`, `*` or `%` below it, may fail. One pass from the leaves up:
// each sub-expression is evaluated once, on zero rows, from the results of
// its operands, so the cost grows with the size of `expr` (evaluating the
// whole sub-expression at each `+` would grow with its cube).
fn arithmetic_may_fail(expr: &Expr, input: &DataFrame) -> bool {
    enum Step<'a> {
        Enter(&'a Expr),
        Exit(&'a Expr),
    }
    // Iterative, so a deep expression cannot overflow the stack here.
    let mut todo = vec![Step::Enter(expr)];
    // The zero-row results of the operands evaluated so far, `None` for
    // one that does not evaluate.
    let mut results: Vec<Option<Series>> = Vec::new();
    while let Some(step) = todo.pop() {
        match step {
            Step::Enter(e) => {
                if matches!(
                    e,
                    Expr::Binary {
                        op: BinaryOp::Rem,
                        ..
                    }
                ) {
                    return true;
                }
                todo.push(Step::Exit(e));
                // Reversed, so the left operand is evaluated first.
                for operand in operands(e).into_iter().rev().flatten() {
                    todo.push(Step::Enter(operand));
                }
            }
            Step::Exit(e) => {
                let n = operands(e).iter().flatten().count();
                let args = results.split_off(results.len() - n);
                let result = evaluate_over(e, args, input);
                let arithmetic = matches!(
                    e,
                    Expr::Binary {
                        op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul,
                        ..
                    }
                );
                if arithmetic && result.as_ref().is_none_or(|s| !s.dtype().is_floating()) {
                    return true;
                }
                results.push(result);
            }
        }
    }
    false
}

// The operands of `e` that `Expr::evaluate` evaluates before combining
// them, left to right: its [`evaluated`] direct sub-expressions.
pub(in crate::lazy) fn operands(e: &Expr) -> [Option<&Expr>; 2] {
    e.children().map(|c| c.filter(|o| evaluated(e, o)))
}

// Whether `Expr::evaluate` evaluates the direct sub-expression `child` of
// `e` before combining: always, except an operand of a binary operator
// that is a literal (looking through aliases), which `evaluate` reads as
// a literal. (An alias of a literal, on its own, is evaluated.)
fn evaluated(e: &Expr, child: &Expr) -> bool {
    !matches!(e, Expr::Binary { .. }) || literal_of(child).is_none()
}

// `e` evaluated on `input` (zero rows), given the zero-row results `args`
// of its [`operands`]: `e` with each operand replaced by a column holding
// its result, evaluated over those columns. `None` if `e` or an operand
// does not evaluate.
pub(in crate::lazy) fn evaluate_over(
    e: &Expr,
    args: Vec<Option<Series>>,
    input: &DataFrame,
) -> Option<Series> {
    if args.is_empty() {
        return e.evaluate(input).ok();
    }
    let names = ["\0left", "\0right"];
    let mut columns = Vec::with_capacity(args.len());
    for (arg, name) in args.into_iter().zip(names) {
        let arg = arg?;
        columns.push(arg.derived(name, arg.data().clone()));
    }
    let frame = DataFrame::new(columns).ok()?;
    let mut placeholders = names.iter().map(|n| Expr::Column(Arc::from(*n)));
    let shallow = e.map_children(|o| {
        if evaluated(e, o) {
            placeholders.next().expect("one placeholder per operand")
        } else {
            o.clone()
        }
    });
    shallow.evaluate(&frame).ok()
}

/// Whether the aggregate `agg` over a frame with `input`'s schema can fail
/// because of the values: an integer sum can overflow (a count of true
/// values, the sum of booleans, cannot).
pub(in crate::lazy) fn agg_may_fail(agg: &AggExpr, input: &DataFrame) -> bool {
    match agg.kind() {
        AggKind::Count(_) | AggKind::Size | AggKind::Mean | AggKind::Min | AggKind::Max => false,
        AggKind::Sum => agg.column().is_none_or(|c| {
            input.column(c).map_or(true, |s| {
                !s.dtype().is_floating() && *s.dtype() != DataType::Boolean
            })
        }),
    }
}

/// Whether running `node` over frames with the schemas of `inputs` (its
/// inputs' zero-row results, in [`LogicalPlan::inputs`] order) can fail
/// because of the values. Size limits (more rows than a `u32` index
/// reaches) are not counted: removing rows can only avoid them.
pub(in crate::lazy) fn node_may_fail(node: &LogicalPlan, inputs: &[&DataFrame]) -> bool {
    match node {
        LogicalPlan::Filter { predicate, .. } => may_fail(predicate, inputs[0]),
        LogicalPlan::Select { exprs, .. } | LogicalPlan::WithColumns { exprs, .. } => {
            exprs.iter().any(|e| may_fail(e, inputs[0]))
        }
        LogicalPlan::Aggregate { aggs, .. } => aggs.iter().any(|a| agg_may_fail(a, inputs[0])),
        // An outer join puts each pair of keys in one type; a UInt64 key
        // next to a signed one goes to Int64, which a value above
        // `i64::MAX` fails. Counted, conservatively, for any pair of keys
        // of different dtypes.
        LogicalPlan::Join {
            left_on,
            right_on,
            how,
            ..
        } => {
            *how == JoinType::Outer
                && left_on.iter().zip(right_on).any(|(l, r)| {
                    match (inputs[0].column(l), inputs[1].column(r)) {
                        (Ok(l), Ok(r)) => l.dtype() != r.dtype(),
                        _ => true,
                    }
                })
        }
        LogicalPlan::DataFrameScan { .. }
        | LogicalPlan::ParquetScan { .. }
        | LogicalPlan::Sort { .. }
        | LogicalPlan::TopK { .. }
        | LogicalPlan::Head { .. }
        | LogicalPlan::Concat { .. } => false,
    }
}

/// `expr` with every column `c` it reads replaced by `rename(c)`.
pub(in crate::lazy) fn rename_columns(
    expr: &Expr,
    rename: &impl Fn(&Arc<str>) -> Arc<str>,
) -> Expr {
    // Recursive over the expression's depth, as evaluating it is.
    match expr {
        Expr::Column(c) => Expr::Column(rename(c)),
        _ => expr.map_children(|e| rename_columns(e, rename)),
    }
}
