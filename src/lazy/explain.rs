//! The text of [`LazyFrame::explain`](super::LazyFrame::explain): one node
//! per line, children indented by two spaces under their parent, in
//! `LogicalPlan::inputs` order. The format is stable (tests pin it
//! exactly); options are printed only when they differ from the default.

use super::plan::LogicalPlan;
use crate::{GroupByOptions, JoinOptions, SortOptions};
use std::fmt::Write;
use std::sync::Arc;

/// The plan as text, every line `'\n'`-terminated.
pub(crate) fn explain(plan: &LogicalPlan) -> String {
    let mut out = String::new();
    // Pre-order with an explicit stack of (node, depth), so a plan of any
    // depth prints in constant stack; inputs are pushed in reverse so they
    // print in `inputs` order.
    let mut todo = vec![(plan, 0usize)];
    while let Some((node, depth)) = todo.pop() {
        for _ in 0..depth {
            out.push_str("  ");
        }
        // Writing to a String cannot fail.
        let _ = writeln!(out, "{}", line(node));
        todo.extend(node.inputs().into_iter().rev().map(|i| (&**i, depth + 1)));
    }
    out
}

// The node's own line, without indentation.
fn line(plan: &LogicalPlan) -> String {
    match plan {
        LogicalPlan::DataFrameScan { df } => {
            let rows = df.shape().0;
            format!(
                "DATAFRAME [{}] ({rows} row{})",
                df.column_names().join(", "),
                if rows == 1 { "" } else { "s" }
            )
        }
        LogicalPlan::ParquetScan {
            path, projection, ..
        } => match projection {
            None => format!("SCAN PARQUET \"{path}\""),
            Some(columns) => format!("SCAN PARQUET \"{path}\" [{}]", columns.join(", ")),
        },
        LogicalPlan::Filter { predicate, .. } => format!("FILTER {predicate}"),
        LogicalPlan::Select { exprs, .. } => format!("SELECT [{}]", list(exprs)),
        LogicalPlan::WithColumns { exprs, .. } => format!("WITH_COLUMNS [{}]", list(exprs)),
        LogicalPlan::Aggregate {
            keys,
            options,
            aggs,
            ..
        } => {
            let default = GroupByOptions::default();
            format!(
                "AGGREGATE BY [{}] [{}]{}",
                keys.join(", "),
                list(aggs),
                non_default(&[
                    ("dropna", options.dropna, default.dropna),
                    ("nan_is_null", options.nan_is_null, default.nan_is_null),
                ])
            )
        }
        LogicalPlan::Sort { by, options, .. } => {
            format!("SORT BY [{}]{}", sort_keys(by), sort_options(*options))
        }
        LogicalPlan::TopK { by, k, options, .. } => {
            format!("TOP_K {k} BY [{}]{}", sort_keys(by), sort_options(*options))
        }
        LogicalPlan::Head { n, .. } => format!("HEAD {n}"),
        LogicalPlan::Concat { .. } => "CONCAT".to_string(),
        LogicalPlan::Join {
            left_on,
            right_on,
            how,
            options,
            ..
        } => {
            let default = JoinOptions::default();
            format!(
                "JOIN {} ON [{}]{}",
                how.name(),
                join_keys(left_on, right_on),
                non_default(&[
                    ("nulls_equal", options.nulls_equal, default.nulls_equal),
                    ("nan_is_null", options.nan_is_null, default.nan_is_null),
                    ("sort_outer", options.sort_outer, default.sort_outer),
                ])
            )
        }
    }
}

// `a ASC, b DESC`.
fn sort_keys(by: &[(Arc<str>, bool)]) -> String {
    by.iter()
        .map(|(name, asc)| format!("{name} {}", if *asc { "ASC" } else { "DESC" }))
        .collect::<Vec<_>>()
        .join(", ")
}

// `l1 = r1, l2 = r2`; key lists of different lengths (which the join
// rejects when it runs) print as `[l1, l2] = [r1]` inside the brackets, so
// nothing is dropped.
fn join_keys(left_on: &[Arc<str>], right_on: &[Arc<str>]) -> String {
    if left_on.len() == right_on.len() {
        left_on
            .iter()
            .zip(right_on)
            .map(|(l, r)| format!("{l} = {r}"))
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        format!("[{}] = [{}]", left_on.join(", "), right_on.join(", "))
    }
}

fn sort_options(options: SortOptions) -> String {
    let default = SortOptions::default();
    non_default(&[
        ("nulls_last", options.nulls_last, default.nulls_last),
        ("nan_is_null", options.nan_is_null, default.nan_is_null),
    ])
}

// The options that differ from their default, as ` (name=value, ...)` in
// the given (struct field) order, or nothing when all are the default, so
// adding a field never changes the text of existing plans.
fn non_default(fields: &[(&str, bool, bool)]) -> String {
    let changed: Vec<String> = fields
        .iter()
        .filter(|(_, value, default)| value != default)
        .map(|(name, value, _)| format!("{name}={value}"))
        .collect();
    if changed.is_empty() {
        String::new()
    } else {
        format!(" ({})", changed.join(", "))
    }
}

// The items' `Display`, separated by ", ".
fn list<T: std::fmt::Display>(items: &[T]) -> String {
    items
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}
