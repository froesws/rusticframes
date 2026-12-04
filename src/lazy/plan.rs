//! The logical plan: what a [`LazyFrame`](super::LazyFrame) will compute,
//! as pure data.
//!
//! Each node holds exactly the arguments of the one eager method it runs
//! (see `execute::apply`), nothing derived from its inputs, so there is
//! nothing to keep in sync. Children are `Arc`s: plans are immutable, a
//! `LazyFrame` method builds a new node over the old plan in O(1), and a
//! subplan can be shared by several plans.

use crate::{AggExpr, DataFrame, Expr, GroupByOptions, JoinOptions, SortOptions};
use arrow::datatypes::SchemaRef;
use std::sync::Arc;

/// One node of a logical plan.
#[derive(Debug)]
pub(crate) enum LogicalPlan {
    /// A frame already in memory (its arrays are shared, not copied).
    DataFrameScan { df: DataFrame },
    /// [`read_parquet`](crate::read_parquet) of `path`, whose schema was
    /// `schema` (from the footer) when the plan was built.
    ParquetScan { path: Arc<str>, schema: SchemaRef },
    /// [`DataFrame::filter`].
    Filter {
        input: Arc<LogicalPlan>,
        predicate: Expr,
    },
    /// [`DataFrame::select_exprs`].
    Select {
        input: Arc<LogicalPlan>,
        exprs: Vec<Expr>,
    },
    /// [`DataFrame::with_columns`].
    WithColumns {
        input: Arc<LogicalPlan>,
        exprs: Vec<Expr>,
    },
    /// [`DataFrame::group_by_with`], then
    /// [`GroupedDataFrame::agg`](crate::dataframe::groupby::GroupedDataFrame::agg).
    Aggregate {
        input: Arc<LogicalPlan>,
        keys: Vec<Arc<str>>,
        options: GroupByOptions,
        aggs: Vec<AggExpr>,
    },
    /// [`DataFrame::sort_by_columns_with`]; `by` holds `(column, ascending)`.
    Sort {
        input: Arc<LogicalPlan>,
        by: Vec<(Arc<str>, bool)>,
        options: SortOptions,
    },
    /// [`DataFrame::top_k_with`]; `by` holds `(column, ascending)`.
    TopK {
        input: Arc<LogicalPlan>,
        by: Vec<(Arc<str>, bool)>,
        k: usize,
        options: SortOptions,
    },
    /// [`DataFrame::head`].
    Head { input: Arc<LogicalPlan>, n: usize },
    /// [`DataFrame::join_inner_with`], [`DataFrame::join_left_with`] or
    /// [`DataFrame::join_outer_with`], by `how`.
    Join {
        left: Arc<LogicalPlan>,
        right: Arc<LogicalPlan>,
        left_on: Vec<Arc<str>>,
        right_on: Vec<Arc<str>>,
        how: JoinHow,
        options: JoinOptions,
    },
    /// [`DataFrame::concat`] of the inputs, in order.
    Concat { inputs: Vec<Arc<LogicalPlan>> },
}

/// Which rows a [`LogicalPlan::Join`] keeps, as the eager method it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinHow {
    /// Matched rows only.
    Inner,
    /// Every left row.
    Left,
    /// Every row of both sides.
    Outer,
}

impl LogicalPlan {
    /// The node's inputs, in the order `execute::apply` receives them
    /// (left before right for a join). Empty for a leaf.
    pub(crate) fn inputs(&self) -> Vec<&Arc<LogicalPlan>> {
        match self {
            LogicalPlan::DataFrameScan { .. } | LogicalPlan::ParquetScan { .. } => Vec::new(),
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Select { input, .. }
            | LogicalPlan::WithColumns { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::TopK { input, .. }
            | LogicalPlan::Head { input, .. } => vec![input],
            LogicalPlan::Join { left, right, .. } => vec![left, right],
            LogicalPlan::Concat { inputs } => inputs.iter().collect(),
        }
    }
}
