//! The logical plan: what a [`LazyFrame`](super::LazyFrame) will compute,
//! as pure data.
//!
//! Each node holds exactly the arguments of the one eager method it runs
//! (see `execute::apply`), nothing derived from its inputs, so there is
//! nothing to keep in sync. Children are `Arc`s: plans are immutable, a
//! `LazyFrame` method builds a new node over the old plan in O(1), and a
//! subplan can be shared by several plans.

use crate::dataframe::join::JoinType;
use crate::{AggExpr, DataFrame, Expr, GroupByOptions, JoinOptions, SortOptions};
use arrow::datatypes::SchemaRef;
use std::sync::{Arc, OnceLock};

/// One node of a logical plan.
#[derive(Debug)]
pub(crate) enum LogicalPlan {
    /// A frame already in memory (its arrays are shared, not copied).
    DataFrameScan { df: DataFrame },
    /// [`read_parquet`](crate::read_parquet) of `path`, whose schema was
    /// `schema` (from the footer, every column) when the plan was built.
    /// With a `projection` (non-empty, in file order), only those columns
    /// are read; `None` reads them all.
    ParquetScan {
        path: Arc<str>,
        schema: SchemaRef,
        projection: Option<Vec<Arc<str>>>,
    },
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
        how: JoinType,
        options: JoinOptions,
    },
    /// [`DataFrame::concat`] of the inputs, in order.
    Concat { inputs: Vec<Arc<LogicalPlan>> },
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

    /// A copy of this node over `inputs`, which replace its own inputs in
    /// [`inputs`](LogicalPlan::inputs) order (one each); a leaf takes none.
    /// The node's own arguments are cloned (frames and expressions share
    /// their data).
    pub(crate) fn with_inputs(&self, inputs: Vec<Arc<LogicalPlan>>) -> LogicalPlan {
        assert_eq!(
            inputs.len(),
            self.inputs().len(),
            "one new input per input of the node"
        );
        let mut inputs = inputs.into_iter();
        let mut input = || inputs.next().expect("counted above");
        match self {
            LogicalPlan::DataFrameScan { df } => LogicalPlan::DataFrameScan { df: df.clone() },
            LogicalPlan::ParquetScan {
                path,
                schema,
                projection,
            } => LogicalPlan::ParquetScan {
                path: Arc::clone(path),
                schema: Arc::clone(schema),
                projection: projection.clone(),
            },
            LogicalPlan::Filter { predicate, .. } => LogicalPlan::Filter {
                input: input(),
                predicate: predicate.clone(),
            },
            LogicalPlan::Select { exprs, .. } => LogicalPlan::Select {
                input: input(),
                exprs: exprs.clone(),
            },
            LogicalPlan::WithColumns { exprs, .. } => LogicalPlan::WithColumns {
                input: input(),
                exprs: exprs.clone(),
            },
            LogicalPlan::Aggregate {
                keys,
                options,
                aggs,
                ..
            } => LogicalPlan::Aggregate {
                input: input(),
                keys: keys.clone(),
                options: *options,
                aggs: aggs.clone(),
            },
            LogicalPlan::Sort { by, options, .. } => LogicalPlan::Sort {
                input: input(),
                by: by.clone(),
                options: *options,
            },
            LogicalPlan::TopK { by, k, options, .. } => LogicalPlan::TopK {
                input: input(),
                by: by.clone(),
                k: *k,
                options: *options,
            },
            LogicalPlan::Head { n, .. } => LogicalPlan::Head {
                input: input(),
                n: *n,
            },
            LogicalPlan::Join {
                left_on,
                right_on,
                how,
                options,
                ..
            } => LogicalPlan::Join {
                left: input(),
                right: input(),
                left_on: left_on.clone(),
                right_on: right_on.clone(),
                how: *how,
                options: *options,
            },
            LogicalPlan::Concat { inputs: old } => LogicalPlan::Concat {
                inputs: (0..old.len()).map(|_| input()).collect(),
            },
        }
    }

    // Moves the node's inputs out, leaving an empty `Concat` in each `Arc`
    // slot (`Concat` with no inputs has nothing to drop).
    fn take_inputs(&mut self) -> Vec<Arc<LogicalPlan>> {
        // One shared placeholder, so taking an input allocates nothing.
        static EMPTY: OnceLock<Arc<LogicalPlan>> = OnceLock::new();
        let empty = || {
            Arc::clone(EMPTY.get_or_init(|| Arc::new(LogicalPlan::Concat { inputs: Vec::new() })))
        };
        match self {
            LogicalPlan::DataFrameScan { .. } | LogicalPlan::ParquetScan { .. } => Vec::new(),
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Select { input, .. }
            | LogicalPlan::WithColumns { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::TopK { input, .. }
            | LogicalPlan::Head { input, .. } => vec![std::mem::replace(input, empty())],
            LogicalPlan::Join { left, right, .. } => vec![
                std::mem::replace(left, empty()),
                std::mem::replace(right, empty()),
            ],
            LogicalPlan::Concat { inputs } => std::mem::take(inputs),
        }
    }
}

// The compiler's drop glue would recurse once per node through the `Arc`
// chain and overflow the stack on a deep plan (a long chain of steps);
// this frees the nodes it solely owns with an explicit work list instead.
impl Drop for LogicalPlan {
    fn drop(&mut self) {
        let mut todo = self.take_inputs();
        while let Some(input) = todo.pop() {
            // Only the last owner frees the node; it has no inputs left
            // when it is dropped here, so its own `drop` does not recurse.
            if let Some(mut node) = Arc::into_inner(input) {
                todo.extend(node.take_inputs());
            }
        }
    }
}
