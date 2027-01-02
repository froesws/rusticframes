//! The query optimizer: rewrites a logical plan into one that computes the
//! same result, bit for bit and with the same errors (but for a streamed
//! group-by's float sums and means, which are rounded differently), with
//! less work. See the
//! [`lazy` module documentation](super#optimization) for the rewrites and
//! the guarantees.

pub(super) mod analysis;
mod filter_merge;
mod predicate;
mod projection;
mod schemas;
mod top_k;
mod walk;

use super::plan::LogicalPlan;
use super::{execute, explain};
use crate::RusticFramesError;
use std::sync::Arc;

/// Which rewrites [`LazyFrame::collect_with`](super::LazyFrame::collect_with)
/// may apply, and whether it streams. The default turns every rewrite and
/// streaming on; none of them changes an error, nor a result but for the
/// float sums and means of a group-by that streams, which are rounded
/// differently (see the [module documentation](super#optimization)), so turning one off only
/// makes a query slower.
///
/// # Examples
///
/// ```
/// use rusticframes::{DataFrame, OptimizeOptions, Series};
///
/// // The builders are `const`.
/// const NO_TOP_K: OptimizeOptions = OptimizeOptions::new().top_k(false);
/// assert!(!NO_TOP_K.top_k && NO_TOP_K.projection_pushdown);
/// assert_eq!(OptimizeOptions::default(), OptimizeOptions::new());
///
/// let df = DataFrame::new(vec![Series::from("x", vec![3i32, 1, 2])]).unwrap();
/// let lf = df.lazy().sort_by_asc("x").head(2);
/// assert_eq!(lf.collect_with(NO_TOP_K).unwrap(), lf.collect().unwrap());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct OptimizeOptions {
    /// Move filters toward the sources (default `true`).
    pub predicate_pushdown: bool,
    /// Merge adjacent filters into one (default `true`).
    pub filter_merge: bool,
    /// Rewrite a sort followed by a head into a top-k (default `true`).
    pub top_k: bool,
    /// Read and carry only the columns the query needs (default `true`).
    pub projection_pushdown: bool,
    /// Run each chain of filters, `select`s and `with_columns`, and each
    /// group-by, over slices of its input in parallel, without
    /// materializing the steps between them (default `true`; see
    /// [Streaming](super#streaming)). Not a rewrite:
    /// [`OptimizeOptions::none`] keeps it on.
    pub streaming: bool,
}

impl OptimizeOptions {
    /// Every rewrite on, as [`OptimizeOptions::default`].
    #[must_use]
    pub const fn new() -> Self {
        OptimizeOptions {
            predicate_pushdown: true,
            filter_merge: true,
            top_k: true,
            projection_pushdown: true,
            streaming: true,
        }
    }

    /// Every rewrite off: the plan runs as built (streamed, as
    /// [`streaming`](OptimizeOptions::streaming) is not a rewrite).
    #[must_use]
    pub const fn none() -> Self {
        OptimizeOptions {
            predicate_pushdown: false,
            filter_merge: false,
            top_k: false,
            projection_pushdown: false,
            streaming: true,
        }
    }

    /// Sets [`predicate_pushdown`](OptimizeOptions::predicate_pushdown).
    #[must_use]
    pub const fn predicate_pushdown(mut self, on: bool) -> Self {
        self.predicate_pushdown = on;
        self
    }

    /// Sets [`filter_merge`](OptimizeOptions::filter_merge).
    #[must_use]
    pub const fn filter_merge(mut self, on: bool) -> Self {
        self.filter_merge = on;
        self
    }

    /// Sets [`top_k`](OptimizeOptions::top_k).
    #[must_use]
    pub const fn top_k(mut self, on: bool) -> Self {
        self.top_k = on;
        self
    }

    /// Sets [`projection_pushdown`](OptimizeOptions::projection_pushdown).
    #[must_use]
    pub const fn projection_pushdown(mut self, on: bool) -> Self {
        self.projection_pushdown = on;
        self
    }

    /// Sets [`streaming`](OptimizeOptions::streaming).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, OptimizeOptions, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![3i32, 1, 2])]).unwrap();
    /// let lf = df.lazy().filter(col("x").gt(lit(1)));
    /// let whole_steps = OptimizeOptions::new().streaming(false);
    /// assert_eq!(lf.collect_with(whole_steps).unwrap(), lf.collect().unwrap());
    /// ```
    #[must_use]
    pub const fn streaming(mut self, on: bool) -> Self {
        self.streaming = on;
        self
    }
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        OptimizeOptions::new()
    }
}

/// `plan` rewritten with the rules `options` turns on: a pure function
/// that shares every unchanged subtree with `plan`. `plan` must be valid
/// (`collect` has checked it on zero rows); the result is checked by
/// [`verify`].
pub(in crate::lazy) fn optimize(
    plan: &Arc<LogicalPlan>,
    options: OptimizeOptions,
) -> Arc<LogicalPlan> {
    // One pass per rule, each once, in a fixed order; each pass binds its
    // field here, so a new field cannot be forgotten.
    let OptimizeOptions {
        predicate_pushdown,
        filter_merge,
        top_k,
        projection_pushdown,
        // How the plan runs, not a rewrite.
        streaming: _,
    } = options;
    let mut optimized = Arc::clone(plan);
    if predicate_pushdown {
        optimized = pass(&optimized, predicate::pushdown);
    }
    if projection_pushdown {
        optimized = pass(&optimized, projection::pushdown);
    }
    // After projection pushdown, which can put a head right on a sort
    // by removing a `select` between them.
    if top_k {
        optimized = pass(&optimized, top_k::rewrite);
    }
    // After projection pushdown, which can make two filters adjacent by
    // removing a `select` between them.
    if filter_merge {
        optimized = pass(&optimized, filter_merge::merge);
    }
    // A pass that changes nothing returns its input, so an unchanged plan
    // needs no check.
    if Arc::ptr_eq(&optimized, plan) {
        optimized
    } else {
        verify(plan, optimized)
    }
}

// `rule` applied to `plan`, or `plan` itself if the rule fails, which it
// does only on an invalid plan: a bug, since `collect` validates first.
fn pass(
    plan: &Arc<LogicalPlan>,
    rule: fn(&Arc<LogicalPlan>) -> Result<Arc<LogicalPlan>, RusticFramesError>,
) -> Arc<LogicalPlan> {
    rule(plan).unwrap_or_else(|e| {
        debug_assert!(false, "an optimizer pass failed: {e:?}");
        Arc::clone(plan)
    })
}

/// `optimized` when its zero-row result has `plan`'s names and dtypes, else
/// `plan`: a bug in a rule then costs speed, not a wrong result. Debug
/// builds (the tests) fail instead.
pub(in crate::lazy) fn verify(
    plan: &Arc<LogicalPlan>,
    optimized: Arc<LogicalPlan>,
) -> Arc<LogicalPlan> {
    let same = match (execute::schema(plan), execute::schema(&optimized)) {
        (Ok(want), Ok(got)) => want == got,
        _ => false,
    };
    if same {
        optimized
    } else {
        debug_assert!(
            false,
            "the optimizer changed the plan's schema; plan:\n{}optimized:\n{}",
            explain::explain(plan),
            explain::explain(&optimized)
        );
        Arc::clone(plan)
    }
}
