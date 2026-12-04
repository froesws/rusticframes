//! The query optimizer: rewrites a logical plan into one that computes the
//! same result, bit for bit and with the same errors, with less work. See
//! the [`lazy` module documentation](super#optimization) for the rewrites
//! and the guarantees.

use super::plan::LogicalPlan;
use std::sync::Arc;

/// Which rewrites [`LazyFrame::collect_with`](super::LazyFrame::collect_with)
/// may apply. The default turns every rewrite on; none of them changes a
/// result or an error (see the [module documentation](super#optimization)),
/// so turning one off only makes a query slower.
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
}

impl OptimizeOptions {
    /// Every rewrite on, as [`OptimizeOptions::default`].
    pub const fn new() -> Self {
        // `todo!` formats, which a `const fn` cannot.
        panic!("not yet implemented: M3: OptimizeOptions::new")
    }

    /// Every rewrite off: the plan runs as built.
    pub const fn none() -> Self {
        // `todo!` formats, which a `const fn` cannot.
        panic!("not yet implemented: M3: OptimizeOptions::none")
    }

    /// Sets [`predicate_pushdown`](OptimizeOptions::predicate_pushdown).
    pub const fn predicate_pushdown(self, on: bool) -> Self {
        let _ = (self, on);
        // `todo!` formats, which a `const fn` cannot.
        panic!("not yet implemented: M3: OptimizeOptions::predicate_pushdown")
    }

    /// Sets [`filter_merge`](OptimizeOptions::filter_merge).
    pub const fn filter_merge(self, on: bool) -> Self {
        let _ = (self, on);
        // `todo!` formats, which a `const fn` cannot.
        panic!("not yet implemented: M3: OptimizeOptions::filter_merge")
    }

    /// Sets [`top_k`](OptimizeOptions::top_k).
    pub const fn top_k(self, on: bool) -> Self {
        let _ = (self, on);
        // `todo!` formats, which a `const fn` cannot.
        panic!("not yet implemented: M3: OptimizeOptions::top_k")
    }

    /// Sets [`projection_pushdown`](OptimizeOptions::projection_pushdown).
    pub const fn projection_pushdown(self, on: bool) -> Self {
        let _ = (self, on);
        // `todo!` formats, which a `const fn` cannot.
        panic!("not yet implemented: M3: OptimizeOptions::projection_pushdown")
    }
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        todo!("M3: OptimizeOptions::default")
    }
}

/// `plan` rewritten with the rules `options` turns on. `plan` must be valid
/// (its zero-row run succeeds).
// Used by `collect_with` once it is implemented.
#[allow(dead_code)]
pub(crate) fn optimize(plan: &Arc<LogicalPlan>, options: OptimizeOptions) -> Arc<LogicalPlan> {
    todo!(
        "M3: optimize {options:?}\n{}",
        super::explain::explain(plan)
    )
}

/// `optimized` when its schema equals `plan`'s, else `plan`.
// Used by `optimize` once it is implemented.
#[allow(dead_code)]
pub(crate) fn verify(plan: &Arc<LogicalPlan>, optimized: Arc<LogicalPlan>) -> Arc<LogicalPlan> {
    todo!(
        "M3: verify\n{}\n{}",
        super::explain::explain(plan),
        super::explain::explain(&optimized)
    )
}
