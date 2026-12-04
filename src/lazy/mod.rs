//! Lazy queries: build a plan first, run it with [`LazyFrame::collect`].

#[cfg(test)]
mod tests;

use crate::{DataFrame, Expr, RusticFramesError};
use arrow::datatypes::SchemaRef;

/// A query plan over [`DataFrame`]s, run by [`LazyFrame::collect`].
#[derive(Clone, Debug)]
pub struct LazyFrame {
    _todo: (),
}

impl DataFrame {
    /// A lazy query starting from this frame.
    pub fn lazy(&self) -> LazyFrame {
        todo!("M2: DataFrame::lazy {:?}", self.shape())
    }
}

impl From<DataFrame> for LazyFrame {
    fn from(df: DataFrame) -> LazyFrame {
        todo!("M2: LazyFrame::from {:?}", df.shape())
    }
}

impl LazyFrame {
    /// Keeps the rows for which `predicate` is true, as
    /// [`DataFrame::filter`].
    pub fn filter(&self, predicate: Expr) -> LazyFrame {
        todo!("M2: LazyFrame::filter {predicate:?}")
    }

    /// The names and dtypes of the result, without running the query.
    pub fn schema(&self) -> Result<SchemaRef, RusticFramesError> {
        todo!("M2: LazyFrame::schema")
    }

    /// Runs the query: the eager chain's result, bit for bit.
    pub fn collect(&self) -> Result<DataFrame, RusticFramesError> {
        todo!("M2: LazyFrame::collect")
    }

    /// The plan as text, one node per line.
    pub fn explain(&self) -> String {
        todo!("M2: LazyFrame::explain")
    }
}
