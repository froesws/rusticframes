//! Lazy queries: build a plan first, run it with [`LazyFrame::collect`].
//!
//! A [`LazyFrame`] records operations instead of running them. Start one
//! from a frame with [`DataFrame::lazy`] or from a file with
//! [`scan_parquet`], chain the same methods as on [`DataFrame`] (same
//! names, same arguments, with a [`LazyFrame`] wherever the eager method
//! takes another frame), and call [`collect`](LazyFrame::collect) once
//! at the end:
//!
//! ```
//! use rusticframes::{DataFrame, Series, col, lit};
//!
//! let df = DataFrame::new(vec![
//!     Series::from("qty", vec![10i32, 30, 50]),
//!     Series::from("mode", vec!["MAIL", "AIR", "SHIP"]),
//! ])
//! .unwrap();
//! let query = df
//!     .lazy()
//!     .filter(col("qty").lt(lit(40)))
//!     .filter(col("mode").neq(lit("AIR")));
//! assert_eq!(
//!     query.explain(),
//!     "FILTER mode != 'AIR'\n  FILTER qty < 40\n    DATAFRAME [qty, mode] (3 rows)\n"
//! );
//! let eager = df
//!     .filter(col("qty").lt(lit(40)))
//!     .unwrap()
//!     .filter(col("mode").neq(lit("AIR")))
//!     .unwrap();
//! assert_eq!(query.collect().unwrap(), eager);
//! ```
//!
//! # Lazy is eager, later
//!
//! Every plan node runs exactly one public eager method with the arguments
//! that were given to the lazy method of the same name, so a collected
//! result is the eager chain's result bit for bit: same values, names,
//! dtypes and date formats, the same pandas defaults and the same options
//! for Arrow behaviour, and the same independence from SIMD level, `rayon`
//! and thread count. One exception: a group-by that streams (see
//! [Streaming](#streaming)) adds its float sums and means in another
//! order, so they are rounded differently from the eager chain's (see
//! [Streaming](#streaming) for how far that can go).
//!
//! # Optimization
//!
//! [`collect`](LazyFrame::collect) does not always run the plan as built:
//! it first rewrites it into a plan that does less work, by removing,
//! moving or fusing eager calls whose composition is provably the same.
//! [`explain`](LazyFrame::explain) shows the plan as built,
//! [`explain_optimized`](LazyFrame::explain_optimized) the plan that runs.
//! Each rewrite has a switch in [`OptimizeOptions`], for
//! [`collect_with`](LazyFrame::collect_with);
//! `collect_with(OptimizeOptions::none())` runs the plan as built.
//!
//! The rewrites:
//!
//! - **Projection pushdown**: every step gets only the columns the steps
//!   after it need, so in-memory sources are narrowed to those columns
//!   (their arrays are shared, not copied), Parquet scans decode only
//!   those columns, and a `select` that would only repeat its
//!   input's columns is removed. A `select` or `with_columns`
//!   expression whose column nobody needs is dropped (a `with_columns`
//!   left with none is removed), unless it can fail on values (integer
//!   `+`, `-`, `*` and `%`), or, in `with_columns`, replaces a column.
//!
//! ```
//! use rusticframes::{DataFrame, Series, col, lit};
//!
//! let df = DataFrame::new(vec![
//!     Series::from("a", vec![1i32, 2, 3]),
//!     Series::from("b", vec![0.5, 1.5, 2.5]),
//!     Series::from("c", vec!["x", "y", "z"]),
//! ])
//! .unwrap();
//! let lf = df.lazy().filter(col("a").gt(lit(1))).select([col("b")]);
//! // `c` is never carried.
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "SELECT [b]\n  FILTER a > 1\n    DATAFRAME [a, b] (3 rows)\n"
//! );
//! let eager = df.filter(col("a").gt(lit(1))).unwrap().select([col("b")]).unwrap();
//! assert_eq!(lf.collect().unwrap(), eager);
//! // Nobody reads `twice`, and float arithmetic cannot fail: it is not
//! // computed. `a + 1` may overflow, so it still runs.
//! let exprs = [(col("b") * lit(2.0)).alias("twice"), (col("a") + lit(1)).alias("next")];
//! let lf = df.lazy().with_columns(exprs.clone()).select([col("c")]);
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "SELECT [c]\n  WITH_COLUMNS [a + 1 AS next]\n    DATAFRAME [a, c] (3 rows)\n"
//! );
//! let eager = df.with_columns(exprs).unwrap().select([col("c")]).unwrap();
//! assert_eq!(lf.collect().unwrap(), eager);
//! ```
//!
//! - **Predicate pushdown**: a filter moves below the steps that cannot
//!   change which rows it keeps, toward the sources, so those steps
//!   process fewer rows: sorts, other filters, and `select` and
//!   `with_columns` when the filter reads none of the columns they
//!   compute (a renamed column is read under its old name). A filter that
//!   reads one side of an inner join goes into that side (a `_right`
//!   column is read under the right side's name); below a left join only
//!   one that reads the left side does, and none goes below an outer
//!   join, since filtering first would change which rows get nulls.
//!   A filter goes into every input of a `concat`, and below a group-by
//!   when it reads only group keys that are not floats (it then keeps or
//!   removes whole groups; float keys group NaN with null and -0.0 with
//!   0.0, so a filter on them could split a group).
//!   Filters, `select` and `with_columns` that can fail on values
//!   (integer `+`, `-`, `*` and `%`), and group-bys that can (an integer
//!   `sum` can overflow), stop it: they always see the rows they see as
//!   built. `head` and `top_k` stop it too.
//!
//! ```
//! use rusticframes::{DataFrame, Series, col, lit};
//!
//! let df = DataFrame::new(vec![
//!     Series::from("a", vec![3i32, 1, 2]),
//!     Series::from("b", vec![0.5, 1.5, 2.5]),
//! ])
//! .unwrap();
//! let lf = df
//!     .lazy()
//!     .select([col("a").alias("x"), col("b")])
//!     .sort_by_asc("x")
//!     .filter(col("x").gt(lit(1)));
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "SORT BY [x ASC]\n  SELECT [a AS x, b]\n    FILTER a > 1\n      DATAFRAME [a, b] (3 rows)\n"
//! );
//! let right = DataFrame::new(vec![
//!     Series::from("a", vec![1i32, 2]),
//!     Series::from("b", vec![9.5, 0.5]),
//! ])
//! .unwrap();
//! let lf = df.lazy().join_inner(&right.lazy(), "a", "a").filter(col("b_right").gt(lit(1.0)));
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "JOIN INNER ON [a = a]\n  DATAFRAME [a, b] (3 rows)\n  FILTER b > 1.0\n    DATAFRAME [a, b] (2 rows)\n"
//! );
//! // A filter on a group key removes whole groups: it runs first.
//! let lf = df.lazy().group_by("a").mean("b").filter(col("a").gt(lit(1)));
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "AGGREGATE BY [a] [mean(b)]\n  FILTER a > 1\n    DATAFRAME [a, b] (3 rows)\n"
//! );
//! assert_eq!(lf.collect().unwrap(), df.group_by("a").unwrap().mean("b").unwrap().filter(col("a").gt(lit(1))).unwrap());
//! ```
//!
//! - **Filter merge**: adjacent filters become one, whose predicate is the
//!   `&` of theirs in the order they apply, unless one of them can fail on
//!   values (integer `+`, `-`, `*` and `%`), since the merged filter
//!   evaluates every predicate on every row.
//!
//! ```
//! use rusticframes::{DataFrame, Series, col, lit};
//!
//! let df = DataFrame::new(vec![
//!     Series::from("a", vec![1i32, 2, 3]),
//!     Series::from("b", vec![0.5, 1.5, 2.5]),
//! ])
//! .unwrap();
//! let lf = df.lazy().filter(col("a").gt(lit(1))).filter(col("b").lt(lit(2.0)));
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "FILTER (a > 1) & (b < 2.0)\n  DATAFRAME [a, b] (3 rows)\n"
//! );
//! // `a + 1` may overflow: that filter runs only on the rows `b < 2.0` keeps.
//! let lf = df.lazy().filter(col("b").lt(lit(2.0))).filter((col("a") + lit(1)).gt(lit(2)));
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "FILTER (a + 1) > 2\n  FILTER b < 2.0\n    DATAFRAME [a, b] (3 rows)\n"
//! );
//! ```
//!
//! - **Top-k**: a `head(n)` right after a sort becomes a `top_k` with the
//!   same keys and options, which sorts only the rows it keeps; a `head`
//!   right after another `head` or a `top_k` folds into it, keeping the
//!   smaller count.
//!
//! ```
//! use rusticframes::{DataFrame, Series};
//!
//! let df = DataFrame::new(vec![Series::from("a", vec![3i32, 1, 2])]).unwrap();
//! let lf = df.lazy().sort_by_desc("a").head(5).head(2);
//! assert_eq!(
//!     lf.explain_optimized().unwrap(),
//!     "TOP_K 2 BY [a DESC]\n  DATAFRAME [a] (3 rows)\n"
//! );
//! assert_eq!(lf.collect().unwrap(), df.sort_by_desc("a").unwrap().head(2));
//! ```
//!
//! No rewrite changes what a query returns or how it fails, for any
//! options:
//!
//! - the result is the eager chain's, bit for bit, as above (with
//!   streaming, a rewrite may change a group-by's float sums and means,
//!   whose rounding depends on the rows its input has: see
//!   [Streaming](#streaming));
//! - the plan is validated as built, before it is optimized, so a mistake
//!   in it gives the same error as without the optimizer;
//! - an error that depends on the values (integer overflow, division by
//!   zero) is neither added nor removed nor changed, even where running a
//!   later filter first would avoid it: a step that can fail on values
//!   always sees the rows it would see in the plan as built.
//!
//! As a last check, an optimized plan whose result would not have the
//! plan's column names and dtypes is discarded, and the plan runs as
//! built.
//!
//! One difference is accepted: a Parquet column the query does not need
//! is not read, so a corrupt chunk in such a column no longer makes the
//! query fail. The check that the file has not changed since
//! [`scan_parquet`] still compares its whole footer schema, so a changed
//! file gives the same [`RusticFramesError::SchemaMismatch`] either way.
//!
//! # Streaming
//!
//! [`collect`](LazyFrame::collect) streams by default: each chain of
//! filters, `select`s, `with_columns` and joins (but outer joins that sort
//! their rows by key, [`JoinOptions::sort_outer`], the default) over one
//! source (a Parquet scan, a frame, or the result of a step that needs
//! its whole input; a join's chain is the one of its left input) runs as a
//! pipeline when it has a filter or a join, or ends in a group-by (one
//! without steps included). The source is cut into slices of 65,536 rows,
//! which go through the whole chain in parallel (with the `rayon` feature,
//! on the current thread pool); a Parquet file is decoded a chunk of row
//! groups at a time, the next chunk while the slices of the last one go
//! through the chain. When a chain over a scan starts with a filter that
//! dropped most rows of a chunk in long runs (as a filter on the column a
//! file is sorted by does), the next chunks decode the filter's columns
//! first and the others only for the rows it keeps, skipping the pages
//! that hold none; the slices, and so the results, are the same. A string
//! column that the file stores with a small dictionary (at most 16 KiB in
//! every row group) stays one inside the chain: a filter on it runs once
//! per distinct value and a group-by of it numbers integers; results have
//! plain strings all the same. The steps
//! of a chain are never materialized over the whole input, and a filtered
//! scan never holds the rows it drops. The slices are then stacked in
//! order or, when the chain ends in a group-by, aggregated each on its
//! own, and the partial aggregates merged in the slices' order. A chain
//! without a filter or a join that does not end in a group-by keeps every
//! row: it runs as without streaming, which shares the columns it does not
//! change. Steps that need their whole input (sort, top-k, head, concat)
//! run over the collected rows, as without streaming, and so does an outer
//! join that sorts its rows; a join's right input is collected too.
//!
//! A join's right input runs first, in parallel with the chain's source
//! and the other joins' right inputs (a scan source reads its first
//! chunks meanwhile); the join then builds a table of the right rows once,
//! and each slice of the left input looks its keys up in it. Its rows come
//! in the eager join's order: the left rows in order, each with its
//! matching right rows in theirs, then, for an outer join (with
//! `sort_outer` off), the right rows no slice matched, in their order,
//! through the steps after the join.
//! The eager join builds its table on the left input instead when the
//! right one has more than twice as many rows; its result is the same,
//! as it puts the pairs back in the order above. Building on the smaller
//! side is cheaper, so the rows that reach a join are held back until
//! they are at least half as many as the right input's (the join then
//! builds on the right, and they go on), or until the source ends: they
//! are then the join's whole left input, which it joins as without
//! streaming, and the steps after it stream over the result. Holding
//! rows back changes no row, only where a group-by after the join starts
//! its slices, which matters for float sums, as said below.
//!
//! Streaming changes no error (but for the two exceptions below), and no result but the float sums and means
//! of group-bys. Each streamed step computes a row from that row alone
//! (and a join's table) and the slices are stacked in their order, so a
//! chain's rows are the same bit for bit. A streamed group-by gives the
//! same groups in the same order, with the same keys, names and dtypes,
//! and the same counts, integer sums, minima and maxima. But it adds the
//! floats of each slice in row order, then the slices' sums in slice
//! order, where the eager group-by adds a group's values in row order: a
//! float sum or mean (and what is computed from it) may be rounded
//! differently from the eager chain's. Usually that changes only the last
//! digits, but it can change much more when values cancel or overflow: a
//! group `[1e16, 1.0, 1.0, -1e16]` cut after its first row sums to `0.0`
//! eagerly and `2.0` streamed, and `[1e308, 1e308, -1e308]` cut after its
//! first row gives `inf` eagerly and `1e308` streamed. The mean of an
//! `Int64` column with values above 2^53 is accumulated in `f64` per
//! slice, so it can differ too. The result depends on where the slices
//! begin, so on the rows the group-by's input has: a rewrite that changes
//! them (a filter moved below a join, sort or concat under the group-by)
//! can change it too, and so does a join, whose slices are the rows each
//! slice of its left input joined (and its unmatched right rows, after
//! them), or the slices of its result when it joined its whole left
//! input. It never depends on the number of threads, on `rayon`, or on
//! the order in which slices finish.
//!
//! When a slice fails, or when the sum of an integer column over a slice
//! leaves `i64` (or `u64`), the chain runs again over its whole input
//! without streaming, so the error is the eager chain's (an overflow at
//! the same row index, the first failing expression of a `select`, a
//! group's sum that does not fit) and a group whose sum fits is summed.
//! A query with a join that fails streamed runs again whole without
//! streaming, as its right inputs ran before the steps under its left
//! input: so its error too is the eager chain's.
//!
//! One exception: a `Utf8` column of a Parquet file holding more than
//! 2 GiB of text cannot be read whole (its `i32` offsets overflow), so
//! without streaming the scan fails with an Arrow error; streamed, it is
//! decoded a chunk of row groups at a time, and the query succeeds when
//! each chunk and the rows the chain keeps fit (under 2 GiB of text).
//! When they do not, the chain runs again without streaming and fails
//! with that same error.
//!
//! A second one: a streamed join can succeed where the eager join fails
//! with Arrow's `OffsetOverflowError`. The eager join takes every `Utf8`
//! or `Binary` column over its whole output, and Arrow's take fails past
//! 2 GiB of text; the streamed join takes the rows of each slice
//! separately. This happens when the join feeds a group-by (nothing
//! collects its rows), a head that stops early or a streamed top-k (they
//! keep only the first or top rows), or when a filter after the join keeps
//! under 2 GiB. A streamed sort collects all its rows, so it falls back to
//! eager and gets the eager error.
//! With no filter, in a chain that ends in collect, the collect buffer
//! fails and the chain runs again without streaming, so the error is the
//! eager one.
//!
//! And as a column the query does not need is not read (see
//! [Optimization](#optimization)), a page of a needed column that holds
//! only rows such a filter drops may not be decoded, so a corrupt page
//! there may not make the query fail. That holds only when the chunk is
//! read filter-first (the first two chunks never are; a later one is only
//! after an earlier chunk's filter dropped more than half its rows in
//! runs of at least one morsel), the page belongs to a column the filter
//! does not read, and the page header is intact.
//!
//! [`OptimizeOptions::streaming`] turns streaming off.
//!
//! # Errors
//!
//! Building a plan never fails. [`LazyFrame::schema`] and
//! [`LazyFrame::collect`] report the eager chain's errors, with the same
//! variants and messages. `collect` first checks the whole plan (unknown
//! columns, type errors, duplicate names) on zero-row copies of its
//! sources, so such a mistake in the last step of a long query fails
//! before any data is processed. Only errors that depend on the values
//! (integer overflow, division by zero) can occur while it runs, at the
//! step where the eager chain would raise them.
//!
//! So plan errors are reported before value errors: when a plan has both,
//! say an overflow in an early step and an unknown column in a later one,
//! `collect` reports the unknown column, where the eager chain would stop
//! at the overflow. A plan with only one kind of error fails exactly as
//! the eager chain does.
//!
//! # Plans and sharing
//!
//! A `LazyFrame` is an `Arc` to an immutable plan: cloning it, or building
//! a new step on it, is O(1), and it is `Send + Sync`. A frame given to
//! [`DataFrame::lazy`] is held by sharing its arrays, not copying them. A
//! plan can be collected any number of times.

mod execute;
mod explain;
mod optimize;
mod plan;
mod sink;
mod stream;
mod strings;

#[cfg(test)]
mod tests;

use crate::dataframe::join::JoinType;
use crate::{
    AggExpr, AggOptions, CountMode, DataFrame, Expr, GroupByOptions, JoinOptions,
    RusticFramesError, SelectItem, SortOptions,
};
use arrow::datatypes::SchemaRef;
pub use optimize::OptimizeOptions;
use plan::LogicalPlan;
use std::sync::Arc;

/// A query plan over [`DataFrame`]s, run by [`LazyFrame::collect`].
///
/// See the [module documentation](self) for how lazy results relate to the
/// eager API.
///
/// # Examples
///
/// ```
/// use rusticframes::{DataFrame, LazyFrame, Series, col, lit};
///
/// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
/// let lf: LazyFrame = df.clone().into();
/// let big = lf.filter(col("x").gt(lit(2))).collect().unwrap();
/// assert_eq!(big.shape(), (2, 1));
/// ```
#[derive(Clone, Debug)]
#[must_use = "a lazy plan does nothing until collect()"]
pub struct LazyFrame {
    plan: Arc<LogicalPlan>,
}

impl DataFrame {
    /// A lazy query starting from this frame. The frame's arrays are
    /// shared, not copied.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 2])]).unwrap();
    /// assert_eq!(df.lazy().collect().unwrap(), df);
    /// ```
    pub fn lazy(&self) -> LazyFrame {
        LazyFrame::from(self.clone())
    }
}

/// A lazy query over the Parquet file at `path`, as [`read_parquet`]
/// would read it when the query is collected.
///
/// The file's footer is read now, so the plan can be checked against its
/// schema without reading data; the rows are read by each
/// [`collect`](LazyFrame::collect), which decodes only the columns the
/// query needs (see [`explain_optimized`](LazyFrame::explain_optimized)).
///
/// # Errors
///
/// [`read_parquet`]'s errors for a file that cannot be opened, is empty or
/// is not Parquet. [`collect`](LazyFrame::collect) gives
/// [`RusticFramesError::SchemaMismatch`] if the file's schema has changed
/// since.
///
/// # Examples
///
/// ```
/// use rusticframes::{DataFrame, Series, col, lit, read_parquet, scan_parquet, write_parquet};
///
/// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
/// let path = std::env::temp_dir().join(format!("scan_doc_{}.parquet", std::process::id()));
/// let path = path.to_str().unwrap();
/// write_parquet(&df, path).unwrap();
///
/// let lf = scan_parquet(path).unwrap().filter(col("x").gt(lit(2)));
/// assert_eq!(lf.explain(), format!("FILTER x > 2\n  SCAN PARQUET \"{path}\"\n"));
/// let eager = read_parquet(path).unwrap().filter(col("x").gt(lit(2))).unwrap();
/// assert_eq!(lf.collect().unwrap(), eager);
///
/// // Only the columns the query needs are read, in file order.
/// let wide = DataFrame::new(vec![
///     Series::from("x", vec![1i32, 5, 3]),
///     Series::from("y", vec!["a", "b", "c"]),
///     Series::from("z", vec![0.5, 1.5, 2.5]),
/// ])
/// .unwrap();
/// write_parquet(&wide, path).unwrap();
/// let lf = scan_parquet(path).unwrap().filter(col("x").gt(lit(2))).select([col("z")]);
/// assert_eq!(
///     lf.explain_optimized().unwrap(),
///     format!("SELECT [z]\n  FILTER x > 2\n    SCAN PARQUET \"{path}\" [x, z]\n")
/// );
/// let eager = read_parquet(path).unwrap().filter(col("x").gt(lit(2))).unwrap();
/// assert_eq!(lf.collect().unwrap(), eager.select([col("z")]).unwrap());
/// std::fs::remove_file(path).unwrap();
/// ```
///
/// [`read_parquet`]: crate::read_parquet
pub fn scan_parquet(path: &str) -> Result<LazyFrame, RusticFramesError> {
    let schema = crate::io::parquet::parquet_schema(path)?;
    Ok(LazyFrame::new(LogicalPlan::ParquetScan {
        path: Arc::from(path),
        schema,
        projection: None,
    }))
}

impl From<DataFrame> for LazyFrame {
    fn from(df: DataFrame) -> LazyFrame {
        LazyFrame::new(LogicalPlan::DataFrameScan { df })
    }
}

impl LazyFrame {
    fn new(plan: LogicalPlan) -> LazyFrame {
        LazyFrame {
            plan: Arc::new(plan),
        }
    }

    /// Keeps the rows for which `predicate` is true, as
    /// [`DataFrame::filter`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
    /// let lf = df.lazy().filter(col("x").gt(lit(2)));
    /// assert_eq!(lf.collect().unwrap(), df.filter(col("x").gt(lit(2))).unwrap());
    /// ```
    pub fn filter(&self, predicate: Expr) -> LazyFrame {
        LazyFrame::new(LogicalPlan::Filter {
            input: Arc::clone(&self.plan),
            predicate,
        })
    }

    /// A frame of exactly the evaluated expressions, in order, as
    /// [`DataFrame::select`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("price", vec![100.0, 200.0]),
    ///     Series::from("disc", vec![0.1, 0.25]),
    /// ])
    /// .unwrap();
    /// let revenue = (col("price") * (lit(1.0) - col("disc"))).alias("revenue");
    /// let lf = df.lazy().select([revenue.clone()]);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "SELECT [price * (1.0 - disc) AS revenue]\n  DATAFRAME [price, disc] (2 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.select([revenue]).unwrap());
    /// ```
    pub fn select<I>(&self, exprs: I) -> LazyFrame
    where
        I: IntoIterator,
        I::Item: SelectItem,
    {
        LazyFrame::new(LogicalPlan::Select {
            input: Arc::clone(&self.plan),
            exprs: exprs.into_iter().map(SelectItem::into_expr).collect(),
        })
    }

    /// Adds or replaces columns with the evaluated expressions, as
    /// [`DataFrame::with_columns`]: every expression sees the input's
    /// columns, and a result named like an existing column replaces it in
    /// place.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("a", vec![1i32, 2])]).unwrap();
    /// let exprs = [(col("a") * lit(2)).alias("a"), (col("a") + lit(1)).alias("c")];
    /// let lf = df.lazy().with_columns(exprs.clone());
    /// assert_eq!(
    ///     lf.explain(),
    ///     "WITH_COLUMNS [a * 2 AS a, a + 1 AS c]\n  DATAFRAME [a] (2 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.with_columns(exprs).unwrap());
    /// ```
    pub fn with_columns<I: IntoIterator<Item = Expr>>(&self, exprs: I) -> LazyFrame {
        LazyFrame::new(LogicalPlan::WithColumns {
            input: Arc::clone(&self.plan),
            exprs: exprs.into_iter().collect(),
        })
    }

    /// Groups the rows by the values of `column`, as
    /// [`DataFrame::group_by`]; aggregate with the [`LazyGroupBy`] methods.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("cat", vec!["a", "b", "a"]),
    ///     Series::from("val", vec![1i32, 2, 3]),
    /// ])
    /// .unwrap();
    /// let lf = df.lazy().group_by("cat").sum("val");
    /// assert_eq!(lf.explain(), "AGGREGATE BY [cat] [sum(val)]\n  DATAFRAME [cat, val] (3 rows)\n");
    /// assert_eq!(lf.collect().unwrap(), df.group_by("cat").unwrap().sum("val").unwrap());
    /// ```
    pub fn group_by(&self, column: &str) -> LazyGroupBy {
        self.group_by_columns(&[column])
    }

    /// Groups the rows by the distinct combinations of `columns`, as
    /// [`DataFrame::group_by_columns`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggExpr, DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 2, 1, 1]),
    ///     Series::from("b", vec!["x", "x", "y", "x"]),
    ///     Series::from("v", vec![1i32, 2, 3, 4]),
    /// ])
    /// .unwrap();
    /// let aggs = [AggExpr::sum("v").alias("total"), AggExpr::size()];
    /// let lf = df.lazy().group_by_columns(&["a", "b"]).agg(&aggs);
    /// let eager = df.group_by_columns(&["a", "b"]).unwrap().agg(&aggs).unwrap();
    /// assert_eq!(lf.collect().unwrap(), eager);
    /// ```
    pub fn group_by_columns(&self, columns: &[&str]) -> LazyGroupBy {
        self.group_by_with(columns, GroupByOptions::default())
    }

    /// Groups the rows by `columns` with [`GroupByOptions`], as
    /// [`DataFrame::group_by_with`]. Options other than the default show in
    /// [`explain`](LazyFrame::explain).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, GroupByOptions, Series};
    ///
    /// let df = DataFrame::new(vec![Series::from("k", vec![Some(1i32), None, Some(1)])]).unwrap();
    /// let keep = GroupByOptions::new().dropna(false);
    /// let lf = df.lazy().group_by_with(&["k"], keep).size();
    /// assert_eq!(
    ///     lf.explain(),
    ///     "AGGREGATE BY [k] [size()] (dropna=false)\n  DATAFRAME [k] (3 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap().shape(), (2, 2));
    /// ```
    pub fn group_by_with(&self, columns: &[&str], options: GroupByOptions) -> LazyGroupBy {
        LazyGroupBy {
            input: self.clone(),
            keys: names(columns),
            options,
        }
    }

    /// Sorts by one column, as [`DataFrame::sort_by`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![Series::from("v", vec![3i32, 1, 2])]).unwrap();
    /// let lf = df.lazy().sort_by("v", false);
    /// assert_eq!(lf.explain(), "SORT BY [v DESC]\n  DATAFRAME [v] (3 rows)\n");
    /// assert_eq!(lf.collect().unwrap(), df.sort_by("v", false).unwrap());
    /// ```
    pub fn sort_by(&self, column: &str, ascending: bool) -> LazyFrame {
        self.sort_by_columns(&[(column, ascending)])
    }

    /// Sorts by one column, smallest first, as [`DataFrame::sort_by_asc`].
    pub fn sort_by_asc(&self, column: &str) -> LazyFrame {
        self.sort_by(column, true)
    }

    /// Sorts by one column, largest first, as [`DataFrame::sort_by_desc`].
    pub fn sort_by_desc(&self, column: &str) -> LazyFrame {
        self.sort_by(column, false)
    }

    /// Sorts by several columns, each `(name, ascending)`, as
    /// [`DataFrame::sort_by_columns`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 2, 1]),
    ///     Series::from("b", vec!["x", "y", "z"]),
    /// ])
    /// .unwrap();
    /// let by = [("a", true), ("b", false)];
    /// let lf = df.lazy().sort_by_columns(&by);
    /// assert_eq!(lf.explain(), "SORT BY [a ASC, b DESC]\n  DATAFRAME [a, b] (3 rows)\n");
    /// assert_eq!(lf.collect().unwrap(), df.sort_by_columns(&by).unwrap());
    /// ```
    pub fn sort_by_columns(&self, by: &[(&str, bool)]) -> LazyFrame {
        self.sort_by_columns_with(by, SortOptions::default())
    }

    /// Sorts by several columns with [`SortOptions`], as
    /// [`DataFrame::sort_by_columns_with`]. Options other than the default
    /// show in [`explain`](LazyFrame::explain).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, SortOptions};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![Some(2.0), None, Some(f64::NAN)])]).unwrap();
    /// let arrow = SortOptions::new().nulls_last(false).nan_is_null(false);
    /// let lf = df.lazy().sort_by_columns_with(&[("x", true)], arrow);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "SORT BY [x ASC] (nulls_last=false, nan_is_null=false)\n  DATAFRAME [x] (3 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.sort_by_columns_with(&[("x", true)], arrow).unwrap());
    /// ```
    pub fn sort_by_columns_with(&self, by: &[(&str, bool)], options: SortOptions) -> LazyFrame {
        LazyFrame::new(LogicalPlan::Sort {
            input: Arc::clone(&self.plan),
            by: owned_pairs(by),
            options,
        })
    }

    /// The first `k` rows of the sort by `by`, as [`DataFrame::top_k`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("rev", vec![5.0, 9.0, 1.0, 7.0]),
    ///     Series::from("day", vec![3i32, 1, 2, 4]),
    /// ])
    /// .unwrap();
    /// let by = [("rev", false), ("day", true)];
    /// let lf = df.lazy().top_k(&by, 2);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "TOP_K 2 BY [rev DESC, day ASC]\n  DATAFRAME [rev, day] (4 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.top_k(&by, 2).unwrap());
    /// ```
    pub fn top_k(&self, by: &[(&str, bool)], k: usize) -> LazyFrame {
        self.top_k_with(by, k, SortOptions::default())
    }

    /// The first `k` rows of the sort by `by` with [`SortOptions`], as
    /// [`DataFrame::top_k_with`]. Options other than the default show in
    /// [`explain`](LazyFrame::explain).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, SortOptions};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![Some(2.0), None, Some(f64::NAN)])]).unwrap();
    /// let nan_first = SortOptions::new().nan_is_null(false);
    /// let lf = df.lazy().top_k_with(&[("x", false)], 1, nan_first);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "TOP_K 1 BY [x DESC] (nan_is_null=false)\n  DATAFRAME [x] (3 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.top_k_with(&[("x", false)], 1, nan_first).unwrap());
    /// ```
    pub fn top_k_with(&self, by: &[(&str, bool)], k: usize, options: SortOptions) -> LazyFrame {
        LazyFrame::new(LogicalPlan::TopK {
            input: Arc::clone(&self.plan),
            by: owned_pairs(by),
            k,
            options,
        })
    }

    /// The first `n` rows (all of them when `n` is at least the row count),
    /// as [`DataFrame::head`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![Series::from("v", vec![3i32, 1, 2])]).unwrap();
    /// let lf = df.lazy().sort_by_asc("v").head(2);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "HEAD 2\n  SORT BY [v ASC]\n    DATAFRAME [v] (3 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.sort_by_asc("v").unwrap().head(2));
    /// ```
    pub fn head(&self, n: usize) -> LazyFrame {
        LazyFrame::new(LogicalPlan::Head {
            input: Arc::clone(&self.plan),
            n,
        })
    }

    /// Inner join on one key column per side, as [`DataFrame::join_inner`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let orders = DataFrame::new(vec![
    ///     Series::from("o_key", vec![1i32, 2, 3]),
    ///     Series::from("o_cust", vec![10i32, 20, 10]),
    /// ])
    /// .unwrap();
    /// let customers = DataFrame::new(vec![
    ///     Series::from("c_key", vec![10i32, 20]),
    ///     Series::from("c_name", vec!["ann", "bob"]),
    /// ])
    /// .unwrap();
    /// let lf = orders.lazy().join_inner(&customers.lazy(), "o_cust", "c_key");
    /// assert_eq!(
    ///     lf.explain(),
    ///     "JOIN INNER ON [o_cust = c_key]\n  \
    ///      DATAFRAME [o_key, o_cust] (3 rows)\n  \
    ///      DATAFRAME [c_key, c_name] (2 rows)\n"
    /// );
    /// let eager = orders.join_inner(&customers, "o_cust", "c_key").unwrap();
    /// assert_eq!(lf.collect().unwrap(), eager);
    /// ```
    pub fn join_inner(&self, other: &LazyFrame, left_on: &str, right_on: &str) -> LazyFrame {
        self.join_inner_on(other, &[left_on], &[right_on])
    }

    /// Left join on one key column per side, as [`DataFrame::join_left`].
    pub fn join_left(&self, other: &LazyFrame, left_on: &str, right_on: &str) -> LazyFrame {
        self.join_left_on(other, &[left_on], &[right_on])
    }

    /// Outer join on one key column per side, as [`DataFrame::join_outer`],
    /// its rows sorted by key.
    pub fn join_outer(&self, other: &LazyFrame, left_on: &str, right_on: &str) -> LazyFrame {
        self.join_outer_on(other, &[left_on], &[right_on])
    }

    /// Inner join on several key columns, `left_on[i]` matched with
    /// `right_on[i]`, as [`DataFrame::join_inner_on`].
    pub fn join_inner_on(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
    ) -> LazyFrame {
        self.join_inner_with(other, left_on, right_on, JoinOptions::default())
    }

    /// Left join on several key columns, as [`DataFrame::join_left_on`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let left = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32, 1, 2]),
    ///     Series::from("b", vec!["x", "y", "x"]),
    /// ])
    /// .unwrap();
    /// let right = DataFrame::new(vec![
    ///     Series::from("a", vec![1i32]),
    ///     Series::from("b", vec!["y"]),
    ///     Series::from("v", vec![9.5]),
    /// ])
    /// .unwrap();
    /// let lf = left.lazy().join_left_on(&right.lazy(), &["a", "b"], &["a", "b"]);
    /// assert!(lf.explain().starts_with("JOIN LEFT ON [a = a, b = b]\n"));
    /// let eager = left.join_left_on(&right, &["a", "b"], &["a", "b"]).unwrap();
    /// assert_eq!(lf.collect().unwrap(), eager);
    /// ```
    pub fn join_left_on(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
    ) -> LazyFrame {
        self.join_left_with(other, left_on, right_on, JoinOptions::default())
    }

    /// Outer join on several key columns, as [`DataFrame::join_outer_on`].
    pub fn join_outer_on(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
    ) -> LazyFrame {
        self.join_outer_with(other, left_on, right_on, JoinOptions::default())
    }

    /// Inner join on several key columns with [`JoinOptions`], as
    /// [`DataFrame::join_inner_with`]. Options other than the default show
    /// in [`explain`](LazyFrame::explain).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, JoinOptions, Series};
    ///
    /// let left = DataFrame::new(vec![Series::from("k", vec![Some(1i32), None])]).unwrap();
    /// let right = DataFrame::new(vec![Series::from("k", vec![Some(1i32), None])]).unwrap();
    /// let strict = JoinOptions::new().nulls_equal(false);
    /// let lf = left.lazy().join_inner_with(&right.lazy(), &["k"], &["k"], strict);
    /// assert!(lf.explain().starts_with("JOIN INNER ON [k = k] (nulls_equal=false)\n"));
    /// // The null keys do not match each other.
    /// assert_eq!(lf.collect().unwrap().shape(), (1, 1));
    /// ```
    pub fn join_inner_with(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
        options: JoinOptions,
    ) -> LazyFrame {
        self.join(other, left_on, right_on, JoinType::Inner, options)
    }

    /// Left join on several key columns with [`JoinOptions`], as
    /// [`DataFrame::join_left_with`].
    pub fn join_left_with(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
        options: JoinOptions,
    ) -> LazyFrame {
        self.join(other, left_on, right_on, JoinType::Left, options)
    }

    /// Outer join on several key columns with [`JoinOptions`], as
    /// [`DataFrame::join_outer_with`]. It streams only with
    /// [`JoinOptions::sort_outer`] off.
    pub fn join_outer_with(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
        options: JoinOptions,
    ) -> LazyFrame {
        self.join(other, left_on, right_on, JoinType::Outer, options)
    }

    fn join(
        &self,
        other: &LazyFrame,
        left_on: &[&str],
        right_on: &[&str],
        how: JoinType,
        options: JoinOptions,
    ) -> LazyFrame {
        LazyFrame::new(LogicalPlan::Join {
            left: Arc::clone(&self.plan),
            right: Arc::clone(&other.plan),
            left_on: names(left_on),
            right_on: names(right_on),
            how,
            options,
        })
    }

    /// The rows of `frames` stacked in order, as [`DataFrame::concat`]:
    /// every frame needs the same column names and dtypes, and the result
    /// keeps the first frame's column order. No frames give the empty
    /// frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, LazyFrame, Series};
    ///
    /// let a = DataFrame::new(vec![Series::from("x", vec![1i32, 2])]).unwrap();
    /// let b = DataFrame::new(vec![Series::from("x", vec![3i32])]).unwrap();
    /// let lf = LazyFrame::concat(&[a.lazy(), b.lazy().head(1)]);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "CONCAT\n  DATAFRAME [x] (2 rows)\n  HEAD 1\n    DATAFRAME [x] (1 row)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), DataFrame::concat(&[a, b]).unwrap());
    /// ```
    pub fn concat(frames: &[LazyFrame]) -> LazyFrame {
        LazyFrame::new(LogicalPlan::Concat {
            inputs: frames.iter().map(|f| Arc::clone(&f.plan)).collect(),
        })
    }

    /// The names and dtypes of the result, in order, without running the
    /// query on any data. Nullability is not tracked: every field is
    /// nullable.
    ///
    /// # Errors
    ///
    /// The error [`LazyFrame::collect`] would give for a mistake in the
    /// plan (unknown column, type error, duplicate name).
    ///
    /// # Examples
    ///
    /// ```
    /// use arrow::datatypes::DataType;
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5])]).unwrap();
    /// let schema = df.lazy().filter(col("x").gt(lit(2))).schema().unwrap();
    /// assert_eq!(schema.field(0).name(), "x");
    /// assert_eq!(schema.field(0).data_type(), &DataType::Int32);
    /// assert!(df.lazy().filter(col("y").gt(lit(2))).schema().is_err());
    /// ```
    pub fn schema(&self) -> Result<SchemaRef, RusticFramesError> {
        execute::schema(&self.plan)
    }

    /// Runs the query: the eager chain's result, bit for bit, but for the
    /// float sums and means of a group-by that streams, which are rounded
    /// differently (see [Streaming](self#streaming)).
    ///
    /// The plan is optimized first, with every rewrite on (see
    /// [Optimization](self#optimization)); the rewrites change neither the
    /// result nor the errors, with one accepted exception: a corrupt chunk
    /// in a Parquet column the query does not need is not read, so it no
    /// longer makes the query fail. [`collect_with`](LazyFrame::collect_with)
    /// chooses the rewrites, and `collect_with(OptimizeOptions::none())`
    /// runs the plan as built.
    ///
    /// # Errors
    ///
    /// The eager chain's errors. Mistakes in the plan are found before any
    /// data is processed, so when a plan has both a plan error (unknown
    /// column, type error) and a value error (overflow, division by zero),
    /// the plan error is reported even if the eager chain would have
    /// stopped at the value error first (see the
    /// [module documentation](self#errors)).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, RusticFramesError, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
    /// let out = df.lazy().filter(col("x").gt(lit(2))).collect().unwrap();
    /// assert_eq!(out.shape(), (2, 1));
    /// let typo = df.lazy().filter(col("z").gt(lit(2))).collect();
    /// assert!(matches!(typo, Err(RusticFramesError::ColumnNotFound(_))));
    /// ```
    pub fn collect(&self) -> Result<DataFrame, RusticFramesError> {
        self.collect_with(OptimizeOptions::default())
    }

    /// The plan as text, one node per line with its inputs indented
    /// below it, as built. Reads no data.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
    /// let lf = df.lazy().filter(col("x").gt(lit(2)));
    /// assert_eq!(lf.explain(), "FILTER x > 2\n  DATAFRAME [x] (3 rows)\n");
    /// ```
    pub fn explain(&self) -> String {
        explain::explain(&self.plan)
    }

    /// Runs the query with only the rewrites `options` turns on. The
    /// result and the errors are [`collect`](LazyFrame::collect)'s for
    /// every `options`; [`OptimizeOptions::none`] runs the plan as built.
    ///
    /// # Errors
    ///
    /// [`collect`](LazyFrame::collect)'s.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, OptimizeOptions, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
    /// let lf = df.lazy().filter(col("x").gt(lit(2)));
    /// let as_built = lf.collect_with(OptimizeOptions::none()).unwrap();
    /// assert_eq!(as_built, lf.collect().unwrap());
    /// ```
    pub fn collect_with(&self, options: OptimizeOptions) -> Result<DataFrame, RusticFramesError> {
        execute::collect(&self.plan, options)
    }

    /// The plan [`collect`](LazyFrame::collect) runs, after the default
    /// rewrites, in [`explain`](LazyFrame::explain)'s format. Reads no data.
    ///
    /// # Errors
    ///
    /// [`schema`](LazyFrame::schema)'s, for a plan with a mistake in it.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series, col, lit};
    ///
    /// let df = DataFrame::new(vec![Series::from("x", vec![1i32, 5, 3])]).unwrap();
    /// let lf = df.lazy().filter(col("x").gt(lit(2)));
    /// // Nothing to improve here: the plan runs as built.
    /// assert_eq!(lf.explain_optimized().unwrap(), lf.explain());
    /// assert!(df.lazy().filter(col("y")).explain_optimized().is_err());
    /// ```
    pub fn explain_optimized(&self) -> Result<String, RusticFramesError> {
        self.explain_optimized_with(OptimizeOptions::default())
    }

    /// The plan [`collect_with`](LazyFrame::collect_with) runs with
    /// `options`, in [`explain`](LazyFrame::explain)'s format.
    ///
    /// # Errors
    ///
    /// [`schema`](LazyFrame::schema)'s, for a plan with a mistake in it.
    pub fn explain_optimized_with(
        &self,
        options: OptimizeOptions,
    ) -> Result<String, RusticFramesError> {
        execute::schema(&self.plan)?;
        Ok(explain::explain(&optimize::optimize(&self.plan, options)))
    }
}

// Column names as a plan node stores them.
fn names(columns: &[&str]) -> Vec<Arc<str>> {
    columns.iter().map(|&c| Arc::from(c)).collect()
}

// `(column, ascending)` pairs as a plan node stores them.
fn owned_pairs(by: &[(&str, bool)]) -> Vec<(Arc<str>, bool)> {
    by.iter()
        .map(|&(name, asc)| (Arc::from(name), asc))
        .collect()
}

/// The groups of a [`LazyFrame`], from [`LazyFrame::group_by`] and its
/// siblings; each method gives the lazy result of the
/// [`GroupedDataFrame`](crate::dataframe::groupby::GroupedDataFrame) method of
/// the same name.
///
/// The keys are checked when the query runs, like every other step: an
/// empty or repeated key list or an unknown column fails at
/// [`LazyFrame::schema`] or [`LazyFrame::collect`] with the eager error.
#[derive(Clone, Debug)]
#[must_use = "a lazy group-by does nothing until aggregated and collected"]
pub struct LazyGroupBy {
    input: LazyFrame,
    keys: Vec<Arc<str>>,
    options: GroupByOptions,
}

impl LazyGroupBy {
    /// The key columns, then one column per aggregate in order, as
    /// [`GroupedDataFrame::agg`](crate::dataframe::groupby::GroupedDataFrame::agg).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{AggExpr, DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("k", vec!["a", "b", "a"]),
    ///     Series::from("q", vec![1.0, 2.0, 4.0]),
    /// ])
    /// .unwrap();
    /// let aggs = [AggExpr::mean("q").alias("avg_q"), AggExpr::size()];
    /// let lf = df.lazy().group_by("k").agg(&aggs);
    /// assert_eq!(
    ///     lf.explain(),
    ///     "AGGREGATE BY [k] [mean(q) AS avg_q, size()]\n  DATAFRAME [k, q] (3 rows)\n"
    /// );
    /// assert_eq!(lf.collect().unwrap(), df.group_by("k").unwrap().agg(&aggs).unwrap());
    /// ```
    pub fn agg(&self, aggs: &[AggExpr]) -> LazyFrame {
        LazyFrame::new(LogicalPlan::Aggregate {
            input: Arc::clone(&self.input.plan),
            keys: self.keys.clone(),
            options: self.options,
            aggs: aggs.to_vec(),
        })
    }

    /// The non-missing values of `column` per group, as
    /// [`GroupedDataFrame::count`](crate::dataframe::groupby::GroupedDataFrame::count).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{DataFrame, Series};
    ///
    /// let df = DataFrame::new(vec![
    ///     Series::from("k", vec!["a", "b", "a"]),
    ///     Series::from("q", vec![Some(1.0), Some(2.0), None]),
    /// ])
    /// .unwrap();
    /// let lf = df.lazy().group_by("k").count("q");
    /// assert_eq!(lf.explain(), "AGGREGATE BY [k] [count(q)]\n  DATAFRAME [k, q] (3 rows)\n");
    /// assert_eq!(lf.collect().unwrap().row(0).unwrap(), ["a", "1"]);
    /// ```
    pub fn count(&self, column: &str) -> LazyFrame {
        self.agg(&[AggExpr::count(column)])
    }

    /// The values of `column` per group that `mode` counts, as
    /// [`GroupedDataFrame::count_with`](crate::dataframe::groupby::GroupedDataFrame::count_with).
    pub fn count_with(&self, column: &str, mode: CountMode) -> LazyFrame {
        self.agg(&[AggExpr::count_with(column, mode)])
    }

    /// The values of `column` per group that `mode` counts, with
    /// [`AggOptions`], as
    /// [`GroupedDataFrame::count_with_options`](crate::dataframe::groupby::GroupedDataFrame::count_with_options).
    pub fn count_with_options(
        &self,
        column: &str,
        mode: CountMode,
        options: AggOptions,
    ) -> LazyFrame {
        self.agg(&[AggExpr::count_with_options(column, mode, options)])
    }

    /// Rows per group, as
    /// [`GroupedDataFrame::size`](crate::dataframe::groupby::GroupedDataFrame::size).
    pub fn size(&self) -> LazyFrame {
        self.agg(&[AggExpr::size()])
    }

    /// The sum of `column` per group, as
    /// [`GroupedDataFrame::sum`](crate::dataframe::groupby::GroupedDataFrame::sum).
    pub fn sum(&self, column: &str) -> LazyFrame {
        self.agg(&[AggExpr::sum(column)])
    }

    /// The sum of `column` per group with [`AggOptions`], as
    /// [`GroupedDataFrame::sum_with`](crate::dataframe::groupby::GroupedDataFrame::sum_with).
    pub fn sum_with(&self, column: &str, options: AggOptions) -> LazyFrame {
        self.agg(&[AggExpr::sum_with(column, options)])
    }

    /// The mean of `column` per group, as
    /// [`GroupedDataFrame::mean`](crate::dataframe::groupby::GroupedDataFrame::mean).
    pub fn mean(&self, column: &str) -> LazyFrame {
        self.agg(&[AggExpr::mean(column)])
    }

    /// The mean of `column` per group with [`AggOptions`], as
    /// [`GroupedDataFrame::mean_with`](crate::dataframe::groupby::GroupedDataFrame::mean_with).
    pub fn mean_with(&self, column: &str, options: AggOptions) -> LazyFrame {
        self.agg(&[AggExpr::mean_with(column, options)])
    }

    /// The minimum of `column` per group, as
    /// [`GroupedDataFrame::min`](crate::dataframe::groupby::GroupedDataFrame::min).
    pub fn min(&self, column: &str) -> LazyFrame {
        self.agg(&[AggExpr::min(column)])
    }

    /// The maximum of `column` per group, as
    /// [`GroupedDataFrame::max`](crate::dataframe::groupby::GroupedDataFrame::max).
    pub fn max(&self, column: &str) -> LazyFrame {
        self.agg(&[AggExpr::max(column)])
    }

    /// The minimum of `column` per group with [`AggOptions`], as
    /// [`GroupedDataFrame::min_with`](crate::dataframe::groupby::GroupedDataFrame::min_with).
    pub fn min_with(&self, column: &str, options: AggOptions) -> LazyFrame {
        self.agg(&[AggExpr::min_with(column, options)])
    }

    /// The maximum of `column` per group with [`AggOptions`], as
    /// [`GroupedDataFrame::max_with`](crate::dataframe::groupby::GroupedDataFrame::max_with).
    pub fn max_with(&self, column: &str, options: AggOptions) -> LazyFrame {
        self.agg(&[AggExpr::max_with(column, options)])
    }
}
