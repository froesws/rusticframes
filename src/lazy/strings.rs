//! Strings kept as dictionaries inside a streamed pipeline.
//!
//! A Parquet scan can give a string column as Arrow dictionaries, its
//! distinct values once and an integer per row, instead of a copy of the
//! text of every row (see `ScanChunks::encode_strings`). While a morsel is
//! in its pipeline, such a column (an *encoded* one) stays so:
//!
//! - a filter runs each part of its predicate that reads only that column
//!   over the distinct values, by the eager code, and looks each row's
//!   answer up ([`Strings::filter`]);
//! - a group-by of it groups by the rank of each row's value among the
//!   distinct ones, whose order is the strings' order ([`Strings::partial`]);
//! - a step that keeps the column, or a join that takes its rows, moves
//!   integers.
//!
//! Anything else gets the column decoded first ([`Strings::step`],
//! [`Strings::probe`]), and so does whatever leaves the pipeline
//! ([`Strings::decode`]): no eager operation on a whole input, no right
//! side of a join and no result sees an encoded column, so names, dtypes,
//! values and errors are those of the plain strings. An error here only
//! makes the pipeline run again eagerly, over plain strings.
//!
//! Encoded columns are told by their dtype, in a pipeline whose scan
//! encoded some ([`Strings`]). A plan whose sources have columns of that
//! dtype of their own must not encode any ([`can_encode`]): those are the
//! user's, and stay as they are.

use super::execute::apply;
use super::optimize::analysis::column_refs;
use super::plan::LogicalPlan;
use crate::dataframe::groupby::{Partial, partial as aggregate};
use crate::dataframe::join::build::JoinBuild;
use crate::expr::BinaryOp;
use crate::{AggExpr, DataFrame, Expr, GroupByOptions, RusticFramesError, Series};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, DictionaryArray, UInt32Array};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Int32Type};
use std::sync::Arc;

/// The dtype of an encoded column.
pub(crate) fn encoded_type() -> DataType {
    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
}

/// Whether the scans of `plan` may encode strings: none of its sources has
/// a column of the encoded dtype (no step makes one).
pub(super) fn can_encode(plan: &LogicalPlan) -> bool {
    let encoded = encoded_type();
    // Iterative, so a deep plan cannot overflow the stack.
    let mut todo = vec![plan];
    while let Some(node) = todo.pop() {
        let own = match node {
            LogicalPlan::DataFrameScan { df } => df.columns().iter().any(|s| s.dtype() == &encoded),
            LogicalPlan::ParquetScan { schema, .. } => {
                schema.fields().iter().any(|f| f.data_type() == &encoded)
            }
            _ => false,
        };
        if own {
            return false;
        }
        todo.extend(node.inputs().into_iter().map(|i| &**i));
    }
    true
}

/// Whether a pipeline's morsels may have encoded columns. If not, every
/// method is the eager call it stands for.
#[derive(Clone, Copy)]
pub(super) struct Strings {
    encoded: bool,
}

impl Strings {
    /// No encoded column: a pipeline over a frame.
    pub(super) const PLAIN: Strings = Strings { encoded: false };

    /// Encoded columns, if `encoded`.
    pub(super) fn new(encoded: bool) -> Strings {
        Strings { encoded }
    }

    fn is_encoded(self, s: &Series) -> bool {
        self.encoded
            && matches!(s.dtype(), DataType::Dictionary(key, value)
                if **key == DataType::Int32 && **value == DataType::Utf8)
    }

    fn any_encoded(self, df: &DataFrame) -> bool {
        self.encoded && df.columns().iter().any(|s| self.is_encoded(s))
    }

    /// `df` with every encoded column as plain strings.
    pub(super) fn decode(self, df: DataFrame) -> Result<DataFrame, RusticFramesError> {
        self.decode_where(df, |_| true)
    }

    // `df` with the encoded columns whose name `pick` picks as plain
    // strings.
    fn decode_where(
        self,
        df: DataFrame,
        pick: impl Fn(&str) -> bool,
    ) -> Result<DataFrame, RusticFramesError> {
        let picked = |s: &Series| self.is_encoded(s) && pick(s.name());
        if !df.columns().iter().any(picked) {
            return Ok(df);
        }
        let columns = (df.columns().iter())
            .map(|s| match picked(s) {
                true => decoded(s),
                false => Ok(s.clone()),
            })
            .collect::<Result<_, RusticFramesError>>()?;
        DataFrame::new(columns)
    }

    /// One pipeline step (a filter, `select` or `with_columns`) over the morsel
    /// `df`, as [`apply`] runs it.
    pub(super) fn step(
        self,
        node: &LogicalPlan,
        df: DataFrame,
    ) -> Result<DataFrame, RusticFramesError> {
        if !self.any_encoded(&df) {
            return apply(node, vec![df]);
        }
        let exprs = match node {
            LogicalPlan::Filter { predicate, .. } => return Ok(self.filter(predicate, &df)?.0),
            LogicalPlan::Select { exprs, .. } | LogicalPlan::WithColumns { exprs, .. } => exprs,
            _ => return apply(node, vec![self.decode(df)?]),
        };
        // A column on its own, renamed or not, is kept as it is; an expression
        // computes on plain strings.
        let read: Vec<Arc<str>> = exprs
            .iter()
            .filter(|e| !is_column(e))
            .flat_map(column_refs)
            .collect();
        let df = self.decode_where(df, |name| read.iter().any(|r| r.as_ref() == name))?;
        apply(node, vec![df])
    }

    /// The join of the morsel `df` with `build`, on its keys `left_on`.
    pub(super) fn probe(
        self,
        build: &JoinBuild,
        left_on: &[Arc<str>],
        df: DataFrame,
    ) -> Result<DataFrame, RusticFramesError> {
        build.probe(&self.decode_where(df, |name| left_on.iter().any(|on| on.as_ref() == name))?)
    }

    /// The rows of `df` for which `predicate` is true, as
    /// [`DataFrame::filter`] keeps them, and its mask.
    pub(super) fn filter(
        self,
        predicate: &Expr,
        df: &DataFrame,
    ) -> Result<(DataFrame, Series), RusticFramesError> {
        let mask = match self.any_encoded(df) {
            true => self.mask(predicate, df)?,
            false => predicate.evaluate(df)?,
        };
        // Fails on a mask that is not boolean.
        Ok((df.filter_by_mask(&mask)?, mask))
    }

    // `predicate` over `df`, whose encoded columns it may read: each part of
    // it (between `&`, `|` and `!`) that reads one encoded column alone is
    // answered once per distinct value, and its rows' answers become a column
    // that replaces it.
    fn mask(self, predicate: &Expr, df: &DataFrame) -> Result<Series, RusticFramesError> {
        // Longer than any column's name, so new.
        let width = df.columns().iter().map(|s| s.name().len()).max();
        let mut parts = Parts {
            strings: self,
            df,
            width: width.unwrap_or(0) + 1,
            masks: Vec::new(),
        };
        let predicate = parts.replace(predicate);
        let left = column_refs(&predicate);
        let rows = self.decode_where(df.clone(), |name| left.iter().any(|l| l.as_ref() == name))?;
        let mut columns = rows.columns().to_vec();
        columns.extend(parts.masks);
        predicate.evaluate(&DataFrame::new(columns)?)
    }

    /// `groupby::partial` of the morsel `df`.
    pub(super) fn partial(
        self,
        df: DataFrame,
        keys: &[&str],
        options: GroupByOptions,
        aggs: &[AggExpr],
        room: usize,
    ) -> Result<Partial, RusticFramesError> {
        if !self.any_encoded(&df) {
            return aggregate(&df, keys, options, aggs, room);
        }
        // An aggregated column, a key or not, is read as strings.
        let df = self.decode_where(df, |name| {
            aggs.iter()
                .any(|a| a.column().is_some_and(|c| c.as_ref() == name))
        })?;
        let mut values: Vec<Option<ArrayRef>> = vec![None; keys.len()];
        let mut columns = Vec::with_capacity(df.columns().len());
        for s in df.columns() {
            columns.push(match keys.iter().position(|k| *k == s.name()) {
                Some(j) if self.is_encoded(s) => match ranked(s.data().as_dictionary())? {
                    Some((ranks, sorted)) => {
                        values[j] = Some(sorted);
                        s.with_data(Arc::new(ranks))
                    }
                    None => decoded(s)?,
                },
                _ => s.clone(),
            });
        }
        aggregate(&DataFrame::new(columns)?, keys, options, aggs, room)?.map_keys(|j, key| {
            Ok(match &values[j] {
                Some(values) => key.with_data(take(values, key.data(), None)?),
                None => key,
            })
        })
    }
}

// An encoded column as plain strings.
fn decoded(s: &Series) -> Result<Series, RusticFramesError> {
    let rows = s.data().as_dictionary::<Int32Type>();
    // A short dictionary can stand for more text than `i32` offsets hold,
    // which must be an error here, not a panic in Arrow.
    let offsets = rows.values().as_string::<i32>().value_offsets();
    let longest = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    if longest as u64 * rows.len() as u64 > i32::MAX as u64 {
        let keys = rows.keys().iter().flatten().map(|k| k as usize);
        let bytes: u64 = keys.map(|k| (offsets[k + 1] - offsets[k]) as u64).sum();
        if bytes > i32::MAX as u64 {
            return Err(RusticFramesError::OperationNotSupported(format!(
                "{bytes} bytes of text in one morsel of column '{}'",
                s.name()
            )));
        }
    }
    Ok(s.with_data(cast(s.data(), &DataType::Utf8)?))
}

// Whether `expr` is a column, renamed or not.
fn is_column(expr: &Expr) -> bool {
    let mut expr = expr;
    while let Expr::Alias { expr: inner, .. } = expr {
        expr = inner;
    }
    matches!(expr, Expr::Column(_))
}

struct Parts<'a> {
    strings: Strings,
    df: &'a DataFrame,
    width: usize,
    masks: Vec<Series>,
}

impl Parts<'_> {
    fn replace(&mut self, expr: &Expr) -> Expr {
        match expr {
            Expr::Binary {
                op: BinaryOp::And | BinaryOp::Or,
                ..
            }
            | Expr::Not(_) => expr.map_children(|e| self.replace(e)),
            _ => match self.answer(expr) {
                Some(mask) => {
                    let name = format!("{:>width$}", self.masks.len(), width = self.width);
                    self.masks.push(Series::new(name.as_str(), Arc::new(mask)));
                    crate::col(&name)
                }
                None => expr.clone(),
            },
        }
    }

    // `expr`'s mask when it reads one encoded column alone, with no more
    // distinct values than rows, and is boolean.
    fn answer(&self, expr: &Expr) -> Option<BooleanArray> {
        let refs = column_refs(expr);
        let [name] = &refs[..] else {
            return None;
        };
        let column = self
            .df
            .column(name)
            .ok()
            .filter(|s| self.strings.is_encoded(s))?;
        let rows = column.data().as_dictionary::<Int32Type>();
        let n = rows.values().len();
        if n > rows.len() {
            return None;
        }
        // The distinct values, then a null.
        let indices = UInt32Array::from_iter((0..n as u32).map(Some).chain([None]));
        let values = column.with_data(take(rows.values(), &indices, None).ok()?);
        let answers = expr.evaluate(&DataFrame::new(vec![values]).ok()?).ok()?;
        let answers = answers.data().as_boolean_opt()?;
        let at = |i| value_index(rows, i, n);
        let bits = |b: &BooleanBuffer| {
            let table: Vec<bool> = b.iter().collect();
            BooleanBuffer::collect_bool(rows.len(), |i| table[at(i)])
        };
        let valid = answers.nulls().filter(|v| v.null_count() > 0);
        Some(BooleanArray::new(
            bits(answers.values()),
            valid.map(|v| NullBuffer::new(bits(v.inner()))),
        ))
    }
}

// The index of the value of row `i`, `null` for a null row.
#[inline]
fn value_index(rows: &DictionaryArray<Int32Type>, i: usize, null: usize) -> usize {
    match rows.keys().is_valid(i) {
        true => rows.keys().values()[i] as usize,
        false => null,
    }
}

// The rank of each row's value among the distinct values of `rows` (null
// for a null row), and those values in order: ranks compare as the strings
// do. `None` when there are more distinct values than rows, so that ranking
// them would cost more than it saves.
fn ranked(
    rows: &DictionaryArray<Int32Type>,
) -> Result<Option<(UInt32Array, ArrayRef)>, RusticFramesError> {
    let values = rows.values().as_string::<i32>();
    if values.len() > rows.len() {
        return Ok(None);
    }
    let mut order: Vec<u32> = (0..values.len() as u32).collect();
    order.sort_unstable_by_key(|&v| values.value(v as usize));
    // The dictionary may repeat a value, which has one rank.
    let mut rank = vec![0u32; values.len()];
    let mut sorted: Vec<u32> = Vec::with_capacity(values.len());
    for v in order {
        let repeats = sorted
            .last()
            .is_some_and(|&last| values.value(last as usize) == values.value(v as usize));
        if !repeats {
            sorted.push(v);
        }
        rank[v as usize] = sorted.len() as u32 - 1;
    }
    let ranks = (0..rows.len())
        .map(|i| match rows.keys().is_valid(i) {
            true => rank[rows.keys().values()[i] as usize],
            false => 0,
        })
        .collect::<Vec<u32>>();
    let sorted = take(rows.values(), &UInt32Array::from(sorted), None)?;
    let nulls = rows.keys().nulls().cloned();
    Ok(Some((UInt32Array::new(ranks.into(), nulls), sorted)))
}

#[cfg(test)]
mod tests;
