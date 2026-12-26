//! Lazy against eager, and optimized against as built, on random plans.
//!
//! Seeded random chains of one to eight operations over random frames
//! (every dtype the operations support, with nulls, NaN, -0.0, repeated
//! values, integers at their limits, zero and one row), in memory or read
//! from a Parquet file, each built lazily and replayed eagerly step by
//! step. Each operation is generated from the eager result so far, so most
//! chains are valid; a chain stops at its first eager error, and the lazy
//! plan must then fail with the same error. Valid chains must collect to
//! the eager result bit for bit, with `schema()` describing it.
//!
//! The plan as built (`OptimizeOptions::none()`) is what is compared with
//! the eager chain; `collect()` and each rule alone must then give exactly
//! the plan as built's frame or error, value errors included. Many chains
//! end with the shapes the rules rewrite (a filter after a join, sort,
//! select, `with_columns`, concat, group-by, head or filter; a head after
//! a sort), and integer arithmetic, remainders and sums overflow or divide
//! by zero often enough that a rule which moves a failing step is caught.
//! The operations include renaming selects (`col(a).alias(b)`, and names
//! passed around as in `a AS b, b AS a`), nested arithmetic, concats with
//! other frames whose columns come in another order, and joins on keys of
//! different numeric dtypes (whose outer join can fail on a UInt64 value).
//!
//! Each rule alone must also rewrite a good share of the valid plans, so
//! that a rule which silently stopped rewriting fails the test.
//!
//! The same plans, streamed in tiny morsels, must give what they give with
//! whole steps (see the `streaming` tests), results and errors alike.

use super::streaming::{TINY, assert_streams_like_whole_steps};
use super::{assert_optimized_like_as_built, assert_schema_matches};
use crate::dataframe::join::build::parts_probed;
use crate::dtype::{is_float, is_integer, is_number};
use crate::io::test_util::TempFile;
use crate::lazy::execute::collect_in;
use crate::lazy::stream::{morsels_run, sorted_morsels, top_k_morsels};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::test_util::assert_bit_identical;
use crate::{
    AggExpr, AggOptions, CountMode, DataFrame, Expr, GroupByOptions, JoinOptions,
    RusticFramesError, Series, SortOptions, col, lit, lit_date, read_parquet, write_parquet,
};
use arrow::array::{Date32Array, TimestampMillisecondArray};
use arrow::datatypes::{DataType, TimeUnit};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

const PLANS: usize = 1_000;
const SEED: u64 = 0x4D32_1A2F;

#[derive(Clone, Copy, Debug)]
enum How {
    Inner,
    Left,
    Outer,
}

/// One step of a chain: the arguments of one eager call.
#[derive(Clone, Debug)]
enum Op {
    Filter(Expr),
    Select(Vec<Expr>),
    WithColumns(Vec<Expr>),
    Aggregate {
        keys: Vec<String>,
        options: GroupByOptions,
        aggs: Vec<AggExpr>,
    },
    Sort {
        by: Vec<(String, bool)>,
        options: SortOptions,
    },
    TopK {
        by: Vec<(String, bool)>,
        k: usize,
        options: SortOptions,
    },
    Head(usize),
    /// `right: None` joins the chain with itself; a right frame may be
    /// filtered first.
    Join {
        how: How,
        right: Option<(DataFrame, Option<Expr>)>,
        left_on: Vec<String>,
        right_on: Vec<String>,
        options: JoinOptions,
    },
    /// The chain stacked on its own filtered rows.
    ConcatSelf(Expr),
    /// The chain and another frame with the same columns (in another
    /// order, maybe filtered) stacked, the chain first or second.
    ConcatOther {
        other: DataFrame,
        filter: Option<Expr>,
        chain_first: bool,
    },
}

impl Op {
    fn kind(&self) -> usize {
        match self {
            Op::Filter(_) => 0,
            Op::Select(_) => 1,
            Op::WithColumns(_) => 2,
            Op::Aggregate { .. } => 3,
            Op::Sort { .. } => 4,
            Op::TopK { .. } => 5,
            Op::Head(_) => 6,
            Op::Join { .. } => 7,
            Op::ConcatSelf(_) => 8,
            Op::ConcatOther { .. } => 9,
        }
    }
}

const KINDS: usize = 10;

fn strs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}

fn pairs(by: &[(String, bool)]) -> Vec<(&str, bool)> {
    by.iter().map(|(n, asc)| (n.as_str(), *asc)).collect()
}

fn eager_step(df: &DataFrame, op: &Op) -> Result<DataFrame, RusticFramesError> {
    match op {
        Op::Filter(p) => df.filter(p.clone()),
        Op::Select(exprs) => df.select(exprs.iter().cloned()),
        Op::WithColumns(exprs) => df.with_columns(exprs.iter().cloned()),
        Op::Aggregate {
            keys,
            options,
            aggs,
        } => df.group_by_with(&strs(keys), *options)?.agg(aggs),
        Op::Sort { by, options } => df.sort_by_columns_with(&pairs(by), *options),
        Op::TopK { by, k, options } => df.top_k_with(&pairs(by), *k, *options),
        Op::Head(n) => Ok(df.head(*n)),
        Op::Join {
            how,
            right,
            left_on,
            right_on,
            options,
        } => {
            let right = match right {
                None => df.clone(),
                Some((r, None)) => r.clone(),
                Some((r, Some(p))) => r.filter(p.clone())?,
            };
            let join = match how {
                How::Inner => DataFrame::join_inner_with,
                How::Left => DataFrame::join_left_with,
                How::Outer => DataFrame::join_outer_with,
            };
            join(df, &right, &strs(left_on), &strs(right_on), *options)
        }
        Op::ConcatSelf(p) => DataFrame::concat(&[df.clone(), df.filter(p.clone())?]),
        Op::ConcatOther {
            other,
            filter,
            chain_first,
        } => {
            let other = match filter {
                None => other.clone(),
                Some(p) => other.filter(p.clone())?,
            };
            if *chain_first {
                DataFrame::concat(&[df.clone(), other])
            } else {
                DataFrame::concat(&[other, df.clone()])
            }
        }
    }
}

fn lazy_step(lf: &LazyFrame, op: &Op) -> LazyFrame {
    match op {
        Op::Filter(p) => lf.filter(p.clone()),
        Op::Select(exprs) => lf.select(exprs.iter().cloned()),
        Op::WithColumns(exprs) => lf.with_columns(exprs.iter().cloned()),
        Op::Aggregate {
            keys,
            options,
            aggs,
        } => lf.group_by_with(&strs(keys), *options).agg(aggs),
        Op::Sort { by, options } => lf.sort_by_columns_with(&pairs(by), *options),
        Op::TopK { by, k, options } => lf.top_k_with(&pairs(by), *k, *options),
        Op::Head(n) => lf.head(*n),
        Op::Join {
            how,
            right,
            left_on,
            right_on,
            options,
        } => {
            let right = match right {
                None => lf.clone(),
                Some((r, None)) => r.lazy(),
                Some((r, Some(p))) => r.lazy().filter(p.clone()),
            };
            let join = match how {
                How::Inner => LazyFrame::join_inner_with,
                How::Left => LazyFrame::join_left_with,
                How::Outer => LazyFrame::join_outer_with,
            };
            join(lf, &right, &strs(left_on), &strs(right_on), *options)
        }
        Op::ConcatSelf(p) => LazyFrame::concat(&[lf.clone(), lf.filter(p.clone())]),
        Op::ConcatOther {
            other,
            filter,
            chain_first,
        } => {
            let other = match filter {
                None => other.lazy(),
                Some(p) => other.lazy().filter(p.clone()),
            };
            if *chain_first {
                LazyFrame::concat(&[lf.clone(), other])
            } else {
                LazyFrame::concat(&[other, lf.clone()])
            }
        }
    }
}

// ---- random data ----

const DTYPES: [DataType; 10] = [
    DataType::Int32,
    DataType::Int64,
    DataType::UInt32,
    DataType::UInt64,
    DataType::Float32,
    DataType::Float64,
    DataType::Utf8,
    DataType::Date32,
    DataType::Timestamp(TimeUnit::Millisecond, None),
    DataType::Boolean,
];

// The numeric dtypes a join key may have on the other side.
const NUMBERS: [DataType; 6] = [
    DataType::Int32,
    DataType::Int64,
    DataType::UInt32,
    DataType::UInt64,
    DataType::Float32,
    DataType::Float64,
];

const FLOATS: [f64; 7] = [0.0, -0.0, f64::NAN, 1.5, -2.25, 3.0, 0.5];
const STRINGS: [&str; 6] = ["", "a", "b", "PROMO x", "PROMO y", "O'Brien"];

fn pick<'a, T>(rng: &mut StdRng, items: &'a [T]) -> &'a T {
    &items[rng.random_range(0..items.len())]
}

fn pick_name<'a>(rng: &mut StdRng, names: &'a [String]) -> &'a str {
    &names[rng.random_range(0..names.len())]
}

fn maybe<T>(rng: &mut StdRng, value: impl FnOnce(&mut StdRng) -> T) -> Option<T> {
    if rng.random_bool(0.15) {
        None
    } else {
        Some(value(rng))
    }
}

// Mostly -3..=3, sometimes a limit of the type, so that arithmetic and
// sums overflow now and then.
fn small_or_extreme<T: From<i8> + Copy>(rng: &mut StdRng, min: T, max: T) -> T {
    match rng.random_range(0..16) {
        0 => min,
        1 => max,
        _ => T::from(rng.random_range(-3..=3i8)),
    }
}

// Mostly 0..=3, sometimes the type's maximum.
fn small_or_max<T: From<u8> + Copy>(rng: &mut StdRng, max: T) -> T {
    if rng.random_range(0..8) == 0 {
        max
    } else {
        T::from(rng.random_range(0..=3u8))
    }
}

fn random_column(rng: &mut StdRng, name: &str, dtype: &DataType, rows: usize) -> Series {
    match dtype {
        DataType::Int32 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| small_or_extreme(r, i32::MIN, i32::MAX)))
                .collect::<Vec<_>>(),
        ),
        DataType::Int64 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| small_or_extreme(r, i64::MIN, i64::MAX)))
                .collect::<Vec<_>>(),
        ),
        DataType::UInt32 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| small_or_max(r, u32::MAX)))
                .collect::<Vec<_>>(),
        ),
        DataType::UInt64 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| small_or_max(r, u64::MAX)))
                .collect::<Vec<_>>(),
        ),
        DataType::Float32 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| *pick(r, &FLOATS) as f32))
                .collect::<Vec<_>>(),
        ),
        DataType::Float64 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| *pick(r, &FLOATS)))
                .collect::<Vec<_>>(),
        ),
        DataType::Timestamp(TimeUnit::Millisecond, None) => {
            let ms: Vec<Option<i64>> = (0..rows)
                .map(|_| maybe(rng, |r| r.random_range(0..4) * 86_400_000))
                .collect();
            Series::new(name, Arc::new(TimestampMillisecondArray::from(ms)))
        }
        DataType::Utf8 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| *pick(r, &STRINGS)))
                .collect::<Vec<_>>(),
        ),
        DataType::Date32 => {
            let days: Vec<Option<i32>> = (0..rows)
                .map(|_| maybe(rng, |r| r.random_range(9000..9005)))
                .collect();
            let s = Series::new(name, Arc::new(Date32Array::from(days)));
            if rng.random_bool(0.5) {
                s.with_date_format("DD/MM/YYYY")
            } else {
                s
            }
        }
        DataType::Boolean => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| r.random_bool(0.5)))
                .collect::<Vec<_>>(),
        ),
        other => unreachable!("no generator for {other}"),
    }
}

fn random_rows(rng: &mut StdRng, max: usize) -> usize {
    match rng.random_range(0..10) {
        0 => 0,
        1 => 1,
        _ => rng.random_range(2..=max),
    }
}

// Two to five columns `c0, c1, ...` of random dtypes.
fn random_frame(rng: &mut StdRng) -> DataFrame {
    let rows = random_rows(rng, 12);
    let columns = (0..rng.random_range(2..=5))
        .map(|i| {
            let dtype = pick(rng, &DTYPES).clone();
            random_column(rng, &format!("c{i}"), &dtype, rows)
        })
        .collect();
    DataFrame::new(columns).unwrap()
}

// ---- random operations, generated from the current eager result ----

// Names of `df`'s columns whose dtype satisfies `pred`.
fn columns(df: &DataFrame, pred: impl Fn(&DataType) -> bool) -> Vec<String> {
    df.columns()
        .iter()
        .filter(|s| pred(s.dtype()))
        .map(|s| s.name().to_string())
        .collect()
}

fn dtype_of(df: &DataFrame, name: &str) -> DataType {
    df.column(name).unwrap().dtype().clone()
}

// A number literal for an operand of `dtype`: a float for floats, not
// negative for unsigned integers (which a negative literal cannot be
// converted to).
fn lit_for(rng: &mut StdRng, dtype: &DataType) -> Expr {
    if is_float(dtype) {
        lit(*pick(rng, &[0.0, -0.0, 1.5, -1.0, 2.0]))
    } else if dtype.is_unsigned_integer() {
        lit(rng.random_range(0..=3i64))
    } else {
        lit(rng.random_range(-2..=3i64))
    }
}

// An expression of `dtype` (numeric): a column of that dtype or, up to
// `depth` levels deep, `+`, `-`, `*` (and `%` for integers) of such
// expressions and literals, which keep the dtype.
fn same_dtype_expr(rng: &mut StdRng, df: &DataFrame, dtype: &DataType, depth: usize) -> Expr {
    let same = columns(df, |t| t == dtype);
    if depth == 0 || rng.random_bool(0.5) {
        return col(pick_name(rng, &same));
    }
    let mut left = same_dtype_expr(rng, df, dtype, depth - 1);
    let mut right = match rng.random_range(0..3) {
        0 => lit_for(rng, dtype),
        _ => same_dtype_expr(rng, df, dtype, depth - 1),
    };
    if rng.random_bool(0.2) {
        std::mem::swap(&mut left, &mut right);
    }
    match rng.random_range(0..if is_float(dtype) { 3 } else { 4 }) {
        0 => left + right,
        1 => left - right,
        2 => left * right,
        _ => left % right,
    }
}

// A numeric expression and its dtype. Arithmetic keeps to one dtype:
// mixed numeric dtypes are a `TypeMismatch`. Sometimes nested.
fn numeric_expr(rng: &mut StdRng, df: &DataFrame) -> Option<(Expr, DataType)> {
    let names = columns(df, is_number);
    if names.is_empty() {
        return None;
    }
    let c = pick(rng, &names).clone();
    let dtype = dtype_of(df, &c);
    let float = is_float(&dtype);
    let left = if rng.random_bool(0.2) {
        same_dtype_expr(rng, df, &dtype, 2)
    } else {
        col(&c)
    };
    let right = match rng.random_range(0..4) {
        0 => return Some((left, dtype)),
        1 => lit_for(rng, &dtype),
        2 => same_dtype_expr(rng, df, &dtype, 2),
        _ => {
            let same = columns(df, |t| *t == dtype);
            col(pick_name(rng, &same))
        }
    };
    // `%` is for integers only; `/` of integers gives a Float64.
    Some(match rng.random_range(0..if float { 4 } else { 5 }) {
        0 => (left + right, dtype),
        1 => (left - right, dtype),
        2 => (left * right, dtype),
        3 if float => (left / right, dtype),
        3 => (left / right, DataType::Float64),
        _ => (left % right, dtype),
    })
}

fn comparison(rng: &mut StdRng, left: Expr, right: Expr) -> Expr {
    match rng.random_range(0..6) {
        0 => left.eq(right),
        1 => left.neq(right),
        2 => left.lt(right),
        3 => left.lt_eq(right),
        4 => left.gt(right),
        _ => left.gt_eq(right),
    }
}

fn simple_predicate(rng: &mut StdRng, df: &DataFrame) -> Expr {
    for _ in 0..8 {
        match rng.random_range(0..9) {
            0 | 1 => {
                if let Some((e, dtype)) = numeric_expr(rng, df) {
                    let l = lit_for(rng, &dtype);
                    return comparison(rng, e, l);
                }
            }
            2 => {
                let names = columns(df, |t| *t == DataType::Utf8);
                if !names.is_empty() {
                    let c = col(pick_name(rng, &names));
                    return match rng.random_range(0..3) {
                        0 => c.starts_with("PROMO"),
                        1 => {
                            let s = *pick(rng, &STRINGS);
                            comparison(rng, c, lit(s))
                        }
                        _ => c.is_in(["a", "", "O'Brien"]),
                    };
                }
            }
            3 => {
                let names = columns(df, |t| *t == DataType::Boolean);
                if !names.is_empty() {
                    let c = col(pick_name(rng, &names));
                    return if rng.random_bool(0.5) { c } else { !c };
                }
            }
            4 => {
                let names = columns(df, |t| *t == DataType::Date32);
                let stamps = columns(df, |t| matches!(t, DataType::Timestamp(..)));
                if !names.is_empty() && (stamps.is_empty() || rng.random_bool(0.5)) {
                    let c = col(pick_name(rng, &names));
                    let d = lit_date(1994, 8, rng.random_range(23..=27));
                    return comparison(rng, c, d);
                }
                // Timestamps have no literal: compared with each other.
                if !stamps.is_empty() {
                    let (a, b) = (col(pick_name(rng, &stamps)), col(pick_name(rng, &stamps)));
                    return comparison(rng, a, b);
                }
            }
            5 => {
                let names = columns(df, is_integer);
                if !names.is_empty() {
                    let c = col(pick_name(rng, &names));
                    return if rng.random_bool(0.5) {
                        c.between(lit(-1), lit(2))
                    } else {
                        c.is_in([0i64, 2, 3])
                    };
                }
            }
            6 | 7 => {
                let names = columns(df, |_| true);
                if !names.is_empty() {
                    let c = col(pick_name(rng, &names));
                    return if rng.random_bool(0.5) {
                        c.is_null()
                    } else {
                        c.is_not_null()
                    };
                }
            }
            _ => return lit(rng.random_bool(0.8)),
        }
    }
    lit(true)
}

// A predicate, sometimes compound, rarely invalid (an unknown column, or
// arithmetic on any column, a string or a date) so that error paths are
// compared too.
fn predicate(rng: &mut StdRng, df: &DataFrame) -> Expr {
    match rng.random_range(0..40) {
        0 => col("nope").is_null(),
        1 => (col(pick_name(rng, &columns(df, |_| true))) + lit(1)).gt(lit(0)),
        2..=9 => {
            let (a, b) = (simple_predicate(rng, df), simple_predicate(rng, df));
            if rng.random_bool(0.5) { a & b } else { a | b }
        }
        _ => simple_predicate(rng, df),
    }
}

// A column expression for select/with_columns, named `name`.
fn derived(rng: &mut StdRng, df: &DataFrame, name: &str) -> Expr {
    match rng.random_range(0..4) {
        0 | 1 => match numeric_expr(rng, df) {
            Some((e, _)) => e.alias(name),
            None => predicate(rng, df).alias(name),
        },
        2 => predicate(rng, df).alias(name),
        _ => match rng.random_range(0..4) {
            0 => lit(7).alias(name),
            1 => lit(-0.0).alias(name),
            2 => lit("z").alias(name),
            _ => lit(true).alias(name),
        },
    }
}

// Distinct column names of `df`, between one and `max`, in random order.
fn some_columns(rng: &mut StdRng, df: &DataFrame, max: usize) -> Vec<String> {
    let mut names: Vec<String> = columns(df, |_| true);
    for i in (1..names.len()).rev() {
        names.swap(i, rng.random_range(0..=i));
    }
    let n = rng.random_range(1..=max.min(names.len()));
    names.truncate(n);
    names
}

fn sort_keys(rng: &mut StdRng, df: &DataFrame) -> Vec<(String, bool)> {
    // Repeating a column is allowed eagerly.
    let names = columns(df, |_| true);
    (0..rng.random_range(1..=3))
        .map(|_| (pick(rng, &names).clone(), rng.random_bool(0.5)))
        .collect()
}

fn sort_options(rng: &mut StdRng) -> SortOptions {
    SortOptions::new()
        .nulls_last(rng.random_bool(0.7))
        .nan_is_null(rng.random_bool(0.7))
}

fn agg_options(rng: &mut StdRng) -> AggOptions {
    AggOptions::new().skipna(rng.random_bool(0.7))
}

fn random_agg(rng: &mut StdRng, df: &DataFrame, i: usize) -> AggExpr {
    let numeric = columns(df, is_number);
    let ordered = columns(df, |t| {
        is_number(t) || *t == DataType::Date32 || matches!(t, DataType::Timestamp(..))
    });
    let agg = match rng.random_range(0..6) {
        1 if !numeric.is_empty() => {
            let c = pick(rng, &numeric).clone();
            AggExpr::sum_with(&c, agg_options(rng))
        }
        2 if !numeric.is_empty() => {
            let c = pick(rng, &numeric).clone();
            AggExpr::mean_with(&c, agg_options(rng))
        }
        3 if !ordered.is_empty() => AggExpr::min(pick_name(rng, &ordered)),
        4 if !ordered.is_empty() => AggExpr::max(pick_name(rng, &ordered)),
        5 if df.shape().1 > 0 => {
            let all = columns(df, |_| true);
            let mode = *pick(rng, &[CountMode::Valid, CountMode::Null, CountMode::All]);
            AggExpr::count_with(pick_name(rng, &all), mode)
        }
        _ => AggExpr::size(),
    };
    if rng.random_bool(0.3) {
        agg.alias(&format!("a{i}"))
    } else {
        agg
    }
}

// A frame to join with: columns with the left keys' dtypes (named like
// them or not), plus others that may clash with the left side's names.
fn right_frame(rng: &mut StdRng, df: &DataFrame, left_on: &[String]) -> (DataFrame, Vec<String>) {
    let rows = random_rows(rng, 8);
    let same_names = rng.random_bool(0.5);
    let mut cols = Vec::new();
    let mut right_on = Vec::new();
    for (i, key) in left_on.iter().enumerate() {
        let name = if same_names {
            key.clone()
        } else {
            format!("k{i}")
        };
        // Sometimes a number key of another numeric dtype: an outer join
        // then puts both sides in one type, and a UInt64 value that does
        // not fit an Int64 fails.
        let mut dtype = dtype_of(df, key);
        if is_number(&dtype) && rng.random_bool(0.4) {
            dtype = if dtype == DataType::UInt64 {
                DataType::Int64
            } else if dtype.is_signed_integer() && rng.random_bool(0.5) {
                DataType::UInt64
            } else {
                pick(rng, &NUMBERS).clone()
            };
        }
        cols.push(random_column(rng, &name, &dtype, rows));
        right_on.push(name);
    }
    for i in 0..rng.random_range(0..=2) {
        let name = format!("c{}", rng.random_range(0..6) + i);
        if !right_on.contains(&name) && !cols.iter().any(|s: &Series| s.name() == name) {
            let dtype = pick(rng, &DTYPES).clone();
            cols.push(random_column(rng, &name, &dtype, rows));
        }
    }
    (DataFrame::new(cols).unwrap(), right_on)
}

fn random_op(rng: &mut StdRng, df: &DataFrame, step: usize) -> Op {
    loop {
        let kind = rng.random_range(0..10);
        if let Some(op) = op_of_kind(rng, df, step, kind) {
            return op;
        }
    }
}

// Some of the operations `op_of_kind` generates, by its `kind` argument
// (the arms of its `match`).
const FILTER: usize = 0;
const SELECT: usize = 2;
const WITH_COLUMNS: usize = 3;
const AGGREGATE: usize = 4;
const SORT: usize = 5;
const HEAD: usize = 7;
const JOIN: usize = 8;
const CONCAT: usize = 9;

// An operation of the given kind (0..10, filters twice as likely), or
// `None` when that kind would grow a large frame.
fn op_of_kind(rng: &mut StdRng, df: &DataFrame, step: usize, kind: usize) -> Option<Op> {
    let rows = df.shape().0;
    Some(match kind {
        0 | 1 => Op::Filter(predicate(rng, df)),
        2 => {
            let names = some_columns(rng, df, 4);
            let mut exprs: Vec<Expr> = match rng.random_range(0..10) {
                // Renamed columns: the names passed on in a rotation
                // (`a AS b, b AS a` for two), or some given new names.
                0 | 1 if names.len() >= 2 => (0..names.len())
                    .map(|i| col(&names[i]).alias(&names[(i + 1) % names.len()]))
                    .collect(),
                0..=3 => names
                    .iter()
                    .enumerate()
                    .map(|(i, n)| {
                        if rng.random_bool(0.5) {
                            col(n).alias(&format!("r{step}_{i}"))
                        } else {
                            col(n)
                        }
                    })
                    .collect(),
                _ => names.iter().map(|n| col(n)).collect(),
            };
            if rng.random_bool(0.3) {
                exprs.push(derived(rng, df, &format!("s{step}")));
            }
            // Sometimes no column at all: only the input's row count
            // matters (often under a literal).
            if rng.random_bool(0.08) {
                exprs = vec![derived(rng, df, &format!("s{step}"))];
            }
            if rng.random_bool(0.03) {
                exprs.push(exprs[0].clone());
            }
            Op::Select(exprs)
        }
        3 => {
            let exprs = (0..rng.random_range(1..=2))
                .map(|i| {
                    // A new column, or one replaced in place.
                    let name = if rng.random_bool(0.3) {
                        pick(rng, &df.column_names()).to_string()
                    } else {
                        format!("w{step}_{i}")
                    };
                    derived(rng, df, &name)
                })
                .collect();
            Op::WithColumns(exprs)
        }
        4 => {
            // Group-by keys may not repeat.
            let keys = some_columns(rng, df, 2);
            let aggs = (0..rng.random_range(1..=3))
                .map(|i| random_agg(rng, df, i))
                .collect();
            let options = GroupByOptions::new()
                .dropna(rng.random_bool(0.3))
                .nan_is_null(rng.random_bool(0.7));
            Op::Aggregate {
                keys,
                options,
                aggs,
            }
        }
        5 => Op::Sort {
            by: sort_keys(rng, df),
            options: sort_options(rng),
        },
        6 => Op::TopK {
            by: sort_keys(rng, df),
            k: rng.random_range(0..=rows + 2),
            options: sort_options(rng),
        },
        7 => Op::Head(rng.random_range(0..=rows + 1)),
        // Joins and concats grow the frame: keep it small.
        JOIN if rows <= 40 => {
            let left_on = some_columns(rng, df, 2);
            let how = *pick(rng, &[How::Inner, How::Left, How::Outer]);
            let options = JoinOptions::new()
                .nulls_equal(rng.random_bool(0.7))
                .nan_is_null(rng.random_bool(0.7));
            let (right, right_on) = if rng.random_bool(0.25) {
                (None, left_on.clone())
            } else {
                let (r, right_on) = right_frame(rng, df, &left_on);
                let filter = rng.random_bool(0.3).then(|| predicate(rng, &r));
                (Some((r, filter)), right_on)
            };
            Op::Join {
                how,
                right,
                left_on,
                right_on,
                options,
            }
        }
        CONCAT if rows <= 100 && rng.random_bool(0.5) => Op::ConcatSelf(predicate(rng, df)),
        CONCAT if rows <= 100 => {
            // The chain's columns, shuffled, over other rows.
            let mut names = columns(df, |_| true);
            for i in (1..names.len()).rev() {
                names.swap(i, rng.random_range(0..=i));
            }
            let rows = random_rows(rng, 8);
            let other = names
                .iter()
                .map(|n| random_column(rng, n, &dtype_of(df, n), rows))
                .collect();
            let other = DataFrame::new(other).unwrap();
            let filter = rng.random_bool(0.3).then(|| predicate(rng, &other));
            Op::ConcatOther {
                other,
                filter,
                chain_first: rng.random_bool(0.5),
            }
        }
        _ => return None,
    })
}

// The kinds of the last two steps of a chain that ends like the plans the
// optimizer rewrites: a filter right after a join, sort, select,
// `with_columns`, concat, group-by, head or another filter, or a head
// right after a sort.
fn random_tail(rng: &mut StdRng) -> [usize; 2] {
    *pick(
        rng,
        &[
            [JOIN, FILTER],
            [SORT, FILTER],
            [WITH_COLUMNS, FILTER],
            [CONCAT, FILTER],
            [AGGREGATE, FILTER],
            [SORT, HEAD],
            [FILTER, FILTER],
            [SELECT, FILTER],
            [HEAD, FILTER],
        ],
    )
}

// ---- the comparison ----

fn data_dependent(err: &RusticFramesError) -> bool {
    matches!(
        err,
        RusticFramesError::ArithmeticOverflow(_)
            | RusticFramesError::DivisionByZero
            | RusticFramesError::Arrow(arrow::error::ArrowError::CastError(_))
    )
}

fn fail(case: usize, lf: &LazyFrame, what: String) -> ! {
    panic!("plan {case} (seed {SEED:#x}): {what}\n{}", lf.explain())
}

// The plan as built against eager for one chain, then the optimized plans
// against the plan as built; returns the plan as built's result.
fn compare(
    case: usize,
    lf: &LazyFrame,
    eager: Result<DataFrame, RusticFramesError>,
) -> Result<DataFrame, RusticFramesError> {
    let as_built = lf.collect_with(OptimizeOptions::none());
    match (&as_built, eager) {
        (Ok(lazy), Ok(eager)) => {
            let checked = catch_unwind(AssertUnwindSafe(|| {
                assert_bit_identical(lazy, &eager);
                assert_schema_matches(lf, lazy);
            }));
            if checked.is_err() {
                fail(
                    case,
                    lf,
                    "lazy and eager results differ (see the panic above)".to_string(),
                );
            }
        }
        (Err(lazy), Err(eager)) => {
            let schema = lf.schema();
            if format!("{lazy:?}") != format!("{eager:?}") {
                // An eager error that depends on the values happens where
                // it happens; `collect` checks the whole plan first and may
                // find a mistake in a later step.
                let found_first =
                    matches!(&schema, Err(e) if format!("{e:?}") == format!("{lazy:?}"));
                if !(data_dependent(&eager) && found_first) {
                    fail(
                        case,
                        lf,
                        format!("lazy error {lazy:?}, eager error {eager:?}"),
                    );
                }
            }
            match schema {
                Err(e) if format!("{e:?}") == format!("{lazy:?}") => {}
                Ok(_) if data_dependent(lazy) => {}
                other => fail(
                    case,
                    lf,
                    format!("collect error {lazy:?}, schema() {other:?}"),
                ),
            }
        }
        (lazy, eager) => fail(case, lf, format!("lazy {lazy:?}, eager {eager:?}")),
    }
    let optimized = catch_unwind(AssertUnwindSafe(|| {
        assert_optimized_like_as_built(lf, &as_built);
    }));
    if optimized.is_err() {
        fail(
            case,
            lf,
            "an optimized plan differs from the plan as built (see the panic above)".to_string(),
        );
    }
    as_built
}

// A source for a chain: `df` itself, or, one time in five, `df` written to
// a Parquet file and scanned, with its eager twin read back from the file
// (the file is removed when the returned guard drops).
fn random_source(rng: &mut StdRng, df: DataFrame) -> (LazyFrame, DataFrame, Option<TempFile>) {
    if rng.random_bool(0.2) {
        let file = TempFile::new("random_plan", "parquet");
        let path = file.path.to_str().unwrap();
        write_parquet(&df, path).unwrap();
        let lf = scan_parquet(path).unwrap();
        let eager = read_parquet(path).unwrap();
        (lf, eager, Some(file))
    } else {
        (df.lazy(), df, None)
    }
}

// Each rule alone, by name.
const RULES: [(&str, OptimizeOptions); 4] = [
    (
        "predicate pushdown",
        OptimizeOptions::none().predicate_pushdown(true),
    ),
    ("filter merge", OptimizeOptions::none().filter_merge(true)),
    ("top-k", OptimizeOptions::none().top_k(true)),
    (
        "projection pushdown",
        OptimizeOptions::none().projection_pushdown(true),
    ),
];

// One random chain.
struct Case {
    // The chain built lazily.
    lf: LazyFrame,
    // The eager chain's result.
    eager: Result<DataFrame, RusticFramesError>,
    // The kinds of its operations, in order.
    kinds: Vec<usize>,
    // Whether it ends in a shape the rules rewrite.
    tail: bool,
    // The Parquet file it scans (removed on drop), if any.
    file: Option<TempFile>,
}

fn random_case(rng: &mut StdRng) -> Case {
    let frame = random_frame(rng);
    let (mut lf, source, file) = random_source(rng, frame);
    let mut eager = Ok(source);
    let mut kinds = Vec::new();
    let steps = rng.random_range(1..=6);
    let tail = rng.random_bool(0.4).then(|| random_tail(rng));
    for step in 0..steps + if tail.is_some() { 2 } else { 0 } {
        let Ok(df) = &eager else { break };
        let op = match tail {
            Some(pair) if step >= steps => {
                let kind = pair[step - steps];
                match op_of_kind(rng, df, step, kind) {
                    Some(op) => op,
                    None => random_op(rng, df, step),
                }
            }
            _ => random_op(rng, df, step),
        };
        kinds.push(op.kind());
        lf = lazy_step(&lf, &op);
        eager = eager_step(df, &op);
    }
    Case {
        lf,
        eager,
        kinds,
        tail: tail.is_some(),
        file,
    }
}

#[test]
#[ignore = "M5: count of non-null values not implemented yet"]
fn test_random_plans_match_eager() {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut valid = 0;
    let mut valid_ops = [0usize; KINDS];
    let (mut tails, mut scans, mut value_errors) = (0, 0, 0);
    // How many valid plans each rule alone rewrites.
    let mut rewritten = [0usize; RULES.len()];
    for case in 0..PLANS {
        let Case {
            lf,
            eager,
            kinds,
            tail,
            file,
        } = random_case(&mut rng);
        match compare(case, &lf, eager) {
            Err(e) => value_errors += usize::from(data_dependent(&e)),
            Ok(_) => {
                valid += 1;
                tails += usize::from(tail);
                scans += usize::from(file.is_some());
                for k in kinds {
                    valid_ops[k] += 1;
                }
                let as_built = lf.explain();
                for (n, (_, rule)) in rewritten.iter_mut().zip(RULES) {
                    *n += usize::from(lf.explain_optimized_with(rule).unwrap() != as_built);
                }
            }
        }
    }
    // The generator must mostly build valid plans, using every operation
    // and both kinds of source, or the test would compare little but
    // errors.
    assert!(
        valid >= PLANS * 3 / 5,
        "only {valid} of {PLANS} plans are valid"
    );
    for (kind, n) in valid_ops.iter().enumerate() {
        assert!(*n >= 20, "operation {kind} is in only {n} valid plans");
    }
    assert!(
        tails >= PLANS / 5,
        "only {tails} valid plans end in a rewritable shape"
    );
    assert!(scans >= PLANS / 10, "only {scans} valid plans scan Parquet");
    // Every rule must rewrite many of them: a rule that silently stopped
    // rewriting would pass every comparison.
    for (n, (rule, _)) in rewritten.iter().zip(RULES) {
        assert!(*n >= PLANS / 20, "{rule} rewrites only {n} valid plans");
    }
    // And enough plans must overflow or divide by zero for the optimized
    // plans' value errors to be compared.
    assert!(
        value_errors >= PLANS / 40,
        "only {value_errors} plans fail on values"
    );
}

#[test]
#[ignore = "M5: count of non-null values not implemented yet"]
fn test_random_plans_stream_like_whole_steps() {
    // The same plans, streamed in tiny morsels on every pool, with every
    // rule and with none, against each plan run with whole steps.
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut streamed = 0;
    for case in 0..PLANS {
        let Case {
            lf, file: _file, ..
        } = random_case(&mut rng);
        let before = morsels_run();
        for options in [OptimizeOptions::none(), OptimizeOptions::default()] {
            let checked = catch_unwind(AssertUnwindSafe(|| {
                let _ = assert_streams_like_whole_steps(&lf, options, &TINY);
            }));
            if checked.is_err() {
                fail(
                    case,
                    &lf,
                    "streaming changed the result (see the panic above)".to_string(),
                );
            }
        }
        streamed += usize::from(morsels_run() > before);
    }
    // Many plans have a filter over more rows than a tiny morsel.
    assert!(
        streamed >= PLANS / 3,
        "only {streamed} of {PLANS} plans streamed"
    );
}

#[test]
#[ignore = "M5: count of non-null values not implemented yet"]
fn test_random_plans_stream_their_joins() {
    // The plans of `test_random_plans_stream_like_whole_steps`: many of
    // their joins stream (probe their build with parts of their left
    // input), as checked there against whole steps; the others build on
    // their left input, or are not in a pipeline that streams.
    let mut rng = StdRng::seed_from_u64(SEED);
    let (mut joins, mut probed) = (0, 0);
    for _ in 0..PLANS {
        let Case {
            lf, file: _file, ..
        } = random_case(&mut rng);
        if !lf.explain().to_string().contains("JOIN") {
            continue;
        }
        joins += 1;
        let before = parts_probed();
        for &morsels in &TINY {
            let _ = collect_in(&lf.plan, OptimizeOptions::none(), morsels);
        }
        probed += usize::from(parts_probed() > before);
    }
    // 159 of 272 at the time of writing.
    assert!(
        2 * probed >= joins,
        "only {probed} of {joins} plans with a join probed parts"
    );
}

#[test]
#[ignore = "M5: count of non-null values not implemented yet"]
fn test_random_plans_stream_their_sorts() {
    // The plans of `test_random_plans_stream_like_whole_steps`: some of
    // their sorts stream (sort morsels on their own), as checked there
    // against whole steps; the others sort the output of a step that
    // needs its whole input, or of a chain without a filter or a join.
    let mut rng = StdRng::seed_from_u64(SEED);
    let (mut sorts, mut streamed) = (0, 0);
    for _ in 0..PLANS {
        let Case {
            lf, file: _file, ..
        } = random_case(&mut rng);
        if !lf.explain().to_string().contains("SORT BY") {
            continue;
        }
        sorts += 1;
        let before = sorted_morsels();
        for &morsels in &TINY {
            let _ = collect_in(&lf.plan, OptimizeOptions::none(), morsels);
        }
        streamed += usize::from(sorted_morsels() > before);
    }
    // 57 of 316 at the time of writing: most sorts come right after the
    // source or another step.
    assert!(
        6 * streamed >= sorts,
        "only {streamed} of {sorts} plans with a sort sorted morsels"
    );
}

#[test]
#[ignore = "M5: count of non-null values not implemented yet"]
fn test_random_plans_stream_their_top_ks() {
    // The same for top-k, with every rule (a head of a sort is a top-k
    // too): many go through morsels; the others keep more rows than a
    // tiny morsel has and have no filter or join below them, or select
    // from the output of a step that needs its whole input.
    let mut rng = StdRng::seed_from_u64(SEED);
    let (mut tops, mut streamed) = (0, 0);
    for _ in 0..PLANS {
        let Case {
            lf, file: _file, ..
        } = random_case(&mut rng);
        let optimized = lf.explain_optimized_with(OptimizeOptions::default());
        if !optimized.unwrap_or_default().contains("TOP_K") {
            continue;
        }
        tops += 1;
        let before = top_k_morsels();
        for &morsels in &TINY {
            let _ = collect_in(&lf.plan, OptimizeOptions::default(), morsels);
        }
        streamed += usize::from(top_k_morsels() > before);
    }
    // 118 of 276 at the time of writing.
    assert!(
        3 * streamed >= tops,
        "only {streamed} of {tops} plans with a top-k selected in morsels"
    );
}
