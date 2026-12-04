//! Lazy against eager on random plans.
//!
//! Seeded random chains of one to six operations over random frames (every
//! dtype the operations support, with nulls, NaN, -0.0, repeated values,
//! zero and one row), each built lazily and replayed eagerly step by step.
//! Each operation is generated from the eager result so far, so most chains
//! are valid; a chain stops at its first eager error, and the lazy plan
//! must then fail with the same error. Valid chains must collect to the
//! eager result bit for bit, with `schema()` describing it.

use super::assert_schema_matches;
use crate::lazy::LazyFrame;
use crate::test_util::assert_bit_identical;
use crate::{
    AggExpr, AggOptions, DataFrame, Expr, GroupByOptions, JoinOptions, RusticFramesError, Series,
    SortOptions, col, lit, lit_date,
};
use arrow::array::Date32Array;
use arrow::datatypes::DataType;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

const PLANS: usize = 500;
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
        }
    }
}

const KINDS: usize = 9;

fn strs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}

fn pairs(by: &[(String, bool)]) -> Vec<(&str, bool)> {
    by.iter().map(|(n, asc)| (n.as_str(), *asc)).collect()
}

fn eager_step(df: &DataFrame, op: &Op) -> Result<DataFrame, RusticFramesError> {
    match op {
        Op::Filter(p) => df.filter(p.clone()),
        Op::Select(exprs) => df.select_exprs(exprs.iter().cloned()),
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
    }
}

fn lazy_step(lf: &LazyFrame, op: &Op) -> LazyFrame {
    match op {
        Op::Filter(p) => lf.filter(p.clone()),
        Op::Select(exprs) => lf.select_exprs(exprs.iter().cloned()),
        Op::WithColumns(exprs) => lf.with_columns(exprs.iter().cloned()),
        Op::Aggregate {
            keys,
            options,
            aggs,
        } => lf.group_by_with(&strs(keys), *options).agg(aggs.clone()),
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
    }
}

// ---- random data ----

const DTYPES: [DataType; 6] = [
    DataType::Int32,
    DataType::Int64,
    DataType::Float64,
    DataType::Utf8,
    DataType::Date32,
    DataType::Boolean,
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

fn random_column(rng: &mut StdRng, name: &str, dtype: &DataType, rows: usize) -> Series {
    match dtype {
        DataType::Int32 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| r.random_range(-3..=3i32)))
                .collect::<Vec<_>>(),
        ),
        DataType::Int64 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| r.random_range(-3..=3i64)))
                .collect::<Vec<_>>(),
        ),
        DataType::Float64 => Series::from(
            name,
            (0..rows)
                .map(|_| maybe(rng, |r| *pick(r, &FLOATS)))
                .collect::<Vec<_>>(),
        ),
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

fn is_int(t: &DataType) -> bool {
    t.is_integer()
}

fn is_float(t: &DataType) -> bool {
    t.is_floating()
}

fn is_numeric(t: &DataType) -> bool {
    is_int(t) || is_float(t)
}

// Names of `df`'s columns whose dtype satisfies `pred`.
fn columns(df: &DataFrame, pred: impl Fn(&DataType) -> bool) -> Vec<String> {
    df.columns()
        .iter()
        .filter(|s| pred(s.dtype()))
        .map(|s| s.name().to_string())
        .collect()
}

fn dtype_of(df: &DataFrame, name: &str) -> DataType {
    df.select(name).unwrap().dtype().clone()
}

fn lit_for(rng: &mut StdRng, float: bool) -> Expr {
    if float {
        lit(*pick(rng, &[0.0, -0.0, 1.5, -1.0, 2.0]))
    } else {
        lit(rng.random_range(-2..=3i64))
    }
}

// A numeric expression and whether its result is a float. Arithmetic
// keeps to one dtype: mixed numeric dtypes are a `TypeMismatch`.
fn numeric_expr(rng: &mut StdRng, df: &DataFrame) -> Option<(Expr, bool)> {
    let names = columns(df, is_numeric);
    if names.is_empty() {
        return None;
    }
    let c = pick(rng, &names).clone();
    let dtype = dtype_of(df, &c);
    let float = is_float(&dtype);
    let left = col(&c);
    let right = match rng.random_range(0..3) {
        0 => return Some((left, float)),
        1 => lit_for(rng, float),
        _ => {
            let same = columns(df, |t| *t == dtype);
            col(pick_name(rng, &same))
        }
    };
    Some(match rng.random_range(0..4) {
        0 => (left + right, float),
        1 => (left - right, float),
        2 => (left * right, float),
        _ => (left / right, true),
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
                if let Some((e, float)) = numeric_expr(rng, df) {
                    let l = lit_for(rng, float);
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
                if !names.is_empty() {
                    let c = col(pick_name(rng, &names));
                    let d = lit_date(1994, 8, rng.random_range(23..=27));
                    return comparison(rng, c, d);
                }
            }
            5 => {
                let names = columns(df, is_int);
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
    let numeric = columns(df, is_numeric);
    let ordered = columns(df, |t| is_numeric(t) || *t == DataType::Date32);
    let agg = match rng.random_range(0..5) {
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
        _ => AggExpr::count(),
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
        cols.push(random_column(rng, &name, &dtype_of(df, key), rows));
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
    let rows = df.shape().0;
    loop {
        return match rng.random_range(0..10) {
            0 | 1 => Op::Filter(predicate(rng, df)),
            2 => {
                let mut exprs: Vec<Expr> =
                    some_columns(rng, df, 4).iter().map(|n| col(n)).collect();
                if rng.random_bool(0.3) {
                    exprs.push(derived(rng, df, &format!("s{step}")));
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
            8 if rows <= 40 => {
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
            9 if rows <= 100 => Op::ConcatSelf(predicate(rng, df)),
            _ => continue,
        };
    }
}

// ---- the comparison ----

fn data_dependent(err: &RusticFramesError) -> bool {
    matches!(
        err,
        RusticFramesError::ArithmeticOverflow(_) | RusticFramesError::DivisionByZero
    )
}

fn fail(case: usize, lf: &LazyFrame, what: String) -> ! {
    panic!("plan {case} (seed {SEED:#x}): {what}\n{}", lf.explain())
}

// Lazy against eager for one chain; returns whether the chain was valid.
fn compare(case: usize, lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) -> bool {
    match (lf.collect(), eager) {
        (Ok(lazy), Ok(eager)) => {
            let checked = catch_unwind(AssertUnwindSafe(|| {
                assert_bit_identical(&lazy, &eager);
                assert_schema_matches(lf, &lazy);
            }));
            if checked.is_err() {
                fail(
                    case,
                    lf,
                    "lazy and eager results differ (see the panic above)".to_string(),
                );
            }
            true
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
                Ok(_) if data_dependent(&lazy) => {}
                other => fail(
                    case,
                    lf,
                    format!("collect error {lazy:?}, schema() {other:?}"),
                ),
            }
            false
        }
        (lazy, eager) => fail(case, lf, format!("lazy {lazy:?}, eager {eager:?}")),
    }
}

#[test]
fn test_random_plans_match_eager() {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut valid = 0;
    let mut valid_ops = [0usize; KINDS];
    for case in 0..PLANS {
        let source = random_frame(&mut rng);
        let mut lf = source.lazy();
        let mut eager = Ok(source);
        let mut kinds = Vec::new();
        for step in 0..rng.random_range(1..=6) {
            let Ok(df) = &eager else { break };
            let op = random_op(&mut rng, df, step);
            kinds.push(op.kind());
            lf = lazy_step(&lf, &op);
            eager = eager_step(df, &op);
        }
        if compare(case, &lf, eager) {
            valid += 1;
            for k in kinds {
                valid_ops[k] += 1;
            }
        }
    }
    // The generator must mostly build valid plans, using every operation,
    // or the test would compare little but errors.
    assert!(
        valid >= PLANS * 3 / 5,
        "only {valid} of {PLANS} plans are valid"
    );
    for (kind, n) in valid_ops.iter().enumerate() {
        assert!(*n >= 20, "operation {kind} is in only {n} valid plans");
    }
}
