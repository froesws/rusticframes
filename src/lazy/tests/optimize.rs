//! The optimizer's entry points: `OptimizeOptions`, `collect_with`,
//! `explain_optimized` and `explain_optimized_with`.

use super::{
    check_all_optimized, check_optimized, fixture, inputs, on_small_stack, optimize_options, within,
};
use crate::lazy::optimize::verify;
use crate::lazy::plan::LogicalPlan;
use crate::lazy::{LazyFrame, OptimizeOptions};
use crate::{AggExpr, DataFrame, Expr, RusticFramesError, Series, col, lit};
use std::sync::Arc;

// One plan per kind of node, over `df`, with its eager chain.
type Plan = (
    fn(&DataFrame) -> LazyFrame,
    fn(&DataFrame) -> Result<DataFrame, RusticFramesError>,
);

fn plans() -> Vec<Plan> {
    vec![
        (|df| df.lazy(), |df| Ok(df.clone())),
        (
            |df| df.lazy().filter(col("i32").gt(lit(0))),
            |df| df.filter(col("i32").gt(lit(0))),
        ),
        (
            |df| {
                df.lazy()
                    .select_exprs([col("f64"), (col("i64") * lit(3)).alias("x")])
            },
            |df| df.select_exprs([col("f64"), (col("i64") * lit(3)).alias("x")]),
        ),
        (
            |df| {
                df.lazy()
                    .with_columns([(col("i32") + lit(1)).alias("i32"), col("s").alias("t")])
            },
            |df| df.with_columns([(col("i32") + lit(1)).alias("i32"), col("s").alias("t")]),
        ),
        (
            |df| {
                df.lazy()
                    .group_by_columns(&["s", "b"])
                    .agg(&[AggExpr::sum("i64"), AggExpr::mean("f32")])
            },
            |df| {
                df.group_by_columns(&["s", "b"])?
                    .agg(&[AggExpr::sum("i64"), AggExpr::mean("f32")])
            },
        ),
        (
            |df| df.lazy().sort_by_columns(&[("f64", false), ("s", true)]),
            |df| df.sort_by_columns(&[("f64", false), ("s", true)]),
        ),
        (
            |df| df.lazy().top_k(&[("i32", true)], 3),
            |df| df.top_k(&[("i32", true)], 3),
        ),
        (
            |df| df.lazy().sort_by_desc("d").head(2),
            |df| Ok(df.sort_by_desc("d")?.head(2)),
        ),
        (
            |df| {
                let right = df.lazy().select_exprs([col("s"), col("f64").alias("g")]);
                df.lazy().join_left(&right, "s", "s")
            },
            |df| {
                let right = df.select_exprs([col("s"), col("f64").alias("g")])?;
                df.join_left(&right, "s", "s")
            },
        ),
        (
            |df| {
                let small = df.lazy().filter(col("b"));
                LazyFrame::concat(&[df.lazy(), small])
            },
            |df| DataFrame::concat(&[df.clone(), df.filter(col("b"))?]),
        ),
        (
            |df| {
                df.lazy()
                    .filter(col("f64").gt(lit(0.0)))
                    .select_exprs([col("s"), col("f64"), col("u8")])
                    .sort_by_asc("s")
                    .head(3)
                    .select_exprs([col("f64")])
            },
            |df| {
                df.filter(col("f64").gt(lit(0.0)))?
                    .select_exprs([col("s"), col("f64"), col("u8")])?
                    .sort_by_asc("s")?
                    .head(3)
                    .select_exprs([col("f64")])
            },
        ),
    ]
}

#[test]
fn test_options_default_turns_every_rewrite_on() {
    let all = OptimizeOptions::new();
    assert_eq!(all, OptimizeOptions::default());
    assert!(all.predicate_pushdown && all.filter_merge && all.top_k && all.projection_pushdown);
    let none = OptimizeOptions::none();
    assert!(
        !none.predicate_pushdown && !none.filter_merge && !none.top_k && !none.projection_pushdown
    );
    // Each builder sets its own field only.
    let only = |o: OptimizeOptions| {
        [
            o.predicate_pushdown,
            o.filter_merge,
            o.top_k,
            o.projection_pushdown,
        ]
    };
    assert_eq!(
        only(none.predicate_pushdown(true)),
        [true, false, false, false]
    );
    assert_eq!(only(none.filter_merge(true)), [false, true, false, false]);
    assert_eq!(only(none.top_k(true)), [false, false, true, false]);
    assert_eq!(
        only(none.projection_pushdown(true)),
        [false, false, false, true]
    );
    assert_eq!(only(all.top_k(false)), [true, true, false, true]);
    assert_eq!(
        all.predicate_pushdown(false)
            .filter_merge(false)
            .top_k(false)
            .projection_pushdown(false),
        none
    );
    assert_eq!(none.top_k(true).top_k(false), none);
}

#[test]
fn test_every_setting_collects_the_eager_result() {
    for (lazy, eager) in plans() {
        check_all_optimized(lazy, eager);
    }
    // Plans with two sources, one of them shared.
    let df = fixture();
    let shared = df.lazy().filter(col("i64").gt(lit(0)));
    let lf = shared.join_inner(&shared, "i32", "i32");
    let eager = df.filter(col("i64").gt(lit(0))).unwrap();
    check_optimized(&lf, eager.join_inner(&eager, "i32", "i32"));
    let lf = LazyFrame::concat(&[shared.clone(), shared.head(1)]);
    check_optimized(&lf, DataFrame::concat(&[eager.clone(), eager.head(1)]));
}

#[test]
fn test_collect_with_none_runs_the_plan_as_built() {
    for (lazy, eager) in plans() {
        for df in inputs() {
            let lf = lazy(&df);
            assert_eq!(
                lf.explain_optimized_with(OptimizeOptions::none()).unwrap(),
                lf.explain()
            );
            let out = lf.collect_with(OptimizeOptions::none());
            crate::test_util::assert_bit_identical(&out.unwrap(), &eager(&df).unwrap());
        }
    }
}

#[test]
fn test_explain_optimized_is_explain_when_no_rule_applies() {
    let df = fixture();
    let right = DataFrame::new(vec![
        Series::from("k", vec![3i32, 7]),
        Series::from("v", vec![0.5, 1.5]),
    ])
    .unwrap();
    // Every column is needed, no filter can move, no head follows a sort.
    let unchanged = [
        df.lazy(),
        df.lazy().filter(col("i32").gt(lit(0))),
        df.lazy().sort_by_asc("s"),
        df.lazy().top_k(&[("f64", false)], 2),
        df.lazy().head(4),
        df.lazy().with_columns([(col("f64") * lit(2.0)).alias("g")]),
        df.lazy()
            .join_inner(&right.lazy(), "i32", "k")
            .filter(col("v").gt(col("f64"))),
        LazyFrame::concat(&[df.lazy(), df.lazy().head(1)]),
    ];
    for lf in unchanged {
        assert_eq!(lf.explain_optimized().unwrap(), lf.explain());
        for o in optimize_options() {
            assert_eq!(lf.explain_optimized_with(o).unwrap(), lf.explain());
        }
    }
}

#[test]
fn test_invalid_plans_fail_with_the_schema_error() {
    let df = fixture();
    let invalid = [
        df.lazy().filter(col("nope").gt(lit(1))),
        df.lazy().filter(col("i32")),
        df.lazy().select_exprs([col("i32"), col("i32")]),
        df.lazy().sort_by_asc("s").head(2).select_exprs([col("x")]),
        df.lazy().group_by("nope").count(),
        df.lazy().join_inner(&df.lazy(), "i32", "s"),
        LazyFrame::concat(&[df.lazy(), df.lazy().select_exprs([col("i32")])]),
    ];
    for lf in invalid {
        let want = format!("{:?}", lf.schema().unwrap_err());
        assert_eq!(format!("{:?}", lf.collect().unwrap_err()), want);
        assert_eq!(format!("{:?}", lf.explain_optimized().unwrap_err()), want);
        let mut every = optimize_options();
        every.push(OptimizeOptions::none());
        for o in every {
            assert_eq!(format!("{:?}", lf.collect_with(o).unwrap_err()), want);
            assert_eq!(
                format!("{:?}", lf.explain_optimized_with(o).unwrap_err()),
                want
            );
        }
    }
}

#[test]
fn test_value_errors_are_the_eager_ones_under_every_setting() {
    let df = DataFrame::new(vec![
        Series::from("x", vec![1i32, i32::MAX, 3, 5]),
        Series::from("y", vec![2i32, 0, 1, 0]),
        Series::from("z", vec![0.5, 1.5, 2.5, 3.5]),
        Series::from("v", vec![1i64, i64::MAX, 3, 5]),
    ])
    .unwrap();
    let overflow = (col("x") + lit(1)).alias("w");
    let cases: Vec<(LazyFrame, Result<DataFrame, RusticFramesError>)> = vec![
        // An overflow in a column nobody reads, at a row a later filter
        // removes: still raised, with the same row index.
        (
            df.lazy()
                .with_columns([overflow.clone()])
                .filter(col("x").lt(lit(5)))
                .select_exprs([col("z")]),
            df.with_columns([overflow.clone()])
                .and_then(|d| d.filter(col("x").lt(lit(5)))),
        ),
        // A remainder by zero after a filter that would avoid it if it ran
        // first: still raised.
        (
            df.lazy()
                .filter((col("x") % col("y")).eq(lit(0)))
                .filter(col("y").neq(lit(0))),
            df.filter((col("x") % col("y")).eq(lit(0))),
        ),
        // An integer sum that overflows in a group a later filter removes.
        (
            df.lazy().group_by("y").sum("v").filter(col("y").eq(lit(2))),
            df.group_by("y").and_then(|g| g.sum("v")),
        ),
        // An overflow before a sort and head.
        (
            df.lazy()
                .select_exprs([overflow.clone(), col("z")])
                .sort_by_asc("z")
                .head(1),
            df.select_exprs([overflow, col("z")]),
        ),
    ];
    for (lf, eager) in cases {
        assert!(
            matches!(
                eager,
                Err(RusticFramesError::ArithmeticOverflow(_) | RusticFramesError::DivisionByZero)
            ),
            "{eager:?}"
        );
        check_optimized(&lf, eager);
    }
}

#[test]
fn test_deep_plans_optimize_on_a_small_stack() {
    on_small_stack(|| {
        let df = DataFrame::new(vec![
            Series::from("x", vec![3i32, 1, 2]),
            Series::from("y", vec![0.5, 1.5, 2.5]),
        ])
        .unwrap();
        // 100_000 nodes of every rewritable kind, collected with every
        // setting.
        let step = |lf: LazyFrame, i: usize| match i % 4 {
            0 => lf.head(10),
            1 => lf.filter(col("x").gt(lit(0))),
            2 => lf.select_exprs([col("x"), col("y")]),
            _ => lf.sort_by_asc("y"),
        };
        let mut lf = df.lazy();
        for i in 0..100_000 {
            lf = step(lf, i);
        }
        let want = df.sort_by_asc("y").unwrap();
        let mut every = optimize_options();
        every.push(OptimizeOptions::none());
        for o in every {
            crate::test_util::assert_bit_identical(&lf.collect_with(o).unwrap(), &want);
        }
        crate::test_util::assert_bit_identical(&lf.collect().unwrap(), &want);
        drop(lf);
        // explain_optimized() of a 4_000-node chain (the indentation grows
        // with the square of the depth).
        let mut lf = df.lazy();
        for i in 0..4_000 {
            lf = step(lf, i);
        }
        assert_eq!(
            lf.explain_optimized_with(OptimizeOptions::none()).unwrap(),
            lf.explain()
        );
        let text = lf.explain_optimized().unwrap();
        let last = text.lines().last().unwrap();
        assert_eq!(last.trim_start(), "DATAFRAME [x, y] (3 rows)");
        assert!(text.lines().count() <= 4_001);
    });
}

// The optimizer's last step: an optimized plan whose schema differs from
// the plan's, or that is invalid, is replaced by the plan as built (and
// fails a debug assertion, since it is a bug in a rule).
#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(expected = "the optimizer changed the plan's schema")
)]
fn test_verification_falls_back_to_the_plan_as_built() {
    let df = fixture();
    let plan = df.lazy().filter(col("i32").gt(lit(0))).plan;
    // Same schema: the optimized plan is kept.
    let same = df.lazy().filter(col("i64").gt(lit(0))).plan;
    assert!(Arc::ptr_eq(&verify(&plan, Arc::clone(&same)), &same));
    // An invalid one is not.
    let invalid = df.lazy().filter(col("nope")).plan;
    assert!(Arc::ptr_eq(&verify(&plan, invalid), &plan));
    // Nor one with other columns.
    let narrower: Vec<Expr> = vec![col("i32")];
    let other = df.lazy().select_exprs(narrower).plan;
    assert!(Arc::ptr_eq(&verify(&plan, other), &plan));
}

#[test]
fn test_classifying_deep_arithmetic_is_fast() {
    // `b + b + ... + b` over floats, 1 500 operators deep, cannot fail on
    // values, so the filter on `a` moves below it. In a debug build the
    // whole test takes about 4.5 s when each expression is classified in
    // one pass, and over two minutes per optimization when each `+`
    // evaluates the expression below it (cubic in the depth). Evaluating
    // the expression recurses over its depth: a large stack.
    within(std::time::Duration::from_secs(60), 64 << 20, || {
        const DEPTH: usize = 1500;
        let df = DataFrame::new(vec![
            Series::from("a", vec![1i32, 5, 3]),
            Series::from("b", vec![0.5, -0.0, f64::NAN]),
        ])
        .unwrap();
        let mut sum = col("b");
        for _ in 0..DEPTH {
            sum = sum + col("b");
        }
        let z = [sum.alias("z")];
        let lf = df
            .lazy()
            .with_columns(z.clone())
            .filter(col("a").gt(lit(1)));
        let plan = super::optimized(&lf, OptimizeOptions::default()).plan;
        let LogicalPlan::WithColumns { input, .. } = &*plan else {
            panic!("not a with_columns");
        };
        let LogicalPlan::Filter { input, .. } = &**input else {
            panic!("not a filter");
        };
        assert!(matches!(&**input, LogicalPlan::DataFrameScan { .. }));
        let eager = df
            .with_columns(z)
            .and_then(|d| d.filter(col("a").gt(lit(1))));
        crate::test_util::assert_bit_identical(&lf.collect().unwrap(), &eager.unwrap());
    });
}

// ---- the arithmetic classifier against direct evaluation ----

// The dtypes of the random frames below: integers (whose `+`, `-`, `*`
// overflow and whose `%` divides by zero), floats, and two that no
// arithmetic accepts.
const CLASSIFIED_DTYPES: [arrow::datatypes::DataType; 8] = {
    use arrow::datatypes::DataType::*;
    [
        Int32, Int64, UInt32, UInt64, Float32, Float64, Utf8, Boolean,
    ]
};

// A column of `dtype` with `rows` values, mostly the type's limits and
// small numbers, so that integer arithmetic overflows often.
fn extreme_column(
    rng: &mut rand::rngs::StdRng,
    name: &str,
    dtype: &arrow::datatypes::DataType,
    rows: usize,
) -> Series {
    use arrow::datatypes::DataType;
    use rand::RngExt;
    fn signed<T: From<i8> + Copy>(rng: &mut rand::rngs::StdRng, min: T, max: T) -> T {
        match rng.random_range(0..4) {
            0 => min,
            1 => max,
            _ => T::from(rng.random_range(-2..=3i8)),
        }
    }
    fn unsigned<T: From<u8> + Copy>(rng: &mut rand::rngs::StdRng, max: T) -> T {
        if rng.random_bool(0.4) {
            max
        } else {
            T::from(rng.random_range(0..=3u8))
        }
    }
    match dtype {
        DataType::Int32 => Series::from(
            name,
            (0..rows)
                .map(|_| signed(rng, i32::MIN, i32::MAX))
                .collect::<Vec<_>>(),
        ),
        DataType::Int64 => Series::from(
            name,
            (0..rows)
                .map(|_| signed(rng, i64::MIN, i64::MAX))
                .collect::<Vec<_>>(),
        ),
        DataType::UInt32 => Series::from(
            name,
            (0..rows)
                .map(|_| unsigned(rng, u32::MAX))
                .collect::<Vec<_>>(),
        ),
        DataType::UInt64 => Series::from(
            name,
            (0..rows)
                .map(|_| unsigned(rng, u64::MAX))
                .collect::<Vec<_>>(),
        ),
        DataType::Float32 => Series::from(
            name,
            (0..rows)
                .map(|_| [f32::MAX, -1.5, 0.0, f32::NAN][rng.random_range(0..4)])
                .collect::<Vec<_>>(),
        ),
        DataType::Float64 => Series::from(
            name,
            (0..rows)
                .map(|_| [f64::MAX, -1.5, 0.0, f64::NAN][rng.random_range(0..4)])
                .collect::<Vec<_>>(),
        ),
        DataType::Utf8 => Series::from(
            name,
            (0..rows)
                .map(|_| ["", "a"][rng.random_range(0..2)])
                .collect::<Vec<_>>(),
        ),
        DataType::Boolean => Series::from(
            name,
            (0..rows).map(|_| rng.random_bool(0.5)).collect::<Vec<_>>(),
        ),
        other => unreachable!("no generator for {other}"),
    }
}

// A random `+ - * % /` expression over the columns `home` and `others`,
// one to `depth` operators deep, with integer and float literals (some
// aliased, which evaluation still reads as literals), a few string
// literals, and aliased sub-expressions. `home` columns are picked more
// often than the others, so that many expressions have one dtype and the
// rest mix dtypes.
fn random_arithmetic(
    rng: &mut rand::rngs::StdRng,
    home: &[String],
    others: &[String],
    depth: usize,
) -> Expr {
    use rand::RngExt;
    let left = random_operand(rng, home, others, depth - 1);
    let right = random_operand(rng, home, others, depth - 1);
    let e = match rng.random_range(0..5) {
        0 => left + right,
        1 => left - right,
        2 => left * right,
        3 => left % right,
        _ => left / right,
    };
    if rng.random_bool(0.15) {
        e.alias("a")
    } else {
        e
    }
}

// An operand for [`random_arithmetic`]: a column, a literal, or up to
// `depth` operators.
fn random_operand(
    rng: &mut rand::rngs::StdRng,
    home: &[String],
    others: &[String],
    depth: usize,
) -> Expr {
    use rand::RngExt;
    if depth > 0 && rng.random_bool(0.6) {
        return random_arithmetic(rng, home, others, depth);
    }
    let int = |rng: &mut rand::rngs::StdRng| match rng.random_range(0..10) {
        0 => i64::MAX,
        1 => i64::MIN,
        _ => rng.random_range(-2..=3i64),
    };
    match rng.random_range(0..50) {
        0..=35 => col(&home[rng.random_range(0..home.len())]),
        36 | 37 => col(&others[rng.random_range(0..others.len())]),
        38..=42 => lit(int(rng)),
        43 | 44 => lit([0.0, -1.5, 2.0][rng.random_range(0..3)]),
        45..=47 => lit(int(rng)).alias("k"),
        48 => lit(1.5).alias("k"),
        _ => lit("a"),
    }
}

// `e`'s zero-row result as the classifier derives it, bottom up from its
// operands' results (as `may_fail` does for `+`, `-` and `*`); checks at
// every sub-expression it derives that the dtype is the one direct
// evaluation gives, or that both fail.
fn derive_checked(e: &Expr, zero: &DataFrame, checked: &mut usize) -> Option<Series> {
    use crate::lazy::optimize::analysis::{evaluate_over, operands};
    let args = operands(e)
        .into_iter()
        .flatten()
        .map(|o| derive_checked(o, zero, checked))
        .collect();
    let derived = evaluate_over(e, args, zero);
    let direct = e.evaluate(zero).ok();
    assert_eq!(
        derived.as_ref().map(|s| s.dtype().clone()),
        direct.as_ref().map(|s| s.dtype().clone()),
        "classifier and evaluation disagree on {e:?} over {zero:?}"
    );
    *checked += 1;
    derived
}

#[test]
fn test_the_arithmetic_classifier_agrees_with_evaluation() {
    // Random arithmetic over random frames: the classifier's bottom-up
    // pass (`operands` and `evaluate_over`, which copy `evaluate`'s rule
    // for literal operands) must derive, for every sub-expression, the
    // dtype `evaluate` gives on zero rows, or fail where it fails; and an
    // expression that evaluates on zero rows but fails on rows at the
    // limits of their types must be one `may_fail` reports.
    use crate::lazy::optimize::analysis::may_fail;
    use rand::{RngExt, SeedableRng};
    const FRAMES: usize = 120;
    const EXPRS: usize = 25;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x0C1A_55E5);
    let (mut checked, mut typed, mut mistyped, mut overflowed, mut flagged) = (0, 0, 0, 0, 0);
    for _ in 0..FRAMES {
        let mut dtypes: Vec<_> = (0..rng.random_range(2..=4))
            .map(|_| CLASSIFIED_DTYPES[rng.random_range(0..CLASSIFIED_DTYPES.len())].clone())
            .collect();
        // Mostly an integer home dtype: the one whose arithmetic fails.
        if rng.random_bool(0.6) {
            dtypes[0] = CLASSIFIED_DTYPES[rng.random_range(0..4)].clone();
        }
        let columns = dtypes
            .iter()
            .enumerate()
            .map(|(i, t)| extreme_column(&mut rng, &format!("c{i}"), t, 16))
            .collect();
        let extreme = DataFrame::new(columns).unwrap();
        let zero = extreme.head(0);
        let home_dtype = &dtypes[0];
        let (home, others): (Vec<String>, Vec<String>) = (0..dtypes.len())
            .map(|i| format!("c{i}"))
            .partition(|n| zero.select(n).unwrap().dtype() == home_dtype);
        let others = if others.is_empty() {
            home.clone()
        } else {
            others
        };
        for _ in 0..EXPRS {
            let e = random_arithmetic(&mut rng, &home, &others, 3);
            let typed_ok = derive_checked(&e, &zero, &mut checked).is_some();
            let fails = may_fail(&e, &zero);
            flagged += usize::from(fails);
            if !typed_ok {
                mistyped += 1;
                continue;
            }
            typed += 1;
            if e.evaluate(&extreme).is_err() {
                overflowed += 1;
                assert!(fails, "{e:?} fails on {extreme:?} but may_fail is false");
            }
        }
    }
    // The generator reaches every case.
    assert!(checked > 5 * FRAMES * EXPRS, "{checked} sub-expressions");
    assert!(typed > FRAMES * EXPRS / 8, "{typed} typed");
    assert!(mistyped > FRAMES * EXPRS / 4, "{mistyped} type errors");
    assert!(
        overflowed > FRAMES * EXPRS / 20,
        "{overflowed} value errors"
    );
    assert!(flagged > overflowed, "{flagged} flagged");
}

// One expression of every kind, each reading columns through its
// sub-expressions, with repeated and nested references.
fn one_expr_of_each_kind() -> Vec<Expr> {
    vec![
        col("a"),
        lit(1),
        col("a").alias("x"),
        col("a").alias("x").alias("y"),
        col("b") + col("a") * col("b"),
        (col("a") + lit(1)).gt(col("c").alias("z")),
        !col("m"),
        !(col("m") & col("n").is_null()),
        col("s").is_in(["p", "q"]),
        (col("a") - col("b")).is_in([1, 2]),
        col("a").is_null(),
        col("a").alias("x").is_not_null(),
        col("s").starts_with("PRO'MO"),
        col("t").alias("s").starts_with("x") | col("s").eq(lit("t")),
    ]
}

// The columns an expression reads: each once, in the order of the first
// reference, left operand before right, through every kind of expression.
#[test]
fn test_column_refs_of_every_kind_of_expression() {
    use crate::lazy::optimize::analysis::column_refs;
    let refs: Vec<Vec<String>> = one_expr_of_each_kind()
        .iter()
        .map(|e| column_refs(e).iter().map(|c| c.to_string()).collect())
        .collect();
    let want: Vec<Vec<&str>> = vec![
        vec!["a"],
        vec![],
        vec!["a"],
        vec!["a"],
        vec!["b", "a"],
        vec!["a", "c"],
        vec!["m"],
        vec!["m", "n"],
        vec!["s"],
        vec!["a", "b"],
        vec!["a"],
        vec!["a"],
        vec!["s"],
        vec!["t", "s"],
    ];
    assert_eq!(refs, want);
}

// Renaming the columns an expression reads changes only those names:
// aliases, literals, operators, `is_in` values and prefixes are kept.
#[test]
fn test_rename_columns_of_every_kind_of_expression() {
    use crate::lazy::optimize::analysis::rename_columns;
    let upper = |c: &Arc<str>| Arc::from(c.to_uppercase().as_str());
    let renamed: Vec<String> = one_expr_of_each_kind()
        .iter()
        .map(|e| rename_columns(e, &upper).to_string())
        .collect();
    let want = [
        "A",
        "1",
        "A AS x",
        "A AS x AS y",
        "B + (A * B)",
        "(A + 1) > (C AS z)",
        "!M",
        "!(M & N is null)",
        "S in ('p', 'q')",
        "(A - B) in (1, 2)",
        "A is null",
        "(A AS x) is not null",
        "S starts with 'PRO''MO'",
        "(T AS s) starts with 'x' | (S == 't')",
    ];
    assert_eq!(renamed, want);
    // The identity keeps every expression as it was.
    for e in one_expr_of_each_kind() {
        assert_eq!(rename_columns(&e, &|c| Arc::clone(c)), e);
    }
}
