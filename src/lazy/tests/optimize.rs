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
#[ignore = "M3: may_fail is cubic in the depth of float arithmetic"]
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
