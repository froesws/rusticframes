//! The top-k rewrites: a head of a sort becomes a top-k, and heads fold
//! into the head or top-k below them. Plans are printed with this rule
//! alone, unless a test is about rules working together; results are
//! checked under every setting.

use super::top_k::{big, every_sort_options};
use super::{check_all_optimized, check_optimized, on_small_stack};
use crate::lazy::{LazyFrame, OptimizeOptions};
use crate::{DataFrame, RusticFramesError, Series, col, lit};

fn df() -> DataFrame {
    DataFrame::new(vec![
        Series::from("a", vec![Some(3i32), None, Some(1), Some(3), Some(2)]),
        Series::from(
            "b",
            vec![Some(0.5), Some(f64::NAN), None, Some(-0.0), Some(0.0)],
        ),
    ])
    .unwrap()
}

const DF: &str = "DATAFRAME [a, b] (5 rows)";

// The plan `lf` runs with the top-k rewrites alone.
fn rewritten(lf: &LazyFrame) -> String {
    lf.explain_optimized_with(OptimizeOptions::none().top_k(true))
        .unwrap()
}

// Asserts the rewritten plan's text, and that every setting gives `eager`.
#[track_caller]
fn assert_rewritten(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>, expected: &str) {
    assert_eq!(rewritten(lf), expected, "plan as built:\n{}", lf.explain());
    check_optimized(lf, eager);
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_a_head_of_a_sort_becomes_a_top_k() {
    let df = df();
    assert_rewritten(
        &df.lazy().sort_by_desc("a").head(2),
        df.sort_by_desc("a").map(|d| d.head(2)),
        &format!("TOP_K 2 BY [a DESC]\n  {DF}\n"),
    );
    // Options and several keys are kept.
    let by = [("b", true), ("a", false)];
    for options in every_sort_options() {
        let lf = df.lazy().sort_by_columns_with(&by, options).head(3);
        let eager = df.sort_by_columns_with(&by, options).map(|d| d.head(3));
        let top = df.lazy().top_k_with(&by, 3, options);
        let expected = top.explain();
        assert!(expected.starts_with("TOP_K 3 BY [b ASC, a DESC]"));
        assert_rewritten(&lf, eager, &expected);
    }
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_every_k_and_sort_option_gives_the_head_of_the_sort() {
    // 80 rows, so the top-k takes both of its paths (selection for a small
    // k, a full sort above), with ties, nulls and NaN in the keys.
    let big = big();
    let bys: [&[(&str, bool)]; 4] = [
        &[("i32", false)],
        &[("f64", true)],
        &[("s", true), ("d", false)],
        &[("b", false), ("u8", true), ("f32", false)],
    ];
    for by in bys {
        for options in every_sort_options() {
            for k in [0, 1, 5, 9, 10, 11, 79, 80, 81, 1000] {
                let lf = big.lazy().sort_by_columns_with(by, options).head(k);
                assert!(rewritten(&lf).starts_with(&format!("TOP_K {k} BY")));
                check_optimized(
                    &lf,
                    big.sort_by_columns_with(by, options).map(|d| d.head(k)),
                );
            }
            check_all_optimized(
                |df| df.lazy().sort_by_columns_with(by, options).head(2),
                |df| df.sort_by_columns_with(by, options).map(|d| d.head(2)),
            );
        }
    }
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_heads_fold_into_the_smaller_one() {
    let df = df();
    for (n, m) in [(3, 2), (2, 3), (4, 4), (0, 3), (3, 0), (10, 7)] {
        assert_rewritten(
            &df.lazy().head(m).head(n),
            Ok(df.head(m).head(n)),
            &format!("HEAD {}\n  {DF}\n", n.min(m)),
        );
    }
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_a_head_of_a_top_k_folds_into_it() {
    let df = df();
    let by = [("a", true), ("b", false)];
    for (n, k) in [(3, 2), (2, 3), (0, 4), (4, 0), (9, 9)] {
        let lf = df.lazy().top_k(&by, k).head(n);
        let eager = df.top_k(&by, k).map(|d| d.head(n));
        let expected = format!("TOP_K {} BY [a ASC, b DESC]\n  {DF}\n", n.min(k));
        assert_rewritten(&lf, eager, &expected);
    }
    // A chain of heads over a sort becomes one top-k.
    let lf = df.lazy().sort_by_asc("b").head(4).head(2).head(3);
    let eager = df.sort_by_asc("b").map(|d| d.head(4).head(2).head(3));
    assert_rewritten(&lf, eager, &format!("TOP_K 2 BY [b ASC]\n  {DF}\n"));
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_a_sort_used_elsewhere_stays_for_that_use() {
    let df = df();
    let sorted = df.lazy().sort_by_asc("a");
    let lf = LazyFrame::concat(&[sorted.head(2), sorted.clone(), sorted.head(1)]);
    let eager_sorted = df.sort_by_asc("a").unwrap();
    let eager = DataFrame::concat(&[
        eager_sorted.head(2),
        eager_sorted.clone(),
        eager_sorted.head(1),
    ]);
    assert_rewritten(
        &lf,
        eager,
        &format!(
            "CONCAT\n  TOP_K 2 BY [a ASC]\n    {DF}\n  SORT BY [a ASC]\n    {DF}\n  \
             TOP_K 1 BY [a ASC]\n    {DF}\n"
        ),
    );
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_a_step_between_the_sort_and_the_head_stops_the_rewrite() {
    let df = df();
    let p = col("b").gt(lit(0.0));
    // With the rule alone, nothing moves the filter.
    let lf = df.lazy().sort_by_asc("a").filter(p.clone()).head(2);
    let eager = df
        .sort_by_asc("a")
        .and_then(|d| d.filter(p.clone()))
        .map(|d| d.head(2));
    assert_rewritten(
        &lf,
        eager,
        &format!("HEAD 2\n  FILTER b > 0.0\n    SORT BY [a ASC]\n      {DF}\n"),
    );
    // With every rule, predicate pushdown moves it below the sort first.
    assert_eq!(
        lf.explain_optimized().unwrap(),
        format!("TOP_K 2 BY [a ASC]\n  FILTER b > 0.0\n    {DF}\n")
    );
    // A select that only lists the columns again is removed by projection
    // pushdown, and the head then sits on the sort.
    let lf = df
        .lazy()
        .sort_by_desc("b")
        .select_exprs([col("a"), col("b")])
        .head(3);
    let eager = df
        .sort_by_desc("b")
        .and_then(|d| d.select_exprs([col("a"), col("b")]))
        .map(|d| d.head(3));
    assert_rewritten(
        &lf,
        eager,
        &format!("HEAD 3\n  SELECT [a, b]\n    SORT BY [b DESC]\n      {DF}\n"),
    );
    assert_eq!(
        lf.explain_optimized().unwrap(),
        format!("TOP_K 3 BY [b DESC]\n  {DF}\n")
    );
}

#[test]
#[ignore = "M3: top-k rewrites not implemented yet"]
fn test_a_deep_chain_of_heads_folds_in_one_pass_on_a_small_stack() {
    on_small_stack(|| {
        let df = df();
        // 100_000 heads, the smallest in the middle.
        let mut lf = df.lazy();
        for i in 0..100_000usize {
            lf = lf.head(if i == 50_000 { 3 } else { 10 + i % 7 });
        }
        let only = OptimizeOptions::none().top_k(true);
        // `explain` of a deep chain is quadratic: look at the plan itself.
        assert_eq!(short_explain(&lf, only), format!("HEAD 3\n  {DF}\n"));
        let want = df.head(3);
        for o in [OptimizeOptions::default(), only, OptimizeOptions::none()] {
            crate::test_util::assert_bit_identical(&lf.collect_with(o).unwrap(), &want);
        }
        // Over a sort: one top-k.
        let mut lf = df.lazy().sort_by_desc("a");
        for i in 0..100_000usize {
            lf = lf.head(10 + i % 7);
        }
        assert_eq!(
            short_explain(&lf, only),
            format!("TOP_K 10 BY [a DESC]\n  {DF}\n")
        );
        let want = df.sort_by_desc("a").unwrap();
        crate::test_util::assert_bit_identical(&lf.collect().unwrap(), &want);
    });
}

// The plan `lf` runs under `options`, printed when it has at most two
// nodes (`explain` of a deep chain is quadratic); a placeholder otherwise.
fn short_explain(lf: &LazyFrame, options: OptimizeOptions) -> String {
    let optimized = super::optimized(lf, options);
    let mut depth = 0;
    let mut node = &optimized.plan;
    while let [input] = node.inputs()[..] {
        depth += 1;
        if depth > 1 {
            return "a chain of more than two nodes".to_string();
        }
        node = input;
    }
    optimized.explain()
}
