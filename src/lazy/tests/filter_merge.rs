//! Filter merge: adjacent filters that cannot fail on values become one.
//! Plans are printed with this rule alone, so other rules do not change
//! the expected text; results are checked under every setting.

use super::{check_all_optimized, check_optimized, on_small_stack};
use crate::lazy::{LazyFrame, OptimizeOptions};
use crate::{DataFrame, RusticFramesError, Series, col, lit};

fn df() -> DataFrame {
    DataFrame::new(vec![
        Series::from("a", vec![Some(1i32), Some(2), None, Some(4), Some(5)]),
        Series::from(
            "b",
            vec![Some(0.5), None, Some(f64::NAN), Some(-0.0), Some(7.5)],
        ),
        Series::from("c", vec![Some("x"), Some("y"), Some("x"), None, Some("x")]),
        Series::from("z", vec![0i64, 3, 0, 2, 5]),
    ])
    .unwrap()
}

// The plan `lf` runs with filter merge alone.
fn merged(lf: &LazyFrame) -> String {
    lf.explain_optimized_with(OptimizeOptions::none().filter_merge(true))
        .unwrap()
}

// Asserts the merged plan's text, and that every setting gives `eager`.
#[track_caller]
fn assert_merged(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>, expected: &str) {
    assert_eq!(merged(lf), expected, "plan as built:\n{}", lf.explain());
    check_optimized(lf, eager);
}

#[test]
#[ignore = "M3: filter merge not implemented yet"]
fn test_two_filters_become_one_in_the_order_they_apply() {
    let df = df();
    assert_merged(
        &df.lazy()
            .filter(col("a").gt(lit(1)))
            .filter(col("b").lt(lit(5.0))),
        df.filter(col("a").gt(lit(1)))
            .and_then(|d| d.filter(col("b").lt(lit(5.0)))),
        "FILTER (a > 1) & (b < 5.0)\n  DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // Three filters: the lowest first, nulls and NaN dropped as before.
    assert_merged(
        &df.lazy()
            .filter(col("b").lt(lit(5.0)))
            .filter(col("c").eq(lit("x")))
            .filter(col("a").is_not_null()),
        df.filter(col("b").lt(lit(5.0)))
            .and_then(|d| d.filter(col("c").eq(lit("x"))))
            .and_then(|d| d.filter(col("a").is_not_null())),
        "FILTER ((b < 5.0) & (c == 'x')) & a is not null\n  DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // A predicate that is itself a conjunction joins the others' list.
    let p = col("a").gt(lit(1)) | col("c").eq(lit("y"));
    let q = col("b").gt(lit(0.0)) & !col("c").eq(lit("x"));
    assert_merged(
        &df.lazy().filter(p.clone()).filter(q.clone()),
        df.filter(p).and_then(|d| d.filter(q)),
        "FILTER (((a > 1) | (c == 'y')) & (b > 0.0)) & !(c == 'x')\n  \
         DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // Only adjacent filters: a select between them keeps them apart.
    let lf = df
        .lazy()
        .filter(col("a").gt(lit(1)))
        .select_exprs([col("a"), col("b")])
        .filter(col("b").lt(lit(5.0)));
    assert_merged(
        &lf,
        df.filter(col("a").gt(lit(1)))
            .and_then(|d| d.select_exprs([col("a"), col("b")]))
            .and_then(|d| d.filter(col("b").lt(lit(5.0)))),
        "FILTER b < 5.0\n  SELECT [a, b]\n    FILTER a > 1\n      DATAFRAME [a, b, c, z] (5 rows)\n",
    );
}

#[test]
#[ignore = "M3: filter merge not implemented yet"]
fn test_merged_filters_keep_every_dtype_and_edge_case() {
    // Over the fixture, its first row and no rows: every dtype, nulls,
    // NaN, -0.0, date formats.
    let p = col("f64").gt_eq(lit(0.0));
    let q = col("s").starts_with("PROMO") | col("b");
    let r = col("d").is_null().not();
    let lf = super::fixture()
        .lazy()
        .filter(p.clone())
        .filter(q.clone())
        .filter(r.clone());
    assert_eq!(
        merged(&lf),
        "FILTER ((f64 >= 0.0) & (s starts with 'PROMO' | b)) & !(d is null)\n  \
         DATAFRAME [i32, i64, u8, f32, f64, s, b, d] (8 rows)\n"
    );
    check_all_optimized(
        |df| {
            df.lazy()
                .filter(p.clone())
                .filter(q.clone())
                .filter(r.clone())
        },
        |df| {
            df.filter(p.clone())
                .and_then(|d| d.filter(q.clone()))
                .and_then(|d| d.filter(r.clone()))
        },
    );
    check_all_optimized(
        |df| {
            df.lazy()
                .filter(col("i32").is_in([3i64, -5]))
                .filter(col("f32").lt(lit(2.0)))
        },
        |df| {
            df.filter(col("i32").is_in([3i64, -5]))
                .and_then(|d| d.filter(col("f32").lt(lit(2.0))))
        },
    );
}

#[test]
#[ignore = "M3: filter merge not implemented yet"]
fn test_a_filter_that_may_fail_is_not_merged() {
    let df = df();
    // A filter with `%` is never merged: merged, it would also see the
    // rows the other filter removes, where its divisor may be zero (as
    // `7 % z` is below).
    let nonzero = col("z").neq(lit(0));
    let rem = (col("a") % lit(2)).eq(lit(0));
    let lf = df.lazy().filter(nonzero.clone()).filter(rem.clone());
    assert_merged(
        &lf,
        df.filter(nonzero.clone())
            .and_then(|d| d.filter(rem.clone())),
        "FILTER (a % 2) == 0\n  FILTER z != 0\n    DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    let by_z = (lit(7) % col("z")).eq(lit(1));
    let lf = df.lazy().filter(nonzero.clone()).filter(by_z.clone());
    let eager = df
        .filter(nonzero.clone())
        .and_then(|d| d.filter(by_z.clone()));
    assert!(eager.is_ok(), "{eager:?}");
    assert_merged(
        &lf,
        eager,
        "FILTER (7 % z) == 1\n  FILTER z != 0\n    DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // The fallible filter below, too.
    let lf = df.lazy().filter(by_z.clone()).filter(nonzero.clone());
    assert_merged(
        &lf,
        df.filter(by_z.clone())
            .and_then(|d| d.filter(nonzero.clone())),
        "FILTER z != 0\n  FILTER (7 % z) == 1\n    DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // Integer arithmetic may overflow: not merged. Float arithmetic and
    // true division cannot fail: merged.
    let int = (col("a") + lit(1)).gt(lit(2));
    let float = (col("b") * lit(2.0)).gt(lit(1.0));
    let div = (col("a") / col("z")).gt(lit(0.5));
    assert_merged(
        &df.lazy().filter(float.clone()).filter(int.clone()),
        df.filter(float.clone()).and_then(|d| d.filter(int.clone())),
        "FILTER (a + 1) > 2\n  FILTER (b * 2.0) > 1.0\n    DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    assert_merged(
        &df.lazy().filter(float.clone()).filter(div.clone()),
        df.filter(float.clone()).and_then(|d| d.filter(div.clone())),
        "FILTER ((b * 2.0) > 1.0) & ((a / z) > 0.5)\n  DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // Around a fallible filter, the infallible neighbours still merge.
    let lf = df
        .lazy()
        .filter(col("a").gt(lit(0)))
        .filter(nonzero.clone())
        .filter(rem.clone())
        .filter(col("b").gt(lit(0.0)))
        .filter(col("c").is_not_null());
    assert_merged(
        &lf,
        df.filter(col("a").gt(lit(0)))
            .and_then(|d| d.filter(nonzero.clone()))
            .and_then(|d| d.filter(rem.clone()))
            .and_then(|d| d.filter(col("b").gt(lit(0.0))))
            .and_then(|d| d.filter(col("c").is_not_null())),
        "FILTER (b > 0.0) & c is not null\n  FILTER (a % 2) == 0\n    \
         FILTER (a > 0) & (z != 0)\n      DATAFRAME [a, b, c, z] (5 rows)\n",
    );
    // An overflow in a filter is neither avoided nor added.
    {
        let df = DataFrame::new(vec![
            Series::from("a", vec![i32::MAX, 1, 2]),
            Series::from("b", vec![-1.0, 1.0, 2.0]),
        ])
        .unwrap();
        // The first filter removes the row that overflows in the second:
        // the plan as built does not fail, and neither may the optimized
        // one.
        let lf = df
            .lazy()
            .filter(col("b").gt(lit(0.0)))
            .filter((col("a") + lit(1)).gt(lit(0)));
        let eager = df
            .filter(col("b").gt(lit(0.0)))
            .and_then(|d| d.filter((col("a") + lit(1)).gt(lit(0))));
        assert!(eager.is_ok(), "{eager:?}");
        check_optimized(&lf, eager);
        // And the other way round, the overflow is raised at the same row.
        let lf = df
            .lazy()
            .filter((col("a") + lit(1)).gt(lit(0)))
            .filter(col("b").gt(lit(0.0)));
        let eager = df
            .filter((col("a") + lit(1)).gt(lit(0)))
            .and_then(|d| d.filter(col("b").gt(lit(0.0))));
        assert!(
            matches!(eager, Err(RusticFramesError::ArithmeticOverflow(_))),
            "{eager:?}"
        );
        check_optimized(&lf, eager);
    }
}

#[test]
#[ignore = "M3: filter merge not implemented yet"]
fn test_a_shared_filter_is_merged_once() {
    let df = df();
    let shared = df
        .lazy()
        .filter(col("a").gt(lit(1)))
        .filter(col("b").lt(lit(5.0)));
    let lf = LazyFrame::concat(&[shared.clone(), shared.filter(col("c").eq(lit("x")))]);
    let eager = || {
        let shared = df
            .filter(col("a").gt(lit(1)))?
            .filter(col("b").lt(lit(5.0)))?;
        let more = shared.filter(col("c").eq(lit("x")))?;
        DataFrame::concat(&[shared, more])
    };
    assert_merged(
        &lf,
        eager(),
        "CONCAT\n  FILTER (a > 1) & (b < 5.0)\n    DATAFRAME [a, b, c, z] (5 rows)\n  \
         FILTER ((a > 1) & (b < 5.0)) & (c == 'x')\n    DATAFRAME [a, b, c, z] (5 rows)\n",
    );
}

// The `n` filters `a > 0`, `a > 1`, ... over `df`.
fn chain(df: &DataFrame, n: usize) -> LazyFrame {
    let mut lf = df.lazy();
    for i in 0..n {
        lf = lf.filter(col("a").gt(lit(i64::try_from(i).unwrap() - 100_000)));
    }
    lf
}

#[test]
#[ignore = "M3: filter merge not implemented yet"]
fn test_a_merged_filter_chains_at_most_64_predicates() {
    let df = df();
    let lf = chain(&df, 65);
    let text = merged(&lf);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "{text}");
    // The lowest 64 in one filter, as a balanced tree (six levels of
    // `&`), the last one above it.
    assert_eq!(lines[0], "FILTER a > -99936");
    let lowest = lines[1];
    assert!(
        lowest.starts_with("  FILTER ((((((a > -100000) & (a > -99999)) & "),
        "{lowest}"
    );
    assert!(
        lowest.ends_with(" & ((a > -99938) & (a > -99937))))))"),
        "{lowest}"
    );
    assert_eq!(lowest.matches(" & ").count(), 63);
    assert_eq!(lines[2], "    DATAFRAME [a, b, c, z] (5 rows)");
    let eager = (0..65i64).try_fold(df.clone(), |d, i| d.filter(col("a").gt(lit(i - 100_000))));
    check_optimized(&lf, eager);
    // 64 merge into one.
    let text = merged(&chain(&df, 64));
    assert_eq!(text.lines().count(), 2, "{text}");
}

#[test]
#[ignore = "M3: filter merge not implemented yet"]
fn test_a_deep_filter_chain_merges_on_a_small_stack() {
    on_small_stack(|| {
        let df = df();
        let lf = chain(&df, 100_000);
        let want = df.filter(col("a").is_not_null()).unwrap();
        let o = OptimizeOptions::none().filter_merge(true);
        crate::test_util::assert_bit_identical(&lf.collect_with(o).unwrap(), &want);
        crate::test_util::assert_bit_identical(&lf.collect().unwrap(), &want);
        // 100_000 = 1_562 * 64 + 32 filters left.
        let text = lf.explain_optimized_with(o).unwrap();
        assert_eq!(text.lines().count(), 1_563 + 1);
        assert_eq!(text.lines().filter(|l| l.contains("FILTER")).count(), 1_563);
    });
}
