//! Streamed joins against whole steps (see `streaming`): a join in a
//! pipeline builds on its right input once and probes it with each morsel
//! of its left one, and must give what the eager join gives over the whole
//! left input, bit for bit, with the eager join's errors, on every pool.

use super::join::{JOINS, KEYS, every_join_options, right_exprs, streamed_join_options};
use super::streaming::{
    TINY, assert_same_outcome, assert_streams_like_whole_steps, check, compare, forty_rows,
    overflowing, parquet_file,
};
use super::{fixture, on_small_stack};
use crate::dataframe::join::build::parts_probed;
use crate::lazy::execute::collect_in;
use crate::lazy::stream::{Morsels, morsels_run};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::{AggExpr, DataFrame, RusticFramesError, Series, col, lit, read_parquet};

/// [`check`], and that some join probed its build with a part of its left
/// input.
#[track_caller]
fn check_probed(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    let before = parts_probed();
    check(lf, eager);
    assert!(
        parts_probed() > before,
        "no join was streamed:\n{}",
        lf.explain()
    );
}

// Keeps every row of `forty_rows`, so that the chain under a join streams.
fn keep_all() -> crate::Expr {
    col("i64").is_null().or(col("i64").neq(lit(-12_345)))
}

#[test]
fn test_joins_stream_like_eager() {
    // Forty rows on the left, eight on the right: every join builds on its
    // right input, as the eager join does.
    let left = forty_rows();
    let right = fixture().select(right_exprs()).unwrap();
    for (left_on, right_on) in KEYS {
        for options in every_join_options() {
            for (how, lazy, eager) in JOINS {
                let lf = lazy(
                    &left.lazy().filter(keep_all()),
                    &right.lazy(),
                    left_on,
                    right_on,
                    options,
                );
                let want = left
                    .filter(keep_all())
                    .and_then(|l| eager(&l, &right, left_on, right_on, options));
                // An outer join sorted by its keys needs its whole inputs.
                if how == "outer" && options.sort_outer {
                    check(&lf, want);
                } else {
                    check_probed(&lf, want);
                }
            }
        }
    }
}

#[test]
fn test_joins_that_build_on_the_left_run_eagerly() {
    // A left input with less than half the right one's rows: the eager
    // join builds on the left side (the result is the same either way), so
    // the streamed chain holds the left rows back until its source ends,
    // then joins them whole, as building on the smaller side is cheaper.
    let left = fixture();
    let right = forty_rows().select(right_exprs()).unwrap();
    for (left_on, right_on) in KEYS {
        for (_, lazy, eager) in JOINS {
            let options = streamed_join_options();
            let lf = lazy(
                &left.lazy().filter(keep_all()),
                &right.lazy(),
                left_on,
                right_on,
                options,
            )
            .filter(col("i32").is_not_null());
            let want = left
                .filter(keep_all())
                .and_then(|l| eager(&l, &right, left_on, right_on, options))
                .and_then(|j| j.filter(col("i32").is_not_null()));
            check(&lf, want);
        }
    }
    // A filter that keeps few rows of a left input as long as the right
    // one: enough rows reach the join only after some morsels, or never.
    for kept in [lit(true), col("b"), col("i32").eq(lit(3)), lit(false)] {
        let full = forty_rows();
        for (_, lazy, eager) in JOINS {
            let lf = lazy(
                &full.lazy().filter(kept.clone()),
                &full.lazy().select(right_exprs()),
                &["i32"],
                &["i32"],
                streamed_join_options(),
            );
            let want = full.filter(kept.clone()).and_then(|l| {
                eager(
                    &l,
                    &full.select(right_exprs())?,
                    &["i32"],
                    &["i32"],
                    streamed_join_options(),
                )
            });
            compare(&lf, want);
        }
    }
}

#[test]
fn test_chains_through_joins_stream_like_eager() {
    // Steps before, between and after joins, outer joins whose unmatched
    // right rows go through the steps after them, and a group-by over the
    // joined rows.
    let left = forty_rows();
    let right = fixture().select(right_exprs()).unwrap();
    let other = fixture()
        .select([col("s").alias("t"), col("u8").alias("w")])
        .unwrap();
    for (_, lazy, eager) in JOINS {
        for (_, lazy2, eager2) in JOINS {
            let opts = streamed_join_options();
            let lf = lazy(
                &left
                    .lazy()
                    .filter(keep_all())
                    .select([col("i32"), col("s"), col("i64")]),
                &right.lazy().filter(col("rb").is_not_null()),
                &["i32"],
                &["i32"],
                opts,
            )
            .with_columns([(col("i64") * lit(2)).alias("x")])
            .filter(col("x").is_null().or(col("x").gt(lit(-1_000))));
            let lf = lazy2(&lf, &other.lazy(), &["s"], &["t"], opts)
                .with_columns([col("w").is_null().alias("lone")]);
            let want = || {
                left.filter(keep_all())
                    .and_then(|l| l.select([col("i32"), col("s"), col("i64")]))
                    .and_then(|l| {
                        eager(
                            &l,
                            &right.filter(col("rb").is_not_null())?,
                            &["i32"],
                            &["i32"],
                            opts,
                        )
                    })
                    .and_then(|j| j.with_columns([(col("i64") * lit(2)).alias("x")]))
                    .and_then(|j| j.filter(col("x").is_null().or(col("x").gt(lit(-1_000)))))
                    .and_then(|j| eager2(&j, &other, &["s"], &["t"], opts))
                    .and_then(|j| j.with_columns([col("w").is_null().alias("lone")]))
            };
            check_probed(&lf, want());
            let aggs = [
                AggExpr::size().alias("n"),
                AggExpr::sum("x").alias("sx"),
                AggExpr::min("w").alias("mw"),
            ];
            let grouped = lf.group_by("lone").agg(&aggs);
            let want = want().and_then(|j| j.group_by("lone")?.agg(&aggs));
            check_probed(&grouped, want);
        }
    }
}

#[test]
fn test_streamed_join_errors_are_the_eager_chains() {
    let df = overflowing();
    let right = DataFrame::new(vec![
        Series::from("k", vec![0i32, 1, 7]),
        Series::from("r", vec![i32::MAX, 1, 2]),
    ])
    .unwrap();
    let up = |c: &str| (col(c) + lit(1)).alias("up");
    let keep = || col("c").gt(lit(0));
    for (_, lazy, eager) in JOINS {
        let opts = streamed_join_options();
        // A step after the join fails on a joined row (`r` of key 0), on
        // the unmatched right row of an outer join (key 7: `r + 1` is
        // fine, `a` is null), or on a left row before the join.
        for step in [up("r"), up("a")] {
            let lf = lazy(
                &df.lazy().filter(keep()),
                &right.lazy(),
                &["a"],
                &["k"],
                opts,
            )
            .with_columns([step.clone()]);
            let want = df
                .filter(keep())
                .and_then(|l| eager(&l, &right, &["a"], &["k"], opts))
                .and_then(|j| j.with_columns([step.clone()]));
            check(&lf, want);
        }
        let lf = lazy(
            &df.lazy().filter(keep()).with_columns([up("a")]),
            &right.lazy(),
            &["c"],
            &["k"],
            opts,
        );
        let want = df
            .filter(keep())
            .and_then(|l| l.with_columns([up("a")]))
            .and_then(|l| eager(&l, &right, &["c"], &["k"], opts));
        check(&lf, want);
        // The right input fails, and so does the left one: the left one's
        // error comes first, as in the eager chain.
        let bad_right = right.lazy().with_columns([up("r")]);
        for left in [
            df.lazy().filter(keep()),
            df.lazy().filter(keep()).with_columns([up("a")]),
        ] {
            let lf = lazy(&left, &bad_right, &["c"], &["k"], opts);
            let want = left.collect_with(OptimizeOptions::none().streaming(false));
            let want = want.and_then(|l| {
                let r = right.with_columns([up("r")])?;
                eager(&l, &r, &["c"], &["k"], opts)
            });
            compare(&lf, want);
        }
    }
    // An outer join's key column takes the left key's dtype: a right key
    // above `i64::MAX` cannot be cast to it, matched or not.
    let left = DataFrame::new(vec![Series::from("k", (0..20i64).collect::<Vec<_>>())]).unwrap();
    let right = DataFrame::new(vec![Series::from("k", vec![3u64, 1 << 63])]).unwrap();
    let lf = left.lazy().filter(col("k").gt_eq(lit(0))).join_outer_with(
        &right.lazy(),
        &["k"],
        &["k"],
        streamed_join_options(),
    );
    let want = left
        .filter(col("k").gt_eq(lit(0)))
        .and_then(|l| l.join_outer_with(&right, &["k"], &["k"], streamed_join_options()));
    assert!(want.is_err());
    check(&lf, want);
}

#[test]
fn test_joins_over_parquet_scans_stream_like_eager() {
    let written = forty_rows();
    for (group_rows, offset_index) in [(7, true), (13, false)] {
        let file = parquet_file(&written, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        let scan = || scan_parquet(path).unwrap();
        // Both sides scans, the right one filtered and joined itself (with
        // fewer rows than twice the left one's, so that the joins stream).
        let few = || col("i32").eq(lit(3));
        let right = scan().filter(col("b")).select(right_exprs()).join_left(
            &scan().filter(few()).select([col("s").alias("t")]),
            "s",
            "t",
        );
        let eager_right = eager
            .filter(col("b"))
            .and_then(|r| r.select(right_exprs()))
            .and_then(|r| {
                r.join_left(
                    &eager.filter(few())?.select([col("s").alias("t")])?,
                    "s",
                    "t",
                )
            });
        for (_, lazy, join) in JOINS {
            let opts = streamed_join_options();
            let lf = lazy(
                &scan().filter(col("i32").gt(lit(-3))),
                &right,
                &["i32", "s"],
                &["i32", "s"],
                opts,
            );
            let want = eager.filter(col("i32").gt(lit(-3))).and_then(|l| {
                join(
                    &l,
                    eager_right.as_ref().unwrap(),
                    &["i32", "s"],
                    &["i32", "s"],
                    opts,
                )
            });
            check_probed(&lf, want);
        }
    }
}

#[test]
fn test_default_morsels_stream_large_joins() {
    // 150,000 rows joined with 1,000 on keys that repeat on both sides,
    // in memory and read in row groups of 40,000.
    let n = 150_000;
    let left = DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from("k", (0..n).map(|i| i * 7 % 1_300).collect::<Vec<_>>()),
        Series::from(
            "v",
            (0..n)
                .map(|i| (i % 9 != 0).then_some(i as f64 / 7.0))
                .collect::<Vec<_>>(),
        ),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", (0..1_000).map(|i: i32| i % 800).collect::<Vec<_>>()),
        Series::from("r", (0..1_000).map(|i| format!("r{i}")).collect::<Vec<_>>()),
    ])
    .unwrap();
    let file = parquet_file(&left, 40_000, true);
    let sources = [
        left.lazy(),
        scan_parquet(file.path.to_str().unwrap()).unwrap(),
    ];
    for source in sources {
        for (_, lazy, eager) in JOINS {
            let opts = streamed_join_options();
            let keep = || (col("id") % lit(3)).neq(lit(0));
            let lf = lazy(
                &source.clone().filter(keep()),
                &right.lazy(),
                &["k"],
                &["k"],
                opts,
            )
            .with_columns([(col("v") * lit(2.0)).alias("w")]);
            let want = left
                .filter(keep())
                .and_then(|l| eager(&l, &right, &["k"], &["k"], opts))
                .and_then(|j| j.with_columns([(col("v") * lit(2.0)).alias("w")]));
            let (morsels, probed) = (morsels_run(), parts_probed());
            let whole = assert_streams_like_whole_steps(
                &lf,
                OptimizeOptions::default(),
                &[Morsels::DEFAULT],
            );
            assert!(
                morsels_run() >= morsels + 3,
                "not streamed:\n{}",
                lf.explain()
            );
            assert!(
                parts_probed() >= probed + 3,
                "not probed:\n{}",
                lf.explain()
            );
            assert_same_outcome(&whole, &want, "whole steps against eager", false);
            assert_same_outcome(&lf.collect(), &whole, "collect against whole steps", false);
        }
    }
}

#[test]
fn test_deeply_nested_joins_stream_on_a_small_stack() {
    // Each join's right input is a pipeline with a join of its own, 200
    // deep.
    on_small_stack(|| {
        let df = DataFrame::new(vec![Series::from("k", (0..20i64).collect::<Vec<_>>())]).unwrap();
        let mut lf = df.lazy();
        for _ in 0..200 {
            lf =
                df.lazy()
                    .filter(col("k").gt(lit(-1)))
                    .join_inner(&lf.select([col("k")]), "k", "k");
        }
        let morsels = Morsels {
            rows: 7,
            chunk_rows: 1,
        };
        for options in [OptimizeOptions::none(), OptimizeOptions::default()] {
            let out = collect_in(&lf.plan, options, morsels).unwrap();
            assert_eq!(out, df);
        }
    });
}

#[test]
fn test_streamed_joins_in_tiny_morsels_on_every_pool() {
    // The same plan in every tiny morsel size, on every pool: the joins'
    // decisions (build on the right, or hold the left rows back) depend
    // only on the data.
    let left = forty_rows();
    for right_rows in [4, 8, 30, 79, 81] {
        let right = DataFrame::concat(&vec![fixture(); 11])
            .unwrap()
            .head(right_rows)
            .select(right_exprs())
            .unwrap();
        for (_, lazy, _) in JOINS {
            let lf = lazy(
                &left.lazy().filter(col("b").or(col("b").is_null())),
                &right.lazy(),
                &["s"],
                &["s"],
                streamed_join_options(),
            )
            .group_by("s")
            .agg(&[AggExpr::size().alias("n"), AggExpr::sum("f64").alias("t")]);
            for options in [OptimizeOptions::none(), OptimizeOptions::default()] {
                assert_streams_like_whole_steps(&lf, options, &TINY).unwrap();
            }
        }
    }
}

#[test]
fn test_failing_join_inputs_give_the_eager_chains_error() {
    // The left input fails (under a sort, or in a corrupt Parquet scan),
    // and so does the right one: the left one's error, which the eager
    // chain meets first; or only the right one fails.
    let df = overflowing();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1i32, 2, 3]),
        Series::from("r", vec![i32::MAX, 1, 2]),
    ])
    .unwrap();
    let up = |c: &str| (col(c) + lit(1)).alias("up");
    let bad_right = || {
        right
            .lazy()
            .filter(col("k").gt(lit(0)))
            .with_columns([up("r")])
    };
    let lefts = [
        df.lazy()
            .sort_by("c", true)
            .filter(col("c").gt(lit(0)))
            .with_columns([up("a")]),
        df.lazy().sort_by("c", true).filter(col("c").gt(lit(0))),
    ];
    for left in lefts {
        for (_, lazy, _) in JOINS {
            let lf = lazy(&left, &bad_right(), &["c"], &["k"], streamed_join_options())
                .filter(col("k").is_null().not());
            let whole = lf.collect_with(OptimizeOptions::none().streaming(false));
            assert!(whole.is_err());
            compare(&lf, whole);
        }
    }
    let file = parquet_file(&forty_rows(), 7, true);
    let path = file.path.to_str().unwrap();
    // A page of the first row group cannot be decoded.
    let mut bytes = std::fs::read(path).unwrap();
    bytes[4..12].fill(0xFF);
    std::fs::write(path, bytes).unwrap();
    let rights = [
        bad_right().select([col("k").alias("i32"), col("up")]),
        right.lazy().select([col("k").alias("i32")]),
    ];
    for right in rights {
        for (_, lazy, _) in JOINS {
            let left = scan_parquet(path).unwrap().filter(col("i32").gt(lit(-3)));
            let lf = lazy(&left, &right, &["i32"], &["i32"], streamed_join_options());
            let whole = lf.collect_with(OptimizeOptions::none().streaming(false));
            assert!(
                matches!(whole, Err(RusticFramesError::Arrow(_))),
                "{whole:?}"
            );
            compare(&lf, whole);
        }
    }
}

#[test]
fn test_sorted_outer_joins_over_streamed_chains_come_in_pandas_order() {
    // The keys and the row numbers pandas 3.0.3 gives for
    // `l.merge(r, on="k", how="outer")`, in every size of morsels, in memory
    // and over scans; the steps under the join and after it stream.
    let left = DataFrame::new(vec![
        Series::from("k", vec![Some(3i32), None, Some(1), Some(2), Some(1)]),
        Series::from("l", vec![0i64, 1, 2, 3, 4]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![Some(4i32), Some(1), Some(0), None, Some(1)]),
        Series::from("r", vec![0i64, 1, 2, 3, 4]),
    ])
    .unwrap();
    let (n, k) = (None, Some);
    let want = DataFrame::new(vec![
        Series::from(
            "k",
            vec![k(0i32), k(1), k(1), k(1), k(1), k(2), k(3), k(4), n],
        ),
        Series::from(
            "l",
            vec![
                None,
                Some(2i64),
                Some(2),
                Some(4),
                Some(4),
                Some(3),
                Some(0),
                None,
                Some(1),
            ],
        ),
        Series::from(
            "r",
            vec![
                Some(2i64),
                Some(1),
                Some(4),
                Some(1),
                Some(4),
                None,
                None,
                Some(0),
                Some(3),
            ],
        ),
    ])
    .unwrap();
    let files = [parquet_file(&left, 2, true), parquet_file(&right, 3, true)];
    let scan = |i: usize| scan_parquet(files[i].path.to_str().unwrap()).unwrap();
    let keep = || col("k").is_null().or(col("k").gt(lit(-1)));
    for (l, r) in [(left.lazy(), right.lazy()), (scan(0), scan(1))] {
        let joined = l.filter(keep()).join_outer(&r.filter(keep()), "k", "k");
        check(&joined, Ok(want.clone()));
        for n in [1, 4, 20] {
            check(&joined.head(n), Ok(want.head(n)));
        }
        let after = joined.filter(col("l").is_not_null()).select([col("r")]);
        check(
            &after,
            want.filter(col("l").is_not_null())
                .and_then(|f| f.select([col("r")])),
        );
    }
}
