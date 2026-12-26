//! Streamed sorts and top-k against whole steps (see `streaming`): a sort
//! at the end of a pipeline sorts each morsel on its own, then merges the
//! morsels by their keys, then by morsel and row, and must give the eager
//! sort's rows in the eager sort's order (rows with equal keys in input
//! order), with its errors, on every pool. A top-k selects the first rows
//! of each morsel, then of those: the first rows of the eager sort.

use super::fixture;
use super::join::right_exprs;
use super::streaming::{
    assert_same_outcome, assert_streams_like_whole_steps, check, compare, forty_rows, overflowing,
    parquet_file,
};
use crate::lazy::stream::{Morsels, morsels_run, sorted_morsels, top_k_morsels};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::{DataFrame, RusticFramesError, Series, SortOptions, col, lit, read_parquet};

/// [`check`], and that some morsel was sorted on its own.
#[track_caller]
fn check_sorted(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    let before = sorted_morsels();
    check(lf, eager);
    assert!(
        sorted_morsels() > before,
        "no sort was streamed:\n{}",
        lf.explain()
    );
}

/// Every placement of missing values and NaN.
pub(super) fn every_sort_options() -> [SortOptions; 4] {
    let o = SortOptions::new();
    [
        o,
        o.nulls_last(false),
        o.nan_is_null(false),
        o.nulls_last(false).nan_is_null(false),
    ]
}

/// Sort keys over the fixture's columns: each dtype family on its own
/// (with nulls, NaN, -0.0 and ties), both ways, and several keys at once.
pub(super) const SORT_KEYS: [&[(&str, bool)]; 9] = [
    &[("i32", true)],
    &[("i64", false)],
    &[("f64", true)],
    &[("f32", false)],
    &[("s", true)],
    &[("b", false)],
    &[("d", true)],
    &[("s", true), ("f64", false)],
    &[("b", false), ("i64", true), ("u8", true)],
];

// Keeps every row of `forty_rows`, so that the chain under a sort streams.
pub(super) fn keep_all() -> crate::Expr {
    col("i64").is_null().or(col("i64").neq(lit(-12_345)))
}

#[test]
fn test_sorts_stream_like_eager() {
    // The fixture five times over: every key value is repeated, so equal
    // keys must keep their input order across morsels.
    let df = forty_rows();
    for by in SORT_KEYS {
        for options in every_sort_options() {
            check_sorted(
                &df.lazy()
                    .filter(keep_all())
                    .sort_by_columns_with(by, options),
                df.filter(keep_all())
                    .and_then(|f| f.sort_by_columns_with(by, options)),
            );
        }
    }
    // A filter that drops rows, and every row of some morsels.
    let keep = || col("i32").gt(lit(0)).or(col("s").eq(lit("b")));
    for by in SORT_KEYS {
        check_sorted(
            &df.lazy().filter(keep()).sort_by_columns(by),
            df.filter(keep()).and_then(|f| f.sort_by_columns(by)),
        );
    }
}

#[test]
fn test_sorts_over_one_row_or_none_stream_like_eager() {
    for df in [fixture().head(1), fixture().head(0)] {
        for by in SORT_KEYS {
            compare(
                &df.lazy().filter(keep_all()).sort_by_columns(by),
                df.filter(keep_all()).and_then(|f| f.sort_by_columns(by)),
            );
        }
    }
    // Every row filtered out.
    let df = forty_rows();
    check_sorted(
        &df.lazy().filter(lit(false)).sort_by_desc("i64"),
        df.filter(lit(false)).and_then(|f| f.sort_by_desc("i64")),
    );
}

#[test]
fn test_sorts_after_chains_and_joins_stream_like_eager() {
    let df = forty_rows();
    let exprs = || {
        [
            (col("i64") * lit(2)).alias("twice"),
            col("f64").is_null().alias("missing"),
        ]
    };
    check_sorted(
        &df.lazy()
            .filter(keep_all())
            .with_columns(exprs())
            .sort_by_columns(&[("missing", true), ("twice", false)]),
        df.filter(keep_all())
            .and_then(|f| f.with_columns(exprs()))
            .and_then(|f| f.sort_by_columns(&[("missing", true), ("twice", false)])),
    );
    // The rows of a join, whose morsels hold several rows per left row.
    let right = fixture().select(right_exprs()).unwrap();
    let lf = df
        .lazy()
        .join_left(&right.lazy(), "i32", "i32")
        .sort_by_columns(&[("s", false), ("i32", true)]);
    let eager = df
        .join_left(&right, "i32", "i32")
        .and_then(|f| f.sort_by_columns(&[("s", false), ("i32", true)]));
    check_sorted(&lf, eager);
    // A pipeline over the sorted rows.
    check_sorted(
        &df.lazy()
            .filter(keep_all())
            .sort_by_asc("f32")
            .filter(col("b"))
            .select([col("f32"), col("s")]),
        df.filter(keep_all())
            .and_then(|f| f.sort_by_asc("f32"))
            .and_then(|f| f.filter(col("b")))
            .and_then(|f| f.select([col("f32"), col("s")])),
    );
}

#[test]
fn test_streamed_sort_errors_are_the_eager_ones() {
    let df = overflowing();
    // A step under the sort fails in one morsel.
    let all = || col("c").gt(lit(0));
    let up = || [(col("a") + lit(1)).alias("up")];
    check(
        &df.lazy().filter(all()).with_columns(up()).sort_by_asc("up"),
        df.filter(all())
            .and_then(|f| f.with_columns(up()))
            .and_then(|f| f.sort_by_asc("up")),
    );
    // A key that does not exist, and no key at all.
    let df = forty_rows();
    let lf = df
        .lazy()
        .filter(keep_all())
        .sort_by_columns(&[("i32", true), ("nope", true)]);
    let eager = df
        .filter(keep_all())
        .and_then(|f| f.sort_by_columns(&[("i32", true), ("nope", true)]));
    assert!(eager.is_err());
    compare(&lf, eager);
    let lf = df.lazy().filter(keep_all()).sort_by_columns(&[]);
    let eager = df.filter(keep_all()).and_then(|f| f.sort_by_columns(&[]));
    assert!(eager.is_err());
    compare(&lf, eager);
}

#[test]
fn test_sorts_over_parquet_scans_stream_like_eager() {
    let written = forty_rows();
    for (group_rows, offset_index) in [(7, true), (13, false)] {
        let file = parquet_file(&written, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        for by in SORT_KEYS {
            check_sorted(
                &scan_parquet(path)
                    .unwrap()
                    .filter(keep_all())
                    .sort_by_columns(by),
                eager.filter(keep_all()).and_then(|f| f.sort_by_columns(by)),
            );
        }
    }
}

// `n` rows whose keys repeat a few values (with nulls and NaN), so that
// the merge cuts its input in the middle of runs of equal keys, and an
// `id` that shows the rows' order.
pub(super) fn many_ties(n: usize) -> DataFrame {
    DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from(
            "k",
            (0..n)
                .map(|i| (i % 11 != 0).then_some((i * 7 % 5) as i32))
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "v",
            (0..n)
                .map(|i| match i % 13 {
                    0 => None,
                    1 => Some(f64::NAN),
                    2 => Some(-0.0),
                    j => Some((j % 4) as f64),
                })
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "s",
            (0..n).map(|i| format!("k{}", i % 3)).collect::<Vec<_>>(),
        ),
    ])
    .unwrap()
}

#[test]
fn test_default_morsels_stream_large_sorts() {
    // 240,000 rows: four morsels of 65,536 rows at most, merged in three
    // parts, in memory and read from Parquet in row groups of 40,000.
    let n = 240_000;
    let df = many_ties(n);
    let keep = || (col("id") % lit(7)).neq(lit(3));
    let file = parquet_file(&df, 40_000, false);
    let sources = [
        df.lazy(),
        scan_parquet(file.path.to_str().unwrap()).unwrap(),
    ];
    let sorts: [(&[(&str, bool)], SortOptions); 3] = [
        (&[("k", true)], SortOptions::new()),
        (&[("v", false)], SortOptions::new().nan_is_null(false)),
        (
            &[("s", true), ("v", true)],
            SortOptions::new().nulls_last(false),
        ),
    ];
    for source in &sources {
        for (by, options) in sorts {
            let lf = source.filter(keep()).sort_by_columns_with(by, options);
            let (morsels, sorted) = (morsels_run(), sorted_morsels());
            let whole = assert_streams_like_whole_steps(
                &lf,
                OptimizeOptions::default(),
                &[Morsels::DEFAULT],
            );
            assert!(
                morsels_run() >= morsels + 4,
                "not streamed:\n{}",
                lf.explain()
            );
            assert!(
                sorted_morsels() >= sorted + 4,
                "not sorted:\n{}",
                lf.explain()
            );
            let eager = df
                .filter(keep())
                .and_then(|f| f.sort_by_columns_with(by, options));
            assert_same_outcome(&whole, &eager, "whole steps against eager", false);
        }
    }
}

// ---- top-k ----

/// [`check`], and that some morsel went through a streamed top-k.
#[track_caller]
fn check_top_k(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    let before = top_k_morsels();
    check(lf, eager);
    assert!(
        top_k_morsels() > before,
        "no top-k was streamed:\n{}",
        lf.explain()
    );
}

#[test]
fn test_top_ks_stream_like_eager() {
    // Ties straddle every `k`; some `k` keep fewer rows than a morsel has,
    // others more, or all of them.
    let df = forty_rows();
    for by in SORT_KEYS {
        for options in every_sort_options() {
            for k in [0, 2, 5, 41] {
                check_top_k(
                    &df.lazy().filter(keep_all()).top_k_with(by, k, options),
                    df.filter(keep_all())
                        .and_then(|f| f.top_k_with(by, k, options)),
                );
            }
        }
    }
    // The head of a sort, which the optimizer turns into a top-k.
    let keep = || col("i32").gt(lit(0)).or(col("s").eq(lit("b")));
    for by in SORT_KEYS {
        check_top_k(
            &df.lazy().filter(keep()).sort_by_columns(by).head(4),
            df.filter(keep())
                .and_then(|f| f.sort_by_columns(by))
                .map(|f| f.head(4)),
        );
    }
}

#[test]
fn test_top_ks_without_a_filter_stream_like_eager() {
    // A top-k keeps fewer rows than most morsels have: it streams over the
    // source's morsels, which are not copied.
    let df = forty_rows();
    for by in SORT_KEYS {
        for k in [0, 1, 2] {
            check_top_k(&df.lazy().top_k(by, k), df.top_k(by, k));
        }
    }
    // And more: it runs whole.
    compare(
        &df.lazy().top_k(&[("i32", true)], 3),
        df.top_k(&[("i32", true)], 3),
    );
    for df in [fixture().head(1), fixture().head(0)] {
        compare(
            &df.lazy().top_k(&[("f64", true)], 1),
            df.top_k(&[("f64", true)], 1),
        );
    }
}

#[test]
fn test_top_ks_after_chains_and_joins_stream_like_eager() {
    let df = forty_rows();
    let right = fixture().select(right_exprs()).unwrap();
    for k in [1, 7, 100] {
        let by: &[(&str, bool)] = &[("s", false), ("i32", true)];
        let lf = df
            .lazy()
            .join_left(&right.lazy(), "i32", "i32")
            .top_k(by, k);
        let eager = df
            .join_left(&right, "i32", "i32")
            .and_then(|f| f.top_k(by, k));
        check_top_k(&lf, eager);
        // A pipeline over the selected rows.
        check_top_k(
            &df.lazy()
                .filter(keep_all())
                .with_columns([(col("i64") * lit(2)).alias("twice")])
                .top_k(&[("twice", false)], k)
                .filter(col("b")),
            df.filter(keep_all())
                .and_then(|f| f.with_columns([(col("i64") * lit(2)).alias("twice")]))
                .and_then(|f| f.top_k(&[("twice", false)], k))
                .and_then(|f| f.filter(col("b"))),
        );
    }
}

#[test]
fn test_streamed_top_k_errors_are_the_eager_ones() {
    let df = overflowing();
    let all = || col("c").gt(lit(0));
    let up = || [(col("a") + lit(1)).alias("up")];
    check(
        &df.lazy()
            .filter(all())
            .with_columns(up())
            .top_k(&[("up", true)], 2),
        df.filter(all())
            .and_then(|f| f.with_columns(up()))
            .and_then(|f| f.top_k(&[("up", true)], 2)),
    );
    let df = forty_rows();
    for by in [&[("i32", true), ("nope", true)][..], &[]] {
        let lf = df.lazy().top_k(by, 2);
        let eager = df.top_k(by, 2);
        assert!(eager.is_err());
        compare(&lf, eager);
    }
}

#[test]
fn test_top_ks_over_parquet_scans_stream_like_eager() {
    let written = forty_rows();
    let file = parquet_file(&written, 7, true);
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    for by in SORT_KEYS {
        check_top_k(
            &scan_parquet(path).unwrap().filter(keep_all()).top_k(by, 3),
            eager.filter(keep_all()).and_then(|f| f.top_k(by, 3)),
        );
        check_top_k(
            &scan_parquet(path).unwrap().top_k(by, 1),
            eager.top_k(by, 1),
        );
    }
}

#[test]
fn test_default_morsels_stream_large_top_ks() {
    // 240,000 rows in four morsels, with and without a filter; `k` below
    // and above a morsel's rows.
    let n = 240_000;
    let df = many_ties(n);
    let keep = || (col("id") % lit(7)).neq(lit(3));
    let file = parquet_file(&df, 40_000, false);
    let sources = [
        df.lazy(),
        scan_parquet(file.path.to_str().unwrap()).unwrap(),
    ];
    let o = SortOptions::new();
    type Keys = &'static [(&'static str, bool)];
    let tops: [(Keys, usize, SortOptions); 2] = [
        (&[("v", false), ("k", true)], 1_000, o.nan_is_null(false)),
        (&[("s", false), ("k", true)], 100_000, o.nulls_last(false)),
    ];
    for source in &sources {
        for (by, k, options) in tops {
            for filtered in [false, true] {
                let lf = match filtered {
                    true => source.filter(keep()),
                    false => source.clone(),
                };
                let lf = lf.top_k_with(by, k, options);
                let (morsels, selected) = (morsels_run(), top_k_morsels());
                let whole = assert_streams_like_whole_steps(
                    &lf,
                    OptimizeOptions::default(),
                    &[Morsels::DEFAULT],
                );
                let eager = match filtered {
                    true => df.filter(keep()),
                    false => Ok(df.clone()),
                }
                .and_then(|f| f.top_k_with(by, k, options));
                assert_same_outcome(&whole, &eager, "whole steps against eager", false);
                // Without a filter, a `k` above a morsel's rows runs whole.
                if filtered || k < 65_536 {
                    assert!(
                        morsels_run() >= morsels + 4,
                        "not streamed:\n{}",
                        lf.explain()
                    );
                    assert!(
                        top_k_morsels() >= selected + 4,
                        "no top-k:\n{}",
                        lf.explain()
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "M4: merge of short runs not implemented yet"]
fn test_sort_of_a_selective_filter_streams_like_eager() {
    // Each morsel keeps a few thousand rows, fewer than the spacing of the
    // rows sampled to cut the merge into parts, and all together enough
    // rows to be merged in several parts.
    let n = 1_400_000_i64;
    let df = DataFrame::new(vec![Series::from(
        "k",
        (0..n).map(|i| (i * 7919) % 1000).collect::<Vec<_>>(),
    )])
    .unwrap();
    let keep = || col("k").lt(lit(100i64));
    let streamed = df
        .lazy()
        .filter(keep())
        .sort_by("k", true)
        .collect()
        .unwrap();
    let eager = df
        .filter(keep())
        .and_then(|f| f.sort_by("k", true))
        .unwrap();
    assert_eq!(streamed.shape().0, 140_000);
    assert_eq!(streamed, eager);
}
