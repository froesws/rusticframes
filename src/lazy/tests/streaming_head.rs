//! Streamed heads against whole steps (see `streaming`): a head at the end
//! of a pipeline keeps the first rows of its morsels in order, and stops
//! running morsels, and reading its Parquet scan, once it has them, unless
//! a step under it can fail on values: then every morsel runs, so the
//! error is the eager chain's.

use super::fixture;
use super::join::{right_exprs, streamed_join_options};
use super::streaming::{
    TINY, assert_same_outcome, assert_streams_like_whole_steps, check, compare, forty_rows,
    on_each_pool, overflowing, parquet_file,
};
use super::streaming_sort::keep_all;
use crate::lazy::execute::collect_in;
use crate::lazy::stream::{Morsels, morsels_run};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::{DataFrame, JoinOptions, RusticFramesError, Series, col, lit, read_parquet};

const HEADS: [usize; 6] = [0, 1, 3, 7, 40, 41];

#[test]
fn test_heads_stream_like_eager() {
    let df = forty_rows();
    let keep = || col("i32").gt(lit(0)).or(col("s").eq(lit("b")));
    let exprs = || [(col("f64") * lit(2.0)).alias("g"), col("s")];
    for n in HEADS {
        check(
            &df.lazy().filter(keep()).head(n),
            df.filter(keep()).map(|f| f.head(n)),
        );
        check(
            &df.lazy().filter(keep_all()).select(exprs()).head(n),
            df.filter(keep_all())
                .and_then(|f| f.select(exprs()))
                .map(|f| f.head(n)),
        );
        // Every row goes through: the steps stop early, over the morsels
        // the head needs.
        check(
            &df.lazy().with_columns(exprs()).head(n),
            df.with_columns(exprs()).map(|f| f.head(n)),
        );
    }
    for df in [fixture().head(1), fixture().head(0)] {
        compare(
            &df.lazy().with_columns(exprs()).head(2),
            df.with_columns(exprs()).map(|f| f.head(2)),
        );
    }
    // A head of a whole frame, of a sort or of a group-by takes its rows
    // as the eager head does.
    compare(&df.lazy().head(3), Ok(df.head(3)));
    let sorted = df.lazy().sort_by_asc("i64").head(3);
    compare(&sorted, df.sort_by_asc("i64").map(|f| f.head(3)));
}

#[test]
fn test_heads_after_joins_stream_like_eager() {
    let df = forty_rows();
    let right = fixture().select(right_exprs()).unwrap();
    for n in HEADS {
        let lf = df.lazy().join_left(&right.lazy(), "i32", "i32").head(n);
        let eager = df.join_left(&right, "i32", "i32").map(|f| f.head(n));
        check(&lf, eager);
        // With `sort_outer` off, the unmatched right rows of an outer join
        // come last and the head stops early; sorted by key (the default),
        // the join runs whole and the head keeps the first rows in order.
        for options in [streamed_join_options(), JoinOptions::new()] {
            let lf = df
                .lazy()
                .filter(col("i32").gt(lit(0)))
                .join_outer_with(&right.lazy(), &["i32"], &["i32"], options)
                .head(n);
            let eager = df
                .filter(col("i32").gt(lit(0)))
                .and_then(|f| f.join_outer_with(&right, &["i32"], &["i32"], options))
                .map(|f| f.head(n));
            check(&lf, eager);
        }
        // Two joins.
        let lf = df
            .lazy()
            .join_inner(&right.lazy(), "i32", "i32")
            .join_left(&right.lazy(), "i32", "i32")
            .head(n);
        let eager = df
            .join_inner(&right, "i32", "i32")
            .and_then(|f| f.join_left(&right, "i32", "i32"))
            .map(|f| f.head(n));
        check(&lf, eager);
    }
}

#[test]
fn test_streamed_head_errors_are_the_eager_ones() {
    // `a + 1` fails on row 5 only, after the rows a head of 2 needs: the
    // step can fail, so it runs over every row (here whole, without a
    // filter; below, over every morsel).
    let df = overflowing();
    let up = || [(col("a") + lit(1)).alias("up")];
    compare(
        &df.lazy().with_columns(up()).head(2),
        df.with_columns(up()).map(|f| f.head(2)),
    );
    let all = || col("c").gt(lit(0));
    check(
        &df.lazy().filter(all()).with_columns(up()).head(2),
        df.filter(all())
            .and_then(|f| f.with_columns(up()))
            .map(|f| f.head(2)),
    );
    // A filter that can fail.
    let big = || (col("big") * lit(2)).gt(lit(0));
    let lf = df
        .lazy()
        .filter(col("a").gt_eq(lit(0)))
        .filter(big())
        .head(1);
    let eager = df
        .filter(col("a").gt_eq(lit(0)))
        .and_then(|f| f.filter(big()))
        .map(|f| f.head(1));
    check(&lf, eager);
}

// 40 rows in row groups of 8: an `a` that overflows `+ 1` on row 3 only
// when `overflow`, and a `pad` the plans read; the last page of `pad`, in
// the last row group, cannot be decoded.
fn corrupt_file(overflow: bool) -> (crate::io::test_util::TempFile, DataFrame) {
    let n = 40;
    let mut a = vec![0i32; n];
    if overflow {
        a[3] = i32::MAX;
    }
    let written = DataFrame::new(vec![
        Series::from("a", a),
        Series::from("pad", (0..n as i64).collect::<Vec<_>>()),
    ])
    .unwrap();
    let file = parquet_file(&written, 8, true);
    let path = file.path.to_str().unwrap();
    let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
        .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::Required)
        .parse_and_finish(&std::fs::File::open(path).unwrap())
        .unwrap();
    let groups = metadata.num_row_groups();
    let page = metadata.offset_index().unwrap()[groups - 1][1]
        .page_locations()
        .last()
        .unwrap()
        .clone();
    let mut bytes = std::fs::read(path).unwrap();
    let start = page.offset as usize;
    bytes[start..start + 8].fill(0xFF);
    std::fs::write(path, bytes).unwrap();
    assert!(matches!(
        read_parquet(path),
        Err(RusticFramesError::Arrow(_))
    ));
    (file, written)
}

#[test]
fn test_a_head_stops_reading_a_parquet_scan_once_it_has_its_rows() {
    let (file, written) = corrupt_file(false);
    let path = file.path.to_str().unwrap();
    let scan = || scan_parquet(path).unwrap();
    let keep = || col("pad").gt_eq(lit(3));
    let exprs = || [(col("pad") * lit(2.0)).alias("g"), col("a")];
    let right = DataFrame::new(vec![
        Series::from("a", vec![0i32, 1]),
        Series::from("r", vec!["x", "y"]),
    ])
    .unwrap();
    // Plans whose steps cannot fail, with the eager result over the rows
    // that can be read.
    let plans: Vec<(LazyFrame, Result<DataFrame, RusticFramesError>)> = vec![
        (scan().head(5), Ok(written.head(5))),
        (
            scan().filter(keep()).head(5),
            written.filter(keep()).map(|f| f.head(5)),
        ),
        (
            scan().with_columns(exprs()).head(9),
            written.with_columns(exprs()).map(|f| f.head(9)),
        ),
        (
            scan()
                .filter(keep())
                .join_inner(&right.lazy(), "a", "a")
                .head(2),
            written
                .filter(keep())
                .and_then(|f| f.join_inner(&right, "a", "a"))
                .map(|f| f.head(2)),
        ),
    ];
    for (lf, eager) in &plans {
        // Without streaming, the whole file is read, and fails.
        let whole = lf.collect_with(OptimizeOptions::default().streaming(false));
        assert!(
            matches!(whole, Err(RusticFramesError::Arrow(_))),
            "{whole:?}"
        );
        for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
            for &morsels in &TINY {
                for got in on_each_pool(|| collect_in(&lf.plan, options, morsels)) {
                    let what = format!("{morsels:?}, {options:?}\nplan:\n{}", lf.explain());
                    assert_same_outcome(&got, eager, &what, false);
                }
            }
        }
    }
    // A head of more rows than the readable ones reads the bad page.
    let lf = scan().filter(keep()).head(40);
    let whole = assert_streams_like_whole_steps(&lf, OptimizeOptions::default(), &TINY);
    assert!(matches!(whole, Err(RusticFramesError::Arrow(_))));
}

#[test]
fn test_a_head_over_steps_that_can_fail_reads_the_whole_scan() {
    // The same file, `a + 1` overflowing on row 3: the eager chain reads
    // the whole file first, and fails on the bad page; so does the streamed
    // head, as `a + 1` could fail after its rows.
    for overflow in [false, true] {
        let (file, _) = corrupt_file(overflow);
        let path = file.path.to_str().unwrap();
        let up = || [(col("a") + lit(1)).alias("up"), col("pad")];
        let lf = scan_parquet(path).unwrap().with_columns(up()).head(2);
        let whole = assert_streams_like_whole_steps(&lf, OptimizeOptions::default(), &TINY);
        assert!(matches!(whole, Err(RusticFramesError::Arrow(_))));
    }
}

#[test]
fn test_default_morsels_stream_large_heads() {
    // 240,000 rows in four morsels, in memory and read from Parquet in row
    // groups of 40,000; heads within the first morsel and past it.
    let n = 240_000;
    let df = DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from(
            "v",
            (0..n)
                .map(|i| (i % 9 != 0).then_some(i as f64 / 7.0))
                .collect::<Vec<_>>(),
        ),
    ])
    .unwrap();
    let file = parquet_file(&df, 40_000, false);
    let sources = [
        df.lazy(),
        scan_parquet(file.path.to_str().unwrap()).unwrap(),
    ];
    let keep = || (col("id") % lit(3)).neq(lit(0));
    let exprs = || [(col("v") * lit(2.0)).alias("w"), col("id")];
    for source in &sources {
        for rows in [10, 100_000] {
            let lf = source.filter(keep()).select(exprs()).head(rows);
            let before = morsels_run();
            let whole = assert_streams_like_whole_steps(
                &lf,
                OptimizeOptions::default(),
                &[Morsels::DEFAULT],
            );
            assert!(morsels_run() > before, "not streamed:\n{}", lf.explain());
            let eager = df
                .filter(keep())
                .and_then(|f| f.select(exprs()))
                .map(|f| f.head(rows));
            assert_same_outcome(&whole, &eager, "whole steps against eager", false);
        }
    }
}
