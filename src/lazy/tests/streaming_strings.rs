//! String columns of Parquet scans in streamed pipelines.
//!
//! Low-cardinality strings are what a file stores as dictionaries, so
//! these plans filter, group, join, sort and carry such columns (with
//! nulls, empty and non-ASCII strings, and other distinct values in each
//! row group) next to a column of distinct strings, and must give what
//! whole steps and the eager chain give, dtypes included.

use super::join::streamed_join_options;
use super::streaming::{TINY, assert_same_outcome, assert_streams_like_whole_steps};
use crate::io::test_util::TempFile;
use crate::lazy::stream::{Morsels, morsels_run};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::{
    AggExpr, AggOptions, CountMode, DataFrame, Expr, GroupByOptions, RusticFramesError, Series,
    SortOptions, col, lit, read_parquet,
};
use arrow::array::{AsArray, DictionaryArray};
use arrow::datatypes::Int32Type;
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder};
use std::sync::Arc;

/// Rows of a row group of [`file`].
const GROUP: usize = 48;

/// Morsels with more rows than a column has distinct values, over chunks
/// of one row group and of several, then tiny ones, with fewer.
const SIZES: [Morsels; 4] = [
    Morsels {
        rows: 24,
        chunk_rows: 1,
    },
    Morsels {
        rows: 32,
        chunk_rows: 2 * GROUP,
    },
    TINY[1],
    TINY[2],
];

/// `n` rows: `mode` has six distinct strings and nulls, `flag` three
/// without nulls, whose first row in a group of [`GROUP`] rows changes,
/// `part` other strings in each group, `gone` only nulls in the second
/// group, `id` distinct strings; `a` is 0 but on row `bad`, where `+ 1`
/// overflows.
fn strings(n: usize, bad: usize) -> DataFrame {
    let rows = 0..n;
    let mode = |i: usize| ["MAIL", "SHIP", "", "AIR", "AIR REG", "é"][i * 7 % 6];
    DataFrame::new(vec![
        Series::from(
            "mode",
            (rows.clone())
                .map(|i| (i % 9 != 4).then(|| mode(i)))
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "flag",
            (rows.clone())
                .map(|i| ["R", "N", "A"][(i + i / GROUP) % 3])
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "part",
            (rows.clone())
                .map(|i| format!("p{}", 9 - (i / GROUP + i % 2) % 10))
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "gone",
            (rows.clone())
                .map(|i| (i / GROUP != 1).then(|| mode(i / 2)))
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "id",
            rows.clone().map(|i| format!("id{i}")).collect::<Vec<_>>(),
        ),
        Series::from("k", rows.clone().map(|i| i as i64).collect::<Vec<_>>()),
        Series::from(
            "v",
            rows.clone().map(|i| i as f64 / 8.0).collect::<Vec<_>>(),
        ),
        Series::from(
            "a",
            rows.map(|i| if i == bad { i32::MAX } else { 0 })
                .collect::<Vec<_>>(),
        ),
    ])
    .unwrap()
}

/// `df` written in row groups of [`GROUP`] rows and pages of 8, with the
/// writer's settings changed by `set`.
fn file_with(
    df: &DataFrame,
    set: impl FnOnce(WriterPropertiesBuilder) -> WriterPropertiesBuilder,
) -> TempFile {
    let file = TempFile::new("streaming_strings", "parquet");
    let batch = crate::io::df_to_record_batch(df).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(GROUP))
        .set_data_page_row_count_limit(8)
        .set_write_batch_size(8);
    let out = std::fs::File::create(&file.path).unwrap();
    let props = Some(set(props).build());
    let mut writer = parquet::arrow::ArrowWriter::try_new(out, batch.schema(), props).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    file
}

fn file(df: &DataFrame) -> TempFile {
    file_with(df, |props| props)
}

/// Asserts that `lf` streams, in each of [`SIZES`], and gives `eager`.
#[track_caller]
fn check(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    let before = morsels_run();
    for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
        let whole = assert_streams_like_whole_steps(lf, options, &SIZES);
        assert_same_outcome(&whole, &eager, "whole steps against eager", false);
    }
    assert!(morsels_run() > before, "not streamed:\n{}", lf.explain());
}

/// Predicates of one string column, of several, and of others with them.
fn predicates() -> Vec<Expr> {
    vec![
        col("mode").eq(lit("MAIL")),
        lit("MAIL").neq(col("mode")),
        col("mode").lt(lit("MAIL")),
        col("mode").gt_eq(lit("")),
        col("mode").eq(lit("no such mode")),
        col("mode").is_in(["AIR", "AIR REG", "é"]),
        col("mode").is_in(Vec::<&str>::new()),
        col("mode").starts_with("AIR"),
        col("mode").starts_with("AIR").not(),
        col("mode").is_null(),
        col("mode").is_not_null() & col("gone").is_null(),
        col("mode").alias("m").eq(lit("SHIP")),
        col("mode").eq(lit("SHIP")) | col("flag").eq(lit("R")),
        (col("mode").eq(lit("SHIP")) & col("k").gt(lit(20))).not(),
        col("gone").eq(lit("MAIL")) | col("v").lt(lit(4.0)),
        // Two string columns in one comparison.
        col("mode").eq(col("gone")),
        col("mode").neq(col("gone")) & col("flag").neq(lit("N")),
        col("id").starts_with("id1"),
        col("part").is_in(["p9", "p7"]) & col("id").neq(lit("id3")),
        // The answers of a string comparison, compared.
        col("flag").eq(lit("R")).eq(col("mode").eq(lit("MAIL"))),
    ]
}

#[test]
fn test_string_filters_over_parquet_scans_stream_like_eager() {
    let file = file(&strings(150, 150));
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    for keep in predicates() {
        check(&scan().filter(keep.clone()), eager.filter(keep.clone()));
        // The filtered columns are not in the result.
        check(
            &scan().filter(keep.clone()).select([col("k"), col("id")]),
            (eager.filter(keep.clone())).and_then(|f| f.select([col("k"), col("id")])),
        );
        // A second filter, over the rows of the first.
        let then = || col("flag").neq(lit("A"));
        check(
            &scan().filter(keep.clone()).filter(then()),
            eager.filter(keep.clone()).and_then(|f| f.filter(then())),
        );
    }
}

#[test]
fn test_strings_kept_renamed_and_computed_stream_like_eager() {
    let file = file(&strings(150, 150));
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    let keep = || col("k").gt(lit(5));
    let exprs = || {
        [
            col("mode").alias("m"),
            col("mode").eq(lit("SHIP")).alias("ship"),
            col("mode").alias("x").alias("twice"),
            col("part"),
            col("flag").eq(col("mode")).alias("same"),
            lit("é").alias("constant"),
        ]
    };
    check(
        &scan().filter(keep()).select(exprs()),
        eager.filter(keep()).and_then(|f| f.select(exprs())),
    );
    check(
        &scan().filter(keep()).with_columns(exprs()),
        eager.filter(keep()).and_then(|f| f.with_columns(exprs())),
    );
    // The new names filtered and grouped on.
    let late = || col("m").neq(lit("AIR")) & col("ship").not();
    check(
        &scan().with_columns(exprs()).filter(late()),
        eager.with_columns(exprs()).and_then(|f| f.filter(late())),
    );
    check(
        &(scan().with_columns(exprs()))
            .group_by_columns(&["twice", "constant"])
            .size(),
        eager
            .with_columns(exprs())
            .and_then(|f| f.group_by_columns(&["twice", "constant"])?.size()),
    );
    // A column of strings replaced by one of numbers, and the reverse.
    let swapped = || [col("k").alias("mode"), col("mode").alias("k")];
    check(
        &scan().filter(keep()).with_columns(swapped()),
        eager.filter(keep()).and_then(|f| f.with_columns(swapped())),
    );
}

#[test]
fn test_group_bys_of_strings_stream_like_eager() {
    let file = file(&strings(150, 150));
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    let aggs = || {
        [
            AggExpr::size(),
            AggExpr::sum("v"),
            AggExpr::max("k"),
            AggExpr::count("gone"),
            AggExpr::count_with("mode", CountMode::Null),
            AggExpr::count_with_options("flag", CountMode::All, AggOptions::new()),
        ]
    };
    let keys: [&[&str]; 7] = [
        &["mode"],
        &["flag", "mode"],
        &["gone", "part"],
        &["id"],
        &["k", "mode"],
        &["mode", "id", "flag"],
        &["part"],
    ];
    for keys in keys {
        for options in [GroupByOptions::new().dropna(false), GroupByOptions::new()] {
            check(
                &scan().group_by_with(keys, options).agg(&aggs()),
                eager
                    .group_by_with(keys, options)
                    .and_then(|g| g.agg(&aggs())),
            );
            check(
                &(scan().group_by_with(keys, options)).agg(&[AggExpr::size()]),
                eager
                    .group_by_with(keys, options)
                    .and_then(|g| g.agg(&[AggExpr::size()])),
            );
            for keep in [
                col("mode").is_in(["AIR", "é"]),
                col("k").lt(lit(3)),
                col("k").lt(lit(-1)),
            ] {
                check(
                    &(scan().filter(keep.clone()))
                        .group_by_with(keys, options)
                        .agg(&aggs()),
                    eager
                        .filter(keep)
                        .and_then(|f| f.group_by_with(keys, options)?.agg(&aggs())),
                );
            }
        }
    }
    // No minimum of strings, a key or not: the eager error.
    for name in ["mode", "flag"] {
        let lf = scan().filter(col("k").gt(lit(0))).group_by("mode");
        let eager = eager.filter(col("k").gt(lit(0))).unwrap();
        let eager = eager.group_by("mode").unwrap().min(name);
        assert!(eager.is_err());
        for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
            let whole = assert_streams_like_whole_steps(&lf.min(name), options, &SIZES);
            assert_same_outcome(&whole, &eager, "whole steps against eager", false);
        }
    }
}

#[test]
fn test_joins_of_strings_stream_like_eager() {
    let file = file(&strings(150, 150));
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap().filter(col("k").neq(lit(7)));
    let left = eager.filter(col("k").neq(lit(7))).unwrap();
    // Fewer rows than the left side, so that it is the side built, then
    // many more, so that the left rows are held back.
    for rows in [40, 700] {
        let right = strings(rows, rows)
            .select([
                (col("k") * lit(3)).alias("rk"),
                col("mode").alias("rm"),
                col("flag"),
                col("id").alias("rid"),
            ])
            .unwrap();
        type Lazy = fn(&LazyFrame, &LazyFrame, &str, &str) -> LazyFrame;
        type Eager = fn(&DataFrame, &DataFrame, &str, &str) -> Result<DataFrame, RusticFramesError>;
        let joins: [(Lazy, Eager); 3] = [
            (
                |l, r, a, b| l.join_inner(r, a, b),
                |l, r, a, b| l.join_inner(r, a, b),
            ),
            (
                |l, r, a, b| l.join_left(r, a, b),
                |l, r, a, b| l.join_left(r, a, b),
            ),
            (
                |l, r, a, b| l.join_outer_with(r, &[a], &[b], streamed_join_options()),
                |l, r, a, b| l.join_outer_with(r, &[a], &[b], streamed_join_options()),
            ),
        ];
        for (lazy, join) in joins {
            for (on, right_on) in [("k", "rk"), ("id", "rid")] {
                let lf = lazy(&scan(), &right.lazy(), on, right_on);
                let joined = join(&left, &right, on, right_on).unwrap();
                check(&lf, Ok(joined.clone()));
                // Strings of both sides filtered and grouped after it.
                let keep = || col("mode").eq(lit("AIR")) | col("rm").is_null();
                check(&lf.filter(keep()), joined.filter(keep()));
                check(
                    &lf.group_by_columns(&["part", "rm", "mode"]).size(),
                    (joined.group_by_columns(&["part", "rm", "mode"])).and_then(|g| g.size()),
                );
            }
        }
    }
    // Many rows for each string key, on both sides.
    let right = strings(12, 12).select([col("mode"), col("v")]).unwrap();
    check(
        &scan().join_inner(&right.lazy(), "mode", "mode"),
        left.join_inner(&right, "mode", "mode"),
    );
    // A scan on both sides.
    let small = |f: Expr| scan_parquet(path).unwrap().filter(f);
    let some = || col("flag").eq(lit("R")) & col("k").lt(lit(60));
    check(
        &(scan().join_inner(&small(some()), "k", "k"))
            .group_by("mode_right")
            .size(),
        left.join_inner(&eager.filter(some()).unwrap(), "k", "k")
            .and_then(|j| j.group_by("mode_right")?.size()),
    );
}

#[test]
fn test_sorts_and_heads_of_strings_stream_like_eager() {
    let file = file(&strings(150, 150));
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    let keep = || col("mode").neq(lit("SHIP"));
    let by = [("mode", false), ("part", true)];
    for options in [SortOptions::new(), SortOptions::new().nulls_last(false)] {
        check(
            &scan().filter(keep()).sort_by_columns_with(&by, options),
            (eager.filter(keep())).and_then(|f| f.sort_by_columns_with(&by, options)),
        );
        check(
            &scan().filter(keep()).top_k_with(&by, 9, options),
            (eager.filter(keep())).and_then(|f| f.top_k_with(&by, 9, options)),
        );
    }
    for n in [0, 5, 60, 1000] {
        check(
            &scan().filter(keep()).head(n),
            eager.filter(keep()).map(|f| f.head(n)),
        );
    }
}

#[test]
fn test_strings_written_plain_or_in_large_dictionaries_stream_like_eager() {
    // Without dictionaries, with one given up after a few values (the rest
    // of the group is plain), and with long values.
    let long = strings(150, 150)
        .with_columns([col("mode"), lit("x".repeat(9000).as_str()).alias("long")])
        .unwrap();
    let files = [
        file_with(&strings(150, 150), |p| p.set_dictionary_enabled(false)),
        file_with(&strings(150, 150), |p| p.set_dictionary_page_size_limit(8)),
        file(&long),
    ];
    for file in &files {
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        let scan = || scan_parquet(path).unwrap();
        for keep in [
            col("mode").eq(lit("MAIL")),
            col("id").starts_with("id2") | col("part").eq(lit("p8")),
        ] {
            check(&scan().filter(keep.clone()), eager.filter(keep.clone()));
            check(
                &(scan().filter(keep.clone()))
                    .group_by_columns(&["mode", "part"])
                    .size(),
                eager
                    .filter(keep)
                    .and_then(|f| f.group_by_columns(&["mode", "part"])?.size()),
            );
        }
    }
}

/// `n` strings as the dictionary dtype a user may give a column.
fn dictionary(name: &str, n: usize) -> Series {
    let values: DictionaryArray<Int32Type> = (0..n)
        .map(|i| (i % 5 != 0).then(|| ["x", "y", "z"][i % 3]))
        .collect();
    Series::new(name, Arc::new(values))
}

#[test]
fn test_dictionary_columns_of_the_sources_stay_dictionaries() {
    // In the scanned file (its Arrow schema keeps the dtype), then only in
    // a frame joined with it: neither becomes strings in the result, and
    // the strings beside them stay strings.
    let mut columns = strings(150, 150).columns().to_vec();
    let plain = file(&DataFrame::new(columns.clone()).unwrap());
    columns.push(dictionary("own", 150));
    let own = file(&DataFrame::new(columns).unwrap());
    let right = DataFrame::new(vec![
        Series::from("rk", (0..30i64).collect::<Vec<_>>()),
        dictionary("theirs", 30),
    ])
    .unwrap();
    let keep = || col("mode").neq(lit("MAIL"));
    // A frame, with no scan at all.
    let frame = read_parquet(own.path.to_str().unwrap()).unwrap();
    check(&frame.lazy().filter(keep()), frame.filter(keep()));
    for (file, dictionaries) in [(&own, vec!["own", "theirs"]), (&plain, vec!["theirs"])] {
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        let scan = || scan_parquet(path).unwrap();
        check(&scan().filter(keep()), eager.filter(keep()));
        let lf = scan().filter(keep()).join_left(&right.lazy(), "k", "rk");
        let joined = eager.filter(keep()).unwrap().join_left(&right, "k", "rk");
        check(&lf, joined);
        for column in lf.collect().unwrap().columns() {
            let is_dictionary = column.data().as_any_dictionary_opt().is_some();
            assert_eq!(
                is_dictionary,
                dictionaries.contains(&column.name()),
                "{}: {}",
                column.name(),
                column.dtype()
            );
        }
    }
}

#[test]
fn test_errors_after_string_filters_are_the_eager_ones() {
    // `a + 1` overflows on row 100, which the filter keeps.
    let file = file(&strings(150, 100));
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let keep = || col("mode").is_not_null() & col("part").neq(lit("p9"));
    let up = || [(col("a") + lit(1)).alias("up"), col("mode")];
    let lf = scan_parquet(path).unwrap().filter(keep()).select(up());
    let want = eager.filter(keep()).and_then(|f| f.select(up()));
    assert!(want.is_err());
    check(&lf, want);
    check(
        &lf.group_by("mode").sum("up"),
        (eager.filter(keep())).and_then(|f| f.select(up())?.group_by("mode")?.sum("up")),
    );
}

#[test]
fn test_default_morsels_stream_large_string_columns() {
    // 150,000 rows in one row group, in morsels of the real size.
    let n = 150_000;
    let file = TempFile::new("streaming_strings", "parquet");
    let path = file.path.to_str().unwrap();
    crate::write_parquet(&strings(n, n), path).unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    let keep = || col("mode").is_in(["MAIL", "é"]) & col("flag").neq(lit("A"));
    let plans = [
        (scan().filter(keep()), eager.filter(keep())),
        (
            scan().group_by_columns(&["flag", "mode"]).sum("k"),
            (eager.group_by_columns(&["flag", "mode"])).and_then(|g| g.sum("k")),
        ),
        (
            scan().filter(keep()).group_by("part").size(),
            eager
                .filter(keep())
                .and_then(|f| f.group_by("part")?.size()),
        ),
    ];
    for (lf, eager) in plans {
        let before = morsels_run();
        let options = OptimizeOptions::default();
        let whole = assert_streams_like_whole_steps(&lf, options, &[Morsels::DEFAULT]);
        assert_same_outcome(&whole, &eager, "whole steps against eager", false);
        assert!(
            morsels_run() >= before + 3,
            "not streamed:\n{}",
            lf.explain()
        );
    }
}

#[test]
fn test_filters_on_runs_of_strings_stream_like_eager() {
    // Rows in the order of `run`, so that a filter on it drops long runs
    // and the later chunks are read filter first: `run` as a dictionary,
    // the other columns only for the rows kept.
    let n = 40 * GROUP;
    let mut columns = strings(n, n).columns().to_vec();
    let run = |i: usize| format!("r{}", i / (8 * GROUP));
    columns.push(Series::from("run", (0..n).map(run).collect::<Vec<_>>()));
    let file = file(&DataFrame::new(columns).unwrap());
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    for keep in [
        col("run").eq(lit("r3")),
        col("run").is_in(["r2", "r4"]) & col("flag").neq(lit("A")),
        col("run").eq(lit("nowhere")),
    ] {
        check(&scan().filter(keep.clone()), eager.filter(keep.clone()));
        check(
            &(scan().filter(keep.clone()))
                .group_by_columns(&["run", "mode"])
                .sum("k"),
            eager
                .filter(keep)
                .and_then(|f| f.group_by_columns(&["run", "mode"])?.sum("k")),
        );
    }
}
