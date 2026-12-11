//! The streaming executor against whole steps.
//!
//! A plan collected with streaming must give exactly what it gives without
//! (`OptimizeOptions::streaming(false)`, the eager call of each step over
//! the whole result of the one before): the same frame bit for bit, or the
//! same error by `Debug`, with any morsel size, on pools of 1, 3 and 22
//! threads (one run on the calling thread without `rayon`). Most tests cut
//! their inputs into morsels of a few rows, so that small frames go through
//! many morsels; one runs the real sizes over 150,000 rows. Only chains
//! with a filter stream, so most chains here have one.

use super::{fixture, inputs, on_small_stack};
use crate::io::test_util::TempFile;
use crate::lazy::execute::collect_in;
use crate::lazy::stream::{Morsels, morsels_run};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::test_util::assert_bit_identical;
use crate::{AggExpr, DataFrame, Expr, RusticFramesError, Series, col, lit, read_parquet};
use parquet::file::properties::WriterProperties;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Tiny morsels, in windows of one morsel or several, and Parquet chunks
/// of one row group (`chunk_rows: 1`) or of several.
pub(super) const TINY: [Morsels; 3] = [
    Morsels {
        rows: 1,
        chunk_rows: 1,
    },
    Morsels {
        rows: 2,
        chunk_rows: 10,
    },
    Morsels {
        rows: 3,
        chunk_rows: 1,
    },
];

/// `f()` on pools of 1, 3 and 22 threads with `rayon`, once on this thread
/// without it.
pub(super) fn on_each_pool<R: Send>(f: impl Fn() -> R + Sync) -> Vec<R> {
    #[cfg(feature = "rayon")]
    {
        use std::sync::OnceLock;
        static POOLS: OnceLock<Vec<rayon::ThreadPool>> = OnceLock::new();
        let pools = POOLS.get_or_init(|| {
            [1, 3, 22]
                .map(|n| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build()
                        .unwrap()
                })
                .into()
        });
        pools.iter().map(|pool| pool.install(&f)).collect()
    }
    #[cfg(not(feature = "rayon"))]
    vec![f()]
}

/// Asserts that `got` is `want`: the same frame bit for bit, or the same
/// error by `Debug`.
#[track_caller]
fn assert_same_outcome(
    got: &Result<DataFrame, RusticFramesError>,
    want: &Result<DataFrame, RusticFramesError>,
    what: &str,
) {
    match (got, want) {
        (Ok(got), Ok(want)) => {
            let same = catch_unwind(AssertUnwindSafe(|| assert_bit_identical(got, want)));
            assert!(same.is_ok(), "{what}: the frames differ (see above)");
        }
        (Err(got), Err(want)) => assert_eq!(format!("{got:?}"), format!("{want:?}"), "{what}"),
        (got, want) => panic!("{what}: {got:?}, but whole steps give {want:?}"),
    }
}

/// Asserts that `lf`, streamed under `options` in each of `sizes` on each
/// pool, gives what it gives with whole steps, and returns that.
#[track_caller]
pub(super) fn assert_streams_like_whole_steps(
    lf: &LazyFrame,
    options: OptimizeOptions,
    sizes: &[Morsels],
) -> Result<DataFrame, RusticFramesError> {
    let whole = lf.collect_with(options.streaming(false));
    for &morsels in sizes {
        for (pool, got) in on_each_pool(|| collect_in(&lf.plan, options, morsels))
            .iter()
            .enumerate()
        {
            let what = format!(
                "{morsels:?} on pool {pool}, {options:?}\nplan:\n{}",
                lf.explain()
            );
            assert_same_outcome(got, &whole, &what);
        }
    }
    whole
}

/// [`assert_streams_like_whole_steps`] in [`TINY`] morsels, with every
/// rewrite and with none, and with the eager chain's result as well.
#[track_caller]
fn compare(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
        let whole = assert_streams_like_whole_steps(lf, options, &TINY);
        assert_same_outcome(&whole, &eager, "whole steps against eager");
    }
}

/// [`compare`], and that streaming cut some input into several morsels.
#[track_caller]
fn check(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    let before = morsels_run();
    compare(lf, eager);
    assert!(
        morsels_run() > before,
        "nothing was streamed:\n{}",
        lf.explain()
    );
}

/// [`check`] for the plan `lazy` builds over each of [`inputs`] with more
/// rows than a tiny morsel, [`compare`] over the others (one row, none),
/// against the eager chain over the same frame.
#[track_caller]
fn check_inputs(
    lazy: impl Fn(&DataFrame) -> LazyFrame,
    eager: impl Fn(&DataFrame) -> Result<DataFrame, RusticFramesError>,
) {
    for df in inputs() {
        if df.shape().0 > 3 {
            check(&lazy(&df), eager(&df));
        } else {
            compare(&lazy(&df), eager(&df));
        }
    }
}

#[test]
fn test_streaming_is_on_by_default_and_not_a_rewrite() {
    // The builder is `const`.
    const WHOLE_STEPS: OptimizeOptions = OptimizeOptions::new().streaming(false);
    let whole_steps = WHOLE_STEPS;
    assert!(OptimizeOptions::default().streaming);
    assert!(OptimizeOptions::none().streaming);
    assert!(!whole_steps.streaming);
    assert!(whole_steps.streaming(true).streaming);
    assert_eq!(
        WHOLE_STEPS.top_k(false),
        OptimizeOptions::new().top_k(false).streaming(false)
    );
}

#[test]
fn test_filters_stream_like_eager() {
    check_inputs(
        |df| df.lazy().filter(col("i32").gt(lit(0))),
        |df| df.filter(col("i32").gt(lit(0))),
    );
    // Null and false rows go; a mask with nulls, a mask of strings.
    check_inputs(|df| df.lazy().filter(col("b")), |df| df.filter(col("b")));
    let promo = || col("s").starts_with("PROMO") | col("f64").is_null();
    check_inputs(|df| df.lazy().filter(promo()), |df| df.filter(promo()));
    // Every row, and none.
    check_inputs(|df| df.lazy().filter(lit(true)), |df| df.filter(lit(true)));
    check_inputs(
        |df| df.lazy().filter(lit(false)),
        |df| df.filter(lit(false)),
    );
}

#[test]
fn test_selects_and_with_columns_stream_like_eager() {
    let exprs = || {
        vec![
            (col("i64") * lit(2)).alias("twice"),
            lit(1.5).alias("i32"),
            col("d").alias("day"),
            col("s").is_in(["b", "a"]).alias("ab"),
        ]
    };
    let keep = || col("i64").is_not_null();
    check_inputs(
        |df| df.lazy().filter(keep()).with_columns(exprs()),
        |df| df.filter(keep())?.with_columns(exprs()),
    );
    check_inputs(
        |df| df.lazy().select(exprs()).filter(col("ab")),
        |df| df.select(exprs())?.filter(col("ab")),
    );
    // Bare literals are repeated to each morsel's rows.
    let literals = || [lit("k").alias("k"), lit(7i64).alias("seven")];
    check_inputs(
        |df| df.lazy().filter(keep()).select(literals()),
        |df| df.filter(keep())?.select(literals()),
    );
    check_inputs(
        |df| df.lazy().filter(keep()).with_columns(Vec::<Expr>::new()),
        |df| df.filter(keep())?.with_columns(Vec::<Expr>::new()),
    );
}

#[test]
fn test_chains_without_a_filter_run_like_eager() {
    // Every row goes through: the steps run whole, sharing columns.
    let exprs = || [(col("i64") * lit(2)).alias("twice"), col("s")];
    for df in inputs() {
        compare(&df.lazy().with_columns(exprs()), df.with_columns(exprs()));
        compare(
            &df.lazy().select(exprs()).select(["s"]),
            df.select(exprs()).and_then(|f| f.select(["s"])),
        );
    }
}

#[test]
fn test_chains_stream_like_eager() {
    let lazy = |df: &DataFrame| {
        df.lazy()
            .filter(col("i32").gt_eq(lit(0)))
            .with_columns([(col("f64") + lit(1.0)).alias("f64"), lit(true).alias("t")])
            .filter(col("t") & col("b").is_not_null())
            .select([
                col("f64"),
                col("s"),
                col("d"),
                (col("i64") % lit(3)).alias("m"),
            ])
    };
    let eager = |df: &DataFrame| {
        df.filter(col("i32").gt_eq(lit(0)))?
            .with_columns([(col("f64") + lit(1.0)).alias("f64"), lit(true).alias("t")])?
            .filter(col("t") & col("b").is_not_null())?
            .select([
                col("f64"),
                col("s"),
                col("d"),
                (col("i64") % lit(3)).alias("m"),
            ])
    };
    check_inputs(lazy, eager);
}

#[test]
fn test_zero_columns_stream_like_eager() {
    // A chain through no columns at all: every frame without columns has
    // no rows.
    let lazy = |df: &DataFrame| {
        df.lazy()
            .select(Vec::<Expr>::new())
            .with_columns([lit(1).alias("one")])
    };
    let eager = |df: &DataFrame| {
        df.select(Vec::<Expr>::new())?
            .with_columns([lit(1).alias("one")])
    };
    for df in inputs() {
        compare(&lazy(&df), eager(&df));
    }
    let none = DataFrame::new(Vec::new()).unwrap();
    let lf = none
        .lazy()
        .with_columns([lit("x").alias("x")])
        .filter(col("x").eq(lit("x")));
    let eager = none
        .with_columns([lit("x").alias("x")])
        .and_then(|df| df.filter(col("x").eq(lit("x"))));
    compare(&lf, eager);
}

#[test]
fn test_pipelines_over_whole_input_steps_stream_like_eager() {
    // A pipeline whose source is the result of a sort, a group-by, a join
    // or a concat, and pipelines under them.
    let lazy = |df: &DataFrame| {
        let left = df.lazy().filter(col("i32").is_not_null());
        let right = df
            .lazy()
            .select([col("i32"), (col("f64") * lit(2.0)).alias("g")]);
        left.join_inner(&right, "i32", "i32")
            .sort_by_desc("i64")
            .with_columns([(col("i64") + lit(1)).alias("next")])
            .filter(col("g").is_not_null())
    };
    let eager = |df: &DataFrame| {
        let left = df.filter(col("i32").is_not_null())?;
        let right = df.select([col("i32"), (col("f64") * lit(2.0)).alias("g")])?;
        left.join_inner(&right, "i32", "i32")?
            .sort_by_desc("i64")?
            .with_columns([(col("i64") + lit(1)).alias("next")])?
            .filter(col("g").is_not_null())
    };
    check_inputs(lazy, eager);
    let lazy = |df: &DataFrame| {
        LazyFrame::concat(&[df.lazy(), df.lazy().filter(col("b"))])
            .group_by("s")
            .agg(&[
                AggExpr::sum("i64").alias("total"),
                AggExpr::count().alias("n"),
            ])
            .select([col("s"), (col("total") * col("n")).alias("x")])
    };
    let eager = |df: &DataFrame| {
        DataFrame::concat(&[df.clone(), df.filter(col("b"))?])?
            .group_by("s")?
            .agg(&[
                AggExpr::sum("i64").alias("total"),
                AggExpr::count().alias("n"),
            ])?
            .select([col("s"), (col("total") * col("n")).alias("x")])
    };
    check_inputs(lazy, eager);
}

// `a` overflows `+ 1` on row 5 only; `big` overflows `* 2` on row 0 only,
// which is in an earlier morsel; `c` is 1 everywhere but row 0, where it is
// large.
fn overflowing() -> DataFrame {
    let mut a = vec![0i32; 8];
    a[5] = i32::MAX;
    let mut big = vec![1i32; 8];
    big[0] = i32::MAX;
    let mut c = vec![1i32; 8];
    c[0] = 1 << 30;
    DataFrame::new(vec![
        Series::from("a", a),
        Series::from("big", big),
        Series::from("c", c),
    ])
    .unwrap()
}

#[test]
fn test_streamed_errors_are_the_eager_chains() {
    let df = overflowing();
    // Keeps every row.
    let all = || df.lazy().filter(col("c").gt(lit(0)));
    let eager = || df.filter(col("c").gt(lit(0)));
    let up = || (col("a") + lit(1)).alias("up");
    let double = || (col("big") * lit(2)).alias("double");
    // The first expression fails first, over all rows, although a later
    // one fails in an earlier morsel; the index is the row's in the input.
    check(
        &all().with_columns([up(), double()]),
        eager().and_then(|f| f.with_columns([up(), double()])),
    );
    check(
        &all().select([double(), up()]),
        eager().and_then(|f| f.select([double(), up()])),
    );
    // A step fails before the steps after it, whatever their morsels.
    check(
        &df.lazy().filter(up().gt(lit(0))).with_columns([double()]),
        df.filter(up().gt(lit(0)))
            .and_then(|f| f.with_columns([double()])),
    );
    // Within an expression, an operand fails before the operation on it:
    // `a + 1` over every row before `* c` over any.
    let product = || ((col("a") + lit(1)) * col("c")).alias("p");
    check(
        &all().select([product()]),
        eager().and_then(|f| f.select([product()])),
    );
    let err = all().select([product()]).collect().unwrap_err();
    assert!(err.to_string().contains("index 5"), "{err}");
    // Filtered rows get new indices, as in the eager chain.
    let lf = df.lazy().filter(col("a").gt(lit(0))).select([up()]);
    check(
        &lf,
        df.filter(col("a").gt(lit(0)))
            .and_then(|f| f.select([up()])),
    );
}

#[test]
fn test_a_deep_pipeline_streams_on_a_small_stack() {
    on_small_stack(|| {
        let df = DataFrame::new(vec![Series::from("x", (0..20).collect::<Vec<i64>>())]).unwrap();
        let mut lf = df.lazy();
        for i in 0..3_000 {
            lf = lf.filter(col("x").gt(lit(i % 7)));
        }
        let morsels = Morsels {
            rows: 7,
            chunk_rows: 1,
        };
        let out = collect_in(&lf.plan, OptimizeOptions::none(), morsels).unwrap();
        assert_eq!(out, df.filter(col("x").gt(lit(6))).unwrap());
    });
}

#[test]
fn test_streaming_leaves_explain_alone() {
    let df = fixture();
    let lf = df
        .lazy()
        .filter(col("i32").gt(lit(0)))
        .with_columns([lit(1).alias("one")])
        .sort_by_asc("i64")
        .head(3);
    for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
        assert_eq!(
            lf.explain_optimized_with(options).unwrap(),
            lf.explain_optimized_with(options.streaming(false)).unwrap()
        );
    }
}

// Forty rows of every kind of column a pipeline collects: fixed widths
// from 1 to 16 bytes (with a time zone, a precision and scale), booleans,
// strings and binary, which grow in place, and large strings and
// dictionaries, which are concatenated; the first null of some columns
// comes in a late morsel, one column is all nulls.
fn every_dtype() -> DataFrame {
    use arrow::array::{
        BinaryArray, BooleanArray, Date64Array, Decimal128Array, DictionaryArray,
        DurationSecondArray, Float32Array, Int8Array, Int32Array, LargeStringArray, StringArray,
        Time64MicrosecondArray, TimestampNanosecondArray, UInt16Array,
    };
    use arrow::datatypes::Int8Type;
    use std::sync::Arc;
    let n = 40;
    let late = |i: usize| i != 31;
    let float = |i: usize| match i % 5 {
        0 => f32::NAN,
        1 => -0.0,
        _ => i as f32 / 4.0,
    };
    let text = |i: usize| ["", "a", "bb", "O'Brien"][i % 4];
    let decimals = Decimal128Array::from_iter((0..n).map(|i| late(i).then_some(i as i128 * 101)))
        .with_precision_and_scale(10, 2)
        .unwrap();
    let dictionary: DictionaryArray<Int8Type> = (0..n).map(|i| late(i).then(|| text(i))).collect();
    let columns: Vec<(&str, arrow::array::ArrayRef)> = vec![
        (
            "id",
            Arc::new(arrow::array::Int64Array::from_iter_values(0..n as i64)),
        ),
        (
            "i8",
            Arc::new(Int8Array::from_iter(
                (0..n).map(|i| late(i).then_some(i as i8 - 20)),
            )),
        ),
        (
            "u16",
            Arc::new(UInt16Array::from_iter_values(
                (0..n).map(|i| i as u16 * 999),
            )),
        ),
        (
            "f32",
            Arc::new(Float32Array::from_iter_values((0..n).map(float))),
        ),
        ("dec", Arc::new(decimals)),
        (
            "date64",
            Arc::new(Date64Array::from_iter_values(
                (0..n).map(|i| i as i64 * 86_400_000),
            )),
        ),
        (
            "time",
            Arc::new(Time64MicrosecondArray::from_iter_values(
                (0..n).map(|i| i as i64),
            )),
        ),
        (
            "ts",
            Arc::new(
                TimestampNanosecondArray::from_iter((0..n).map(|i| late(i).then_some(i as i64)))
                    .with_timezone("+02:00"),
            ),
        ),
        (
            "secs",
            Arc::new(DurationSecondArray::from_iter_values(
                (0..n).map(|i| i as i64),
            )),
        ),
        (
            "flag",
            Arc::new(BooleanArray::from_iter(
                (0..n).map(|i| late(i).then_some(i % 3 == 0)),
            )),
        ),
        (
            "text",
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| late(i).then(|| text(i))),
            )),
        ),
        (
            "bytes",
            Arc::new(BinaryArray::from_iter(
                (0..n).map(|i| late(i).then(|| text(i).as_bytes())),
            )),
        ),
        (
            "large",
            Arc::new(LargeStringArray::from_iter_values((0..n).map(text))),
        ),
        ("dict", Arc::new(dictionary)),
        ("nulls", Arc::new(Int32Array::from(vec![None; n]))),
    ];
    let series = columns
        .into_iter()
        .map(|(name, a)| Series::new(name, a))
        .collect();
    DataFrame::new(series).unwrap()
}

#[test]
fn test_every_dtype_streams_like_eager() {
    let df = every_dtype();
    let keep = || (col("id") % lit(7)).neq(lit(3));
    check(&df.lazy().filter(keep()), df.filter(keep()));
    // Every row of some morsels goes, and the columns are renamed.
    let exprs = || [col("text").alias("t"), col("dict"), col("dec"), col("flag")];
    let lf = df.lazy().filter(col("id").gt(lit(25))).select(exprs());
    check(
        &lf,
        df.filter(col("id").gt(lit(25)))
            .and_then(|f| f.select(exprs())),
    );
}

// ---- Parquet ----

// The fixture five times over (40 rows).
fn forty_rows() -> DataFrame {
    let df = fixture();
    DataFrame::concat(&[df.clone(), df.clone(), df.clone(), df.clone(), df]).unwrap()
}

// `df` written to a Parquet file in row groups of `group_rows` rows, with
// an offset index or without (as pandas writes).
fn parquet_file(df: &DataFrame, group_rows: usize, offset_index: bool) -> TempFile {
    let file = TempFile::new("streaming", "parquet");
    let batch = crate::io::df_to_record_batch(df).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(group_rows))
        .set_data_page_row_count_limit(4)
        .set_write_batch_size(4)
        .set_offset_index_disabled(!offset_index)
        .build();
    let mut writer = parquet::arrow::ArrowWriter::try_new(
        std::fs::File::create(&file.path).unwrap(),
        batch.schema(),
        Some(props),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    file
}

#[test]
fn test_pipelines_over_parquet_scans_stream_like_eager() {
    let written = forty_rows();
    for (group_rows, offset_index) in [(7, true), (7, false), (40, true), (13, false)] {
        let file = parquet_file(&written, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        let scan = || scan_parquet(path).unwrap();
        // Projected or whole, filtered, computed.
        check(
            &scan()
                .filter(col("i32").gt(lit(0)))
                .select([col("s"), col("d")]),
            eager
                .filter(col("i32").gt(lit(0)))
                .and_then(|f| f.select([col("s"), col("d")])),
        );
        let exprs = || {
            [
                (col("i64") * lit(3)).alias("x"),
                col("f32").is_null().alias("n"),
            ]
        };
        check(
            &scan().with_columns(exprs()).filter(col("n").not()),
            eager
                .with_columns(exprs())
                .and_then(|f| f.filter(col("n").not())),
        );
        // Without a filter, the scan is read whole.
        compare(&scan().select(["d", "u8"]), eager.select(["d", "u8"]));
        check(
            &scan().filter(lit(false)).select([col("b")]),
            eager.filter(lit(false)).and_then(|f| f.select([col("b")])),
        );
    }
}

#[test]
fn test_a_parquet_scan_without_rows_streams_like_eager() {
    let written = fixture().head(0);
    let file = parquet_file(&written, 7, true);
    let path = file.path.to_str().unwrap();
    let lf = scan_parquet(path)
        .unwrap()
        .filter(col("b"))
        .select([col("s")]);
    let eager = read_parquet(path)
        .unwrap()
        .filter(col("b"))
        .and_then(|f| f.select([col("s")]));
    compare(&lf, eager);
}

#[test]
fn test_streamed_scan_errors_are_the_eager_chains() {
    // `a + 1` fails in the first row group, and a page of `pad` in the last
    // one cannot be decoded: reading the file comes first.
    let n = 40;
    let mut a = vec![0i32; n];
    a[3] = i32::MAX;
    let written = DataFrame::new(vec![
        Series::from("a", a),
        Series::from("pad", (0..n as i64).collect::<Vec<_>>()),
    ])
    .unwrap();
    let file = parquet_file(&written, 8, true);
    let path = file.path.to_str().unwrap();
    let up = || [(col("a") + lit(1)).alias("up")];
    let keep = || col("pad").gt_eq(lit(0));
    let lf = || {
        scan_parquet(path)
            .unwrap()
            .filter(keep())
            .with_columns(up())
    };
    check(
        &lf(),
        written.filter(keep()).and_then(|f| f.with_columns(up())),
    );

    // The last page of `pad`, from the offset index.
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
    let eager = read_parquet(path)
        .and_then(|f| f.filter(keep()))
        .and_then(|f| f.with_columns(up()));
    assert!(
        matches!(eager, Err(RusticFramesError::Arrow(_))),
        "{eager:?}"
    );
    // Some morsels may run before the bad chunk is read, or none.
    compare(&lf(), eager);
}

#[test]
fn test_default_morsels_stream_large_inputs() {
    // 150,000 rows: three morsels of 65,536 rows at most, in memory or read
    // in row groups of 40,000 (a chunk of four), with and without an offset
    // index.
    let n = 150_000;
    let df = DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from(
            "v",
            (0..n)
                .map(|i| (i % 9 != 0).then_some(i as f64 / 7.0))
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "s",
            (0..n).map(|i| format!("k{}", i % 13)).collect::<Vec<_>>(),
        ),
    ])
    .unwrap();
    let chain = |lf: LazyFrame| {
        lf.filter((col("id") % lit(3)).neq(lit(0)))
            .with_columns([(col("v") * lit(2.0)).alias("w")])
            .select([col("s"), col("w"), col("id")])
    };
    let eager = |df: &DataFrame| {
        df.filter((col("id") % lit(3)).neq(lit(0)))?
            .with_columns([(col("v") * lit(2.0)).alias("w")])?
            .select([col("s"), col("w"), col("id")])
    };
    let in_memory = chain(df.lazy());
    let files = [
        parquet_file(&df, 40_000, true),
        parquet_file(&df, 40_000, false),
    ];
    let scans = files
        .iter()
        .map(|f| chain(scan_parquet(f.path.to_str().unwrap()).unwrap()));
    for lf in std::iter::once(in_memory).chain(scans) {
        let before = morsels_run();
        let whole =
            assert_streams_like_whole_steps(&lf, OptimizeOptions::default(), &[Morsels::DEFAULT]);
        assert!(
            morsels_run() >= before + 3,
            "not streamed:\n{}",
            lf.explain()
        );
        assert_same_outcome(&whole, &eager(&df), "whole steps against eager");
        assert_same_outcome(&lf.collect(), &whole, "collect against whole steps");
    }
}

// Every buffer of `data` and of its children, with its byte length and the
// bytes it holds allocated.
fn buffers(data: &arrow::array::ArrayData) -> Vec<(usize, usize)> {
    let nulls = data.nulls().map(|n| n.buffer());
    let own = data.buffers().iter().chain(nulls);
    let mut sizes: Vec<_> = own.map(|b| (b.len(), b.capacity())).collect();
    sizes.extend(data.child_data().iter().flat_map(buffers));
    sizes
}

#[test]
#[ignore = "M4: bounded collect buffers not implemented yet"]
fn test_streamed_results_hold_about_what_they_use() {
    // A million rows filtered to three: the collected columns hold about
    // the three rows' bytes, not room for every input row.
    let n = 1_000_000;
    let df = DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from(
            "v",
            (0..n)
                .map(|i| (i % 2 == 0).then_some(i as f64))
                .collect::<Vec<_>>(),
        ),
        Series::from("flag", (0..n).map(|i| i % 3 == 0).collect::<Vec<_>>()),
        Series::from(
            "s",
            (0..n).map(|i| format!("k{}", i % 13)).collect::<Vec<_>>(),
        ),
    ])
    .unwrap();
    let keep = col("id")
        .eq(lit(5i64))
        .or(col("id").eq(lit(500_000i64)))
        .or(col("id").eq(lit(999_999i64)));
    let before = morsels_run();
    let got = df.lazy().filter(keep).collect().unwrap();
    assert!(morsels_run() > before, "not streamed");
    assert_eq!(got.shape().0, 3);
    for s in got.columns() {
        for (len, capacity) in buffers(&s.data().to_data()) {
            assert!(
                capacity <= 2 * len + 64,
                "{}: {capacity} bytes held for {len}",
                s.name()
            );
        }
    }
}
