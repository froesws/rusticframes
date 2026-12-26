//! The streaming executor against whole steps.
//!
//! A plan collected with streaming must give what it gives without
//! (`OptimizeOptions::streaming(false)`, the eager call of each step over
//! the whole result of the one before): the same frame bit for bit, or the
//! same error by `Debug`, with any morsel size, on pools of 1, 3 and 22
//! threads (one run on the calling thread without `rayon`). A plan with a
//! group-by may differ in the last digits of its floats (a streamed
//! group-by sums each morsel, then the morsels' sums), so its floats are
//! compared with a tolerance, but it must still give the same frame bit
//! for bit on every pool. Most tests cut their inputs into morsels of a
//! few rows, so that small frames go through many morsels; some run the
//! real sizes over 150,000 rows. Only chains with a filter, or that end
//! in a group-by, stream, so most chains here have one.

use super::{fixture, inputs, on_small_stack};
use crate::io::test_util::TempFile;
use crate::lazy::execute::collect_in;
use crate::lazy::plan::LogicalPlan;
use crate::lazy::stream::{Morsels, morsels_run};
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::test_util::{assert_bit_identical, assert_close};
use crate::{
    AggExpr, AggOptions, CountMode, DataFrame, Expr, GroupByOptions, RusticFramesError, Series,
    col, lit, read_parquet,
};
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

/// Asserts that `got` is `want`: the same frame bit for bit (with floats
/// as close as `assert_close` wants when `close`), or the same error by
/// `Debug`.
#[track_caller]
pub(super) fn assert_same_outcome(
    got: &Result<DataFrame, RusticFramesError>,
    want: &Result<DataFrame, RusticFramesError>,
    what: &str,
    close: bool,
) {
    match (got, want) {
        (Ok(got), Ok(want)) => {
            let same = catch_unwind(AssertUnwindSafe(|| {
                if close {
                    assert_close(got, want)
                } else {
                    assert_bit_identical(got, want)
                }
            }));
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
    let close = aggregates(&lf.plan);
    for &morsels in sizes {
        let runs = on_each_pool(|| collect_in(&lf.plan, options, morsels));
        for (pool, got) in runs.iter().enumerate() {
            let what = format!(
                "{morsels:?} on pool {pool}, {options:?}\nplan:\n{}",
                lf.explain()
            );
            assert_same_outcome(got, &whole, &what, close);
            assert_same_outcome(got, &runs[0], &format!("{what}\nagainst pool 0"), false);
        }
    }
    whole
}

/// Whether `plan` has a group-by.
fn aggregates(plan: &LogicalPlan) -> bool {
    matches!(plan, LogicalPlan::Aggregate { .. })
        || plan.inputs().into_iter().any(|i| aggregates(i))
}

/// [`assert_streams_like_whole_steps`] in [`TINY`] morsels, with every
/// rewrite and with none, and with the eager chain's result as well.
#[track_caller]
pub(super) fn compare(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
        let whole = assert_streams_like_whole_steps(lf, options, &TINY);
        assert_same_outcome(&whole, &eager, "whole steps against eager", false);
    }
}

/// [`compare`], and that streaming cut some input into several morsels.
#[track_caller]
pub(super) fn check(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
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
                AggExpr::size().alias("n"),
            ])
            .select([col("s"), (col("total") * col("n")).alias("x")])
    };
    let eager = |df: &DataFrame| {
        DataFrame::concat(&[df.clone(), df.filter(col("b"))?])?
            .group_by("s")?
            .agg(&[
                AggExpr::sum("i64").alias("total"),
                AggExpr::size().alias("n"),
            ])?
            .select([col("s"), (col("total") * col("n")).alias("x")])
    };
    check_inputs(lazy, eager);
}

// `a` overflows `+ 1` on row 5 only; `big` overflows `* 2` on row 0 only,
// which is in an earlier morsel; `c` is 1 everywhere but row 0, where it is
// large.
pub(super) fn overflowing() -> DataFrame {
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
pub(super) fn forty_rows() -> DataFrame {
    let df = fixture();
    DataFrame::concat(&[df.clone(), df.clone(), df.clone(), df.clone(), df]).unwrap()
}

// `df` written to a Parquet file in row groups of `group_rows` rows, with
// an offset index or without (as pandas writes).
pub(super) fn parquet_file(df: &DataFrame, group_rows: usize, offset_index: bool) -> TempFile {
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
        assert_same_outcome(&whole, &eager(&df), "whole steps against eager", false);
        assert_same_outcome(&lf.collect(), &whole, "collect against whole steps", false);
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

// ---- group-bys ----

// Every aggregate over the fixture's columns: exact ones, float sums and
// means with NaN skipped and not, extremes of floats (with -0.0, NaN) and
// dates.
fn every_agg() -> Vec<AggExpr> {
    let keep_nan = AggOptions::new().skipna(false);
    vec![
        AggExpr::size(),
        AggExpr::sum("i32"),
        AggExpr::sum("i64"),
        AggExpr::sum("u8"),
        AggExpr::sum("f32"),
        AggExpr::sum("f64"),
        AggExpr::sum_with("f64", keep_nan).alias("f64_nan_sum"),
        AggExpr::mean("i32"),
        AggExpr::mean("f32"),
        AggExpr::mean_with("f64", keep_nan),
        AggExpr::min("f64"),
        AggExpr::max("f32"),
        AggExpr::min("d").alias("first_day"),
        AggExpr::max("i64"),
    ]
}

// Each kind of key alone and in pairs, with each option.
fn group_bys() -> Vec<(Vec<&'static str>, GroupByOptions)> {
    let keys: [&[&str]; 7] = [
        &["s"],
        &["i32"],
        &["f64"],
        &["d"],
        &["u8"],
        &["b", "s"],
        &["f32", "i64"],
    ];
    let mut out = Vec::new();
    for k in keys {
        for (dropna, nan_is_null) in [(false, true), (true, true), (false, false), (true, false)] {
            let options = GroupByOptions::new()
                .dropna(dropna)
                .nan_is_null(nan_is_null);
            out.push((k.to_vec(), options));
        }
    }
    out
}

#[test]
fn test_group_bys_stream_like_eager() {
    // Over the frame itself: a group-by streams without a filter.
    for (keys, options) in group_bys() {
        check_inputs(
            |df| df.lazy().group_by_with(&keys, options).agg(&every_agg()),
            |df| df.group_by_with(&keys, options)?.agg(&every_agg()),
        );
    }
}

#[test]
fn test_sizes_stream_like_eager() {
    let aggs = [
        AggExpr::size(),
        AggExpr::sum("f64"),
        AggExpr::size().alias("n"),
    ];
    for (keys, options) in group_bys() {
        check_inputs(
            |df| df.lazy().group_by_with(&keys, options).size(),
            |df| df.group_by_with(&keys, options)?.size(),
        );
        check_inputs(
            |df| df.lazy().group_by_with(&keys, options).agg(&aggs),
            |df| df.group_by_with(&keys, options)?.agg(&aggs),
        );
    }
}

// Every count of every column of the fixture, in each mode.
fn every_count() -> Vec<AggExpr> {
    let mut out = vec![AggExpr::size()];
    for c in ["i32", "i64", "u8", "f32", "f64", "s", "b", "d"] {
        out.push(AggExpr::count(c));
        out.push(AggExpr::count_with(c, CountMode::Null).alias(&format!("{c}_null")));
        out.push(AggExpr::count_with(c, CountMode::All).alias(&format!("{c}_all")));
    }
    out
}

#[test]
fn test_counts_stream_like_eager() {
    for (keys, options) in group_bys() {
        check_inputs(
            |df| df.lazy().group_by_with(&keys, options).agg(&every_count()),
            |df| df.group_by_with(&keys, options)?.agg(&every_count()),
        );
        let keep = || col("i32").is_not_null();
        check_inputs(
            |df| {
                df.lazy()
                    .filter(keep())
                    .group_by_with(&keys, options)
                    .count("f64")
            },
            |df| {
                df.filter(keep())?
                    .group_by_with(&keys, options)?
                    .count("f64")
            },
        );
    }
}

#[test]
fn test_arrow_counts_stream_like_eager() {
    let arrow = AggOptions::new().skipna(false);
    let aggs: Vec<AggExpr> = ["f32", "f64", "i32", "s"]
        .into_iter()
        .flat_map(|c| {
            [
                AggExpr::count_with_options(c, CountMode::Valid, arrow),
                AggExpr::count_with_options(c, CountMode::Null, arrow).alias(&format!("{c}_null")),
            ]
        })
        .chain([AggExpr::count("f64").alias("pandas")])
        .collect();
    for (keys, options) in group_bys() {
        check_inputs(
            |df| df.lazy().group_by_with(&keys, options).agg(&aggs),
            |df| df.group_by_with(&keys, options)?.agg(&aggs),
        );
    }
}

// `v` (1.0, 1.0, NaN, null, null, 2.0, NaN, 1.0) of the groups `k`
// (a, a, a, b, b, b, a, b), as the runs or the dictionary of a dictionary.
fn doubly_encoded() -> [DataFrame; 2] {
    use arrow::array::{ArrayRef, DictionaryArray, Float64Array, Int32Array, RunArray};
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;
    let inner = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), None, Some(3), Some(1), Some(0)]),
        Arc::new(Float64Array::from(vec![
            Some(1.0),
            Some(f64::NAN),
            None,
            Some(2.0),
        ])),
    )
    .unwrap();
    let ends = Int32Array::from(vec![2, 3, 5, 6, 7, 8]);
    let runs = RunArray::<Int32Type>::try_new(&ends, &inner).unwrap();
    let keys = Int32Array::from(vec![0, 0, 1, 2, 2, 3, 4, 5]);
    let dict = DictionaryArray::<Int32Type>::try_new(keys, Arc::new(inner)).unwrap();
    [Arc::new(runs) as ArrayRef, Arc::new(dict)].map(|v| {
        DataFrame::new(vec![
            Series::from("k", vec!["a", "a", "a", "b", "b", "b", "a", "b"]),
            Series::new("v", v),
        ])
        .unwrap()
    })
}

#[test]
fn test_counts_of_doubly_encoded_floats_stream_like_eager() {
    let aggs = [
        AggExpr::count("v"),
        AggExpr::count_with("v", CountMode::Null).alias("missing"),
        AggExpr::count_with_options("v", CountMode::Valid, AggOptions::new().skipna(false))
            .alias("arrow"),
    ];
    for df in doubly_encoded() {
        let eager = df.group_by("k").and_then(|g| g.agg(&aggs));
        let out = eager.as_ref().unwrap();
        assert_eq!(out.row(0).unwrap(), ["a", "2", "2", "4"]);
        assert_eq!(out.row(1).unwrap(), ["b", "2", "2", "2"]);
        check(&df.lazy().group_by("k").agg(&aggs), eager);
    }
}

#[test]
fn test_counts_of_sliced_encoded_columns_stream_like_eager() {
    use arrow::array::{
        ArrayRef, DictionaryArray, Float16Array, Int32Array, RunArray, StringArray,
    };
    use arrow::datatypes::{ArrowPrimitiveType, Float16Type, Int32Type};
    use std::sync::Arc;
    type Half = <Float16Type as ArrowPrimitiveType>::Native;
    let half = |values: &[Option<f32>]| {
        Float16Array::from_iter(values.iter().map(|v| v.map(Half::from_f32)))
    };
    let (one, nan) = (Some(1.0), Some(f32::NAN));
    // Rows 1.. of each are 1.0, NaN, null, null, NaN, 1.0, 1.0.
    let plain = half(&[nan, one, nan, None, None, nan, one, one]);
    let keys = [1, 0, 1, 2, 2, 1, 0, 0].map(Some);
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from_iter(keys),
        Arc::new(half(&[one, nan, None])),
    )
    .unwrap();
    let runs = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![1, 2, 3, 5, 6, 8]),
        &half(&[nan, one, nan, None, nan, one]),
    )
    .unwrap();
    // A string has no NaN: only the nulls in the values are missing.
    let strings = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from_iter(keys),
        Arc::new(StringArray::from(vec![Some("a"), Some("NaN"), None])),
    )
    .unwrap();
    let aggs = [
        AggExpr::count("v"),
        AggExpr::count_with("v", CountMode::Null).alias("missing"),
        AggExpr::count_with_options("v", CountMode::Null, AggOptions::new().skipna(false))
            .alias("nulls"),
    ];
    let columns: [(ArrayRef, [[&str; 4]; 3]); 4] = {
        let floats = [
            ["a", "1", "1", "0"],
            ["b", "1", "1", "1"],
            ["c", "1", "2", "1"],
        ];
        let texts = [
            ["a", "2", "0", "0"],
            ["b", "1", "1", "1"],
            ["c", "2", "1", "1"],
        ];
        [
            (Arc::new(plain), floats),
            (Arc::new(dict), floats),
            (Arc::new(runs), floats),
            (Arc::new(strings), texts),
        ]
    };
    for (data, want) in columns {
        let df = DataFrame::new(vec![
            Series::from("k", vec!["a", "c", "b", "c", "a", "b", "c"]),
            Series::new("v", data.slice(1, 7)),
        ])
        .unwrap();
        let eager = df.group_by("k").and_then(|g| g.agg(&aggs));
        let out = eager.as_ref().unwrap();
        for (row, want) in want.iter().enumerate() {
            assert_eq!(out.row(row).unwrap(), want, "{}", data.data_type());
        }
        check(&df.lazy().group_by("k").agg(&aggs), eager);
    }
}

#[test]
fn test_default_morsels_stream_large_counts() {
    // 150,000 rows in three morsels: few groups, many, and one per row, so
    // the merge also finishes on several threads.
    let n = 150_000;
    let df = DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from("k", (0..n as i64).map(|i| i % 1_000).collect::<Vec<_>>()),
        Series::from(
            "v",
            (0..n)
                .map(|i| match i % 9 {
                    0 => None,
                    1 => Some(f64::NAN),
                    _ => Some(i as f64),
                })
                .collect::<Vec<_>>(),
        ),
        Series::new(
            "s",
            std::sync::Arc::new(arrow::array::StringArray::from(
                (0..n)
                    .map(|i| (i % 4 != 0).then(|| format!("k{}", i % 13)))
                    .collect::<Vec<_>>(),
            )),
        ),
    ])
    .unwrap();
    let aggs = [
        AggExpr::count("v"),
        AggExpr::count_with("v", CountMode::Null).alias("v_null"),
        AggExpr::count("s"),
        AggExpr::count_with("s", CountMode::All).alias("s_all"),
        AggExpr::size(),
    ];
    for keys in [&["s"][..], &["k"], &["id"], &["k", "s"]] {
        let lf = df.lazy().group_by_columns(keys).agg(&aggs);
        let eager = df.group_by_columns(keys).and_then(|g| g.agg(&aggs));
        let before = morsels_run();
        let whole =
            assert_streams_like_whole_steps(&lf, OptimizeOptions::default(), &[Morsels::DEFAULT]);
        assert!(
            morsels_run() >= before + 3,
            "not streamed:\n{}",
            lf.explain()
        );
        assert_same_outcome(&whole, &eager, "whole steps against eager", false);
        assert_same_outcome(&lf.collect(), &eager, "collect against eager", false);
    }
}

#[test]
fn test_group_bys_after_chains_stream_like_eager() {
    // Computed floats that are not sums of powers of two, so their sums
    // round differently in another order.
    let exprs = || {
        [
            (col("f64") * lit(0.1)).alias("x"),
            (col("i32") * lit(3)).alias("y"),
        ]
    };
    let aggs = || {
        [
            AggExpr::sum("x"),
            AggExpr::mean("x"),
            AggExpr::sum("y"),
            AggExpr::max("x"),
            AggExpr::size(),
        ]
    };
    let keep = || col("i64").is_not_null();
    check_inputs(
        |df| {
            df.lazy()
                .filter(keep())
                .with_columns(exprs())
                .group_by_columns(&["s", "b"])
                .agg(&aggs())
        },
        |df| {
            df.filter(keep())?
                .with_columns(exprs())?
                .group_by_columns(&["s", "b"])?
                .agg(&aggs())
        },
    );
    // Without a filter, and under another step.
    check_inputs(
        |df| {
            df.lazy()
                .select(exprs())
                .group_by("y")
                .agg(&aggs()[..2])
                .sort_by_desc("x_sum")
        },
        |df| {
            df.select(exprs())?
                .group_by("y")?
                .agg(&aggs()[..2])?
                .sort_by_desc("x_sum")
        },
    );
}

// `v` (Int64 or UInt64, as `unsigned` says) over one group `k`.
fn sums(values: &[i128], unsigned: bool) -> DataFrame {
    let v = if unsigned {
        Series::from("v", values.iter().map(|&v| v as u64).collect::<Vec<_>>())
    } else {
        Series::from("v", values.iter().map(|&v| v as i64).collect::<Vec<_>>())
    };
    let k = Series::from("k", vec!["a"; values.len()]);
    DataFrame::new(vec![k, v]).unwrap()
}

#[test]
fn test_streamed_group_by_errors_are_the_eager_ones() {
    let max = i64::MAX as i128;
    let umax = u64::MAX as i128;
    for df in [
        // Some morsels' sums do not fit, the group's does.
        sums(&[max, max, -max, -max, 0], false),
        // The group's sum does not fit, no morsel's does with one row.
        sums(&[max, 1, 0, 0, 0], false),
        sums(&[umax, 0, 1, 0], true),
        sums(&[umax, umax, 0, 0], true),
    ] {
        let lf = df.lazy().group_by("k").sum("v");
        check(&lf, df.group_by("k").and_then(|g| g.sum("v")));
        // And the mean of the same values, which does not overflow.
        let lf = df.lazy().group_by("k").mean("v");
        check(&lf, df.group_by("k").and_then(|g| g.mean("v")));
    }
    let lf = sums(&[max, 1, 0, 0, 0], false)
        .lazy()
        .group_by("k")
        .sum("v");
    let err = lf.collect().unwrap_err();
    assert!(
        matches!(&err, RusticFramesError::ArithmeticOverflow(m) if m.contains("'v'")),
        "{err:?}"
    );
    // A step before the group-by fails first.
    let df = overflowing();
    let up = || [(col("a") + lit(1)).alias("up")];
    check(
        &df.lazy().with_columns(up()).group_by("c").sum("up"),
        df.with_columns(up())
            .and_then(|f| f.group_by("c")?.sum("up")),
    );
}

#[test]
fn test_group_bys_over_parquet_scans_stream_like_eager() {
    let written = forty_rows();
    for (group_rows, offset_index) in [(7, true), (40, false), (13, false)] {
        let file = parquet_file(&written, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        let scan = || scan_parquet(path).unwrap();
        for (keys, options) in group_bys().into_iter().step_by(3) {
            check(
                &scan().group_by_with(&keys, options).agg(&every_agg()),
                eager
                    .group_by_with(&keys, options)
                    .and_then(|g| g.agg(&every_agg())),
            );
        }
        let keep = || col("i32").gt(lit(0));
        check(
            &scan().filter(keep()).group_by("s").mean("f64"),
            eager
                .filter(keep())
                .and_then(|f| f.group_by("s")?.mean("f64")),
        );
    }
}

#[test]
fn test_default_morsels_stream_large_group_bys() {
    // 150,000 rows in three morsels of 65,536 rows at most, in memory or
    // read in row groups of 40,000: few groups (strings), many (a dense
    // integer key) and one per row; the float sums are not exact.
    let n = 150_000;
    let df = DataFrame::new(vec![
        Series::from("id", (0..n as i64).collect::<Vec<_>>()),
        Series::from("k", (0..n as i64).map(|i| i % 1_000).collect::<Vec<_>>()),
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
    let aggs = || {
        [
            AggExpr::sum("v"),
            AggExpr::mean("v"),
            AggExpr::min("id"),
            AggExpr::sum("id"),
            AggExpr::size(),
        ]
    };
    let file = parquet_file(&df, 40_000, false);
    let sources = [
        df.lazy(),
        scan_parquet(file.path.to_str().unwrap()).unwrap(),
    ];
    for source in sources {
        for keys in [&["s"][..], &["k"], &["id"], &["k", "s"]] {
            let keep = || (col("id") % lit(3)).neq(lit(0));
            let plans = [
                (
                    source.group_by_columns(keys).agg(&aggs()),
                    df.group_by_columns(keys).and_then(|g| g.agg(&aggs())),
                ),
                (
                    source.filter(keep()).group_by_columns(keys).agg(&aggs()),
                    df.filter(keep())
                        .and_then(|f| f.group_by_columns(keys)?.agg(&aggs())),
                ),
            ];
            for (lf, eager) in plans {
                let before = morsels_run();
                let whole = assert_streams_like_whole_steps(
                    &lf,
                    OptimizeOptions::default(),
                    &[Morsels::DEFAULT],
                );
                assert!(
                    morsels_run() >= before + 3,
                    "not streamed:\n{}",
                    lf.explain()
                );
                assert_same_outcome(&whole, &eager, "whole steps against eager", false);
                assert_same_outcome(&lf.collect(), &whole, "collect against whole steps", true);
            }
        }
    }
}

// ---- filters over Parquet scans ----

// `n` rows in the order of `k` (0, 1, ...): a filter on `k` keeps or drops
// long runs of rows, as a filter on the sort key of a file does. `f` has
// nulls and NaNs, `s` and `b` nulls, `v` floats whose sums round
// differently in another order, and `a` is 0 but on row `bad`, where `+ 1`
// overflows.
fn in_key_order(n: usize, bad: usize) -> DataFrame {
    let i = 0..n;
    DataFrame::new(vec![
        Series::from("k", i.clone().map(|i| i as i64).collect::<Vec<_>>()),
        Series::new(
            "d",
            std::sync::Arc::new(arrow::array::Date32Array::from(
                i.clone().map(|i| 9000 + (i / 4) as i32).collect::<Vec<_>>(),
            )),
        ),
        Series::from(
            "s",
            i.clone()
                .map(|i| (i % 11 != 0).then(|| ["s0", "s1", "s2", "s3", "s4"][i % 5]))
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "f",
            i.clone()
                .map(|i| match (i % 7, i % 13) {
                    (0, _) => None,
                    (_, 0) => Some(f64::NAN),
                    _ => Some(i as f64 / 10.0),
                })
                .collect::<Vec<_>>(),
        ),
        Series::from("v", i.clone().map(|i| i as f64 / 7.0).collect::<Vec<_>>()),
        Series::from("g", i.clone().map(|i| (i % 3) as i32).collect::<Vec<_>>()),
        Series::from(
            "a",
            i.clone()
                .map(|i| if i == bad { i32::MAX } else { 0 })
                .collect::<Vec<_>>(),
        ),
        Series::from(
            "b",
            i.map(|i| (i % 4 != 0).then_some(i % 3 == 0))
                .collect::<Vec<_>>(),
        ),
    ])
    .unwrap()
}

// Filters that keep or drop long runs of `in_key_order(n, _)` (the first
// rows, the last ones, a run in the middle, short periodic runs, nothing,
// everything), filters with nulls and NaNs, and filters of strings,
// booleans and dates.
fn run_filters(n: i64) -> Vec<Expr> {
    vec![
        col("k").lt(lit(n / 6)),
        col("k").gt_eq(lit(n - n / 5)),
        col("k").gt_eq(lit(n / 3)) & col("k").lt(lit(n / 2)),
        (col("k") % lit(n / 4)).lt(lit(3i64)),
        col("k").gt(lit(n)),
        col("k").gt_eq(lit(0i64)),
        col("k").lt(lit(n / 3)) | col("f").gt(lit(n as f64 / 20.0)),
        col("f").neq(lit(1.5)),
        col("s").is_in(["s1", "s3"]) & col("k").lt(lit(n / 2)),
        col("s").starts_with("s4").not(),
        col("b"),
        col("b").is_null() & col("k").gt(lit(n / 2)),
        col("d").lt(crate::lit_date(1994, 9, 1)),
    ]
}

// Morsels whose boundaries, counted from the first row of each chunk of
// row groups of 8 rows, fall on multiples of the morsel size from the first
// row of the file, as a frame's do.
const ALIGNED: [Morsels; 3] = [
    Morsels {
        rows: 2,
        chunk_rows: 1,
    },
    Morsels {
        rows: 4,
        chunk_rows: 8,
    },
    Morsels {
        rows: 8,
        chunk_rows: 16,
    },
];

#[test]
fn test_filters_over_parquet_scans_stream_like_eager() {
    let written = in_key_order(64, 64);
    for offset_index in [true, false] {
        let file = parquet_file(&written, 8, offset_index);
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        let scan = || scan_parquet(path).unwrap();
        for keep in run_filters(64) {
            check(
                &scan()
                    .filter(keep.clone())
                    .select([col("v"), col("s"), col("d")]),
                eager
                    .filter(keep.clone())
                    .and_then(|f| f.select([col("v"), col("s"), col("d")])),
            );
            let w = || [(col("v") * lit(3.0)).alias("w")];
            check(
                &scan().filter(keep.clone()).with_columns(w()),
                eager.filter(keep.clone()).and_then(|f| f.with_columns(w())),
            );
            check(
                &scan().filter(keep.clone()).group_by("g").sum("v"),
                eager
                    .filter(keep.clone())
                    .and_then(|f| f.group_by("g")?.sum("v")),
            );
        }
    }
}

#[test]
fn test_filtered_parquet_group_bys_cut_morsels_like_frames() {
    // Morsels are cut from the rows read, before the filter: a streamed
    // group-by over the file, with morsels on the same boundaries as the
    // frame's, sums the same rows in the same morsels, bit for bit.
    let written = in_key_order(64, 64);
    let file = parquet_file(&written, 8, true);
    let path = file.path.to_str().unwrap();
    let aggs = || {
        [
            AggExpr::sum("v"),
            AggExpr::mean("v"),
            AggExpr::sum("f"),
            AggExpr::max("f"),
            AggExpr::size(),
        ]
    };
    for keep in run_filters(64) {
        let plan = |lf: LazyFrame| lf.filter(keep.clone()).group_by("g").agg(&aggs());
        let (scan, frame) = (plan(scan_parquet(path).unwrap()), plan(written.lazy()));
        for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
            for morsels in ALIGNED {
                let runs = on_each_pool(|| {
                    (
                        collect_in(&scan.plan, options, morsels),
                        collect_in(&frame.plan, options, morsels),
                    )
                });
                for (scanned, in_memory) in &runs {
                    let what = format!("{keep} in {morsels:?}, {options:?}");
                    assert_same_outcome(scanned, in_memory, &what, false);
                }
            }
        }
    }
}

#[test]
fn test_filtered_parquet_scan_errors_are_the_eager_ones() {
    // `a + 1` overflows on row 45, in the sixth row group, after row groups
    // that a filter on `k` drops whole.
    let written = in_key_order(64, 45);
    let file = parquet_file(&written, 8, true);
    let path = file.path.to_str().unwrap();
    let eager = read_parquet(path).unwrap();
    let scan = || scan_parquet(path).unwrap();
    let up = || (col("a") + lit(1)).alias("up");
    // In the filter itself, over rows it keeps or drops.
    for keep in [
        col("k").gt_eq(lit(40i64)) & up().gt(lit(0)),
        col("k").lt(lit(8i64)) | up().gt(lit(0)),
    ] {
        let lf = scan().filter(keep.clone()).select([col("v")]);
        check(
            &lf,
            eager
                .filter(keep.clone())
                .and_then(|f| f.select([col("v")])),
        );
        let err = lf.collect().unwrap_err();
        assert!(err.to_string().contains("index 45"), "{err}");
    }
    // In a step after the filter: the index is the row's among those kept.
    let lf = scan().filter(col("k").gt_eq(lit(40i64))).select([up()]);
    check(
        &lf,
        eager
            .filter(col("k").gt_eq(lit(40i64)))
            .and_then(|f| f.select([up()])),
    );
    let err = lf.collect().unwrap_err();
    assert!(err.to_string().contains("index 5"), "{err}");
    let lf = scan()
        .filter(col("k").gt_eq(lit(40i64)))
        .with_columns([up()])
        .group_by("g")
        .sum("up");
    check(
        &lf,
        eager
            .filter(col("k").gt_eq(lit(40i64)))
            .and_then(|f| f.with_columns([up()])?.group_by("g")?.sum("up")),
    );
}

#[test]
fn test_filters_over_parquet_scans_of_many_pages_stream_like_eager() {
    // 20,000 rows in row groups of 4,000 and pages of 500, read in morsels
    // of 1,000: a filter on `k` keeps or drops whole pages.
    let n = 20_000;
    let written = in_key_order(n, n);
    let morsels = Morsels {
        rows: 1_000,
        chunk_rows: 4_000,
    };
    for offset_index in [true, false] {
        let file = TempFile::new("streaming", "parquet");
        let batch = crate::io::df_to_record_batch(&written).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(4_000))
            .set_data_page_row_count_limit(500)
            .set_write_batch_size(500)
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
        let path = file.path.to_str().unwrap();
        let eager = read_parquet(path).unwrap();
        for keep in run_filters(n as i64) {
            let lf = scan_parquet(path).unwrap().filter(keep.clone()).select([
                col("k"),
                col("s"),
                col("f"),
            ]);
            let before = morsels_run();
            let whole =
                assert_streams_like_whole_steps(&lf, OptimizeOptions::default(), &[morsels]);
            assert!(morsels_run() > before, "not streamed:\n{}", lf.explain());
            let want = eager
                .filter(keep.clone())
                .and_then(|f| f.select([col("k"), col("s"), col("f")]));
            assert_same_outcome(&whole, &want, "whole steps against eager", false);
            // A group-by sums the same morsels as over the frame.
            let plan = |lf: LazyFrame| {
                lf.filter(keep.clone()).group_by("g").agg(&[
                    AggExpr::sum("v"),
                    AggExpr::mean("f"),
                    AggExpr::size(),
                ])
            };
            let scanned = on_each_pool(|| {
                collect_in(
                    &plan(scan_parquet(path).unwrap()).plan,
                    OptimizeOptions::default(),
                    morsels,
                )
            });
            let in_memory = collect_in(
                &plan(written.lazy()).plan,
                OptimizeOptions::default(),
                morsels,
            );
            for got in &scanned {
                assert_same_outcome(got, &in_memory, &format!("{keep}"), false);
            }
        }
    }
}
