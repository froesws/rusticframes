//! Projection pushdown into Parquet scans: a scan reads only the columns
//! the plan needs. Plans are printed with this rule alone, so later rules
//! do not change the expected text; results are checked under every
//! setting against `read_parquet` followed by the same eager steps.

use super::scan_parquet::{file_of, path};
use super::{check_optimized, fixture, inputs, optimized};
use crate::io::test_util::TempFile;
use crate::lazy::{LazyFrame, OptimizeOptions, scan_parquet};
use crate::{AggExpr, DataFrame, RusticFramesError, Series, col, lit, read_parquet};
use arrow::array::{Date32Array, StringArray};
use std::sync::Arc;

fn projection_alone() -> OptimizeOptions {
    OptimizeOptions::none().projection_pushdown(true)
}

// The plan `lf` runs with projection pushdown alone.
fn pruned(lf: &LazyFrame) -> String {
    lf.explain_optimized_with(projection_alone()).unwrap()
}

// Asserts the pruned plan's text, and that every setting gives `eager`.
#[track_caller]
fn assert_pruned(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>, expected: &str) {
    assert_eq!(pruned(lf), expected, "plan as built:\n{}", lf.explain());
    check_optimized(lf, eager);
}

#[test]
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_a_parquet_scan_reads_only_the_needed_columns_in_file_order() {
    // Every dtype, nulls, NaN, -0.0; the fixture, its first row, zero rows.
    for df in inputs() {
        let file = file_of(&df, "proj_scan");
        let p = path(&file);
        let lf = scan_parquet(p).unwrap();
        let read = || read_parquet(p).unwrap();
        assert_pruned(
            &lf.select_exprs([col("d"), col("i32")]),
            read().select_exprs([col("d"), col("i32")]),
            &format!("SELECT [d, i32]\n  SCAN PARQUET \"{p}\" [i32, d]\n"),
        );
        assert_pruned(
            &lf.filter(col("f64").gt(lit(0.0))).select_exprs([col("s")]),
            read()
                .filter(col("f64").gt(lit(0.0)))
                .and_then(|d| d.select_exprs([col("s")])),
            &format!("SELECT [s]\n  FILTER f64 > 0.0\n    SCAN PARQUET \"{p}\" [f64, s]\n"),
        );
        assert_pruned(
            &lf.group_by_columns(&["s"])
                .agg(&[AggExpr::sum("u8"), AggExpr::mean("f32")]),
            read()
                .group_by_columns(&["s"])
                .and_then(|g| g.agg(&[AggExpr::sum("u8"), AggExpr::mean("f32")])),
            &format!(
                "AGGREGATE BY [s] [sum(u8), mean(f32)]\n  SCAN PARQUET \"{p}\" [u8, f32, s]\n"
            ),
        );
        // A derived column: its inputs are read, the rest is not.
        assert_pruned(
            &lf.with_columns([(col("f64") * lit(2.0)).alias("x")])
                .select_exprs([col("x"), col("b")]),
            read()
                .with_columns([(col("f64") * lit(2.0)).alias("x")])
                .and_then(|d| d.select_exprs([col("x"), col("b")])),
            &format!(
                "SELECT [x, b]\n  WITH_COLUMNS [f64 * 2.0 AS x]\n    SCAN PARQUET \"{p}\" [f64, b]\n"
            ),
        );
    }
}

#[test]
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_a_parquet_scan_needing_every_column_has_no_column_list() {
    let file = file_of(&fixture(), "proj_scan_all");
    let p = path(&file);
    let lf = scan_parquet(p).unwrap();
    for plan in [
        lf.clone(),
        lf.filter(col("i32").gt(lit(0))),
        lf.with_columns([(col("f64") * lit(2.0)).alias("x")]),
        lf.sort_by_desc("s").head(3),
    ] {
        assert_eq!(pruned(&plan), plan.explain());
    }
    // Every column, in another order: the select stays, the scan reads all.
    let reversed: Vec<_> = fixture()
        .column_names()
        .into_iter()
        .rev()
        .map(col)
        .collect();
    let plan = lf.select_exprs(reversed.clone());
    assert_pruned(
        &plan,
        read_parquet(p).unwrap().select_exprs(reversed),
        &plan.explain(),
    );
    // A projection that turns out to need every column of a narrower file.
    let narrow = fixture().select_exprs([col("i32"), col("s")]).unwrap();
    let file = file_of(&narrow, "proj_scan_narrow");
    let q = path(&file);
    let plan = scan_parquet(q)
        .unwrap()
        .select_exprs([col("s"), col("i32")]);
    assert_pruned(
        &plan,
        read_parquet(q)
            .unwrap()
            .select_exprs([col("s"), col("i32")]),
        &format!("SELECT [s, i32]\n  SCAN PARQUET \"{q}\"\n"),
    );
    // With a column fewer needed, the list appears (and the select, now
    // an identity, goes).
    assert_eq!(
        pruned(&scan_parquet(q).unwrap().select_exprs([col("s")])),
        format!("SCAN PARQUET \"{q}\" [s]\n")
    );
}

// `df` written with row groups of at most `rows` rows.
fn file_with_row_groups(df: &DataFrame, stem: &str, rows: usize) -> TempFile {
    let file = TempFile::new(stem, "parquet");
    let batch = crate::io::df_to_record_batch(df).unwrap();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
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
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_a_projected_read_is_the_full_read_then_select_across_row_groups() {
    let n = 10_000i64;
    let floats = (0..n).map(|i| match i % 7 {
        0 => None,
        1 => Some(f64::NAN),
        2 => Some(-0.0),
        _ => Some(i as f64 / 3.0),
    });
    let dates = Date32Array::from(
        (0..n)
            .map(|i| (i % 5 != 0).then_some(9000 + i as i32))
            .collect::<Vec<_>>(),
    );
    let strings: Vec<Option<String>> = (0..n)
        .map(|i| (i % 3 != 0).then(|| format!("k{}", i % 11)))
        .collect();
    let df = DataFrame::new(vec![
        Series::from("id", (0..n).collect::<Vec<i64>>()),
        Series::from("f", floats.collect::<Vec<_>>()),
        Series::new("s", Arc::new(StringArray::from(strings))),
        Series::new("d", Arc::new(dates)),
        Series::from("flag", (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>()),
    ])
    .unwrap();
    let file = file_with_row_groups(&df, "proj_scan_groups", 1_000);
    let p = path(&file);
    let groups = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        std::fs::File::open(p).unwrap(),
    )
    .unwrap()
    .metadata()
    .num_row_groups();
    assert_eq!(groups, 10);
    let lf = scan_parquet(p).unwrap();
    let read = || read_parquet(p).unwrap();
    assert_pruned(
        &lf.select_exprs([col("s"), col("f"), col("d")]),
        read().select_exprs([col("s"), col("f"), col("d")]),
        &format!("SELECT [s, f, d]\n  SCAN PARQUET \"{p}\" [f, s, d]\n"),
    );
    assert_pruned(
        &lf.filter(col("flag")).select_exprs([col("id")]),
        read()
            .filter(col("flag"))
            .and_then(|d| d.select_exprs([col("id")])),
        &format!("SELECT [id]\n  FILTER flag\n    SCAN PARQUET \"{p}\" [id, flag]\n"),
    );
    // The projected scan alone, run as is, is the full read's columns.
    let once = optimized(&lf.select_exprs([col("d"), col("id")]), projection_alone());
    let projected = once.collect_with(OptimizeOptions::none()).unwrap();
    crate::test_util::assert_bit_identical(
        &projected,
        &read().select_exprs([col("d"), col("id")]).unwrap(),
    );
}

#[test]
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_a_changed_file_gives_the_same_schema_mismatch_projected_or_not() {
    let file = file_of(&fixture(), "proj_scan_changed");
    let p = path(&file);
    let then = read_parquet(p).unwrap();
    let lf = scan_parquet(p)
        .unwrap()
        .select_exprs([col("d"), col("i32")]);
    assert_eq!(
        pruned(&lf),
        format!("SELECT [d, i32]\n  SCAN PARQUET \"{p}\" [i32, d]\n")
    );
    let text = |df: &DataFrame| {
        df.columns()
            .iter()
            .map(|s| format!("{}: {}", s.name(), s.dtype()))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let others = [
        // A column the query does not need is gone.
        fixture().select_exprs([col("i32"), col("d")]).unwrap(),
        // A column the query does not need changed its dtype.
        fixture().with_columns([col("i32").alias("u8")]).unwrap(),
        // A needed one did.
        fixture().with_columns([col("i64").alias("i32")]).unwrap(),
        // Same columns, another order.
        fixture()
            .select_exprs(fixture().column_names().into_iter().rev().map(col))
            .unwrap(),
    ];
    for other in others {
        crate::write_parquet(&other, p).unwrap();
        let now = read_parquet(p).unwrap();
        let expected = RusticFramesError::SchemaMismatch(format!(
            "{p:?} changed after scan_parquet: its columns were [{}], now [{}]",
            text(&then),
            text(&now)
        ));
        // The message as built, and under every setting.
        check_optimized(&lf, Err(expected));
        let err = optimized(&lf, projection_alone())
            .collect_with(OptimizeOptions::none())
            .unwrap_err();
        assert!(
            matches!(err, RusticFramesError::SchemaMismatch(_)),
            "{err:?}"
        );
    }
}

#[test]
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_a_scan_needed_only_for_its_row_count_reads_its_first_column() {
    for df in inputs() {
        let file = file_of(&df, "proj_scan_count");
        let p = path(&file);
        let lf = scan_parquet(p).unwrap();
        assert_pruned(
            &lf.select_exprs([lit(1)]),
            read_parquet(p).unwrap().select_exprs([lit(1)]),
            &format!("SELECT [1]\n  SCAN PARQUET \"{p}\" [i32]\n"),
        );
    }
}

#[test]
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_projected_scans_under_concat_and_a_self_join() {
    let file = file_of(&fixture(), "proj_scan_shared");
    let p = path(&file);
    let lf = scan_parquet(p).unwrap();
    let read = || read_parquet(p).unwrap();
    // The projected scan's schema is its columns: the first concat input
    // needs no select, the filtered one does (it also gives `b`); the
    // select on top only repeats the concat's columns and goes.
    let concat = LazyFrame::concat(&[lf.clone(), lf.filter(col("b"))]).select_exprs([col("s")]);
    let filtered = read().filter(col("b")).unwrap();
    assert_pruned(
        &concat,
        DataFrame::concat(&[read(), filtered]).and_then(|d| d.select_exprs([col("s")])),
        &format!(
            "CONCAT\n  SCAN PARQUET \"{p}\" [s]\n  SELECT [s]\n    FILTER b\n      SCAN PARQUET \"{p}\" [s, b]\n"
        ),
    );
    // One scan on both sides, each side projected for its own use.
    let join =
        lf.join_inner(&lf, "i32", "i32")
            .select_exprs([col("s"), col("f64"), col("s_right")]);
    assert_pruned(
        &join,
        read()
            .join_inner(&read(), "i32", "i32")
            .and_then(|d| d.select_exprs([col("s"), col("f64"), col("s_right")])),
        &format!(
            "SELECT [s, f64, s_right]\n  JOIN INNER ON [i32 = i32]\n    SCAN PARQUET \"{p}\" [i32, f64, s]\n    SCAN PARQUET \"{p}\" [i32, s]\n"
        ),
    );
}

#[test]
#[ignore = "M3: projection pushdown into Parquet scans not implemented yet"]
fn test_an_already_projected_scan_is_pruned_within_its_projection() {
    let file = file_of(&fixture(), "proj_scan_again");
    let p = path(&file);
    let lf = scan_parquet(p).unwrap();
    let once = optimized(&lf.select_exprs([col("d"), col("i32")]), projection_alone());
    assert_eq!(
        once.explain(),
        format!("SELECT [d, i32]\n  SCAN PARQUET \"{p}\" [i32, d]\n")
    );
    // Nothing left to prune: the same plan.
    assert_eq!(pruned(&once), once.explain());
    assert_eq!(
        once.schema().unwrap(),
        lf.select_exprs([col("d"), col("i32")]).schema().unwrap()
    );
    // A step on top that needs fewer of its columns: both selects become
    // identities over the narrower scan.
    let narrower = once.select_exprs([col("d")]);
    assert_pruned(
        &narrower,
        read_parquet(p)
            .unwrap()
            .select_exprs([col("d"), col("i32")])
            .and_then(|d| d.select_exprs([col("d")])),
        &format!("SCAN PARQUET \"{p}\" [d]\n"),
    );
}
