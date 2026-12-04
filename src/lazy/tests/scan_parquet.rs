//! `scan_parquet`: a lazy query over a Parquet file.

use super::{assert_same, assert_schema_matches, fixture, inputs};
use crate::io::test_util::TempFile;
use crate::lazy::{LazyFrame, scan_parquet};
use crate::{AggExpr, DataFrame, RusticFramesError, Series, col, lit, read_parquet, write_parquet};

// `df` written to a fresh temporary file, removed when the guard drops.
fn file_of(df: &DataFrame, stem: &str) -> TempFile {
    let file = TempFile::new(stem, "parquet");
    write_parquet(df, path(&file)).unwrap();
    file
}

fn path(file: &TempFile) -> &str {
    file.path.to_str().unwrap()
}

#[test]
fn test_scan_collects_to_read_parquet() {
    // The fixture (every dtype, nulls, NaN, -0.0), its first row, zero rows.
    for df in inputs() {
        let file = file_of(&df, "scan_collect");
        let lf = scan_parquet(path(&file)).unwrap();
        let eager = read_parquet(path(&file));
        assert_eq!(eager.as_ref().unwrap().shape().0, df.shape().0);
        assert_same(&lf, eager);
    }
    // A larger file.
    let n = 5_000i64;
    let big = DataFrame::new(vec![
        Series::from("id", (0..n).collect::<Vec<i64>>()),
        Series::from("half", (0..n).map(|i| i as f64 / 2.0).collect::<Vec<f64>>()),
    ])
    .unwrap();
    let file = file_of(&big, "scan_big");
    assert_same(
        &scan_parquet(path(&file)).unwrap(),
        read_parquet(path(&file)),
    );
}

#[test]
fn test_data_is_read_at_collect_not_at_scan() {
    let file = file_of(&fixture(), "scan_reread");
    let lf = scan_parquet(path(&file)).unwrap();
    // Same schema, other rows: collect sees the file as it is now.
    write_parquet(&fixture().head(3), path(&file)).unwrap();
    assert_same(&lf, read_parquet(path(&file)));
    assert_eq!(lf.collect().unwrap().shape().0, 3);
    // Each collect reads the file again.
    write_parquet(&fixture(), path(&file)).unwrap();
    assert_eq!(lf.collect().unwrap().shape().0, 8);
}

#[test]
fn test_schema_is_the_footer_schema_kept_from_the_scan() {
    let file = file_of(&fixture(), "scan_schema");
    let lf = scan_parquet(path(&file)).unwrap();
    let read = read_parquet(path(&file)).unwrap();
    assert_schema_matches(&lf, &read);
    let plan = lf
        .filter(col("i32").gt(lit(0)))
        .with_columns([col("f64") * lit(2.0)]);
    let expected = plan.collect().unwrap();
    // Gone from disk: the schema still answers, and the plan is still
    // validated against it before any read is attempted.
    drop(file);
    assert_schema_matches(&lf, &read);
    assert_schema_matches(&plan, &expected);
    assert!(matches!(
        lf.filter(col("nope")).collect(),
        Err(RusticFramesError::ColumnNotFound(ref c)) if c == "nope"
    ));
    // Reading is what fails.
    assert!(matches!(lf.collect(), Err(RusticFramesError::IoError(_))));
}

#[test]
fn test_file_rewritten_with_another_schema_is_a_schema_mismatch() {
    let file = file_of(&fixture(), "scan_changed");
    let lf = scan_parquet(path(&file)).unwrap();
    let others = [
        // A column fewer.
        fixture().select_exprs([col("i32"), col("i64")]).unwrap(),
        // Same names, a dtype changed.
        fixture().with_columns([col("i32").alias("u8")]).unwrap(),
        // Same columns, another order.
        fixture()
            .select_exprs(fixture().column_names().into_iter().rev().map(col))
            .unwrap(),
        // A column renamed.
        fixture()
            .with_columns([col("i64").alias("x")])
            .unwrap()
            .select_exprs(
                fixture()
                    .column_names()
                    .into_iter()
                    .map(|n| col(if n == "i64" { "x" } else { n }))
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
    ];
    for other in others {
        write_parquet(&other, path(&file)).unwrap();
        assert!(read_parquet(path(&file)).is_ok());
        // The plan is checked against the schema seen at the scan, so the
        // schema keeps answering; the read finds the change.
        assert_schema_matches(&lf, &fixture());
        let err = lf.collect().unwrap_err();
        assert!(
            matches!(err, RusticFramesError::SchemaMismatch(_)),
            "{err:?}"
        );
        assert!(matches!(
            lf.head(0).collect(),
            Err(RusticFramesError::SchemaMismatch(_))
        ));
    }
}

// A one-row frame with a list column `name` whose child field is named
// `child`.
fn list_frame(name: &str, child: &str) -> DataFrame {
    use arrow::array::{Int32Array, ListArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::Field;
    use std::sync::Arc;
    let list = ListArray::new(
        Arc::new(Field::new(child, arrow::datatypes::DataType::Int32, true)),
        OffsetBuffer::from_lengths([1]),
        Arc::new(Int32Array::from(vec![7])),
        None,
    );
    DataFrame::new(vec![Series::new(name, Arc::new(list))]).unwrap()
}

#[test]
#[ignore = "M2: changed Parquet schemas with the same text not fixed yet"]
fn test_schema_change_with_the_same_text_is_a_schema_mismatch() {
    // `DataType`'s `Display` does not escape a list's child field name, so
    // two different schemas can print alike as "name: dtype": the change
    // must be found on the names and dtypes themselves, not their text.
    let before = list_frame("c", "R: List(Int32, field: 'Q");
    let after = list_frame("c: List(Int32, field: 'R", "Q");
    let text = |df: &DataFrame| {
        let c = &df.columns()[0];
        format!("{}: {}", c.name(), c.dtype())
    };
    assert_eq!(text(&before), text(&after));
    let file = file_of(&before, "scan_same_text");
    let lf = scan_parquet(path(&file)).unwrap();
    assert_same(&lf, read_parquet(path(&file)));
    write_parquet(&after, path(&file)).unwrap();
    // The file really reads back with the other schema.
    assert_eq!(
        read_parquet(path(&file)).unwrap().column_names(),
        after.column_names()
    );
    assert_eq!(text(&read_parquet(path(&file)).unwrap()), text(&before));
    let err = lf.collect().unwrap_err();
    assert!(
        matches!(err, RusticFramesError::SchemaMismatch(_)),
        "{err:?}"
    );
}

#[test]
fn test_missing_and_empty_files_fail_at_scan_like_read_parquet() {
    let missing = "/nonexistent/rusticframes_scan_missing.parquet";
    assert!(matches!(
        scan_parquet(missing),
        Err(RusticFramesError::IoError(_))
    ));
    assert!(matches!(
        read_parquet(missing),
        Err(RusticFramesError::IoError(_))
    ));
    let file = TempFile::new("scan_empty", "parquet");
    std::fs::write(&file.path, b"").unwrap();
    assert_eq!(
        format!("{:?}", scan_parquet(path(&file)).unwrap_err()),
        format!("{:?}", read_parquet(path(&file)).unwrap_err())
    );
    assert!(matches!(
        scan_parquet(path(&file)),
        Err(RusticFramesError::InvalidSchema(_))
    ));
    // Not Parquet at all.
    std::fs::write(&file.path, b"a,b\n1,2\n").unwrap();
    assert_eq!(
        format!("{:?}", scan_parquet(path(&file)).unwrap_err()),
        format!("{:?}", read_parquet(path(&file)).unwrap_err())
    );
}

#[test]
fn test_a_query_over_scans_matches_eager_over_read_parquet() {
    // A TPC-H-like shape: filter, derived column, join of two scans,
    // multi-aggregate group-by, top rows.
    let items = fixture();
    let parts = DataFrame::new(vec![
        Series::from("key", vec![3i32, -1, 0, 7, 9]),
        Series::from("kind", vec!["PROMO a", "STD", "PROMO b", "STD", "X"]),
    ])
    .unwrap();
    let (items_file, parts_file) = (file_of(&items, "scan_items"), file_of(&parts, "scan_parts"));
    let lazy = |li: LazyFrame, pa: LazyFrame| {
        li.filter(col("f64").is_not_null())
            .with_columns([(col("i64") * lit(2)).alias("rev")])
            .join_inner(&pa, "i32", "key")
            .group_by_columns(&["kind", "b"])
            .agg([
                AggExpr::sum("rev"),
                AggExpr::mean("f64").alias("avg"),
                AggExpr::count(),
            ])
            .sort_by_columns(&[("rev_sum", false), ("kind", true)])
            .head(3)
    };
    let eager = |li: DataFrame, pa: DataFrame| {
        li.filter(col("f64").is_not_null())?
            .with_columns([(col("i64") * lit(2)).alias("rev")])?
            .join_inner(&pa, "i32", "key")?
            .group_by_columns(&["kind", "b"])?
            .agg(&[
                AggExpr::sum("rev"),
                AggExpr::mean("f64").alias("avg"),
                AggExpr::count(),
            ])?
            .sort_by_columns(&[("rev_sum", false), ("kind", true)])
            .map(|df| df.head(3))
    };
    let lf = lazy(
        scan_parquet(path(&items_file)).unwrap(),
        scan_parquet(path(&parts_file)).unwrap(),
    );
    let expected = eager(
        read_parquet(path(&items_file)).unwrap(),
        read_parquet(path(&parts_file)).unwrap(),
    );
    assert!(expected.as_ref().unwrap().shape().0 > 0);
    assert_same(&lf, expected);
    // A scan mixed with an in-memory frame.
    assert_same(
        &lazy(scan_parquet(path(&items_file)).unwrap(), parts.lazy()),
        eager(read_parquet(path(&items_file)).unwrap(), parts.clone()),
    );
}

#[test]
fn test_explain() {
    let df = DataFrame::new(vec![Series::from("x", vec![1i32, 2])]).unwrap();
    let file = file_of(&df, "scan_explain");
    let p = path(&file).to_string();
    let lf = scan_parquet(&p).unwrap();
    // The path as given, no column list (nothing is projected in M2).
    assert_eq!(lf.explain(), format!("SCAN PARQUET \"{p}\"\n"));
    assert_eq!(
        lf.filter(col("x").gt(lit(1))).head(1).explain(),
        format!("HEAD 1\n  FILTER x > 1\n    SCAN PARQUET \"{p}\"\n")
    );
    assert_eq!(
        lf.join_inner(&df.lazy(), "x", "x").explain(),
        format!("JOIN INNER ON [x = x]\n  SCAN PARQUET \"{p}\"\n  DATAFRAME [x] (2 rows)\n")
    );
    // Explain does no I/O.
    drop(file);
    assert_eq!(lf.explain(), format!("SCAN PARQUET \"{p}\"\n"));
}

#[test]
fn test_scan_is_send_sync_and_reusable() {
    fn assert_send_sync<T: Send + Sync>(_: &T) {}
    let file = file_of(&fixture(), "scan_threads");
    let lf = scan_parquet(path(&file)).unwrap();
    assert_send_sync(&lf);
    let from_thread = std::thread::scope(|s| s.spawn(|| lf.collect().unwrap()).join().unwrap());
    assert_same(&lf, Ok(from_thread));
}
