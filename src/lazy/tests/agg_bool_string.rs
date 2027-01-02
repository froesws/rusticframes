//! `sum` of a boolean column and `min` and `max` of boolean and string
//! columns in lazy group-bys (see `series/tests/agg_bool_string` for the
//! semantics): the lazy, streamed and merged results are the eager
//! frame's, bit for bit, for any cut of the rows into morsels and any
//! thread count, including morsels that hold only nulls before or after
//! the values of a group.

use super::assert_same;
use super::streaming::{check, on_each_pool, parquet_file};
use crate::lazy::execute::collect_in;
use crate::lazy::stream::Morsels;
use crate::lazy::{OptimizeOptions, scan_parquet};
use crate::test_util::{BOOL_STRING_ROWS, assert_bit_identical, bool_string_frame};
use crate::{AggExpr, AggOptions, DataFrame, RusticFramesError, Series, read_parquet};
use arrow::datatypes::DataType;

fn frame() -> DataFrame {
    bool_string_frame(&BOOL_STRING_ROWS)
}

fn aggs(options: AggOptions) -> Vec<AggExpr> {
    vec![
        AggExpr::size(),
        AggExpr::sum_with("b", options),
        AggExpr::min_with("b", options).alias("b_lo"),
        AggExpr::max_with("b", options).alias("b_hi"),
        AggExpr::min_with("s", options).alias("s_lo"),
        AggExpr::max_with("s", options),
        AggExpr::count("s"),
    ]
}

fn options() -> [AggOptions; 3] {
    [
        AggOptions::new(),
        AggOptions::new().skipna(false),
        AggOptions::new().all_missing_null(true),
    ]
}

// The eager frame has the values the semantics give.
#[track_caller]
fn assert_values(eager: &DataFrame) {
    let sums = eager.column("b_sum").unwrap().data().clone();
    assert_eq!(&sums, Series::from("x", vec![1i64, 1, 0, 0, 2, 0]).data());
    assert_eq!(
        eager.column("b_lo").unwrap(),
        &Series::from(
            "b_lo",
            vec![
                Some(false),
                Some(false),
                None,
                None,
                Some(true),
                Some(false)
            ]
        )
    );
    assert_eq!(
        eager.column("s_lo").unwrap(),
        &Series::from(
            "s_lo",
            vec![Some("b"), Some(""), None, None, Some("\u{ffff}"), Some("a")]
        )
    );
    assert_eq!(
        eager.column("s_max").unwrap(),
        &Series::from(
            "s_max",
            vec![
                Some("é"),
                Some("Z"),
                None,
                None,
                Some("\u{1F600}"),
                Some("aa")
            ]
        )
    );
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_lazy_group_by_of_booleans_and_strings_matches_eager() {
    let df = frame();
    for o in options() {
        let eager = df.group_by("k").unwrap().agg(&aggs(o)).unwrap();
        assert_values(&eager);
        assert_same(&df.lazy().group_by("k").agg(&aggs(o)), Ok(eager));
        assert_same(
            &df.lazy().group_by("k").sum_with("b", o),
            df.group_by("k").unwrap().sum_with("b", o),
        );
        assert_same(
            &df.lazy().group_by("k").min_with("s", o),
            df.group_by("k").unwrap().min_with("s", o),
        );
        assert_same(
            &df.lazy().group_by("k").max_with("b", o),
            df.group_by("k").unwrap().max_with("b", o),
        );
    }
    let schema = df
        .lazy()
        .group_by("k")
        .agg(&aggs(AggOptions::new()))
        .schema();
    let schema = schema.unwrap();
    assert_eq!(
        schema.field_with_name("b_sum").unwrap().data_type(),
        &DataType::Int64
    );
    assert_eq!(
        schema.field_with_name("b_lo").unwrap().data_type(),
        &DataType::Boolean
    );
    assert_eq!(
        schema.field_with_name("s_max").unwrap().data_type(),
        &DataType::Utf8
    );
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_streamed_group_by_of_booleans_and_strings_matches_eager() {
    let df = frame();
    for o in options() {
        let eager = df.group_by("k").unwrap().agg(&aggs(o)).unwrap();
        check(&df.lazy().group_by("k").agg(&aggs(o)), Ok(eager));
        check(
            &df.lazy().group_by("k").sum_with("b", o),
            df.group_by("k").unwrap().sum_with("b", o),
        );
        check(
            &df.lazy().group_by("k").max_with("s", o),
            df.group_by("k").unwrap().max_with("s", o),
        );
    }
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_streamed_parquet_scan_of_booleans_and_strings_matches_eager() {
    let df = frame();
    for (group_rows, offset_index) in [(3, true), (7, false), (20, true)] {
        let file = parquet_file(&df, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let read = read_parquet(path).unwrap();
        for o in options() {
            let eager = read.group_by("k").unwrap().agg(&aggs(o)).unwrap();
            assert_values(&eager);
            check(
                &scan_parquet(path).unwrap().group_by("k").agg(&aggs(o)),
                Ok(eager),
            );
        }
    }
}

// Whichever morsel holds the only values of a group, a morsel of nulls
// before or after it changes nothing; the merge gives the eager frame for
// any thread count, with every rewrite and with none, and with the rows
// in reverse order.
#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_merged_morsels_of_nulls_change_nothing() {
    let mut reversed = BOOL_STRING_ROWS;
    reversed.reverse();
    let every = aggs(AggOptions::new());
    for df in [frame(), bool_string_frame(&reversed)] {
        let eager = df.group_by("k").unwrap().agg(&every).unwrap();
        for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
            for rows in 1..=20 {
                for chunk_rows in [1, 4] {
                    let morsels = Morsels { rows, chunk_rows };
                    let plan = df.lazy().group_by("k").agg(&every);
                    for got in on_each_pool(|| collect_in(&plan.plan, options, morsels)) {
                        assert_bit_identical(&got.unwrap(), &eager);
                    }
                }
            }
        }
    }
}

#[test]
fn test_lazy_and_streamed_errors_of_other_aggregates_are_eager_errors() {
    let df = frame();
    let plans = [
        (AggExpr::sum("s"), df.group_by("k").unwrap().sum("s")),
        (AggExpr::mean("b"), df.group_by("k").unwrap().mean("b")),
        (AggExpr::mean("s"), df.group_by("k").unwrap().mean("s")),
    ];
    for (agg, eager) in plans {
        assert!(matches!(
            eager,
            Err(RusticFramesError::OperationNotSupported(_))
        ));
        let lazy = df.lazy().group_by("k").agg(&[agg]);
        assert_same(&lazy, eager);
    }
}
