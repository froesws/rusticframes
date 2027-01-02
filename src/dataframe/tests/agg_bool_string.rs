//! Grouped `sum` of a boolean column and `min` and `max` of boolean and
//! string columns, as pandas' `groupby` (see `series/tests/agg_bool_string`
//! for the table): a boolean sum is an `Int64` column, `min` and `max`
//! keep the column's dtype, and a group with no value gives `0` for the
//! sum and null for `min` and `max`. Nulls are skipped, options change
//! nothing, and the other dtypes stay errors.

use crate::test_util::{BOOL_STRING_ROWS, assert_bit_identical, bool_string_frame};
use crate::{AggExpr, AggOptions, DataFrame, GroupByOptions, RusticFramesError, Series};
use arrow::array::ArrayRef;
use arrow::datatypes::DataType;
use std::sync::Arc;

// Per group `a` to `f` of `BOOL_STRING_ROWS`.
const SUM: [i64; 6] = [1, 1, 0, 0, 2, 0];
const B_MIN: [Option<bool>; 6] = [
    Some(false),
    Some(false),
    None,
    None,
    Some(true),
    Some(false),
];
const B_MAX: [Option<bool>; 6] = [Some(true), Some(true), None, None, Some(true), Some(false)];
const S_MIN: [Option<&str>; 6] = [Some("b"), Some(""), None, None, Some("\u{ffff}"), Some("a")];
const S_MAX: [Option<&str>; 6] = [
    Some("é"),
    Some("Z"),
    None,
    None,
    Some("\u{1F600}"),
    Some("aa"),
];

fn frame() -> DataFrame {
    bool_string_frame(&BOOL_STRING_ROWS)
}

fn keys() -> Series {
    Series::from("k", vec!["a", "b", "c", "d", "e", "f"])
}

fn options() -> [AggOptions; 3] {
    [
        AggOptions::new(),
        AggOptions::new().skipna(false),
        AggOptions::new().all_missing_null(true),
    ]
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_grouped_sum_of_booleans_is_an_int64_count_of_true() {
    let df = frame();
    let g = df.group_by("k").unwrap();
    let want = DataFrame::new(vec![keys(), Series::from("b_sum", SUM.to_vec())]).unwrap();
    for o in options() {
        assert_bit_identical(&g.sum_with("b", o).unwrap(), &want);
    }
    assert_bit_identical(&g.sum("b").unwrap(), &want);
    assert_eq!(
        g.sum("b").unwrap().column("b_sum").unwrap().dtype(),
        &DataType::Int64
    );
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_grouped_min_max_of_booleans_keep_the_dtype() {
    let df = frame();
    let g = df.group_by("k").unwrap();
    let lo = DataFrame::new(vec![keys(), Series::from("b_min", B_MIN.to_vec())]).unwrap();
    let hi = DataFrame::new(vec![keys(), Series::from("b_max", B_MAX.to_vec())]).unwrap();
    for o in options() {
        assert_bit_identical(&g.min_with("b", o).unwrap(), &lo);
        assert_bit_identical(&g.max_with("b", o).unwrap(), &hi);
    }
    assert_bit_identical(&g.min("b").unwrap(), &lo);
    assert_bit_identical(&g.max("b").unwrap(), &hi);
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_grouped_min_max_of_strings_follow_code_point_order() {
    let df = frame();
    let g = df.group_by("k").unwrap();
    let lo = DataFrame::new(vec![keys(), Series::from("s_min", S_MIN.to_vec())]).unwrap();
    let hi = DataFrame::new(vec![keys(), Series::from("s_max", S_MAX.to_vec())]).unwrap();
    for o in options() {
        assert_bit_identical(&g.min_with("s", o).unwrap(), &lo);
        assert_bit_identical(&g.max_with("s", o).unwrap(), &hi);
    }
    assert_bit_identical(&g.min("s").unwrap(), &lo);
    assert_bit_identical(&g.max("s").unwrap(), &hi);
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_agg_gives_the_columns_of_the_single_methods() {
    let df = frame();
    let g = df.group_by("k").unwrap();
    let out = g
        .agg(&[
            AggExpr::sum("b"),
            AggExpr::min("b").alias("lo"),
            AggExpr::max("b"),
            AggExpr::min("s"),
            AggExpr::max("s").alias("hi"),
            AggExpr::count("s"),
        ])
        .unwrap();
    assert_eq!(
        out.column_names(),
        ["k", "b_sum", "lo", "b_max", "s_min", "hi", "s_count"]
    );
    assert_eq!(out.column("b_sum").unwrap().data(), &ints(&SUM));
    let single = |df: DataFrame| df.columns().last().unwrap().data().clone();
    assert_eq!(
        out.column("lo").unwrap().data(),
        &single(g.min("b").unwrap())
    );
    assert_eq!(
        out.column("b_max").unwrap().data(),
        &single(g.max("b").unwrap())
    );
    assert_eq!(
        out.column("s_min").unwrap().data(),
        &single(g.min("s").unwrap())
    );
    assert_eq!(
        out.column("hi").unwrap().data(),
        &single(g.max("s").unwrap())
    );
}

fn strings(name: &str, values: Vec<Option<String>>) -> Series {
    Series::new(name, Arc::new(arrow::array::StringArray::from(values)))
}

fn ints(values: &[i64]) -> ArrayRef {
    Series::from("x", values.to_vec()).data().clone()
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_missing_keys_group_like_any_other_column() {
    // `dropna(false)` keeps the null key as a last group of its own.
    let df = DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), None, Some(1), None, Some(2)]),
        Series::from("b", vec![Some(true), Some(true), None, Some(false), None]),
        Series::from("s", vec![Some("y"), Some("x"), None, Some("z"), None]),
    ])
    .unwrap();
    let keep = df
        .group_by_with(&["k"], GroupByOptions::new().dropna(false))
        .unwrap();
    let out = keep
        .agg(&[AggExpr::sum("b"), AggExpr::min("s"), AggExpr::max("b")])
        .unwrap();
    assert_eq!(out.column("b_sum").unwrap().data(), &ints(&[1, 0, 1]));
    assert_eq!(
        out.column("s_min").unwrap(),
        &Series::from("s_min", vec![Some("y"), None, Some("x")])
    );
    assert_eq!(
        out.column("b_max").unwrap(),
        &Series::from("b_max", vec![Some(true), None, Some(true)])
    );
    // The default drops them.
    let out = df.group_by("k").unwrap().max("s").unwrap();
    assert_eq!(
        out.column("s_max").unwrap(),
        &Series::from("s_max", vec![Some("y"), None])
    );
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_several_keys_and_empty_frames() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 1, 2, 1]),
        Series::from("b", vec!["x", "y", "x", "x"]),
        Series::from("v", vec![true, true, false, false]),
        Series::from("w", vec!["q", "p", "r", "a"]),
    ])
    .unwrap();
    let out = df
        .group_by_columns(&["a", "b"])
        .unwrap()
        .agg(&[AggExpr::sum("v"), AggExpr::min("w"), AggExpr::max("v")])
        .unwrap();
    // (1, x), (1, y), (2, x)
    assert_eq!(out.column("v_sum").unwrap().data(), &ints(&[1, 1, 0]));
    assert_eq!(
        out.column("w_min").unwrap(),
        &Series::from("w_min", vec!["a", "p", "r"])
    );
    assert_eq!(
        out.column("v_max").unwrap(),
        &Series::from("v_max", vec![true, true, false])
    );
    // No rows: no groups, with the result dtypes.
    let empty = frame()
        .filter_by_mask(&Series::from("m", vec![false; 20]))
        .unwrap();
    let out = empty
        .group_by("k")
        .unwrap()
        .agg(&[AggExpr::sum("b"), AggExpr::min("b"), AggExpr::max("s")])
        .unwrap();
    assert_eq!(out.shape(), (0, 4));
    assert_eq!(out.column("b_sum").unwrap().dtype(), &DataType::Int64);
    assert_eq!(out.column("b_min").unwrap().dtype(), &DataType::Boolean);
    assert_eq!(out.column("s_max").unwrap().dtype(), &DataType::Utf8);
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_a_large_grouped_column_matches_a_reference() {
    // Above the parallel thresholds, with 1000 groups.
    let n = 200_000usize;
    let k: Vec<i64> = (0..n).map(|i| (i * 7 % 1000) as i64).collect();
    let b: Vec<Option<bool>> = (0..n).map(|i| (i % 5 != 0).then_some(i % 3 == 0)).collect();
    let s: Vec<Option<String>> = (0..n)
        .map(|i| (i % 4 != 0).then(|| format!("{:05}", (i * 31) % 9973)))
        .collect();
    let df = DataFrame::new(vec![
        Series::from("k", k.clone()),
        Series::from("b", b.clone()),
        strings("s", s.clone()),
    ])
    .unwrap();
    let out = df
        .group_by("k")
        .unwrap()
        .agg(&[
            AggExpr::sum("b"),
            AggExpr::min("s"),
            AggExpr::max("s").alias("hi"),
        ])
        .unwrap();
    let mut want_sum = vec![0i64; 1000];
    let mut lo: Vec<Option<&String>> = vec![None; 1000];
    let mut hi: Vec<Option<&String>> = vec![None; 1000];
    for i in 0..n {
        let g = k[i] as usize;
        want_sum[g] += i64::from(b[i] == Some(true));
        if let Some(v) = &s[i] {
            lo[g] = Some(lo[g].map_or(v, |c| c.min(v)));
            hi[g] = Some(hi[g].map_or(v, |c| c.max(v)));
        }
    }
    assert_eq!(out.column("b_sum").unwrap().data(), &ints(&want_sum));
    let text = |v: Vec<Option<&String>>| v.into_iter().map(|x| x.cloned()).collect::<Vec<_>>();
    assert_eq!(out.column("s_min").unwrap(), &strings("s_min", text(lo)));
    assert_eq!(out.column("hi").unwrap(), &strings("hi", text(hi)));
}

// Columns whose aggregates are still errors.
fn others() -> Vec<Series> {
    let utf8: ArrayRef = Arc::new(arrow::array::StringArray::from(vec!["a", "b", "a"]));
    let dictionary = arrow::compute::cast(
        &utf8,
        &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
    )
    .unwrap();
    let large: ArrayRef = Arc::new(arrow::array::LargeStringArray::from(vec!["a", "b", "a"]));
    let list: ArrayRef = Arc::new(arrow::array::ListArray::from_iter_primitive::<
        arrow::datatypes::Int32Type,
        _,
        _,
    >(vec![Some(vec![Some(1)]), Some(vec![Some(2)]), None]));
    vec![
        Series::new("dictionary", dictionary),
        Series::new("large", large),
        Series::new("list", list),
    ]
}

fn unsupported(r: Result<DataFrame, RusticFramesError>) {
    assert!(
        matches!(r, Err(RusticFramesError::OperationNotSupported(_))),
        "{r:?}"
    );
}

#[test]
fn test_other_dtypes_and_aggregates_stay_errors() {
    for v in others() {
        let df = DataFrame::new(vec![Series::from("k", vec!["x", "y", "x"]), v]).unwrap();
        let g = df.group_by("k").unwrap();
        let c = df.column_names()[1];
        unsupported(g.min(c));
        unsupported(g.max(c));
        unsupported(g.sum(c));
        unsupported(g.mean(c));
    }
    // The sum of strings and the mean of booleans and strings.
    let df = frame();
    let g = df.group_by("k").unwrap();
    unsupported(g.sum("s"));
    unsupported(g.mean("b"));
    unsupported(g.mean("s"));
    unsupported(g.agg(&[AggExpr::sum("s")]));
}
