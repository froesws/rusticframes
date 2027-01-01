//! `min` and `max` of a float column or group whose values are all missing
//! (null or NaN) are NaN, as in pandas; `AggOptions::all_missing_null(true)`
//! gives the null of Arrow instead. Non-float columns have no NaN and stay
//! null. Eager, lazy and streamed group-bys agree bit for bit, however the
//! rows are cut into morsels.

use super::streaming::{check, on_each_pool, parquet_file};
use crate::lazy::execute::collect_in;
use crate::lazy::stream::Morsels;
use crate::lazy::{OptimizeOptions, scan_parquet};
use crate::test_util::assert_bit_identical;
use crate::{AggExpr, AggOptions, DataFrame, Series, read_parquet};
use arrow::array::{Array, AsArray};
use arrow::datatypes::{Float32Type, Float64Type};

const NAN: f64 = f64::NAN;

// Keys and values, one group per letter. `a`: all-missing rows first, then
// values; `b`: values, then all-missing rows last; `c`: NaN and null
// mixed, never a value; `d`: nulls only; `e`: NaN only; `f`: values only.
// With morsels of 1 to 3 rows the first or last morsel of a group holds
// only missing values, and every morsel of `c`, `d` and `e` does.
const ROWS: [(&str, Option<f64>); 20] = [
    ("a", Some(NAN)),
    ("a", None),
    ("c", Some(NAN)),
    ("a", Some(5.0)),
    ("b", Some(2.0)),
    ("c", None),
    ("d", None),
    ("a", Some(-1.0)),
    ("e", Some(NAN)),
    ("b", Some(1.0)),
    ("c", Some(NAN)),
    ("d", None),
    ("b", Some(NAN)),
    ("e", Some(NAN)),
    ("b", None),
    ("f", Some(0.5)),
    ("c", None),
    ("e", Some(NAN)),
    ("b", Some(NAN)),
    ("f", Some(3.5)),
];

fn frame() -> DataFrame {
    frame_of(&ROWS)
}

fn frame_of(rows: &[(&'static str, Option<f64>)]) -> DataFrame {
    let keys: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let f64s: Vec<Option<f64>> = rows.iter().map(|r| r.1).collect();
    let f32s: Vec<Option<f32>> = f64s.iter().map(|v| v.map(|v| v as f32)).collect();
    let ints: Vec<Option<i64>> = f64s
        .iter()
        .map(|v| v.filter(|v| !v.is_nan()).map(|v| (v * 2.0) as i64))
        .collect();
    let dates: Vec<Option<i32>> = ints.iter().map(|v| v.map(|v| 9000 + v as i32)).collect();
    DataFrame::new(vec![
        Series::from("k", keys),
        Series::from("f64", f64s),
        Series::from("f32", f32s),
        Series::from("i64", ints),
        Series::new(
            "d",
            std::sync::Arc::new(arrow::array::Date32Array::from(dates)),
        ),
    ])
    .unwrap()
}

// The minimum and maximum the groups `a` to `f` have, `None` for none.
const MIN: [Option<f64>; 6] = [Some(-1.0), Some(1.0), None, None, None, Some(0.5)];
const MAX: [Option<f64>; 6] = [Some(5.0), Some(2.0), None, None, None, Some(3.5)];

// The values of a float column of the result, as `f64`, in group order.
fn floats(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    let data = df.column(name).unwrap().data().clone();
    match data.data_type() {
        arrow::datatypes::DataType::Float64 => {
            let a = data.as_primitive::<Float64Type>();
            (0..a.len())
                .map(|i| a.is_valid(i).then(|| a.value(i)))
                .collect()
        }
        arrow::datatypes::DataType::Float32 => {
            let a = data.as_primitive::<Float32Type>();
            (0..a.len())
                .map(|i| a.is_valid(i).then(|| f64::from(a.value(i))))
                .collect()
        }
        other => panic!("{name}: {other:?}"),
    }
}

// Groups without a value have NaN, or null with `null`; the others, the
// extreme. Only the float width is `dtype`'s: its NaN is `f64`'s when widened.
#[track_caller]
fn assert_extremes(df: &DataFrame, name: &str, want: [Option<f64>; 6], null: bool) {
    let got = floats(df, name);
    assert_eq!(got.len(), 6, "{name}");
    for (g, (got, want)) in got.iter().zip(want).enumerate() {
        match (got, want) {
            (Some(got), Some(want)) => assert_eq!(*got, want, "{name}, group {g}"),
            (Some(got), None) => assert!(!null && got.is_nan(), "{name}, group {g}: {got}"),
            (None, None) => assert!(null, "{name}, group {g}: null"),
            (got, want) => panic!("{name}, group {g}: {got:?}, not {want:?}"),
        }
    }
}

fn arrow() -> AggOptions {
    AggOptions::new().all_missing_null(true)
}

fn all_aggs(options: AggOptions) -> Vec<AggExpr> {
    let mut aggs = Vec::new();
    for c in ["f64", "f32", "i64", "d"] {
        aggs.push(AggExpr::min_with(c, options).alias(&format!("{c}_lo")));
        aggs.push(AggExpr::max_with(c, options).alias(&format!("{c}_hi")));
    }
    aggs
}

#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_grouped_min_max_of_all_missing_floats_is_nan() {
    let df = frame();
    let g = df.group_by("k").unwrap();
    for c in ["f64", "f32"] {
        for (name, want, out) in [
            ("min", MIN, g.min(c).unwrap()),
            ("max", MAX, g.max(c).unwrap()),
        ] {
            assert_extremes(&out, &format!("{c}_{name}"), want, false);
        }
        for options in [AggOptions::new(), AggOptions::new().skipna(false)] {
            let lo = g.min_with(c, options).unwrap();
            assert_extremes(&lo, &format!("{c}_min"), MIN, false);
            assert_bit_identical(&lo, &g.min(c).unwrap());
            let hi = g.max_with(c, options).unwrap();
            assert_extremes(&hi, &format!("{c}_max"), MAX, false);
            assert_bit_identical(&hi, &g.max(c).unwrap());
        }
        // The Arrow opt-in: null for a group without a value.
        let lo = g.min_with(c, arrow()).unwrap();
        assert_extremes(&lo, &format!("{c}_min"), MIN, true);
        let hi = g.max_with(c, arrow()).unwrap();
        assert_extremes(&hi, &format!("{c}_max"), MAX, true);
    }
    // `agg` gives the column of the single method, for every option.
    for options in [AggOptions::new(), arrow()] {
        let out = g.agg(&all_aggs(options)).unwrap();
        for (alias, single) in [
            ("f64_lo", g.min_with("f64", options).unwrap()),
            ("f32_hi", g.max_with("f32", options).unwrap()),
            ("i64_lo", g.min_with("i64", options).unwrap()),
            ("d_hi", g.max_with("d", options).unwrap()),
        ] {
            let column = single.columns().last().unwrap().clone();
            let want = DataFrame::new(vec![column.derived(alias, column.data().clone())]).unwrap();
            let got = DataFrame::new(vec![out.column(alias).unwrap().clone()]).unwrap();
            assert_bit_identical(&got, &want);
        }
    }
    assert_eq!(
        AggExpr::min_with("v", arrow()).to_string(),
        "min(v, all_missing_null=true)"
    );
    assert_eq!(AggExpr::min_with("v", AggOptions::new()), AggExpr::min("v"));
    assert_eq!(AggExpr::max_with("v", AggOptions::new()), AggExpr::max("v"));
    assert_ne!(AggExpr::max_with("v", arrow()), AggExpr::max("v"));
}

#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_grouped_min_max_of_all_missing_non_floats_stay_null() {
    let df = frame();
    let g = df.group_by("k").unwrap();
    for c in ["i64", "d"] {
        for options in [AggOptions::new(), arrow()] {
            for out in [
                g.min_with(c, options).unwrap(),
                g.max_with(c, options).unwrap(),
            ] {
                let column = out.columns().last().unwrap();
                // Groups `c`, `d` and `e` have no value: null.
                for row in [2, 3, 4] {
                    assert!(column.data().is_null(row), "{c}, group {row}");
                }
                for row in [0, 1, 5] {
                    assert!(column.data().is_valid(row), "{c}, group {row}");
                }
            }
        }
    }
}

// Lazy and streamed group-bys over the frame, in memory and over Parquet
// files, in every morsel cut, give the eager frame bit for bit, with the
// options that give NaN and null.
#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_lazy_and_streamed_min_max_of_all_missing_floats_match_eager() {
    let df = frame();
    for options in [AggOptions::new(), AggOptions::new().skipna(false), arrow()] {
        let aggs = all_aggs(options);
        let eager = df.group_by("k").unwrap().agg(&aggs).unwrap();
        if !options.all_missing_null {
            assert_extremes(&eager, "f64_lo", MIN, false);
            assert_extremes(&eager, "f32_hi", MAX, false);
        } else {
            assert_extremes(&eager, "f64_lo", MIN, true);
            assert_extremes(&eager, "f32_hi", MAX, true);
        }
        check(&df.lazy().group_by("k").agg(&aggs), Ok(eager.clone()));
        check(
            &df.lazy().group_by("k").min_with("f32", options),
            df.group_by("k").unwrap().min_with("f32", options),
        );
        check(
            &df.lazy().group_by("k").max_with("f64", options),
            df.group_by("k").unwrap().max_with("f64", options),
        );
    }
}

#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_streamed_parquet_min_max_of_all_missing_floats_match_eager() {
    let df = frame();
    for (group_rows, offset_index) in [(3, true), (7, false), (20, true)] {
        let file = parquet_file(&df, group_rows, offset_index);
        let path = file.path.to_str().unwrap();
        let read = read_parquet(path).unwrap();
        for options in [AggOptions::new(), arrow()] {
            let aggs = all_aggs(options);
            let eager = read.group_by("k").unwrap().agg(&aggs).unwrap();
            assert_extremes(&eager, "f64_hi", MAX, options.all_missing_null);
            check(
                &scan_parquet(path).unwrap().group_by("k").agg(&aggs),
                Ok(eager),
            );
        }
    }
}

// Whichever morsel holds the only values of a group, an all-missing one
// before or after it changes nothing; the merge gives the eager frame for
// any thread count, with every rewrite and with none, and with the rows
// in reverse order (the all-missing morsels of `a` and `b` swap places).
#[test]
#[ignore = "M5: NaN for min and max of all-missing floats not implemented yet"]
fn test_merged_min_max_ignore_all_missing_morsels() {
    let mut reversed = ROWS;
    reversed.reverse();
    let aggs = all_aggs(AggOptions::new());
    for df in [frame(), frame_of(&reversed)] {
        let eager = df.group_by("k").unwrap().agg(&aggs).unwrap();
        for options in [OptimizeOptions::default(), OptimizeOptions::none()] {
            for rows in 1..=20 {
                for chunk_rows in [1, 4] {
                    let morsels = Morsels { rows, chunk_rows };
                    let plan = df.lazy().group_by("k").agg(&aggs);
                    for got in on_each_pool(|| collect_in(&plan.plan, options, morsels)) {
                        assert_bit_identical(&got.unwrap(), &eager);
                    }
                }
            }
        }
    }
}
