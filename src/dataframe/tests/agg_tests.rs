//! `GroupedDataFrame::agg` and `AggExpr`: several aggregates in one call,
//! each column bit-identical to the single-aggregate method of the same
//! name.

use crate::dataframe::groupby::GroupedDataFrame;
use crate::test_util::{Lcg, assert_bit_identical};
use crate::{AggExpr, AggOptions, CountMode, DataFrame, GroupByOptions, RusticFramesError, Series};

const ROWS: usize = 200;

// Keys with nulls (`k`), float keys with NaN, null and -0.0 (`kf`), and one
// value column per dtype the aggregates support, with nulls, NaN and -0.0
// in the float ones, plus a date column with a date format and a string
// column (which no numeric aggregate supports).
fn fixture() -> DataFrame {
    let mut r = Lcg(42);
    let mut v = || r.next();
    let mut k = Vec::new();
    let mut kf = Vec::new();
    let (mut i8s, mut i16s, mut i32s, mut i64s) = (vec![], vec![], vec![], vec![]);
    let (mut u8s, mut u16s, mut u32s, mut u64s) = (vec![], vec![], vec![], vec![]);
    let (mut f32s, mut f64s, mut dates, mut strs) = (vec![], vec![], vec![], vec![]);
    for _ in 0..ROWS {
        let x = v();
        k.push((x % 7 != 0).then_some((x % 5) as i32));
        kf.push(match v() % 6 {
            0 => None,
            1 => Some(f64::NAN),
            2 => Some(-0.0),
            3 => Some(0.0),
            n => Some(n as f64 * 0.5),
        });
        let valid = v() % 9 != 0;
        let n = v();
        i8s.push(valid.then_some((n % 255) as i64 as i8));
        i16s.push(valid.then_some((n % 60000) as i64 as i16));
        i32s.push(valid.then_some(n as i32));
        i64s.push(valid.then_some((n as i64) << 20));
        u8s.push(valid.then_some(n as u8));
        u16s.push(valid.then_some(n as u16));
        u32s.push(valid.then_some(n as u32));
        u64s.push(valid.then_some(n << 25));
        let f = match v() % 10 {
            0 => f64::NAN,
            1 => -0.0,
            _ => (n % 1000) as f64 * 0.1 - 50.0,
        };
        f32s.push(valid.then_some(f as f32));
        f64s.push(valid.then_some(f));
        dates.push(valid.then_some(18000 + (n % 400) as i32));
        strs.push(valid.then_some(["a", "b", "c"][(n % 3) as usize]));
    }
    let date = Series::new(
        "d",
        std::sync::Arc::new(arrow::array::Date32Array::from(dates)),
    )
    .with_date_format("DD/MM/YYYY");
    DataFrame::new(vec![
        Series::from("k", k),
        Series::from("kf", kf),
        Series::from("i8", i8s),
        Series::from("i16", i16s),
        Series::from("i32", i32s),
        Series::from("i64", i64s),
        Series::from("u8", u8s),
        Series::from("u16", u16s),
        Series::from("u32", u32s),
        Series::from("u64", u64s),
        Series::from("f32", f32s),
        Series::from("f64", f64s),
        date,
        Series::from("s", strs),
    ])
    .unwrap()
}

const VALUES: [&str; 12] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "d", "s",
];

fn all_group_by_options() -> Vec<GroupByOptions> {
    let mut out = Vec::new();
    for dropna in [false, true] {
        for nan_is_null in [false, true] {
            out.push(
                GroupByOptions::new()
                    .dropna(dropna)
                    .nan_is_null(nan_is_null),
            );
        }
    }
    out
}

fn skipna(skipna: bool) -> AggOptions {
    AggOptions::new().skipna(skipna)
}

// Every aggregate over `column`, each with its single method.
type Single = fn(&GroupedDataFrame, &str) -> Result<DataFrame, RusticFramesError>;
fn aggregates(column: &str) -> Vec<(AggExpr, Single)> {
    vec![
        (AggExpr::sum(column), |g, c| g.sum(c)),
        (AggExpr::sum_with(column, skipna(true)), |g, c| {
            g.sum_with(c, skipna(true))
        }),
        (AggExpr::sum_with(column, skipna(false)), |g, c| {
            g.sum_with(c, skipna(false))
        }),
        (AggExpr::mean(column), |g, c| g.mean(c)),
        (AggExpr::mean_with(column, skipna(true)), |g, c| {
            g.mean_with(c, skipna(true))
        }),
        (AggExpr::mean_with(column, skipna(false)), |g, c| {
            g.mean_with(c, skipna(false))
        }),
        (AggExpr::min(column), |g, c| g.min(c)),
        (AggExpr::max(column), |g, c| g.max(c)),
        (AggExpr::size(), |g, _| g.size()),
    ]
}

fn errors_match(left: &RusticFramesError, right: &RusticFramesError) {
    assert_eq!(format!("{left:?}"), format!("{right:?}"));
}

// The last column of `df`, alone.
fn last_column(df: &DataFrame) -> DataFrame {
    DataFrame::new(vec![df.columns().last().unwrap().clone()]).unwrap()
}

#[test]
fn test_each_agg_expr_matches_its_single_method() {
    let df = fixture();
    for options in all_group_by_options() {
        for keys in [&["k"][..], &["kf"], &["k", "kf"]] {
            let g = df.group_by_with(keys, options).unwrap();
            for column in VALUES {
                for (agg, single) in aggregates(column) {
                    let context = format!("{agg} by {keys:?} with {options:?}");
                    match (g.agg(std::slice::from_ref(&agg)), single(&g, column)) {
                        (Ok(got), Ok(want)) => assert_bit_identical(&got, &want),
                        (Err(a), Err(b)) => errors_match(&a, &b),
                        (a, b) => panic!("{context}: {a:?} vs {b:?}"),
                    }
                }
            }
        }
    }
}

#[test]
fn test_many_aggregates_are_the_single_columns_side_by_side() {
    let df = fixture();
    for options in all_group_by_options() {
        let g = df.group_by_with(&["k", "kf"], options).unwrap();
        // Every supported aggregate of every column in one call, each
        // named by how it prints (`sum(v)` and `sum_with(v, default)` are
        // one aggregate, kept once).
        let mut aggs = Vec::new();
        let mut want = Vec::new();
        for column in VALUES {
            for (agg, single) in aggregates(column) {
                let name = agg.to_string();
                let Ok(single) = single(&g, column) else {
                    continue;
                };
                if aggs.iter().any(|a: &AggExpr| a.to_string() == name) {
                    continue;
                }
                if want.is_empty() {
                    want.extend(single.columns()[..2].iter().cloned());
                }
                let column = single.columns().last().unwrap();
                want.push(column.derived(&name, column.data().clone()));
                aggs.push(agg);
            }
        }
        let aliased: Vec<AggExpr> = aggs
            .iter()
            .map(|a| a.clone().alias(&a.to_string()))
            .collect();
        let all = g.agg(&aliased).unwrap();
        assert_bit_identical(&all, &DataFrame::new(want).unwrap());
    }
}

#[test]
fn test_layout_is_keys_then_aggregates_in_order() {
    let df = fixture();
    let g = df.group_by_columns(&["k", "kf"]).unwrap();
    let out = g
        .agg(&[
            AggExpr::max("f64"),
            AggExpr::size(),
            AggExpr::sum("i32"),
            AggExpr::mean("u8"),
            AggExpr::min("d"),
        ])
        .unwrap();
    assert_eq!(
        out.column_names(),
        ["k", "kf", "f64_max", "size", "i32_sum", "u8_mean", "d_min"]
    );
    assert_eq!(out.shape().0, g.size().unwrap().shape().0);
}

#[test]
fn test_default_names_get_agg_suffix_on_a_key_clash() {
    let df = DataFrame::new(vec![
        Series::from("size", vec![1i32, 1, 2]),
        Series::from("v_sum", vec![1i32, 2, 2]),
        Series::from("v", vec![1.0, 2.0, 3.0]),
    ])
    .unwrap();
    let g = df.group_by_columns(&["size", "v_sum"]).unwrap();
    let out = g.agg(&[AggExpr::size(), AggExpr::sum("v")]).unwrap();
    assert_eq!(
        out.column_names(),
        ["size", "v_sum", "size_agg", "v_sum_agg"]
    );
    assert_bit_identical(&last_column(&out), &last_column(&g.sum("v").unwrap()));
}

#[test]
fn test_alias_names_the_column() {
    let df = fixture();
    let g = df.group_by("k").unwrap();
    let out = g
        .agg(&[
            AggExpr::sum("f64").alias("total"),
            AggExpr::size().alias("n"),
            AggExpr::mean("f64"),
        ])
        .unwrap();
    assert_eq!(out.column_names(), ["k", "total", "n", "f64_mean"]);
    let sum = g.sum("f64").unwrap();
    let total = out.column("total").unwrap();
    let want = sum.column("f64_sum").unwrap();
    assert_eq!(total.data(), want.data());
    // An alias is used as given, even when the default name would clash.
    let out = g.agg(&[AggExpr::sum("i32").alias("k_total")]).unwrap();
    assert_eq!(out.column_names(), ["k", "k_total"]);
}

#[test]
fn test_two_outputs_with_one_name_are_an_error() {
    let df = fixture();
    let g = df.group_by("k").unwrap();
    let duplicate = |aggs: &[AggExpr], name: &str| match g.agg(aggs) {
        Err(RusticFramesError::DuplicateColumnName(n)) => assert_eq!(n, name),
        other => panic!("{aggs:?}: {other:?}"),
    };
    duplicate(&[AggExpr::sum("i32"), AggExpr::sum("i32")], "i32_sum");
    duplicate(&[AggExpr::size(), AggExpr::size()], "size");
    duplicate(
        &[AggExpr::sum("i32"), AggExpr::mean("f64").alias("i32_sum")],
        "i32_sum",
    );
    duplicate(
        &[
            AggExpr::sum("i32").alias("x"),
            AggExpr::max("i8").alias("x"),
        ],
        "x",
    );
    // An alias equal to a key.
    duplicate(&[AggExpr::sum("i32").alias("k")], "k");
    // Names are checked before any column is read.
    duplicate(&[AggExpr::sum("nope"), AggExpr::sum("nope")], "nope_sum");
}

#[test]
fn test_no_aggregates_is_an_error() {
    let df = fixture();
    let g = df.group_by("k").unwrap();
    assert!(matches!(
        g.agg(&[]),
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_errors_are_those_of_the_single_methods() {
    let df = fixture();
    let g = df.group_by("k").unwrap();
    let cases: Vec<(AggExpr, Result<DataFrame, RusticFramesError>)> = vec![
        (AggExpr::sum("nope"), g.sum("nope")),
        (AggExpr::mean("nope"), g.mean("nope")),
        (AggExpr::min("nope"), g.min("nope")),
        (AggExpr::max("nope"), g.max("nope")),
        (AggExpr::sum("s"), g.sum("s")),
        (AggExpr::mean("s"), g.mean("s")),
        (AggExpr::min("s"), g.min("s")),
        (AggExpr::max("s"), g.max("s")),
        (AggExpr::sum("d"), g.sum("d")),
        (AggExpr::mean("d"), g.mean("d")),
    ];
    for (agg, single) in cases {
        let single = single.unwrap_err();
        errors_match(&g.agg(std::slice::from_ref(&agg)).unwrap_err(), &single);
        // After a valid aggregate too.
        errors_match(&g.agg(&[AggExpr::size(), agg]).unwrap_err(), &single);
    }
    assert!(matches!(
        g.agg(&[AggExpr::sum("nope")]),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
    // A sum that overflows its result type.
    let big = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1]),
        Series::from("v", vec![i64::MAX, 1]),
    ])
    .unwrap();
    let g = big.group_by("k").unwrap();
    let err = g.agg(&[AggExpr::sum("v")]).unwrap_err();
    assert!(matches!(err, RusticFramesError::ArithmeticOverflow(_)));
    errors_match(&err, &g.sum("v").unwrap_err());
}

#[test]
fn test_empty_frame() {
    let df = fixture().head(0);
    let g = df.group_by_columns(&["k", "kf"]).unwrap();
    let out = g
        .agg(&[AggExpr::sum("i32"), AggExpr::mean("f32"), AggExpr::min("d")])
        .unwrap();
    assert_eq!(out.shape(), (0, 5));
    let non_empty = fixture()
        .group_by_columns(&["k", "kf"])
        .unwrap()
        .agg(&[AggExpr::sum("i32"), AggExpr::mean("f32"), AggExpr::min("d")])
        .unwrap();
    for (a, b) in out.columns().iter().zip(non_empty.columns()) {
        assert_eq!(a.dtype(), b.dtype());
    }
}

// TPC-H Q1: eight aggregates by (returnflag, linestatus) in one call give
// the eight single-aggregate frames' columns.
#[test]
fn test_tpch_q1_shape_matches_eight_single_calls() {
    let mut r = Lcg(7);
    let n = 500;
    let flags = ["A", "N", "R"];
    let status = ["F", "O"];
    let mut rf = Vec::new();
    let mut ls = Vec::new();
    let (mut qty, mut price, mut disc, mut charge) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        rf.push(flags[(r.next() % 3) as usize]);
        ls.push(status[(r.next() % 2) as usize]);
        qty.push((r.next() % 50 + 1) as f64);
        price.push((r.next() % 100_000) as f64 / 100.0 + 900.0);
        disc.push((r.next() % 11) as f64 / 100.0);
        charge.push((r.next() % 100_000) as f64 / 37.0);
    }
    let df = DataFrame::new(vec![
        Series::from("l_returnflag", rf),
        Series::from("l_linestatus", ls),
        Series::from("l_quantity", qty),
        Series::from("l_extendedprice", price),
        Series::from("l_discount", disc),
        Series::from("charge", charge),
    ])
    .unwrap();
    let g = df
        .group_by_columns(&["l_returnflag", "l_linestatus"])
        .unwrap();
    let q1 = g
        .agg(&[
            AggExpr::sum("l_quantity").alias("sum_qty"),
            AggExpr::sum("l_extendedprice").alias("sum_base_price"),
            AggExpr::sum("charge").alias("sum_charge"),
            AggExpr::mean("l_quantity").alias("avg_qty"),
            AggExpr::mean("l_extendedprice").alias("avg_price"),
            AggExpr::mean("l_discount").alias("avg_disc"),
            AggExpr::max("l_discount").alias("max_disc"),
            AggExpr::size().alias("count_order"),
        ])
        .unwrap();
    let singles = [
        g.sum("l_quantity").unwrap(),
        g.sum("l_extendedprice").unwrap(),
        g.sum("charge").unwrap(),
        g.mean("l_quantity").unwrap(),
        g.mean("l_extendedprice").unwrap(),
        g.mean("l_discount").unwrap(),
        g.max("l_discount").unwrap(),
        g.size().unwrap(),
    ];
    let names = [
        "sum_qty",
        "sum_base_price",
        "sum_charge",
        "avg_qty",
        "avg_price",
        "avg_disc",
        "max_disc",
        "count_order",
    ];
    let mut want = singles[0].columns()[..2].to_vec();
    for (single, name) in singles.iter().zip(names) {
        let column = single.columns().last().unwrap();
        want.push(column.derived(name, column.data().clone()));
    }
    assert_bit_identical(&q1, &DataFrame::new(want).unwrap());
}

#[test]
fn test_display() {
    assert_eq!(AggExpr::size().to_string(), "size()");
    assert_eq!(AggExpr::size().alias("n").to_string(), "size() AS n");
    assert_eq!(AggExpr::sum("v").to_string(), "sum(v)");
    assert_eq!(AggExpr::sum_with("v", skipna(true)).to_string(), "sum(v)");
    assert_eq!(
        AggExpr::sum_with("v", skipna(false)).to_string(),
        "sum(v, skipna=false)"
    );
    assert_eq!(
        AggExpr::mean("q").alias("avg_qty").to_string(),
        "mean(q) AS avg_qty"
    );
    assert_eq!(
        AggExpr::mean_with("q", skipna(false))
            .alias("m")
            .to_string(),
        "mean(q, skipna=false) AS m"
    );
    assert_eq!(AggExpr::min("d").to_string(), "min(d)");
    assert_eq!(AggExpr::max("l_discount").to_string(), "max(l_discount)");
}

#[test]
fn test_agg_expr_equality() {
    assert_eq!(AggExpr::sum("v"), AggExpr::sum_with("v", AggOptions::new()));
    assert_ne!(AggExpr::sum("v"), AggExpr::mean("v"));
    assert_ne!(AggExpr::sum("v"), AggExpr::sum("w"));
    assert_ne!(AggExpr::sum("v"), AggExpr::sum("v").alias("v_sum"));
    assert_ne!(AggExpr::sum("v"), AggExpr::sum_with("v", skipna(false)));
}

// `df` with a column `one` of non-null ones: its sum per group is the
// group's row count.
fn with_ones(df: &DataFrame) -> DataFrame {
    let mut columns = df.columns().to_vec();
    columns.push(Series::from("one", vec![1i64; df.shape().0]));
    DataFrame::new(columns).unwrap()
}

#[test]
fn test_size_counts_the_rows_of_each_group() {
    let df = with_ones(&fixture());
    for options in all_group_by_options() {
        for keys in [&["k"][..], &["kf"], &["k", "kf"]] {
            let g = df.group_by_with(keys, options).unwrap();
            let rows = g.agg(&[AggExpr::sum("one").alias("size")]).unwrap();
            let size = g.size().unwrap();
            assert_bit_identical(&size, &rows);
            assert_eq!(
                size.column("size").unwrap().dtype(),
                &arrow::datatypes::DataType::Int64
            );
            assert_bit_identical(&g.agg(&[AggExpr::size()]).unwrap(), &size);
        }
    }
    // Zero rows: no groups.
    let g = df.head(0).group_by("k").unwrap();
    assert_eq!(g.size().unwrap().column_names(), ["k", "size"]);
    assert_eq!(g.size().unwrap().shape(), (0, 2));
}

#[test]
fn test_size_is_named_size() {
    let df = with_ones(&DataFrame::new(vec![Series::from("size", vec![1i32, 1, 2])]).unwrap());
    let g = df.group_by("size").unwrap();
    let out = g
        .agg(&[AggExpr::size(), AggExpr::size().alias("n")])
        .unwrap();
    assert_eq!(out.column_names(), ["size", "size_agg", "n"]);
    assert_eq!(out.row(0).unwrap(), ["1", "2", "2"]);
    assert_eq!(g.size().unwrap().column_names(), ["size", "size_agg"]);
    match g.agg(&[AggExpr::size(), AggExpr::size()]) {
        Err(RusticFramesError::DuplicateColumnName(n)) => assert_eq!(n, "size_agg"),
        other => panic!("{other:?}"),
    }
    assert_eq!(AggExpr::size().to_string(), "size()");
    assert_eq!(AggExpr::size().alias("n").to_string(), "size() AS n");
    assert_eq!(AggExpr::size(), AggExpr::size());
    assert_ne!(AggExpr::size(), AggExpr::size().alias("n"));
}

// Whether row `row` of `s` is missing: null, or NaN in a float column.
fn missing(s: &Series, row: usize) -> bool {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{DataType, Float32Type, Float64Type};
    let a = s.data();
    a.is_null(row)
        || match a.data_type() {
            DataType::Float32 => a.as_primitive::<Float32Type>().value(row).is_nan(),
            DataType::Float64 => a.as_primitive::<Float64Type>().value(row).is_nan(),
            _ => false,
        }
}

// `df` with an `Int64` column `name` holding 1 where `counted(row)` and 0
// elsewhere: its sum per group is how many rows of the group it counts.
fn with_indicator(df: &DataFrame, name: &str, counted: impl Fn(usize) -> bool) -> DataFrame {
    let mut columns = df.columns().to_vec();
    let ones: Vec<i64> = (0..df.shape().0).map(|r| counted(r) as i64).collect();
    columns.push(Series::from(name, ones));
    DataFrame::new(columns).unwrap()
}

const MODES: [CountMode; 3] = [CountMode::Valid, CountMode::Null, CountMode::All];

#[test]
fn test_count_counts_what_its_mode_says() {
    let df = fixture();
    for column in ["k", "kf"].into_iter().chain(VALUES) {
        let s = df.column(column).unwrap().clone();
        let df = with_indicator(&df, "\0valid", |r| !missing(&s, r));
        let df = with_indicator(&df, "\0missing", |r| missing(&s, r));
        let df = with_indicator(&df, "\0row", |_| true);
        let name = format!("{column}_count");
        for options in all_group_by_options() {
            for keys in [&["k"][..], &["kf"], &["k", "kf"]] {
                let g = df.group_by_with(keys, options).unwrap();
                let context = format!("count({column}) by {keys:?} with {options:?}");
                for (mode, indicator) in MODES.into_iter().zip(["\0valid", "\0missing", "\0row"]) {
                    let want = g.agg(&[AggExpr::sum(indicator).alias(&name)]).unwrap();
                    let got = g.count_with(column, mode).unwrap();
                    assert_bit_identical(&got, &want);
                    let agg = g.agg(&[AggExpr::count_with(column, mode)]).unwrap();
                    assert_bit_identical(&agg, &got);
                    assert_eq!(
                        got.column(&name).unwrap().dtype(),
                        &arrow::datatypes::DataType::Int64,
                        "{context}"
                    );
                }
                assert_bit_identical(
                    &g.count(column).unwrap(),
                    &g.count_with(column, CountMode::Valid).unwrap(),
                );
                assert_bit_identical(
                    &g.agg(&[AggExpr::count(column)]).unwrap(),
                    &g.count(column).unwrap(),
                );
            }
        }
    }
}

#[test]
fn test_count_skips_nulls_and_nan_like_pandas() {
    // pandas: df.groupby("k").agg(v=("v", "count"), s=("s", "count"), n=("v", "size"))
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "a", "b", "b"]),
        Series::from("v", vec![Some(1.0), Some(f64::NAN), None, Some(-0.0), None]),
        Series::from("s", vec![Some("x"), None, Some(""), None, None]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let out = g
        .agg(&[
            AggExpr::count("v"),
            AggExpr::count("s"),
            AggExpr::size(),
            AggExpr::count_with("v", CountMode::Null).alias("v_missing"),
            AggExpr::count_with("s", CountMode::All).alias("s_all"),
        ])
        .unwrap();
    assert_eq!(
        out.column_names(),
        ["k", "v_count", "s_count", "size", "v_missing", "s_all"]
    );
    assert_eq!(out.row(0).unwrap(), ["a", "1", "2", "3", "2", "3"]);
    assert_eq!(out.row(1).unwrap(), ["b", "1", "0", "2", "1", "2"]);
    // The key itself can be counted: its missing group counts 0.
    let k = Series::from("k", vec![Some(1i32), None, Some(1)]);
    let df = DataFrame::new(vec![k]).unwrap();
    let counts = df.group_by("k").unwrap().count("k").unwrap();
    assert_eq!(counts.column_names(), ["k", "k_count"]);
    assert_eq!(counts.row(0).unwrap(), ["1", "2"]);
    assert_eq!(counts.row(1).unwrap(), ["null", "0"]);
}

#[test]
fn test_count_names_display_and_equality() {
    let df = DataFrame::new(vec![
        Series::from("v_count", vec![1i32, 1, 2]),
        Series::from("v", vec![Some(1.0), None, Some(3.0)]),
    ])
    .unwrap();
    let g = df.group_by("v_count").unwrap();
    let out = g
        .agg(&[AggExpr::count("v"), AggExpr::count("v").alias("n")])
        .unwrap();
    assert_eq!(out.column_names(), ["v_count", "v_count_agg", "n"]);
    assert_eq!(out.row(0).unwrap(), ["1", "1", "1"]);
    // Every mode takes the same default name.
    for mode in MODES {
        let out = g.count_with("v", mode).unwrap();
        assert_eq!(out.column_names(), ["v_count", "v_count_agg"]);
    }
    assert_eq!(CountMode::default(), CountMode::Valid);
    assert_eq!(AggExpr::count("v").to_string(), "count(v)");
    assert_eq!(
        AggExpr::count_with("v", CountMode::Valid).to_string(),
        "count(v)"
    );
    assert_eq!(
        AggExpr::count_with("v", CountMode::Null).to_string(),
        "count(v, mode=null)"
    );
    assert_eq!(
        AggExpr::count_with("v", CountMode::All)
            .alias("n")
            .to_string(),
        "count(v, mode=all) AS n"
    );
    assert_eq!(
        AggExpr::count("v"),
        AggExpr::count_with("v", CountMode::Valid)
    );
    assert_ne!(
        AggExpr::count("v"),
        AggExpr::count_with("v", CountMode::Null)
    );
    assert_ne!(AggExpr::count("v"), AggExpr::count("w"));
    assert_ne!(AggExpr::count_with("v", CountMode::All), AggExpr::size());
}

#[test]
fn test_count_errors_like_the_other_aggregates() {
    let df = fixture();
    let g = df.group_by("k").unwrap();
    for mode in MODES {
        errors_match(
            &g.count_with("nope", mode).unwrap_err(),
            &g.sum("nope").unwrap_err(),
        );
        errors_match(
            &g.agg(&[AggExpr::size(), AggExpr::count_with("nope", mode)])
                .unwrap_err(),
            &g.max("nope").unwrap_err(),
        );
    }
    errors_match(&g.count("nope").unwrap_err(), &g.sum("nope").unwrap_err());
    // Names are checked before any column.
    match g.agg(&[AggExpr::count("nope"), AggExpr::count("nope")]) {
        Err(RusticFramesError::DuplicateColumnName(n)) => assert_eq!(n, "nope_count"),
        other => panic!("{other:?}"),
    }
    match g.agg(&[AggExpr::count("nope").alias("k")]) {
        Err(RusticFramesError::DuplicateColumnName(n)) => assert_eq!(n, "k"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn test_count_of_encoded_floats_skips_nan() {
    // Dictionary and run-end encoded floats: a NaN value is missing too.
    use arrow::array::{DictionaryArray, Float64Array, Int32Array, RunArray};
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;
    let values = Float64Array::from(vec![Some(1.0), Some(f64::NAN), None]);
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), Some(2), None, Some(1)]),
        Arc::new(values.clone()),
    )
    .unwrap();
    let ree = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![1, 2, 3, 4, 5]),
        &Float64Array::from(vec![Some(1.0), Some(f64::NAN), None, None, Some(f64::NAN)]),
    )
    .unwrap();
    for data in [Arc::new(dict) as arrow::array::ArrayRef, Arc::new(ree)] {
        let df = DataFrame::new(vec![
            Series::from("k", vec![1i32, 1, 1, 1, 1]),
            Series::new("v", data),
        ])
        .unwrap();
        let g = df.group_by("k").unwrap();
        let out = g
            .agg(&[
                AggExpr::count("v"),
                AggExpr::count_with("v", CountMode::Null).alias("m"),
                AggExpr::count_with("v", CountMode::All).alias("a"),
            ])
            .unwrap();
        assert_eq!(out.row(0).unwrap(), ["1", "1", "4", "5"]);
    }
}

// Whether row `row` of `s` is null (Arrow's missing value; NaN is a value).
fn null(s: &Series, row: usize) -> bool {
    use arrow::array::Array;
    s.data().is_null(row)
}

#[test]
#[ignore = "M5: Arrow count of NaN not implemented yet"]
fn test_count_with_skipna_false_counts_nan_as_a_value() {
    let df = fixture();
    let arrow = skipna(false);
    for column in ["k", "kf"].into_iter().chain(VALUES) {
        let s = df.column(column).unwrap().clone();
        let df = with_indicator(&df, "\0valid", |r| !null(&s, r));
        let df = with_indicator(&df, "\0null", |r| null(&s, r));
        let df = with_indicator(&df, "\0row", |_| true);
        let name = format!("{column}_count");
        for options in all_group_by_options() {
            for keys in [&["k"][..], &["kf"], &["k", "kf"]] {
                let g = df.group_by_with(keys, options).unwrap();
                for (mode, indicator) in MODES.into_iter().zip(["\0valid", "\0null", "\0row"]) {
                    let want = g.agg(&[AggExpr::sum(indicator).alias(&name)]).unwrap();
                    let got = g.count_with_options(column, mode, arrow).unwrap();
                    assert_bit_identical(&got, &want);
                    let agg = g
                        .agg(&[AggExpr::count_with_options(column, mode, arrow)])
                        .unwrap();
                    assert_bit_identical(&agg, &got);
                    // The default options are pandas': `count_with`.
                    assert_bit_identical(
                        &g.count_with_options(column, mode, skipna(true)).unwrap(),
                        &g.count_with(column, mode).unwrap(),
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "M5: Arrow count of NaN not implemented yet"]
fn test_count_with_options_display_equality_and_errors() {
    let arrow = skipna(false);
    assert_eq!(
        AggExpr::count_with_options("v", CountMode::Valid, arrow).to_string(),
        "count(v, skipna=false)"
    );
    assert_eq!(
        AggExpr::count_with_options("v", CountMode::Null, arrow)
            .alias("n")
            .to_string(),
        "count(v, skipna=false, mode=null) AS n"
    );
    assert_eq!(
        AggExpr::count_with_options("v", CountMode::All, AggOptions::new()).to_string(),
        "count(v, mode=all)"
    );
    assert_eq!(
        AggExpr::count_with_options("v", CountMode::Valid, AggOptions::new()),
        AggExpr::count("v")
    );
    assert_ne!(
        AggExpr::count_with_options("v", CountMode::Valid, arrow),
        AggExpr::count("v")
    );
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "a"]),
        Series::from("v", vec![Some(1.0), Some(f64::NAN), None]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let out = g
        .agg(&[
            AggExpr::count("v"),
            AggExpr::count_with_options("v", CountMode::Valid, arrow).alias("arrow"),
            AggExpr::count_with_options("v", CountMode::Null, arrow).alias("nulls"),
        ])
        .unwrap();
    assert_eq!(out.row(0).unwrap(), ["a", "1", "2", "1"]);
    errors_match(
        &g.count_with_options("nope", CountMode::Valid, arrow)
            .unwrap_err(),
        &g.sum("nope").unwrap_err(),
    );
}
