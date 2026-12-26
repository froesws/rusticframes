//! `GroupedDataFrame::agg` and `AggExpr`: several aggregates in one call,
//! each column bit-identical to the single-aggregate method of the same
//! name.

use crate::dataframe::groupby::GroupedDataFrame;
use crate::test_util::{Lcg, assert_bit_identical};
use crate::{AggExpr, AggOptions, DataFrame, GroupByOptions, RusticFramesError, Series};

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
        (AggExpr::count(), |g, _| g.count()),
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
            AggExpr::count(),
            AggExpr::sum("i32"),
            AggExpr::mean("u8"),
            AggExpr::min("d"),
        ])
        .unwrap();
    assert_eq!(
        out.column_names(),
        ["k", "kf", "f64_max", "count", "i32_sum", "u8_mean", "d_min"]
    );
    assert_eq!(out.shape().0, g.count().unwrap().shape().0);
}

#[test]
fn test_default_names_get_agg_suffix_on_a_key_clash() {
    let df = DataFrame::new(vec![
        Series::from("count", vec![1i32, 1, 2]),
        Series::from("v_sum", vec![1i32, 2, 2]),
        Series::from("v", vec![1.0, 2.0, 3.0]),
    ])
    .unwrap();
    let g = df.group_by_columns(&["count", "v_sum"]).unwrap();
    let out = g.agg(&[AggExpr::count(), AggExpr::sum("v")]).unwrap();
    assert_eq!(
        out.column_names(),
        ["count", "v_sum", "count_agg", "v_sum_agg"]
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
            AggExpr::count().alias("n"),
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
    duplicate(&[AggExpr::count(), AggExpr::count()], "count");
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
        errors_match(&g.agg(&[AggExpr::count(), agg]).unwrap_err(), &single);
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
            AggExpr::count().alias("count_order"),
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
        g.count().unwrap(),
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
    assert_eq!(AggExpr::count().to_string(), "count()");
    assert_eq!(AggExpr::count().alias("n").to_string(), "count() AS n");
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
#[ignore = "M5: size not implemented yet"]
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
#[ignore = "M5: size not implemented yet"]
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
