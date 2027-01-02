//! Which dtypes each aggregation, key extraction, sort, comparison and
//! arithmetic operation accepts, how each dtype is displayed, and what comes
//! back: the result type and value for every supported dtype, and the exact
//! error for the others.

use crate::utils::numeric_keys;
use crate::{AggOptions, DataFrame, GroupByOptions, RusticFramesError, ScalarValue, Series};
use arrow::array::{Array, ArrayRef, AsArray, Int64Array};
use arrow::datatypes::{DataType, TimeUnit};
use std::sync::Arc;

const SIGNED: [DataType; 4] = [
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
];
const UNSIGNED: [DataType; 4] = [
    DataType::UInt8,
    DataType::UInt16,
    DataType::UInt32,
    DataType::UInt64,
];
const FLOATS: [DataType; 2] = [DataType::Float32, DataType::Float64];
const UNITS: [TimeUnit; 4] = [
    TimeUnit::Second,
    TimeUnit::Millisecond,
    TimeUnit::Microsecond,
    TimeUnit::Nanosecond,
];

fn numbers() -> Vec<DataType> {
    SIGNED
        .iter()
        .chain(&UNSIGNED)
        .chain(&FLOATS)
        .cloned()
        .collect()
}

// Dates and timestamps of every unit, with and without a timezone.
fn temporal() -> Vec<DataType> {
    let mut out = vec![DataType::Date32, DataType::Date64];
    for unit in UNITS {
        out.push(DataType::Timestamp(unit, None));
        out.push(DataType::Timestamp(unit, Some(Arc::from("+00:00"))));
    }
    out
}

// Dtypes that no numeric aggregation accepts.
fn others() -> Vec<DataType> {
    vec![DataType::Utf8, DataType::Boolean]
}

// Dtypes without a `sum`: strings (booleans sum, see
// `series/tests/agg_bool_string`).
fn without_sum() -> Vec<DataType> {
    vec![DataType::Utf8]
}

// Dtypes without a `min` or `max`: `Utf8` and `Boolean` have them now, and
// `LargeUtf8` does not.
fn without_min_max() -> Vec<DataType> {
    vec![DataType::LargeUtf8]
}

// `values` as an array of `dtype` (small integers survive every cast).
fn array(dtype: &DataType, values: &[Option<i64>]) -> ArrayRef {
    let ints: ArrayRef = Arc::new(Int64Array::from(values.to_vec()));
    let via = if matches!(dtype, DataType::Date32 | DataType::Time32(_)) {
        arrow::compute::cast(&ints, &DataType::Int32).unwrap()
    } else {
        ints
    };
    let out = arrow::compute::cast(&via, dtype).unwrap();
    assert_eq!(out.data_type(), dtype);
    out
}

fn series(dtype: &DataType, values: &[Option<i64>]) -> Series {
    Series::new("v", array(dtype, values))
}

// The value `v` as a `ScalarValue` of `dtype`.
fn scalar(dtype: &DataType, v: i64) -> ScalarValue {
    match dtype {
        DataType::Int8 => ScalarValue::Int8(v as i8),
        DataType::Int16 => ScalarValue::Int16(v as i16),
        DataType::Int32 => ScalarValue::Int32(v as i32),
        DataType::Int64 => ScalarValue::Int64(v),
        DataType::UInt8 => ScalarValue::UInt8(v as u8),
        DataType::UInt16 => ScalarValue::UInt16(v as u16),
        DataType::UInt32 => ScalarValue::UInt32(v as u32),
        DataType::UInt64 => ScalarValue::UInt64(v as u64),
        DataType::Float32 => ScalarValue::Float32(v as f32),
        DataType::Float64 => ScalarValue::Float64(v as f64),
        DataType::Date32 => ScalarValue::Date32(v as i32),
        DataType::Date64 => ScalarValue::Date64(v),
        DataType::Timestamp(unit, tz) => ScalarValue::Timestamp(v, *unit, tz.clone()),
        other => panic!("no scalar for {other:?}"),
    }
}

// The error's variant and message, as "Variant: message".
fn err_text<T: std::fmt::Debug>(r: Result<T, RusticFramesError>) -> String {
    match r.unwrap_err() {
        RusticFramesError::OperationNotSupported(m) => format!("OperationNotSupported: {m}"),
        RusticFramesError::ArithmeticOverflow(m) => format!("ArithmeticOverflow: {m}"),
        RusticFramesError::TypeMismatch(m) => format!("TypeMismatch: {m}"),
        other => panic!("unexpected error {other:?}"),
    }
}

fn not_supported(op: &str, dtype: &DataType) -> String {
    format!("OperationNotSupported: {op} not supported for {dtype:?}")
}

const VALUES: [Option<i64>; 4] = [Some(3), None, Some(1), Some(2)];

#[test]
fn test_series_sum_per_dtype() {
    for dtype in SIGNED {
        let s = series(&dtype, &VALUES);
        assert_eq!(s.sum().unwrap(), ScalarValue::Int64(6), "{dtype:?}");
        let s_false = s.sum_with(AggOptions::new().skipna(false)).unwrap();
        assert_eq!(s_false, ScalarValue::Int64(6), "{dtype:?}");
    }
    for dtype in UNSIGNED {
        let s = series(&dtype, &VALUES);
        assert_eq!(s.sum().unwrap(), ScalarValue::UInt64(6), "{dtype:?}");
    }
    let f32s = series(&DataType::Float32, &VALUES);
    assert_eq!(f32s.sum().unwrap(), ScalarValue::Float32(6.0));
    let f64s = series(&DataType::Float64, &VALUES);
    assert_eq!(f64s.sum().unwrap(), ScalarValue::Float64(6.0));
    for dtype in temporal().into_iter().chain(without_sum()) {
        let s = series(&dtype, &VALUES);
        assert_eq!(err_text(s.sum()), not_supported("sum()", &dtype));
        let skip = AggOptions::new().skipna(false);
        assert_eq!(err_text(s.sum_with(skip)), not_supported("sum()", &dtype));
    }
}

#[test]
fn test_series_sum_overflow_messages() {
    let s = Series::from("big", vec![i64::MAX, 1]);
    assert_eq!(
        err_text(s.sum()),
        "ArithmeticOverflow: sum of column 'big' (Int64) does not fit in i64"
    );
    let s = Series::from("big", vec![u64::MAX, 1]);
    assert_eq!(
        err_text(s.sum()),
        "ArithmeticOverflow: sum of column 'big' (UInt64) does not fit in u64"
    );
}

#[test]
fn test_series_mean_std_var_per_dtype() {
    for skipna in [true, false] {
        let options = AggOptions::new().skipna(skipna);
        for dtype in numbers() {
            let s = series(&dtype, &VALUES);
            assert_eq!(s.mean_with(options).unwrap(), 2.0, "{dtype:?}");
            assert_eq!(s.var_with(options).unwrap(), 1.0, "{dtype:?}");
            assert_eq!(s.std_with(options).unwrap(), 1.0, "{dtype:?}");
        }
        for dtype in temporal().into_iter().chain(others()) {
            let s = series(&dtype, &VALUES);
            assert_eq!(
                err_text(s.mean_with(options)),
                not_supported("mean()", &dtype)
            );
            // std and var report the error of the sum they start from.
            assert_eq!(
                err_text(s.var_with(options)),
                not_supported("sum()", &dtype)
            );
            assert_eq!(
                err_text(s.std_with(options)),
                not_supported("sum()", &dtype)
            );
            // With fewer than two valid values they are NaN before any
            // dtype check.
            let one = series(&dtype, &[Some(1), None]);
            assert!(one.var_with(options).unwrap().is_nan(), "{dtype:?}");
            assert!(one.std_with(options).unwrap().is_nan(), "{dtype:?}");
        }
    }
}

#[test]
fn test_series_min_max_per_dtype() {
    for dtype in numbers().into_iter().chain(temporal()) {
        let s = series(&dtype, &VALUES);
        assert_eq!(s.min().unwrap(), scalar(&dtype, 1), "{dtype:?}");
        assert_eq!(s.max().unwrap(), scalar(&dtype, 3), "{dtype:?}");
        let empty = series(&dtype, &[None, None]);
        // Floats without a value give NaN, every other dtype null.
        let none = match dtype {
            DataType::Float32 => ScalarValue::Float32(f32::NAN),
            DataType::Float64 => ScalarValue::Float64(f64::NAN),
            _ => ScalarValue::Null,
        };
        for got in [empty.min().unwrap(), empty.max().unwrap()] {
            match (&got, &none) {
                (ScalarValue::Float32(a), ScalarValue::Float32(_)) => assert!(a.is_nan()),
                (ScalarValue::Float64(a), ScalarValue::Float64(_)) => assert!(a.is_nan()),
                _ => assert_eq!(got, none, "{dtype:?}"),
            }
        }
    }
    for dtype in without_min_max() {
        let s = series(&dtype, &VALUES);
        assert_eq!(err_text(s.min()), not_supported("min()", &dtype));
        assert_eq!(err_text(s.max()), not_supported("max()", &dtype));
    }
}

// Groups `a` = [3, null], `b` = [1, 2] and `c` = [null].
fn grouped(dtype: &DataType) -> DataFrame {
    let keys = Series::from("k", vec!["a", "a", "b", "b", "c"]);
    let values = series(dtype, &[Some(3), None, Some(1), Some(2), None]);
    DataFrame::new(vec![keys, values]).unwrap()
}

// The aggregate column of a one-aggregate result (after the key).
fn aggregate(df: &DataFrame) -> ArrayRef {
    assert_eq!(df.columns().len(), 2);
    df.columns()[1].data().clone()
}

#[test]
fn test_group_sum_per_dtype() {
    for skipna in [true, false] {
        let options = AggOptions::new().skipna(skipna);
        for dtype in numbers() {
            let df = grouped(&dtype);
            let out = df.group_by("k").unwrap().sum_with("v", options).unwrap();
            let want_type = if SIGNED.contains(&dtype) {
                DataType::Int64
            } else if UNSIGNED.contains(&dtype) {
                DataType::UInt64
            } else {
                dtype.clone()
            };
            let want = array(&want_type, &[Some(3), Some(3), Some(0)]);
            assert_eq!(&aggregate(&out), &want, "{dtype:?}");
        }
        for dtype in temporal().into_iter().chain(without_sum()) {
            let g = grouped(&dtype).group_by("k").unwrap();
            assert_eq!(
                err_text(g.sum_with("v", options)),
                not_supported("sum()", &dtype)
            );
        }
    }
}

#[test]
fn test_group_sum_overflow_messages() {
    for (values, wide) in [
        (Series::from("v", vec![i64::MAX, 1]), "i64"),
        (Series::from("v", vec![u64::MAX, 1]), "u64"),
    ] {
        let dtype = values.dtype().clone();
        let df = DataFrame::new(vec![Series::from("k", vec![1i32, 1]), values]).unwrap();
        let err = err_text(df.group_by("k").unwrap().sum("v"));
        assert_eq!(
            err,
            format!(
                "ArithmeticOverflow: sum of column 'v' ({dtype:?}) does not fit in {wide} for some group"
            )
        );
    }
}

#[test]
fn test_group_mean_per_dtype() {
    for skipna in [true, false] {
        let options = AggOptions::new().skipna(skipna);
        for dtype in numbers() {
            let df = grouped(&dtype);
            let out = df.group_by("k").unwrap().mean_with("v", options).unwrap();
            let means = &out.columns()[1];
            assert_eq!(means.dtype(), &DataType::Float64, "{dtype:?}");
            let means = means
                .data()
                .as_any()
                .downcast_ref::<arrow::array::Float64Array>();
            let means: Vec<f64> = means.unwrap().values().to_vec();
            assert_eq!(&means[..2], &[3.0, 1.5], "{dtype:?}");
            assert!(means[2].is_nan(), "{dtype:?}");
        }
        for dtype in temporal().into_iter().chain(others()) {
            let g = grouped(&dtype).group_by("k").unwrap();
            assert_eq!(
                err_text(g.mean_with("v", options)),
                not_supported("mean()", &dtype)
            );
        }
    }
}

#[test]
fn test_group_min_max_per_dtype() {
    for dtype in numbers().into_iter().chain(temporal()) {
        let g = grouped(&dtype).group_by("k").unwrap();
        // Group `c` has no value: null, but NaN in a float column.
        let min = aggregate(&g.min("v").unwrap());
        let max = aggregate(&g.max("v").unwrap());
        if FLOATS.contains(&dtype) {
            for (got, want) in [(&min, [3.0, 1.0]), (&max, [3.0, 2.0])] {
                let got = arrow::compute::cast(got, &DataType::Float64).unwrap();
                let got = got.as_primitive::<arrow::datatypes::Float64Type>();
                assert_eq!([got.value(0), got.value(1)], want, "{dtype:?}");
                assert!(got.is_valid(2) && got.value(2).is_nan(), "{dtype:?}");
            }
            continue;
        }
        assert_eq!(&min, &array(&dtype, &[Some(3), Some(1), None]), "{dtype:?}");
        assert_eq!(&max, &array(&dtype, &[Some(3), Some(2), None]), "{dtype:?}");
    }
    for dtype in without_min_max() {
        let g = grouped(&dtype).group_by("k").unwrap();
        assert_eq!(err_text(g.min("v")), not_supported("min()", &dtype));
        assert_eq!(err_text(g.max("v")), not_supported("max()", &dtype));
    }
}

#[test]
fn test_numeric_keys_per_dtype() {
    let values = [Some(5), Some(3), Some(5), None];
    let int_keys = numeric_keys(&series(&DataType::Int64, &values)).unwrap();
    assert_eq!(int_keys[0], int_keys[2]);
    assert!(int_keys[1] < int_keys[0]);
    assert_eq!(int_keys[3], None);
    // Every integer, float, date and timestamp dtype encodes a value as the
    // same key as the `Int64` of its raw value.
    for dtype in numbers().into_iter().chain(temporal()) {
        let keys = numeric_keys(&series(&dtype, &values)).unwrap();
        assert_eq!(keys, int_keys, "{dtype:?}");
    }
    let bools = numeric_keys(&series(&DataType::Boolean, &[Some(1), Some(0), None])).unwrap();
    let bits = numeric_keys(&series(&DataType::Int64, &[Some(1), Some(0), None])).unwrap();
    assert_eq!(bools, bits);
    let strings = series(&DataType::Utf8, &values);
    assert_eq!(
        err_text(numeric_keys(&strings)),
        "TypeMismatch: numeric key extraction not supported for Utf8"
    );
}

#[test]
fn test_group_by_keys_per_dtype() {
    // Equal raw values group together, groups in ascending key order, the
    // missing key last.
    for dtype in numbers().into_iter().chain(temporal()) {
        let keys = Series::new("k", array(&dtype, &[Some(5), Some(3), Some(5), None]));
        let df = DataFrame::new(vec![keys, Series::from("x", vec![1i32; 4])]).unwrap();
        let out = df
            .group_by_with(&["k"], GroupByOptions::new().dropna(false))
            .unwrap()
            .size()
            .unwrap();
        let want = array(&dtype, &[Some(3), Some(5), None]);
        assert_eq!(out.columns()[0].data(), &want, "{dtype:?}");
        let counts: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 1]));
        assert_eq!(&aggregate(&out), &counts, "{dtype:?}");
    }
}

// Dtypes no operation of the crate supports, next to the supported ones.
fn unsupported_everywhere() -> Vec<DataType> {
    vec![
        DataType::Float16,
        DataType::Decimal128(10, 2),
        DataType::LargeUtf8,
        DataType::Null,
    ]
}

#[test]
fn test_is_numeric_per_dtype() {
    for dtype in numbers() {
        let s = Series::new("x", arrow::array::new_empty_array(&dtype));
        assert!(s.is_numeric(), "{dtype:?}");
    }
    for dtype in temporal()
        .into_iter()
        .chain(others())
        .chain(unsupported_everywhere())
    {
        let s = Series::new("x", arrow::array::new_empty_array(&dtype));
        assert!(!s.is_numeric(), "{dtype:?}");
    }
}

#[test]
fn test_key_domain_per_dtype() {
    use crate::utils::{KeyDomain, key_domain};
    for dtype in numbers() {
        assert_eq!(key_domain(&dtype), KeyDomain::Number, "{dtype:?}");
    }
    assert_eq!(key_domain(&DataType::Utf8), KeyDomain::Str);
    assert_eq!(key_domain(&DataType::Boolean), KeyDomain::Bool);
    assert_eq!(key_domain(&DataType::Date32), KeyDomain::Date32);
    assert_eq!(key_domain(&DataType::Date64), KeyDomain::Date64);
    for unit in UNITS {
        for tz in [None, Some(Arc::from("+00:00"))] {
            let dtype = DataType::Timestamp(unit, tz);
            assert_eq!(key_domain(&dtype), KeyDomain::Timestamp(unit));
        }
    }
    for dtype in unsupported_everywhere() {
        assert_eq!(key_domain(&dtype), KeyDomain::Unsupported, "{dtype:?}");
    }
}

#[test]
fn test_number_literals_next_to_each_number_dtype() {
    use crate::{col, lit};
    for dtype in numbers() {
        let x = series(&dtype, &[Some(1), None, Some(2)]);
        let df = DataFrame::new(vec![x]).unwrap();
        let shown = |e: crate::Expr| {
            let s = e.evaluate(&df).unwrap();
            assert_eq!(s.dtype(), &DataType::Boolean, "{dtype:?}");
            (0..s.len())
                .map(|i| s.value_at(i).unwrap())
                .collect::<Vec<_>>()
        };
        // An integer literal takes the column's type; a float one is
        // compared in Float64 next to integers (0.5 is exact in Float32).
        assert_eq!(shown(col("v").gt(lit(1))), ["false", "null", "true"]);
        assert_eq!(shown(col("v").gt(lit(1.5))), ["false", "null", "true"]);
        assert_eq!(shown(col("v").eq(lit(2))), ["false", "null", "true"]);
    }
}

#[test]
fn test_float_min_max_at_the_identity() {
    // A float column whose extreme is the kernel's identity (an infinity)
    // still has that value.
    let f64s = Series::from("x", vec![f64::NEG_INFINITY, f64::NAN]);
    assert_eq!(f64s.min().unwrap(), ScalarValue::Float64(f64::NEG_INFINITY));
    assert_eq!(f64s.max().unwrap(), ScalarValue::Float64(f64::NEG_INFINITY));
    let f32s = Series::from("x", vec![f32::INFINITY, f32::NAN]);
    assert_eq!(f32s.min().unwrap(), ScalarValue::Float32(f32::INFINITY));
    // One with only NaN and nulls has none: NaN, or null for Arrow.
    let arrow = AggOptions::new().all_missing_null(true);
    for (nan, is_f32) in [
        (Series::from("x", vec![f64::NAN, f64::NAN]), false),
        (Series::from("x", vec![Some(f32::NAN), None]), true),
    ] {
        for got in [nan.min().unwrap(), nan.max().unwrap()] {
            match got {
                ScalarValue::Float32(v) => assert!(is_f32 && v.is_nan()),
                ScalarValue::Float64(v) => assert!(!is_f32 && v.is_nan()),
                other => panic!("expected NaN, got {other:?}"),
            }
        }
        assert_eq!(nan.min_with(arrow).unwrap(), ScalarValue::Null);
        assert_eq!(nan.max_with(arrow).unwrap(), ScalarValue::Null);
    }
    // Integers have no NaN: their identity is an ordinary value.
    let ints = Series::from("x", vec![i64::MIN]);
    assert_eq!(ints.max().unwrap(), ScalarValue::Int64(i64::MIN));
    let bytes = Series::from("x", vec![u8::MAX]);
    assert_eq!(bytes.min().unwrap(), ScalarValue::UInt8(u8::MAX));
}

#[test]
fn test_comparisons_treat_signed_zero_and_nan_like_pandas_per_float_dtype() {
    for dtype in FLOATS {
        let zeros = arrow::compute::cast(
            &(Arc::new(arrow::array::Float64Array::from(vec![-0.0, f64::NAN, 1.0])) as ArrayRef),
            &dtype,
        )
        .unwrap();
        let s = Series::new("x", zeros);
        // A scalar compares in the column's own type: build +0.0 in it.
        let zero = arrow::compute::cast(
            &(Arc::new(arrow::array::Float64Array::from(vec![0.0])) as ArrayRef),
            &dtype,
        )
        .unwrap();
        let zero = Series::new("z", zero);
        let mask = s.equal(zero.min().unwrap()).unwrap();
        let shown: Vec<String> = (0..3).map(|i| mask.value_at(i).unwrap()).collect();
        assert_eq!(shown, ["true", "false", "false"], "{dtype:?}");
        let mask = s.not_equal(zero.min().unwrap()).unwrap();
        let shown: Vec<String> = (0..3).map(|i| mask.value_at(i).unwrap()).collect();
        assert_eq!(shown, ["false", "true", "true"], "{dtype:?}");
    }
}

// Dtypes that only some operations handle, or none.
fn uncommon() -> Vec<DataType> {
    vec![
        DataType::Float16,
        DataType::Decimal128(10, 2),
        DataType::LargeUtf8,
        DataType::Time32(TimeUnit::Second),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Duration(TimeUnit::Second),
    ]
}

#[test]
fn test_sort_and_top_k_per_dtype() {
    let frame = |dtype: &DataType, values: &[Option<i64>]| {
        let row = Series::from("row", (0..values.len() as i32).collect::<Vec<_>>());
        DataFrame::new(vec![series(dtype, values), row]).unwrap()
    };
    let rows = |df: DataFrame| -> Vec<String> {
        let row = df.column("row").unwrap();
        (0..row.len()).map(|i| row.value_at(i).unwrap()).collect()
    };
    for dtype in numbers().into_iter().chain(temporal()) {
        let df = frame(&dtype, &[Some(3), None, Some(1), Some(2), Some(1)]);
        let asc = [("v", true)];
        let desc = [("v", false)];
        let sorted = |by| rows(df.sort_by_columns(by).unwrap());
        assert_eq!(sorted(&asc), ["2", "4", "3", "0", "1"], "{dtype:?}");
        assert_eq!(sorted(&desc), ["0", "3", "2", "4", "1"], "{dtype:?}");
        let top = |by| rows(df.top_k(by, 3).unwrap());
        assert_eq!(top(&asc), ["2", "4", "3"], "{dtype:?}");
        assert_eq!(top(&desc), ["0", "3", "2"], "{dtype:?}");
        // The dtype survives the sort, timezone included.
        let out = df.sort_by("v", true).unwrap();
        assert_eq!(out.column("v").unwrap().dtype(), &dtype);
    }
    // Strings sort by text and booleans false first.
    for dtype in others() {
        let df = frame(&dtype, &[Some(1), None, Some(0)]);
        assert_eq!(rows(df.sort_by("v", true).unwrap()), ["2", "0", "1"]);
        assert_eq!(rows(df.top_k(&[("v", false)], 1).unwrap()), ["0"]);
    }
    for dtype in uncommon() {
        let df = frame(&dtype, &[Some(3), None, Some(1)]);
        let want = format!("OperationNotSupported: Sorting not supported for {dtype:?}");
        assert_eq!(err_text(df.sort_by("v", true)), want);
        assert_eq!(
            err_text(df.sort_by_columns(&[("row", true), ("v", true)])),
            want
        );
        assert_eq!(err_text(df.top_k(&[("v", true)], 1)), want);
    }
}

#[test]
fn test_display_per_dtype() {
    let shown = |dtype: &DataType, v: i64| {
        let s = series(dtype, &[Some(v), None]);
        assert_eq!(s.value_at(1).unwrap(), "null", "{dtype:?}");
        s.value_at(0).unwrap()
    };
    for dtype in numbers() {
        assert_eq!(shown(&dtype, 3), "3", "{dtype:?}");
    }
    assert_eq!(shown(&DataType::Boolean, 1), "true");
    assert_eq!(shown(&DataType::Utf8, 3), "3");
    assert_eq!(shown(&DataType::Date32, 3), "1970-01-04");
    assert_eq!(shown(&DataType::Date64, 86_400_000), "1970-01-02 00:00:00");
    // One minute and one second in every unit.
    for (unit, count) in UNITS
        .into_iter()
        .zip([61, 61_000, 61_000_000, 61_000_000_000])
    {
        for tz in [None, Some(Arc::from("+00:00"))] {
            let dtype = DataType::Timestamp(unit, tz);
            assert_eq!(shown(&dtype, count), "1970-01-01 00:01:01", "{dtype:?}");
        }
    }
    for dtype in uncommon() {
        assert_eq!(shown(&dtype, 3), format!("Unsupported type: {dtype:?}"));
    }
}

#[test]
fn test_comparisons_per_dtype() {
    for dtype in numbers()
        .into_iter()
        .chain(temporal())
        .chain(uncommon())
        .chain([DataType::Utf8])
    {
        let s = series(&dtype, &[Some(1), None, Some(3)]);
        let other = series(&dtype, &[Some(2), Some(2), Some(2)]);
        let mask = s.less_than(other.data()).unwrap();
        let shown: Vec<String> = (0..3).map(|i| mask.value_at(i).unwrap()).collect();
        assert_eq!(shown, ["true", "null", "false"], "{dtype:?}");
    }
}

#[test]
fn test_number_literal_arithmetic_per_dtype() {
    use crate::{col, lit};
    let supported = [
        DataType::Int32,
        DataType::Int64,
        DataType::Float32,
        DataType::Float64,
    ];
    for dtype in numbers() {
        let df = DataFrame::new(vec![series(&dtype, &[Some(1), None, Some(2)])]).unwrap();
        let sum = (col("v") + lit(1)).evaluate(&df);
        if supported.contains(&dtype) {
            // The literal is repeated in the column's type.
            let want = array(&dtype, &[Some(2), None, Some(3)]);
            assert_eq!(sum.unwrap().data(), &want, "{dtype:?}");
        } else {
            let want = format!("TypeMismatch: + not supported between {dtype:?} and {dtype:?}");
            assert_eq!(err_text(sum), want);
        }
    }
}

#[test]
fn test_arithmetic_per_dtype() {
    let ints = [DataType::Int32, DataType::Int64];
    for dtype in numbers()
        .into_iter()
        .chain(temporal())
        .chain(others())
        .chain(uncommon())
    {
        let (a, b) = (series(&dtype, &[Some(1)]), series(&dtype, &[Some(1)]));
        let error =
            |op: &str| format!("TypeMismatch: {op} not supported between {dtype:?} and {dtype:?}");
        if ints.contains(&dtype) || FLOATS.contains(&dtype) {
            assert_eq!(a.add(&b).unwrap().data(), &array(&dtype, &[Some(2)]));
        } else {
            assert_eq!(err_text(a.add(&b)), error("+"));
        }
        if ints.contains(&dtype) {
            assert_eq!(a.modulo(&b).unwrap().data(), &array(&dtype, &[Some(0)]));
        } else {
            assert_eq!(err_text(a.modulo(&b)), error("%"));
        }
    }
}
