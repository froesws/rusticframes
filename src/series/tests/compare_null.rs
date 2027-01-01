//! Comparing a column with `ScalarValue::Null`, as pandas: `false` for `==`,
//! `<`, `<=`, `>` and `>=`, `true` for `!=`; an element that is null itself
//! stays null, as for any other scalar. `CompareOptions::new()
//! .null_scalar_is_null(true)` gives Arrow's result, null everywhere.
//! Expressions have no null literal, so only `Series` reaches this.

use crate::{BinaryOp, CompareOptions, DataFrame, ScalarValue, Series};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Float32Array, Float64Array, Int8Array,
    Int32Array, Int64Array, Scalar, StringArray, TimestampMillisecondArray, UInt64Array,
    new_null_array,
};
use std::sync::Arc;

const OPS: [BinaryOp; 6] = [
    BinaryOp::Eq,
    BinaryOp::NotEq,
    BinaryOp::Lt,
    BinaryOp::LtEq,
    BinaryOp::Gt,
    BinaryOp::GtEq,
];

fn series(data: ArrayRef) -> Series {
    Series::new("x", data)
}

// One column per dtype, rows `[v, null, v, v]` (or without the null).
fn columns(with_null: bool) -> Vec<Series> {
    let n = |i: usize| !with_null || i != 1;
    let opt = |i: usize| n(i).then_some(i as i32);
    let ints = (0..4).map(opt);
    vec![
        series(Arc::new(Int8Array::from_iter(
            ints.clone().map(|v| v.map(|v| v as i8)),
        ))),
        series(Arc::new(Int32Array::from_iter(ints.clone()))),
        series(Arc::new(Int64Array::from_iter(
            ints.clone().map(|v| v.map(i64::from)),
        ))),
        series(Arc::new(UInt64Array::from_iter(
            ints.clone().map(|v| v.map(|v| v as u64)),
        ))),
        series(Arc::new(Float32Array::from_iter(
            ints.clone().map(|v| v.map(|v| v as f32)),
        ))),
        series(Arc::new(Float64Array::from_iter(
            ints.clone().map(|v| v.map(f64::from)),
        ))),
        series(Arc::new(StringArray::from_iter(
            (0..4).map(|i| n(i).then(|| ["a", "b", "c", "d"][i])),
        ))),
        series(Arc::new(BooleanArray::from_iter(
            (0..4).map(|i| n(i).then_some(i % 2 == 0)),
        ))),
        series(Arc::new(Date32Array::from_iter(ints.clone()))),
        series(Arc::new(TimestampMillisecondArray::from_iter(
            ints.map(|v| v.map(i64::from)),
        ))),
    ]
}

fn mask(s: &Series) -> Vec<Option<bool>> {
    s.data().as_boolean().iter().collect()
}

// The pandas result for `op` against a null scalar on `column`.
fn expected(column: &Series, op: BinaryOp) -> Vec<Option<bool>> {
    (0..column.len())
        .map(|i| (!column.data().is_null(i)).then_some(op == BinaryOp::NotEq))
        .collect()
}

fn compare(column: &Series, op: BinaryOp, value: ScalarValue) -> Series {
    column
        .compare_with(op, value, CompareOptions::new())
        .unwrap()
}

fn by_method(column: &Series, op: BinaryOp, value: ScalarValue) -> Series {
    match op {
        BinaryOp::Eq => column.equal(value),
        BinaryOp::NotEq => column.not_equal(value),
        BinaryOp::Lt => column.less_than(value),
        BinaryOp::LtEq => column.less_than_or_equal(value),
        BinaryOp::Gt => column.greater_than(value),
        BinaryOp::GtEq => column.greater_than_or_equal(value),
        _ => unreachable!(),
    }
    .unwrap()
}

#[test]
fn null_scalar_without_nulls_in_the_column() {
    for column in columns(false) {
        for op in OPS {
            let want = vec![Some(op == BinaryOp::NotEq); 4];
            let got = by_method(&column, op, ScalarValue::Null);
            assert_eq!(mask(&got), want, "{:?} {op:?}", column.dtype());
            assert_eq!(got.name(), "x");
            assert_eq!(got.data().null_count(), 0);
            assert_eq!(got, compare(&column, op, ScalarValue::Null));
        }
    }
}

#[test]
fn null_elements_stay_null() {
    for column in columns(true) {
        for op in OPS {
            let got = by_method(&column, op, ScalarValue::Null);
            assert_eq!(
                mask(&got),
                expected(&column, op),
                "{:?} {op:?}",
                column.dtype()
            );
            assert_eq!(got.data().null_count(), 1);
        }
    }
}

#[test]
fn borrowed_and_owned_null_agree() {
    let column = columns(true).remove(1);
    for op in OPS {
        let owned = by_method(&column, op, ScalarValue::Null);
        let borrowed = match op {
            BinaryOp::Eq => column.equal(&ScalarValue::Null),
            BinaryOp::NotEq => column.not_equal(&ScalarValue::Null),
            BinaryOp::Lt => column.less_than(&ScalarValue::Null),
            BinaryOp::LtEq => column.less_than_or_equal(&ScalarValue::Null),
            BinaryOp::Gt => column.greater_than(&ScalarValue::Null),
            BinaryOp::GtEq => column.greater_than_or_equal(&ScalarValue::Null),
            _ => unreachable!(),
        }
        .unwrap();
        assert_eq!(owned, borrowed, "{op:?}");
    }
}

#[test]
fn nan_is_not_null() {
    // NaN is a float value, not a null: against a null scalar it is false
    // for `==` and true for `!=`, like every other float.
    let s = series(Arc::new(Float64Array::from(vec![
        Some(1.0),
        Some(f64::NAN),
        None,
    ])));
    let eq = by_method(&s, BinaryOp::Eq, ScalarValue::Null);
    assert_eq!(mask(&eq), [Some(false), Some(false), None]);
    let ne = by_method(&s, BinaryOp::NotEq, ScalarValue::Null);
    assert_eq!(mask(&ne), [Some(true), Some(true), None]);
}

#[test]
fn empty_and_all_null_columns() {
    let empty = series(Arc::new(Int32Array::from(Vec::<i32>::new())));
    for op in OPS {
        assert_eq!(by_method(&empty, op, ScalarValue::Null).len(), 0);
    }
    let all_null = series(Arc::new(Int32Array::from(vec![None, None])));
    for op in OPS {
        assert_eq!(
            mask(&by_method(&all_null, op, ScalarValue::Null)),
            [None, None]
        );
    }
}

#[test]
fn long_and_sliced_columns() {
    // Past the kernels' block sizes, and at an offset.
    let values = (0..70_001).map(|i| (i % 7 != 3).then_some(i));
    let column = series(Arc::new(Int32Array::from_iter(values)));
    for op in OPS {
        let got = by_method(&column, op, ScalarValue::Null);
        assert_eq!(mask(&got), expected(&column, op));
    }
    let sliced = series(column.data().slice(5, 1000));
    for op in OPS {
        let got = by_method(&sliced, op, ScalarValue::Null);
        assert_eq!(mask(&got), expected(&sliced, op));
    }
}

#[test]
fn arrow_option_gives_null_everywhere() {
    let arrow = CompareOptions::new().null_scalar_is_null(true);
    assert!(arrow.null_scalar_is_null);
    for with_null in [false, true] {
        for column in columns(with_null) {
            for op in OPS {
                let got = column.compare_with(op, ScalarValue::Null, arrow).unwrap();
                assert_eq!(got.len(), 4);
                assert_eq!(got.data().null_count(), 4, "{:?} {op:?}", column.dtype());
                assert_eq!(got.name(), "x");
            }
        }
    }
}

#[test]
fn default_options_are_pandas() {
    assert_eq!(CompareOptions::default(), CompareOptions::new());
    assert!(!CompareOptions::new().null_scalar_is_null);
}

#[test]
fn non_null_scalars_are_unchanged_by_the_options() {
    let column = columns(true).remove(1);
    let arrow = CompareOptions::new().null_scalar_is_null(true);
    for op in OPS {
        let plain = by_method(&column, op, ScalarValue::Int32(2));
        assert_eq!(
            column
                .compare_with(op, ScalarValue::Int32(2), arrow)
                .unwrap(),
            plain
        );
        assert_eq!(
            column
                .compare_with(op, ScalarValue::Int32(2), CompareOptions::new())
                .unwrap(),
            plain
        );
    }
}

#[test]
fn compare_with_rejects_other_operators() {
    let column = columns(false).remove(1);
    for op in [BinaryOp::Add, BinaryOp::And, BinaryOp::Or, BinaryOp::Rem] {
        assert!(
            column
                .compare_with(op, ScalarValue::Null, CompareOptions::new())
                .is_err(),
            "{op:?}"
        );
        assert!(
            column
                .compare_with(op, ScalarValue::Int32(1), CompareOptions::new())
                .is_err(),
            "{op:?}"
        );
    }
}

#[test]
fn a_null_scalar_filters_like_pandas() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 2, 3]),
        Series::new(
            "v",
            Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])),
        ),
    ])
    .unwrap();
    let v = df.column("v").unwrap();
    // `v == None` keeps nothing; `v != None` keeps the rows where v is set.
    let none = df
        .filter_by_mask(&v.equal(ScalarValue::Null).unwrap())
        .unwrap();
    assert_eq!(none.shape().0, 0);
    let some = df
        .filter_by_mask(&v.not_equal(ScalarValue::Null).unwrap())
        .unwrap();
    assert_eq!(some.column("k").unwrap(), &Series::from("k", vec![1i32, 3]));
}

#[test]
fn mismatched_scalars_are_still_errors() {
    let s = Series::from("x", vec![1i64, 2]);
    assert!(s.equal(ScalarValue::Int32(1)).is_err());
    assert!(s.equal(ScalarValue::Float64(1.0)).is_err());
    let opts = CompareOptions::new();
    assert!(
        s.compare_with(BinaryOp::Eq, ScalarValue::Int32(1), opts)
            .is_err()
    );
}

// Typed null scalars (a one-element null array of any dtype) behave like
// `ScalarValue::Null`.

fn typed_null(dtype: &arrow::datatypes::DataType) -> Scalar<ArrayRef> {
    Scalar::new(new_null_array(dtype, 1))
}

fn typed_dtypes() -> Vec<arrow::datatypes::DataType> {
    use arrow::datatypes::DataType;
    vec![
        DataType::Utf8,
        DataType::Int32,
        DataType::Float64,
        DataType::Boolean,
        DataType::Date32,
    ]
}

fn by_method_typed(column: &Series, op: BinaryOp, value: Scalar<ArrayRef>) -> Series {
    match op {
        BinaryOp::Eq => column.equal(value),
        BinaryOp::NotEq => column.not_equal(value),
        BinaryOp::Lt => column.less_than(value),
        BinaryOp::LtEq => column.less_than_or_equal(value),
        BinaryOp::Gt => column.greater_than(value),
        BinaryOp::GtEq => column.greater_than_or_equal(value),
        _ => unreachable!(),
    }
    .unwrap()
}

#[test]
fn typed_null_scalars_follow_pandas() {
    for with_null in [false, true] {
        for column in columns(with_null) {
            let dtype = column.data().data_type().clone();
            if !typed_dtypes().contains(&dtype) {
                continue;
            }
            for op in OPS {
                let got = by_method_typed(&column, op, typed_null(&dtype));
                assert_eq!(mask(&got), expected(&column, op), "{dtype:?} {op:?}");
                assert_eq!(got.name(), "x");
                assert_eq!(got.data().null_count(), usize::from(with_null));
                let via_options = column
                    .compare_with(op, typed_null(&dtype), CompareOptions::new())
                    .unwrap();
                assert_eq!(got, via_options, "{dtype:?} {op:?}");
                // The same as the untyped null scalar.
                assert_eq!(got, by_method(&column, op, ScalarValue::Null));
            }
        }
    }
}

#[test]
fn typed_null_scalar_arrow_opt_in_is_null_everywhere() {
    let arrow = CompareOptions::new().null_scalar_is_null(true);
    for with_null in [false, true] {
        for column in columns(with_null) {
            let dtype = column.data().data_type().clone();
            if !typed_dtypes().contains(&dtype) {
                continue;
            }
            for op in OPS {
                let got = column.compare_with(op, typed_null(&dtype), arrow).unwrap();
                assert_eq!(got.len(), 4);
                assert_eq!(got.data().null_count(), 4, "{dtype:?} {op:?}");
                assert_eq!(got.name(), "x");
            }
        }
    }
}

#[test]
fn typed_null_scalar_of_another_dtype_is_still_a_null_scalar() {
    use arrow::datatypes::DataType;
    let column = columns(true).remove(1);
    for op in OPS {
        let got = by_method_typed(&column, op, typed_null(&DataType::Utf8));
        assert_eq!(mask(&got), expected(&column, op), "{op:?}");
    }
    let arrow = CompareOptions::new().null_scalar_is_null(true);
    let got = column
        .compare_with(BinaryOp::Eq, typed_null(&DataType::Utf8), arrow)
        .unwrap();
    assert_eq!(got.data().null_count(), 4);
}

#[test]
fn typed_null_float_scalar_and_nan_column() {
    let s = series(Arc::new(Float64Array::from(vec![
        Some(1.0),
        Some(f64::NAN),
        None,
    ])));
    let null = || typed_null(&arrow::datatypes::DataType::Float64);
    assert_eq!(
        mask(&by_method_typed(&s, BinaryOp::Eq, null())),
        [Some(false), Some(false), None]
    );
    assert_eq!(
        mask(&by_method_typed(&s, BinaryOp::NotEq, null())),
        [Some(true), Some(true), None]
    );
}

#[test]
fn typed_null_scalar_filters_like_pandas() {
    let v = series(Arc::new(StringArray::from(vec![
        Some("a"),
        None,
        Some("c"),
    ])));
    let dtype = arrow::datatypes::DataType::Utf8;
    let eq = by_method_typed(&v, BinaryOp::Eq, typed_null(&dtype));
    assert_eq!(mask(&eq), [Some(false), None, Some(false)]);
    let ne = by_method_typed(&v, BinaryOp::NotEq, typed_null(&dtype));
    assert_eq!(mask(&ne), [Some(true), None, Some(true)]);
}

#[test]
fn null_columns_compared_with_columns_stay_null() {
    // Only a scalar operand is a null scalar: a one-row column of nulls is
    // an ordinary column.
    let left = series(Arc::new(Int32Array::from(vec![Some(1)])));
    let right = series(Arc::new(Int32Array::from(vec![None::<i32>])));
    let got = left.equal(right.data().clone()).unwrap();
    assert_eq!(mask(&got), [None]);
}

// Columns whose nulls are not (only) in the array's own null buffer:
// a dictionary with a null among its values, run-end encoded, `Null`-typed,
// and the wider string and decimal types.
fn encoded_columns() -> Vec<Series> {
    use arrow::array::{
        Decimal128Array, DictionaryArray, LargeStringArray, NullArray, RunArray, StringArray,
    };
    use arrow::datatypes::Int32Type;
    let values = StringArray::from(vec![Some("a"), None, Some("c")]);
    let keys = Int32Array::from(vec![0, 1, 2, 1, 0]);
    let dictionary = DictionaryArray::<Int32Type>::try_new(keys, Arc::new(values)).unwrap();
    let ends = Int32Array::from(vec![2, 3, 5]);
    let run_values = Int32Array::from(vec![Some(1), None, Some(3)]);
    let runs = RunArray::<Int32Type>::try_new(&ends, &run_values).unwrap();
    vec![
        series(Arc::new(dictionary)),
        series(Arc::new(runs)),
        series(Arc::new(NullArray::new(5))),
        series(Arc::new(LargeStringArray::from(vec![
            Some("a"),
            None,
            Some("c"),
            None,
            Some("e"),
        ]))),
        series(Arc::new(
            Decimal128Array::from(vec![Some(1), None, Some(3), None, Some(5)])
                .with_precision_and_scale(10, 2)
                .unwrap(),
        )),
    ]
}

#[test]
fn encoded_and_null_typed_columns_follow_pandas() {
    let arrow = CompareOptions::new().null_scalar_is_null(true);
    for column in encoded_columns() {
        let nulls = column.data().logical_nulls();
        let is_null = |i: usize| nulls.as_ref().is_some_and(|n| n.is_null(i));
        for op in OPS {
            let want: Vec<Option<bool>> = (0..column.len())
                .map(|i| (!is_null(i)).then_some(op == BinaryOp::NotEq))
                .collect();
            let got = by_method(&column, op, ScalarValue::Null);
            assert_eq!(mask(&got), want, "{:?} {op:?}", column.dtype());
            assert_eq!(got.name(), "x");
            let got = column.compare_with(op, ScalarValue::Null, arrow).unwrap();
            assert_eq!(
                got.data().null_count(),
                column.len(),
                "{:?}",
                column.dtype()
            );
        }
    }
}
