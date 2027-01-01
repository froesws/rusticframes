//! Operands of two different dtypes in `Series` comparison, `Series`
//! arithmetic and expressions: which pairs are promoted to a common numeric
//! type, as in pandas, with what result, and which pairs are errors, with
//! which message.

use crate::dtype::{common_numeric_type, with_primitive_type};
use crate::{BinaryOp, CompareOptions, DataFrame, Expr, RusticFramesError, Series, col, lit};
use arrow::array::{Array, ArrayRef, AsArray, Int64Array, PrimitiveArray, Scalar};
use arrow::compute::cast;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Float64Type, TimeUnit};
use std::sync::Arc;

const NUMBERS: [DataType; 10] = [
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::UInt8,
    DataType::UInt16,
    DataType::UInt32,
    DataType::UInt64,
    DataType::Float32,
    DataType::Float64,
];

const COMPARISONS: [(BinaryOp, &str); 6] = [
    (BinaryOp::Eq, "=="),
    (BinaryOp::NotEq, "!="),
    (BinaryOp::Lt, "<"),
    (BinaryOp::LtEq, "<="),
    (BinaryOp::Gt, ">"),
    (BinaryOp::GtEq, ">="),
];

const ARITHMETIC: [(BinaryOp, &str); 5] = [
    (BinaryOp::Add, "+"),
    (BinaryOp::Sub, "-"),
    (BinaryOp::Mul, "*"),
    (BinaryOp::Div, "/"),
    (BinaryOp::Rem, "%"),
];

// Dtypes that are not integers or floats the crate supports.
fn not_numbers() -> Vec<DataType> {
    vec![
        DataType::Utf8,
        DataType::Boolean,
        DataType::Date32,
        DataType::Date64,
        DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Decimal128(10, 2),
        DataType::Float16,
    ]
}

// The values 1, null and 0 as `dtype`.
fn sample(dtype: &DataType) -> ArrayRef {
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(0)]));
    let via = match dtype {
        DataType::Date32 => cast(&ints, &DataType::Int32).unwrap(),
        _ => ints,
    };
    cast(&via, dtype).unwrap()
}

fn series(name: &str, dtype: &DataType) -> Series {
    Series::new(name, sample(dtype))
}

fn binary(op: BinaryOp, left: Expr, right: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn arithmetic(op: BinaryOp, a: &Series, b: &Series) -> Result<Series, RusticFramesError> {
    match op {
        BinaryOp::Add => a.add(b),
        BinaryOp::Sub => a.subtract(b),
        BinaryOp::Mul => a.multiply(b),
        BinaryOp::Div => a.divide(b),
        BinaryOp::Rem => a.modulo(b),
        _ => unreachable!("not arithmetic"),
    }
}

fn err_text<T: std::fmt::Debug>(r: Result<T, RusticFramesError>) -> String {
    format!("{:?}", r.unwrap_err())
}

// Every pair of a number and another dtype, in both orders.
fn mixed_kinds() -> Vec<(DataType, DataType)> {
    let mut out = Vec::new();
    for number in NUMBERS {
        for other in not_numbers() {
            out.push((number.clone(), other.clone()));
            out.push((other, number.clone()));
        }
    }
    out
}

fn frame(l: &DataType, r: &DataType) -> DataFrame {
    DataFrame::new(vec![series("a", l), series("b", r)]).unwrap()
}

#[test]
fn test_comparing_a_number_with_another_kind_is_an_error() {
    for (l, r) in mixed_kinds() {
        let (a, b) = (series("a", &l), series("b", &r));
        let df = frame(&l, &r);
        for (op, symbol) in COMPARISONS {
            // `Series` reports Arrow's error, against a column or a scalar.
            let want = format!(
                "Arrow(InvalidArgumentError(\"Invalid comparison operation: {l} {symbol} {r}\"))"
            );
            let options = CompareOptions::new();
            let column = a.compare_with(op, b.data(), options);
            assert_eq!(err_text(column), want);
            let scalar = a.compare_with(op, Scalar::new(b.data().slice(0, 1)), options);
            assert_eq!(err_text(scalar), want);
            let want = format!("TypeMismatch(\"cannot compare {l} with {r} using {symbol}\")");
            let expr = binary(op, col("a"), col("b")).evaluate(&df);
            assert_eq!(err_text(expr), want);
        }
    }
}

#[test]
fn test_arithmetic_on_a_number_and_another_kind_is_an_error() {
    for (l, r) in mixed_kinds() {
        let (a, b) = (series("a", &l), series("b", &r));
        let df = frame(&l, &r);
        for (op, symbol) in ARITHMETIC {
            let want = err_text::<()>(Err(RusticFramesError::TypeMismatch(format!(
                "{symbol} not supported between {l:?} and {r:?}"
            ))));
            assert_eq!(err_text(arithmetic(op, &a, &b)), want);
            let expr = binary(op, col("a"), col("b")).evaluate(&df);
            assert_eq!(err_text(expr), want);
        }
    }
}

// Arithmetic runs in Int32, Int64, Float32 and Float64 only (`%` in the
// integer ones), so a pair whose common type is another one stays an error
// that names the operands' own dtypes.
#[test]
fn test_arithmetic_without_a_supported_common_type_is_an_error() {
    use DataType::*;
    let narrow = [
        (Int8, Int16),
        (Int8, UInt8),
        (Int16, UInt8),
        (UInt8, UInt16),
        (UInt8, UInt32),
        (UInt8, UInt64),
        (UInt16, UInt32),
        (UInt16, UInt64),
        (UInt32, UInt64),
    ];
    let floats = [
        (Int8, UInt64),
        (Int64, UInt64),
        (Int16, Float32),
        (Int32, Float32),
        (Int64, Float64),
        (UInt64, Float64),
        (Float32, Float64),
    ];
    let check = |l: &DataType, r: &DataType, op, symbol: &str| {
        let want = format!("TypeMismatch(\"{symbol} not supported between {l:?} and {r:?}\")");
        let (a, b) = (series("a", l), series("b", r));
        assert_eq!(err_text(arithmetic(op, &a, &b)), want);
        // `/` of two integers is a true division in expressions.
        if op != BinaryOp::Div {
            let expr = binary(op, col("a"), col("b")).evaluate(&frame(l, r));
            assert_eq!(err_text(expr), want);
        }
    };
    for (l, r) in narrow {
        for (op, symbol) in ARITHMETIC {
            check(&l, &r, op, symbol);
            check(&r, &l, op, symbol);
        }
    }
    for (l, r) in floats {
        check(&l, &r, BinaryOp::Rem, "%");
        check(&r, &l, BinaryOp::Rem, "%");
    }
}

// numpy's `result_type` for `NUMBERS` against `NUMBERS`, which pandas uses.
#[rustfmt::skip]
const COMMON: [[DataType; 10]; 10] = {
    use DataType::{
        Float32 as F32, Float64 as F64, Int8 as I8, Int16 as I16, Int32 as I32, Int64 as I64,
        UInt8 as U8, UInt16 as U16, UInt32 as U32, UInt64 as U64,
    };
    [
        // Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float32 Float64
        [I8,  I16, I32, I64, I16, I32, I64, F64, F32, F64], // Int8
        [I16, I16, I32, I64, I16, I32, I64, F64, F32, F64], // Int16
        [I32, I32, I32, I64, I32, I32, I64, F64, F64, F64], // Int32
        [I64, I64, I64, I64, I64, I64, I64, F64, F64, F64], // Int64
        [I16, I16, I32, I64, U8,  U16, U32, U64, F32, F64], // UInt8
        [I32, I32, I32, I64, U16, U16, U32, U64, F32, F64], // UInt16
        [I64, I64, I64, I64, U32, U32, U32, U64, F64, F64], // UInt32
        [F64, F64, F64, F64, U64, U64, U64, U64, F64, F64], // UInt64
        [F32, F32, F64, F64, F32, F32, F64, F64, F32, F64], // Float32
        [F64, F64, F64, F64, F64, F64, F64, F64, F64, F64], // Float64
    ]
};

// Every pair of numeric dtypes with its common type.
fn pairs() -> Vec<(DataType, DataType, DataType)> {
    let mut out = Vec::new();
    for (l, row) in NUMBERS.iter().zip(&COMMON) {
        for (r, common) in NUMBERS.iter().zip(row) {
            out.push((l.clone(), r.clone(), common.clone()));
        }
    }
    out
}

// The pairs arithmetic runs on, with its type: it has Int32, Int64,
// Float32 and Float64, and `%` only the integer ones.
fn arithmetic_pairs(op: BinaryOp) -> Vec<(DataType, DataType, DataType)> {
    let mut out = pairs();
    out.retain(|(_, _, common)| match common {
        DataType::Int32 | DataType::Int64 => true,
        DataType::Float32 | DataType::Float64 => op != BinaryOp::Rem,
        _ => false,
    });
    out
}

// An exact value of any numeric dtype.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Num {
    Int(i128),
    Float(f64),
}

impl Num {
    fn to_f64(self) -> f64 {
        match self {
            Num::Int(v) => v as f64,
            Num::Float(v) => v,
        }
    }

    fn to_f32(self) -> f32 {
        match self {
            Num::Int(v) => v as f32,
            Num::Float(v) => v as f32,
        }
    }

    // Equal, with the two zeros apart and any NaN equal to any other.
    fn same(self, other: Num) -> bool {
        match (self, other) {
            (Num::Int(a), Num::Int(b)) => a == b,
            (Num::Float(a), Num::Float(b)) => {
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
            }
            _ => false,
        }
    }
}

// `ints` (those `dtype` holds) for an integer dtype, `floats` rounded to
// `dtype` for a float one.
fn numbers(dtype: &DataType, ints: &[i128], floats: &[f64]) -> ArrayRef {
    with_primitive_type!(
        dtype,
        int,
        |T| {
            type N = <T as ArrowPrimitiveType>::Native;
            let fit = ints.iter().filter(|&&v| (v as N) as i128 == v);
            Arc::new(PrimitiveArray::<T>::from_iter_values(fit.map(|&v| v as N))) as ArrayRef
        },
        with_primitive_type!(
            dtype,
            float,
            |T| {
                type N = <T as ArrowPrimitiveType>::Native;
                let values = floats.iter().map(|&v| v as N);
                Arc::new(PrimitiveArray::<T>::from_iter_values(values)) as ArrayRef
            },
            panic!("not a number: {dtype:?}")
        )
    )
}

// The elements of a numeric array.
fn nums(array: &dyn Array) -> Vec<Option<Num>> {
    with_primitive_type!(
        array.data_type(),
        int,
        |T| array
            .as_primitive::<T>()
            .iter()
            .map(|v| v.map(|v| Num::Int(v as i128)))
            .collect(),
        {
            // Exact for a Float32.
            let floats = cast(array, &DataType::Float64).unwrap();
            let floats = floats.as_primitive::<Float64Type>();
            floats.iter().map(|v| v.map(Num::Float)).collect()
        }
    )
}

// Two columns holding every pair of an element of `a` or null with an
// element of `b` or null.
fn crossed(a: &ArrayRef, b: &ArrayRef) -> (Series, Series) {
    use arrow::array::UInt32Array;
    let index = |i: usize, n: usize| (i < n).then_some(i as u32);
    let (n, m) = (a.len(), b.len());
    let left: UInt32Array = (0..=n)
        .flat_map(|i| std::iter::repeat_n(index(i, n), m + 1))
        .collect();
    let right: UInt32Array = (0..=n).flat_map(|_| (0..=m).map(|j| index(j, m))).collect();
    let take = |array: &ArrayRef, indices| arrow::compute::take(array, indices, None).unwrap();
    (
        Series::new("a", take(a, &left)),
        Series::new("b", take(b, &right)),
    )
}

// Limits of every integer dtype, and integers a float rounds.
const EDGE_INTS: [i128; 24] = [
    0,
    1,
    2,
    -1,
    i8::MIN as i128,
    i8::MAX as i128,
    128,
    u8::MAX as i128,
    i16::MIN as i128,
    i16::MAX as i128,
    u16::MAX as i128,
    (1 << 24) - 1,
    1 << 24,
    (1 << 24) + 1,
    i32::MIN as i128,
    i32::MAX as i128,
    u32::MAX as i128,
    1 << 53,
    (1 << 53) + 1,
    i64::MIN as i128,
    i64::MAX as i128 - 1,
    i64::MAX as i128,
    u64::MAX as i128 - 1,
    u64::MAX as i128,
];

const EDGE_FLOATS: [f64; 13] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.1,
    1.5,
    16_777_216.0,
    9_007_199_254_740_992.0,
    9_223_372_036_854_775_808.0,
    18_446_744_073_709_551_616.0,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

fn apply<T: PartialOrd>(op: BinaryOp, a: T, b: T) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::NotEq => a != b,
        BinaryOp::Lt => a < b,
        BinaryOp::LtEq => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::GtEq => a >= b,
        _ => unreachable!("not a comparison"),
    }
}

// What pandas gives: two integers compare by exact value, whatever their
// dtypes, and a float with anything in the common type.
fn compared(op: BinaryOp, a: Num, b: Num, common: &DataType) -> bool {
    match (a, b) {
        (Num::Int(a), Num::Int(b)) => apply(op, a, b),
        _ if common == &DataType::Float32 => apply(op, a.to_f32(), b.to_f32()),
        _ => apply(op, a.to_f64(), b.to_f64()),
    }
}

fn mask(s: &Series) -> Vec<Option<bool>> {
    s.data().as_boolean().iter().collect()
}

// What `a op b` gives in the type `common`.
fn computed(op: BinaryOp, a: Num, b: Num, common: &DataType) -> Num {
    macro_rules! float {
        ($a:expr, $b:expr) => {
            match op {
                BinaryOp::Add => $a + $b,
                BinaryOp::Sub => $a - $b,
                BinaryOp::Mul => $a * $b,
                BinaryOp::Div => $a / $b,
                _ => unreachable!("not float arithmetic"),
            }
        };
    }
    match (a, b) {
        (Num::Int(a), Num::Int(b)) if common == &DataType::Int32 || common == &DataType::Int64 => {
            Num::Int(match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                // Truncated, the remainder with the dividend's sign.
                BinaryOp::Div => a / b,
                BinaryOp::Rem => a % b,
                _ => unreachable!("not arithmetic"),
            })
        }
        _ if common == &DataType::Float32 => Num::Float(float!(a.to_f32(), b.to_f32()) as f64),
        _ => Num::Float(float!(a.to_f64(), b.to_f64())),
    }
}

// `got` is `op` of `a` and `b` in `common`, null where either is null.
#[track_caller]
fn assert_computed(got: &Series, op: BinaryOp, a: &Series, b: &Series, common: &DataType) {
    let what = format!("{:?} {op:?} {:?}", a.dtype(), b.dtype());
    assert_eq!(got.dtype(), common, "{what}");
    let (a, b) = (nums(a.data()), nums(b.data()));
    assert_eq!(got.len(), a.len());
    for (i, got) in nums(got.data()).into_iter().enumerate() {
        let want = a[i].zip(b[i]).map(|(a, b)| computed(op, a, b, common));
        let same = match (got, want) {
            (Some(got), Some(want)) => got.same(want),
            (got, want) => got.is_none() && want.is_none(),
        };
        assert!(
            same,
            "{what}, {:?} and {:?}: {got:?}, not {want:?}",
            a[i], b[i]
        );
    }
}

// Small operands without a zero, so that no integer operation fails.
fn small(dtype: &DataType) -> ArrayRef {
    numbers(dtype, &[1, 2, 3, 7, 100, -1, -9], &[1.0, 0.1, -2.5, 1e6])
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_common_numeric_type_is_numpys() {
    for (l, r, common) in pairs() {
        assert_eq!(common_numeric_type(&l, &r), Some(common), "{l:?} {r:?}");
    }
    for (l, r) in mixed_kinds() {
        assert_eq!(common_numeric_type(&l, &r), None, "{l:?} {r:?}");
    }
    let (s, d) = (DataType::Utf8, DataType::Date32);
    assert_eq!(common_numeric_type(&s, &s), None);
    assert_eq!(common_numeric_type(&d, &d), None);
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_columns_of_any_two_numeric_types_compare() {
    for (l, r, common) in pairs() {
        let (a, b) = crossed(
            &numbers(&l, &EDGE_INTS, &EDGE_FLOATS),
            &numbers(&r, &EDGE_INTS, &EDGE_FLOATS),
        );
        let df = DataFrame::new(vec![a.clone(), b.clone()]).unwrap();
        let (x, y) = (nums(a.data()), nums(b.data()));
        for (op, symbol) in COMPARISONS {
            let want: Vec<Option<bool>> = x
                .iter()
                .zip(&y)
                .map(|(x, y)| x.zip(*y).map(|(x, y)| compared(op, x, y, &common)))
                .collect();
            let got = a.compare_with(op, b.data(), CompareOptions::new()).unwrap();
            assert_eq!(mask(&got), want, "{l:?} {symbol} {r:?}");
            assert_eq!(got.name(), "a");
            let got = binary(op, col("a"), col("b")).evaluate(&df).unwrap();
            assert_eq!(mask(&got), want, "expression {l:?} {symbol} {r:?}");
            assert_eq!(got.name(), format!("a {symbol} b"));
        }
    }
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_a_column_compares_with_a_scalar_of_any_numeric_type() {
    for (l, r, common) in pairs() {
        let scalars = numbers(&r, &EDGE_INTS, &EDGE_FLOATS);
        // The column has a null.
        let (a, _) = crossed(&numbers(&l, &EDGE_INTS, &EDGE_FLOATS), &scalars.slice(0, 0));
        assert_eq!(a.data().null_count(), 1);
        for (j, y) in nums(&scalars).into_iter().enumerate() {
            let y = y.unwrap();
            for (op, symbol) in COMPARISONS {
                let want: Vec<Option<bool>> = nums(a.data())
                    .into_iter()
                    .map(|x| x.map(|x| compared(op, x, y, &common)))
                    .collect();
                let scalar = Scalar::new(scalars.slice(j, 1));
                let got = a.compare_with(op, scalar, CompareOptions::new()).unwrap();
                assert_eq!(mask(&got), want, "{l:?} {symbol} {r:?} {y:?}");
            }
        }
    }
}

// pandas compares a signed integer with a UInt64 exactly, although their
// common type is Float64: above 2^53 that would take neighbours for equal.
#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_signed_against_uint64_compares_exactly_above_2_pow_53() {
    const P: i64 = 1 << 53;
    let signed = Series::from("i", vec![P + 1, P, P + 1, -1, i64::MAX, i64::MIN]);
    let unsigned = Series::from(
        "u",
        vec![P as u64, P as u64 + 1, P as u64 + 1, u64::MAX, 1 << 63, 0],
    );
    // signed op unsigned, then unsigned op signed.
    let want: [(BinaryOp, [bool; 6], [bool; 6]); 6] = [
        (
            BinaryOp::Eq,
            [false, false, true, false, false, false],
            [false, false, true, false, false, false],
        ),
        (
            BinaryOp::NotEq,
            [true, true, false, true, true, true],
            [true, true, false, true, true, true],
        ),
        (
            BinaryOp::Lt,
            [false, true, false, true, true, true],
            [true, false, false, false, false, false],
        ),
        (
            BinaryOp::LtEq,
            [false, true, true, true, true, true],
            [true, false, true, false, false, false],
        ),
        (
            BinaryOp::Gt,
            [true, false, false, false, false, false],
            [false, true, false, true, true, true],
        ),
        (
            BinaryOp::GtEq,
            [true, false, true, false, false, false],
            [false, true, true, true, true, true],
        ),
    ];
    let df = DataFrame::new(vec![signed.clone(), unsigned.clone()]).unwrap();
    for (op, iu, ui) in want {
        let (iu, ui) = (iu.map(Some).to_vec(), ui.map(Some).to_vec());
        let options = CompareOptions::new();
        let got = signed.compare_with(op, unsigned.data(), options).unwrap();
        assert_eq!(mask(&got), iu, "{op:?}");
        let got = unsigned.compare_with(op, signed.data(), options).unwrap();
        assert_eq!(mask(&got), ui, "{op:?}");
        let got = binary(op, col("i"), col("u")).evaluate(&df).unwrap();
        assert_eq!(mask(&got), iu, "{op:?}");
        let got = binary(op, col("u"), col("i")).evaluate(&df).unwrap();
        assert_eq!(mask(&got), ui, "{op:?}");
    }
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_series_arithmetic_runs_in_the_common_type() {
    for (op, symbol) in ARITHMETIC {
        for (l, r, common) in arithmetic_pairs(op) {
            let (a, b) = crossed(&small(&l), &small(&r));
            let got = arithmetic(op, &a, &b).unwrap();
            assert_computed(&got, op, &a, &b, &common);
            assert_eq!(got.name(), format!("a {symbol} b"));
        }
    }
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_expression_arithmetic_runs_in_the_common_type() {
    for (op, symbol) in ARITHMETIC {
        let pairs = match op {
            // True division: integers of any widths meet in Float64.
            BinaryOp::Div => pairs()
                .into_iter()
                .map(|(l, r, common)| match common {
                    DataType::Float32 => (l, r, common),
                    _ => (l, r, DataType::Float64),
                })
                .collect(),
            _ => arithmetic_pairs(op),
        };
        for (l, r, common) in pairs {
            let (a, b) = crossed(&small(&l), &small(&r));
            let df = DataFrame::new(vec![a.clone(), b.clone()]).unwrap();
            let got = binary(op, col("a"), col("b")).evaluate(&df).unwrap();
            assert_computed(&got, op, &a, &b, &common);
            assert_eq!(got.name(), format!("a {symbol} b"));
        }
    }
}

// The common type of a signed integer and a UInt64 is Float64, as in
// pandas, so arithmetic on them rounds above 2^53.
#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_int64_with_uint64_arithmetic_loses_precision_like_pandas() {
    let i = Series::from("i", vec![(1i64 << 53) + 1, i64::MAX, -1]);
    let u = Series::from("u", vec![0u64, 0, u64::MAX]);
    let want = [
        9_007_199_254_740_992.0,
        9_223_372_036_854_775_808.0,
        18_446_744_073_709_551_616.0,
    ];
    assert_eq!(
        i.add(&u).unwrap().data(),
        Series::from("", want.to_vec()).data()
    );
    let df = DataFrame::new(vec![i, u]).unwrap();
    let sum = (col("u") + col("i")).evaluate(&df).unwrap();
    assert_eq!(sum.data(), Series::from("", want.to_vec()).data());
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_overflow_and_zero_divisors_in_the_common_type() {
    let i32s = Series::from("i32", vec![Some(0i32), None, Some(i32::MAX)]);
    let i64s = Series::from("i64", vec![Some(5i64), Some(0), Some(1)]);
    let f64s = Series::from("f64", vec![Some(0.0), None, Some(2.0)]);
    let big = Series::from("big", vec![0, 0, i64::MAX]);
    // i32::MAX + 1 fits the Int64 the sum runs in.
    let sum = i32s.add(&i64s).unwrap();
    assert_eq!(
        sum,
        Series::from("i32 + i64", vec![Some(5i64), None, Some(1 << 31)])
    );
    assert_eq!(
        err_text(big.add(&i32s)),
        "ArithmeticOverflow(\"9223372036854775807 + 2147483647 overflows Int64 at index 2\")"
    );
    // A zero divisor is an error in `Series`, except in a null row.
    assert_eq!(err_text(i64s.divide(&i32s)), "DivisionByZero");
    assert_eq!(err_text(i64s.modulo(&i32s)), "DivisionByZero");
    assert_eq!(err_text(i64s.divide(&f64s)), "DivisionByZero");
    assert!(i32s.divide(&i64s).is_ok());
    // `/` of expressions gives inf and NaN.
    let df = DataFrame::new(vec![i32s, i64s, f64s]).unwrap();
    let ratio = (col("i64") / col("f64")).evaluate(&df).unwrap();
    let want = vec![Some(f64::INFINITY), None, Some(0.5)];
    assert_eq!(ratio, Series::from("i64 / f64", want));
    let ratio = (col("i32") / col("f64")).evaluate(&df).unwrap();
    assert_eq!(ratio.value_at(0).unwrap(), "NaN");
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_promoted_results_nest_and_meet_literals() {
    let df = DataFrame::new(vec![
        Series::from("i8", vec![1i8, 2]),
        Series::from("i32", vec![10i32, 20]),
        Series::from("i64", vec![100i64, 200]),
        Series::from("f32", vec![0.5f32, 0.25]),
    ])
    .unwrap();
    let data = |e: Expr| e.evaluate(&df).unwrap().data().clone();
    // A literal takes the type of what it meets, here the promoted one.
    let sum = data((col("i32") + col("i64")) * lit(2));
    assert_eq!(&sum, Series::from("", vec![220i64, 440]).data());
    let product = data((col("i8") + col("i32")) * col("f32"));
    assert_eq!(&product, Series::from("", vec![5.5f64, 5.5]).data());
    let product = data(col("i8") * col("f32") + lit(0.1));
    assert_eq!(&product, Series::from("", vec![0.6f32, 0.6]).data());
    let between = data(col("i32").between(col("i8"), col("f32") * col("i64")));
    assert_eq!(&between, Series::from("", vec![true, true]).data());
}

#[test]
#[ignore = "M5: numeric promotion not implemented yet"]
fn test_promotion_of_empty_and_unequal_columns() {
    let empty = |dtype: &DataType| series("x", dtype).slice(0, 0).unwrap();
    let (i, f) = (empty(&DataType::Int32), empty(&DataType::Float64));
    assert_eq!(i.add(&f).unwrap().dtype(), &DataType::Float64);
    assert_eq!(i.equal(f.data()).unwrap().len(), 0);
    let (a, b) = (
        Series::from("a", vec![1i32, 2]),
        Series::from("b", vec![1i64, 2, 3]),
    );
    assert_eq!(err_text(a.add(&b)), "MismatchedColumnLengths");
    let two_lengths = a.equal(Series::from("a", vec![1i32, 2, 3]).data());
    assert_eq!(err_text(a.equal(b.data())), err_text(two_lengths));
}
