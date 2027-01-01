//! Comparisons of long, sliced and nullable columns against a row-by-row
//! reference: every comparable primitive dtype, all six operators, column
//! against scalar and against column. Long columns (above the parallel
//! threshold, not a multiple of 64) and slices at different offsets on each
//! side exercise block boundaries; floats hold `±0.0`, `±NaN` and `±inf`.
//!
//! The reference follows pandas: IEEE comparisons for floats (`-0.0 == 0.0`,
//! NaN is false except for `!=`), and a null on either side gives null.

use crate::Series;
use crate::test_util::Lcg;
use arrow::array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array, RunArray,
    Scalar,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, TimeUnit};
use std::sync::Arc;

const LONG: usize = 70_001;

#[derive(Debug, Clone, Copy)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

const OPS: [Op; 6] = [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge];

impl Op {
    fn apply<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Op::Eq => a == b,
            Op::Ne => a != b,
            Op::Lt => a < b,
            Op::Le => a <= b,
            Op::Gt => a > b,
            Op::Ge => a >= b,
        }
    }

    fn run(self, s: &Series, rhs: impl crate::IntoDatum) -> Series {
        match self {
            Op::Eq => s.equal(rhs),
            Op::Ne => s.not_equal(rhs),
            Op::Lt => s.less_than(rhs),
            Op::Le => s.less_than_or_equal(rhs),
            Op::Gt => s.greater_than(rhs),
            Op::Ge => s.greater_than_or_equal(rhs),
        }
        .unwrap()
    }

    // `run` with Arrow's rule for a null scalar: a scalar taken from a
    // column may be null, and then every row is null.
    fn run_arrow(self, s: &Series, rhs: impl crate::IntoDatum) -> Series {
        let op = match self {
            Op::Eq => crate::BinaryOp::Eq,
            Op::Ne => crate::BinaryOp::NotEq,
            Op::Lt => crate::BinaryOp::Lt,
            Op::Le => crate::BinaryOp::LtEq,
            Op::Gt => crate::BinaryOp::Gt,
            Op::Ge => crate::BinaryOp::GtEq,
        };
        let arrow = crate::CompareOptions::new().null_scalar_is_null(true);
        s.compare_with(op, rhs, arrow).unwrap()
    }
}

// Source values, compared in `i64` or `f64` by the reference and cast to
// the dtype under test (exactly: every value fits).
#[derive(Clone)]
enum Values {
    Int(Vec<Option<i64>>),
    Float(Vec<Option<f64>>),
}

impl Values {
    fn len(&self) -> usize {
        match self {
            Values::Int(v) => v.len(),
            Values::Float(v) => v.len(),
        }
    }

    fn slice(&self, offset: usize, len: usize) -> Values {
        match self {
            Values::Int(v) => Values::Int(v[offset..offset + len].to_vec()),
            Values::Float(v) => Values::Float(v[offset..offset + len].to_vec()),
        }
    }

    fn array(&self, dtype: &DataType) -> ArrayRef {
        let source: ArrayRef = match self {
            Values::Int(v) => Arc::new(Int64Array::from(v.clone())),
            Values::Float(v) => Arc::new(Float64Array::from(v.clone())),
        };
        let out = match dtype {
            // Int64 -> Date32/Time32 is not a direct cast in Arrow.
            DataType::Date32 | DataType::Time32(_) => {
                cast(&cast(&source, &DataType::Int32).unwrap(), dtype).unwrap()
            }
            _ => cast(&source, dtype).unwrap(),
        };
        assert_eq!(
            out.null_count(),
            source.null_count(),
            "lossless cast to {dtype}"
        );
        out
    }

    // `self[i] op other[j]`, or `None` when either is null.
    fn compare(&self, i: usize, op: Op, other: &Values, j: usize) -> Option<bool> {
        match (self, other) {
            (Values::Int(a), Values::Int(b)) => Some(op.apply(a[i]?, b[j]?)),
            (Values::Float(a), Values::Float(b)) => Some(op.apply(a[i]?, b[j]?)),
            _ => unreachable!("both sides come from one generator"),
        }
    }
}

const FLOATS: [f64; 10] = [
    0.0,
    -0.0,
    f64::NAN,
    -f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    1.5,
    -1.5,
    2.0,
    -2.0,
];

// `len` values for `dtype`, a null at every `null_every`-th row (offset by
// `seed`) when `null_every > 0`. Few distinct values, so `==` holds often.
fn values(dtype: &DataType, len: usize, seed: u64, null_every: u64) -> Values {
    let mut rng = Lcg(seed);
    let mut valid = move || null_every == 0 || rng.below(null_every) != 0;
    let mut rng = Lcg(seed ^ 0x9e37_79b9);
    match dtype {
        DataType::Float32 | DataType::Float64 => Values::Float(
            (0..len)
                .map(|_| {
                    let v = FLOATS[rng.below(FLOATS.len() as u64) as usize];
                    valid().then_some(v)
                })
                .collect(),
        ),
        _ => {
            let (lo, hi) = int_range(dtype);
            Values::Int(
                (0..len)
                    .map(|_| {
                        let v = match rng.below(9) {
                            0 => lo,
                            1 => hi,
                            r => (r as i64 - 5).clamp(lo, hi),
                        };
                        valid().then_some(v)
                    })
                    .collect(),
            )
        }
    }
}

// The extreme values used for `dtype`.
fn int_range(dtype: &DataType) -> (i64, i64) {
    match dtype {
        DataType::Int8 => (i8::MIN.into(), i8::MAX.into()),
        DataType::UInt32 => (0, u32::MAX.into()),
        DataType::Int32 | DataType::Date32 => (i32::MIN.into(), i32::MAX.into()),
        DataType::Time32(_) => (0, 86_399),
        DataType::Time64(_) => (0, 86_399_000_000),
        _ => (i64::MIN, i64::MAX),
    }
}

fn dtypes() -> Vec<DataType> {
    vec![
        DataType::Int8,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt32,
        DataType::Float32,
        DataType::Float64,
        DataType::Date32,
        DataType::Date64,
        DataType::Time32(TimeUnit::Second),
        DataType::Time32(TimeUnit::Millisecond),
        DataType::Time64(TimeUnit::Microsecond),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Timestamp(TimeUnit::Second, None),
        DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Timestamp(TimeUnit::Microsecond, None),
        DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
        DataType::Duration(TimeUnit::Second),
        DataType::Duration(TimeUnit::Millisecond),
        DataType::Duration(TimeUnit::Microsecond),
        DataType::Duration(TimeUnit::Nanosecond),
    ]
}

#[track_caller]
fn check(got: &Series, want: &[Option<bool>], what: &str) {
    let got = got
        .data()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("a boolean mask");
    assert_eq!(got.len(), want.len(), "length: {what}");
    let any_null = want.iter().any(Option::is_none);
    assert_eq!(
        got.nulls().is_some(),
        any_null,
        "null buffer present: {what}"
    );
    for (i, w) in want.iter().enumerate() {
        let g = got.is_valid(i).then(|| got.value(i));
        assert_eq!(g, *w, "row {i}: {what}");
    }
}

// Every operator, `left` against the column `right` and against scalars
// taken from it (and a null scalar).
fn check_all(dtype: &DataType, left: &Values, right: &Values, tag: &str) {
    let (l, r) = (left.array(dtype), right.array(dtype));
    let s = Series::new("x", l);
    let n = left.len();
    for op in OPS {
        let want: Vec<Option<bool>> = (0..n).map(|i| left.compare(i, op, right, i)).collect();
        check(
            &op.run(&s, r.clone()),
            &want,
            &format!("{dtype} {op:?} column {tag}"),
        );
        for j in [0, n / 2, n - 1] {
            let want: Vec<Option<bool>> = (0..n).map(|i| left.compare(i, op, right, j)).collect();
            let scalar = Scalar::new(r.slice(j, 1));
            check(
                &op.run_arrow(&s, scalar),
                &want,
                &format!("{dtype} {op:?} scalar #{j} {tag}"),
            );
        }
    }
}

#[test]
fn test_comparisons_match_a_row_by_row_reference() {
    for dtype in dtypes() {
        for len in [1, 63, 64, 65, 1000] {
            for (ln, rn) in [(0, 0), (5, 0), (0, 3), (4, 6)] {
                let (a, b) = (values(&dtype, len, 1, ln), values(&dtype, len, 2, rn));
                check_all(&dtype, &a, &b, &format!("len {len}, nulls {ln}/{rn}"));
            }
        }
    }
}

#[test]
fn test_long_and_sliced_comparisons_match_a_row_by_row_reference() {
    for dtype in dtypes() {
        let (a, b) = (
            values(&dtype, LONG + 20, 3, 0),
            values(&dtype, LONG + 20, 4, 7),
        );
        check_all(&dtype, &a.slice(0, LONG), &b.slice(0, LONG), "long");
        // Slices at different offsets on each side, read through the
        // arrays' own offsets.
        let (l, r) = (
            a.array(&dtype).slice(3, LONG),
            b.array(&dtype).slice(17, LONG),
        );
        let (la, rb) = (a.slice(3, LONG), b.slice(17, LONG));
        let s = Series::new("x", l);
        for op in OPS {
            let want: Vec<Option<bool>> = (0..LONG).map(|i| la.compare(i, op, &rb, i)).collect();
            check(
                &op.run(&s, r.clone()),
                &want,
                &format!("{dtype} {op:?} sliced column"),
            );
            let want: Vec<Option<bool>> = (0..LONG).map(|i| la.compare(i, op, &rb, 5)).collect();
            let scalar = Scalar::new(r.slice(5, 1));
            check(
                &op.run_arrow(&s, scalar),
                &want,
                &format!("{dtype} {op:?} sliced scalar"),
            );
        }
    }
}

#[test]
fn test_special_float_scalars_and_null_scalars() {
    for dtype in [DataType::Float32, DataType::Float64] {
        let left = values(&dtype, LONG, 5, 9);
        let s = Series::new("x", left.array(&dtype));
        for special in [f64::NAN, -0.0, 0.0, f64::INFINITY] {
            let scalar = Values::Float(vec![Some(special)]);
            let r = scalar.array(&dtype);
            for op in OPS {
                let want: Vec<Option<bool>> =
                    (0..LONG).map(|i| left.compare(i, op, &scalar, 0)).collect();
                check(
                    &op.run(&s, Scalar::new(r.clone())),
                    &want,
                    &format!("{dtype} {op:?} {special}"),
                );
            }
        }
    }
    for dtype in dtypes() {
        let left = values(&dtype, 200, 6, 0);
        let s = Series::new("x", left.array(&dtype));
        let null = arrow::array::new_null_array(&dtype, 1);
        for op in OPS {
            let mask = op.run_arrow(&s, Scalar::new(null.clone()));
            check(&mask, &[None; 200], &format!("{dtype} {op:?} null"));
        }
    }
}

#[test]
fn test_mismatched_operands_keep_their_errors() {
    let s = Series::from("x", vec![1i32, 2, 3]);
    let text: ArrayRef = Arc::new(arrow::array::StringArray::from(vec!["1", "2", "3"]));
    let err = s.less_than(text).unwrap_err().to_string();
    assert_eq!(
        err,
        "arrow error: Invalid argument error: Invalid comparison operation: Int32 < Utf8"
    );
    let shorter: ArrayRef = Arc::new(arrow::array::Int32Array::from(vec![1, 2]));
    let err = s.equal(shorter).unwrap_err().to_string();
    assert_eq!(
        err,
        "arrow error: Invalid argument error: Cannot compare arrays of different lengths, got 3 vs 2"
    );
}

// `values` (taken from `FLOATS`) as a dictionary array of `dtype` values.
fn dictionary(dtype: &DataType, values: &Values) -> ArrayRef {
    let Values::Float(v) = values else {
        unreachable!("float values only")
    };
    let keys: Int32Array = v
        .iter()
        .map(|x| {
            x.map(|x| {
                FLOATS
                    .iter()
                    .position(|f| f.to_bits() == x.to_bits())
                    .unwrap() as i32
            })
        })
        .collect();
    let distinct = Values::Float(FLOATS.iter().copied().map(Some).collect());
    Arc::new(DictionaryArray::new(keys, distinct.array(dtype)))
}

// `values` as a run-end encoded array of `dtype` values, one run per row.
fn run_end_encoded(dtype: &DataType, values: &Values) -> ArrayRef {
    let ends: Int32Array = (1..=values.len() as i32).map(Some).collect();
    let array = RunArray::try_new(&ends, values.array(dtype).as_ref()).unwrap();
    Arc::new(array)
}

#[test]
fn test_encoded_float_comparisons_follow_pandas() {
    for dtype in [DataType::Float32, DataType::Float64] {
        let n = 1000;
        let (left, right) = (values(&dtype, n, 7, 5), values(&dtype, n, 8, 6));
        let plain = [left.array(&dtype), right.array(&dtype)];
        let dict = [dictionary(&dtype, &left), dictionary(&dtype, &right)];
        let runs = [
            run_end_encoded(&dtype, &left),
            run_end_encoded(&dtype, &right),
        ];
        // 0 = plain, 1 = dictionary, 2 = run-end encoded, per side.
        for (l, r) in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (2, 2), (1, 2)] {
            let pick = |kind: usize, side: usize| [&plain, &dict, &runs][kind][side].clone();
            let s = Series::new("x", pick(l, 0));
            let r_array = pick(r, 1);
            for op in OPS {
                let want: Vec<Option<bool>> =
                    (0..n).map(|i| left.compare(i, op, &right, i)).collect();
                check(
                    &op.run(&s, r_array.clone()),
                    &want,
                    &format!("{dtype} {op:?} column, encodings {l}/{r}"),
                );
                // Scalars: 0.0, -0.0, NaN, -NaN and a null.
                let nulls_and_specials = (0..n).filter(|&j| {
                    matches!(&right, Values::Float(v) if v[j].is_none_or(|x| x == 0.0 || x.is_nan()))
                });
                for j in nulls_and_specials.take(12) {
                    let want: Vec<Option<bool>> =
                        (0..n).map(|i| left.compare(i, op, &right, j)).collect();
                    check(
                        &op.run_arrow(&s, Scalar::new(r_array.slice(j, 1))),
                        &want,
                        &format!("{dtype} {op:?} scalar #{j}, encodings {l}/{r}"),
                    );
                }
            }
        }
    }
}
