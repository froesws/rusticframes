use super::*;
use arrow::array::{Float64Array, Int32Array, Int64Array};

#[test]
fn test_levels_agree_and_flags() {
    let a: Int64Array = (0..5000).map(|i| Some(i64::from(i) * 1_000_003)).collect();
    let b: Int64Array = (0..5000)
        .map(|i| (i % 9 != 0).then_some(7 - i64::from(i)))
        .collect();
    for op in [Op::Add, Op::Sub, Op::Mul] {
        let (base, f0) = binary(SimdLevel::Sse2, op, &a, &b).unwrap();
        assert_eq!(f0, 0);
        for level in SimdLevel::available() {
            let (r, f) = binary(level, op, &a, &b).unwrap();
            assert_eq!(r, base, "{level} {op:?}");
            assert_eq!(f, 0);
        }
    }
    let (_, f) = binary(SimdLevel::Sse2, Op::Div, &a, &b).unwrap();
    assert_ne!(f & ZERO_DIVISOR, 0, "zero divisor at row 7 (value 0)");
}

#[test]
fn test_overflow_flags() {
    let level = SimdLevel::Avx512.supported();
    let big = Int32Array::from(vec![i32::MAX; 40]);
    let one = Int32Array::from(vec![1; 40]);
    assert_eq!(binary(level, Op::Add, &big, &one).unwrap().1, OVERFLOW);
    assert_eq!(binary(level, Op::Sub, &one, &big).unwrap().1, 0);
    assert_eq!(binary(level, Op::Mul, &big, &big).unwrap().1, OVERFLOW);
    let min = Int64Array::from(vec![i64::MIN; 3]);
    let neg = Int64Array::from(vec![-1i64; 3]);
    assert_eq!(binary(level, Op::Div, &min, &neg).unwrap().1, OVERFLOW);
    assert_eq!(binary(level, Op::Mul, &min, &neg).unwrap().1, OVERFLOW);
}

#[test]
fn test_float_rem_unsupported_and_div_zero_flag() {
    let a = Float64Array::from(vec![1.0, 2.0]);
    let z = Float64Array::from(vec![1.0, 0.0]);
    assert!(binary(SimdLevel::Sse2, Op::Rem, &a, &z).is_none());
    assert_eq!(
        binary(SimdLevel::Sse2, Op::Div, &a, &z).unwrap().1,
        ZERO_DIVISOR
    );
}

// Every pair of `values`, each operation at each level: the wrapped
// result of every row (1 for the zero divisors, whose result is not
// used), and a flag iff one alone is an error, at any row of a vector.
macro_rules! check_integer_kernels {
    ($array:ty, $t:ty) => {{
        let (min, max) = (<$t>::MIN, <$t>::MAX);
        let values = [min, min + 1, 0, 1, 2, 7, 100, max / 2, max - 1, max];
        let ops = [Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Rem];
        for (i, op) in ops.into_iter().enumerate() {
            let (mut xs, mut ys, mut want) = (vec![], vec![], vec![]);
            for x in values {
                for y in values {
                    let d = if y == 0 { 1 } else { y };
                    let (r, over) = [
                        x.overflowing_add(y),
                        x.overflowing_sub(y),
                        x.overflowing_mul(y),
                        x.overflowing_div(d),
                        (x.wrapping_rem(d), false),
                    ][i];
                    let zero = op.divides() && y == 0;
                    let flags = u8::from(zero) * ZERO_DIVISOR + u8::from(over) * OVERFLOW;
                    for level in SimdLevel::available() {
                        let row = xs.len() % 70;
                        let (mut a, mut b) = (vec![1; 70], vec![1; 70]);
                        (a[row], b[row]) = (x, y);
                        let (a, b) = (<$array>::from(a), <$array>::from(b));
                        let got = binary(level, op, &a, &b).unwrap();
                        assert_eq!(got.1, flags, "{level} {op:?} {x} {y}");
                        assert_eq!(got.0.value(row), r, "{level} {op:?} {x} {y}");
                    }
                    xs.push(x);
                    ys.push(y);
                    want.push(r);
                }
            }
            let (a, b) = (<$array>::from(xs), <$array>::from(ys));
            for level in SimdLevel::available() {
                let got = binary(level, op, &a, &b).unwrap().0;
                assert_eq!(got.values(), &want[..], "{level} {op:?}");
            }
        }
    }};
}

#[test]
fn test_every_integer_kernel_wraps_and_flags_at_every_level() {
    use arrow::array::{Int8Array, Int16Array, UInt8Array, UInt16Array, UInt32Array, UInt64Array};
    check_integer_kernels!(Int8Array, i8);
    check_integer_kernels!(Int16Array, i16);
    check_integer_kernels!(Int32Array, i32);
    check_integer_kernels!(Int64Array, i64);
    check_integer_kernels!(UInt8Array, u8);
    check_integer_kernels!(UInt16Array, u16);
    check_integer_kernels!(UInt32Array, u32);
    check_integer_kernels!(UInt64Array, u64);
}
