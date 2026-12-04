//! Element-wise arithmetic kernels.
//!
//! Each kernel computes every row, valid or not, straight into the output
//! buffer (no per-row builder calls or validity checks), and reports through
//! a flag word whether any row *might* need an error: a zero divisor or an
//! integer overflow. Such rows can be null slots holding arbitrary values, so
//! the caller first filters zero divisors that sit in null rows (Arrow stores
//! zeros there) with a vectorized check, and only re-checks rows one by one
//! when an error is real.

use super::{BLOCK_WORDS, SimdLevel, block_validity, map_blocks, multiversion};
use arrow::array::{Array, ArrowNativeTypeOp, PrimitiveArray};
use arrow::buffer::{NullBuffer, ScalarBuffer};
use arrow::datatypes::ArrowPrimitiveType;
use std::mem::MaybeUninit;

/// Flag bit: some divisor was zero.
pub(crate) const ZERO_DIVISOR: u8 = 1;
/// Flag bit: some integer result overflowed.
pub(crate) const OVERFLOW: u8 = 2;

/// Binary operations the kernels implement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

impl Op {
    /// The operator as written in result names and error messages.
    pub(crate) fn symbol(self) -> &'static str {
        match self {
            Op::Add => "+",
            Op::Sub => "-",
            Op::Mul => "*",
            Op::Div => "/",
            Op::Rem => "%",
        }
    }

    /// Whether a zero divisor is an error (`/` and `%`).
    pub(crate) fn divides(self) -> bool {
        matches!(self, Op::Div | Op::Rem)
    }
}

type Kernel<N> = fn(SimdLevel, &[N], &[N], &mut [MaybeUninit<N>]) -> u8;

// ------------------------------------------------------------- floats --

macro_rules! float_bodies {
    ($t:ty, $add:ident, $sub:ident, $mul:ident, $div:ident) => {
        #[inline(always)]
        fn $add(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                o.write(x + y);
            }
            0
        }
        #[inline(always)]
        fn $sub(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                o.write(x - y);
            }
            0
        }
        #[inline(always)]
        fn $mul(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                o.write(x * y);
            }
            0
        }
        #[inline(always)]
        fn $div(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut zero = false;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                zero |= y == 0.0;
                o.write(x / y);
            }
            if zero { ZERO_DIVISOR } else { 0 }
        }
    };
}
float_bodies!(f64, add_f64, sub_f64, mul_f64, div_f64);
float_bodies!(f32, add_f32, sub_f32, mul_f32, div_f32);

// ----------------------------------------------------------- integers --

// Overflow tests without branches: for `r = x + y` (wrapping), overflow
// happened iff x and y share a sign that r does not, i.e. the sign bit of
// `(x ^ r) & (y ^ r)`; for `r = x - y`, the sign bit of `(x ^ y) & (x ^ r)`.
// OR-ing those words over the whole slice keeps the loop vectorizable.
macro_rules! int_bodies {
    ($t:ty, $add:ident, $sub:ident, $div:ident, $rem:ident) => {
        #[inline(always)]
        fn $add(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut sign: $t = 0;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let r = x.wrapping_add(y);
                sign |= (x ^ r) & (y ^ r);
                o.write(r);
            }
            if sign < 0 { OVERFLOW } else { 0 }
        }
        #[inline(always)]
        fn $sub(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut sign: $t = 0;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let r = x.wrapping_sub(y);
                sign |= (x ^ y) & (x ^ r);
                o.write(r);
            }
            if sign < 0 { OVERFLOW } else { 0 }
        }
        // Integer division has no SIMD instruction; this stays scalar but
        // still avoids the per-row builder and branches on errors.
        #[inline(always)]
        fn $div(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut flags = 0u8;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let (r, over) = x.overflowing_div(if y == 0 { 1 } else { y });
                flags |= u8::from(y == 0) | (u8::from(over) << 1);
                o.write(r);
            }
            flags
        }
        #[inline(always)]
        fn $rem(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut flags = 0u8;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let (r, over) = x.overflowing_rem(if y == 0 { 1 } else { y });
                flags |= u8::from(y == 0) | (u8::from(over) << 1);
                o.write(r);
            }
            flags
        }
    };
}
int_bodies!(i32, add_i32, sub_i32, div_i32, rem_i32);
int_bodies!(i64, add_i64, sub_i64, div_i64, rem_i64);

// i32 products are exact in i64; the result overflowed iff narrowing it
// back changes the value. `vpmuldq`/`pmuldq` do this four to eight at a time.
#[inline(always)]
fn mul_i32(a: &[i32], b: &[i32], out: &mut [MaybeUninit<i32>]) -> u8 {
    let mut lost: i64 = 0;
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        let wide = i64::from(x) * i64::from(y);
        let r = wide as i32;
        lost |= i64::from(r) ^ wide;
        o.write(r);
    }
    if lost != 0 { OVERFLOW } else { 0 }
}

// No SIMD instruction yields the high half of a 64-bit product, so the
// overflow check stays scalar.
#[inline(always)]
fn mul_i64(a: &[i64], b: &[i64], out: &mut [MaybeUninit<i64>]) -> u8 {
    let mut over = false;
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        let (r, o_) = x.overflowing_mul(y);
        over |= o_;
        o.write(r);
    }
    if over { OVERFLOW } else { 0 }
}

// Whether some valid row holds a zero. Builds a 64-bit "is zero" mask per
// validity word with constant shifts, which vectorizes to compares + movmsk.
#[inline(always)]
fn valid_zero<T: ArrowNativeTypeOp>(y: &[T], valid: &[u64]) -> bool {
    let (chunks, rest) = y.as_chunks::<64>();
    let mut hits = 0u64;
    for (chunk, &bits) in chunks.iter().zip(valid) {
        let mut zeros = 0u64;
        for (r, &v) in chunk.iter().enumerate() {
            zeros |= u64::from(v.is_zero()) << r;
        }
        hits |= zeros & bits;
    }
    let bits = valid.get(y.len() / 64).copied().unwrap_or(0);
    for (r, &v) in rest.iter().enumerate() {
        hits |= (u64::from(v.is_zero()) << r) & bits;
    }
    hits != 0
}

/// Native types with arithmetic kernels.
pub(crate) trait ArithElem: ArrowNativeTypeOp + Send + Sync {
    /// The kernel for `op`, or `None` when the type does not support it
    /// (remainder of floats).
    fn kernel(op: Op) -> Option<Kernel<Self>>;
    /// Whether a row marked valid in `valid` has a zero value.
    fn valid_zero(level: SimdLevel, y: &[Self], valid: &[u64]) -> bool;
}

macro_rules! dispatchers {
    ($t:ty, [$(($op:ident, $body:ident)),*]) => {
        impl ArithElem for $t {
            fn kernel(op: Op) -> Option<Kernel<$t>> {
                $(
                    multiversion!(fn $body(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 = self::bodies::$body;);
                )*
                match op {
                    $(Op::$op => Some($body),)*
                    #[allow(unreachable_patterns)]
                    _ => None,
                }
            }
            fn valid_zero(level: SimdLevel, y: &[$t], valid: &[u64]) -> bool {
                multiversion!(fn k(y: &[$t], valid: &[u64]) -> bool = valid_zero::<$t>;);
                k(level, y, valid)
            }
        }
    };
}

// Re-export the bodies under one path for the dispatcher macro.
mod bodies {
    pub(super) use super::{
        add_f32, add_f64, add_i32, add_i64, div_f32, div_f64, div_i32, div_i64, mul_f32, mul_f64,
        mul_i32, mul_i64, rem_i32, rem_i64, sub_f32, sub_f64, sub_i32, sub_i64,
    };
}

dispatchers!(
    f64,
    [
        (Add, add_f64),
        (Sub, sub_f64),
        (Mul, mul_f64),
        (Div, div_f64)
    ]
);
dispatchers!(
    f32,
    [
        (Add, add_f32),
        (Sub, sub_f32),
        (Mul, mul_f32),
        (Div, div_f32)
    ]
);
dispatchers!(
    i32,
    [
        (Add, add_i32),
        (Sub, sub_i32),
        (Mul, mul_i32),
        (Div, div_i32),
        (Rem, rem_i32)
    ]
);
dispatchers!(
    i64,
    [
        (Add, add_i64),
        (Sub, sub_i64),
        (Mul, mul_i64),
        (Div, div_i64),
        (Rem, rem_i64)
    ]
);

/// Applies `op` to every row of `a` and `b` (same length) and returns the
/// result with the union of both null masks, plus the flag bits.
pub(crate) fn binary<T>(
    level: SimdLevel,
    op: Op,
    a: &PrimitiveArray<T>,
    b: &PrimitiveArray<T>,
) -> Option<(PrimitiveArray<T>, u8)>
where
    T: ArrowPrimitiveType,
    T::Native: ArithElem,
{
    let kernel = T::Native::kernel(op)?;
    let (x, y) = (a.values().as_ref(), b.values().as_ref());
    assert_eq!(
        x.len(),
        y.len(),
        "binary kernel inputs must have equal length"
    );
    // The output is left uninitialized: zeroing it first would cost a full
    // extra pass over memory, and every element is written below.
    let mut out: Vec<T::Native> = Vec::with_capacity(x.len());
    let flags = run_blocks(&mut out.spare_capacity_mut()[..x.len()], x, y, |o, x, y| {
        kernel(level, x, y, o)
    });
    // SAFETY: `run_blocks` hands every index of the first `x.len()` spare
    // slots to exactly one kernel call, and each kernel writes every element
    // of its output chunk (the chunks of `out`, `x` and `y` have equal
    // lengths).
    unsafe { out.set_len(x.len()) };
    let nulls = NullBuffer::union(a.nulls(), b.nulls());
    Some((PrimitiveArray::new(ScalarBuffer::from(out), nulls), flags))
}

/// Whether a row that is valid in `nulls` (all rows when `None`) has a zero
/// in `b`. Used to discard zero-divisor flags raised by null rows.
pub(crate) fn has_valid_zero<T>(
    level: SimdLevel,
    b: &PrimitiveArray<T>,
    nulls: Option<&NullBuffer>,
) -> bool
where
    T: ArrowPrimitiveType,
    T::Native: ArithElem,
{
    let Some(nulls) = nulls.filter(|n| n.null_count() > 0) else {
        return true;
    };
    let values: &[T::Native] = b.values();
    map_blocks(values.len(), |r| {
        let mut words = [0u64; BLOCK_WORDS];
        let valid = block_validity(nulls, r.clone(), &mut words);
        T::Native::valid_zero(level, &values[r], valid)
    })
    .into_iter()
    .any(|z| z)
}

// Runs `f` over matching chunks of `out`, `x` and `y` and ORs the flags it
// returns. With the `rayon` feature, long inputs are split into `BLOCK`-sized
// chunks processed in parallel; element-wise results do not depend on the
// split.
fn run_blocks<N: Send + Sync>(
    out: &mut [MaybeUninit<N>],
    x: &[N],
    y: &[N],
    f: impl Fn(&mut [MaybeUninit<N>], &[N], &[N]) -> u8 + Sync + Send,
) -> u8 {
    #[cfg(feature = "rayon")]
    {
        if out.len() >= crate::utils::PAR_MIN_LEN {
            use rayon::prelude::*;
            const BLOCK: usize = super::BLOCK;
            return out
                .par_chunks_mut(BLOCK)
                .zip(x.par_chunks(BLOCK))
                .zip(y.par_chunks(BLOCK))
                .map(|((o, x), y)| f(o, x, y))
                .reduce(|| 0, |p, q| p | q);
        }
    }
    f(out, x, y)
}

#[cfg(test)]
mod tests {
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
}
