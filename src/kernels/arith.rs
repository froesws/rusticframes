//! Element-wise arithmetic kernels.
//!
//! Each kernel computes every row, valid or not, straight into the output
//! buffer (no per-row builder calls or validity checks), and reports through
//! a flag word whether any row *might* need an error: a zero divisor or an
//! integer overflow. Such rows can be null slots holding arbitrary values
//! (usually the zeros of the Arrow builders, which are zero divisors and make
//! unsigned differences negative), so the caller asks [`has_valid_error`],
//! also vectorized, whether a valid row has one, and only re-checks rows one
//! by one when an error is real.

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
macro_rules! signed_bodies {
    ($t:ty, $add:ident, $sub:ident) => {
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
    };
}
signed_bodies!(i8, add_i8, sub_i8);
signed_bodies!(i16, add_i16, sub_i16);
signed_bodies!(i32, add_i32, sub_i32);
signed_bodies!(i64, add_i64, sub_i64);

// The same for unsigned types, where overflow is the carry out of the top
// bit: for `r = x + y`, the top bit of `(x & y) | ((x | y) & !r)`; for
// `r = x - y`, the borrow, the top bit of `(!x & y) | ((!x | y) & r)`.
macro_rules! unsigned_bodies {
    ($t:ty, $add:ident, $sub:ident) => {
        #[inline(always)]
        fn $add(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut carry: $t = 0;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let r = x.wrapping_add(y);
                carry |= (x & y) | ((x | y) & !r);
                o.write(r);
            }
            if carry > <$t>::MAX / 2 { OVERFLOW } else { 0 }
        }
        #[inline(always)]
        fn $sub(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut borrow: $t = 0;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let r = x.wrapping_sub(y);
                borrow |= (!x & y) | ((!x | y) & r);
                o.write(r);
            }
            if borrow > <$t>::MAX / 2 { OVERFLOW } else { 0 }
        }
    };
}
unsigned_bodies!(u8, add_u8, sub_u8);
unsigned_bodies!(u16, add_u16, sub_u16);
unsigned_bodies!(u32, add_u32, sub_u32);
unsigned_bodies!(u64, add_u64, sub_u64);

// Integer division has no SIMD instruction; this stays scalar but still
// avoids the per-row builder and branches on errors.
macro_rules! division_bodies {
    ($t:ty, $div:ident, $rem:ident) => {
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
                // `MIN % -1` is 0 and fits: no overflow, unlike `MIN / -1`.
                o.write(x.wrapping_rem(if y == 0 { 1 } else { y }));
                flags |= u8::from(y == 0);
            }
            flags
        }
    };
}
division_bodies!(i8, div_i8, rem_i8);
division_bodies!(i16, div_i16, rem_i16);
division_bodies!(i32, div_i32, rem_i32);
division_bodies!(i64, div_i64, rem_i64);
division_bodies!(u8, div_u8, rem_u8);
division_bodies!(u16, div_u16, rem_u16);
division_bodies!(u32, div_u32, rem_u32);
division_bodies!(u64, div_u64, rem_u64);

// Products of up to 32 bits are exact in the type of twice the width; the
// result overflowed iff narrowing it back changes the value. For i32,
// `vpmuldq`/`pmuldq` do this four to eight at a time.
macro_rules! narrow_mul_bodies {
    ($t:ty, $wide:ty, $mul:ident) => {
        #[inline(always)]
        fn $mul(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut lost: $wide = 0;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let wide = <$wide>::from(x) * <$wide>::from(y);
                let r = wide as $t;
                lost |= <$wide>::from(r) ^ wide;
                o.write(r);
            }
            if lost != 0 { OVERFLOW } else { 0 }
        }
    };
}
narrow_mul_bodies!(i8, i16, mul_i8);
narrow_mul_bodies!(i16, i32, mul_i16);
narrow_mul_bodies!(i32, i64, mul_i32);
narrow_mul_bodies!(u8, u16, mul_u8);
narrow_mul_bodies!(u16, u32, mul_u16);
narrow_mul_bodies!(u32, u64, mul_u32);

// No SIMD instruction yields the high half of a 64-bit product, so the
// overflow check stays scalar.
macro_rules! wide_mul_bodies {
    ($t:ty, $mul:ident) => {
        #[inline(always)]
        fn $mul(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
            let mut over = false;
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                let (r, o_) = x.overflowing_mul(y);
                over |= o_;
                o.write(r);
            }
            if over { OVERFLOW } else { 0 }
        }
    };
}
wide_mul_bodies!(i64, mul_i64);
wide_mul_bodies!(u64, mul_u64);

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
        add_f32, add_f64, add_i8, add_i16, add_i32, add_i64, add_u8, add_u16, add_u32, add_u64,
        div_f32, div_f64, div_i8, div_i16, div_i32, div_i64, div_u8, div_u16, div_u32, div_u64,
        mul_f32, mul_f64, mul_i8, mul_i16, mul_i32, mul_i64, mul_u8, mul_u16, mul_u32, mul_u64,
        rem_i8, rem_i16, rem_i32, rem_i64, rem_u8, rem_u16, rem_u32, rem_u64, sub_f32, sub_f64,
        sub_i8, sub_i16, sub_i32, sub_i64, sub_u8, sub_u16, sub_u32, sub_u64,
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
    i8,
    [
        (Add, add_i8),
        (Sub, sub_i8),
        (Mul, mul_i8),
        (Div, div_i8),
        (Rem, rem_i8)
    ]
);
dispatchers!(
    i16,
    [
        (Add, add_i16),
        (Sub, sub_i16),
        (Mul, mul_i16),
        (Div, div_i16),
        (Rem, rem_i16)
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
dispatchers!(
    u8,
    [
        (Add, add_u8),
        (Sub, sub_u8),
        (Mul, mul_u8),
        (Div, div_u8),
        (Rem, rem_u8)
    ]
);
dispatchers!(
    u16,
    [
        (Add, add_u16),
        (Sub, sub_u16),
        (Mul, mul_u16),
        (Div, div_u16),
        (Rem, rem_u16)
    ]
);
dispatchers!(
    u32,
    [
        (Add, add_u32),
        (Sub, sub_u32),
        (Mul, mul_u32),
        (Div, div_u32),
        (Rem, rem_u32)
    ]
);
dispatchers!(
    u64,
    [
        (Add, add_u64),
        (Sub, sub_u64),
        (Mul, mul_u64),
        (Div, div_u64),
        (Rem, rem_u64)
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

/// Whether the non-zero `flags` that [`binary`] returned for `op` come from a
/// row that is valid in `nulls` (all rows when `None`), not only from null
/// rows.
pub(crate) fn has_valid_error<T>(
    level: SimdLevel,
    op: Op,
    a: &PrimitiveArray<T>,
    b: &PrimitiveArray<T>,
    nulls: Option<&NullBuffer>,
    flags: u8,
) -> bool
where
    T: ArrowPrimitiveType,
    T::Native: ArithElem,
{
    let Some(nulls) = nulls.filter(|n| n.null_count() > 0) else {
        return true;
    };
    let (x, y): (&[T::Native], &[T::Native]) = (a.values(), b.values());
    map_blocks(y.len(), |r| {
        let mut words = [0u64; BLOCK_WORDS];
        let valid = block_validity(nulls, r.clone(), &mut words);
        if flags == ZERO_DIVISOR {
            T::Native::valid_zero(level, &y[r], valid)
        } else {
            valid_flags(level, op, &x[r.clone()], &y[r], valid) != 0
        }
    })
    .into_iter()
    .any(|error| error)
}

// The flags of `op` over the valid rows alone: the kernel runs again on
// copies of the operands with a 1 in every null row, as `1 op 1` raises no
// flag for any operation or type.
fn valid_flags<N: ArithElem>(level: SimdLevel, op: Op, x: &[N], y: &[N], valid: &[u64]) -> u8 {
    const WORDS: usize = 16;
    const ROWS: usize = WORDS * 64;
    let Some(kernel) = N::kernel(op) else {
        return 0;
    };
    let (mut xs, mut ys) = ([N::ONE; ROWS], [N::ONE; ROWS]);
    let mut out = [const { MaybeUninit::uninit() }; ROWS];
    let mut flags = 0;
    for ((x, y), valid) in x.chunks(ROWS).zip(y.chunks(ROWS)).zip(valid.chunks(WORDS)) {
        let len = x.len();
        let (xs, ys) = (&mut xs[..len], &mut ys[..len]);
        xs.copy_from_slice(x);
        ys.copy_from_slice(y);
        for (w, &bits) in valid.iter().enumerate() {
            let rows = len - w * 64;
            let mut nulls = !bits & (u64::MAX >> (64 - rows.min(64)));
            while nulls != 0 {
                let row = w * 64 + nulls.trailing_zeros() as usize;
                (xs[row], ys[row]) = (N::ONE, N::ONE);
                nulls &= nulls - 1;
            }
        }
        flags |= kernel(level, xs, ys, &mut out[..len]);
    }
    flags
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
        use arrow::array::{
            Int8Array, Int16Array, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
        };
        check_integer_kernels!(Int8Array, i8);
        check_integer_kernels!(Int16Array, i16);
        check_integer_kernels!(Int32Array, i32);
        check_integer_kernels!(Int64Array, i64);
        check_integer_kernels!(UInt8Array, u8);
        check_integer_kernels!(UInt16Array, u16);
        check_integer_kernels!(UInt32Array, u32);
        check_integer_kernels!(UInt64Array, u64);
    }
}
