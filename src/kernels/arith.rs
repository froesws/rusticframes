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

// The loops below, one trait per group of operations that a macro writes.
// Each method applies its operation to every row, writes every element of
// `out` and returns the flag bits; `#[inline(always)]` in every impl lets
// `multiversion!` compile it for each SIMD level.

trait AddSub: Sized {
    fn add(a: &[Self], b: &[Self], out: &mut [MaybeUninit<Self>]) -> u8;
    fn sub(a: &[Self], b: &[Self], out: &mut [MaybeUninit<Self>]) -> u8;
}

trait Mul: Sized {
    fn mul(a: &[Self], b: &[Self], out: &mut [MaybeUninit<Self>]) -> u8;
}

trait Div: Sized {
    fn div(a: &[Self], b: &[Self], out: &mut [MaybeUninit<Self>]) -> u8;
}

trait Rem: Sized {
    fn rem(a: &[Self], b: &[Self], out: &mut [MaybeUninit<Self>]) -> u8;
}

// ------------------------------------------------------------- floats --

macro_rules! float_bodies {
    ($t:ty) => {
        impl AddSub for $t {
            #[inline(always)]
            fn add(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    o.write(x + y);
                }
                0
            }
            #[inline(always)]
            fn sub(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    o.write(x - y);
                }
                0
            }
        }
        impl Mul for $t {
            #[inline(always)]
            fn mul(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    o.write(x * y);
                }
                0
            }
        }
        impl Div for $t {
            #[inline(always)]
            fn div(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut zero = false;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    zero |= y == 0.0;
                    o.write(x / y);
                }
                if zero { ZERO_DIVISOR } else { 0 }
            }
        }
    };
}
float_bodies!(f64);
float_bodies!(f32);

// ----------------------------------------------------------- integers --

// Overflow tests without branches: for `r = x + y` (wrapping), overflow
// happened iff x and y share a sign that r does not, i.e. the sign bit of
// `(x ^ r) & (y ^ r)`; for `r = x - y`, the sign bit of `(x ^ y) & (x ^ r)`.
// OR-ing those words over the whole slice keeps the loop vectorizable.
macro_rules! signed_bodies {
    ($t:ty) => {
        impl AddSub for $t {
            #[inline(always)]
            fn add(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut sign: $t = 0;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let r = x.wrapping_add(y);
                    sign |= (x ^ r) & (y ^ r);
                    o.write(r);
                }
                if sign < 0 { OVERFLOW } else { 0 }
            }
            #[inline(always)]
            fn sub(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut sign: $t = 0;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let r = x.wrapping_sub(y);
                    sign |= (x ^ y) & (x ^ r);
                    o.write(r);
                }
                if sign < 0 { OVERFLOW } else { 0 }
            }
        }
    };
}
signed_bodies!(i8);
signed_bodies!(i16);
signed_bodies!(i32);
signed_bodies!(i64);

// The same for unsigned types, where overflow is the carry out of the top
// bit: for `r = x + y`, the top bit of `(x & y) | ((x | y) & !r)`; for
// `r = x - y`, the borrow, the top bit of `(!x & y) | ((!x | y) & r)`.
macro_rules! unsigned_bodies {
    ($t:ty) => {
        impl AddSub for $t {
            #[inline(always)]
            fn add(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut carry: $t = 0;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let r = x.wrapping_add(y);
                    carry |= (x & y) | ((x | y) & !r);
                    o.write(r);
                }
                if carry > <$t>::MAX / 2 { OVERFLOW } else { 0 }
            }
            #[inline(always)]
            fn sub(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut borrow: $t = 0;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let r = x.wrapping_sub(y);
                    borrow |= (!x & y) | ((!x | y) & r);
                    o.write(r);
                }
                if borrow > <$t>::MAX / 2 { OVERFLOW } else { 0 }
            }
        }
    };
}
unsigned_bodies!(u8);
unsigned_bodies!(u16);
unsigned_bodies!(u32);
unsigned_bodies!(u64);

// Integer division has no SIMD instruction; this stays scalar but still
// avoids the per-row builder and branches on errors.
macro_rules! division_bodies {
    ($t:ty) => {
        impl Div for $t {
            #[inline(always)]
            fn div(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut flags = 0u8;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let (r, over) = x.overflowing_div(if y == 0 { 1 } else { y });
                    flags |= u8::from(y == 0) | (u8::from(over) << 1);
                    o.write(r);
                }
                flags
            }
        }
        impl Rem for $t {
            #[inline(always)]
            fn rem(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut flags = 0u8;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    // `MIN % -1` is 0 and fits: no overflow, unlike `MIN / -1`.
                    o.write(x.wrapping_rem(if y == 0 { 1 } else { y }));
                    flags |= u8::from(y == 0);
                }
                flags
            }
        }
    };
}
division_bodies!(i8);
division_bodies!(i16);
division_bodies!(i32);
division_bodies!(i64);
division_bodies!(u8);
division_bodies!(u16);
division_bodies!(u32);
division_bodies!(u64);

// Products of up to 32 bits are exact in the type of twice the width; the
// result overflowed iff narrowing it back changes the value. For i32,
// `vpmuldq`/`pmuldq` do this four to eight at a time.
macro_rules! narrow_mul_bodies {
    ($t:ty, $wide:ty) => {
        impl Mul for $t {
            #[inline(always)]
            fn mul(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut lost: $wide = 0;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let wide = <$wide>::from(x) * <$wide>::from(y);
                    let r = wide as $t;
                    lost |= <$wide>::from(r) ^ wide;
                    o.write(r);
                }
                if lost != 0 { OVERFLOW } else { 0 }
            }
        }
    };
}
narrow_mul_bodies!(i8, i16);
narrow_mul_bodies!(i16, i32);
narrow_mul_bodies!(i32, i64);
narrow_mul_bodies!(u8, u16);
narrow_mul_bodies!(u16, u32);
narrow_mul_bodies!(u32, u64);

// No SIMD instruction yields the high half of a 64-bit product, so the
// overflow check stays scalar.
macro_rules! wide_mul_bodies {
    ($t:ty) => {
        impl Mul for $t {
            #[inline(always)]
            fn mul(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 {
                let mut over = false;
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let (r, o_) = x.overflowing_mul(y);
                    over |= o_;
                    o.write(r);
                }
                if over { OVERFLOW } else { 0 }
            }
        }
    };
}
wide_mul_bodies!(i64);
wide_mul_bodies!(u64);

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

// Implements `ArithElem` for types that share a list of operations, each
// with the trait method that is its loop, or `None` if there is none.
macro_rules! dispatchers {
    ($($t:ty),*; $ops:tt) => {
        $(dispatchers!(@impl $t, $ops);)*
    };
    (@impl $t:ty, {$($op:ident => $body:path),* $(; $missing:ident => None)?}) => {
        impl ArithElem for $t {
            fn kernel(op: Op) -> Option<Kernel<$t>> {
                match op {
                    $(Op::$op => {
                        multiversion!(fn kernel(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) -> u8 = $body;);
                        Some(kernel)
                    })*
                    $(Op::$missing => None,)?
                }
            }
            fn valid_zero(level: SimdLevel, y: &[$t], valid: &[u64]) -> bool {
                multiversion!(fn k(y: &[$t], valid: &[u64]) -> bool = valid_zero::<$t>;);
                k(level, y, valid)
            }
        }
    };
}

dispatchers!(f64, f32; {
    Add => AddSub::add,
    Sub => AddSub::sub,
    Mul => Mul::mul,
    Div => Div::div;
    Rem => None
});
dispatchers!(i8, i16, i32, i64, u8, u16, u32, u64; {
    Add => AddSub::add,
    Sub => AddSub::sub,
    Mul => Mul::mul,
    Div => Div::div,
    Rem => Rem::rem
});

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
mod tests;
