//! Comparison kernels: a column against a scalar or against another column,
//! with the results packed straight into a bitmap (bit `i` of word `i / 64`
//! is row `i`).
//!
//! Floats use IEEE comparisons, which is what pandas does: `-0.0 == 0.0`,
//! and every comparison with NaN is false except `!=`. Only `==`, `<` and
//! `>` are compiled for integers (`!=`, `>=` and `<=` are their complements,
//! applied to whole words); floats also need `<=` and `>=`, since with NaN
//! only `!=` is a complement (of `==`). Column pairs need neither `>` nor
//! `>=`: they swap the operands of `<` and `<=`.
//!
//! Each body has two forms (see [`multiversion!`](super::multiversion)): 64
//! constant shifts per word, which AVX2 and AVX-512 turn into compares plus
//! `vmovmsk`/mask registers, and 8 bits per byte, 8 bytes per word, which is
//! 2-3x faster than the shifts with 128-bit vectors (SSE2, SSE4.2).

use super::{SimdLevel, multiversion};

/// A comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

// All ones: XORed into every word, it gives the complement.
const NOT: u64 = u64::MAX;

// The 64 results `f(0..64)` as one word.
#[inline(always)]
fn word<const WIDE: bool>(f: impl Fn(usize) -> bool) -> u64 {
    let mut w = 0u64;
    if WIDE {
        for i in 0..64 {
            w |= u64::from(f(i)) << i;
        }
    } else {
        for j in 0..8 {
            let mut byte = 0u8;
            for i in 0..8 {
                byte |= u8::from(f(8 * j + i)) << i;
            }
            w |= u64::from(byte) << (8 * j);
        }
    }
    w
}

// The results `f(0..len)` (`len` < 64) as one word, the bits past `len`
// zero.
#[inline(always)]
fn last_word(len: usize, f: impl Fn(usize) -> bool) -> u64 {
    (0..len).fold(0u64, |w, i| w | (u64::from(f(i)) << i))
}

// Packs `f(a[i])` into `out`, XORing `neg` (0 or `NOT`) into every word;
// the bits past `a.len()` stay zero.
#[inline(always)]
fn pack_scalar<const WIDE: bool, T: Copy>(
    a: &[T],
    f: impl Fn(T) -> bool,
    neg: u64,
    out: &mut [u64],
) {
    let (chunks, rest) = a.as_chunks::<64>();
    for (c, o) in chunks.iter().zip(out.iter_mut()) {
        *o = word::<WIDE>(|i| f(c[i])) ^ neg;
    }
    if !rest.is_empty() {
        let tail = u64::MAX >> (64 - rest.len());
        out[chunks.len()] = (last_word(rest.len(), |i| f(rest[i])) ^ neg) & tail;
    }
}

// As `pack_scalar`, for `f(a[i], b[i])`.
#[inline(always)]
fn pack_pair<const WIDE: bool, T: Copy>(
    a: &[T],
    b: &[T],
    f: impl Fn(T, T) -> bool,
    neg: u64,
    out: &mut [u64],
) {
    let (ca, ra) = a.as_chunks::<64>();
    let (cb, rb) = b.as_chunks::<64>();
    for ((x, y), o) in ca.iter().zip(cb).zip(out.iter_mut()) {
        *o = word::<WIDE>(|i| f(x[i], y[i])) ^ neg;
    }
    if !ra.is_empty() {
        let tail = u64::MAX >> (64 - ra.len());
        out[ca.len()] = (last_word(ra.len(), |i| f(ra[i], rb[i])) ^ neg) & tail;
    }
}

// One kernel body per operator, generic over the packing form: `$m::s::op`
// against a scalar, `$m::p::op` for column pairs.
macro_rules! bodies {
    ($m:ident, $t:ty, scalar [$($s:ident: $sop:tt),*], pair [$($p:ident: $pop:tt),*]) => {
        mod $m {
            pub(super) mod s {
                $(
                    #[inline(always)]
                    pub(in crate::kernels::cmp) fn $s<const W: bool>(a: &[$t], v: $t, neg: u64, out: &mut [u64]) {
                        crate::kernels::cmp::pack_scalar::<W, _>(a, |x| x $sop v, neg, out)
                    }
                )*
            }
            pub(super) mod p {
                $(
                    #[inline(always)]
                    pub(in crate::kernels::cmp) fn $p<const W: bool>(a: &[$t], b: &[$t], neg: u64, out: &mut [u64]) {
                        crate::kernels::cmp::pack_pair::<W, _>(a, b, |x, y| x $pop y, neg, out)
                    }
                )*
            }
        }
    };
}
bodies!(b_i32, i32, scalar [eq: ==, lt: <, gt: >], pair [eq: ==, lt: <]);
bodies!(b_i64, i64, scalar [eq: ==, lt: <, gt: >], pair [eq: ==, lt: <]);
bodies!(b_f32, f32, scalar [eq: ==, lt: <, gt: >, le: <=, ge: >=], pair [eq: ==, lt: <, le: <=]);
bodies!(b_f64, f64, scalar [eq: ==, lt: <, gt: >, le: <=, ge: >=], pair [eq: ==, lt: <, le: <=]);

/// Native types with comparison kernels.
pub(crate) trait CmpElem: Copy + Send + Sync {
    /// `a[i] op v` for every row, packed into `out` (`a.len()` bits).
    fn scalar(level: SimdLevel, op: CmpOp, a: &[Self], v: Self, out: &mut [u64]);
    /// `a[i] op b[i]` for every row, packed into `out`.
    fn pair(level: SimdLevel, op: CmpOp, a: &[Self], b: &[Self], out: &mut [u64]);
}

macro_rules! int_elem {
    ($t:ty, $m:ident) => {
        impl CmpElem for $t {
            fn scalar(level: SimdLevel, op: CmpOp, a: &[$t], v: $t, out: &mut [u64]) {
                multiversion!(fn eq(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::eq::<false>, $m::s::eq::<true>;);
                multiversion!(fn lt(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::lt::<false>, $m::s::lt::<true>;);
                multiversion!(fn gt(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::gt::<false>, $m::s::gt::<true>;);
                match op {
                    CmpOp::Eq => eq(level, a, v, 0, out),
                    CmpOp::Ne => eq(level, a, v, NOT, out),
                    CmpOp::Lt => lt(level, a, v, 0, out),
                    CmpOp::Ge => lt(level, a, v, NOT, out),
                    CmpOp::Gt => gt(level, a, v, 0, out),
                    CmpOp::Le => gt(level, a, v, NOT, out),
                }
            }
            fn pair(level: SimdLevel, op: CmpOp, a: &[$t], b: &[$t], out: &mut [u64]) {
                multiversion!(fn eq(a: &[$t], b: &[$t], neg: u64, out: &mut [u64]) = $m::p::eq::<false>, $m::p::eq::<true>;);
                multiversion!(fn lt(a: &[$t], b: &[$t], neg: u64, out: &mut [u64]) = $m::p::lt::<false>, $m::p::lt::<true>;);
                match op {
                    CmpOp::Eq => eq(level, a, b, 0, out),
                    CmpOp::Ne => eq(level, a, b, NOT, out),
                    CmpOp::Lt => lt(level, a, b, 0, out),
                    CmpOp::Ge => lt(level, a, b, NOT, out),
                    CmpOp::Gt => lt(level, b, a, 0, out),
                    CmpOp::Le => lt(level, b, a, NOT, out),
                }
            }
        }
    };
}
int_elem!(i32, b_i32);
int_elem!(i64, b_i64);

macro_rules! float_elem {
    ($t:ty, $m:ident) => {
        impl CmpElem for $t {
            fn scalar(level: SimdLevel, op: CmpOp, a: &[$t], v: $t, out: &mut [u64]) {
                multiversion!(fn eq(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::eq::<false>, $m::s::eq::<true>;);
                multiversion!(fn lt(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::lt::<false>, $m::s::lt::<true>;);
                multiversion!(fn gt(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::gt::<false>, $m::s::gt::<true>;);
                multiversion!(fn le(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::le::<false>, $m::s::le::<true>;);
                multiversion!(fn ge(a: &[$t], v: $t, neg: u64, out: &mut [u64]) = $m::s::ge::<false>, $m::s::ge::<true>;);
                match op {
                    CmpOp::Eq => eq(level, a, v, 0, out),
                    CmpOp::Ne => eq(level, a, v, NOT, out),
                    CmpOp::Lt => lt(level, a, v, 0, out),
                    CmpOp::Le => le(level, a, v, 0, out),
                    CmpOp::Gt => gt(level, a, v, 0, out),
                    CmpOp::Ge => ge(level, a, v, 0, out),
                }
            }
            fn pair(level: SimdLevel, op: CmpOp, a: &[$t], b: &[$t], out: &mut [u64]) {
                multiversion!(fn eq(a: &[$t], b: &[$t], neg: u64, out: &mut [u64]) = $m::p::eq::<false>, $m::p::eq::<true>;);
                multiversion!(fn lt(a: &[$t], b: &[$t], neg: u64, out: &mut [u64]) = $m::p::lt::<false>, $m::p::lt::<true>;);
                multiversion!(fn le(a: &[$t], b: &[$t], neg: u64, out: &mut [u64]) = $m::p::le::<false>, $m::p::le::<true>;);
                match op {
                    CmpOp::Eq => eq(level, a, b, 0, out),
                    CmpOp::Ne => eq(level, a, b, NOT, out),
                    CmpOp::Lt => lt(level, a, b, 0, out),
                    CmpOp::Le => le(level, a, b, 0, out),
                    CmpOp::Gt => lt(level, b, a, 0, out),
                    CmpOp::Ge => le(level, b, a, 0, out),
                }
            }
        }
    };
}
float_elem!(f32, b_f32);
float_elem!(f64, b_f64);

// Runs `f` over `BLOCK`-row ranges and the matching `BLOCK_WORDS`-word
// chunks of `out`, in parallel with the `rayon` feature for long inputs.
// Every bit depends on its row only, so the split never changes the result.
fn run_blocks(len: usize, out: &mut [u64], f: impl Fn(std::ops::Range<usize>, &mut [u64]) + Sync) {
    #[cfg(feature = "rayon")]
    {
        if len >= crate::utils::PAR_MIN_LEN {
            use super::{BLOCK, BLOCK_WORDS};
            use rayon::prelude::*;
            out.par_chunks_mut(BLOCK_WORDS)
                .enumerate()
                .for_each(|(b, o)| f(b * BLOCK..((b + 1) * BLOCK).min(len), o));
            return;
        }
    }
    f(0..len, out)
}

/// `a[i] op v` for every row, as `a.len()` packed bits.
pub(crate) fn scalar<T: CmpElem>(level: SimdLevel, op: CmpOp, a: &[T], v: T) -> Vec<u64> {
    let mut out = vec![0u64; a.len().div_ceil(64)];
    run_blocks(a.len(), &mut out, |r, o| T::scalar(level, op, &a[r], v, o));
    out
}

/// `a[i] op b[i]` for every row (equal lengths), as packed bits.
pub(crate) fn pair<T: CmpElem>(level: SimdLevel, op: CmpOp, a: &[T], b: &[T]) -> Vec<u64> {
    assert_eq!(
        a.len(),
        b.len(),
        "pair kernel inputs must have equal length"
    );
    let mut out = vec![0u64; a.len().div_ceil(64)];
    run_blocks(a.len(), &mut out, |r, o| {
        T::pair(level, op, &a[r.clone()], &b[r], o)
    });
    out
}
