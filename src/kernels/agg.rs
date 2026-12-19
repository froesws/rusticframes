//! Reduction kernels: sum, min/max and sum of squared deviations.
//!
//! Each kernel exists in a dense form (no nulls) and a masked form that takes
//! the block's validity words. Row `i` of a block always feeds accumulator
//! `i % LANES`, in row order, in both forms, so a column with no nulls gives
//! exactly the same result through either one.

use super::{BLOCK_WORDS, LANES, SimdLevel, block_validity, map_blocks, multiversion};
use arrow::array::{Array, PrimitiveArray};
use arrow::datatypes::ArrowPrimitiveType;
use std::ops::Range;

/// Element types the reduction kernels work on.
pub(crate) trait Elem: Copy + PartialOrd + Send + Sync + 'static {
    /// Identity of `max` (smallest value).
    const LOW: Self;
    /// Identity of `min` (largest value).
    const HIGH: Self;
    /// Whether this is a float type (which can hold NaN).
    const IS_FLOAT: bool;
    fn to_f64(self) -> f64;
    fn is_nan(self) -> bool;
}

macro_rules! impl_elem {
    ($t:ty, $low:expr, $high:expr, float) => {
        impl Elem for $t {
            const LOW: Self = $low;
            const HIGH: Self = $high;
            const IS_FLOAT: bool = true;
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
        }
    };
    ($t:ty, $low:expr, $high:expr, int) => {
        impl Elem for $t {
            const LOW: Self = $low;
            const HIGH: Self = $high;
            const IS_FLOAT: bool = false;
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                false
            }
        }
    };
}
impl_elem!(f64, f64::NEG_INFINITY, f64::INFINITY, float);
impl_elem!(f32, f32::NEG_INFINITY, f32::INFINITY, float);
impl_elem!(i32, i32::MIN, i32::MAX, int);
impl_elem!(i64, i64::MIN, i64::MAX, int);
impl_elem!(i8, i8::MIN, i8::MAX, int);
impl_elem!(i16, i16::MIN, i16::MAX, int);
impl_elem!(u8, u8::MIN, u8::MAX, int);
impl_elem!(u16, u16::MIN, u16::MAX, int);
impl_elem!(u32, u32::MIN, u32::MAX, int);
impl_elem!(u64, u64::MIN, u64::MAX, int);

// Adds the lanes with a fixed pairwise tree (independent of vector width).
#[inline(always)]
fn reduce_f64(mut acc: [f64; LANES]) -> f64 {
    let mut width = LANES;
    while width > 1 {
        width /= 2;
        for j in 0..width {
            acc[j] += acc[j + width];
        }
    }
    acc[0]
}

// Calls `step(lane, value)` for every value, lane = row % LANES, rows in
// order. Iterating fixed-size arrays (no computed indices, so no bounds
// checks) is what lets the compiler turn the inner loop into vector code.
#[inline(always)]
fn for_each_lane<T: Copy>(v: &[T], mut step: impl FnMut(usize, T)) {
    let (chunks, rest) = v.as_chunks::<LANES>();
    for chunk in chunks {
        for (j, &x) in chunk.iter().enumerate() {
            step(j, x);
        }
    }
    for (j, &x) in rest.iter().enumerate() {
        step(j, x);
    }
}

// Like `for_each_lane`, also passing whether the row is valid. Rows are
// taken 64 at a time so each validity word is loaded once and tested
// against constant bit masks.
#[inline(always)]
fn for_each_lane_masked<T: Copy>(v: &[T], valid: &[u64], mut step: impl FnMut(usize, T, bool)) {
    let (chunks, rest) = v.as_chunks::<64>();
    for (chunk, &bits) in chunks.iter().zip(valid) {
        for k in 0..64 / LANES {
            for j in 0..LANES {
                let r = k * LANES + j;
                step(j, chunk[r], bits & (1u64 << r) != 0);
            }
        }
    }
    let bits = valid.get(v.len() / 64).copied().unwrap_or(0);
    for (r, &x) in rest.iter().enumerate() {
        step(r % LANES, x, bits & (1u64 << r) != 0);
    }
}

// ----------------------------------------------------------------- sums --

#[inline(always)]
fn float_sum<T: Elem>(v: &[T]) -> f64 {
    let mut acc = [0.0f64; LANES];
    for_each_lane(v, |j, x| acc[j] += x.to_f64());
    reduce_f64(acc)
}

// Invalid rows add `0.0`, which leaves every accumulator unchanged (they
// start at `+0.0` and can never become `-0.0`).
#[inline(always)]
fn float_sum_masked<T: Elem>(v: &[T], valid: &[u64]) -> f64 {
    let mut acc = [0.0f64; LANES];
    for_each_lane_masked(v, valid, |j, x, keep| {
        acc[j] += if keep { x.to_f64() } else { 0.0 };
    });
    reduce_f64(acc)
}

// Like `float_sum`, but a NaN adds `0.0` (like an invalid row in
// `float_sum_masked`) and is counted instead. Without NaN this is exactly
// `float_sum`.
#[inline(always)]
fn float_sum_skipnan<T: Elem>(v: &[T]) -> (f64, usize) {
    let mut acc = [0.0f64; LANES];
    let mut nan = [0u64; LANES];
    for_each_lane(v, |j, x| {
        let skip = x.is_nan();
        acc[j] += if skip { 0.0 } else { x.to_f64() };
        nan[j] += u64::from(skip);
    });
    (reduce_f64(acc), nan.iter().sum::<u64>() as usize)
}

// `float_sum_skipnan` over the valid rows: a NaN counts only when valid.
#[inline(always)]
fn float_sum_skipnan_masked<T: Elem>(v: &[T], valid: &[u64]) -> (f64, usize) {
    let mut acc = [0.0f64; LANES];
    let mut nan = [0u64; LANES];
    for_each_lane_masked(v, valid, |j, x, keep| {
        let is_nan = x.is_nan();
        acc[j] += if keep && !is_nan { x.to_f64() } else { 0.0 };
        nan[j] += u64::from(keep && is_nan);
    });
    (reduce_f64(acc), nan.iter().sum::<u64>() as usize)
}

// Exact for every integer type up to 32 bits: a block holds at most 2^14
// rows, so i64 lanes cannot overflow (2^14 * 2^32 = 2^46).
#[inline(always)]
fn wide_sum<T: Copy + Into<i64>>(v: &[T]) -> i128 {
    let mut acc = [0i64; LANES];
    for_each_lane(v, |j, x| acc[j] += x.into());
    acc.iter().map(|&a| i128::from(a)).sum()
}

#[inline(always)]
fn wide_sum_masked<T: Copy + Into<i64>>(v: &[T], valid: &[u64]) -> i128 {
    let mut acc = [0i64; LANES];
    for_each_lane_masked(v, valid, |j, x, keep| {
        acc[j] += if keep { x.into() } else { 0 };
    });
    acc.iter().map(|&a| i128::from(a)).sum()
}

// Exact without 128-bit lanes. Viewing `x` as unsigned,
// `x = hi * 2^32 + lo - 2^64 * [x < 0]` with `hi = x >> 32` and
// `lo = x & 0xFFFF_FFFF` (logical shifts). Summing `hi`, `lo` and the sign
// bits in separate 64-bit lanes cannot overflow within a block, and only
// needs logical shifts, which SSE2 and AVX2 have (an arithmetic 64-bit shift
// would need AVX-512).
#[inline(always)]
fn i64_sum(v: &[i64]) -> i128 {
    let mut parts = SplitSum::default();
    for_each_lane(v, |j, x| parts.add(j, x));
    parts.total()
}

#[inline(always)]
fn i64_sum_masked(v: &[i64], valid: &[u64]) -> i128 {
    let mut parts = SplitSum::default();
    for_each_lane_masked(v, valid, |j, x, keep| {
        parts.add(j, if keep { x } else { 0 })
    });
    parts.total()
}

// `u64` needs no sign part: `x = hi * 2^32 + lo`, summed in 64-bit lanes.
#[inline(always)]
fn u64_sum(v: &[u64]) -> i128 {
    let mut parts = SplitSum::default();
    for_each_lane(v, |j, x| parts.add(j, x as i64));
    parts.total_unsigned()
}

#[inline(always)]
fn u64_sum_masked(v: &[u64], valid: &[u64]) -> i128 {
    let mut parts = SplitSum::default();
    for_each_lane_masked(v, valid, |j, x, keep| {
        parts.add(j, if keep { x as i64 } else { 0 })
    });
    parts.total_unsigned()
}

#[derive(Default)]
struct SplitSum {
    lo: [u64; LANES],
    hi: [u64; LANES],
    neg: [u64; LANES],
}

impl SplitSum {
    #[inline(always)]
    fn add(&mut self, j: usize, x: i64) {
        let u = x as u64;
        self.lo[j] += u & 0xFFFF_FFFF;
        self.hi[j] += u >> 32;
        self.neg[j] += u >> 63;
    }

    #[inline(always)]
    fn sum(a: &[u64; LANES]) -> i128 {
        a.iter().map(|&x| i128::from(x)).sum::<i128>()
    }

    // The values were signed (`x as i64` of the bit pattern).
    #[inline(always)]
    fn total(&self) -> i128 {
        (Self::sum(&self.hi) << 32) + Self::sum(&self.lo) - (Self::sum(&self.neg) << 64)
    }

    // The values were unsigned: the sign bits are part of `hi`.
    #[inline(always)]
    fn total_unsigned(&self) -> i128 {
        (Self::sum(&self.hi) << 32) + Self::sum(&self.lo)
    }
}

// ------------------------------------------------------------- min/max --

#[inline(always)]
fn better<T: Elem, const MAX: bool>(x: T, current: T) -> bool {
    // NaN compares false both ways, so it is never selected.
    if MAX { x > current } else { x < current }
}

#[inline(always)]
fn identity<T: Elem, const MAX: bool>() -> T {
    if MAX { T::LOW } else { T::HIGH }
}

// `x` if it beats `current`, else `current`. Written as an unconditional
// select so it compiles to `maxpd`/`minpd`/`vpmaxsq` (or compare + blend).
#[inline(always)]
fn pick<T: Elem, const MAX: bool>(x: T, current: T) -> T {
    if better::<T, MAX>(x, current) {
        x
    } else {
        current
    }
}

#[inline(always)]
fn fold_lanes<T: Elem, const MAX: bool>(acc: [T; LANES]) -> T {
    acc[1..]
        .iter()
        .fold(acc[0], |best, &x| pick::<T, MAX>(x, best))
}

#[inline(always)]
fn extreme<T: Elem, const MAX: bool>(v: &[T]) -> T {
    let mut acc = [identity::<T, MAX>(); LANES];
    for_each_lane(v, |j, x| acc[j] = pick::<T, MAX>(x, acc[j]));
    fold_lanes::<T, MAX>(acc)
}

#[inline(always)]
fn extreme_masked<T: Elem, const MAX: bool>(v: &[T], valid: &[u64]) -> T {
    let mut acc = [identity::<T, MAX>(); LANES];
    for_each_lane_masked(v, valid, |j, x, keep| {
        let x = if keep { x } else { identity::<T, MAX>() };
        acc[j] = pick::<T, MAX>(x, acc[j]);
    });
    fold_lanes::<T, MAX>(acc)
}

// ------------------------------------------------- squared deviations --

#[inline(always)]
fn sq_dev<T: Elem>(v: &[T], mean: f64) -> f64 {
    let mut acc = [0.0f64; LANES];
    for_each_lane(v, |j, x| {
        let d = x.to_f64() - mean;
        acc[j] += d * d;
    });
    reduce_f64(acc)
}

#[inline(always)]
fn sq_dev_masked<T: Elem>(v: &[T], mean: f64, valid: &[u64]) -> f64 {
    let mut acc = [0.0f64; LANES];
    for_each_lane_masked(v, valid, |j, x, keep| {
        let d = if keep { x.to_f64() - mean } else { 0.0 };
        acc[j] += d * d;
    });
    reduce_f64(acc)
}

// Like `sq_dev`, but a NaN row adds `0.0` (like an invalid row in
// `sq_dev_masked`). Without NaN this is exactly `sq_dev`.
#[inline(always)]
fn sq_dev_skipnan<T: Elem>(v: &[T], mean: f64) -> f64 {
    let mut acc = [0.0f64; LANES];
    for_each_lane(v, |j, x| {
        let d = if x.is_nan() { 0.0 } else { x.to_f64() - mean };
        acc[j] += d * d;
    });
    reduce_f64(acc)
}

#[inline(always)]
fn sq_dev_skipnan_masked<T: Elem>(v: &[T], mean: f64, valid: &[u64]) -> f64 {
    let mut acc = [0.0f64; LANES];
    for_each_lane_masked(v, valid, |j, x, keep| {
        let d = if keep && !x.is_nan() {
            x.to_f64() - mean
        } else {
            0.0
        };
        acc[j] += d * d;
    });
    reduce_f64(acc)
}

// ------------------------------------------------ per-type instances --

/// Per-type entry points of the reduction kernels (one compiled copy per
/// [`SimdLevel`] behind each).
pub(crate) trait Kernels: Elem {
    fn max(level: SimdLevel, v: &[Self]) -> Self;
    fn max_masked(level: SimdLevel, v: &[Self], valid: &[u64]) -> Self;
    fn min(level: SimdLevel, v: &[Self]) -> Self;
    fn min_masked(level: SimdLevel, v: &[Self], valid: &[u64]) -> Self;
    fn sq_dev(level: SimdLevel, v: &[Self], mean: f64) -> f64;
    fn sq_dev_masked(level: SimdLevel, v: &[Self], mean: f64, valid: &[u64]) -> f64;
}

/// Float sum kernels (accumulated in `f64`).
pub(crate) trait FloatSum: Kernels {
    fn sum(level: SimdLevel, v: &[Self]) -> f64;
    fn sum_masked(level: SimdLevel, v: &[Self], valid: &[u64]) -> f64;
    fn sum_skipnan(level: SimdLevel, v: &[Self]) -> (f64, usize);
    fn sum_skipnan_masked(level: SimdLevel, v: &[Self], valid: &[u64]) -> (f64, usize);
    fn sq_dev_skipnan(level: SimdLevel, v: &[Self], mean: f64) -> f64;
    fn sq_dev_skipnan_masked(level: SimdLevel, v: &[Self], mean: f64, valid: &[u64]) -> f64;
}

/// Exact integer sum kernels.
pub(crate) trait IntSum: Copy + Send + Sync + 'static {
    fn sum(level: SimdLevel, v: &[Self]) -> i128;
    fn sum_masked(level: SimdLevel, v: &[Self], valid: &[u64]) -> i128;
}

macro_rules! kernels_for {
    ($t:ty) => {
        impl Kernels for $t {
            fn max(level: SimdLevel, v: &[$t]) -> $t {
                multiversion!(fn k(v: &[$t]) -> $t = extreme::<$t, true>;);
                k(level, v)
            }
            fn max_masked(level: SimdLevel, v: &[$t], valid: &[u64]) -> $t {
                multiversion!(fn k(v: &[$t], valid: &[u64]) -> $t = extreme_masked::<$t, true>;);
                k(level, v, valid)
            }
            fn min(level: SimdLevel, v: &[$t]) -> $t {
                multiversion!(fn k(v: &[$t]) -> $t = extreme::<$t, false>;);
                k(level, v)
            }
            fn min_masked(level: SimdLevel, v: &[$t], valid: &[u64]) -> $t {
                multiversion!(fn k(v: &[$t], valid: &[u64]) -> $t = extreme_masked::<$t, false>;);
                k(level, v, valid)
            }
            fn sq_dev(level: SimdLevel, v: &[$t], mean: f64) -> f64 {
                multiversion!(fn k(v: &[$t], mean: f64) -> f64 = sq_dev::<$t>;);
                k(level, v, mean)
            }
            fn sq_dev_masked(level: SimdLevel, v: &[$t], mean: f64, valid: &[u64]) -> f64 {
                multiversion!(fn k(v: &[$t], mean: f64, valid: &[u64]) -> f64 = sq_dev_masked::<$t>;);
                k(level, v, mean, valid)
            }
        }
    };
}
kernels_for!(f64);
kernels_for!(f32);
kernels_for!(i32);
kernels_for!(i64);
kernels_for!(i8);
kernels_for!(i16);
kernels_for!(u8);
kernels_for!(u16);
kernels_for!(u32);
kernels_for!(u64);

macro_rules! float_sum_for {
    ($t:ty) => {
        impl FloatSum for $t {
            fn sum(level: SimdLevel, v: &[$t]) -> f64 {
                multiversion!(fn k(v: &[$t]) -> f64 = float_sum::<$t>;);
                k(level, v)
            }
            fn sum_masked(level: SimdLevel, v: &[$t], valid: &[u64]) -> f64 {
                multiversion!(fn k(v: &[$t], valid: &[u64]) -> f64 = float_sum_masked::<$t>;);
                k(level, v, valid)
            }
            fn sum_skipnan(level: SimdLevel, v: &[$t]) -> (f64, usize) {
                multiversion!(fn k(v: &[$t]) -> (f64, usize) = float_sum_skipnan::<$t>;);
                k(level, v)
            }
            fn sum_skipnan_masked(level: SimdLevel, v: &[$t], valid: &[u64]) -> (f64, usize) {
                multiversion!(fn k(v: &[$t], valid: &[u64]) -> (f64, usize) = float_sum_skipnan_masked::<$t>;);
                k(level, v, valid)
            }
            fn sq_dev_skipnan(level: SimdLevel, v: &[$t], mean: f64) -> f64 {
                multiversion!(fn k(v: &[$t], mean: f64) -> f64 = sq_dev_skipnan::<$t>;);
                k(level, v, mean)
            }
            fn sq_dev_skipnan_masked(level: SimdLevel, v: &[$t], mean: f64, valid: &[u64]) -> f64 {
                multiversion!(fn k(v: &[$t], mean: f64, valid: &[u64]) -> f64 = sq_dev_skipnan_masked::<$t>;);
                k(level, v, mean, valid)
            }
        }
    };
}
float_sum_for!(f64);
float_sum_for!(f32);

macro_rules! int_sum_for {
    ($($t:ty => $sum:path, $masked:path;)*) => {$(
        impl IntSum for $t {
            fn sum(level: SimdLevel, v: &[$t]) -> i128 {
                multiversion!(fn k(v: &[$t]) -> i128 = $sum;);
                k(level, v)
            }
            fn sum_masked(level: SimdLevel, v: &[$t], valid: &[u64]) -> i128 {
                multiversion!(fn k(v: &[$t], valid: &[u64]) -> i128 = $masked;);
                k(level, v, valid)
            }
        }
    )*};
}
int_sum_for! {
    i8 => wide_sum::<i8>, wide_sum_masked::<i8>;
    i16 => wide_sum::<i16>, wide_sum_masked::<i16>;
    i32 => wide_sum::<i32>, wide_sum_masked::<i32>;
    u8 => wide_sum::<u8>, wide_sum_masked::<u8>;
    u16 => wide_sum::<u16>, wide_sum_masked::<u16>;
    u32 => wide_sum::<u32>, wide_sum_masked::<u32>;
    i64 => i64_sum, i64_sum_masked;
    u64 => u64_sum, u64_sum_masked;
}

// ------------------------------------------------------------- drivers --

// Runs `dense` or `masked` on every block of `arr`, block results in order.
fn per_block<T, R>(
    arr: &PrimitiveArray<T>,
    dense: impl Fn(&[T::Native]) -> R + Sync + Send,
    masked: impl Fn(&[T::Native], &[u64]) -> R + Sync + Send,
) -> Vec<R>
where
    T: ArrowPrimitiveType,
    R: Send,
{
    let values: &[T::Native] = arr.values();
    let nulls = arr.nulls().filter(|n| n.null_count() > 0);
    map_blocks(arr.len(), |r: Range<usize>| match nulls {
        None => dense(&values[r]),
        Some(n) => {
            let mut words = [0u64; BLOCK_WORDS];
            let valid = block_validity(n, r.clone(), &mut words);
            masked(&values[r], valid)
        }
    })
}

/// Sum of the valid values of a float column, in `f64`.
pub(crate) fn sum_float<T>(level: SimdLevel, arr: &PrimitiveArray<T>) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: FloatSum,
{
    per_block(
        arr,
        |v| T::Native::sum(level, v),
        |v, w| T::Native::sum_masked(level, v, w),
    )
    .into_iter()
    .fold(0.0, |a, b| a + b)
}

/// Sum of the valid, non-NaN values of a float column, in `f64`, and the
/// number of valid NaN values skipped.
///
/// Each block is summed as in [`sum_float`] first: NaN propagates through
/// addition, so a block whose sum is not NaN holds no NaN and its sum is
/// kept. Only a block whose sum is NaN is summed again, skipping NaN rows
/// in place (each adds `0.0` to its lane, like an invalid row), so the
/// result is bit-identical to the same column with every NaN made null.
pub(crate) fn sum_float_skipnan<T>(level: SimdLevel, arr: &PrimitiveArray<T>) -> (f64, usize)
where
    T: ArrowPrimitiveType,
    T::Native: FloatSum,
{
    per_block(
        arr,
        |v| {
            let s = T::Native::sum(level, v);
            if s.is_nan() {
                T::Native::sum_skipnan(level, v)
            } else {
                (s, 0)
            }
        },
        |v, w| {
            let s = T::Native::sum_masked(level, v, w);
            if s.is_nan() {
                T::Native::sum_skipnan_masked(level, v, w)
            } else {
                (s, 0)
            }
        },
    )
    .into_iter()
    .fold((0.0, 0), |(a, n), (b, m)| (a + b, n + m))
}

/// Exact sum of the valid values of an integer column.
pub(crate) fn sum_int<T>(level: SimdLevel, arr: &PrimitiveArray<T>) -> i128
where
    T: ArrowPrimitiveType,
    T::Native: IntSum,
{
    per_block(
        arr,
        |v| T::Native::sum(level, v),
        |v, w| T::Native::sum_masked(level, v, w),
    )
    .into_iter()
    .sum()
}

/// Minimum (`is_max == false`) or maximum of the valid, non-NaN values;
/// `None` when there are none.
pub(crate) fn min_max<T>(
    level: SimdLevel,
    arr: &PrimitiveArray<T>,
    is_max: bool,
) -> Option<T::Native>
where
    T: ArrowPrimitiveType,
    T::Native: Kernels,
{
    if arr.len() == arr.null_count() {
        return None;
    }
    let (best, identity) = if is_max {
        let parts = per_block(
            arr,
            |v| T::Native::max(level, v),
            |v, w| T::Native::max_masked(level, v, w),
        );
        (fold_lanes_vec::<T::Native, true>(parts), T::Native::LOW)
    } else {
        let parts = per_block(
            arr,
            |v| T::Native::min(level, v),
            |v, w| T::Native::min_masked(level, v, w),
        );
        (fold_lanes_vec::<T::Native, false>(parts), T::Native::HIGH)
    };
    // The identity (e.g. -inf for max) is also what an all-NaN float column
    // yields; only then is a scan needed to tell the two apart.
    if T::Native::IS_FLOAT && best == identity {
        let any_number = arr.iter().flatten().any(|v| !v.is_nan());
        return any_number.then_some(best);
    }
    Some(best)
}

fn fold_lanes_vec<T: Elem, const MAX: bool>(parts: Vec<T>) -> T {
    let mut best = identity::<T, MAX>();
    for x in parts {
        if better::<T, MAX>(x, best) {
            best = x;
        }
    }
    best
}

/// Sum of squared deviations from `mean` over the valid values.
pub(crate) fn sum_sq_dev<T>(level: SimdLevel, arr: &PrimitiveArray<T>, mean: f64) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: Kernels,
{
    per_block(
        arr,
        |v| T::Native::sq_dev(level, v, mean),
        |v, w| T::Native::sq_dev_masked(level, v, mean, w),
    )
    .into_iter()
    .fold(0.0, |a, b| a + b)
}

/// Sum of squared deviations from `mean` over the valid, non-NaN values of
/// a float column.
///
/// As in [`sum_float_skipnan`], each block goes through [`sum_sq_dev`]'s
/// kernel first and is kept unless its result is NaN; only then is it
/// summed again with every NaN row adding `0.0`, as an invalid row does.
/// The result is bit-identical to the same column with every NaN made null.
pub(crate) fn sum_sq_dev_skipnan<T>(level: SimdLevel, arr: &PrimitiveArray<T>, mean: f64) -> f64
where
    T: ArrowPrimitiveType,
    T::Native: FloatSum,
{
    per_block(
        arr,
        |v| {
            let s = T::Native::sq_dev(level, v, mean);
            if s.is_nan() {
                T::Native::sq_dev_skipnan(level, v, mean)
            } else {
                s
            }
        },
        |v, w| {
            let s = T::Native::sq_dev_masked(level, v, mean, w);
            if s.is_nan() {
                T::Native::sq_dev_skipnan_masked(level, v, mean, w)
            } else {
                s
            }
        },
    )
    .into_iter()
    .fold(0.0, |a, b| a + b)
}

#[cfg(test)]
mod tests;
