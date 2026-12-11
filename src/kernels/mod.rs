//! Compute kernels with runtime CPU dispatch.
//!
//! Every kernel is written once as plain, auto-vectorizable Rust and compiled
//! several times, each copy for one x86-64 microarchitecture level:
//!
//! | [`SimdLevel`] | Instruction sets enabled                         |
//! |---------------|--------------------------------------------------|
//! | `Sse2`        | x86-64 baseline (SSE2), runs on any x86-64 CPU   |
//! | `Sse42`       | SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT              |
//! | `Avx2`        | AVX, AVX2, FMA, BMI1/2, LZCNT                    |
//! | `Avx512`      | AVX-512 F/BW/DQ/VL (also AVX10 CPUs)             |
//!
//! The best level the CPU supports is detected once, at first use, and each
//! call jumps to the matching copy. A binary built for generic x86-64 therefore
//! still uses AVX2 or AVX-512 where available. Setting the environment
//! variable `RUSTICFRAMES_SIMD` to `sse2`, `sse4.2`, `avx2` or `avx512` caps the
//! level (useful to benchmark or debug); it can never raise it above what the
//! CPU supports. Without the `simd` feature, or off x86-64, only the baseline
//! copy is used.
//!
//! # Identical results on every path
//!
//! The level changes only how many lanes the CPU processes per instruction,
//! never the arithmetic: each kernel keeps [`LANES`] independent accumulators
//! that receive the same values in the same order whatever the vector width,
//! and FMA contraction is never applied implicitly. Columns are split into
//! fixed blocks of [`BLOCK`] elements whose partial results are combined in
//! block order, and the `rayon` feature only computes those blocks in
//! parallel. Results are therefore bit-for-bit identical across SIMD levels,
//! with or without `rayon`, and for any number of threads.

pub(crate) mod agg;
pub(crate) mod arith;
pub(crate) mod cmp;

use arrow::buffer::NullBuffer;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};

/// Independent accumulators per reduction kernel. Sixteen `f64` lanes fill
/// two AVX-512 registers, four AVX2 registers, or eight SSE registers, which
/// hides the latency of the add instruction at every level.
pub(crate) const LANES: usize = 16;

/// Elements per block. A multiple of 64 so each block starts on a validity
/// bitmap word, and small enough that per-block `i64` integer sums cannot
/// overflow.
pub(crate) const BLOCK: usize = 1 << 14;

/// Number of 64-bit validity words covering one block.
pub(crate) const BLOCK_WORDS: usize = BLOCK / 64;

/// x86-64 instruction-set level used by the compute kernels.
///
/// Levels are ordered: a higher level includes every lower one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdLevel {
    /// x86-64 baseline: SSE2.
    Sse2,
    /// SSE3 through SSE4.2 and POPCNT (x86-64-v2).
    Sse42,
    /// AVX, AVX2, FMA and BMI (x86-64-v3).
    Avx2,
    /// AVX-512 F/BW/DQ/VL (x86-64-v4).
    Avx512,
}

impl SimdLevel {
    const ALL: [SimdLevel; 4] = [
        SimdLevel::Sse2,
        SimdLevel::Sse42,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
    ];

    /// The name accepted by `RUSTICFRAMES_SIMD`.
    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Sse2 => "sse2",
            SimdLevel::Sse42 => "sse4.2",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 => "avx512",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|l| l.name().eq_ignore_ascii_case(name.trim()))
    }

    /// Lowers `self` to what the CPU supports, so dispatching on the result
    /// is always safe.
    #[inline]
    pub(crate) fn supported(self) -> Self {
        self.min(cpu_level())
    }

    /// Every level the current CPU can run, lowest first.
    #[cfg(test)]
    pub(crate) fn available() -> Vec<SimdLevel> {
        Self::ALL
            .into_iter()
            .filter(|&l| l <= cpu_level())
            .collect()
    }
}

impl std::fmt::Display for SimdLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

const UNSET: u8 = u8::MAX;
static CPU_LEVEL: AtomicU8 = AtomicU8::new(UNSET);
static ACTIVE_LEVEL: AtomicU8 = AtomicU8::new(UNSET);

fn decode(v: u8) -> SimdLevel {
    SimdLevel::ALL[v as usize]
}

// Highest level the CPU (and this build) supports.
fn cpu_level() -> SimdLevel {
    let cached = CPU_LEVEL.load(Ordering::Relaxed);
    if cached != UNSET {
        return decode(cached);
    }
    let level = detect();
    CPU_LEVEL.store(level as u8, Ordering::Relaxed);
    level
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn detect() -> SimdLevel {
    use std::arch::is_x86_feature_detected as has;
    let v2 = has!("sse3") && has!("ssse3") && has!("sse4.1") && has!("sse4.2") && has!("popcnt");
    let v3 = v2
        && has!("avx")
        && has!("avx2")
        && has!("fma")
        && has!("bmi1")
        && has!("bmi2")
        && has!("lzcnt");
    let v4 = v3 && has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl");
    if v4 {
        SimdLevel::Avx512
    } else if v3 {
        SimdLevel::Avx2
    } else if v2 {
        SimdLevel::Sse42
    } else {
        SimdLevel::Sse2
    }
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
fn detect() -> SimdLevel {
    SimdLevel::Sse2
}

/// The instruction-set level the kernels use: the best one the CPU supports,
/// capped by the `RUSTICFRAMES_SIMD` environment variable when it is set.
///
/// # Examples
///
/// ```
/// let level = rusticframes::simd_level();
/// println!("kernels run with {level}");
/// ```
pub fn simd_level() -> SimdLevel {
    let cached = ACTIVE_LEVEL.load(Ordering::Relaxed);
    if cached != UNSET {
        return decode(cached);
    }
    let cpu = cpu_level();
    let level = std::env::var("RUSTICFRAMES_SIMD")
        .ok()
        .and_then(|v| SimdLevel::from_name(&v))
        .map_or(cpu, |cap| cap.min(cpu));
    ACTIVE_LEVEL.store(level as u8, Ordering::Relaxed);
    level
}

/// Defines a kernel compiled once per [`SimdLevel`] plus a dispatcher.
///
/// `$body` must be an `#[inline(always)]` function (and so must everything it
/// calls on the hot path) so that each copy is vectorized for its level. The
/// generated function takes the level as its first argument. The return type
/// may be omitted.
///
/// `= $narrow, $wide;` instead of `= $body;` compiles `$narrow` for SSE2 and
/// SSE4.2 and `$wide` for AVX2 and AVX-512, for kernels whose fastest
/// portable formulation depends on the vector width. Both must compute the
/// same result.
macro_rules! multiversion {
    ($(#[$attr:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:path;) => {
        $crate::kernels::multiversion!(
            $(#[$attr])* $vis fn $name($($arg: $ty),*) $(-> $ret)? = $body, $body;
        );
    };
    ($(#[$attr:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $narrow:path, $wide:path;) => {
        $(#[$attr])*
        #[inline]
        $vis fn $name(level: $crate::kernels::SimdLevel, $($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,avx,fma,bmi1,bmi2,lzcnt,popcnt,sse4.2")]
                unsafe fn v4($($arg: $ty),*) $(-> $ret)? {
                    $wide($($arg),*)
                }
                #[target_feature(enable = "avx2,avx,fma,bmi1,bmi2,lzcnt,popcnt,sse4.2")]
                unsafe fn v3($($arg: $ty),*) $(-> $ret)? {
                    $wide($($arg),*)
                }
                #[target_feature(enable = "sse3,ssse3,sse4.1,sse4.2,popcnt")]
                unsafe fn v2($($arg: $ty),*) $(-> $ret)? {
                    $narrow($($arg),*)
                }
                // SAFETY: `supported()` never returns a level above what the
                // running CPU implements, so the enabled features exist.
                match level.supported() {
                    $crate::kernels::SimdLevel::Avx512 => return unsafe { v4($($arg),*) },
                    $crate::kernels::SimdLevel::Avx2 => return unsafe { v3($($arg),*) },
                    $crate::kernels::SimdLevel::Sse42 => return unsafe { v2($($arg),*) },
                    $crate::kernels::SimdLevel::Sse2 => {}
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = level;
            $narrow($($arg),*)
        }
    };
}
pub(crate) use multiversion;

/// Splits `0..len` into [`BLOCK`]-sized ranges and maps `f` over them,
/// in parallel with the `rayon` feature for long inputs. Results are in
/// block order either way.
pub(crate) fn map_blocks<R, F>(len: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(Range<usize>) -> R + Sync + Send,
{
    let n = len.div_ceil(BLOCK);
    let block = |b: usize| f(b * BLOCK..((b + 1) * BLOCK).min(len));
    #[cfg(feature = "rayon")]
    {
        if len >= crate::utils::PAR_MIN_LEN {
            use rayon::prelude::*;
            return (0..n).into_par_iter().map(block).collect();
        }
    }
    (0..n).map(block).collect()
}

/// Copies the validity bits of `range` into `words` (bit `i` of word
/// `i / 64` is row `range.start + i`) and returns the filled prefix.
pub(crate) fn block_validity<'a>(
    nulls: &NullBuffer,
    range: Range<usize>,
    words: &'a mut [u64; BLOCK_WORDS],
) -> &'a [u64] {
    let len = range.len();
    let chunks = nulls.buffer().bit_chunks(nulls.offset() + range.start, len);
    let mut n = 0;
    for w in chunks.iter() {
        words[n] = w;
        n += 1;
    }
    if chunks.remainder_len() > 0 {
        words[n] = chunks.remainder_bits();
        n += 1;
    }
    &words[..n]
}

/// Whether row `i` of a block is valid, given the block's validity words.
#[cfg(test)]
pub(crate) fn bit(words: &[u64], i: usize) -> bool {
    words[i / 64] & (1u64 << (i % 64)) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_levels_are_ordered_and_named() {
        assert!(SimdLevel::Sse2 < SimdLevel::Avx512);
        for l in SimdLevel::ALL {
            assert_eq!(SimdLevel::from_name(l.name()), Some(l));
        }
        assert_eq!(SimdLevel::from_name("AVX2"), Some(SimdLevel::Avx2));
        assert_eq!(SimdLevel::from_name("mmx"), None);
    }

    #[test]
    fn test_active_level_never_exceeds_cpu() {
        assert!(simd_level() <= cpu_level());
        assert_eq!(SimdLevel::Avx512.supported(), cpu_level());
    }

    #[test]
    fn test_block_validity_handles_offsets() {
        let bools: Vec<bool> = (0..300).map(|i| i % 3 != 0).collect();
        let nulls = NullBuffer::from(bools.clone()).slice(5, 200);
        let mut words = [0u64; BLOCK_WORDS];
        let w = block_validity(&nulls, 10..140, &mut words);
        assert_eq!(w.len(), 3);
        for i in 0..130 {
            assert_eq!(bit(w, i), bools[5 + 10 + i], "row {i}");
        }
    }
}
