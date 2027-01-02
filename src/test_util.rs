//! Helpers shared by the crate's unit tests.

use crate::{DataFrame, Series};
use arrow::array::{Array, AsArray};
use arrow::datatypes::{DataType, Float32Type, Float64Type};

/// Asserts that two frames are the same bit for bit: same column names,
/// dtypes, date formats, lengths and null bitmaps, and the same valid
/// values, floats compared through `to_bits` (so NaN payloads and `-0.0`
/// count) and every other type with `==`.
#[track_caller]
pub(crate) fn assert_bit_identical(left: &DataFrame, right: &DataFrame) {
    assert_frames(left, right, None);
}

/// [`assert_bit_identical`], but for float values, which may differ in
/// their last digits, as sums added in another order do: equal values,
/// any two NaN, or values whose difference is at most [`F64_TOLERANCE`]
/// (`Float64`) or [`F32_TOLERANCE`] (`Float32`) times the larger
/// magnitude, or than 1 when both are smaller.
#[track_caller]
pub(crate) fn assert_close(left: &DataFrame, right: &DataFrame) {
    assert_frames(left, right, Some((F32_TOLERANCE, F64_TOLERANCE)));
}

/// The relative difference [`assert_close`] allows between `Float64`
/// values.
pub(crate) const F64_TOLERANCE: f64 = 1e-9;

/// The relative difference [`assert_close`] allows between `Float32`
/// values (a sum rounded to `f32` from `f64` sums that differ in their
/// last bits can be one `f32` step apart).
pub(crate) const F32_TOLERANCE: f64 = 1e-6;

/// The difference between floats `a` and `b`, relative to the larger
/// magnitude or to 1 when both are smaller: 0 when they are equal or both
/// NaN, infinite when only one is NaN or infinite.
pub(crate) fn relative_difference(a: f64, b: f64) -> f64 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0.0
    } else if !(a - b).is_finite() || a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        (a - b).abs() / a.abs().max(b.abs()).max(1.0)
    }
}

// `assert_bit_identical`, or with floats within the relative tolerances
// `(Float32, Float64)` of `close`.
#[track_caller]
fn assert_frames(left: &DataFrame, right: &DataFrame, close: Option<(f64, f64)>) {
    assert_eq!(left.column_names(), right.column_names(), "column names");
    for (l, r) in left.columns().iter().zip(right.columns()) {
        let name = l.name();
        assert_eq!(l.dtype(), r.dtype(), "dtype of {name}");
        assert_eq!(l.date_format, r.date_format, "date format of {name}");
        assert_eq!(l.len(), r.len(), "length of {name}");
        let (la, ra) = (l.data(), r.data());
        for i in 0..l.len() {
            assert_eq!(la.is_valid(i), ra.is_valid(i), "validity of {name}[{i}]");
        }
        let floats = |values: &dyn Fn(usize) -> (f64, f64, u64, u64), tolerance: Option<f64>| {
            for i in (0..l.len()).filter(|&i| la.is_valid(i)) {
                let (a, b, a_bits, b_bits) = values(i);
                match tolerance {
                    None => assert_eq!(a_bits, b_bits, "{name}[{i}]: {a} vs {b}"),
                    Some(t) => assert!(
                        relative_difference(a, b) <= t,
                        "{name}[{i}]: {a} vs {b}, more than {t} apart"
                    ),
                }
            }
        };
        match l.dtype() {
            DataType::Float32 => {
                let (lv, rv) = (
                    la.as_primitive::<Float32Type>(),
                    ra.as_primitive::<Float32Type>(),
                );
                let values = |i: usize| {
                    let (a, b) = (lv.value(i), rv.value(i));
                    (a as f64, b as f64, a.to_bits() as u64, b.to_bits() as u64)
                };
                floats(&values, close.map(|(f32_tolerance, _)| f32_tolerance));
            }
            DataType::Float64 => {
                let (lv, rv) = (
                    la.as_primitive::<Float64Type>(),
                    ra.as_primitive::<Float64Type>(),
                );
                let values = |i: usize| {
                    let (a, b) = (lv.value(i), rv.value(i));
                    (a, b, a.to_bits(), b.to_bits())
                };
                floats(&values, close.map(|(_, f64_tolerance)| f64_tolerance));
            }
            _ => assert_eq!(la, ra, "values of {name}"),
        }
    }
}

/// Deterministic pseudo-random numbers (a 64-bit LCG), so test data needs no
/// seed plumbing or extra dependency.
pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    /// The next value, below 2^31.
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// The next value modulo `n`.
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// All rows of a frame, formatted, in output order.
pub(crate) fn rows(df: &DataFrame) -> Vec<Vec<String>> {
    (0..df.shape().0).map(|i| df.row(i).unwrap()).collect()
}

/// Every value of a series, formatted.
pub(crate) fn values(s: &Series) -> Vec<String> {
    (0..s.len()).map(|i| s.value_at(i).unwrap()).collect()
}

/// Rows of key, boolean and string for the boolean and string aggregation
/// tests, one group per letter. `a`: missing values first, then values;
/// `b`: values, then missing ones last (and an empty string); `c` and
/// `d`: nothing but nulls; `e`: a single valid boolean and two strings
/// that differ in code point order and UTF-16 order; `f`: values only.
/// In morsels of 1 to 3 rows the first or last morsel of a group holds
/// only nulls, and every morsel of `c` and `d` does.
pub(crate) const BOOL_STRING_ROWS: [(&str, Option<bool>, Option<&str>); 20] = [
    ("a", None, None),
    ("a", None, None),
    ("c", None, None),
    ("a", Some(true), Some("b")),
    ("b", Some(false), Some("")),
    ("c", None, None),
    ("d", None, None),
    ("a", Some(false), Some("é")),
    ("e", Some(true), Some("\u{1F600}")),
    ("b", Some(true), Some("Z")),
    ("c", None, None),
    ("d", None, None),
    ("b", None, None),
    ("e", Some(true), Some("\u{ffff}")),
    ("b", None, None),
    ("f", Some(false), Some("aa")),
    ("c", None, None),
    ("e", None, None),
    ("b", None, None),
    ("f", Some(false), Some("a")),
];

/// A frame of columns `k` (`Utf8`), `b` (`Boolean`) and `s` (`Utf8`) with
/// `rows`, such as [`BOOL_STRING_ROWS`].
pub(crate) fn bool_string_frame(
    rows: &[(&'static str, Option<bool>, Option<&'static str>)],
) -> DataFrame {
    DataFrame::new(vec![
        Series::from("k", rows.iter().map(|r| r.0).collect::<Vec<_>>()),
        Series::from("b", rows.iter().map(|r| r.1).collect::<Vec<_>>()),
        Series::from("s", rows.iter().map(|r| r.2).collect::<Vec<_>>()),
    ])
    .unwrap()
}

/// A temporary file guard: a unique path under the system temp dir, removed
/// on drop even if the test panics.
pub(crate) struct TempFile {
    pub(crate) path: std::path::PathBuf,
}

impl TempFile {
    pub(crate) fn new(stem: &str, ext: &str) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rusticframes_{}_{}_{}.{}",
            stem,
            std::process::id(),
            n,
            ext
        ));
        TempFile { path }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// `f()` on pools of 1, 3 and 22 threads with `rayon`, once on this thread
/// without it. The pools are built once and kept.
pub(crate) fn on_each_pool<R: Send>(f: impl Fn() -> R + Sync) -> Vec<R> {
    #[cfg(feature = "rayon")]
    {
        use std::sync::OnceLock;
        static POOLS: OnceLock<Vec<rayon::ThreadPool>> = OnceLock::new();
        let pools = POOLS.get_or_init(|| {
            [1, 3, 22]
                .map(|n| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build()
                        .unwrap()
                })
                .into()
        });
        pools.iter().map(|pool| pool.install(&f)).collect()
    }
    #[cfg(not(feature = "rayon"))]
    vec![f()]
}

/// Whether two frames are the same bit for bit, as [`assert_bit_identical`]
/// sees it (its panic message still prints).
pub(crate) fn is_bit_identical(left: &DataFrame, right: &DataFrame) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_bit_identical(left, right)
    }))
    .is_ok()
}

/// Rows of strings from slices of strings.
pub(crate) fn vv(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

/// The column names of a frame.
pub(crate) fn names(df: &DataFrame) -> Vec<String> {
    df.columns().iter().map(|c| c.name().to_string()).collect()
}

/// The options that keep the missing keys as a group (pandas
/// `dropna=False`), which are not the default.
pub(crate) fn keep() -> crate::GroupByOptions {
    crate::GroupByOptions::new().dropna(false)
}

/// The values of a boolean series.
pub(crate) fn mask(s: &Series) -> Vec<Option<bool>> {
    s.data().as_boolean().iter().collect()
}

/// Ways to cut `n` rows: whole, one row a part, two and three rows a
/// part, and uneven parts with empty ones.
pub(crate) fn cuts(n: usize) -> Vec<Vec<usize>> {
    vec![
        vec![],
        (1..n).collect(),
        (2..n).step_by(2).collect(),
        (3..n).step_by(3).collect(),
        vec![0, 1.min(n), 1.min(n), 5.min(n), n],
    ]
}

/// Every placement of missing values and NaN.
pub(crate) fn every_sort_options() -> [crate::SortOptions; 4] {
    let o = crate::SortOptions::new();
    [
        o,
        o.nulls_last(false),
        o.nan_is_null(false),
        o.nulls_last(false).nan_is_null(false),
    ]
}

/// Keeps every row of the lazy tests' fixture, so that the chain under a
/// join or a sort streams.
pub(crate) fn keep_all() -> crate::Expr {
    use crate::{col, lit};
    col("i64").is_null().or(col("i64").neq(lit(-12_345)))
}
