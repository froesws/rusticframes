//! # Aggregation and statistical operations on `Series`.
//!
//! All functions ignore null values. Standard deviation and variance use
//! the **sample** formula (n-1 denominator).
//!
//! With the `simd` feature enabled, `sum`, `min`, `max`, `std`, and `var`
//! on null-free `Float64` columns take a SIMD fast path; the scalar
//! fallback is used otherwise.
//!
//! With the `rayon` feature enabled, columns longer than
//! `PAR_MIN_LEN` (65 536 elements) take a multithreaded path (chunked partial
//! results combined deterministically).

use crate::error::RusticFramesError;
use crate::expected_array;
use crate::series::Series;
#[cfg(feature = "rayon")]
use crate::utils::ToF64;
use arrow::array::Array;
use arrow::datatypes::DataType;

macro_rules! sum_int_body {
    ($slf:expr, $array_ty:ty) => {{
        let arr = $slf
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        #[cfg(feature = "rayon")]
        {
            if let Some(sum) = par_sum_int(arr) {
                return Ok(sum);
            }
        }
        // Fast path: no nulls, iterate contiguous values slice.
        // Uses i128 accumulator to prevent intermediate overflow when summing
        // many large i32/i64 values. The final cast to f64 may lose precision
        // for values above 2^53, but this matches the documented API contract
        // (returns f64).
        if arr.null_count() == 0 {
            let sum: i128 = arr.values().iter().map(|&v| v as i128).sum();
            Ok(sum as f64)
        } else {
            let mut sum: i128 = 0;
            for i in 0..arr.len() {
                if arr.is_valid(i) {
                    sum += arr.value(i) as i128;
                }
            }
            Ok(sum as f64)
        }
    }};
}

macro_rules! sum_f64_body {
    ($slf:expr, $array_ty:ty) => {{
        let arr = $slf
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        #[cfg(feature = "rayon")]
        {
            if let Some(sum) = par_sum_f64(arr) {
                return Ok(sum);
            }
        }
        if arr.null_count() == 0 {
            let sum: f64 = arr.values().iter().map(|&v| v as f64).sum();
            Ok(sum)
        } else {
            let mut sum: f64 = 0.0;
            for i in 0..arr.len() {
                if arr.is_valid(i) {
                    sum += arr.value(i) as f64;
                }
            }
            Ok(sum)
        }
    }};
}

// Generates the parallel sum kernel for one accumulator type. Returns
// `None` when the column is shorter than `PAR_MIN_LEN`, signalling the
// caller to use the scalar path.
#[cfg(feature = "rayon")]
macro_rules! par_sum_impl {
    ($name:ident, $acc:ty, $finish:expr) => {
        fn $name<T>(arr: &arrow::array::PrimitiveArray<T>) -> Option<f64>
        where
            T: arrow::datatypes::ArrowPrimitiveType,
            T::Native: Copy + Into<$acc>,
        {
            use rayon::prelude::*;
            if arr.len() < crate::utils::PAR_MIN_LEN {
                return None;
            }
            let sum: $acc = if arr.null_count() == 0 {
                arr.values()
                    .par_chunks(1024)
                    .map(|chunk| chunk.iter().map(|&v| v.into()).sum::<$acc>())
                    .sum()
            } else {
                (0..arr.len())
                    .into_par_iter()
                    .map(|i| {
                        if arr.is_valid(i) {
                            arr.value(i).into()
                        } else {
                            Default::default()
                        }
                    })
                    .sum()
            };
            Some($finish(sum))
        }
    };
}

#[cfg(feature = "rayon")]
par_sum_impl!(par_sum_int, i128, |sum: i128| sum as f64);
#[cfg(feature = "rayon")]
par_sum_impl!(par_sum_f64, f64, |sum| sum);

// Scalar min/max over a row range, skipping nulls and NaN values. Values
// are compared in their native type (a per-element f64 cast would merge
// distinct i64 values above 2^53), so the result does not depend on row
// order. Shared by the sequential, SIMD-fallback, and parallel paths.
fn minmax_range<T, F>(
    arr: &arrow::array::PrimitiveArray<T>,
    range: std::ops::Range<usize>,
    is_nan: &F,
    is_max: bool,
) -> Option<T::Native>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Copy + PartialOrd,
    F: Fn(T::Native) -> bool,
{
    let mut best: Option<T::Native> = None;
    for i in range {
        if arr.is_valid(i) {
            let v = arr.value(i);
            if is_nan(v) {
                continue;
            }
            best = Some(match best {
                None => v,
                Some(m) => {
                    if (is_max && v > m) || (!is_max && v < m) {
                        v
                    } else {
                        m
                    }
                }
            });
        }
    }
    best
}

// Parallel min/max of a primitive column. Each chunk computes its own
// best value skipping nulls and NaN values; the chunk results are folded
// sequentially in order, so the outcome is deterministic. Returns `None`
// when the column is shorter than `PAR_MIN_LEN`, signalling the caller to
// use the scalar path.
#[cfg(feature = "rayon")]
fn par_minmax<T, F>(
    arr: &arrow::array::PrimitiveArray<T>,
    is_nan: &F,
    is_max: bool,
) -> Option<Option<T::Native>>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Copy + PartialOrd,
    F: Fn(T::Native) -> bool + Sync,
{
    use rayon::prelude::*;
    if arr.len() < crate::utils::PAR_MIN_LEN {
        return None;
    }
    let num_chunks = arr.len().div_ceil(1024);
    let chunk_bests: Vec<Option<T::Native>> = (0..num_chunks)
        .into_par_iter()
        .map(|c| {
            let start = c * 1024;
            let end = ((c + 1) * 1024).min(arr.len());
            minmax_range(arr, start..end, is_nan, is_max)
        })
        .collect();
    let mut best: Option<T::Native> = None;
    for chunk_result in chunk_bests {
        let Some(v) = chunk_result else {
            continue;
        };
        best = Some(match best {
            None => v,
            Some(m) => {
                if (is_max && v > m) || (!is_max && v < m) {
                    v
                } else {
                    m
                }
            }
        });
    }
    Some(best)
}

macro_rules! minmax_body {
    ($slf:expr, $array_ty:ty, $is_nan:expr, $is_max:expr) => {{
        let arr = $slf
            .as_primitive::<$array_ty>()
            .ok_or_else(|| expected_array(stringify!($array_ty)))?;
        #[cfg(feature = "rayon")]
        {
            if let Some(best) = par_minmax(arr, &$is_nan, $is_max) {
                return Ok(best.map(|b| b as f64));
            }
        }
        let best = minmax_range(arr, 0..arr.len(), &$is_nan, $is_max);
        Ok(best.map(|b| b as f64))
    }};
}

impl Series {
    /// Sum of all non-null values. Returns `0.0` if all values are null.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    /// Always returns `f64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3, 4]);
    /// assert_eq!(s.sum().unwrap(), 10.0);
    ///
    /// let s2 = Series::from("y", vec![1i64, 2, 3]);
    /// assert_eq!(s2.sum().unwrap(), 6.0);
    /// ```
    pub fn sum(&self) -> Result<f64, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 => sum_int_body!(self, arrow::array::Int32Array),
            DataType::Int64 => sum_int_body!(self, arrow::array::Int64Array),
            DataType::Float32 => sum_f64_body!(self, arrow::array::Float32Array),
            DataType::Float64 => {
                let arr = self
                    .as_primitive::<arrow::array::Float64Array>()
                    .ok_or_else(|| expected_array("Float64Array"))?;
                Ok(sum_f64_impl(arr))
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "sum() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Arithmetic mean of all non-null values. Returns `f64::NAN` if the
    /// `Series` is empty or all values are null (mean of empty set is undefined).
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 6.0]);
    /// assert_eq!(s.mean().unwrap(), 4.0);
    /// ```
    pub fn mean(&self) -> Result<f64, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 | DataType::Int64 | DataType::Float32 | DataType::Float64 => {
                let sum = self.sum()?;
                let count = self.count_non_null();
                if count == 0 {
                    Ok(f64::NAN)
                } else {
                    Ok(sum / count as f64)
                }
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "mean() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Minimum non-null value. NaN values are ignored. Returns `None` if
    /// all values are null or the `Series` is empty.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, `Float64`, `Date32`,
    /// `Date64`, and `Timestamp` (any unit or timezone) columns.
    /// Always returns `Option<f64>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![3i32, 1, 4, 2]);
    /// assert_eq!(s.min().unwrap(), Some(1.0));
    /// ```
    pub fn min(&self) -> Result<Option<f64>, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 => minmax_body!(self, arrow::array::Int32Array, |_: i32| false, false),
            DataType::Int64 => minmax_body!(self, arrow::array::Int64Array, |_: i64| false, false),
            DataType::Float32 => {
                minmax_body!(self, arrow::array::Float32Array, |v: f32| v.is_nan(), false)
            }
            DataType::Float64 => {
                let arr = self
                    .as_primitive::<arrow::array::Float64Array>()
                    .ok_or_else(|| expected_array("Float64Array"))?;
                Ok(minmax_f64_impl(arr, false))
            }
            DataType::Date32 => {
                minmax_body!(self, arrow::array::Date32Array, |_: i32| false, false)
            }
            DataType::Date64 => {
                minmax_body!(self, arrow::array::Date64Array, |_: i64| false, false)
            }
            DataType::Timestamp(unit, _) => match unit {
                arrow::datatypes::TimeUnit::Second => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampSecondArray,
                        |_: i64| false,
                        false
                    )
                }
                arrow::datatypes::TimeUnit::Millisecond => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampMillisecondArray,
                        |_: i64| false,
                        false
                    )
                }
                arrow::datatypes::TimeUnit::Microsecond => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampMicrosecondArray,
                        |_: i64| false,
                        false
                    )
                }
                arrow::datatypes::TimeUnit::Nanosecond => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampNanosecondArray,
                        |_: i64| false,
                        false
                    )
                }
            },
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "min() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Maximum non-null value. NaN values are ignored. Returns `None` if
    /// all values are null or the `Series` is empty.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, `Float64`, `Date32`,
    /// `Date64`, and `Timestamp` (any unit or timezone) columns.
    /// Always returns `Option<f64>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![3i32, 1, 4, 2]);
    /// assert_eq!(s.max().unwrap(), Some(4.0));
    /// ```
    pub fn max(&self) -> Result<Option<f64>, RusticFramesError> {
        match self.dtype() {
            DataType::Int32 => minmax_body!(self, arrow::array::Int32Array, |_: i32| false, true),
            DataType::Int64 => minmax_body!(self, arrow::array::Int64Array, |_: i64| false, true),
            DataType::Float32 => {
                minmax_body!(self, arrow::array::Float32Array, |v: f32| v.is_nan(), true)
            }
            DataType::Float64 => {
                let arr = self
                    .as_primitive::<arrow::array::Float64Array>()
                    .ok_or_else(|| expected_array("Float64Array"))?;
                Ok(minmax_f64_impl(arr, true))
            }
            DataType::Date32 => minmax_body!(self, arrow::array::Date32Array, |_: i32| false, true),
            DataType::Date64 => minmax_body!(self, arrow::array::Date64Array, |_: i64| false, true),
            DataType::Timestamp(unit, _) => match unit {
                arrow::datatypes::TimeUnit::Second => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampSecondArray,
                        |_: i64| false,
                        true
                    )
                }
                arrow::datatypes::TimeUnit::Millisecond => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampMillisecondArray,
                        |_: i64| false,
                        true
                    )
                }
                arrow::datatypes::TimeUnit::Microsecond => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampMicrosecondArray,
                        |_: i64| false,
                        true
                    )
                }
                arrow::datatypes::TimeUnit::Nanosecond => {
                    minmax_body!(
                        self,
                        arrow::array::TimestampNanosecondArray,
                        |_: i64| false,
                        true
                    )
                }
            },
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "max() not supported for {:?}",
                self.dtype()
            ))),
        }
    }

    /// Total number of elements (including nulls). Same as [`Series::len`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3]);
    /// assert_eq!(s.count(), 3);
    /// ```
    #[must_use]
    pub fn count(&self) -> usize {
        self.len()
    }

    /// Count of non-null elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    /// assert_eq!(s.count_non_null(), 2);
    /// ```
    #[must_use]
    pub fn count_non_null(&self) -> usize {
        self.len() - self.data.null_count()
    }

    /// Sample standard deviation (n-1 divisor). Returns `f64::NAN` if fewer
    /// than 2 non-null values.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    /// let stddev = s.std().unwrap();
    /// assert!(stddev > 0.0);
    /// ```
    pub fn std(&self) -> Result<f64, RusticFramesError> {
        let (variance, count) = self.variance_sum()?;
        if count < 2 {
            return Ok(f64::NAN);
        }
        Ok((variance / (count - 1) as f64).sqrt())
    }

    /// Sample variance (n-1 divisor). Returns `f64::NAN` if fewer than
    /// 2 non-null values.
    ///
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![2.0, 4.0, 6.0]);
    /// assert!(s.var().unwrap() > 0.0);
    /// ```
    pub fn var(&self) -> Result<f64, RusticFramesError> {
        let (variance, count) = self.variance_sum()?;
        if count < 2 {
            return Ok(f64::NAN);
        }
        Ok(variance / (count - 1) as f64)
    }

    // Computes the sum of squared deviations from the mean for variance/std
    // using a single-pass Welford accumulation: count, mean, and M2 are
    // updated together, so the column is traversed only once (instead of
    // once for mean and again for squared deviations) and the running mean
    // improves numerical stability.
    fn variance_sum(&self) -> Result<(f64, usize), RusticFramesError> {
        if self.count_non_null() < 2 {
            return Ok((0.0, 0));
        }
        macro_rules! welford {
            ($array_ty:ty) => {{
                let arr = self
                    .as_primitive::<$array_ty>()
                    .ok_or_else(|| expected_array(stringify!($array_ty)))?;
                #[cfg(feature = "rayon")]
                {
                    if let Some(partial) = par_welford(arr) {
                        return Ok(partial);
                    }
                }
                let mut count = 0usize;
                let mut mean = 0.0f64;
                let mut m2 = 0.0f64;
                for i in 0..arr.len() {
                    if arr.is_valid(i) {
                        let x = arr.value(i) as f64;
                        count += 1;
                        let delta = x - mean;
                        mean += delta / count as f64;
                        m2 += delta * (x - mean);
                    }
                }
                Ok((m2, count))
            }};
        }
        match self.dtype() {
            DataType::Int32 => welford!(arrow::array::Int32Array),
            DataType::Int64 => welford!(arrow::array::Int64Array),
            DataType::Float32 => welford!(arrow::array::Float32Array),
            DataType::Float64 => {
                let arr = self
                    .as_primitive::<arrow::array::Float64Array>()
                    .ok_or_else(|| expected_array("Float64Array"))?;
                welford_f64_impl(arr)
            }
            _ => Err(RusticFramesError::OperationNotSupported(format!(
                "std/var not supported for {:?}",
                self.dtype()
            ))),
        }
    }
}

// Single-pass Welford accumulation for Float64 columns. Large columns take
// the parallel path when the `rayon` feature is enabled; null-free columns
// take the SIMD fast path (chunked partial accumulators merged afterwards)
// when the `simd` feature is enabled.
fn welford_f64_impl(arr: &arrow::array::Float64Array) -> Result<(f64, usize), RusticFramesError> {
    #[cfg(feature = "rayon")]
    {
        if let Some(partial) = par_welford(arr) {
            return Ok(partial);
        }
    }
    if arr.null_count() == 0 {
        #[cfg(feature = "simd")]
        {
            return Ok(simd_f64_welford(arr.values()));
        }
        #[cfg(not(feature = "simd"))]
        {
            let mut count = 0usize;
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            for &x in arr.values() {
                count += 1;
                let delta = x - mean;
                mean += delta / count as f64;
                m2 += delta * (x - mean);
            }
            return Ok((m2, count));
        }
    }
    let mut count = 0usize;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    for i in 0..arr.len() {
        if arr.is_valid(i) {
            let x = arr.value(i);
            count += 1;
            let delta = x - mean;
            mean += delta / count as f64;
            m2 += delta * (x - mean);
        }
    }
    Ok((m2, count))
}

#[cfg(feature = "simd")]
fn simd_f64_welford(values: &[f64]) -> (f64, usize) {
    use wide::f64x4;

    const LANES: usize = 4;
    let len = values.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;

    // One partial Welford accumulator per lane.
    let mut count = f64x4::splat(0.0);
    let mut mean = f64x4::splat(0.0);
    let mut m2 = f64x4::splat(0.0);
    for i in 0..num_chunks {
        let offset = i * LANES;
        let x = f64x4::from(&values[offset..offset + LANES]);
        count += f64x4::splat(1.0);
        let delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
    }

    // Merge the lane accumulators (parallel-Welford merge, Chan et al.).
    let counts: [f64; LANES] = count.into();
    let means: [f64; LANES] = mean.into();
    let m2s: [f64; LANES] = m2.into();
    let mut total_count = 0usize;
    let mut total_mean = 0.0f64;
    let mut total_m2 = 0.0f64;
    for l in 0..LANES {
        let lane_count = counts[l] as usize;
        if lane_count == 0 {
            continue;
        }
        let delta = means[l] - total_mean;
        let new_count = total_count + lane_count;
        total_mean += delta * lane_count as f64 / new_count as f64;
        total_m2 +=
            m2s[l] + delta * delta * total_count as f64 * lane_count as f64 / new_count as f64;
        total_count = new_count;
    }

    for &x in &values[remainder_start..] {
        total_count += 1;
        let delta = x - total_mean;
        total_mean += delta / total_count as f64;
        total_m2 += delta * (x - total_mean);
    }

    (total_m2, total_count)
}

// Sum of a Float64 column. Large columns take the parallel path when the
// `rayon` feature is enabled; null-free columns take the SIMD fast path
// when the `simd` feature is enabled; otherwise the scalar loop runs.
fn sum_f64_impl(arr: &arrow::array::Float64Array) -> f64 {
    #[cfg(feature = "rayon")]
    {
        if let Some(sum) = par_sum_f64(arr) {
            return sum;
        }
    }
    if arr.null_count() == 0 {
        #[cfg(feature = "simd")]
        {
            return simd_f64_sum(arr.values());
        }
        #[cfg(not(feature = "simd"))]
        {
            return arr.values().iter().sum();
        }
    }
    let mut sum: f64 = 0.0;
    for i in 0..arr.len() {
        if arr.is_valid(i) {
            sum += arr.value(i);
        }
    }
    sum
}

// Minimum (is_max = false) or maximum (is_max = true) of a Float64 column,
// skipping NaN values. Large columns take the parallel path when the
// `rayon` feature is enabled; null-free columns take the SIMD fast path
// when the `simd` feature is enabled.
fn minmax_f64_impl(arr: &arrow::array::Float64Array, is_max: bool) -> Option<f64> {
    #[cfg(feature = "rayon")]
    {
        if let Some(best) = par_minmax(arr, &|v: f64| v.is_nan(), is_max) {
            return best;
        }
    }
    #[cfg(feature = "simd")]
    {
        if arr.null_count() == 0 {
            return simd_f64_minmax(arr.values(), is_max);
        }
    }
    minmax_range(arr, 0..arr.len(), &|v: f64| v.is_nan(), is_max)
}

// Parallel Welford accumulation: each chunk computes a partial
// (count, mean, M2) triple, which are merged sequentially afterwards
// (parallel-Welford merge, Chan et al.). Returns `None` when the column is
// shorter than `PAR_MIN_LEN`, signalling the caller to use the scalar path.
#[cfg(feature = "rayon")]
fn par_welford<T>(arr: &arrow::array::PrimitiveArray<T>) -> Option<(f64, usize)>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: Copy + ToF64,
{
    use rayon::prelude::*;
    if arr.len() < crate::utils::PAR_MIN_LEN {
        return None;
    }
    let chunk = |range: std::ops::Range<usize>| -> (usize, f64, f64) {
        let mut count = 0usize;
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for i in range {
            if arr.is_valid(i) {
                let x = arr.value(i).to_f64();
                count += 1;
                let delta = x - mean;
                mean += delta / count as f64;
                m2 += delta * (x - mean);
            }
        }
        (count, mean, m2)
    };
    let num_chunks = arr.len().div_ceil(1024);
    let partials: Vec<(usize, f64, f64)> = (0..num_chunks)
        .into_par_iter()
        .map(|c| {
            let start = c * 1024;
            let end = ((c + 1) * 1024).min(arr.len());
            chunk(start..end)
        })
        .collect();
    let mut total_count = 0usize;
    let mut total_mean = 0.0f64;
    let mut total_m2 = 0.0f64;
    for (count, mean, m2) in partials {
        if count == 0 {
            continue;
        }
        let delta = mean - total_mean;
        let new_count = total_count + count;
        total_mean += delta * count as f64 / new_count as f64;
        total_m2 += m2 + delta * delta * total_count as f64 * count as f64 / new_count as f64;
        total_count = new_count;
    }
    Some((total_m2, total_count))
}

#[cfg(feature = "simd")]
fn simd_f64_sum(values: &[f64]) -> f64 {
    use wide::f64x4;

    const LANES: usize = 4;
    let len = values.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;

    let mut acc = f64x4::splat(0.0);
    for i in 0..num_chunks {
        let offset = i * LANES;
        acc += f64x4::from(&values[offset..offset + LANES]);
    }
    let mut sum = acc.reduce_add();
    for &v in &values[remainder_start..] {
        sum += v;
    }
    sum
}

#[cfg(feature = "simd")]
fn simd_f64_minmax(values: &[f64], is_max: bool) -> Option<f64> {
    use wide::f64x4;

    const LANES: usize = 4;
    let len = values.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;
    // NaN lanes are replaced with the identity for the direction being
    // computed, which preserves the documented NaN-skipping semantics.
    let sentinel = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };

    let mut best = f64x4::splat(sentinel);
    let mut has_valid = false;
    for i in 0..num_chunks {
        let offset = i * LANES;
        let v = f64x4::from(&values[offset..offset + LANES]);
        let nan_mask = v.is_nan().to_bits();
        if !nan_mask.all() {
            has_valid = true;
            let clean = nan_mask.select(f64x4::splat(sentinel), v);
            best = if is_max {
                f64x4::max(best, clean)
            } else {
                f64x4::min(best, clean)
            };
        }
    }

    let best_arr: [f64; LANES] = best.into();
    let mut m = if is_max {
        best_arr.into_iter().fold(f64::NEG_INFINITY, f64::max)
    } else {
        best_arr.into_iter().fold(f64::INFINITY, f64::min)
    };

    for &v in &values[remainder_start..] {
        if v.is_nan() {
            continue;
        }
        has_valid = true;
        m = if is_max { m.max(v) } else { m.min(v) };
    }

    has_valid.then_some(m)
}
