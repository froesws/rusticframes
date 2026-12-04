# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `ScalarValue`: a typed aggregate result (`Null`, every integer width, `Float32`/`Float64`, `Date32`/`Date64`, `Timestamp` with unit and timezone) with `is_null`, `as_f64`, `as_i64`, `data_type` and `Display`.
- `DataFrame::join_inner_with`, `join_left_with`, `join_outer_with` and `JoinOptions { nulls_equal, nan_is_null }`: `nulls_equal: false` makes null keys match nothing, `nan_is_null: false` makes NaN a value that matches only NaN. The defaults are pandas `merge`.
- `DataFrame::sort_by_columns_with`, `DataFrame::top_k_with` and `SortOptions { nulls_last, nan_is_null }`: missing values first instead of last, and NaN sorted as a number above `+inf` instead of as null. The defaults are pandas' behaviour.
- `DataFrame::group_by_with` and `GroupByOptions { dropna, nan_is_null }`: `dropna: true` drops rows with a missing key in any key column, like pandas' default; `nan_is_null: false` makes NaN a key value of its own (after every number, before the null group).
- `Series::sum` and `Series::mean` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added). Sums are exact and never wrap (pandas wraps `int64`/`uint64` totals past their range) and are rounded to `f64` once at the end; the SIMD kernels stay bit-identical across levels.
- `Series::min` and `Series::max` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added), compared exactly in the column's type.
- `GroupedDataFrame::sum` and `GroupedDataFrame::mean` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added); `mean` returns `Float64`.
- `sort_by*`, `sort_by_columns*` and `top_k*` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added).
- `Int64` support in element-wise arithmetic (`add`/`subtract`/`multiply`/`divide`/`modulo`).
- New `rayon` feature: multithreaded kernels.
- Runtime CPU dispatch (`simd` feature): aggregation and arithmetic kernels are compiled for SSE2, SSE4.2, AVX2 and AVX-512 and the best supported level is chosen at first use. `simd_level()` reports it; `RUSTICFRAMES_SIMD` caps it.

### Changed

- **Breaking:** `GroupedDataFrame::sum` keeps the integer family: signed integer columns give an `Int64` column and unsigned ones a `UInt64` column, summed exactly (previously `Float64`, rounded above 2^53); `Float32` columns give `Float32` (pandas groupby keeps float32) and `Float64` stays `Float64`. A group total outside the result type returns `ArithmeticOverflow` (pandas wraps). Groups without a valid value still sum to 0 and `mean` still returns `Float64`.
- **Breaking:** `Series::min` and `Series::max` return `Result<ScalarValue, _>` instead of `Option<f64>`. The value keeps the column's type (every integer width, `Float32`/`Float64`, `Date32`/`Date64`, `Timestamp` with its unit and timezone), as in pandas, so `Int64`/`UInt64` values above 2^53 are exact; an empty or all-null column gives `ScalarValue::Null`. NaN is still ignored.
- **Breaking:** `Series::sum` returns `Result<ScalarValue, _>` instead of `f64`. Signed integer columns sum to an exact `Int64` and unsigned ones to an exact `UInt64` (pandas also promotes small integers to int64/uint64), `Float32` to `Float32` and `Float64` to `Float64`; an empty or all-null column sums to zero. A total outside the result type returns `ArithmeticOverflow` (pandas wraps; `Series` arithmetic also errors). `mean`, `std` and `var` still return `f64` and do not change.
- Sorting (`sort_by*`, `top_k`) puts missing values last in both directions, like pandas' `na_position="last"`; NaN in float columns counts as missing, like null.
- Sorting treats `-0.0` and `0.0` as equal (ties keep row order), like pandas.
- `Series` comparisons (`greater_than`, `less_than`, `equal`, `not_equal`, `greater_than_or_equal`, `less_than_or_equal`) follow pandas on float columns: every comparison with NaN is `false` except `not_equal`, and `-0.0` equals `0.0`. Previously Arrow's total order made `NaN > 1` and `NaN == NaN` true and `-0.0 < 0.0`. Expressions share the same code.
- Joins match a missing key with a missing key on the other side, like pandas `merge` (null with null; null and NaN are one missing value in float columns), per key column in multi-key joins. Previously null keys matched nothing.
- `group_by` and `group_by_columns` keep missing keys as a group, ordered last with a null key, like pandas `groupby(dropna=False)`; null and NaN are one missing value in float columns. Previously null-key rows were dropped and NaN was its own group.
- `simd` and `rayon` are now enabled by default; the `wide` dependency is gone.
- Aggregations, arithmetic and their parallel versions give bit-identical results across SIMD levels, feature sets and thread counts.
- `std`/`var` use a two-pass algorithm (mean, then squared deviations), like pandas, instead of Welford.
- Arithmetic writes results straight into the output buffer (no per-row builder), 4x to 27x faster on 1M rows; aggregations with nulls 2x to 5x faster.
- A zero divisor in a null row no longer triggers the error-search path.

### Changed

- Parallel `sum` for `Int32`/`Int64`/`Float32`/`Float64` columns longer than 65 536 elements (`rayon` feature).
- Parallel `min`/`max` for all supported numeric and date types, with deterministic NaN-skipping semantics (`rayon` feature).
- Parallel `std`/`var` via chunked Welford accumulation with a sequential merge (`rayon` feature).
- Parallel group-by aggregations (`count`/`sum`/`mean`/`min`/`max`) for tables with at least 1024 groups, preserving deterministic key order (`rayon` feature).
- Parallel left-side scan in joins for left sides longer than 65 536 rows, preserving left-row output order (`rayon` feature).
- Parallel sort for key sets longer than 65 536 elements (`rayon` feature).
- Parallel numeric key extraction for columns longer than 65 536 elements (`rayon` feature).

- SIMD-accelerated arithmetic extended to null-free `Float32` columns (previously `Float64` only).
- SIMD-accelerated `add`/`subtract` for null-free `Int32` and `Int64` columns, with per-lane overflow detection.
- SIMD float arithmetic now also handles columns with nulls (validity handled per lane).
- SIMD-accelerated `sum`, `min`, and `max` on null-free `Float64` columns.
- SIMD-accelerated `std` and `var` on null-free `Float64` columns (chunked Welford accumulation with a parallel merge).
- Vectorized `Float64` key extraction for joins and group-by (null-free columns).

### Planned

- **GPU support (exploratory)** — evaluate offloading compute-heavy kernels to the GPU.

## [0.1.0] - 2026-09-10

Initial release.

### Added

- `Series`: named, typed columns backed by Apache Arrow arrays, with `Display`, configurable date formats, and zero-copy slicing.
- `DataFrame`: column management, row access, rename, and pretty-printing.
- Arithmetic: `add`, `subtract`, `multiply`, `divide`, and `modulo` for `Int32`/`Float64`, with an optional SIMD fast path for null-free `Float64` columns (`simd` feature).
- Aggregations: `sum`, `mean`, `min`, `max`, `count`, `std`, and `var`.
- Comparisons: `greater_than`, `less_than`, `equal`, `not_equal`, `greater_than_or_equal`, and `less_than_or_equal`, including textual comparison.
- Null handling: `is_null`, `is_not_null`, `fill_null`, and `drop_null`.
- DataFrame operations: `filter_by_mask`, `sort_by`, `shuffle`, `group_by` (count/sum/mean/min/max), and inner/left/outer joins.
- I/O: CSV and Parquet read/write with schema inference.
- Dates: `Date32`, `Date64`, and all timestamp units, with strict validation and configurable display formats.
