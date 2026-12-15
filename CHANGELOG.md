# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `Series::and`, `Series::or` and `Series::not` combine boolean masks with three-valued (Kleene) logic.
- `Series::is_in`, like pandas `isin`: a null-free boolean mask; numbers of any width compare by exact value, and NaN matches NaN.
- `read_parquet_columns` reads only the listed columns of a Parquet file.
- `DataFrame::concat` stacks frames with the same column names and types vertically.
- Multi-column operations: `DataFrame::group_by_columns`, `join_inner_on`/`join_left_on`/`join_outer_on`, `sort_by_columns`, and `top_k` (the first `k` rows of that order).
- Column expressions evaluated eagerly: `Expr` built with `col`, `lit`, `lit_date` and `alias`, arithmetic (`+ - * % /`, with lossless literal coercion and pandas true division for `/`), comparisons (`eq`, `neq`, `lt`, `lt_eq`, `gt`, `gt_eq`, `between`), `and`/`or`/`not`, `is_in`, `is_null`/`is_not_null` and `starts_with`; run them with `Expr::evaluate`, `DataFrame::filter`, `DataFrame::with_columns` and `DataFrame::select`.
- Lazy queries: `DataFrame::lazy` and `scan_parquet` start a `LazyFrame`, which records `filter`, `select`, `with_columns`, `group_by`/`group_by_columns`/`group_by_with` (a `LazyGroupBy` with `agg`, `count`, `sum`, `sum_with`, `mean`, `mean_with`, `min`, `max`), `sort_by*`, `sort_by_columns*`, `top_k*`, `head`, the inner/left/outer joins (`join_*`, `join_*_on`, `join_*_with`) and `LazyFrame::concat` as a plan, under the eager names and arguments. `collect` runs it and returns the eager chain's result bit for bit (but for the float sums and means of a group-by that streams, see the streaming entry below), after checking the whole plan on zero-row copies of its sources so that a mistake fails before any data is processed; `schema` gives the result's names and dtypes without running it; `explain` prints the plan as built. `scan_parquet` reads the footer when called and the rows on each `collect`. There is no `scan_csv` (use `read_csv(path)?.lazy()`).
- Query optimizer for lazy plans, with `OptimizeOptions` (`projection_pushdown`, `predicate_pushdown`, `filter_merge`, `top_k`; `new()`/`default()` turn every rewrite on, `none()` turns them all off, one `const` builder per field), `LazyFrame::collect_with(options)`, and `LazyFrame::explain_optimized`/`explain_optimized_with(options)`, which print the plan that runs in `explain`'s format (`TOP_K 10 BY [revenue DESC]`, `SCAN PARQUET "lineitem.parquet" [l_orderkey, l_shipdate]`). The rewrites: only the needed columns are carried and read, and unused infallible `select`/`with_columns` expressions are dropped; filters move toward the sources through `select`, `with_columns`, sorts, other filters, the matching side of an inner join and the left side of a left join, every input of `concat` and non-float group-by keys; adjacent filters merge into one; `sort` + `head` becomes `top_k`. No rewrite changes a result (bit for bit) or adds, removes or reorders a value-dependent error such as overflow or division by zero.
- Streaming execution: `LazyFrame::collect` runs each chain of filters, `select`s and `with_columns` over one source (a Parquet scan, a frame, or the result of a step that needs its whole input) as a pipeline when it has a filter or ends in a group-by. The source is cut into morsels of 65,536 rows that go through the chain in parallel (current `rayon` pool; the same code runs on the calling thread without the feature), a Parquet file is decoded a chunk of row groups at a time, and the steps of a chain are never materialized over the whole input; a filtered scan never holds the rows it drops. Morsels run a window at a time (a Parquet chunk, or 1,048,576 rows of a frame) and their results are appended in order as they finish, so they are not all alive at once. A chain without a filter that does not end in a group-by runs as before, and joins, sorts, top-k, `head` and `concat` still run over their whole collected input. `OptimizeOptions::streaming` (default on; one `const` builder) turns it off: `OptimizeOptions::new().streaming(false)` gives the eager path. It is not a rewrite, so `OptimizeOptions::none()` keeps it on. Streaming changes no error (when a morsel fails the chain runs again without streaming, so the error is the eager chain's) and no result but the float sums and means of group-bys, below; one error it avoids: a `Utf8` column of a Parquet file holding more than 2 GiB of text cannot be read whole (its `i32` offsets overflow), so without streaming the scan fails with an Arrow error, while streamed it is decoded a chunk at a time and the query succeeds when each chunk and the rows the chain keeps fit (under 2 GiB of text); when they do not, the chain runs again without streaming and fails with that same error.
- Streaming group-by: a chain that ends in a group-by aggregates each morsel on its own and merges the partial aggregates in morsel order. Groups, their order, keys, names, dtypes, counts, integer sums, minima, maxima and errors are the eager ones. Float sums and means add the floats of each morsel in row order and then the morsels' sums in order, where the eager group-by adds a group's values in row order, so they may be rounded differently from the eager chain's: usually only the last digits, but more when values cancel or overflow (`[1e16, 1.0, 1.0, -1e16]` cut after its first row sums to `0.0` eagerly and `2.0` streamed), and the mean of an `Int64` column with values above 2^53 is accumulated in `f64` per morsel. The result depends on where the morsels begin, so on the rows the group-by's input has (a rewrite that moves a filter below a join, sort or concat under the group-by can change it), but never on the number of threads, on `rayon` or on the order in which morsels finish. `OptimizeOptions::streaming(false)` gives the eager bits.
- Parquet reads in parallel with the `rayon` feature: `read_parquet`, `read_parquet_columns` and the `scan_parquet` collect decode each root column on its own task, with its own reader (for files of at least 16,384 rows and several columns; the result and the error are those of a single reader).
- Filtering inside the Parquet reader: when a streamed filter right above `SCAN PARQUET` dropped most rows of a chunk in runs of at least one morsel (as a filter on the column a file is sorted by does), the next chunks decode the filter's columns first and the others only for the rows it keeps, skipping pages that hold none. The morsels, and so the results, are unchanged. A page that holds only dropped rows may therefore not be decoded, so a corrupt page there may not fail the query. That holds only for a chunk read filter-first (never the first two chunks), for a page of a column the filter does not read, and when the page header is intact.
- `DataFrame::head`: the first `n` rows (all of them when `n` is at least the row count), like pandas `head`; the arrays are sliced, not copied.
- `GroupedDataFrame::agg` and `AggExpr` (`count`, `sum`, `sum_with`, `mean`, `mean_with`, `min`, `max`, `alias`): several aggregations in one frame, the keys then one column per aggregate, each the same column as the single method of the same name.
- `Display` for `Expr` and `AggExpr`, as `explain` prints them: `price * (1.0 - disc) AS revenue`, `mode in ('MAIL', 'SHIP')`, `sum(v, skipna=false)`. Result names are unchanged.
- `ScalarValue`: a typed aggregate result (`Null`, every integer width, `Float32`/`Float64`, `Date32`/`Date64`, `Timestamp` with unit and timezone) with `is_null`, `as_f64`, `as_i64`, `as_u64` (lossless above `i64::MAX`; `None` for negative values, floats and `Null`), `data_type` and `Display`. `From` builds it from every primitive integer and float type (`ScalarValue::from(3u8)` is `UInt8(3)`).
- `ScalarValue` (owned or borrowed) is a comparison operand: `s.equal(&s.max()?)` compares in the value's own type, so a `UInt64` above 2^53 stays exact. A value of another type, or `ScalarValue::Null`, is an error.
- `DataFrame::join_inner_with`, `join_left_with`, `join_outer_with` and `JoinOptions` (`nulls_equal`, `nan_is_null`): `nulls_equal(false)` makes null keys match nothing, `nan_is_null(false)` makes NaN a value that matches only NaN. The defaults are pandas `merge`.
- `DataFrame::sort_by_columns_with`, `DataFrame::top_k_with` and `SortOptions` (`nulls_last`, `nan_is_null`): missing values first instead of last, and NaN sorted as a number above `+inf` instead of as null. The defaults are pandas' behaviour.
- `DataFrame::group_by_with` and `GroupByOptions` (`dropna`, `nan_is_null`): `dropna(true)` drops rows with a missing key in any key column, like pandas' default; `nan_is_null(false)` makes NaN a key value of its own (after every number, before the null group).
- `AggOptions` (`skipna`, default `true` like pandas) with `Series::sum_with`, `mean_with`, `std_with`, `var_with` and `GroupedDataFrame::sum_with`, `mean_with`: `skipna(false)` lets NaN propagate, as in Arrow.
- The options structs (`SortOptions`, `JoinOptions`, `GroupByOptions`, `AggOptions`) are built with `new()` (the pandas defaults, same as `default()`) and one `const` method per field, e.g. `SortOptions::new().nulls_last(false)`, so they can be constants. They are `#[non_exhaustive]`: struct literals do not compile outside the crate, and new options can be added without breaking callers. They implement `PartialEq`, `Eq` and `Hash`; the fields stay public for reading.
- `Series::sum`, `mean`, `std` and `var` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added). Integer sums are exact: accumulated in 128 bits and returned as an `Int64` or `UInt64` `ScalarValue` (see Changed), with `ArithmeticOverflow` instead of wrapping when the total leaves that type (pandas wraps). `mean` divides the exact sum once; `std` and `var` convert each value to `f64` for the deviations, as pandas does. The SIMD kernels stay bit-identical across levels.
- `Series::min` and `Series::max` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added), compared exactly in the column's type.
- `GroupedDataFrame::sum` and `GroupedDataFrame::mean` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added); `mean` returns `Float64`.
- `sort_by*`, `sort_by_columns*` and `top_k*` accept every integer width (`Int8`, `Int16`, `UInt8`, `UInt16`, `UInt32`, `UInt64` added).
- `Int64` support in element-wise arithmetic (`add`/`subtract`/`multiply`/`divide`/`modulo`), and `Float32` for every operation but `modulo`.
- New `rayon` feature: multithreaded kernels.
- Runtime CPU dispatch (`simd` feature): aggregation and arithmetic kernels are compiled for SSE2, SSE4.2, AVX2 and AVX-512 and the best supported level is chosen at first use. `simd_level()` reports it; `RUSTICFRAMES_SIMD` caps it.
- Parallel `sum` and `mean` for numeric columns longer than 65 536 elements (`rayon` feature).
- Parallel `min`/`max` for all supported numeric and date types, with deterministic NaN-skipping semantics (`rayon` feature).
- Parallel `std`/`var` (`rayon` feature).
- Parallel group-by aggregations (`count`/`sum`/`mean`/`min`/`max`) for tables with at least 1024 groups, preserving deterministic key order (`rayon` feature).
- Parallel left-side scan in joins for left sides longer than 65 536 rows, preserving left-row output order (`rayon` feature).
- Parallel sort for key sets longer than 65 536 elements (`rayon` feature).
- Parallel numeric key extraction for columns longer than 65 536 elements (`rayon` feature).
- SIMD-accelerated arithmetic extended to null-free `Float32` columns (previously `Float64` only).
- SIMD-accelerated `add`/`subtract` for null-free `Int32` and `Int64` columns, with per-lane overflow detection.
- SIMD float arithmetic now also handles columns with nulls (validity handled per lane).
- SIMD-accelerated `sum`, `min`, and `max` on null-free `Float64` columns.
- SIMD-accelerated `std` and `var` on null-free `Float64` columns.

### Changed

- **Breaking:** `DataFrame::select(name)`, which returns one column, is now `DataFrame::column(name)`; `select` builds a new frame from expressions or column names (`SelectItem`), on `DataFrame` and `LazyFrame`; an empty list needs its type (`Vec::<Expr>::new()`).
- **Breaking:** `GroupedDataFrame::sum` keeps the integer family: signed integer columns give an `Int64` column and unsigned ones a `UInt64` column, summed exactly (previously `Float64`, rounded above 2^53); `Float32` columns give `Float32` (pandas groupby keeps float32) and `Float64` stays `Float64`. A group total outside the result type returns `ArithmeticOverflow` (pandas wraps). Groups without a valid value still sum to 0 and `mean` still returns `Float64`.
- **Breaking:** `Series::min` and `Series::max` return `Result<ScalarValue, _>` instead of `Option<f64>`. The value keeps the column's type (every integer width, `Float32`/`Float64`, `Date32`/`Date64`, `Timestamp` with its unit and timezone), as in pandas, so `Int64`/`UInt64` values above 2^53 are exact; an empty or all-null column gives `ScalarValue::Null`. NaN is still ignored.
- **Breaking:** `Series::sum` returns `Result<ScalarValue, _>` instead of `f64`. Signed integer columns sum to an exact `Int64` and unsigned ones to an exact `UInt64` (pandas also promotes small integers to int64/uint64), `Float32` to `Float32` and `Float64` to `Float64`; an empty or all-null column sums to zero. A total outside the result type returns `ArithmeticOverflow` (pandas wraps; `Series` arithmetic also errors). `mean`, `std` and `var` still return `f64`.
- **Breaking:** `Series::sum`, `mean`, `std`, `var` and `GroupedDataFrame::sum`, `mean` skip NaN in float columns like a null, as pandas does by default (`skipna=True`); previously NaN propagated. A column or group with only nulls and NaN sums to 0 and has a NaN mean; NaN counts neither for the mean nor for the n-1 divisor of `std`/`var`. A float sum starts from `+0.0`, so `[-0.0]` and `[-0.0, NaN]` sum to `+0.0`, as in pandas. The `*_with` methods with `AggOptions::new().skipna(false)` keep the old propagation. Results are bit-identical to the same column with its NaN made null.
- **Breaking:** join and group-by keys are exact: integers, dates and timestamps no longer go through `f64`, so values above 2^53 (large IDs, nanosecond timestamps) stay distinct. Numbers of any width still match by value (`Int32 1`, `Int64 1`, `Float64 1.0`).
- **Breaking:** join keys must share a domain (strings, numbers, booleans, or one temporal type and unit); a boolean no longer matches `0`/`1` and a `Date32` no longer matches a `Timestamp`. Other combinations return `TypeMismatch`.
- **Breaking:** `GroupedDataFrame::min` and `max` keep the column's type (dates stay dates, `Int64` stays exact) and give null for a group without a valid value, instead of a `Float64` column with NaN; `count` is an `Int64` column.
- `LazyFrame::collect` optimizes the plan by default (same result and errors; `collect_with(OptimizeOptions::none())` runs it as built), and plans over `scan_parquet` decode only the columns the query needs. A corrupt chunk in a column the query does not read therefore no longer fails it; a file whose schema changed since `scan_parquet` still gives `SchemaMismatch`.
- Sorting (`sort_by*`, `top_k`) puts missing values last in both directions, like pandas' `na_position="last"`; NaN in float columns counts as missing, like null.
- Sorting treats `-0.0` and `0.0` as equal (ties keep row order), like pandas.
- `Series` comparisons (`greater_than`, `less_than`, `equal`, `not_equal`, `greater_than_or_equal`, `less_than_or_equal`) follow pandas on float columns: every comparison with NaN is `false` except `not_equal`, and `-0.0` equals `0.0`. Previously Arrow's total order made `NaN > 1` and `NaN == NaN` true and `-0.0 < 0.0`. Expressions share the same code.
- Joins match a missing key with a missing key on the other side, like pandas `merge` (null with null; null and NaN are one missing value in float columns), per key column in multi-key joins. Previously null keys matched nothing.
- `group_by` and `group_by_columns` keep missing keys as a group, ordered last with a null key, like pandas `groupby(dropna=False)`; null and NaN are one missing value in float columns. Previously null-key rows were dropped and NaN was its own group.
- `simd` and `rayon` are now enabled by default; the `wide` dependency is gone.
- Aggregations, arithmetic and their parallel versions give bit-identical results across SIMD levels, feature sets and thread counts.
- `std`/`var` use a two-pass algorithm (mean, then squared deviations), like pandas, instead of Welford.
- `Series::min`/`max` and `Display` handle every timestamp unit, with or without a timezone.
- Arithmetic writes results straight into the output buffer (no per-row builder), 4x to 27x faster on 1M rows; aggregations with nulls 2x to 5x faster.
- A zero divisor in a null row no longer triggers the error-search path.
- Joins keep their hash map in a few flat vectors instead of one vector per distinct key, build it on the shorter side of inner and left joins, and number dense integer key pairs of multi-key joins without hashing; output rows and their order are unchanged. Joining a few thousand rows against TPC-H SF1 `orders` (1.5M rows) went from about 280 ms to 5-15 ms.
- `group_by` on an integer or temporal key whose values span at most twice the row count numbers the groups through a direct-index table instead of a hash map (TPC-H q18's group-by of 6M rows: 161 to 51 ms).
- `is_in` on strings compares bytes and writes a bit-packed mask, in parallel with `rayon` (6M rows: 99 to 6 ms).
- Row selection (`filter`, `filter_by_mask`, sorts, joins) takes the columns in parallel with `rayon`, and filtering uses Arrow's filter kernel.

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
