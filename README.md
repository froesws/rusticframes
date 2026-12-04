# RusticFrames — Rust DataFrame Library

A lightweight, Arrow-backed DataFrame library for Rust. Built on Apache Arrow for zero-copy interoperability.

```toml
[dependencies]
rusticframes = { path = "." }
```

## Features

Both features are enabled by default.

| Feature | Description |
|---|---|
| `simd` | Runtime CPU dispatch: `sum`/`mean`/`min`/`max`/`std`/`var` and `add`/`subtract`/`multiply`/`divide`/`modulo` run in kernels compiled for SSE2, SSE4.2, AVX2 and AVX-512, and the best one the CPU supports is picked at first use. No extra dependency. |
| `rayon` | Multithreaded kernels (via the `rayon` crate): aggregations, arithmetic, group-by aggregations, join left-side scans, sorting, and numeric key extraction, for inputs above 65 536 elements (or 1024 groups). Smaller inputs use the sequential paths. |

Results are bit-for-bit identical with any combination of features, any
SIMD level and any number of threads. `rusticframes::simd_level()` reports
the level in use; the `RUSTICFRAMES_SIMD` environment variable (`sse2`,
`sse4.2`, `avx2`, `avx512`) caps it, e.g. to compare levels in benchmarks.
Binaries built for generic x86-64 still use AVX2/AVX-512 when available, so
`-C target-cpu=native` is not needed.

```toml
# Minimal build: baseline SSE2 kernels, single-threaded.
rusticframes = { path = ".", default-features = false }
```

## Quick Start

```rust
use rusticframes::{DataFrame, Series};

// Create columns
let name   = Series::from("name",    vec!["Alice", "Bob", "Carol"]);
let age    = Series::from("age",     vec![25i32, 30, 28]);
let salary = Series::from("salary",  vec![75000i32, 82000, 91000]);

// Build a DataFrame
let df = DataFrame::new(vec![name, age, salary]).unwrap();
println!("{}", df);
// ┌─------──---──----───┐
// │  name  │ age │ salary │
// ├─------──---──----───┤
// │ Alice  │ 25  │ 75000  │
// │ Bob    │ 30  │ 82000  │
// │ Carol  │ 28  │ 91000  │
// └─------──---──----───┘
```

## Series — Named, Typed Columns

A `Series` wraps an Apache Arrow array, providing named columns of any supported type.

### Creating a Series

```rust
use rusticframes::Series;

// From Rust vectors
let ages     = Series::from("age",     vec![18i32, 25, 42]);
let names    = Series::from("name",    vec!["Ana", "Bob"]);
let salaries = Series::from("salary",  vec![50000.0f64, 72000.0, 91000.0]);
let flags    = Series::from("active",  vec![true, false, true]);

// With nullable values
let maybe_ages = Series::from("age", vec![Some(18i32), None, Some(42)]);

// From an existing Arrow array
let array = arrow::array::Int32Array::from(vec![1, 2, 3]);
let series = Series::new("nums", std::sync::Arc::new(array));
```

### Inspecting a Series

```rust
let s = Series::from("vals", vec![10i32, 20, 30]);
assert_eq!(s.name(), "vals");
assert_eq!(s.len(), 3);
assert!(s.is_numeric());
assert!(!s.is_empty());
assert_eq!(s.dtype(), &arrow::datatypes::DataType::Int32);
```

### Accessing Values

```rust
let s = Series::from("vals", vec![10, 20, 30]);
assert_eq!(s.value_at(1).unwrap(), "20");

// Slicing
let first_two = s.slice(0, 2).unwrap();
assert_eq!(first_two.len(), 2);
```

### Arithmetic Operations

All element-wise. Nulls propagate — `null + x = null`.

```rust
let a = Series::from("a", vec![10i32, 20, 30]);
let b = Series::from("b", vec![1i32, 2, 3]);

let sum = a.add(&b).unwrap();       // [11, 22, 33]
let diff = a.subtract(&b).unwrap(); // [9, 18, 27]
let prod = a.multiply(&b).unwrap(); // [10, 40, 90]
let quot = a.divide(&b).unwrap();   // [10, 10, 10]
let rem  = a.modulo(&b).unwrap();   // [0, 0, 0]
```

### Comparisons

Returns a boolean `Series` usable as a filter mask.

```rust
use rusticframes::{Numeric, Series};

let ages = Series::from("age", vec![18i32, 25, 42, 65]);
let mask = ages.greater_than(Numeric::int32(40)).unwrap();
// mask = [false, false, true, true]
```

An aggregate result (`ScalarValue`) is a comparison operand too, compared
in its own type: `ages.equal(&ages.max().unwrap())` marks the oldest.

### Null Handling

```rust
let s = Series::from("vals", vec![Some(10i32), None, Some(30)]);

let null_map = s.is_null().unwrap();    // [false, true, false]
let not_null = s.is_not_null().unwrap(); // [true, false, true]

let cleaned = s.drop_null().unwrap();  // [10, 30]
assert_eq!(cleaned.len(), 2);
```

### Aggregation

All aggregation ignores null values, and NaN in float columns is skipped
like a null, as in pandas' default `skipna=True`. `sum()` of an empty
column, or one with only nulls and NaN, is 0; `mean()` is then `NaN`, and
`std()`/`var()` are `NaN` with fewer than 2 values left. `sum_with`,
`mean_with`, `std_with` and `var_with` take an `AggOptions`:
`AggOptions::new().skipna(false)` lets NaN propagate instead, as in Arrow.
`sum`/`mean`/`std`/`var` accept every integer width, `Float32` and
`Float64`.

```rust
let s = Series::from("vals", vec![10i32, 20, 30, 40]);

s.sum().unwrap();                               // ScalarValue::Int64(100), exact
s.mean().unwrap();                              // 25.0
s.min().unwrap();                               // ScalarValue::Int32(10), the column's type
s.max().unwrap();                               // ScalarValue::Int32(40) (ScalarValue::Null if empty)
s.count();                                      // 4
s.count_non_null();                              // 4
s.std().unwrap();                               // sample std dev (NaN if < 2 values)
s.var().unwrap();                               // sample variance (NaN if < 2 values)

use rusticframes::AggOptions;
let f = Series::from("f", vec![1.0, f64::NAN, 3.0]);
f.sum().unwrap();                               // ScalarValue::Float64(4.0), NaN skipped
f.sum_with(AggOptions::new().skipna(false)).unwrap(); // ScalarValue::Float64(NaN)
```

## DataFrame — Tabular Data

A `DataFrame` is a collection of `Series` (columns) of equal length with unique names.

### Creating a DataFrame

```rust
use rusticframes::{DataFrame, Series};

let name   = Series::from("name",   vec!["Alice", "Bob"]);
let age    = Series::from("age",    vec![25i32, 30]);
let df = DataFrame::new(vec![name, age]).unwrap();

assert_eq!(df.shape(), (2, 2));
assert_eq!(df.column_names(), vec!["name", "age"]);
```

### Column Access

```rust
// Get a column by name
let age_col = df.select("age").unwrap();
assert_eq!(age_col.name(), "age");

// Iterate columns
for col in df.columns() {
    println!("{}: {:?}", col.name(), col.dtype());
}
```

### Row Access

```rust
let row = df.row(1).unwrap(); // ["Bob", "30"]
let rows = df.rows(&[0, 1]).unwrap();
```

### Column Management

```rust
// Add
let bonus = Series::from("bonus", vec![5000i32, 6000]);
let extended = df.add_column(bonus).unwrap();

// Rename
let renamed = df.rename_column("age", "years").unwrap();

// Remove
let slim = extended.remove_column("bonus").unwrap();
```

### Filtering

```rust
use rusticframes::Numeric;

let ages = df.select("age").unwrap();
let mask = ages.greater_than(Numeric::int32(20)).unwrap();
let adults = df.filter_by_mask(&mask).unwrap();
// Only rows where age > 20
```

### Numeric — Typed Scalar Constructors

The [`Numeric`](https://docs.rs/rusticframes/latest/rusticframes/struct.Numeric.html) struct provides ergonomic constructors for creating typed Arrow scalars used in comparison operations. It is a zero-sized struct that serves as a namespace — prefer `Numeric::int32(5)` over the more verbose `Scalar::new(Int32Array::from(vec![5]))`.

Textual columns can be compared directly against `&str` or `String` — Arrow's `Datum` does not accept strings natively, so comparison methods accept anything implementing the crate's [`IntoDatum`](https://docs.rs/rusticframes/latest/rusticframes/trait.IntoDatum.html) trait instead. Prefer `names.equal("bob")` over the equivalent `names.equal(Numeric::utf8("bob"))`.

| Constructor | Arrow Type |
|---|---|
| `Numeric::int8(v)` | `Int8` |
| `Numeric::int16(v)` | `Int16` |
| `Numeric::int32(v)` | `Int32` |
| `Numeric::int64(v)` | `Int64` |
| `Numeric::uint8(v)` | `UInt8` |
| `Numeric::uint16(v)` | `UInt16` |
| `Numeric::uint32(v)` | `UInt32` |
| `Numeric::uint64(v)` | `UInt64` |
| `Numeric::float32(v)` | `Float32` |
| `Numeric::float64(v)` | `Float64` |
| `Numeric::boolean(v)` | `Boolean` |
| `Numeric::date32(days)` | `Date32` |
| `Numeric::date64(ms)` | `Date64` |
| `Numeric::timestamp_millis(ms)` | `Timestamp(Millisecond)` |
| `Numeric::utf8(text)` | `Utf8` |
| `Numeric::null_utf8()` | `Utf8` (null) |

### Sorting

```rust
let by_age_asc  = df.sort_by_asc("age").unwrap();   // youngest first
let by_age_desc = df.sort_by_desc("age").unwrap();  // oldest first
let by_name     = df.sort_by_asc("name").unwrap();  // alphabetical
```

Missing values (nulls, and NaN in float columns) sort last in both
directions, like pandas' `na_position="last"`, and `-0.0` ties with `0.0`.
`sort_by_columns_with` and `top_k_with` take a `SortOptions`, e.g.
`SortOptions::new().nulls_last(false)` for missing values first, or
`.nan_is_null(false)` to sort NaN as a number above `+inf`.

### Dates and Timestamps

```rust
// Date32 — days since Unix epoch
let dates = Series::from_date32("created", vec![19701, 19702, 19703]);
// Default: YYYY-MM-DD
assert_eq!(dates.value_at(0).unwrap(), "2023-12-10");

// Custom format
let br_dates = dates.with_date_format("DD/MM/YYYY");
assert_eq!(br_dates.value_at(0).unwrap(), "10/12/2023");

// Date64 / Timestamp — milliseconds since epoch, includes time
let stamps = Series::from_timestamp_ms("ts", vec![1702211696000i64]);
// Default: YYYY-MM-DD HH:mm:ss
assert!(stamps.value_at(0).unwrap().contains("2023-12-10 12:34:56"));

// Works with all core operations: filter, sort, shuffle, join, drop_null, fill_null
let df = DataFrame::new(vec![dates]).unwrap();
let sorted = df.sort_by("created", true).unwrap();   // chronological order

// Parse date strings from CSV into Date32
let strings = Series::from("str_dates", vec!["2023-12-10", "2024-01-15"]);
let parsed = strings.try_into_date32("YYYY-MM-DD").unwrap();
assert!(parsed.is_date());
```

### Shuffling

```rust
let df = read_csv("data.csv").unwrap();
let mixed = df.shuffle().unwrap();  // rows randomly reordered, values stay together
```

### GroupBy and Aggregation

```rust
let grouped = df.group_by("position").unwrap();

let counts  = grouped.count().unwrap();            // count per group (Int64)
let sum     = grouped.sum("yield").unwrap();       // sum of yield per group
let avg     = grouped.mean("salary").unwrap();     // mean salary per group
let hi      = grouped.max("salary").unwrap();      // max salary per group
let lo      = grouped.min("salary").unwrap();      // min salary per group
```

Results are returned in deterministic key order (numerically for numeric keys, lexicographically for strings) and the key column keeps its original data type. `count` counts the rows of each group. The other aggregations ignore nulls and skip NaN: the sum of a group without a valid value (all values null or NaN) is 0, as in pandas, its mean is `NaN`, and its `min`/`max` are null. `sum_with` and `mean_with` with `AggOptions::new().skipna(false)` let NaN propagate instead. `sum` keeps the integer family exactly (`Int64` for signed, `UInt64` for unsigned columns) and floats as `Float32`/`Float64`; `mean` is `Float64`.

Rows with a missing key (null, or NaN in a float column) form a last group keyed by null, like pandas `dropna=False`; `group_by_with(&["k"], GroupByOptions::new().dropna(true))` drops them instead, and `GroupByOptions::new().nan_is_null(false)` makes NaN a key of its own. `group_by_columns(&["a", "b"])` groups by several columns.

### Joins

Three join types supported. The right-hand join key column is excluded from the result. If a right column name collides with a left column, `_right` is appended.

Both key columns must be in the same domain: strings, numbers (any integer or float width), booleans, or one temporal type and unit; mixing them is an error. Numbers compare by exact value: `Int32 1`, `Int64 1` and `Float64 1.0` match each other, and integers above 2^53 stay distinct. A missing key matches a missing key on the other side, like pandas `merge` (in float columns null and NaN are the same missing value); `join_inner_with`/`join_left_with`/`join_outer_with` with `JoinOptions::new().nulls_equal(false)` make a null key match nothing, and `.nan_is_null(false)` makes NaN match only NaN. `join_inner_on`/`join_left_on`/`join_outer_on` join on several key columns.

```rust
let employees  = read_csv("employees.csv").unwrap();
let departments = read_csv("departments.csv").unwrap();

// Inner join — only rows with matching keys on both sides
let inner = employees.join_inner(&departments, "dept_id", "dept_id").unwrap();

// Left join — all left rows, nulls for unmatched right
let left = employees.join_left(&departments, "dept_id", "dept_id").unwrap();

// Outer join — all rows from both sides, nulls where no match
let outer = employees.join_outer(&departments, "dept_id", "dept_id").unwrap();
```

| Join type | Left rows | Right rows | Unmatched |
|---|---|---|---|
| `join_inner` | matched only | matched only | dropped |
| `join_left` | all | matched | right cols null |
| `join_outer` | all | all | null-filled |

## I/O — Reading and Writing Files

### CSV

```rust
use rusticframes::{read_csv, write_csv};

// Read with automatic type inference
let df = read_csv("employees.csv").unwrap();

// Write with headers
write_csv(&filtered, "output.csv").unwrap();
```

### Parquet

```rust
use rusticframes::{read_parquet, write_parquet};

let df = read_parquet("data.parquet").unwrap();
write_parquet(&df, "copy.parquet").unwrap();
```

## Complete Example

```rust
use rusticframes::{read_csv, write_csv, Numeric, Series};

fn main() {
    let df = read_csv("employees.csv").unwrap();

    // Filter: age >= 50
    let ages = df.select("age").unwrap();
    let mask = ages.greater_than(Numeric::int32(49)).unwrap();
    let seniors = df.filter_by_mask(&mask).unwrap();

    // Sort by salary descending
    let by_salary = seniors.sort_by_desc("salary").unwrap();

    // Group by position
    let grouped = df.group_by("position").unwrap();
    let avg_salary = grouped.mean("salary").unwrap();

    write_csv(&by_salary, "seniors_by_salary.csv").unwrap();
    write_csv(&avg_salary, "avg_salary_by_position.csv").unwrap();
}
```

## Error Handling

All fallible operations return `Result<_, RusticFramesError>`:

```rust
match df.select("missing_column") {
    Ok(col) => println!("Found: {}", col.name()),
    Err(RusticFramesError::ColumnNotFound(name)) => eprintln!("Missing: {name}"),
    Err(e) => eprintln!("Error: {e}"),
}
```

## Supported Types

| Arrow Type | Rust Type | Filter | Sort | Shuffle | Arithmetic | Aggregation |
|---|---|---|---|---|---|---|
| `Int8` | `i8` | ✓ | ✓ | ✓ | — | ✓ |
| `Int16` | `i16` | ✓ | ✓ | ✓ | — | ✓ |
| `Int32` | `i32` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Int64` | `i64` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `UInt8` | `u8` | ✓ | ✓ | ✓ | — | ✓ |
| `UInt16` | `u16` | ✓ | ✓ | ✓ | — | ✓ |
| `UInt32` | `u32` | ✓ | ✓ | ✓ | — | ✓ |
| `UInt64` | `u64` | ✓ | ✓ | ✓ | — | ✓ |
| `Float32` | `f32` | ✓ | ✓ | ✓ | ✓ (no `modulo`) | ✓ |
| `Float64` | `f64` | ✓ | ✓ | ✓ | ✓ (no `modulo`) | ✓ |
| `Utf8` | `&str` / `String` | ✓ | ✓ | ✓ | — | — |
| `Boolean` | `bool` | ✓ | ✓ | ✓ | — | — |
| `Date32` | `i32` days | ✓ | ✓ | ✓ | — | `min`/`max` |
| `Date64` | `i64` ms | ✓ | ✓ | ✓ | — | `min`/`max` |
| `Timestamp (any unit)` | `i64` | ✓ | ✓ | ✓ | — | `min`/`max` |

All listed types can be used as group-by and join keys.

## License

MIT — see [LICENSE](LICENSE).

## Roadmap

Planned improvements for the next release:

- **GPU support (exploratory)** — evaluate offloading compute-heavy kernels to the GPU.

## Architecture

RusticFrames is built on Apache Arrow, chosen for its columnar memory layout, zero-copy slicing, and ecosystem interoperability with Parquet, Flight, and IPC.

**Core design decisions:**

- **Joins and group-by on one or several keys.** Both use a dual-HashMap strategy: numeric keys are converted to exact, ordered 128-bit keys without per-row heap allocation, while string keys use `HashMap<String, ...>` with keys borrowed from the Arrow array. Group results are emitted in deterministic key order. Several key columns (`group_by_columns`, `join_*_on`) are folded into one composite id per row.

- **Exact numeric keys, typed join domains.** Integers, dates and timestamps are keyed exactly over the full `i64`/`u64` range; numbers of any width match by value (`Int32 1 == Int64 1 == Float64 1.0`), negative zero is normalized, and a missing key (null, or NaN in a float column) matches a missing key, as in pandas `merge` (`JoinOptions` changes this). Join keys must share a domain (numbers, booleans, strings, or one temporal type and unit); mixing e.g. `Date32` with `Timestamp` is an error.

- **Aggregation output types.** `sum` returns a `ScalarValue` in the result type pandas uses (`Int64` for signed integers, `UInt64` for unsigned, `Float32`/`Float64` for floats), computed exactly and erroring instead of wrapping on overflow; `min`/`max` return a `ScalarValue` of the column's own type (`Null` when there is no value); `mean`/`std`/`var` return `f64`. Group-by `sum` follows the same families (`Int64`/`UInt64` exact, `Float32`/`Float64` kept) and `mean` is `Float64`; group-by `min`/`max` keep the column's type and return null for empty groups.

- **Runtime-dispatched SIMD kernels.** Each kernel is plain, auto-vectorized Rust compiled once per x86-64 level (SSE2, SSE4.2, AVX2, AVX-512) and selected at runtime. Reductions keep 16 independent accumulators fed in a fixed order and combine fixed 16 384-row blocks in order, so wider vectors and more threads change speed, never results. Columns with nulls are processed 64 rows per validity word, without per-row branches.

- **Parallel kernels.** With the `rayon` feature, aggregations, arithmetic, group-by aggregations, join left-side scans, sorting, and numeric key extraction run multithreaded above a size threshold (65 536 elements, or 1024 groups).

- **Row selection via Arrow kernels.** Filter, sort, shuffle, join, and null-handling rebuild columns through `arrow::compute::take`/`filter`/`zip`, so every Arrow type the kernels support works without per-type match arms.
