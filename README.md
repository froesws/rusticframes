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

Operands of two different numeric types are promoted like pandas: `Int32` with
`Int64` gives `Int64`, `Int32` with `UInt32` gives `Int64`, and an integer with
a float gives `Float64` (`Float32` for an 8 or 16-bit integer with a `Float32`).
`Int64` with `UInt64` gives `Float64`, which rounds values above 2^53, as in
pandas. Every integer width is accepted and the result keeps the operands'
type: `UInt8` with `UInt8` gives `UInt8`, `Int8` with `UInt8` gives `Int16`.

**Integer overflow is an error, unlike in pandas.** pandas and numpy wrap
silently; here, in every integer width, a result outside the type of the
operation is an `ArithmeticOverflow`, as in Arrow's checked arithmetic (whose
message has no row; ours names the first failing row). `MIN / -1` is an error
because its quotient does not fit, but `MIN % -1` is `0`, as in Arrow and
numpy, because the remainder fits. There is no option to wrap:

| Operation | pandas / numpy | RusticFrames |
|-----------|----------------|--------------|
| `UInt8`: `3 - 5` | `254` | `ArithmeticOverflow` |
| `UInt8`: `200 + 100` | `44` | `ArithmeticOverflow` |
| `Int32`: `i32::MAX + i32::MAX` | `-2` | `ArithmeticOverflow` |

So a difference of unsigned columns that goes below zero in any row is an
error. Rows with a null never are.

Other differences from pandas that remain: `Float32` column `+ lit(16777217)` is a
`TypeMismatch` (numpy 2 rounds the literal) and a `Float32` column compared with
that literal runs in `Float64` (so `16777216f32 != 16777217`, where numpy says
equal); an `Int64` literal that does not fit the column's type is compared in
`Float64` (approximate above 2^53); signed `%` `UInt64` is an error (pandas
returns `float64`); a constant sub-expression such as `lit(1.0) - lit(0.5)` is
a full `Float64` column, not a weak literal, so it promotes.

### Comparisons

Returns a boolean `Series` usable as a filter mask.

```rust
use rusticframes::{Numeric, Series};

let ages = Series::from("age", vec![18i32, 25, 42, 65]);
let mask = ages.greater_than(Numeric::int32(40)).unwrap();
// mask = [false, false, true, true]
```

An aggregate result (`ScalarValue`) is a comparison operand too:
`ages.equal(&ages.max().unwrap())` marks the oldest.

Numeric columns and scalars of different types compare like pandas: integers
by exact value (`Int64` against `UInt64` too), and a float with anything in the
common type of the two.

Comparing with a null scalar (`ScalarValue::Null`, or a scalar of any type
whose value is null, such as `Numeric::null_utf8()`) follows pandas: `false`
for `==`, `<`, `<=`, `>` and `>=`, `true` for `!=` (and null where the column
is null).
`s.compare_with(BinaryOp::Eq, ScalarValue::Null, CompareOptions::new().null_scalar_is_null(true))`
gives Arrow's null everywhere. Expressions have no null literal.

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
`Float64`; `sum` also takes `Boolean` columns (the number of true values, an
`Int64`), and `min`/`max` take `Boolean` (false before true) and `Utf8`
columns (by code point), as in pandas, with one difference: `skipna`
changes nothing for them, as for integers. `sum_with(AggOptions::new().skipna(false))`
of a boolean column with a null still gives the count of true values (pandas'
nullable `boolean` dtype gives `<NA>`), and `min`/`max` of boolean and string
columns with nulls skip the nulls whatever `skipna` says (pandas gives `<NA>`
with `skipna=False`). `count()` counts the values that are not missing (null, or NaN
in a float column), like pandas' `count`, for any dtype;
`count_with(CountMode::Null)` counts the missing ones and
`count_with(CountMode::All)` every element, like `len()`.
`count_with_options(mode, AggOptions::new().skipna(false))` takes NaN for a
value, as Arrow does. `is_null`, `is_not_null` and `drop_null` follow Arrow
too: NaN is not null for them.

```rust
let s = Series::from("vals", vec![10i32, 20, 30, 40]);

s.sum().unwrap();                               // ScalarValue::Int64(100), exact
s.mean().unwrap();                              // 25.0
s.min().unwrap();                               // ScalarValue::Int32(10), the column's type
s.max().unwrap();                               // ScalarValue::Int32(40) (ScalarValue::Null if empty; NaN for an empty float column)
s.count();                                      // 4, the values that are not missing
s.count_non_null();                             // 4, like count() but NaN counts as a value (Arrow)
s.std().unwrap();                               // sample std dev (NaN if < 2 values)
s.var().unwrap();                               // sample variance (NaN if < 2 values)

use rusticframes::{AggOptions, CountMode};
let f = Series::from("f", vec![1.0, f64::NAN, 3.0]);
f.sum().unwrap();                               // ScalarValue::Float64(4.0), NaN skipped
f.sum_with(AggOptions::new().skipna(false)).unwrap(); // ScalarValue::Float64(NaN)
f.count();                                      // 2, NaN is missing
f.count_with(CountMode::Null);                  // 1
f.count_with_options(CountMode::Valid, AggOptions::new().skipna(false)); // 3, NaN is a value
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
let age_col = df.column("age").unwrap();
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
let first = df.head(1);       // first n rows (all of them if n >= len), like pandas head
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

let ages = df.column("age").unwrap();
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
| `Numeric::null_utf8()` | `Utf8` (null; compares like `ScalarValue::Null`) |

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

let sizes   = grouped.size().unwrap();             // rows per group (Int64)
let counts  = grouped.count("salary").unwrap();    // non-missing salaries per group (Int64)
let sum     = grouped.sum("yield").unwrap();       // sum of yield per group
let avg     = grouped.mean("salary").unwrap();     // mean salary per group
let hi      = grouped.max("salary").unwrap();      // max salary per group
let lo      = grouped.min("salary").unwrap();      // min salary per group

// Several aggregations in one frame: the keys, then one column per AggExpr
use rusticframes::AggExpr;
let summary = grouped
    .agg(&[
        AggExpr::mean("salary").alias("avg_salary"),
        AggExpr::max("salary"),
        AggExpr::count("salary"),
        AggExpr::size(),
    ])
    .unwrap();
// columns: position, avg_salary, salary_max, salary_count, size
```

`AggExpr` has `count`, `count_with`, `count_with_options`, `size`, `sum`, `sum_with`, `mean`, `mean_with`, `min`, `min_with`, `max` and `max_with`, each giving the same column as the `GroupedDataFrame` method of the same name; `alias` renames the result.

Results are returned in deterministic key order (numerically for numeric keys, lexicographically for strings) and the key column keeps its original data type. `count(c)` counts the values of `c` in each group that are not missing (null, or NaN in a float column), like pandas' `count` and SQL's `count(c)`, as an `Int64` column `c_count`; `count_with(c, CountMode::Null)` counts the missing ones and `count_with(c, CountMode::All)` every row, and `size()` counts the rows of each group (`Int64` column `size`, like pandas' `size`). The other aggregations ignore nulls and skip NaN: the sum of a group without a valid value (all values null or NaN) is 0, as in pandas, its mean is `NaN`, and its `min`/`max` are `NaN` in a float column (null in the other dtypes), as in pandas; `min_with`/`max_with` with `AggOptions::new().all_missing_null(true)` give null for floats too, as Arrow does. `sum_with` and `mean_with` with `AggOptions::new().skipna(false)` let NaN propagate instead, and `count_with_options` with it counts NaN as a value, as Arrow does. `sum` keeps the integer family exactly (`Int64` for signed and boolean, `UInt64` for unsigned columns) and floats as `Float32`/`Float64`; `mean` is `Float64`. `min`/`max` also take `Boolean` and `Utf8` columns and give null for a group without a value.

Rows with a missing key (null, or NaN in a float column) in any key column are dropped, like pandas' default `dropna=True`; `group_by_with(&["k"], GroupByOptions::new().dropna(false))` keeps them as a last group keyed by null (pandas `dropna=False`), and `GroupByOptions::new().nan_is_null(false)` makes NaN a key of its own. `group_by_columns(&["a", "b"])` groups by several columns.

### Joins

Three join types supported. The right-hand join key column is excluded from the result. If a right column name collides with a left column, `_right` is appended.

Both key columns must be in the same domain: strings, numbers (any integer or float width), booleans, or one temporal type and unit; mixing them is an error. Numbers compare by exact value: `Int32 1`, `Int64 1` and `Float64 1.0` match each other, and integers above 2^53 stay distinct. A missing key matches a missing key on the other side, like pandas `merge` (in float columns null and NaN are the same missing value); `join_inner_with`/`join_left_with`/`join_outer_with` with `JoinOptions::new().nulls_equal(false)` make a null key match nothing, and `.nan_is_null(false)` makes NaN match only NaN. `join_inner_on`/`join_left_on`/`join_outer_on` join on several key columns.

The rows come in pandas' order. Inner and left joins keep the left rows in order, each with its matching right rows in theirs. Outer joins are sorted by key, ascending, with missing keys last (but first in a timestamp key column, as pandas puts NaT first), and rows with equal keys keep the order of the left rows, then of the right ones. `JoinOptions::new().sort_outer(false)` skips that sort and gives the left rows in order, then the unmatched right rows; it lets a lazy outer join stream and saves the cost of the sort: sorting takes about 2x as long for single numeric keys, up to about 2.5x for strings and about 3.5x for two keys, in a 1M-row probe (1M x 500k rows, 1.29M rows out). A sorted outer join whose output reaches `u32::MAX` rows fails with `IndexOutOfBounds`; with `sort_outer(false)` the output has no such limit (each input must still have fewer than `u32::MAX` rows).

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

## Lazy Queries

A `LazyFrame` records operations as a plan instead of running them, and
runs the whole plan when you call `collect()`. Start one from a frame with
`DataFrame::lazy()` or from a Parquet file with `scan_parquet(path)`, then
chain the `DataFrame` methods under the same names and with the same
arguments. Adding a step never fails, so there is no `unwrap()` or `?`
until `collect()`.

```rust
use rusticframes::{AggExpr, DataFrame, Series, col, lit};

let lineitem = DataFrame::new(vec![
    Series::from("l_orderkey", vec![1i32, 1, 2, 3, 3]),
    Series::from("l_price", vec![100.0, 200.0, 50.0, 80.0, 40.0]),
    Series::from("l_discount", vec![0.1, 0.0, 0.05, 0.2, 0.0]),
    Series::from("l_shipmode", vec!["MAIL", "AIR", "MAIL", "SHIP", "MAIL"]),
])
.unwrap();
let orders = DataFrame::new(vec![
    Series::from("o_orderkey", vec![1i32, 2, 3]),
    Series::from("o_priority", vec!["1-URGENT", "2-HIGH", "1-URGENT"]),
])
.unwrap();

let revenue = (col("l_price") * (lit(1.0) - col("l_discount"))).alias("revenue");
let query = lineitem
    .lazy()
    .filter(col("l_shipmode").neq(lit("AIR")))
    .with_columns([revenue])
    .join_inner(&orders.lazy(), "l_orderkey", "o_orderkey")
    .group_by("o_priority")
    .agg(&[AggExpr::sum("revenue").alias("total"), AggExpr::size()])
    .top_k(&[("total", false)], 10);

let schema = query.schema().unwrap(); // o_priority: Utf8, total: Float64, size: Int64
let result = query.collect().unwrap(); // 1-URGENT 194 3, 2-HIGH 47.5 1
```

The plan steps are `filter`, `select`, `with_columns`, `group_by` /
`group_by_columns` / `group_by_with` followed by `agg([...])` or
`count`/`size`/`sum`/`mean`/`min`/`max` (and `count_with`/
`count_with_options`/`sum_with`/`mean_with`/`min_with`/`max_with`), `sort_by*`,
`sort_by_columns*`, `top_k*`, `head`, the `join_inner`/`join_left`/
`join_outer` families (`_on` for several keys, `_with` for `JoinOptions`),
and `LazyFrame::concat(&[a, b])`. `schema()` gives the result's column
names and dtypes without reading any data.

`explain()` prints the plan as built, one node per line with its inputs
indented below it. For the query above:

```text
TOP_K 10 BY [total DESC]
  AGGREGATE BY [o_priority] [sum(revenue) AS total, size()]
    JOIN INNER ON [l_orderkey = o_orderkey]
      WITH_COLUMNS [l_price * (1.0 - l_discount) AS revenue]
        FILTER l_shipmode != 'AIR'
          DATAFRAME [l_orderkey, l_price, l_discount, l_shipmode] (5 rows)
      DATAFRAME [o_orderkey, o_priority] (3 rows)
```

Expressions and aggregates print the same way on their own: `Expr` and
`AggExpr` implement `Display`.

From a file, the footer is read when the plan is built and the rows on
each `collect()`, which decodes only the columns the query needs:

```rust
use rusticframes::{col, scan_parquet};

let top = scan_parquet("lineitem.parquet")
    .unwrap()
    .select([col("l_orderkey"), col("l_price")])
    .sort_by_desc("l_price")
    .head(3)
    .collect()
    .unwrap();
```

### The optimizer

`collect()` does not run the plan exactly as built: it first rewrites it
into one that computes the same result with less work.

- **Projection pushdown**: each step receives only the columns the steps
  after it need. In-memory sources are narrowed (their arrays are shared,
  not copied), `scan_parquet` decodes only the needed columns, and a
  `select` that only repeats its input's columns is removed.
- **Unused expressions are dropped**: a `select` or `with_columns`
  expression whose column nobody reads is not computed (a `with_columns`
  left with none is removed), unless it can fail on values (integer `+`,
  `-`, `*`, `%`) or, in `with_columns`, replaces an existing column.
- **Predicate pushdown**: a filter moves toward the sources, below the
  steps that cannot change which rows it keeps: sorts, other filters, and
  `select`/`with_columns` when it reads none of the columns they
  compute (a renamed column is read under its old name). Into one side of
  an inner join when it reads only that side (a `_right` column under the
  right side's name); below a left join only when it reads the left side;
  never below an outer join, where filtering first would change which rows
  get nulls. Into every input of a `concat`, and below a group-by when it
  reads only group keys that are not floats (it then keeps or removes
  whole groups). It stops at `head` and `top_k`, and at filters,
  `select`/`with_columns` and group-bys that can fail on values
  (integer arithmetic, integer `sum`): those always see the rows they see
  in the plan as built. A filter on `a & b` moves as one predicate.
- **Filter merge**: adjacent filters become one whose predicate is the `&`
  of theirs, in the order they apply, unless one of them can fail on
  values.
- **Top-k**: `head(n)` right after a sort becomes `top_k(n)` with the same
  keys and options, which sorts only the rows it keeps; a `head` after a
  `head` or a `top_k` folds into it with the smaller count.

`explain()` shows the plan as built, `explain_optimized()` the plan that
runs. A query shaped like TPC-H Q3, written with its filters after the
joins:

```rust
use rusticframes::{AggExpr, DataFrame, Series, col, lit, lit_date};

let customer = DataFrame::new(vec![
    Series::from("c_custkey", vec![1i32, 2, 3]),
    Series::from("c_name", vec!["Ann", "Bob", "Cy"]),
    Series::from("c_mktsegment", vec!["BUILDING", "MACHINERY", "BUILDING"]),
])
.unwrap();
let orders = DataFrame::new(vec![
    Series::from("o_orderkey", vec![10i32, 11, 12, 13]),
    Series::from("o_custkey", vec![1i32, 2, 3, 3]),
    Series::from_date32("o_orderdate", vec![9200, 9100, 9150, 9250]),
    Series::from("o_shippriority", vec![0i32, 0, 0, 0]),
    Series::from("o_comment", vec!["a", "b", "c", "d"]),
])
.unwrap();
let lineitem = DataFrame::new(vec![
    Series::from("l_orderkey", vec![10i32, 10, 11, 12, 13]),
    Series::from("l_extendedprice", vec![100.0, 200.0, 50.0, 80.0, 40.0]),
    Series::from("l_discount", vec![0.1, 0.0, 0.05, 0.2, 0.0]),
    Series::from_date32("l_shipdate", vec![9210, 9220, 9120, 9160, 9260]),
    Series::from("l_quantity", vec![1i32, 2, 3, 4, 5]),
])
.unwrap();

let cutoff = lit_date(1995, 3, 15);
let revenue = (col("l_extendedprice") * (lit(1.0) - col("l_discount"))).alias("revenue");
let query = customer
    .lazy()
    .join_inner(&orders.lazy(), "c_custkey", "o_custkey")
    .join_inner(&lineitem.lazy(), "o_orderkey", "l_orderkey")
    .filter(col("c_mktsegment").eq(lit("BUILDING")))
    .filter(col("o_orderdate").lt(cutoff.clone()))
    .filter(col("l_shipdate").gt(cutoff))
    .with_columns([revenue])
    .group_by_columns(&["o_orderkey", "o_orderdate", "o_shippriority"])
    .agg(&[AggExpr::sum("revenue").alias("revenue")])
    .sort_by_columns(&[("revenue", false), ("o_orderdate", true)])
    .head(10);

print!("{}", query.explain_optimized().unwrap());
let result = query.collect().unwrap(); // order 10, 1995-03-11, 0, revenue 290
```

prints

```text
TOP_K 10 BY [revenue DESC, o_orderdate ASC]
  AGGREGATE BY [o_orderkey, o_orderdate, o_shippriority] [sum(revenue) AS revenue]
    WITH_COLUMNS [l_extendedprice * (1.0 - l_discount) AS revenue]
      JOIN INNER ON [o_orderkey = l_orderkey]
        JOIN INNER ON [c_custkey = o_custkey]
          FILTER c_mktsegment == 'BUILDING'
            DATAFRAME [c_custkey, c_mktsegment] (3 rows)
          FILTER o_orderdate < 1995-03-15
            DATAFRAME [o_orderkey, o_custkey, o_orderdate, o_shippriority] (4 rows)
        FILTER l_shipdate > 1995-03-15
          DATAFRAME [l_orderkey, l_extendedprice, l_discount, l_shipdate] (5 rows)
```

Each filter now runs on its own table before the joins, `c_name`,
`o_comment` and `l_quantity` are never carried, and the sort and head are
one `TOP_K`. Over `scan_parquet` sources the scans show the columns they
read, e.g. `SCAN PARQUET "lineitem.parquet" [l_orderkey, l_extendedprice,
l_discount, l_shipdate]`.

Each rewrite can be turned off with `OptimizeOptions`, passed to
`collect_with()` and `explain_optimized_with()`. `OptimizeOptions::new()`
(same as `default()`) turns every rewrite on, `OptimizeOptions::none()`
turns them all off (the plan runs as built), and one `const` builder per
rewrite changes a single one: `predicate_pushdown`, `filter_merge`,
`top_k`, `projection_pushdown`. Since no rewrite changes a result, turning
one off only makes a query slower; it is there for comparing plans and
timings.

```rust
use rusticframes::{DataFrame, OptimizeOptions, Series};

const NO_TOP_K: OptimizeOptions = OptimizeOptions::new().top_k(false);

let df = DataFrame::new(vec![Series::from("x", vec![3i32, 1, 2])]).unwrap();
let lf = df.lazy().sort_by_asc("x").head(2);
assert_eq!(lf.explain_optimized_with(NO_TOP_K).unwrap(), lf.explain());
assert_eq!(lf.collect_with(NO_TOP_K).unwrap(), lf.collect().unwrap());
assert_eq!(lf.collect_with(OptimizeOptions::none()).unwrap(), lf.collect().unwrap());
```

### Guarantees

**Lazy results equal eager results, bit for bit, optimized or not.** Every
plan node, as built or rewritten, runs the eager operation of its name, and
the rewrites only remove, move or fuse calls whose composition is provably the
same. So `collect()`, `collect_with()` with any options, and the eager
chain return the same values, names, dtypes, pandas defaults and options,
with the same independence from SIMD level, `rayon` and thread count.
One exception: a group-by that streams (the default) aggregates its input
in slices of 65,536 rows and adds the slices' float sums in order, so its
float sums and means are rounded differently from the eager ones, which can
change more than the last digits when values cancel or overflow (and the
mean of `Int64` values above 2^53 is accumulated in `f64` per slice). The
result is the same on every run and thread count (it depends on where the
slices begin, which after a streamed join are the rows each slice of its left
input joined);
`OptimizeOptions::streaming(false)` gives the eager bits. Groups, keys, counts, integer sums, minima and maxima
are exact.

**Errors are not changed by the optimizer.** An error that depends on the
values (integer overflow, division by zero) is never added, removed or
reordered, even where running a later filter first would avoid it: a step
that can fail on values always sees the rows it sees in the plan as built.
The one accepted difference: a Parquet column the query does not need is
not read, so a corrupt chunk in it no longer fails the query (a file whose
schema changed since `scan_parquet` still gives the same `SchemaMismatch`).
Likewise, when a streamed filter over a scan drops long runs of rows, the
pages that hold only dropped rows may not be decoded, so a corrupt page
there may not fail the query. That holds only for a chunk read
filter-first (never the first two chunks; a later one only after an earlier
chunk's filter dropped more than half its rows in runs of at least one
morsel), for a page of a column the filter does not read, and when the page
header is intact.

Streaming also avoids two Arrow errors the eager chain gives. A `Utf8`
column of a Parquet file holding more than 2 GiB of text overflows its `i32`
offsets when read whole, but streamed it is decoded a chunk at a time. And
the eager join takes every `Utf8` or `Binary` column over its whole output,
which fails with `OffsetOverflowError` past 2 GiB of text, while a streamed
join takes the rows of each slice separately: it succeeds when the join
feeds a group-by, an early-stopping `head` or a streamed `top_k` (which keep
only the first or top rows), or a filter after it keeps under 2 GiB (with no
filter, in a chain that ends in `collect()`, the collect buffer fails and the
chain runs again without streaming, so the error is the eager one; a streamed
sort collects every row of its input, so it falls back to eager and gets the
eager error).

**Plans are checked before they run.** `collect()` first validates the
whole plan as built (unknown columns, type errors, duplicate names) on
zero-row copies of its sources, before optimizing it, so a typo in the
last step of a long query fails before any data is processed, with the
error the eager chain would give. Only value-dependent errors appear while
it runs. Plan errors therefore come first: if a plan has an overflow in an
early step and an unknown column in a later one, `collect()` reports the
unknown column, while the eager chain stops at the overflow.

Not yet in this release:

- **Streaming only for some steps**: `collect()` streams by default (see
  `OptimizeOptions::streaming`). A chain of `filter`, `select`,
  `with_columns` and joins (inner, left, and outer with
  `JoinOptions::sort_outer(false)`) over one source (a frame,
  a Parquet scan, or the output of a sort, a sorted outer join or other
  step that needs its whole input) runs over slices of 65,536 rows in parallel when it has a
  filter or a join, or ends in a group-by, and a group-by aggregates each
  slice and merges the partial results. A join collects its right input
  (while the chain's source and the other joins' right inputs run), builds
  a table of it once, and joins each slice of its left input, in the eager
  join's row order; when its right input has more than twice as many rows
  as the rows that reach it, it joins them whole once the source ends, as
  the eager join builds on the smaller side. A `sort` over a chain with a
  filter or a join sorts each slice on its own task and merges the sorted
  slices by their keys, then by position, so its result is the eager
  stable sort's; it holds at most what the eager sort would. A `top_k` streams when `k` is below a slice's rows or the
  chain has a filter or a join: each slice keeps at most `k` rows (all of its rows when `k` is not below
  them), and the top-k of those is the result, again the eager one (ties by
  position).
  A `head(n)` stops after the window of slices that completes its `n` rows (up
  to 16 slices, or a Parquet chunk), only when no step
  below it can fail on values, at most one step is a join, and that join
  cannot reach the eager join's `u32` row limit; otherwise every slice runs
  and the error is the eager one. A corrupt Parquet page past the rows a
  `head` needs may therefore not fail the query, where whole steps would.
  `concat` does not stream (measured: no faster on 22 threads, 38% slower
  on 1 thread): it runs as an eager breaker over its whole collected input,
  and a chain without a filter or a join that does not end in a group-by
  runs step by step, as the eager API does. Over 6,000,000 rows (22
  threads) a filter then a sort by an `i64` went from 600 to 275 ms, a
  filter then the top 10 from 141 to 35 ms, and `with_columns` then
  `head(10)` from 10.8 to 1.7 ms; TPC-H is unchanged.
- **Filtering inside the Parquet reader only for long runs**: a streamed
  filter right above `SCAN PARQUET` decodes its own columns first and the
  others only for the rows it keeps once it has dropped most rows of a
  chunk in long runs (a file sorted by the filtered column; TPC-H q6, q14
  and q15 run 30-51% faster over a `lineitem` sorted by `l_shipdate`).
  Rows it keeps spread over every page, as in `tpchgen`'s order, are read
  whole: skipping them was measured slower. Row-group statistics are not
  used to skip chunks.
- **No `scan_csv`**: use `read_csv(path)?.lazy()`.

## TPC-H against pandas

16 of the 22 TPC-H queries (q1–q8, q10–q12, q14, q15, q17–q19) written in
RusticFrames and in idiomatic pandas, over the same Parquet files. Every
RusticFrames result was compared with the pandas result and matches.

- **Machine:** Intel Core Ultra 7 155H (22 logical CPUs), 14 GB RAM, Linux,
  CPU governor `performance`. Both sides were run in the same session.
- **Versions:** pandas 3.1.2 on Python 3.14.4 (pandas runs on one thread);
  RusticFrames built with Rust 1.96.1, `--release`, features `simd,rayon`,
  `RUSTFLAGS="-C target-cpu=x86-64"`. The kernels picked AVX2 at run time,
  and the queries ran on 22 threads.
- **What is timed:** the best of 5 runs of the query itself. Loading the
  tables is not included, except in the `scan_parquet` column, where the
  query reads the Parquet files itself. Loading all tables took 0.51 s
  (RusticFrames) against 1.92 s (pandas) at scale factor 1.
- **Modes:** *eager* runs each query with the eager API; *lazy, in memory*
  builds a `LazyFrame` over tables already in memory; *lazy, `scan_parquet`*
  starts from `scan_parquet`, so it includes reading the files (with
  projection pushdown and streaming execution).
- These are one machine and one run of each; the small queries at scale
  factor 0.1 take less than a millisecond, where timer noise is large.

**Scale factor 1 (6 M `lineitem` rows)** — best of 5 runs, milliseconds; the factor is pandas time / RusticFrames time.

| Query | pandas | eager | lazy, in memory | lazy, `scan_parquet` |
|---|---:|---:|---:|---:|
| q1 | 1070 | 296 (3.6×) | 60.8 (17.6×) | 73.2 (14.6×) |
| q2 | 19.8 | 5.4 (3.7×) | 3.9 (5.1×) | 8.7 (2.3×) |
| q3 | 394 | 27.2 (14.5×) | 16.6 (23.7×) | 59.9 (6.6×) |
| q4 | 412 | 23.8 (17.3×) | 25.7 (16.0×) | 59.4 (6.9×) |
| q5 | 130 | 27.2 (4.8×) | 19.9 (6.5×) | 61.8 (2.1×) |
| q6 | 108 | 6.3 (17.1×) | 4.8 (22.5×) | 51.2 (2.1×) |
| q7 | 275 | 23.6 (11.6×) | 20.7 (13.3×) | 64.4 (4.3×) |
| q8 | 157 | 11.8 (13.3×) | 11.8 (13.3×) | 67.2 (2.3×) |
| q10 | 346 | 30.5 (11.4×) | 18.2 (19.0×) | 61.2 (5.7×) |
| q11 | 16.3 | 3.1 (5.3×) | 2.7 (6.0×) | 9.1 (1.8×) |
| q12 | 186 | 14.7 (12.6×) | 16.1 (11.5×) | 42.6 (4.4×) |
| q14 | 93.0 | 7.3 (12.7×) | 5.8 (16.0×) | 55.0 (1.7×) |
| q15 | 114 | 5.0 (22.9×) | 4.1 (27.9×) | 50.3 (2.3×) |
| q17 | 82.1 | 4.9 (16.8×) | 5.0 (16.4×) | 53.1 (1.5×) |
| q18 | 121 | 62.4 (1.9×) | 44.5 (2.7×) | 67.9 (1.8×) |
| q19 | 788 | 43.1 (18.3×) | 19.6 (40.2×) | 61.5 (12.8×) |
| **Total** | 4311 | 592 (7.3×) | 280 (15.4×) | 846 (5.1×) |

**Scale factor 0.1 (600 k `lineitem` rows)** — best of 5 runs, milliseconds; the factor is pandas time / RusticFrames time.

| Query | pandas | eager | lazy, in memory | lazy, `scan_parquet` |
|---|---:|---:|---:|---:|
| q1 | 96.8 | 24.4 (4.0×) | 6.8 (14.2×) | 11.4 (8.5×) |
| q2 | 5.9 | 0.7 (8.4×) | 1.7 (3.5×) | 3.0 (2.0×) |
| q3 | 39.3 | 2.8 (14.0×) | 2.8 (14.0×) | 7.0 (5.6×) |
| q4 | 37.0 | 3.6 (10.3×) | 3.4 (10.9×) | 7.5 (4.9×) |
| q5 | 15.7 | 2.8 (5.6×) | 2.4 (6.5×) | 6.4 (2.5×) |
| q6 | 10.2 | 0.5 (20.4×) | 0.6 (17.0×) | 3.6 (2.8×) |
| q7 | 32.3 | 4.5 (7.2×) | 4.3 (7.5×) | 8.0 (4.0×) |
| q8 | 22.4 | 1.9 (11.8×) | 2.2 (10.2×) | 6.2 (3.6×) |
| q10 | 34.7 | 3.5 (9.9×) | 2.0 (17.4×) | 6.5 (5.3×) |
| q11 | 3.4 | 0.5 (6.8×) | 0.9 (3.8×) | 1.9 (1.8×) |
| q12 | 20.7 | 3.0 (6.9×) | 3.0 (6.9×) | 6.1 (3.4×) |
| q14 | 10.4 | 0.6 (17.3×) | 0.9 (11.6×) | 3.8 (2.7×) |
| q15 | 13.0 | 0.6 (21.7×) | 0.7 (18.6×) | 3.3 (3.9×) |
| q17 | 9.6 | 0.7 (13.7×) | 1.2 (8.0×) | 4.0 (2.4×) |
| q18 | 13.6 | 4.8 (2.8×) | 4.0 (3.4×) | 8.4 (1.6×) |
| q19 | 62.0 | 4.9 (12.7×) | 2.4 (25.8×) | 6.1 (10.2×) |
| **Total** | 427 | 59.8 (7.1×) | 39.3 (10.9×) | 93.2 (4.6×) |

## Complete Example

```rust
use rusticframes::{read_csv, write_csv, Numeric, Series};

fn main() {
    let df = read_csv("employees.csv").unwrap();

    // Filter: age >= 50
    let ages = df.column("age").unwrap();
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
match df.column("missing_column") {
    Ok(col) => println!("Found: {}", col.name()),
    Err(RusticFramesError::ColumnNotFound(name)) => eprintln!("Missing: {name}"),
    Err(e) => eprintln!("Error: {e}"),
}
```

## Supported Types

| Arrow Type | Rust Type | Filter | Sort | Shuffle | Arithmetic | Aggregation |
|---|---|---|---|---|---|---|
| `Int8` | `i8` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Int16` | `i16` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Int32` | `i32` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Int64` | `i64` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `UInt8` | `u8` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `UInt16` | `u16` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `UInt32` | `u32` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `UInt64` | `u64` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Float32` | `f32` | ✓ | ✓ | ✓ | ✓ (no `modulo`) | ✓ |
| `Float64` | `f64` | ✓ | ✓ | ✓ | ✓ (no `modulo`) | ✓ |
| `Utf8` | `&str` / `String` | ✓ | ✓ | ✓ | — | `min`/`max` |
| `Boolean` | `bool` | ✓ | ✓ | ✓ | — | `sum`/`min`/`max` |
| `Date32` | `i32` days | ✓ | ✓ | ✓ | — | `min`/`max` |
| `Date64` | `i64` ms | ✓ | ✓ | ✓ | — | `min`/`max` |
| `Timestamp (any unit)` | `i64` | ✓ | ✓ | ✓ | — | `min`/`max` |

All listed types can be used as group-by and join keys.

## License

MIT — see [LICENSE](LICENSE).

## Architecture

RusticFrames is built on Apache Arrow, chosen for its columnar memory layout, zero-copy slicing, and ecosystem interoperability with Parquet, Flight, and IPC.

**Core design decisions:**

- **Joins and group-by on one or several keys.** Both use a dual-HashMap strategy: numeric keys are converted to exact, ordered 128-bit keys without per-row heap allocation, while string keys use `HashMap<String, ...>` with keys borrowed from the Arrow array. Group results are emitted in deterministic key order. Several key columns (`group_by_columns`, `join_*_on`) are folded into one composite id per row.

- **Exact numeric keys, typed join domains.** Integers, dates and timestamps are keyed exactly over the full `i64`/`u64` range; numbers of any width match by value (`Int32 1 == Int64 1 == Float64 1.0`), negative zero is normalized, and a missing key (null, or NaN in a float column) matches a missing key, as in pandas `merge` (`JoinOptions` changes this). Join keys must share a domain (numbers, booleans, strings, or one temporal type and unit); mixing e.g. `Date32` with `Timestamp` is an error.

- **Aggregation output types.** `sum` returns a `ScalarValue` in the result type pandas uses (`Int64` for signed integers and booleans (the number of true values), `UInt64` for unsigned, `Float32`/`Float64` for floats), computed exactly and erroring instead of wrapping on overflow; `min`/`max` return a `ScalarValue` of the column's own type, including `Boolean` and `Utf8` columns (`Null` when there is no value, but NaN for a float column without one, as in pandas; `min_with`/`max_with` with `all_missing_null(true)` keep the null); `mean`/`std`/`var` return `f64`. Group-by `sum` follows the same families (`Int64` for signed integers and booleans, `UInt64` exact, `Float32`/`Float64` kept) and `mean` is `Float64`; group-by `min`/`max` keep the column's type and return null for groups without a value (NaN in float columns).

- **Runtime-dispatched SIMD kernels.** Each kernel is plain, auto-vectorized Rust compiled once per x86-64 level (SSE2, SSE4.2, AVX2, AVX-512) and selected at runtime. Reductions keep 16 independent accumulators fed in a fixed order and combine fixed 16 384-row blocks in order, so wider vectors and more threads change speed, never results. Columns with nulls are processed 64 rows per validity word, without per-row branches.

- **Parallel kernels.** With the `rayon` feature, aggregations, arithmetic, group-by aggregations, join left-side scans, sorting, and numeric key extraction run multithreaded above a size threshold (65 536 elements, or 1024 groups).

- **Row selection via Arrow kernels.** Filter, sort, shuffle, join, and null-handling rebuild columns through `arrow::compute::take`/`filter`/`zip`, so every Arrow type the kernels support works without per-type match arms.
