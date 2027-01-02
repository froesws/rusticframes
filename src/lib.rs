//! # RusticFrames
//!
//! A tabular data manipulation library built on Apache Arrow.
//!
//! RusticFrames provides [`DataFrame`] and [`Series`] types for loading, filtering,
//! sorting, joining, grouping, and aggregating structured data. It supports CSV
//! and Parquet I/O with automatic type inference.
//!
//! ## Quick start
//!
//! ```
//! use rusticframes::{DataFrame, Series};
//!
//! let a = Series::from("a", vec![1i32, 2, 3]);
//! let b = Series::from("b", vec![4.0, 5.0, 6.0]);
//! let df = DataFrame::new(vec![a, b]).unwrap();
//! assert_eq!(df.shape(), (3, 2));
//! ```
//!
//! [`DataFrame::lazy`] and [`scan_parquet`] start a [`LazyFrame`]: the same
//! operations recorded as a plan and run by [`LazyFrame::collect`], with the
//! eager result bit for bit, but for float sums and means of group-bys,
//! which streaming rounds differently (see the [`lazy`] module).
//!
//! ## Features
//!
//! Both features are enabled by default:
//!
//! - `simd`: runtime CPU dispatch of the aggregation and arithmetic kernels
//!   to SSE2, SSE4.2, AVX2 or AVX-512 copies (see [`simd_level`]).
//! - `rayon`: multithreaded kernels for long columns.
//!
//! Results are bit-for-bit identical with any combination of features.
//!
//! MIT License
//!
//! Copyright (c) \[2025\] \[William Froes]
//! Project: \[rusticframes\]
//! Developed at: \[Uergs -- Universidade Estadual do Rio Grande do Sul]

#![warn(missing_docs)]

pub(crate) mod calendar;
pub mod dataframe;
pub(crate) mod dtype;
#[cfg(test)]
mod dtype_dispatch_tests;
pub mod error;
pub mod expr;
#[cfg(test)]
mod integer_dtype_tests;
pub mod io;
mod kernels;
pub(crate) mod key_values;
pub mod lazy;
pub mod numeric;
#[cfg(test)]
mod numeric_promotion_tests;
pub mod scalar;
pub mod series;
#[cfg(test)]
mod test_util;
pub mod utils;

pub use dataframe::DataFrame;
pub use dataframe::groupby::{AggExpr, GroupByOptions};
pub use dataframe::join::JoinOptions;
pub use dataframe::sort::SortOptions;
pub use error::RusticFramesError;
pub use expr::{BinaryOp, Expr, Literal, SelectItem, col, lit, lit_date};
pub use io::csv::{read_csv, write_csv};
pub use io::parquet::{read_parquet, read_parquet_columns, write_parquet};
pub use kernels::{SimdLevel, simd_level};
pub use lazy::{LazyFrame, LazyGroupBy, OptimizeOptions, scan_parquet};
pub use numeric::Numeric;
pub use scalar::ScalarValue;
pub use series::IntoDatum;
pub use series::IntoSeries;
pub use series::Series;
pub use series::aggregation::{AggOptions, CountMode};
pub use series::comparison::CompareOptions;
pub use utils::expected_array;
