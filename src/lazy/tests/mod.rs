//! Tests of the lazy API. Shared helpers live here; each group of lazy
//! operations has its own file.
//!
//! The central check is [`check`]: a plan built over a frame, collected,
//! must equal the eager chain over the same frame bit for bit (or fail
//! with the same error), and its `schema()` must describe the collected
//! frame, over the fixture, its first row and its zero-row head.

mod concat;
mod core;
mod group_by;
mod join;
mod random_plans;
mod scan_parquet;
mod select;
mod sort;
mod top_k;

use super::LazyFrame;
use crate::test_util::assert_bit_identical;
use crate::{DataFrame, RusticFramesError, Series};
use std::sync::Arc;

/// One column per dtype family, with nulls, NaN, -0.0 and repeated values;
/// `d` carries a date format.
pub(super) fn fixture() -> DataFrame {
    let dates = arrow::array::Date32Array::from(vec![
        Some(9000),
        None,
        Some(9100),
        Some(9000),
        Some(8000),
        Some(9500),
        None,
        Some(9100),
    ]);
    DataFrame::new(vec![
        Series::from(
            "i32",
            vec![
                Some(3i32),
                None,
                Some(-1),
                Some(3),
                Some(0),
                Some(7),
                Some(-5),
                Some(3),
            ],
        ),
        Series::from(
            "i64",
            vec![
                Some(10i64),
                Some(20),
                None,
                Some(10),
                Some(-4),
                Some(0),
                Some(20),
                Some(1),
            ],
        ),
        Series::from(
            "u8",
            vec![
                Some(1u8),
                Some(2),
                Some(3),
                None,
                Some(255),
                Some(0),
                Some(2),
                Some(1),
            ],
        ),
        Series::from(
            "f32",
            vec![
                Some(1.5f32),
                Some(f32::NAN),
                None,
                Some(-0.0),
                Some(0.0),
                Some(2.5),
                Some(-1.0),
                Some(1.5),
            ],
        ),
        Series::from(
            "f64",
            vec![
                Some(0.25),
                None,
                Some(f64::NAN),
                Some(-0.0),
                Some(0.0),
                Some(1e300),
                Some(-2.5),
                Some(0.25),
            ],
        ),
        Series::from(
            "s",
            vec![
                Some("PROMO x"),
                Some("b"),
                None,
                Some("PROMO y"),
                Some(""),
                Some("b"),
                Some("O'Brien"),
                Some("a"),
            ],
        ),
        Series::from(
            "b",
            vec![
                Some(true),
                None,
                Some(false),
                Some(true),
                Some(false),
                Some(true),
                None,
                Some(false),
            ],
        ),
        Series::new("d", Arc::new(dates)).with_date_format("DD/MM/YYYY"),
    ])
    .unwrap()
}

/// The fixture, its first row and its zero-row head.
pub(super) fn inputs() -> Vec<DataFrame> {
    let df = fixture();
    vec![df.head(1), df.head(0), df]
}

/// Asserts that `lf.schema()` names the columns of `collected` with their
/// dtypes, in order, every field nullable.
#[track_caller]
pub(super) fn assert_schema_matches(lf: &LazyFrame, collected: &DataFrame) {
    let schema = lf.schema().expect("schema of a plan that collects");
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(names, collected.column_names(), "schema names");
    for (field, column) in schema.fields().iter().zip(collected.columns()) {
        assert_eq!(
            field.data_type(),
            column.dtype(),
            "schema dtype of {}",
            field.name()
        );
        assert!(field.is_nullable(), "{} should be nullable", field.name());
    }
}

/// Asserts that `lf` collects to `eager` bit for bit, and that its schema
/// describes the result; or, when `eager` is an error, that `collect`
/// fails with the same variant and message.
#[track_caller]
pub(super) fn assert_same(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    match (lf.collect(), eager) {
        (Ok(lazy), Ok(eager)) => {
            assert_bit_identical(&lazy, &eager);
            assert_schema_matches(lf, &lazy);
        }
        (Err(lazy), Err(eager)) => assert_eq!(format!("{lazy:?}"), format!("{eager:?}")),
        (lazy, eager) => panic!("lazy {lazy:?}\neager {eager:?}\nplan:\n{}", lf.explain()),
    }
}

/// [`assert_same`] for the plan `lazy` builds over each of [`inputs`],
/// against the eager chain `eager` over the same frame.
#[track_caller]
pub(super) fn check(
    lazy: impl Fn(&DataFrame) -> LazyFrame,
    eager: impl Fn(&DataFrame) -> Result<DataFrame, RusticFramesError>,
) {
    for df in inputs() {
        assert_same(&lazy(&df), eager(&df));
    }
}
