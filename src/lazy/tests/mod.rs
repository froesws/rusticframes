//! Tests of the lazy API. Shared helpers live here; each group of lazy
//! operations has its own file.
//!
//! The central check is [`check`]: a plan built over a frame, collected,
//! must equal the eager chain over the same frame bit for bit (or fail
//! with the same error), and its `schema()` must describe the collected
//! frame, over the fixture, its first row and its zero-row head.

mod agg_bool_string;
mod concat;
mod core;
mod filter_merge;
mod group_by;
mod group_by_dropna;
mod integer_dtypes;
mod join;
mod min_max_nan;
mod numeric_promotion;
mod optimize;
mod predicate;
mod predicate_concat_group_by;
mod predicate_join;
mod projection;
mod projection_exprs;
mod projection_parquet;
mod random_plans;
mod scan_parquet;
mod select;
mod sort;
mod streaming;
mod streaming_head;
mod streaming_join;
mod streaming_sort;
mod streaming_strings;
mod top_k;
mod top_k_rewrite;

use super::{LazyFrame, OptimizeOptions};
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
    assert_like_eager(lf, "lazy", &lf.collect(), eager);
}

// `got`, a result of `lf` (named `what` in the failure message), against
// `eager`: the same frame bit for bit, which `lf`'s schema describes, or
// the same error.
#[track_caller]
fn assert_like_eager(
    lf: &LazyFrame,
    what: &str,
    got: &Result<DataFrame, RusticFramesError>,
    eager: Result<DataFrame, RusticFramesError>,
) {
    match (got, eager) {
        (Ok(lazy), Ok(eager)) => {
            assert_bit_identical(lazy, &eager);
            assert_schema_matches(lf, lazy);
        }
        (Err(lazy), Err(eager)) => assert_eq!(format!("{lazy:?}"), format!("{eager:?}")),
        (lazy, eager) => panic!("{what} {lazy:?}\neager {eager:?}\nplan:\n{}", lf.explain()),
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

/// The optimizer settings every optimized plan is compared under: the
/// default (every rule), then each rule alone.
pub(super) fn optimize_options() -> Vec<OptimizeOptions> {
    let none = OptimizeOptions::none();
    vec![
        OptimizeOptions::default(),
        none.predicate_pushdown(true),
        none.filter_merge(true),
        none.top_k(true),
        none.projection_pushdown(true),
    ]
}

/// The plan `lf` runs under `options`, as a `LazyFrame`.
pub(super) fn optimized(lf: &LazyFrame, options: OptimizeOptions) -> LazyFrame {
    LazyFrame {
        plan: super::optimize::optimize(&lf.plan, options),
    }
}

/// Asserts that `lf` as built ([`OptimizeOptions::none`]) gives `eager`
/// as [`assert_same`] does, and that `collect()` and every one of
/// [`optimize_options`] give exactly the same frame or error (by `Debug`,
/// even for value errors such as an overflow). For a valid plan, also that
/// every optimized plan has the plan's schema, that `explain_optimized_with`
/// prints it, and that optimizing it again changes nothing.
#[track_caller]
pub(super) fn check_optimized(lf: &LazyFrame, eager: Result<DataFrame, RusticFramesError>) {
    let as_built = lf.collect_with(OptimizeOptions::none());
    assert_like_eager(lf, "as built", &as_built, eager);
    assert_optimized_like_as_built(lf, &as_built);
}

/// The plan `lf` runs with only `rule`, one rule of the optimizer, on.
pub(super) fn rewritten_by(rule: OptimizeOptions, lf: &LazyFrame) -> String {
    lf.explain_optimized_with(rule).unwrap()
}

/// Asserts that `rule` alone rewrites `lf` into the plan `expected`, then
/// [`check_optimized`]`(lf, eager)`.
#[track_caller]
pub(super) fn assert_rewritten_by(
    rule: OptimizeOptions,
    lf: &LazyFrame,
    eager: Result<DataFrame, RusticFramesError>,
    expected: &str,
) {
    assert_eq!(
        rewritten_by(rule, lf),
        expected,
        "plan as built:\n{}",
        lf.explain()
    );
    check_optimized(lf, eager);
}

/// The optimizer half of [`check_optimized`]: `collect()` and every one of
/// [`optimize_options`] give `as_built` (`lf`'s result with
/// [`OptimizeOptions::none`]) exactly, frame or error; for a valid plan,
/// the optimized plans keep the schema, are what `explain_optimized_with`
/// prints, and do not change when optimized again.
#[track_caller]
pub(super) fn assert_optimized_like_as_built(
    lf: &LazyFrame,
    as_built: &Result<DataFrame, RusticFramesError>,
) {
    let runs = std::iter::once((None, lf.collect())).chain(
        optimize_options()
            .into_iter()
            .map(|o| (Some(o), lf.collect_with(o))),
    );
    for (options, result) in runs {
        let plan = || {
            let o = options.unwrap_or_default();
            lf.explain_optimized_with(o)
                .unwrap_or_else(|e| format!("explain_optimized_with failed: {e:?}\n"))
        };
        match (&result, as_built) {
            (Ok(got), Ok(want)) => {
                let same = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    assert_bit_identical(got, want)
                }));
                assert!(
                    same.is_ok(),
                    "{options:?} changed the result (see above)\nplan:\n{}optimized:\n{}",
                    lf.explain(),
                    plan()
                );
            }
            (Err(got), Err(want)) => assert_eq!(
                format!("{got:?}"),
                format!("{want:?}"),
                "{options:?} changed the error\nplan:\n{}optimized:\n{}",
                lf.explain(),
                plan()
            ),
            (got, want) => panic!(
                "{options:?} gives {got:?}, as built {want:?}\nplan:\n{}optimized:\n{}",
                lf.explain(),
                plan()
            ),
        }
    }
    let Ok(schema) = lf.schema() else { return };
    assert_eq!(
        lf.explain_optimized().unwrap(),
        lf.explain_optimized_with(OptimizeOptions::default())
            .unwrap()
    );
    for o in optimize_options() {
        let once = optimized(lf, o);
        assert_eq!(once.schema().unwrap(), schema, "{o:?} changed the schema");
        assert_eq!(lf.explain_optimized_with(o).unwrap(), once.explain());
        assert_eq!(
            once.explain_optimized_with(o).unwrap(),
            once.explain(),
            "{o:?} is not idempotent"
        );
    }
}

/// [`check_optimized`] for the plan `lazy` builds over each of [`inputs`],
/// against the eager chain `eager` over the same frame.
#[track_caller]
pub(super) fn check_all_optimized(
    lazy: impl Fn(&DataFrame) -> LazyFrame,
    eager: impl Fn(&DataFrame) -> Result<DataFrame, RusticFramesError>,
) {
    for df in inputs() {
        check_optimized(&lazy(&df), eager(&df));
    }
}

/// Runs `f` on a thread with a 256 KiB stack, far less than any recursion
/// over the deep plans the tests build needs, so a walk that recurses once
/// per node fails whatever the platform's default stack size.
pub(super) fn on_small_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

/// Runs `f` on a thread with a stack of `stack` bytes and fails if it has
/// not finished after `limit`, without waiting for it: for the cost of the
/// optimizer on long plans, with a limit far above the linear cost and far
/// below a quadratic one, so that the test neither flakes nor waits minutes
/// for a slow rewrite.
pub(super) fn within(limit: std::time::Duration, stack: usize, f: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let thread = std::thread::Builder::new()
        .stack_size(stack)
        .spawn(move || {
            f();
            done.send(()).unwrap();
        })
        .unwrap();
    match finished.recv_timeout(limit) {
        Ok(()) => thread.join().unwrap(),
        // `f` panicked: its panic is the failure.
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            if let Err(panic) = thread.join() {
                std::panic::resume_unwind(panic)
            }
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("not done after {limit:?}"),
    }
}
