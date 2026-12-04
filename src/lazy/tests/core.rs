//! `LazyFrame` core: sources, `filter`, `schema`, `collect`, `explain`.

use super::{assert_same, assert_schema_matches, check, fixture, inputs, on_small_stack};
use crate::lazy::LazyFrame;
use crate::lazy::explain::explain;
use crate::lazy::plan::LogicalPlan;
use crate::test_util::assert_bit_identical;
use crate::{
    AggExpr, AggOptions, DataFrame, Expr, GroupByOptions, JoinOptions, RusticFramesError, Series,
    SortOptions, col, lit, lit_date,
};
use std::sync::Arc;

fn predicates() -> Vec<Expr> {
    vec![
        col("i32").gt(lit(0)),
        col("i32").eq(lit(3)),
        col("i64").lt_eq(lit(10)),
        col("u8").is_in([1, 255]),
        col("f32").gt_eq(lit(0.0)),
        col("f64").eq(lit(0.0)),
        col("f64").is_null(),
        col("f64").is_not_null() & col("f64").lt(lit(1.0)),
        col("s").starts_with("PROMO"),
        col("s").eq(lit("O'Brien")) | col("s").is_null(),
        col("b"),
        !col("b"),
        col("d").gt(lit_date(1994, 8, 1)),
        col("i32").between(lit(-1), lit(3)),
        (col("i32") * lit(2) + col("i32")).gt(lit(5)),
        lit(true),
        lit(false),
    ]
}

#[test]
fn test_a_source_collects_to_itself() {
    for df in inputs() {
        let lf = df.lazy();
        assert_same(&lf, Ok(df.clone()));
        // The arrays are shared, not copied.
        let out = lf.collect().unwrap();
        for (a, b) in out.columns().iter().zip(df.columns()) {
            assert!(std::sync::Arc::ptr_eq(a.data(), b.data()));
        }
    }
    // The date format survives.
    let out = fixture().lazy().collect().unwrap();
    assert_eq!(out.select("d").unwrap().value_at(0).unwrap(), "23/08/1994");
    // A frame without columns.
    let empty = DataFrame::new(vec![]).unwrap();
    assert_same(&empty.lazy(), Ok(empty.clone()));
    assert_eq!(empty.lazy().schema().unwrap().fields().len(), 0);
}

#[test]
fn test_from_data_frame_is_lazy() {
    let df = fixture();
    let lf = LazyFrame::from(df.clone());
    assert_same(&lf, Ok(df.clone()));
    assert_eq!(lf.explain(), df.lazy().explain());
    let into: LazyFrame = df.clone().into();
    assert_same(&into.filter(col("b")), df.filter(col("b")));
}

#[test]
fn test_filter_matches_eager() {
    for p in predicates() {
        assert!(
            fixture().filter(p.clone()).is_ok(),
            "{p} is a valid predicate"
        );
        check(|df| df.lazy().filter(p.clone()), |df| df.filter(p.clone()));
    }
}

#[test]
fn test_chained_filters_match_the_eager_chain() {
    let ps = predicates();
    for (a, b) in ps.iter().zip(ps.iter().skip(3)) {
        check(
            |df| df.lazy().filter(a.clone()).filter(b.clone()),
            |df| df.filter(a.clone())?.filter(b.clone()),
        );
    }
    check(
        |df| {
            df.lazy()
                .filter(col("i32").is_not_null())
                .filter(col("f64").gt(lit(-1.0)))
                .filter(col("s").neq(lit("b")))
        },
        |df| {
            df.filter(col("i32").is_not_null())?
                .filter(col("f64").gt(lit(-1.0)))?
                .filter(col("s").neq(lit("b")))
        },
    );
}

#[test]
fn test_errors_match_eager() {
    let bad = [
        // Unknown column.
        col("nope").gt(lit(1)),
        // Not a boolean.
        col("i32"),
        col("i32") + lit(1),
        // A type error inside the predicate.
        (col("s") + lit(1)).gt(lit(0)),
    ];
    for p in bad {
        check(|df| df.lazy().filter(p.clone()), |df| df.filter(p.clone()));
        let schema_err = fixture().lazy().filter(p.clone()).schema().unwrap_err();
        let eager_err = fixture().filter(p.clone()).unwrap_err();
        assert_eq!(format!("{schema_err:?}"), format!("{eager_err:?}"));
    }
    // The first failing step is the eager chain's first failing step.
    check(
        |df| {
            df.lazy()
                .filter(col("a1").gt(lit(0)))
                .filter(col("a2").gt(lit(0)))
        },
        |df| {
            df.filter(col("a1").gt(lit(0)))?
                .filter(col("a2").gt(lit(0)))
        },
    );
    assert!(matches!(
        fixture().lazy().filter(col("i32")).collect(),
        Err(RusticFramesError::TypeMismatch(_))
    ));
}

#[test]
fn test_the_plan_is_validated_before_any_data_is_processed() {
    let df = DataFrame::new(vec![Series::from("x", vec![1i32, i32::MAX])]).unwrap();
    let overflow = (col("x") + lit(1)).gt(lit(0));
    // The lower step overflows on the data, eagerly and lazily alike.
    let eager = df.filter(overflow.clone());
    assert!(matches!(
        eager,
        Err(RusticFramesError::ArithmeticOverflow(_))
    ));
    assert_same(&df.lazy().filter(overflow.clone()), eager);
    // Its schema is known without the data.
    assert_eq!(
        df.lazy()
            .filter(overflow.clone())
            .schema()
            .unwrap()
            .fields()
            .len(),
        1
    );
    // A mistake in a later step is found before the overflowing step runs.
    let lf = df.lazy().filter(overflow).filter(col("y").gt(lit(0)));
    assert!(matches!(
        lf.collect(),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
}

#[test]
fn test_schema_is_known_on_zero_rows() {
    let df = fixture();
    for p in predicates() {
        let empty = df.head(0).lazy().filter(p.clone());
        let full = df.lazy().filter(p.clone());
        assert_eq!(empty.schema().unwrap(), full.schema().unwrap());
        assert_schema_matches(&full, &df);
        assert_schema_matches(&empty, &df);
    }
}

#[test]
fn test_explain() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 3]),
        Series::from("b", vec!["x", "y", "z"]),
        Series::from("c", vec![0.5, 1.5, 2.5]),
    ])
    .unwrap();
    assert_eq!(df.lazy().explain(), "DATAFRAME [a, b, c] (3 rows)\n");
    assert_eq!(df.head(1).lazy().explain(), "DATAFRAME [a, b, c] (1 row)\n");
    assert_eq!(
        df.head(0).lazy().explain(),
        "DATAFRAME [a, b, c] (0 rows)\n"
    );
    assert_eq!(
        DataFrame::new(vec![]).unwrap().lazy().explain(),
        "DATAFRAME [] (0 rows)\n"
    );
    assert_eq!(
        df.lazy().filter(col("a").gt(lit(1))).explain(),
        "FILTER a > 1\n  DATAFRAME [a, b, c] (3 rows)\n"
    );
    assert_eq!(
        df.lazy()
            .filter(col("a").gt(lit(1)))
            .filter(col("b").eq(lit("O'Brien")) & col("c").is_not_null())
            .filter(!col("a").is_in([1, 2]))
            .explain(),
        "FILTER !(a in (1, 2))\n  \
         FILTER (b == 'O''Brien') & c is not null\n    \
         FILTER a > 1\n      \
         DATAFRAME [a, b, c] (3 rows)\n"
    );
    // Explaining reads nothing and validates nothing.
    assert_eq!(
        df.lazy().filter(col("nope")).explain(),
        "FILTER nope\n  DATAFRAME [a, b, c] (3 rows)\n"
    );
}

#[test]
fn test_lazy_frame_is_send_sync_clone_and_reusable() {
    fn assert_send_sync_clone<T: Send + Sync + Clone>() {}
    assert_send_sync_clone::<LazyFrame>();
    let df = fixture();
    let base = df.lazy().filter(col("i32").gt(lit(0)));
    let first = base.collect().unwrap();
    let second = base.collect().unwrap();
    assert_bit_identical(&first, &second);
    // A clone, and plans built on a shared step, leave the step unchanged.
    let copy = base.clone();
    let narrower = base.filter(col("b"));
    assert_bit_identical(&copy.collect().unwrap(), &first);
    assert_bit_identical(&base.collect().unwrap(), &first);
    let eager = df.filter(col("i32").gt(lit(0)));
    assert_same(&narrower, eager.and_then(|d| d.filter(col("b"))));
    // Collected on another thread.
    let handle = std::thread::spawn(move || copy.collect().unwrap());
    assert_bit_identical(&handle.join().unwrap(), &first);
}

#[test]
fn test_deep_plans_collect_explain_and_drop() {
    on_small_stack(|| {
        let df = DataFrame::new(vec![Series::from("x", vec![3i32, 1, 2])]).unwrap();
        // collect() and schema() of a 100_000-node chain.
        let mut lf = df.lazy();
        for _ in 0..100_000 {
            lf = lf.head(10);
        }
        assert_same(&lf, Ok(df.head(10)));
        // The first error is still the left (deepest, first run) one.
        let mut left = df.lazy().filter(col("left"));
        for _ in 0..100_000 {
            left = left.head(10);
        }
        let joined = left.join_inner(&df.lazy().filter(col("right")), "x", "x");
        assert_same(&joined, df.filter(col("left")));
        // Dropping the plans frees every node.
        drop((lf, left, joined));
        // explain() of a 4_000-node chain: the indentation alone grows with
        // the square of the depth, so the chain is shorter than above.
        let mut lf = df.lazy();
        for _ in 0..4_000 {
            lf = lf.head(10);
        }
        let text = lf.explain();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4_001);
        assert_eq!(lines[0], "HEAD 10");
        assert_eq!(lines[1], "  HEAD 10");
        assert_eq!(
            lines[4_000],
            format!("{}DATAFRAME [x] (3 rows)", "  ".repeat(4_000))
        );
        assert!(text.ends_with('\n'));
    });
}

#[test]
fn test_dropping_a_deep_plan() {
    on_small_stack(|| {
        let df = DataFrame::new(vec![Series::from("x", vec![1i32])]).unwrap();
        let mut lf = df.lazy();
        for _ in 0..1_000_000 {
            lf = lf.head(1);
        }
        // A shared step is kept alive by its other owner.
        let shared = lf.clone();
        drop(lf);
        drop(shared);
    });
}

// One plan of every node kind, each over fresh leaves and with arguments
// that differ from the defaults.
fn one_of_each_kind() -> Vec<Arc<LogicalPlan>> {
    let df = fixture();
    let leaf = || df.lazy();
    let sort = SortOptions::new().nulls_last(false).nan_is_null(false);
    let schema = Arc::new(arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("a", arrow::datatypes::DataType::Int64, true),
        arrow::datatypes::Field::new("b", arrow::datatypes::DataType::Utf8, true),
    ]));
    let scan = LogicalPlan::ParquetScan {
        path: Arc::from("some/file.parquet"),
        schema,
        projection: Some(vec![Arc::from("b")]),
    };
    let frames = vec![
        leaf(),
        LazyFrame::new(scan),
        leaf().filter(col("i32").gt(lit(0))),
        leaf().select_exprs([col("i32").alias("x"), col("f64") * lit(2.0)]),
        leaf().with_columns([col("i32").is_in([1, 3]).alias("k")]),
        leaf()
            .group_by_with(
                &["s", "b"],
                GroupByOptions::new().dropna(false).nan_is_null(false),
            )
            .agg(&[
                AggExpr::sum_with("f64", AggOptions::new().skipna(false)),
                AggExpr::count(),
            ]),
        leaf().sort_by_columns_with(&[("i32", false), ("s", true)], sort),
        leaf().top_k_with(&[("f64", true)], 4, sort),
        leaf().head(3),
        leaf().join_outer_with(
            &leaf().filter(col("b")),
            &["i32", "s"],
            &["i32", "s"],
            JoinOptions::new().nulls_equal(false).nan_is_null(false),
        ),
        LazyFrame::concat(&[leaf(), leaf().head(1), leaf().filter(col("b"))]),
    ];
    frames.into_iter().map(|lf| lf.plan).collect()
}

// `with_inputs` over new inputs equal to the old ones (but not the same
// `Arc`s) copies every argument of the node and takes exactly the new
// inputs, in order; a wrong number of inputs panics.
#[test]
fn test_with_inputs_keeps_every_argument_of_every_node_kind() {
    let plans = one_of_each_kind();
    let mut kinds = std::collections::HashSet::new();
    for plan in &plans {
        kinds.insert(std::mem::discriminant(&**plan));
        let fresh: Vec<Arc<LogicalPlan>> = plan
            .inputs()
            .into_iter()
            .map(|i| Arc::new(i.with_inputs(i.inputs().into_iter().cloned().collect())))
            .collect();
        let copy = plan.with_inputs(fresh.clone());
        assert_eq!(format!("{copy:?}"), format!("{plan:?}"));
        assert_eq!(explain(&copy), explain(plan));
        let got = copy.inputs();
        assert_eq!(got.len(), fresh.len());
        for (got, new) in got.into_iter().zip(&fresh) {
            assert!(Arc::ptr_eq(got, new));
        }
        for old in plan.inputs() {
            assert!(!fresh.iter().any(|new| Arc::ptr_eq(old, new)));
        }
        let wrong = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut one_more = fresh.clone();
            one_more.push(Arc::clone(plan));
            drop(plan.with_inputs(one_more));
        }));
        assert!(wrong.is_err(), "one input too many for\n{copy:?}");
    }
    assert_eq!(kinds.len(), 11, "every kind of node");
}
