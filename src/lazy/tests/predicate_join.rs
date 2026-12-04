//! Predicate pushdown through joins: into the side whose columns a
//! predicate reads, where that keeps the join's rows. Plans are printed
//! with this rule alone; results are checked under every setting.

use super::check_optimized;
use super::predicate::{assert_pushed, pushed};
use crate::lazy::LazyFrame;
use crate::{DataFrame, Expr, JoinOptions, RusticFramesError, Series, col, lit};

fn left() -> DataFrame {
    DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), Some(2), None, Some(2), Some(4)]),
        Series::from(
            "a",
            vec![Some(0.5), Some(f64::NAN), Some(1.5), None, Some(-0.0)],
        ),
        Series::from("v", vec![Some("p"), Some("q"), Some("r"), Some("s"), None]),
    ])
    .unwrap()
}

fn right() -> DataFrame {
    DataFrame::new(vec![
        Series::from("k", vec![Some(2i32), None, Some(1), Some(2), Some(5)]),
        Series::from("v", vec![Some("x"), Some("y"), None, Some("z"), Some("x")]),
        Series::from(
            "w",
            vec![Some(1.0), Some(f64::NAN), Some(-0.0), None, Some(2.0)],
        ),
    ])
    .unwrap()
}

const LEFT: &str = "DATAFRAME [k, a, v] (5 rows)";
const RIGHT: &str = "DATAFRAME [k, v, w] (5 rows)";

#[derive(Clone, Copy)]
enum How {
    Inner,
    Left,
    Outer,
}

fn lazy_join(how: How, options: JoinOptions) -> LazyFrame {
    let (l, r) = (left().lazy(), right().lazy());
    match how {
        How::Inner => l.join_inner_with(&r, &["k"], &["k"], options),
        How::Left => l.join_left_with(&r, &["k"], &["k"], options),
        How::Outer => l.join_outer_with(&r, &["k"], &["k"], options),
    }
}

fn eager_join(how: How, options: JoinOptions) -> Result<DataFrame, RusticFramesError> {
    let (l, r) = (left(), right());
    match how {
        How::Inner => l.join_inner_with(&r, &["k"], &["k"], options),
        How::Left => l.join_left_with(&r, &["k"], &["k"], options),
        How::Outer => l.join_outer_with(&r, &["k"], &["k"], options),
    }
}

// Asserts the plan of `join(how).filter(p)` with pushdown alone, and its
// results under every setting.
#[track_caller]
fn assert_join_filter(how: How, p: &Expr, expected: &str) {
    let o = JoinOptions::new();
    assert_pushed(
        &lazy_join(how, o).filter(p.clone()),
        eager_join(how, o).and_then(|d| d.filter(p.clone())),
        expected,
    );
}

#[test]
fn test_inner_join_sends_each_side_its_predicates() {
    // Left columns, the key included, go left.
    let p = col("a").gt(lit(0.0)) & col("k").neq(lit(4));
    assert_join_filter(
        How::Inner,
        &p,
        &format!("JOIN INNER ON [k = k]\n  FILTER (a > 0.0) & (k != 4)\n    {LEFT}\n  {RIGHT}\n"),
    );
    // Right columns go right, `v_right` read as the right side's `v`.
    let p = col("v_right").eq(lit("x")) | col("w").is_null();
    assert_join_filter(
        How::Inner,
        &p,
        &format!("JOIN INNER ON [k = k]\n  {LEFT}\n  FILTER (v == 'x') | w is null\n    {RIGHT}\n"),
    );
    // Both sides: stays.
    let p = col("v").lt(col("v_right"));
    assert_join_filter(
        How::Inner,
        &p,
        &format!("FILTER v < v_right\n  JOIN INNER ON [k = k]\n    {LEFT}\n    {RIGHT}\n"),
    );
    // Several filters, each to its side, in their order; the mixed one
    // stays.
    let (l1, r1, both, l2) = (
        col("a").is_not_null(),
        col("w").gt_eq(lit(0.0)),
        col("a").lt(col("w")),
        col("v").neq(lit("s")),
    );
    let lf = lazy_join(How::Inner, JoinOptions::new())
        .filter(l1.clone())
        .filter(r1.clone())
        .filter(both.clone())
        .filter(l2.clone());
    let eager = eager_join(How::Inner, JoinOptions::new())
        .and_then(|d| d.filter(l1.clone()))
        .and_then(|d| d.filter(r1.clone()))
        .and_then(|d| d.filter(both.clone()))
        .and_then(|d| d.filter(l2.clone()));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "FILTER a < w\n  JOIN INNER ON [k = k]\n    FILTER v != 's'\n      \
             FILTER a is not null\n        {LEFT}\n    FILTER w >= 0.0\n      {RIGHT}\n"
        ),
    );
}

#[test]
fn test_left_join_sends_only_left_predicates() {
    let p = col("a").gt(lit(0.0));
    assert_join_filter(
        How::Left,
        &p,
        &format!("JOIN LEFT ON [k = k]\n  FILTER a > 0.0\n    {LEFT}\n  {RIGHT}\n"),
    );
    // Filtering the right side first would turn removed matches into
    // null rows instead of removing them.
    let p = col("w").gt(lit(0.0));
    assert_join_filter(
        How::Left,
        &p,
        &format!("FILTER w > 0.0\n  JOIN LEFT ON [k = k]\n    {LEFT}\n    {RIGHT}\n"),
    );
    let p = col("w").is_null();
    assert_join_filter(
        How::Left,
        &p,
        &format!("FILTER w is null\n  JOIN LEFT ON [k = k]\n    {LEFT}\n    {RIGHT}\n"),
    );
}

#[test]
fn test_outer_join_keeps_every_predicate() {
    for p in [
        col("a").gt(lit(0.0)),
        col("w").gt(lit(0.0)),
        col("k").eq(lit(2)),
    ] {
        assert_join_filter(
            How::Outer,
            &p,
            &format!("FILTER {p}\n  JOIN OUTER ON [k = k]\n    {LEFT}\n    {RIGHT}\n"),
        );
    }
    // A predicate pushed into an inner join inside it moves on.
    let inner = left()
        .lazy()
        .join_inner(&right().lazy(), "k", "k")
        .filter(col("a").gt(lit(0.0)));
    let lf = inner
        .join_outer(&right().lazy(), "k", "k")
        .filter(col("w_right").is_null());
    let eager = left()
        .join_inner(&right(), "k", "k")
        .and_then(|d| d.filter(col("a").gt(lit(0.0))))
        .and_then(|d| d.join_outer(&right(), "k", "k"))
        .and_then(|d| d.filter(col("w_right").is_null()));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "FILTER w_right is null\n  JOIN OUTER ON [k = k]\n    JOIN INNER ON [k = k]\n      \
             FILTER a > 0.0\n        {LEFT}\n      {RIGHT}\n    {RIGHT}\n"
        ),
    );
}

#[test]
fn test_null_and_nan_keys_under_every_join_option() {
    // `a` and `w` carry NaN, `k` nulls: whatever matches what, the rows
    // a side's predicate removes are removed before the join instead.
    let preds = [
        col("a").gt_eq(lit(0.0)),
        col("k").is_not_null(),
        col("w").neq(lit(1.0)),
        col("v_right").is_null(),
        lit(true),
    ];
    for nulls_equal in [false, true] {
        for nan_is_null in [false, true] {
            let o = JoinOptions::new()
                .nulls_equal(nulls_equal)
                .nan_is_null(nan_is_null);
            for how in [How::Inner, How::Left, How::Outer] {
                for p in &preds {
                    check_optimized(
                        &lazy_join(how, o).filter(p.clone()),
                        eager_join(how, o).and_then(|d| d.filter(p.clone())),
                    );
                }
            }
            // Float keys.
            let (l, r) = (left(), right());
            let lf = l
                .lazy()
                .join_inner_with(&r.lazy(), &["a"], &["w"], o)
                .filter(col("v").is_not_null() & col("k").gt(lit(1)));
            let eager = l
                .join_inner_with(&r, &["a"], &["w"], o)
                .and_then(|d| d.filter(col("v").is_not_null() & col("k").gt(lit(1))));
            check_optimized(&lf, eager);
        }
    }
    let lf =
        lazy_join(How::Inner, JoinOptions::new().nulls_equal(false)).filter(col("k").is_null());
    assert_eq!(
        pushed(&lf),
        format!(
            "JOIN INNER ON [k = k] (nulls_equal=false)\n  FILTER k is null\n    {LEFT}\n  {RIGHT}\n"
        )
    );
}

#[test]
fn test_multi_key_and_renamed_key_joins() {
    let (l, r) = (left(), right());
    // Keys with other names on the right: they are not in the output.
    let r2 = r
        .select_exprs([col("k").alias("rk"), col("v").alias("rv"), col("w")])
        .unwrap();
    let lf = l
        .lazy()
        .join_inner_with(&r2.lazy(), &["k", "v"], &["rk", "rv"], JoinOptions::new())
        .filter(col("w").lt(lit(1.5)));
    let eager = l
        .join_inner_with(&r2, &["k", "v"], &["rk", "rv"], JoinOptions::new())
        .and_then(|d| d.filter(col("w").lt(lit(1.5))));
    assert_pushed(
        &lf,
        eager,
        "JOIN INNER ON [k = rk, v = rv]\n  DATAFRAME [k, a, v] (5 rows)\n  \
         FILTER w < 1.5\n    DATAFRAME [rk, rv, w] (5 rows)\n",
    );
    // A left join keeps a right-side predicate above it.
    let p = col("w").lt(lit(1.5));
    let lf = l
        .lazy()
        .join_left_with(&r2.lazy(), &["k"], &["rk"], JoinOptions::new())
        .filter(p.clone());
    let eager = l
        .join_left_with(&r2, &["k"], &["rk"], JoinOptions::new())
        .and_then(|d| d.filter(p.clone()));
    assert_pushed(
        &lf,
        eager,
        "FILTER w < 1.5\n  JOIN LEFT ON [k = rk]\n    DATAFRAME [k, a, v] (5 rows)\n    \
         DATAFRAME [rk, rv, w] (5 rows)\n",
    );
    // A right column renamed twice (`v_right` exists on the left).
    let l3 = l.with_columns([col("v").alias("v_right")]).unwrap();
    let lf = l3
        .lazy()
        .join_inner(&r.lazy(), "k", "k")
        .filter(col("v_right2").eq(lit("x")) & col("v_right").eq(lit("q")));
    let eager = l3
        .join_inner(&r, "k", "k")
        .and_then(|d| d.filter(col("v_right2").eq(lit("x")) & col("v_right").eq(lit("q"))));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "FILTER (v_right2 == 'x') & (v_right == 'q')\n  JOIN INNER ON [k = k]\n    \
             DATAFRAME [k, a, v, v_right] (5 rows)\n    {RIGHT}\n"
        ),
    );
    let lf = l3
        .lazy()
        .join_inner(&r.lazy(), "k", "k")
        .filter(col("v_right2").eq(lit("x")))
        .filter(col("v_right").eq(lit("q")));
    let eager = l3
        .join_inner(&r, "k", "k")
        .and_then(|d| d.filter(col("v_right2").eq(lit("x"))))
        .and_then(|d| d.filter(col("v_right").eq(lit("q"))));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "JOIN INNER ON [k = k]\n  FILTER v_right == 'q'\n    DATAFRAME [k, a, v, v_right] (5 rows)\n  \
             FILTER v == 'x'\n    {RIGHT}\n"
        ),
    );
}

#[test]
fn test_a_self_join_gets_a_filter_on_each_side() {
    let base = left().lazy().sort_by_asc("a");
    let lf = base
        .join_inner(&base, "k", "k")
        .filter(col("a").gt(lit(0.0)))
        .filter(col("v_right").neq(lit("q")));
    let eager = left()
        .sort_by_asc("a")
        .and_then(|b| b.join_inner(&b, "k", "k"))
        .and_then(|d| d.filter(col("a").gt(lit(0.0))))
        .and_then(|d| d.filter(col("v_right").neq(lit("q"))));
    assert_pushed(
        &lf,
        eager,
        &format!(
            "JOIN INNER ON [k = k]\n  SORT BY [a ASC]\n    FILTER a > 0.0\n      {LEFT}\n  \
             SORT BY [a ASC]\n    FILTER v != 'q'\n      {LEFT}\n"
        ),
    );
}

// An outer join puts both key columns in one type; a UInt64 key next to a
// signed one goes to Int64, and a value above `i64::MAX` fails that cast.
// So such a join may fail on values, unlike an inner or left join on the
// same keys, or an outer join on keys of one dtype.
#[test]
fn test_an_outer_join_on_mixed_key_dtypes_may_fail() {
    use crate::lazy::optimize::analysis::node_may_fail;
    let left = DataFrame::new(vec![Series::from("k", vec![u64::MAX, 1])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1i64]),
        Series::from("v", vec![2.5]),
    ])
    .unwrap();
    let same = DataFrame::new(vec![
        Series::from("k", vec![1u64]),
        Series::from("v", vec![2.5]),
    ])
    .unwrap();
    assert!(matches!(
        left.join_outer(&right, "k", "k"),
        Err(RusticFramesError::Arrow(
            arrow::error::ArrowError::CastError(_)
        ))
    ));
    assert!(left.join_inner(&right, "k", "k").is_ok());
    assert!(left.join_left(&right, "k", "k").is_ok());
    assert!(left.join_outer(&same, "k", "k").is_ok());
    let cases = [
        (
            LazyFrame::join_outer as fn(&LazyFrame, &LazyFrame, &str, &str) -> LazyFrame,
            &right,
            true,
        ),
        (LazyFrame::join_inner, &right, false),
        (LazyFrame::join_left, &right, false),
        (LazyFrame::join_outer, &same, false),
    ];
    for (join, other, may_fail) in cases {
        let plan = join(&left.lazy(), &other.lazy(), "k", "k").plan;
        let (l, r) = (left.head(0), other.head(0));
        assert_eq!(
            node_may_fail(&plan, &[&l, &r]),
            may_fail,
            "{}",
            crate::lazy::explain::explain(&plan)
        );
    }
}

// An inner join hands its predicates on in one of two ways, by weight:
// it moves the right side's predicates out when they read no more columns
// than the left side's and the constant ones (which go left), and the
// left side's otherwise. Either way each side gets its predicates in
// their order, the constant ones go left, and mixed ones stay above.
#[test]
fn test_both_ways_of_splitting_at_an_inner_join() {
    let (l1, l2, l3) = (
        col("a").is_not_null(),
        col("v").neq(lit("s")),
        col("k").gt(lit(1)),
    );
    let (r1, r2, r3) = (
        col("w").gt_eq(lit(0.0)),
        col("v_right").neq(lit("y")),
        col("w").is_not_null(),
    );
    let (constant, both) = (lit(true), col("a").lt(col("w")));
    let cases = [
        // Right side heavier (4 column reads, `both` included, against 2
        // and 1 constant): the left side's predicates are moved out.
        (
            vec![
                r1.clone(),
                l1.clone(),
                constant.clone(),
                r2.clone(),
                both.clone(),
                r3.clone(),
            ],
            format!(
                "FILTER a < w\n  JOIN INNER ON [k = k]\n    FILTER true\n      FILTER a is not null\n        \
                 {LEFT}\n    FILTER w is not null\n      FILTER v != 'y'\n        FILTER w >= 0.0\n          \
                 {RIGHT}\n"
            ),
        ),
        // Left side heavier (4 reads and 1 constant against 2): the right
        // side's predicates are moved out.
        (
            vec![l1, r1, constant, l2, both, l3],
            format!(
                "FILTER a < w\n  JOIN INNER ON [k = k]\n    FILTER k > 1\n      FILTER v != 's'\n        \
                 FILTER true\n          FILTER a is not null\n            {LEFT}\n    \
                 FILTER w >= 0.0\n      {RIGHT}\n"
            ),
        ),
    ];
    for (predicates, expected) in cases {
        let mut lf = lazy_join(How::Inner, JoinOptions::new());
        let mut eager = eager_join(How::Inner, JoinOptions::new());
        for p in predicates {
            lf = lf.filter(p.clone());
            eager = eager.and_then(|d| d.filter(p));
        }
        assert_pushed(&lf, eager, &expected);
    }
}
