//! Multi-column joins. Expected values come from pandas `merge` on the
//! same inputs, except for row order (left order, then unmatched right rows
//! for outer joins) and null keys, which never match (see the null test).

use crate::{DataFrame, RusticFramesError, Series};

fn rows(df: &DataFrame) -> Vec<Vec<String>> {
    (0..df.shape().0).map(|i| df.row(i).unwrap()).collect()
}

fn vv(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

fn names(df: &DataFrame) -> Vec<String> {
    df.columns().iter().map(|c| c.name().to_string()).collect()
}

fn left() -> DataFrame {
    DataFrame::new(vec![
        Series::from("a", vec![1i32, 1, 2, 3]),
        Series::from("b", vec!["x", "y", "x", "x"]),
        Series::from("l", vec![10i32, 20, 30, 40]),
    ])
    .unwrap()
}

fn right() -> DataFrame {
    DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 2, 4]),
        Series::from("b", vec!["x", "x", "y", "x"]),
        Series::from("r", vec![100i32, 200, 300, 400]),
    ])
    .unwrap()
}

#[test]
fn test_two_key_inner_join() {
    let out = left()
        .join_inner_on(&right(), &["a", "b"], &["a", "b"])
        .unwrap();
    assert_eq!(names(&out), ["a", "b", "l", "r"]);
    assert_eq!(
        rows(&out),
        vv(&[&["1", "x", "10", "100"], &["2", "x", "30", "200"]])
    );
}

#[test]
fn test_two_key_left_join() {
    let out = left()
        .join_left_on(&right(), &["a", "b"], &["a", "b"])
        .unwrap();
    assert_eq!(
        rows(&out),
        vv(&[
            &["1", "x", "10", "100"],
            &["1", "y", "20", "null"],
            &["2", "x", "30", "200"],
            &["3", "x", "40", "null"]
        ])
    );
}

#[test]
fn test_two_key_outer_join_fills_both_keys_for_right_only_rows() {
    let out = left()
        .join_outer_on(&right(), &["a", "b"], &["a", "b"])
        .unwrap();
    assert_eq!(
        rows(&out),
        vv(&[
            &["1", "x", "10", "100"],
            &["1", "y", "20", "null"],
            &["2", "x", "30", "200"],
            &["3", "x", "40", "null"],
            &["2", "y", "null", "300"],
            &["4", "x", "null", "400"]
        ])
    );
}

#[test]
fn test_differently_named_keys_and_right_renaming() {
    let right = DataFrame::new(vec![
        Series::from("ra", vec![1i32, 2, 9]),
        Series::from("rb", vec!["x", "x", "z"]),
        Series::from("l", vec![7i32, 8, 9]),
    ])
    .unwrap();
    let inner = left()
        .join_inner_on(&right, &["a", "b"], &["ra", "rb"])
        .unwrap();
    // The right key columns are dropped; the colliding `l` gets `_right`.
    assert_eq!(names(&inner), ["a", "b", "l", "l_right"]);
    assert_eq!(
        rows(&inner),
        vv(&[&["1", "x", "10", "7"], &["2", "x", "30", "8"]])
    );
    let outer = left()
        .join_outer_on(&right, &["a", "b"], &["ra", "rb"])
        .unwrap();
    assert_eq!(
        rows(&outer).last().unwrap(),
        &vv(&[&["9", "z", "null", "9"]])[0]
    );
}

#[test]
fn test_mixed_int_widths_compare_by_value() {
    let l = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2, 3]),
        Series::from("b", vec![10i64, 20, 30]),
        Series::from("l", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("a", vec![3i64, 1, 5]),
        Series::from("b", vec![30i32, 10, 50]),
        Series::from("r", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let inner = l.join_inner_on(&r, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(
        rows(&inner),
        vv(&[&["1", "10", "1", "2"], &["3", "30", "3", "1"]])
    );
    // Outer join keys widen to a common type.
    let outer = l.join_outer_on(&r, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(outer.shape(), (4, 4));
    assert_eq!(rows(&outer)[3], ["5", "50", "null", "3"]);
    assert_eq!(
        outer.select("a").unwrap().dtype(),
        &arrow::datatypes::DataType::Int64
    );
}

#[test]
fn test_string_and_int_keys() {
    let l = DataFrame::new(vec![
        Series::from("s", vec!["p", "q", "p"]),
        Series::from("n", vec![1i64, 1, 2]),
        Series::from("l", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("s", vec!["p", "p", "q"]),
        Series::from("n", vec![2i64, 1, 2]),
        Series::from("r", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let out = l.join_left_on(&r, &["s", "n"], &["s", "n"]).unwrap();
    assert_eq!(
        rows(&out),
        vv(&[
            &["p", "1", "1", "2"],
            &["q", "1", "2", "null"],
            &["p", "2", "3", "1"]
        ])
    );
}

#[test]
fn test_many_to_many_duplicates() {
    let l = DataFrame::new(vec![
        Series::from("k1", vec![1i32, 1, 2]),
        Series::from("k2", vec![1i32, 1, 1]),
        Series::from("l", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("k1", vec![1i32, 1, 2, 2]),
        Series::from("k2", vec![1i32, 1, 1, 2]),
        Series::from("r", vec![10i32, 20, 30, 40]),
    ])
    .unwrap();
    let out = l.join_inner_on(&r, &["k1", "k2"], &["k1", "k2"]).unwrap();
    assert_eq!(
        rows(&out),
        vv(&[
            &["1", "1", "1", "10"],
            &["1", "1", "1", "20"],
            &["1", "1", "2", "10"],
            &["1", "1", "2", "20"],
            &["2", "1", "3", "30"]
        ])
    );
}

// Null keys never match, not even each other (the single-key join behaves
// the same way); this differs from pandas, which merges None with None. A
// null in any key column is enough. NaN keys do match each other.
#[test]
fn test_null_in_any_key_matches_nothing_but_nan_matches_nan() {
    let l = DataFrame::new(vec![
        Series::from("a", vec![Some(1i32), None, Some(1)]),
        Series::from("b", vec![Some("x"), Some("x"), None]),
        Series::from("l", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("a", vec![Some(1i32), None, Some(1)]),
        Series::from("b", vec![Some("x"), Some("x"), None]),
        Series::from("r", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let inner = l.join_inner_on(&r, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(rows(&inner), vv(&[&["1", "x", "1", "10"]]));
    let left_join = l.join_left_on(&r, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(
        rows(&left_join),
        vv(&[
            &["1", "x", "1", "10"],
            &["null", "x", "2", "null"],
            &["1", "null", "3", "null"]
        ])
    );
    let outer = l.join_outer_on(&r, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(
        rows(&outer)[3..],
        vv(&[&["null", "x", "null", "20"], &["1", "null", "null", "30"]])[..]
    );

    let l = DataFrame::new(vec![
        Series::from("a", vec![f64::NAN, 1.0]),
        Series::from("b", vec![1i32, 1]),
        Series::from("l", vec![1i32, 2]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("a", vec![f64::NAN]),
        Series::from("b", vec![1i32]),
        Series::from("r", vec![9i32]),
    ])
    .unwrap();
    let inner = l.join_inner_on(&r, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(rows(&inner), vv(&[&["NaN", "1", "1", "9"]]));
}

#[test]
fn test_key_domain_mismatch_in_any_pair() {
    let l = left();
    let r = DataFrame::new(vec![
        Series::from("a", vec![1i32]),
        Series::from("b", vec![1i32]),
        Series::from("r", vec![1i32]),
    ])
    .unwrap();
    // The first pair is fine; the second mixes strings and numbers.
    assert!(matches!(
        l.join_inner_on(&r, &["a", "b"], &["a", "b"]),
        Err(RusticFramesError::TypeMismatch(_))
    ));
    assert!(matches!(
        l.join_outer_on(&r, &["b", "a"], &["a", "b"]),
        Err(RusticFramesError::TypeMismatch(_))
    ));
}

#[test]
fn test_invalid_key_lists() {
    let (l, r) = (left(), right());
    assert!(l.join_inner_on(&r, &["a", "b"], &["a"]).is_err());
    assert!(l.join_left_on(&r, &["a"], &["a", "b"]).is_err());
    assert!(l.join_outer_on(&r, &[], &[]).is_err());
    assert!(matches!(
        l.join_inner_on(&r, &["a", "nope"], &["a", "b"]),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
    assert!(matches!(
        l.join_inner_on(&r, &["a", "b"], &["a", "nope"]),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
}

#[test]
fn test_single_key_joins_match_the_multi_key_joins() {
    let l = DataFrame::new(vec![
        Series::from("k", vec![Some(1i64), None, Some(2), Some(2), Some(5)]),
        Series::from("l", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("k", vec![Some(2i64), Some(1), None, Some(2), Some(7)]),
        Series::from("r", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap();
    assert_eq!(
        rows(&l.join_inner(&r, "k", "k").unwrap()),
        rows(&l.join_inner_on(&r, &["k"], &["k"]).unwrap())
    );
    assert_eq!(
        rows(&l.join_left(&r, "k", "k").unwrap()),
        rows(&l.join_left_on(&r, &["k"], &["k"]).unwrap())
    );
    assert_eq!(
        rows(&l.join_outer(&r, "k", "k").unwrap()),
        rows(&l.join_outer_on(&r, &["k"], &["k"]).unwrap())
    );
}

fn assert_repeated_key_rejected(result: Result<DataFrame, RusticFramesError>, what: &str) {
    match result {
        Err(RusticFramesError::OperationNotSupported(msg)) => {
            assert!(msg.contains("twice"), "{what}: unexpected message {msg:?}")
        }
        other => panic!("{what}: expected OperationNotSupported, got {other:?}"),
    }
}

#[test]
#[ignore = "M0: repeated join keys not implemented yet"]
fn test_join_inner_rejects_repeated_keys() {
    let (l, r) = (left(), right());
    assert_repeated_key_rejected(l.join_inner_on(&r, &["a", "a"], &["a", "r"]), "left");
    assert_repeated_key_rejected(l.join_inner_on(&r, &["a", "l"], &["a", "a"]), "right");
}

#[test]
#[ignore = "M0: repeated join keys not implemented yet"]
fn test_join_left_rejects_repeated_keys() {
    let (l, r) = (left(), right());
    assert_repeated_key_rejected(l.join_left_on(&r, &["a", "a"], &["a", "r"]), "left");
    assert_repeated_key_rejected(l.join_left_on(&r, &["a", "l"], &["a", "a"]), "right");
}

#[test]
#[ignore = "M0: repeated join keys not implemented yet"]
fn test_join_outer_rejects_repeated_keys() {
    let (l, r) = (left(), right());
    assert_repeated_key_rejected(l.join_outer_on(&r, &["a", "a"], &["a", "r"]), "left");
    assert_repeated_key_rejected(l.join_outer_on(&r, &["a", "l"], &["a", "a"]), "right");
}
