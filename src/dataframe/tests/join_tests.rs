//! Multi-column joins. Expected values come from pandas `merge` on the
//! same inputs. Outer joins are checked here in the order they are found in
//! (`sort_outer: false`: left order, then unmatched right rows); pandas' order
//! is checked in `outer_order_tests`. A missing key (null, and NaN in float columns) matches
//! a missing key on the other side, as in pandas.

use super::join_reference::{RefHow, ref_pairs, row_ids};
use super::unit_test::{make_int_df, sorted_rows, ts_series};
use crate::test_util::{Lcg, names, rows, vv};
use crate::{DataFrame, JoinOptions, RusticFramesError, Series};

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
        .join_outer_with(&right(), &["a", "b"], &["a", "b"], opts(true, true))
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
        outer.column("a").unwrap().dtype(),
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

// A missing key matches a missing key on the other side, as in pandas
// `merge`. With several keys this applies per key column.
#[test]
fn test_null_in_a_key_column_matches_null_in_the_same_column() {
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
    let want = vv(&[
        &["1", "x", "1", "10"],
        &["null", "x", "2", "20"],
        &["1", "null", "3", "30"],
    ]);
    for out in [
        l.join_inner_on(&r, &["a", "b"], &["a", "b"]).unwrap(),
        l.join_left_on(&r, &["a", "b"], &["a", "b"]).unwrap(),
        l.join_outer_with(&r, &["a", "b"], &["a", "b"], opts(true, true))
            .unwrap(),
    ] {
        assert_eq!(rows(&out), want);
    }
    // A null in `a` does not match a value in `a`, nor a null in `b`.
    let r2 = DataFrame::new(vec![
        Series::from("a", vec![None, Some(1i32)]),
        Series::from("b", vec![None, Some("x")]),
        Series::from("r", vec![10i32, 20]),
    ])
    .unwrap();
    let inner = l.join_inner_on(&r2, &["a", "b"], &["a", "b"]).unwrap();
    assert_eq!(rows(&inner), vv(&[&["1", "x", "1", "20"]]));
    let outer = l
        .join_outer_with(&r2, &["a", "b"], &["a", "b"], opts(true, true))
        .unwrap();
    assert_eq!(
        rows(&outer),
        vv(&[
            &["1", "x", "1", "20"],
            &["null", "x", "2", "null"],
            &["1", "null", "3", "null"],
            &["null", "null", "null", "10"],
        ])
    );
}

#[test]
fn test_null_and_nan_are_one_missing_key_in_float_columns() {
    let l = DataFrame::new(vec![
        Series::from("k", vec![None, Some(f64::NAN), Some(1.0)]),
        Series::from("l", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("k", vec![Some(f64::NAN), None, Some(2.0)]),
        Series::from("r", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let matched = [
        ["null", "1", "10"],
        ["null", "1", "20"],
        ["NaN", "2", "10"],
        ["NaN", "2", "20"],
    ];
    let inner = l.join_inner(&r, "k", "k").unwrap();
    assert_eq!(rows(&inner), vv(&matched.each_ref().map(|r| &r[..])));
    let left = l.join_left(&r, "k", "k").unwrap();
    let mut want = matched.to_vec();
    want.push(["1", "3", "null"]);
    assert_eq!(
        rows(&left),
        vv(&want.iter().map(|r| &r[..]).collect::<Vec<_>>())
    );
    let outer = l
        .join_outer_with(&r, &["k"], &["k"], opts(true, true))
        .unwrap();
    want.push(["2", "null", "30"]);
    assert_eq!(
        rows(&outer),
        vv(&want.iter().map(|r| &r[..]).collect::<Vec<_>>())
    );
    // The multi-key path agrees, in the default order too.
    assert_eq!(
        rows(&l.join_outer_on(&r, &["k"], &["k"]).unwrap()),
        rows(&l.join_outer(&r, "k", "k").unwrap())
    );
    // Float32 keys too, against Float64.
    let l32 = DataFrame::new(vec![
        Series::from("k", vec![Some(f32::NAN), None]),
        Series::from("l", vec![1i32, 2]),
    ])
    .unwrap();
    let inner = l32.join_inner(&r, "k", "k").unwrap();
    assert_eq!(inner.shape().0, 4);
}

#[test]
fn test_nan_matches_nan_in_a_composite_key() {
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
fn test_null_keys_match_for_int_and_string_single_keys() {
    let ints_l = DataFrame::new(vec![
        Series::from("k", vec![Some(1i64), None, Some(2)]),
        Series::from("l", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let ints_r = DataFrame::new(vec![
        Series::from("k", vec![None, Some(1i64)]),
        Series::from("r", vec![100i32, 200]),
    ])
    .unwrap();
    let want_inner = vv(&[&["1", "10", "200"], &["null", "20", "100"]]);
    assert_eq!(
        rows(&ints_l.join_inner(&ints_r, "k", "k").unwrap()),
        want_inner
    );
    let left = ints_l.join_left(&ints_r, "k", "k").unwrap();
    assert_eq!(rows(&left)[2], ["2", "30", "null"]);
    assert_eq!(rows(&left)[..2], want_inner[..]);

    // Strings: null matches null, but never the text "null".
    let str_l = DataFrame::new(vec![
        Series::from("k", vec![Some("null"), None]),
        Series::from("l", vec![1i32, 2]),
    ])
    .unwrap();
    let str_r = DataFrame::new(vec![
        Series::from("k", vec![Some("null"), None]),
        Series::from("r", vec![10i32, 20]),
    ])
    .unwrap();
    let inner = str_l.join_inner(&str_r, "k", "k").unwrap();
    assert_eq!(
        rows(&inner),
        vv(&[&["null", "1", "10"], &["null", "2", "20"]])
    );
    let outer = str_l.join_outer(&str_r, "k", "k").unwrap();
    assert_eq!(outer.shape().0, 2);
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
fn test_join_inner_rejects_repeated_keys() {
    let (l, r) = (left(), right());
    assert_repeated_key_rejected(l.join_inner_on(&r, &["a", "a"], &["a", "r"]), "left");
    assert_repeated_key_rejected(l.join_inner_on(&r, &["a", "l"], &["a", "a"]), "right");
}

#[test]
fn test_join_left_rejects_repeated_keys() {
    let (l, r) = (left(), right());
    assert_repeated_key_rejected(l.join_left_on(&r, &["a", "a"], &["a", "r"]), "left");
    assert_repeated_key_rejected(l.join_left_on(&r, &["a", "l"], &["a", "a"]), "right");
}

#[test]
fn test_join_outer_rejects_repeated_keys() {
    let (l, r) = (left(), right());
    assert_repeated_key_rejected(l.join_outer_on(&r, &["a", "a"], &["a", "r"]), "left");
    assert_repeated_key_rejected(l.join_outer_on(&r, &["a", "l"], &["a", "a"]), "right");
}

// ---------------------------------------------------------------------------
// The composite-id path against the direct single-key path, and against a
// nested-loop reference on more than 65,536 rows.
// ---------------------------------------------------------------------------

// The formatted values of one column.
fn column(df: &DataFrame, name: &str) -> Vec<String> {
    let col = df.column(name).unwrap();
    (0..col.len()).map(|i| col.value_to_string(i)).collect()
}

fn copy_key_frames() -> (DataFrame, DataFrame) {
    let lk: Vec<Option<i32>> = (0..60)
        .map(|i| (i % 9 != 4).then_some(i * 7 % 11))
        .collect();
    let rk: Vec<Option<i32>> = (0..25)
        .map(|i| (i % 6 != 5).then_some(i * 5 % 13))
        .collect();
    let left = DataFrame::new(vec![
        Series::from("k", lk.clone()),
        Series::from("k_copy", lk),
        Series::from("l", (0..60).collect::<Vec<i32>>()),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", rk.clone()),
        Series::from("k_copy", rk),
        Series::from("r", (0..25).collect::<Vec<i32>>()),
    ])
    .unwrap();
    (left, right)
}

#[test]
fn test_composite_inner_join_matches_single_key_join_on_a_copied_column() {
    let (l, r) = copy_key_frames();
    let single = l.join_inner(&r, "k", "k").unwrap();
    let both = l
        .join_inner_on(&r, &["k", "k_copy"], &["k", "k_copy"])
        .unwrap();
    assert!(single.shape().0 > 0);
    for name in ["k", "k_copy", "l", "r"] {
        assert_eq!(column(&both, name), column(&single, name), "{name}");
    }
}

#[test]
fn test_composite_left_join_matches_single_key_join_on_a_copied_column() {
    let (l, r) = copy_key_frames();
    let single = l.join_left(&r, "k", "k").unwrap();
    let both = l
        .join_left_on(&r, &["k", "k_copy"], &["k", "k_copy"])
        .unwrap();
    assert!(single.shape().0 > 0);
    for name in ["k", "k_copy", "l", "r"] {
        assert_eq!(column(&both, name), column(&single, name), "{name}");
    }
}

#[test]
fn test_composite_outer_join_matches_single_key_join_on_a_copied_column() {
    let (l, r) = copy_key_frames();
    let single = l.join_outer(&r, "k", "k").unwrap();
    let both = l
        .join_outer_on(&r, &["k", "k_copy"], &["k", "k_copy"])
        .unwrap();
    assert!(single.shape().0 > 0);
    for name in ["k", "l", "r"] {
        assert_eq!(column(&both, name), column(&single, name), "{name}");
    }
    // Both left key columns are filled for the right-only rows.
    assert_eq!(column(&both, "k_copy"), column(&both, "k"));
}

#[test]
fn test_large_multi_key_inner_join_matches_a_nested_loop() {
    const NAMES: [&str; 7] = ["s0", "s1", "s2", "s3", "s4", "s5", "s6"];
    let (nl, nr) = (70_000usize, 150usize);
    let left_key = |i: usize| (i % 300, i % 7, !i.is_multiple_of(13));
    let right_key = |j: usize| (j * 2 % 300, j % 7, !j.is_multiple_of(17));
    let left = DataFrame::new(vec![
        Series::from(
            "a",
            (0..nl).map(|i| left_key(i).0 as i32).collect::<Vec<_>>(),
        ),
        Series::from(
            "b",
            (0..nl)
                .map(|i| left_key(i).2.then(|| NAMES[left_key(i).1]))
                .collect::<Vec<_>>(),
        ),
        Series::from("l", (0..nl as i32).collect::<Vec<_>>()),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from(
            "a",
            (0..nr).map(|j| right_key(j).0 as i32).collect::<Vec<_>>(),
        ),
        Series::from(
            "b",
            (0..nr)
                .map(|j| right_key(j).2.then(|| NAMES[right_key(j).1]))
                .collect::<Vec<_>>(),
        ),
        Series::from("r", (0..nr as i32).collect::<Vec<_>>()),
    ])
    .unwrap();

    let (mut want_l, mut want_r) = (Vec::new(), Vec::new());
    for i in 0..nl {
        let (la, lb, lvalid) = left_key(i);
        for j in 0..nr {
            let (ra, rb, rvalid) = right_key(j);
            // `a` is never null; a null `b` matches only a null `b`.
            if la == ra && lvalid == rvalid && (!lvalid || lb == rb) {
                want_l.push(i.to_string());
                want_r.push(j.to_string());
            }
        }
    }
    assert!(!want_l.is_empty());

    let out = left
        .join_inner_on(&right, &["a", "b"], &["a", "b"])
        .unwrap();
    assert_eq!(column(&out, "l"), want_l);
    assert_eq!(column(&out, "r"), want_r);
}

// ---------------------------------------------------------------------------
// JoinOptions: `nulls_equal` and `nan_is_null`, in all four combinations.
// ---------------------------------------------------------------------------

// Outer joins stay in left order, then the unmatched right rows.
fn opts(nulls_equal: bool, nan_is_null: bool) -> JoinOptions {
    JoinOptions {
        nulls_equal,
        nan_is_null,
        sort_outer: false,
    }
}

const ALL_OPTIONS: [(bool, bool); 4] = [(true, true), (false, true), (true, false), (false, false)];

fn float_key_frames() -> (DataFrame, DataFrame) {
    let l = DataFrame::new(vec![
        Series::from("k", vec![None, Some(f64::NAN), Some(1.0), Some(2.0)]),
        Series::from("l", vec![1i32, 2, 3, 4]),
    ])
    .unwrap();
    let r = DataFrame::new(vec![
        Series::from("k", vec![Some(f64::NAN), None, Some(1.0), Some(5.0)]),
        Series::from("r", vec![10i32, 20, 30, 50]),
    ])
    .unwrap();
    (l, r)
}

fn strs(rows: &[[&str; 3]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| r.iter().map(|s| s.to_string()).collect())
        .collect()
}

#[test]
fn test_default_join_options_are_pandas() {
    let o = JoinOptions::default();
    assert!(o.nulls_equal && o.nan_is_null && o.sort_outer);
    let (l, r) = float_key_frames();
    assert_eq!(
        rows(&l.join_outer_with(&r, &["k"], &["k"], o).unwrap()),
        rows(&l.join_outer_on(&r, &["k"], &["k"]).unwrap())
    );
    assert_eq!(
        rows(&l.join_left_with(&r, &["k"], &["k"], o).unwrap()),
        rows(&l.join_left(&r, "k", "k").unwrap())
    );
    assert_eq!(
        rows(&l.join_inner_with(&r, &["k"], &["k"], o).unwrap()),
        rows(&l.join_inner(&r, "k", "k").unwrap())
    );
}

// Float keys with null, NaN and numbers on both sides, single-key and
// composite (the key repeated), for every combination of the options.
#[test]
fn test_join_options_in_every_combination_on_float_keys() {
    let (l, r) = float_key_frames();
    // Output rows are (key, l, r): inner matches in left order, then (left,
    // outer) the unmatched left row 3, then (outer) the right-only rows.
    // ((nulls_equal, nan_is_null), inner rows, left extras, outer extras).
    type Rows = Vec<Vec<String>>;
    type Case = ((bool, bool), Rows, Rows, Rows);
    let cases: [Case; 4] = [
        // Null and NaN are one missing value that matches itself.
        (
            (true, true),
            strs(&[
                ["null", "1", "10"],
                ["null", "1", "20"],
                ["NaN", "2", "10"],
                ["NaN", "2", "20"],
                ["1", "3", "30"],
            ]),
            strs(&[["2", "4", "null"]]),
            strs(&[["5", "null", "50"]]),
        ),
        // Null matches null and NaN matches NaN, separately.
        (
            (true, false),
            strs(&[["null", "1", "20"], ["NaN", "2", "10"], ["1", "3", "30"]]),
            strs(&[["2", "4", "null"]]),
            strs(&[["5", "null", "50"]]),
        ),
        // Null and NaN match nothing.
        (
            (false, true),
            strs(&[["1", "3", "30"]]),
            strs(&[["2", "4", "null"]]),
            strs(&[
                ["NaN", "null", "10"],
                ["null", "null", "20"],
                ["5", "null", "50"],
            ]),
        ),
        // Nulls match nothing; NaN matches NaN.
        (
            (false, false),
            strs(&[["NaN", "2", "10"], ["1", "3", "30"]]),
            strs(&[["2", "4", "null"]]),
            strs(&[["null", "null", "20"], ["5", "null", "50"]]),
        ),
    ];
    for ((nulls_equal, nan_is_null), inner, left_extra, outer_extra) in cases {
        let o = opts(nulls_equal, nan_is_null);
        let label = format!("{o:?}");
        let got = l.join_inner_with(&r, &["k"], &["k"], o).unwrap();
        assert_eq!(rows(&got), inner, "inner {label}");

        // Left join: every left row once or more, in left order. Unmatched
        // left rows (null/NaN included when they match nothing) keep null r.
        let got = l.join_left_with(&r, &["k"], &["k"], o).unwrap();
        let mut want_left: Vec<Vec<String>> = Vec::new();
        for (i, key) in ["null", "NaN", "1", "2"].iter().enumerate() {
            let id = (i + 1).to_string();
            let mine: Vec<_> = inner.iter().filter(|row| row[1] == id).cloned().collect();
            if mine.is_empty() {
                want_left.push(vec![key.to_string(), id, "null".to_string()]);
            } else {
                want_left.extend(mine);
            }
        }
        assert_eq!(rows(&got), want_left, "left {label}");
        assert!(want_left.ends_with(&left_extra), "{label}");

        let got = l.join_outer_with(&r, &["k"], &["k"], o).unwrap();
        let mut want_outer = want_left.clone();
        want_outer.extend(outer_extra);
        assert_eq!(rows(&got), want_outer, "outer {label}");

        // The multi-key path (the same key twice, as two columns) agrees.
        let (l2, r2) = (copy_as(&l, "k", "k2"), copy_as(&r, "k", "k2"));
        let got = l2
            .join_outer_with(&r2, &["k", "k2"], &["k", "k2"], o)
            .unwrap();
        let single: Vec<_> = rows(&got)
            .into_iter()
            .map(|r| vec![r[0].clone(), r[2].clone(), r[3].clone()])
            .collect();
        assert_eq!(single, want_outer, "composite outer {label}");
    }
}

// A frame with the column `from` copied under the name `to` (after it).
fn copy_as(df: &DataFrame, from: &str, to: &str) -> DataFrame {
    let col = df.column(from).unwrap();
    let mut cols: Vec<Series> = df.columns().to_vec();
    cols.insert(1, col.derived(to, col.data().clone()));
    DataFrame::new(cols).unwrap()
}

#[test]
fn test_nulls_equal_false_applies_per_key_column_and_to_strings() {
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
    let strict = opts(false, true);
    let inner = l
        .join_inner_with(&r, &["a", "b"], &["a", "b"], strict)
        .unwrap();
    assert_eq!(rows(&inner), vv(&[&["1", "x", "1", "10"]]));
    let left = l
        .join_left_with(&r, &["a", "b"], &["a", "b"], strict)
        .unwrap();
    assert_eq!(
        rows(&left),
        vv(&[
            &["1", "x", "1", "10"],
            &["null", "x", "2", "null"],
            &["1", "null", "3", "null"]
        ])
    );
    let outer = l
        .join_outer_with(&r, &["a", "b"], &["a", "b"], strict)
        .unwrap();
    assert_eq!(
        rows(&outer)[3..],
        vv(&[&["null", "x", "null", "20"], &["1", "null", "null", "30"]])[..]
    );

    // Single string and integer keys.
    let ls = DataFrame::new(vec![
        Series::from("k", vec![Some("a"), None]),
        Series::from("l", vec![1i32, 2]),
    ])
    .unwrap();
    let rs = DataFrame::new(vec![
        Series::from("k", vec![None, Some("a")]),
        Series::from("r", vec![10i32, 20]),
    ])
    .unwrap();
    for (nulls_equal, want) in [(true, 2), (false, 1)] {
        let o = opts(nulls_equal, true);
        let inner = ls.join_inner_with(&rs, &["k"], &["k"], o).unwrap();
        assert_eq!(inner.shape().0, want, "strings nulls_equal={nulls_equal}");
    }
    let li = DataFrame::new(vec![
        Series::from("k", vec![Some(1i64), None]),
        Series::from("l", vec![1i32, 2]),
    ])
    .unwrap();
    let ri = DataFrame::new(vec![
        Series::from("k", vec![None, Some(1i64)]),
        Series::from("r", vec![10i32, 20]),
    ])
    .unwrap();
    for (nulls_equal, want) in [(true, 2), (false, 1)] {
        let o = opts(nulls_equal, true);
        let inner = li.join_inner_with(&ri, &["k"], &["k"], o).unwrap();
        assert_eq!(inner.shape().0, want, "ints nulls_equal={nulls_equal}");
        let outer = li.join_outer_with(&ri, &["k"], &["k"], o).unwrap();
        assert_eq!(outer.shape().0, 4 - want, "ints outer {nulls_equal}");
    }
}

#[test]
fn test_join_options_errors_match_the_plain_joins() {
    let (l, r) = (left(), right());
    for (nulls_equal, nan_is_null) in ALL_OPTIONS {
        let o = opts(nulls_equal, nan_is_null);
        assert!(l.join_inner_with(&r, &["a", "b"], &["a"], o).is_err());
        assert!(l.join_outer_with(&r, &[], &[], o).is_err());
        assert!(matches!(
            l.join_left_with(&r, &["a", "nope"], &["a", "b"], o),
            Err(RusticFramesError::ColumnNotFound(_))
        ));
        assert!(matches!(
            l.join_inner_with(&r, &["b"], &["a"], o),
            Err(RusticFramesError::TypeMismatch(_))
        ));
    }
}

// Row order of the join output against a reference, for every key dtype,
// both relative side lengths (much longer right, much longer left, equal)
// and sides long enough for the parallel paths: the output lists the left
// rows in order, each with its matching right rows in ascending order (or
// once with nulls in a left or outer join when it has none), then, in an
// outer join, the right rows nothing matched, in order. Keys repeat on both
// sides and include nulls (and NaN and -0.0 in float columns).

#[derive(Clone, Copy, Debug, PartialEq)]
enum RefKey {
    Int64,
    Int32AgainstInt64,
    UInt64AboveI64,
    Float64,
    Utf8,
}

// Logical keys: `None` is null; in float columns `card` stands for NaN and
// `card + 1` for -0.0 (equal to 0.0).
fn logical_keys(rng: &mut Lcg, n: usize, card: u64, float: bool) -> Vec<Option<u64>> {
    (0..n)
        .map(|_| match rng.below(40) {
            0 | 1 => None,
            2 if float => Some(card),
            3 if float => Some(card + 1),
            _ => Some(rng.below(card)),
        })
        .collect()
}

fn ref_key_column(kind: RefKey, keys: &[Option<u64>], card: u64, right: bool) -> Series {
    let name = "k";
    match kind {
        RefKey::Int64 => Series::from(
            name,
            keys.iter().map(|k| k.map(|v| v as i64)).collect::<Vec<_>>(),
        ),
        RefKey::Int32AgainstInt64 if !right => Series::from(
            name,
            keys.iter().map(|k| k.map(|v| v as i32)).collect::<Vec<_>>(),
        ),
        RefKey::Int32AgainstInt64 => Series::from(
            name,
            keys.iter().map(|k| k.map(|v| v as i64)).collect::<Vec<_>>(),
        ),
        RefKey::UInt64AboveI64 => Series::from(
            name,
            keys.iter()
                .map(|k| k.map(|v| v + (1 << 63)))
                .collect::<Vec<_>>(),
        ),
        RefKey::Float64 => Series::from(
            name,
            keys.iter()
                .map(|k| {
                    k.map(|v| match v {
                        v if v == card => f64::NAN,
                        v if v == card + 1 => -0.0,
                        v => v as f64,
                    })
                })
                .collect::<Vec<_>>(),
        ),
        RefKey::Utf8 => {
            let owned: Vec<Option<String>> =
                keys.iter().map(|k| k.map(|v| format!("k{v}"))).collect();
            Series::new(
                name,
                std::sync::Arc::new(arrow::array::StringArray::from(owned)),
            )
        }
    }
}

// What a logical key matches under `options`: equal strings match; `None`
// matches nothing.
fn ref_norm(kind: RefKey, key: Option<u64>, card: u64, options: JoinOptions) -> Option<String> {
    let null = || options.nulls_equal.then(|| "null".to_string());
    match key {
        None => null(),
        Some(v) if kind == RefKey::Float64 && v == card => {
            if options.nan_is_null {
                null()
            } else {
                Some("nan".to_string())
            }
        }
        Some(v) if kind == RefKey::Float64 && v == card + 1 => Some("0".to_string()),
        Some(v) => Some(v.to_string()),
    }
}

fn ref_join(
    left: &DataFrame,
    right: &DataFrame,
    keys: &[&str],
    how: RefHow,
    o: JoinOptions,
) -> DataFrame {
    match how {
        RefHow::Inner => left.join_inner_with(right, keys, keys, o),
        RefHow::Left => left.join_left_with(right, keys, keys, o),
        RefHow::Outer => left.join_outer_with(right, keys, keys, o),
    }
    .unwrap()
}

const REF_SIZES: [(usize, usize); 6] = [
    (300, 70_000),
    (70_000, 300),
    (2_000, 2_000),
    (1, 5_000),
    (0, 500),
    (500, 0),
];

const REF_KINDS: [RefKey; 5] = [
    RefKey::Int64,
    RefKey::Int32AgainstInt64,
    RefKey::UInt64AboveI64,
    RefKey::Float64,
    RefKey::Utf8,
];

// Every option combination for float keys; `nan_is_null` changes nothing
// for the other kinds.
fn ref_options(kind: RefKey) -> Vec<JoinOptions> {
    let nan = if kind == RefKey::Float64 {
        vec![true, false]
    } else {
        vec![true]
    };
    let mut out = Vec::new();
    for nulls_equal in [true, false] {
        for &nan_is_null in &nan {
            out.push(opts(nulls_equal, nan_is_null));
        }
    }
    out
}

#[test]
fn test_single_key_join_row_order_matches_a_reference() {
    let mut rng = Lcg(7);
    for kind in REF_KINDS {
        for (nl, nr) in REF_SIZES {
            let card = 1_000;
            let float = kind == RefKey::Float64;
            let lk = logical_keys(&mut rng, nl, card, float);
            let rk = logical_keys(&mut rng, nr, card, float);
            let left = DataFrame::new(vec![
                ref_key_column(kind, &lk, card, false),
                Series::from("l", (0..nl as i64).collect::<Vec<_>>()),
            ])
            .unwrap();
            let right = DataFrame::new(vec![
                ref_key_column(kind, &rk, card, true),
                Series::from("r", (0..nr as i64).collect::<Vec<_>>()),
            ])
            .unwrap();
            for o in ref_options(kind) {
                let ln: Vec<_> = lk.iter().map(|&k| ref_norm(kind, k, card, o)).collect();
                let rn: Vec<_> = rk.iter().map(|&k| ref_norm(kind, k, card, o)).collect();
                for how in [RefHow::Inner, RefHow::Left, RefHow::Outer] {
                    let out = ref_join(&left, &right, &["k"], how, o);
                    let got: Vec<_> = row_ids(&out, "l")
                        .into_iter()
                        .zip(row_ids(&out, "r"))
                        .collect();
                    assert_eq!(
                        got,
                        ref_pairs(&ln, &rn, how),
                        "{kind:?} {nl}x{nr} {how:?} {o:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_multi_key_join_row_order_matches_a_reference() {
    let mut rng = Lcg(11);
    // The second key: small Int32 values, or strings.
    for (kind, second_is_str) in [
        (RefKey::Int64, false),
        (RefKey::Int32AgainstInt64, false),
        (RefKey::UInt64AboveI64, false),
        (RefKey::Float64, false),
        (RefKey::Int64, true),
        (RefKey::Utf8, true),
    ] {
        for (nl, nr) in REF_SIZES {
            let card = 300;
            let float = kind == RefKey::Float64;
            let (lk, rk) = (
                logical_keys(&mut rng, nl, card, float),
                logical_keys(&mut rng, nr, card, float),
            );
            let (lk2, rk2) = (
                logical_keys(&mut rng, nl, 4, false),
                logical_keys(&mut rng, nr, 4, false),
            );
            let second = |keys: &[Option<u64>]| {
                let kind2 = if second_is_str {
                    RefKey::Utf8
                } else {
                    RefKey::Int32AgainstInt64
                };
                let s = ref_key_column(kind2, keys, 4, false);
                s.derived("k2", s.data().clone())
            };
            let left = DataFrame::new(vec![
                ref_key_column(kind, &lk, card, false),
                second(&lk2),
                Series::from("l", (0..nl as i64).collect::<Vec<_>>()),
            ])
            .unwrap();
            let right = DataFrame::new(vec![
                ref_key_column(kind, &rk, card, true),
                second(&rk2),
                Series::from("r", (0..nr as i64).collect::<Vec<_>>()),
            ])
            .unwrap();
            for o in ref_options(kind) {
                let norm = |a: &[Option<u64>], b: &[Option<u64>]| -> Vec<Option<String>> {
                    a.iter()
                        .zip(b)
                        .map(|(&x, &y)| {
                            Some(format!(
                                "{}|{}",
                                ref_norm(kind, x, card, o)?,
                                ref_norm(RefKey::Int64, y, 4, o)?
                            ))
                        })
                        .collect()
                };
                let (ln, rn) = (norm(&lk, &lk2), norm(&rk, &rk2));
                for how in [RefHow::Inner, RefHow::Left, RefHow::Outer] {
                    let out = ref_join(&left, &right, &["k", "k2"], how, o);
                    let got: Vec<_> = row_ids(&out, "l")
                        .into_iter()
                        .zip(row_ids(&out, "r"))
                        .collect();
                    assert_eq!(
                        got,
                        ref_pairs(&ln, &rn, how),
                        "{kind:?}+{second_is_str} {nl}x{nr} {how:?} {o:?}"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Long joins with several non-key columns per side: the gather of every
// output column (in parallel past `PAR_MIN_LEN` rows), null slots for
// unmatched rows, date formats, and right columns renamed after a left
// column and after an earlier renamed right column.
// ---------------------------------------------------------------------------

#[test]
fn test_long_joins_gather_every_column_like_rows_picked_by_index() {
    let mut rng = Lcg(13);
    let (nl, nr, card) = (90_000, 3_000, 3_300);
    let lk = logical_keys(&mut rng, nl, card, false);
    let rk = logical_keys(&mut rng, nr, card, false);
    let text = |rng: &mut Lcg, n: usize, prefix: &str| -> Vec<Option<String>> {
        (0..n)
            .map(|_| match rng.below(10) {
                0 => None,
                v => Some(format!("{prefix}{v}")),
            })
            .collect()
    };
    let utf8 = |name: &str, values: Vec<Option<String>>| {
        Series::new(
            name,
            std::sync::Arc::new(arrow::array::StringArray::from(values)),
        )
    };
    let days = |rng: &mut Lcg, n: usize| -> Vec<i32> {
        (0..n).map(|_| 18_000 + rng.below(2_000) as i32).collect()
    };
    let left = DataFrame::new(vec![
        ref_key_column(RefKey::Int64, &lk, card, false),
        Series::from_date32("d", days(&mut rng, nl)).with_date_format("DD/MM/YYYY"),
        utf8("s", text(&mut rng, nl, "l")),
        Series::from("l", (0..nl as i64).collect::<Vec<_>>()),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from_date32("d", days(&mut rng, nr)).with_date_format("YYYY/MM/DD"),
        ref_key_column(RefKey::Int64, &rk, card, true),
        utf8("d_right", text(&mut rng, nr, "r")),
        utf8("t", text(&mut rng, nr, "t")),
        Series::from("r", (0..nr as i64).collect::<Vec<_>>()),
    ])
    .unwrap();
    let o = opts(true, true);
    let ln: Vec<_> = lk
        .iter()
        .map(|&k| ref_norm(RefKey::Int64, k, card, o))
        .collect();
    let rn: Vec<_> = rk
        .iter()
        .map(|&k| ref_norm(RefKey::Int64, k, card, o))
        .collect();
    // (output name, source frame is left, source name)
    let layout = [
        ("k", true, "k"),
        ("d", true, "d"),
        ("s", true, "s"),
        ("l", true, "l"),
        ("d_right", false, "d"),
        ("d_right_right", false, "d_right"),
        ("t", false, "t"),
        ("r", false, "r"),
    ];
    for how in [RefHow::Inner, RefHow::Left, RefHow::Outer] {
        let out = ref_join(&left, &right, &["k"], how, o);
        let pairs = ref_pairs(&ln, &rn, how);
        assert!(pairs.len() >= 65_536, "{how:?}: {} rows", pairs.len());
        assert_eq!(out.shape(), (pairs.len(), layout.len()), "{how:?}");
        assert_eq!(
            names(&out),
            layout.iter().map(|c| c.0.to_string()).collect::<Vec<_>>()
        );
        let all: Vec<usize> = (0..pairs.len()).collect();
        let formatted = |df: &DataFrame, name: &str| {
            let col = df.column(name).unwrap();
            col.format_values(&(0..col.len()).collect::<Vec<_>>())
        };
        let right_keys = formatted(&right, "k");
        for (name, from_left, source) in layout {
            let src = if from_left { &left } else { &right };
            let got = out.column(name).unwrap();
            let want_dtype = src.column(source).unwrap().dtype();
            assert_eq!(got.dtype(), want_dtype, "{how:?} {name}");
            let src = formatted(src, source);
            let want: Vec<&str> = pairs
                .iter()
                .map(|&(l, r)| match if from_left { l } else { r } {
                    Some(i) => src[i as usize].as_str(),
                    // A right-only row of an outer join shows the right key.
                    None if name == "k" => right_keys[r.expect("one side") as usize].as_str(),
                    None => "null",
                })
                .collect();
            assert_eq!(got.format_values(&all), want, "{how:?} {name}");
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-key joins on integer keys whose value range decides between direct
// numbering and hashing: all-null pairs, disjoint ranges, a span of exactly
// the row count, sparse keys, the ends of the 64-bit types and signed
// against unsigned keys. The second key cycles through three values.
// ---------------------------------------------------------------------------

// Integer keys, `None` for null.
type IntKeys = Vec<Option<i128>>;

fn int_key_column(dtype: &str, values: &[Option<i128>]) -> Series {
    match dtype {
        "Int64" => Series::from(
            "k",
            values
                .iter()
                .map(|v| v.map(|v| v as i64))
                .collect::<Vec<_>>(),
        ),
        "UInt64" => Series::from(
            "k",
            values
                .iter()
                .map(|v| v.map(|v| v as u64))
                .collect::<Vec<_>>(),
        ),
        "Int32" => Series::from(
            "k",
            values
                .iter()
                .map(|v| v.map(|v| v as i32))
                .collect::<Vec<_>>(),
        ),
        other => unreachable!("{other}"),
    }
}

fn int_key_frame(dtype: &str, values: &[Option<i128>], row: &str) -> DataFrame {
    let n = values.len();
    DataFrame::new(vec![
        int_key_column(dtype, values),
        Series::from("k2", (0..n).map(|i| (i % 3) as i32).collect::<Vec<_>>()),
        Series::from(row, (0..n as i64).collect::<Vec<_>>()),
    ])
    .unwrap()
}

#[test]
fn test_multi_key_joins_on_integer_key_ranges_match_a_reference() {
    let mut rng = Lcg(17);
    let mut random = |n: usize, lo: i128, span: u64, null_pct: u64| -> Vec<Option<i128>> {
        (0..n)
            .map(|_| (rng.below(100) >= null_pct).then(|| lo + rng.below(span) as i128))
            .collect()
    };
    let (nl, nr) = (60usize, 40usize);
    let total = (nl + nr) as i128;
    // A span of `span` values from `lo`: both ends present on the left.
    let spanning = |mut v: Vec<Option<i128>>, lo: i128, span: i128| {
        v[0] = Some(lo);
        v[1] = Some(lo + span - 1);
        v
    };
    let i64_min = i64::MIN as i128;
    let i64_max = i64::MAX as i128;
    let u64_max = u64::MAX as i128;
    let cases: Vec<(&str, &str, IntKeys, &str, IntKeys)> = vec![
        ("all null", "Int64", vec![None; nl], "Int64", vec![None; nr]),
        (
            "left all null",
            "Int64",
            vec![None; nl],
            "Int64",
            random(nr, 0, 10, 20),
        ),
        (
            "right all null",
            "Int64",
            random(nl, 0, 10, 20),
            "Int64",
            vec![None; nr],
        ),
        (
            "disjoint",
            "Int64",
            random(nl, 0, 30, 10),
            "Int64",
            random(nr, 50, 30, 10),
        ),
        (
            "span rows - 1",
            "Int64",
            spanning(random(nl, -20, 20, 10), -20, total - 1),
            "Int64",
            random(nr, -20, 20, 10),
        ),
        (
            "span rows",
            "Int64",
            spanning(random(nl, -20, 20, 10), -20, total),
            "Int64",
            random(nr, -20, 20, 10),
        ),
        (
            "sparse",
            "Int64",
            random(nl, 0, 12, 10)
                .into_iter()
                .map(|v| v.map(|v| v * 1_000_003))
                .collect(),
            "Int64",
            random(nr, 0, 12, 10)
                .into_iter()
                .map(|v| v.map(|v| v * 1_000_003))
                .collect(),
        ),
        (
            "near i64::MIN",
            "Int64",
            random(nl, i64_min, 20, 10),
            "Int64",
            random(nr, i64_min, 20, 10),
        ),
        (
            "near i64::MAX",
            "Int64",
            random(nl, i64_max - 19, 20, 10),
            "Int64",
            random(nr, i64_max - 19, 20, 10),
        ),
        (
            "near u64::MAX",
            "UInt64",
            random(nl, u64_max - 19, 20, 10),
            "UInt64",
            random(nr, u64_max - 19, 20, 10),
        ),
        (
            "Int32 around 0 vs UInt64",
            "Int32",
            random(nl, -10, 30, 10),
            "UInt64",
            random(nr, 0, 20, 10),
        ),
        (
            "negative Int64 vs UInt64 above i64::MAX",
            "Int64",
            random(nl, -10, 20, 10),
            "UInt64",
            random(nr, i64_max - 9, 20, 10),
        ),
    ];
    for (label, lt, lv, rt, rv) in cases {
        let (left, right) = (int_key_frame(lt, &lv, "l"), int_key_frame(rt, &rv, "r"));
        for nulls_equal in [true, false] {
            let o = opts(nulls_equal, true);
            let norm = |values: &[Option<i128>]| -> Vec<Option<String>> {
                values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| match v {
                        Some(v) => Some(format!("{v}|{}", i % 3)),
                        None => nulls_equal.then(|| format!("null|{}", i % 3)),
                    })
                    .collect()
            };
            let (ln, rn) = (norm(&lv), norm(&rv));
            // An outer join casts both keys to `Int64`, which cannot hold
            // the right keys above `i64::MAX`.
            let hows: &[RefHow] = if label.ends_with("above i64::MAX") {
                &[RefHow::Inner, RefHow::Left]
            } else {
                &[RefHow::Inner, RefHow::Left, RefHow::Outer]
            };
            for &how in hows {
                let out = ref_join(&left, &right, &["k", "k2"], how, o);
                let got: Vec<_> = row_ids(&out, "l")
                    .into_iter()
                    .zip(row_ids(&out, "r"))
                    .collect();
                assert_eq!(
                    got,
                    ref_pairs(&ln, &rn, how),
                    "{label} {how:?} nulls_equal={nulls_equal}"
                );
            }
        }
    }
}

// Helper for join tests: creates a departments DataFrame (4 rows, 2 cols).
fn load_departments() -> DataFrame {
    let dept_id = Series::from("department_id", vec![10i32, 20, 30, 50]);
    let dept_name = Series::from(
        "department_name",
        vec!["Engineering", "Marketing", "Sales", "Finance"],
    );
    DataFrame::new(vec![dept_id, dept_name]).unwrap()
}

// Helper for join tests: creates an employees DataFrame (5 rows, 3 cols).
fn load_employees() -> DataFrame {
    let emp_id = Series::from("employee_id", vec![1i32, 2, 3, 4, 5]);
    let emp_name = Series::from(
        "employee_name",
        vec!["Alice", "Bob", "Charlie", "David", "Eve"],
    );
    let dept_id = Series::from("department_id", vec![10i32, 20, 40, 10, 30]);
    DataFrame::new(vec![emp_id, emp_name, dept_id]).unwrap()
}

#[test]
fn test_join_inner_basic() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_inner(&dept, "department_id", "department_id")
        .unwrap();

    assert_eq!(result.shape().0, 4);
    let cols = result.column_names();
    assert!(cols.contains(&"employee_name"));
    assert!(cols.contains(&"department_name"));
    assert!(!cols.contains(&"employee_id_right"));

    let mut names: Vec<_> = (0..result.shape().0)
        .map(|i| {
            let r = result.row(i).unwrap();
            format!("{}|{}", r[1], r[3])
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec![
            "Alice|Engineering",
            "Bob|Marketing",
            "David|Engineering",
            "Eve|Sales",
        ]
    );
}

#[test]
fn test_join_inner_no_matches_returns_empty() {
    let emp = load_employees();
    let small = make_int_df(vec![("id", vec![99i32]), ("x", vec![0])]);
    let result = emp.join_inner(&small, "employee_id", "id").unwrap();
    assert_eq!(result.shape().0, 0);
}

#[test]
fn test_join_inner_one_to_many() {
    let left = make_int_df(vec![("a", vec![1i32, 2]), ("b", vec![10, 20])]);
    let right = DataFrame::new(vec![
        Series::from("a", vec![1i32, 1, 2]),
        Series::from("c", vec!["foo", "bar", "baz"]),
    ])
    .unwrap();
    let result = left.join_inner(&right, "a", "a").unwrap();
    assert_eq!(result.shape().0, 3);
}

#[test]
fn test_join_left_keeps_unmatched() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_left(&dept, "department_id", "department_id")
        .unwrap();

    assert_eq!(result.shape().0, 5);
    let charlie = result.rows(&[2]).unwrap();
    assert_eq!(charlie[0][1], "Charlie");
    assert_eq!(charlie[0][3], "null");
}

#[test]
fn test_join_left_all_right_cols_null_for_unmatched() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_left(&dept, "department_id", "department_id")
        .unwrap();

    let row3 = result.row(2).unwrap();
    assert_eq!(row3[1], "Charlie");
    assert!(row3[3] == "null");
}

#[test]
fn test_join_inner_above_parallel_threshold() {
    // Left side long enough to take the parallel path when the `rayon`
    // feature is enabled; output must keep left-row order either way.
    let len = 200_000usize;
    let left_ids: Vec<i32> = (0..len).map(|i| i as i32).collect();
    let left_vals: Vec<i32> = (0..len).map(|i| (i % 1000) as i32).collect();
    let left = DataFrame::new(vec![
        Series::from("id", left_ids),
        Series::from("v", left_vals),
    ])
    .unwrap();

    let right_ids: Vec<i32> = (0..len).step_by(2).map(|i| i as i32).collect();
    let right_vals: Vec<i32> = right_ids.iter().map(|i| i * 10).collect();
    let right = DataFrame::new(vec![
        Series::from("id", right_ids),
        Series::from("w", right_vals),
    ])
    .unwrap();

    let joined = left.join_inner(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len / 2, 3));
    // Spot-check that left-row order is preserved in the output.
    let first = joined.row(0).unwrap();
    assert_eq!(first[0], "0");
    assert_eq!(first[2], "0");
    let last = joined.row(len / 2 - 1).unwrap();
    assert_eq!(last[0], (len - 2).to_string());
}

#[test]
fn test_join_left_above_parallel_threshold_with_unmatched() {
    // Every third left row matches; the rest must produce null right columns
    // while the output keeps left-row order.
    let len = 200_000usize;
    let left_ids: Vec<i32> = (0..len).map(|i| i as i32).collect();
    let left = DataFrame::new(vec![Series::from("id", left_ids)]).unwrap();
    let right_ids: Vec<i32> = (0..len).step_by(3).map(|i| i as i32).collect();
    let right = DataFrame::new(vec![
        Series::from("id", right_ids),
        Series::from("w", vec![1i32; (0..len).step_by(3).count()]),
    ])
    .unwrap();

    let joined = left.join_left(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len, 2));
    assert_eq!(joined.row(0).unwrap()[1], "1");
    assert_eq!(joined.row(1).unwrap()[1], "null");
    assert_eq!(joined.row(2).unwrap()[1], "null");
    assert_eq!(joined.row(3).unwrap()[1], "1");
}

#[test]
fn test_join_outer_above_parallel_threshold() {
    // Outer join through the parallel scan, including the sequential
    // right-only row append: half the left rows match, half are unmatched,
    // and one right row has no left counterpart.
    let len = 200_000usize;
    let left = DataFrame::new(vec![Series::from(
        "id",
        (0..len).map(|i| i as i32).collect::<Vec<_>>(),
    )])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", (0..100_000).collect::<Vec<i32>>()),
        Series::from("w", vec![7i32; 100_000]),
    ])
    .unwrap();

    let joined = left.join_outer(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len, 2));
    assert_eq!(joined.row(0).unwrap()[1], "7");
    assert_eq!(joined.row(99_999).unwrap()[1], "7");
    assert_eq!(joined.row(100_000).unwrap()[0], "100000");
    assert_eq!(joined.row(100_000).unwrap()[1], "null");
    assert_eq!(joined.row(len - 1).unwrap()[0], "199999");
    assert_eq!(joined.row(len - 1).unwrap()[1], "null");
}

#[test]
fn test_join_outer_above_parallel_threshold_right_only_rows() {
    // The right-only row (id 300000) must be appended after the matched
    // and unmatched-left rows, with the key overlaid on the key column.
    let len = 200_000usize;
    let left = DataFrame::new(vec![Series::from(
        "id",
        (0..len).map(|i| i as i32).collect::<Vec<_>>(),
    )])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", (0..100_000).chain([300_000]).collect::<Vec<i32>>()),
        Series::from("w", vec![7i32; 100_001]),
    ])
    .unwrap();

    let joined = left.join_outer(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len + 1, 2));
    let last = joined.row(len).unwrap();
    assert_eq!(last[0], "300000");
    assert_eq!(last[1], "7");
}

#[test]
fn test_join_inner_string_keys_above_parallel_threshold() {
    let len = 200_000usize;
    let left = DataFrame::new(vec![Series::from(
        "k",
        (0..len)
            .map(|i| format!("key-{}", i % 100_000))
            .collect::<Vec<_>>(),
    )])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from(
            "k",
            (0..100_000)
                .map(|i| format!("key-{}", i))
                .collect::<Vec<_>>(),
        ),
        Series::from("w", vec![3i32; 100_000]),
    ])
    .unwrap();

    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (len, 2));
    assert_eq!(joined.row(0).unwrap()[0], "key-0");
    assert_eq!(joined.row(1).unwrap()[0], "key-1");
    assert_eq!(joined.row(len - 1).unwrap()[0], "key-99999");
}

#[test]
fn test_join_outer_keeps_all_both_sides() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_outer(&dept, "department_id", "department_id")
        .unwrap();

    let rows = result.shape().0;
    assert!(rows >= 5);
    assert!(rows <= 7);

    let seen_depts: Vec<String> = (0..rows)
        .map(|i| {
            let r = result.row(i).unwrap();
            format!("{}|{}", r[3], r[1])
        })
        .collect();

    assert!(seen_depts.contains(&"Finance|null".to_string()));
    assert!(seen_depts.contains(&"null|Charlie".to_string()));
}

#[test]
fn test_join_outer_unmatched_right_row() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_outer(&dept, "department_id", "department_id")
        .unwrap();

    let finance_row = (0..result.shape().0)
        .find(|&i| {
            let r = result.row(i).unwrap();
            r[3] == "Finance"
        })
        .map(|i| result.row(i).unwrap());

    assert!(finance_row.is_some());
    let fr = finance_row.unwrap();
    assert_eq!(fr[3], "Finance");
    assert_eq!(fr[1], "null");
}

#[test]
fn test_join_outer_unmatched_left_row() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_outer(&dept, "department_id", "department_id")
        .unwrap();

    let charlie_row = (0..result.shape().0)
        .find(|&i| {
            let r = result.row(i).unwrap();
            r[1] == "Charlie"
        })
        .map(|i| result.row(i).unwrap());

    assert!(charlie_row.is_some());
    let cr = charlie_row.unwrap();
    assert_eq!(cr[1], "Charlie");
    assert_eq!(cr[3], "null");
}

#[test]
fn test_join_outer_null_left_key_keeps_null() {
    // Regression: the outer-join key overlay used to read the raw buffer
    // value for null left keys instead of producing a null.
    let left = DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), None]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), Some(2)]),
        Series::from("rv", vec![100i32, 200]),
    ])
    .unwrap();

    let joined = left.join_outer(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 3);

    let rows: Vec<Vec<String>> = (0..joined.shape().0)
        .map(|i| joined.row(i).unwrap())
        .collect();
    // Unmatched left row with null key: key column stays null.
    assert!(rows.contains(&vec![
        "null".to_string(),
        "20".to_string(),
        "null".to_string()
    ]));
    // Right-only row overlays the right key value.
    assert!(rows.contains(&vec![
        "2".to_string(),
        "null".to_string(),
        "200".to_string()
    ]));
}

#[test]
fn test_join_column_collision_renames() {
    let left = make_int_df(vec![("id", vec![1i32]), ("name", vec![10])]);
    let right = make_int_df(vec![("id", vec![1i32]), ("name", vec![20])]);
    let result = left.join_inner(&right, "id", "id").unwrap();
    let cols = result.column_names();
    assert!(cols.contains(&"name"));
    assert!(cols.contains(&"name_right"));
}

#[test]
fn test_join_column_collision_double_rename_unique() {
    let left = make_int_df(vec![("id", vec![1i32]), ("name", vec![10])]);
    let right = make_int_df(vec![
        ("id", vec![1i32]),
        ("name", vec![20]),
        ("name_right", vec![30]),
    ]);
    let result = left.join_inner(&right, "id", "id").unwrap();
    let cols = result.column_names();
    assert!(cols.contains(&"name"));
    assert!(cols.contains(&"name_right"));
    assert!(cols.contains(&"name_right_right"));
    assert_eq!(cols.len(), 4);
}

#[test]
fn test_join_string_null_key_does_not_match_literal_null() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![Some("null"), None]),
        Series::from("lv", vec![1i32, 2]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![Some("null")]),
        Series::from("rv", vec![10i32]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 1);
}

#[test]
fn test_join_error_key_not_found() {
    let df = load_employees();
    let err = df.join_inner(&df, "missing", "employee_id");
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::ColumnNotFound(_))));
}

#[test]
fn test_join_with_date64_key() {
    let left = DataFrame::new(vec![
        Series::from_date64("d", vec![0, 86400000, 2 * 86400000]),
        Series::from("val", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from_date64("d", vec![0, 2 * 86400000]),
        Series::from("score", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "d", "d").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_with_timestamp_ms_key() {
    let left = DataFrame::new(vec![
        Series::from_timestamp_ms("ts", vec![0, 1000, 2000]),
        Series::from("val", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from_timestamp_ms("ts", vec![0, 2000]),
        Series::from("score", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "ts", "ts").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_with_timestamp_second_key() {
    let left = DataFrame::new(vec![
        Series::new(
            "ts",
            std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![0i64, 1, 2])),
        ),
        Series::from("val", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::new(
            "ts",
            std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![0i64, 2])),
        ),
        Series::from("score", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "ts", "ts").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_utf8_numeric_key_domain_error() {
    let left = DataFrame::new(vec![Series::from("k", vec!["a", "b"])]).unwrap();
    let right = DataFrame::new(vec![Series::from("k", vec![1i32, 2])]).unwrap();
    let err = left.join_inner(&right, "k", "k").unwrap_err();
    assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
}

#[test]
fn test_join_cross_numeric_domain_unified() {
    // Int32 and Float64 keys compare in the f64 domain: 1 == 1.0.
    let left = DataFrame::new(vec![
        Series::from("k", vec![1i32, 2]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0f64, 3.0]),
        Series::from("rv", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 1);
    assert_eq!(joined.row(0).unwrap(), vec!["1", "10", "100"]);
}

#[test]
fn test_join_on_string_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec!["a", "b", "c"]),
        Series::from("lv", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec!["a", "c", "d"]),
        Series::from("rv", vec![10i32, 30, 40]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_on_string_key_outer() {
    let left = DataFrame::new(vec![
        Series::from("k", vec!["a", "b"]),
        Series::from("lv", vec![1i32, 2]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec!["b", "c"]),
        Series::from("rv", vec![20i32, 30]),
    ])
    .unwrap();
    let joined = left.join_outer(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_on_string_key_left() {
    let left = DataFrame::new(vec![
        Series::from("k", vec!["a", "b", "c"]),
        Series::from("lv", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec!["a", "c"]),
        Series::from("rv", vec![10i32, 30]),
    ])
    .unwrap();
    let joined = left.join_left(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_on_float64_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![1.0, 2.0, 3.0]),
        Series::from("lv", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0, 3.0]),
        Series::from("rv", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_on_float64_key_outer() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![1.0, 2.0]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![2.0, 3.0]),
        Series::from("rv", vec![200i32, 300]),
    ])
    .unwrap();
    let joined = left.join_outer(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_on_float32_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![1.0f32, 2.0]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0f32, 2.0]),
        Series::from("rv", vec![100i32, 200]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_on_boolean_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![true, false, true]),
        Series::from("lv", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![true, false]),
        Series::from("rv", vec![10i32, 20]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_int64_non_key_columns() {
    let left = DataFrame::new(vec![
        Series::from("id", vec![1i32, 2, 3]),
        Series::from("big", vec![100i64, 200, 300]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![1i32, 3]),
        Series::from("score", vec![10i64, 30]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_int64_ids_above_2_pow_53_do_not_merge() {
    let base = 1i64 << 53;
    let left = DataFrame::new(vec![
        Series::from("id", vec![base, base + 1]),
        Series::from("l", vec!["x", "y"]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![base + 1]),
        Series::from("r", vec!["only-y"]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "id", "id").unwrap();
    assert_eq!(joined.shape().0, 1);
    assert_eq!(joined.row(0).unwrap()[1], "y");
}

#[test]
fn test_join_uint64_near_max_is_exact() {
    let left = DataFrame::new(vec![Series::from("id", vec![u64::MAX, u64::MAX - 1])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![u64::MAX]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    assert_eq!(left.join_inner(&right, "id", "id").unwrap().shape().0, 1);
}

#[test]
fn test_join_int_float_match_only_exact_values() {
    let left = DataFrame::new(vec![Series::from("k", vec![1i64, 2, (1i64 << 53) + 1])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0f64, 2.5, (1i64 << 53) as f64]),
        Series::from("v", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 1);
    assert_eq!(joined.row(0).unwrap(), vec!["1", "10"]);
}

#[test]
fn test_join_rejects_mixed_temporal_units() {
    use arrow::datatypes::TimeUnit;
    let left = DataFrame::new(vec![Series::from_date32("k", vec![19701])]).unwrap();
    let right = DataFrame::new(vec![
        ts_series("k", TimeUnit::Second, vec![19701]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    for res in [
        left.join_inner(&right, "k", "k"),
        left.join_left(&right, "k", "k"),
        left.join_outer(&right, "k", "k"),
    ] {
        assert!(matches!(res, Err(RusticFramesError::TypeMismatch(_))));
    }

    let ms = DataFrame::new(vec![ts_series("k", TimeUnit::Millisecond, vec![1])]).unwrap();
    let s = DataFrame::new(vec![ts_series("k", TimeUnit::Second, vec![1])]).unwrap();
    assert!(ms.join_inner(&s, "k", "k").is_err());
}

#[test]
fn test_join_rejects_bool_with_int() {
    let left = DataFrame::new(vec![Series::from("k", vec![true, false])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1i32, 0]),
        Series::from("v", vec![1i32, 2]),
    ])
    .unwrap();
    assert!(matches!(
        left.join_inner(&right, "k", "k"),
        Err(RusticFramesError::TypeMismatch(_))
    ));
}

#[test]
fn test_join_timestamps_same_unit_different_tz_match() {
    use arrow::array::TimestampSecondArray;
    let utc = Series::new(
        "k",
        std::sync::Arc::new(TimestampSecondArray::from(vec![10i64]).with_timezone("UTC")),
    );
    let naive = ts_series("k", arrow::datatypes::TimeUnit::Second, vec![10]);
    let left = DataFrame::new(vec![utc]).unwrap();
    let right = DataFrame::new(vec![naive, Series::from("v", vec![1i32])]).unwrap();
    assert_eq!(left.join_inner(&right, "k", "k").unwrap().shape().0, 1);
    assert_eq!(left.join_outer(&right, "k", "k").unwrap().shape().0, 1);
}

#[test]
fn test_join_outer_int32_with_int64_keys() {
    let left = DataFrame::new(vec![
        Series::from("id", vec![1i32, 2]),
        Series::from("l", vec!["a", "b"]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![2i64, 3]),
        Series::from("r", vec![20i32, 30]),
    ])
    .unwrap();
    let joined = left.join_outer(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (3, 3));
    let id = joined.column("id").unwrap();
    assert_eq!(id.dtype(), &arrow::datatypes::DataType::Int64);
    assert_eq!(
        sorted_rows(&joined),
        vec![
            vec!["1", "a", "null"],
            vec!["2", "b", "20"],
            vec!["3", "null", "30"]
        ]
    );
}

#[test]
fn test_join_outer_mixed_widths_and_signedness() {
    // u32 x i8 -> Int64; u8 x u16 -> UInt16; i32 x f32 -> Float64.
    let cases: Vec<(Series, Series, arrow::datatypes::DataType)> = vec![
        (
            Series::from("k", vec![1u32, 4_000_000_000]),
            Series::from("k", vec![-1i8, 1]),
            arrow::datatypes::DataType::Int64,
        ),
        (
            Series::from("k", vec![1u8]),
            Series::from("k", vec![1u16, 300]),
            arrow::datatypes::DataType::UInt16,
        ),
        (
            Series::from("k", vec![1i32]),
            Series::from("k", vec![1.0f32, 2.5]),
            arrow::datatypes::DataType::Float64,
        ),
    ];
    for (l, r, expected) in cases {
        let left = DataFrame::new(vec![l]).unwrap();
        let right = DataFrame::new(vec![r, Series::from("v", vec![0i32, 1])]).unwrap();
        let joined = left.join_outer(&right, "k", "k").unwrap();
        assert_eq!(joined.column("k").unwrap().dtype(), &expected);
        assert_eq!(joined.column("k").unwrap().data().null_count(), 0);
    }
}

#[test]
fn test_join_outer_uint64_overflowing_int64_errors_instead_of_wrapping() {
    let left = DataFrame::new(vec![Series::from("k", vec![-1i64])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![u64::MAX]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    assert!(left.join_outer(&right, "k", "k").is_err());
}
