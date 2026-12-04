//! Multi-column joins. Expected values come from pandas `merge` on the
//! same inputs, except for row order (left order, then unmatched right rows
//! for outer joins). A missing key (null, and NaN in float columns) matches
//! a missing key on the other side, as in pandas.

use crate::{DataFrame, JoinOptions, RusticFramesError, Series};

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
        l.join_outer_on(&r, &["a", "b"], &["a", "b"]).unwrap(),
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
    let outer = l.join_outer_on(&r2, &["a", "b"], &["a", "b"]).unwrap();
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
    let outer = l.join_outer(&r, "k", "k").unwrap();
    want.push(["2", "null", "30"]);
    assert_eq!(
        rows(&outer),
        vv(&want.iter().map(|r| &r[..]).collect::<Vec<_>>())
    );
    // The multi-key path agrees.
    let two = l.join_outer_on(&r, &["k"], &["k"]).unwrap();
    assert_eq!(rows(&two), rows(&outer));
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
    let col = df.select(name).unwrap();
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

fn opts(nulls_equal: bool, nan_is_null: bool) -> JoinOptions {
    JoinOptions {
        nulls_equal,
        nan_is_null,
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
#[ignore = "parity: join options not implemented yet"]
fn test_default_join_options_are_pandas() {
    let o = JoinOptions::default();
    assert!(o.nulls_equal && o.nan_is_null);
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
#[ignore = "parity: join options not implemented yet"]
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
    let col = df.select(from).unwrap();
    let mut cols: Vec<Series> = df.columns().to_vec();
    cols.insert(1, col.derived(to, col.data().clone()));
    DataFrame::new(cols).unwrap()
}

#[test]
#[ignore = "parity: join options not implemented yet"]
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
#[ignore = "parity: join options not implemented yet"]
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
