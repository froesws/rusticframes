//! Joins built once and probed in parts, for the streaming executor.
//!
//! [`JoinBuild::new`] numbers the keys of a join's right side once and
//! groups the right rows by key. [`JoinBuild::probe`] then joins any part
//! of the left side with it, and [`JoinBuild::unmatched`] gives, for an
//! outer join, the right rows that no part matched. A left side cut into
//! consecutive parts, probed part by part and stacked in order (then, for
//! an outer join, the unmatched rows), gives what the eager join gives
//! over the whole left side, bit for bit: the same rows in the same order
//! (each left row's matches in right-row order; for an outer join, then
//! the right rows without a match in right-row order), names, dtypes and
//! values, taken and cast by the eager join's code. Keys match as in the
//! eager join: by exact value, null and NaN as [`JoinOptions`] says.
//!
//! The eager join builds on the shorter side when the right one is much
//! longer, and puts its pairs back in this order; this always builds on
//! the right.
//!
//! A part fails as the eager join would over that part's rows (an outer
//! join's key that does not fit the keys' common type), and
//! [`JoinBuild::fits`] says whether the eager join would fail on the size
//! of the whole left side; callers then join the whole input eagerly for
//! the eager result or error.

#![cfg_attr(not(test), allow(dead_code, reason = "M4: used by the next commit"))]

use super::{JoinOptions, JoinType};
use crate::{DataFrame, RusticFramesError};
use std::marker::PhantomData;

/// A join's right side, its keys numbered and its rows grouped by key (see
/// the [module documentation](self)).
pub(crate) struct JoinBuild<'a> {
    right: PhantomData<&'a DataFrame>,
}

impl<'a> JoinBuild<'a> {
    /// The right side `right` of a join of kind `how` on the key columns
    /// `left_on` (of the left side) and `right_on` (of `right`), with
    /// `options`. Fails when the keys are not as the eager join wants them
    /// (as many on each side, columns of `right` with join semantics) or
    /// when `right` has too many rows to be indexed with `u32`.
    pub(crate) fn new(
        _right: &'a DataFrame,
        _left_on: &[&str],
        _right_on: &[&str],
        _how: JoinType,
        _options: JoinOptions,
    ) -> Result<JoinBuild<'a>, RusticFramesError> {
        todo!("M4: build a join's right side")
    }

    /// The join of `left` (a part of the left side) with the right side,
    /// as the eager join gives its rows; for an outer join, without the
    /// right rows that match nothing (see [`JoinBuild::unmatched`]). Fails
    /// as the eager join over these rows fails.
    pub(crate) fn probe(&self, _left: &DataFrame) -> Result<DataFrame, RusticFramesError> {
        todo!("M4: probe a join's build with a part of its left side")
    }

    /// For an outer join, after every part was probed: the right rows no
    /// part matched, in right-row order, with nulls for the left columns,
    /// as the eager outer join gives them after the matched rows; `None`
    /// for other joins. Fails as the eager join over these rows fails, or
    /// when no part was probed (the left columns are not known).
    pub(crate) fn unmatched(&self) -> Result<Option<DataFrame>, RusticFramesError> {
        todo!("M4: an outer join's unmatched right rows")
    }

    /// Whether the eager join of the rows probed so far with the right side
    /// would not fail on their number: its row indices must fit `u32`, and
    /// a join on several keys must have fewer than `u32::MAX` rows on both
    /// sides together.
    pub(crate) fn fits(&self) -> bool {
        todo!("M4: whether the probed rows fit the eager join")
    }

    /// Whether the composite keys of the right rows were numbered again on
    /// the way, as they would not fit a `u64` (for the tests).
    #[cfg(test)]
    fn renumbers(&self) -> bool {
        todo!("M4: whether composite keys were numbered again")
    }

    /// Counts `rows` rows as probed so far (for the tests).
    #[cfg(test)]
    fn set_probed(&self, _rows: usize) {
        todo!("M4: count probed rows")
    }
}

/// Parts probed so far by every join in the process, for the tests to
/// check that a join was streamed (it only grows, so concurrent tests can
/// only add to it).
#[cfg(test)]
pub(crate) fn parts_probed() -> usize {
    todo!("M4: count the parts probed")
}

#[cfg(test)]
mod tests {
    use super::{JoinBuild, JoinOptions, JoinType};
    use crate::test_util::{Lcg, assert_bit_identical};
    use crate::{DataFrame, RusticFramesError, Series};
    use arrow::array::{
        ArrayRef, BooleanArray, Date32Array, Float64Array, Int32Array, Int64Array, StringArray,
        TimestampNanosecondArray, UInt8Array, UInt64Array,
    };
    use std::ops::Range;
    use std::sync::Arc;

    const HOWS: [JoinType; 3] = [JoinType::Inner, JoinType::Left, JoinType::Outer];

    // Rows `range` of `df`.
    fn rows(df: &DataFrame, range: Range<usize>) -> DataFrame {
        let columns = df
            .columns()
            .iter()
            .map(|s| s.with_data(s.data().slice(range.start, range.len())))
            .collect();
        DataFrame::new(columns).unwrap()
    }

    // Ways to cut `n` rows: whole, one row a part, two and three rows a
    // part, and uneven parts with empty ones.
    fn cuts(n: usize) -> Vec<Vec<usize>> {
        vec![
            vec![],
            (1..n).collect(),
            (2..n).step_by(2).collect(),
            (3..n).step_by(3).collect(),
            vec![0, 1.min(n), 1.min(n), 5.min(n), n],
        ]
    }

    // `left` cut before each row of `cuts`, each part joined with `right`
    // built once, stacked in order, then the unmatched rows of an outer
    // join.
    fn in_parts(
        left: &DataFrame,
        right: &DataFrame,
        on: (&[&str], &[&str]),
        how: JoinType,
        options: JoinOptions,
        cuts: &[usize],
    ) -> Result<DataFrame, RusticFramesError> {
        let build = JoinBuild::new(right, on.0, on.1, how, options)?;
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(left.shape().0);
        let mut parts = bounds
            .windows(2)
            .map(|w| build.probe(&rows(left, w[0]..w[1])))
            .collect::<Result<Vec<_>, _>>()?;
        parts.extend(build.unmatched()?);
        assert!(build.fits());
        DataFrame::concat(&parts)
    }

    fn eager(
        left: &DataFrame,
        right: &DataFrame,
        on: (&[&str], &[&str]),
        how: JoinType,
        options: JoinOptions,
    ) -> Result<DataFrame, RusticFramesError> {
        let join = match how {
            JoinType::Inner => DataFrame::join_inner_with,
            JoinType::Left => DataFrame::join_left_with,
            JoinType::Outer => DataFrame::join_outer_with,
        };
        join(left, right, on.0, on.1, options)
    }

    fn every_option() -> Vec<JoinOptions> {
        let mut out = Vec::new();
        for nulls_equal in [true, false] {
            for nan_is_null in [true, false] {
                out.push(
                    JoinOptions::new()
                        .nulls_equal(nulls_equal)
                        .nan_is_null(nan_is_null),
                );
            }
        }
        out
    }

    // Asserts that `left` joined with `right` in parts, however it is cut,
    // is the eager join bit for bit, with every kind and option, or fails
    // when the eager join fails.
    #[track_caller]
    fn check(left: &DataFrame, right: &DataFrame, on: (&[&str], &[&str])) {
        for options in every_option() {
            for how in HOWS {
                let want = eager(left, right, on, how, options);
                for cut in cuts(left.shape().0) {
                    let got = in_parts(left, right, on, how, options, &cut);
                    let what = format!("{how:?} on {on:?}, {options:?}, cut before {cut:?}");
                    match (&got, &want) {
                        (Ok(got), Ok(want)) => {
                            let same =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    assert_bit_identical(got, want)
                                }));
                            assert!(same.is_ok(), "{what}: the frames differ (see above)");
                        }
                        (Err(_), Err(_)) => {}
                        (got, want) => panic!("{what}: {got:?}, but the eager join gives {want:?}"),
                    }
                }
            }
        }
    }

    // One key column `name` of each kind, from logical keys (`None`: null)
    // below `card`: `card` itself is NaN in a float column, `card + 1` is
    // -0.0, `card + 2` a fraction.
    fn key(kind: &str, name: &str, keys: &[Option<u64>], card: u64) -> Series {
        let ints = |f: fn(u64) -> i64| keys.iter().map(|k| k.map(f)).collect::<Vec<_>>();
        let floats = || {
            keys.iter()
                .map(|k| {
                    k.map(|v| match v {
                        v if v == card => f64::NAN,
                        v if v == card + 1 => -0.0,
                        v if v == card + 2 => 0.5,
                        v => v as f64,
                    })
                })
                .collect::<Float64Array>()
        };
        let array: ArrayRef = match kind {
            "i32" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as i32))
                    .collect::<Int32Array>(),
            ),
            "i64" => Arc::new(Int64Array::from(ints(|v| v as i64))),
            "u8" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as u8))
                    .collect::<UInt8Array>(),
            ),
            // Far apart: numbered through a hash of their offsets.
            "wide" => Arc::new(Int64Array::from(ints(|v| (v as i64 - 3) * 1_000_000_007))),
            "u64" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v + (1 << 63)))
                    .collect::<UInt64Array>(),
            ),
            // The whole range of each type.
            "u64max" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| [0, u64::MAX, 1, 1 << 63][v as usize % 4]))
                    .collect::<UInt64Array>(),
            ),
            "i64max" => Arc::new(Int64Array::from(ints(|v| {
                [i64::MIN, i64::MAX, -1, 0][v as usize % 4]
            }))),
            "f64" => Arc::new(floats()),
            "str" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| format!("k{v}")))
                    .collect::<StringArray>(),
            ),
            "date" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as i32 + 9000))
                    .collect::<Date32Array>(),
            ),
            "bool" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v % 2 == 0))
                    .collect::<BooleanArray>(),
            ),
            "ts" => Arc::new(
                keys.iter()
                    .map(|k| k.map(|v| v as i64 * 1000))
                    .collect::<TimestampNanosecondArray>()
                    .with_timezone(if name.ends_with('r') { "+02:00" } else { "UTC" }),
            ),
            _ => unreachable!("no key kind {kind}"),
        };
        Series::new(name, array)
    }

    // `n` logical keys below `card + 3` (with the float specials), some
    // missing, from `rng`.
    fn logical(rng: &mut Lcg, n: usize, card: u64) -> Vec<Option<u64>> {
        (0..n)
            .map(|_| (rng.below(8) != 0).then(|| rng.below(card + 3)))
            .collect()
    }

    // A left and a right frame with key columns of the kinds `kinds` (left,
    // right), named `l0, l1, ...` and `r0, r1, ...`, and payload columns,
    // one shared by name.
    fn frames(
        seed: u64,
        kinds: &[(&str, &str)],
        n: (usize, usize),
        card: u64,
    ) -> (DataFrame, DataFrame) {
        let mut rng = Lcg(seed);
        let side = |rng: &mut Lcg, rows: usize, right: bool| {
            let mut columns: Vec<Series> = kinds
                .iter()
                .enumerate()
                .map(|(i, (l, r))| {
                    let keys = logical(rng, rows, card);
                    let (kind, name) = if right {
                        (r, format!("r{i}r"))
                    } else {
                        (l, format!("l{i}"))
                    };
                    key(kind, &name, &keys, card)
                })
                .collect();
            let payload: Vec<Option<String>> = (0..rows)
                .map(|i| (i % 5 != 3).then(|| format!("{}{i}", if right { "r" } else { "l" })))
                .collect();
            columns.push(Series::new("p", Arc::new(StringArray::from(payload))));
            columns.push(Series::from("row", (0..rows as i64).collect::<Vec<_>>()));
            DataFrame::new(columns).unwrap()
        };
        let left = side(&mut rng, n.0, false);
        let right = side(&mut rng, n.1, true);
        (left, right)
    }

    fn names(prefix: &str, n: usize, suffix: &str) -> Vec<String> {
        (0..n).map(|i| format!("{prefix}{i}{suffix}")).collect()
    }

    #[track_caller]
    fn check_kinds(kinds: &[(&str, &str)]) {
        let left_on = names("l", kinds.len(), "");
        let right_on = names("r", kinds.len(), "r");
        let left_on: Vec<&str> = left_on.iter().map(String::as_str).collect();
        let right_on: Vec<&str> = right_on.iter().map(String::as_str).collect();
        for (seed, n, card) in [
            (1, (13, 9), 4),
            (2, (9, 14), 6),
            (3, (0, 5), 3),
            (4, (6, 0), 3),
        ] {
            let (left, right) = frames(seed, kinds, n, card);
            check(&left, &right, (&left_on, &right_on));
        }
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_single_keys_of_every_kind_join_in_parts_like_eager() {
        let kinds = [
            "i32", "i64", "u8", "wide", "u64", "u64max", "i64max", "f64", "str", "date", "bool",
            "ts",
        ];
        for kind in kinds {
            check_kinds(&[(kind, kind)]);
        }
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_keys_of_other_dtypes_join_in_parts_like_eager() {
        // Integer widths, floats against integers both ways (a fraction or
        // NaN matches no integer), integers against far apart ones.
        for kinds in [
            ("i32", "i64"),
            ("u8", "i32"),
            ("f64", "i32"),
            ("i32", "f64"),
            ("f64", "wide"),
            ("i64", "wide"),
            ("wide", "i32"),
            ("i64max", "u64max"),
            ("u64max", "f64"),
            ("u64", "i64"),
        ] {
            check_kinds(&[kinds]);
        }
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_several_keys_join_in_parts_like_eager() {
        check_kinds(&[("i32", "i64"), ("str", "str")]);
        check_kinds(&[("f64", "f64"), ("date", "date"), ("bool", "bool")]);
        check_kinds(&[("wide", "wide"), ("f64", "i32"), ("ts", "ts")]);
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_keys_whose_ids_overflow_join_in_parts_like_eager() {
        // Four integer keys spanning 300,000 values each: their composite
        // ids pass 2^64, so they are numbered again on the way.
        let span = |i: i64| vec![0, 299_999, i % 7, (i * 3) % 7, 5, 299_999, 0, 2];
        let frame = |names: [&str; 4], shift: i64| {
            let mut columns: Vec<Series> = names
                .iter()
                .zip(0i64..)
                .map(|(name, i)| Series::from(name, span(i + shift)))
                .collect();
            columns.push(Series::from("v", (0..8i64).collect::<Vec<_>>()));
            DataFrame::new(columns).unwrap()
        };
        let left = frame(["a", "b", "c", "d"], 0);
        let right = frame(["w", "x", "y", "z"], 1);
        let build = JoinBuild::new(
            &right,
            &["a", "b", "c", "d"],
            &["w", "x", "y", "z"],
            JoinType::Inner,
            JoinOptions::new(),
        )
        .unwrap();
        assert!(build.renumbers(), "the ids were never numbered again");
        check(
            &left,
            &right,
            (&["a", "b", "c", "d"], &["w", "x", "y", "z"]),
        );
        check(
            &left,
            &right,
            (&["a", "b", "c", "d"], &["x", "w", "z", "y"]),
        );
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_duplicate_keys_join_in_parts_like_eager() {
        // Many right rows per key, then none at all.
        let left = DataFrame::new(vec![
            Series::from(
                "k",
                vec![Some(1i64), Some(2), None, Some(1), Some(3), Some(1)],
            ),
            Series::from("v", vec![1i32, 2, 3, 4, 5, 6]),
        ])
        .unwrap();
        let right = DataFrame::new(vec![
            Series::from("k", vec![Some(1i64), None, Some(1), Some(4), Some(1), None]),
            Series::from("v", vec![10i32, 20, 30, 40, 50, 60]),
        ])
        .unwrap();
        check(&left, &right, (&["k"], &["k"]));
        check(&left, &rows(&right, 0..0), (&["k"], &["k"]));
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_outer_join_parts_fail_where_eager_fails() {
        // A UInt64 key above i64::MAX against Int64 keys: the outer join's
        // key column is Int64, which cannot hold it, matched or not.
        for big_on_left in [true, false] {
            let big = Series::from("k", vec![1u64, 1 << 63, 2]);
            let small = Series::from("k", vec![2i64, 1, 3]);
            let (l, r) = if big_on_left {
                (big, small)
            } else {
                (small, big)
            };
            let left = DataFrame::new(vec![l, Series::from("a", vec![1i32, 2, 3])]).unwrap();
            let right = DataFrame::new(vec![r, Series::from("b", vec![1i32, 2, 3])]).unwrap();
            check(&left, &right, (&["k"], &["k"]));
            let on: (&[&str], &[&str]) = (&["k"], &["k"]);
            assert!(eager(&left, &right, on, JoinType::Outer, JoinOptions::new()).is_err());
        }
    }

    #[test]
    #[ignore = "M4: streaming join not implemented yet"]
    fn test_the_parts_of_a_long_join_fit() {
        let right = DataFrame::new(vec![Series::from("k", vec![1i32, 2])]).unwrap();
        let left = DataFrame::new(vec![Series::from("k", vec![2i32; 100])]).unwrap();
        for on in [vec!["k"], vec!["k", "k2"]] {
            let (left, right) = match on.len() {
                1 => (left.clone(), right.clone()),
                _ => (
                    left.with_columns([crate::col("k").alias("k2")]).unwrap(),
                    right.with_columns([crate::col("k").alias("k2")]).unwrap(),
                ),
            };
            let build =
                JoinBuild::new(&right, &on, &on, JoinType::Inner, JoinOptions::new()).unwrap();
            assert!(build.fits());
            build.probe(&left).unwrap();
            assert!(build.fits());
            // As if the parts had held more rows than `u32` indexes.
            build.set_probed(u32::MAX as usize - 1);
            assert_eq!(build.fits(), on.len() == 1);
            build.set_probed(u32::MAX as usize + 1);
            assert!(!build.fits());
        }
    }
}
