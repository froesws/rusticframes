//! The eager joins at the edges of their algorithms, against the
//! independent reference join: left sides around the block size of the
//! probe (`BLOCK`) and the length from which columns are processed in
//! parallel (`PAR_MIN_LEN`), results on rayon pools of 1, 3 and 22
//! threads, the limit at which the map is built on the left side instead
//! of the right (`SWAP_RATIO`), outer joins with everything, nothing and
//! no left row matched, which of two problems with the keys is reported,
//! and the cast error of an outer join's key column.

use super::join_reference::{RefHow, reference_join};
use crate::dataframe::join::SWAP_RATIO;
use crate::kernels::BLOCK;
use crate::test_util::{Lcg, assert_bit_identical};
use crate::{DataFrame, JoinOptions, RusticFramesError, Series};
use arrow::array::StringArray;
use std::sync::Arc;

// The length from which columns are processed in parallel with `rayon`.
const PAR_MIN_LEN: usize = 65_536;

// The default options, with outer joins left in the order of the reference
// join: left order, then the unmatched right rows.
fn found_order() -> JoinOptions {
    JoinOptions {
        sort_outer: false,
        ..JoinOptions::new()
    }
}

const HOWS: [RefHow; 3] = [RefHow::Inner, RefHow::Left, RefHow::Outer];

fn eager(
    left: &DataFrame,
    right: &DataFrame,
    on: (&[&str], &[&str]),
    how: RefHow,
    options: JoinOptions,
) -> Result<DataFrame, RusticFramesError> {
    match how {
        RefHow::Inner => left.join_inner_with(right, on.0, on.1, options),
        RefHow::Left => left.join_left_with(right, on.0, on.1, options),
        RefHow::Outer => left.join_outer_with(right, on.0, on.1, options),
    }
}

// Asserts that `got` is `want`: the same frame bit for bit, or the same
// error by `Debug`.
#[track_caller]
fn assert_same(
    got: &Result<DataFrame, RusticFramesError>,
    want: &Result<DataFrame, RusticFramesError>,
    what: &str,
) {
    match (got, want) {
        (Ok(got), Ok(want)) => {
            let same = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                assert_bit_identical(got, want)
            }));
            assert!(same.is_ok(), "{what}: the frames differ (see above)");
        }
        (Err(got), Err(want)) => assert_eq!(format!("{got:?}"), format!("{want:?}"), "{what}"),
        (got, want) => panic!("{what}: {got:?}, but the reference gives {want:?}"),
    }
}

// `f()` on pools of 1, 3 and 22 threads with `rayon`, once on this thread
// without it.
fn on_each_pool<R: Send>(f: impl Fn() -> R + Sync) -> Vec<R> {
    #[cfg(feature = "rayon")]
    {
        [1, 3, 22]
            .map(|n| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
                    .install(&f)
            })
            .into()
    }
    #[cfg(not(feature = "rayon"))]
    vec![f()]
}

#[derive(Clone, Copy, Debug)]
enum Keys {
    Int64,
    Utf8,
    // `k` (Int64) and `k2` (Int32, four values).
    Two,
}

impl Keys {
    fn on(self) -> &'static [&'static str] {
        match self {
            Keys::Two => &["k", "k2"],
            _ => &["k"],
        }
    }
}

// `n` keys below `card`, one in twenty null.
fn random_keys(rng: &mut Lcg, n: usize, card: u64) -> Vec<Option<u64>> {
    (0..n)
        .map(|_| (rng.below(20) != 0).then(|| rng.below(card)))
        .collect()
}

// A frame of the keys of `keys`, `side` ("l" or "r") row numbers, and a
// payload that the two sides share by name.
fn frame(rng: &mut Lcg, kind: Keys, side: &str, keys: &[Option<u64>]) -> DataFrame {
    let n = keys.len();
    let k = match kind {
        Keys::Utf8 => {
            let text: Vec<Option<String>> =
                keys.iter().map(|k| k.map(|v| format!("k{v}"))).collect();
            Series::new("k", Arc::new(StringArray::from(text)))
        }
        _ => Series::from(
            "k",
            keys.iter().map(|k| k.map(|v| v as i64)).collect::<Vec<_>>(),
        ),
    };
    let mut columns = vec![k];
    if matches!(kind, Keys::Two) {
        let second: Vec<Option<i32>> = (0..n)
            .map(|_| (rng.below(20) != 0).then(|| rng.below(4) as i32))
            .collect();
        columns.push(Series::from("k2", second));
    }
    let payload: Vec<Option<String>> = (0..n)
        .map(|i| (i % 7 != 3).then(|| format!("{side}{i}")))
        .collect();
    columns.push(Series::new("p", Arc::new(StringArray::from(payload))));
    columns.push(Series::from(side, (0..n as i64).collect::<Vec<_>>()));
    DataFrame::new(columns).unwrap()
}

// A left frame of `nl` rows and a right one of `nr`, keys below `card`.
fn frames(seed: u64, kind: Keys, nl: usize, nr: usize, card: u64) -> (DataFrame, DataFrame) {
    let mut rng = Lcg(seed);
    let (lk, rk) = (
        random_keys(&mut rng, nl, card),
        random_keys(&mut rng, nr, card),
    );
    (
        frame(&mut rng, kind, "l", &lk),
        frame(&mut rng, kind, "r", &rk),
    )
}

// Asserts that every eager join of `left` with `right` on `on` is the
// reference join.
#[track_caller]
fn assert_eager_is_reference(
    left: &DataFrame,
    right: &DataFrame,
    on: (&[&str], &[&str]),
    options: JoinOptions,
    what: &str,
) {
    for how in HOWS {
        let want = reference_join(left, right, on.0, on.1, how, options);
        let got = eager(left, right, on, how, options);
        assert_same(&got, &want, &format!("{what}: {how:?} {options:?}"));
    }
}

#[test]
fn test_left_sides_around_the_block_and_parallel_lengths_join_like_the_reference() {
    let sizes = [
        BLOCK - 1,
        BLOCK,
        BLOCK + 1,
        PAR_MIN_LEN - 1,
        PAR_MIN_LEN,
        PAR_MIN_LEN + 1,
    ];
    assert_eq!(BLOCK, 16_384);
    #[cfg(feature = "rayon")]
    assert_eq!(crate::utils::PAR_MIN_LEN, PAR_MIN_LEN);
    for kind in [Keys::Int64, Keys::Utf8, Keys::Two] {
        for (seed, nl) in (1..).zip(sizes) {
            // A right side that is not much longer: no swap.
            let (left, right) = frames(seed, kind, nl, 200, 300);
            for options in [found_order(), found_order().nulls_equal(false)] {
                let on = (kind.on(), kind.on());
                assert_eager_is_reference(
                    &left,
                    &right,
                    on,
                    options,
                    &format!("{kind:?} {nl}x200"),
                );
            }
        }
    }
}

#[test]
fn test_joins_are_the_same_on_pools_of_1_3_and_22_threads() {
    for (seed, (nl, nr)) in [(70_000, 300), (300, 70_000), (66_000, 20_000)]
        .into_iter()
        .enumerate()
    {
        for kind in [Keys::Int64, Keys::Utf8, Keys::Two] {
            let (left, right) = frames(seed as u64 + 20, kind, nl, nr, 100_000);
            let on = (kind.on(), kind.on());
            let options = found_order();
            for how in HOWS {
                let want = reference_join(&left, &right, on.0, on.1, how, options);
                let results = on_each_pool(|| eager(&left, &right, on, how, options));
                for (i, got) in results.iter().enumerate() {
                    assert_same(got, &want, &format!("{kind:?} {nl}x{nr} {how:?} pool {i}"));
                }
            }
        }
    }
}

#[test]
fn test_the_side_the_map_is_built_on_changes_nothing_at_the_swap_limit() {
    assert_eq!(SWAP_RATIO, 2);
    // The map is built on the left when `right / 2 > left` (integer
    // division), so a right side of 2 * left + 1 rows is still the last
    // one that is not swapped. Both lengths of each pair, both ways round.
    for kind in [Keys::Int64, Keys::Utf8, Keys::Two] {
        for small in [1usize, 40, 100] {
            for (seed, long) in (1..).zip([
                2 * small - 1,
                2 * small,
                2 * small + 1,
                2 * small + 2,
                2 * small + 3,
            ]) {
                // Few left keys are in the right side, so a left join
                // has left rows without a match, and a larger card than
                // `small` keeps the keys of the shorter side distinct.
                for (nl, nr) in [(small, long), (long, small)] {
                    let (left, right) = frames(seed, kind, nl, nr, 3 * small as u64);
                    let on = (kind.on(), kind.on());
                    let what = format!("{kind:?} {nl}x{nr}");
                    assert_eager_is_reference(&left, &right, on, found_order(), &what);
                    // Every left row without a match, and then the same
                    // with a left side whose keys are all matched.
                    let unmatched = frame(&mut Lcg(seed), kind, "l", &vec![Some(10_000u64); nl]);
                    assert_eager_is_reference(&unmatched, &right, on, found_order(), &what);
                }
            }
        }
    }
}

#[test]
fn test_outer_joins_where_everything_nothing_or_no_left_row_matches() {
    let ids = |keys: Vec<i64>| {
        let n = keys.len() as i64;
        DataFrame::new(vec![
            Series::from("k", keys),
            Series::from("v", (0..n).collect::<Vec<_>>()),
        ])
        .unwrap()
    };
    let options = found_order();
    let on: (&[&str], &[&str]) = (&["k"], &["k"]);
    // Everything matches, in another order, once each, then repeated.
    let left = ids(vec![5, 4, 3, 2, 1]);
    let right = ids(vec![1, 2, 3, 4, 5]);
    assert_eager_is_reference(&left, &right, on, options, "all matched");
    let out = left.join_outer_with(&right, on.0, on.1, options).unwrap();
    assert_eq!(out.shape(), (5, 3));
    let right = ids(vec![1, 1, 2, 3, 4, 5, 5]);
    assert_eager_is_reference(&left, &right, on, options, "all matched, repeated");
    // Nothing matches: the left rows, then the right ones.
    let right = ids(vec![10, 11, 12]);
    assert_eager_is_reference(&left, &right, on, options, "nothing matched");
    let out = left.join_outer_with(&right, on.0, on.1, options).unwrap();
    assert_eq!(out.shape(), (8, 3));
    // An empty left side: every right row alone; an empty right side.
    let empty = ids(vec![]);
    assert_eager_is_reference(&empty, &right, on, options, "empty left");
    let out = empty.join_outer_with(&right, on.0, on.1, options).unwrap();
    assert_eq!(out.shape(), (3, 3));
    assert_eager_is_reference(&left, &empty, on, options, "empty right");
    assert_eager_is_reference(&empty, &empty, on, options, "both empty");
    // The same with keys of different integer types, whose outer key
    // column is cast to the wider one, and with a string key.
    let narrow = DataFrame::new(vec![
        Series::from("k", Vec::<i32>::new()),
        Series::from("v", Vec::<i64>::new()),
    ])
    .unwrap();
    assert_eager_is_reference(&narrow, &right, on, options, "empty Int32 left");
    let narrow_right = DataFrame::new(vec![
        Series::from("k", vec![3i32, 9]),
        Series::from("w", vec![1i64, 2]),
    ])
    .unwrap();
    assert_eager_is_reference(&left, &narrow_right, on, options, "Int32 right");
    assert_eager_is_reference(
        &empty,
        &narrow_right,
        on,
        options,
        "empty left, Int32 right",
    );
    let strs = |keys: &[&str]| {
        let keys: Vec<String> = keys.iter().map(|k| k.to_string()).collect();
        DataFrame::new(vec![Series::new("k", Arc::new(StringArray::from(keys)))]).unwrap()
    };
    for (l, r) in [(&["a", "b"][..], &[][..]), (&[][..], &["a", "b"][..])] {
        let what = "string keys, one side empty";
        assert_eager_is_reference(&strs(l), &strs(r), on, options, what);
    }
}

// The error of each join with the keys `on`, as `Debug` text.
fn join_errors(left: &DataFrame, right: &DataFrame, on: (&[&str], &[&str])) -> Vec<String> {
    let options = JoinOptions::new();
    HOWS.into_iter()
        .map(|how| match eager(left, right, on, how, options) {
            Err(e) => format!("{e:?}"),
            Ok(_) => panic!("{how:?} on {on:?} did not fail"),
        })
        .collect()
}

#[test]
fn test_the_first_of_two_problems_with_the_keys_is_the_error() {
    let left = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        Series::from("s", vec!["x", "y"]),
        Series::from("v", vec![1i32, 2]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        Series::from("n", vec![1i32, 2]),
        Series::from("w", vec![1i32, 2]),
    ])
    .unwrap();
    let domain = r#"TypeMismatch("incompatible join keys: left Utf8 vs right Int32 (cast one side to a common type first)")"#;
    let count = |l: usize, r: usize| {
        format!(
            r#"OperationNotSupported("join needs the same non-zero number of keys on both sides, got {l} and {r}")"#
        )
    };
    let twice = |side: &str, name: &str| {
        format!(r#"OperationNotSupported("join got {side} key column \"{name}\" twice")"#)
    };
    let missing = |name: &str| format!(r#"ColumnNotFound("{name}")"#);
    let cases: Vec<(&[&str], &[&str], String)> = vec![
        // A bad domain in the first pair, a missing column in the second,
        // and the other way round: pairs are checked in order.
        (&["s", "nope"], &["n", "a"], domain.into()),
        (&["nope", "s"], &["a", "n"], missing("nope")),
        (&["s", "a"], &["n", "nope"], domain.into()),
        (&["a", "s"], &["nope", "n"], missing("nope")),
        // In one pair the left column is looked up first.
        (&["nope"], &["zzz"], missing("nope")),
        (&["a", "s"], &["a", "zzz"], missing("zzz")),
        // The number of keys, then repeated keys, then the columns.
        (&["a", "a"], &["a"], count(2, 1)),
        (&["a"], &["a", "a"], count(1, 2)),
        (&[], &[], count(0, 0)),
        (&["nope", "nope"], &["a"], count(2, 1)),
        (&["a", "a"], &["a", "a"], twice("left", "a")),
        (&["a", "v"], &["a", "a"], twice("right", "a")),
        (&["nope", "nope"], &["a", "n"], twice("left", "nope")),
        (&["s", "s"], &["a", "n"], twice("left", "s")),
        (&["a", "a"], &["a", "nope"], twice("left", "a")),
        (&["a", "v"], &["nope", "nope"], twice("right", "nope")),
    ];
    for (l, r, want) in cases {
        let got = join_errors(&left, &right, (l, r));
        assert_eq!(got, vec![want; 3], "keys {l:?} and {r:?}");
    }
}

#[test]
fn test_an_outer_join_whose_key_does_not_fit_the_common_type_fails_with_the_cast_error() {
    let want = r#"Arrow(CastError("Can't cast value 9223372036854775808 to type Int64"))"#;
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
        let on: (&[&str], &[&str]) = (&["k"], &["k"]);
        let options = JoinOptions::new();
        // The other joins keep each side's own type and succeed.
        for how in [RefHow::Inner, RefHow::Left] {
            let want = reference_join(&left, &right, on.0, on.1, how, options);
            assert_same(&eager(&left, &right, on, how, options), &want, "no cast");
        }
        let got = eager(&left, &right, on, RefHow::Outer, options);
        assert_eq!(
            format!("{:?}", got.unwrap_err()),
            want,
            "big on left: {big_on_left}"
        );
        let reference = reference_join(&left, &right, on.0, on.1, RefHow::Outer, options);
        assert!(reference.is_err());
    }
}
