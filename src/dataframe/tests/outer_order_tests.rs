//! The row order of outer joins, which is pandas' by default: the expected
//! rows of the small cases are what pandas 3.0.3 gives for
//! `l.merge(r, on=keys, how="outer")`, `l` and `r` numbering the rows of each
//! side in their order.
//!
//! pandas sorts the rows by key, the first key column first, missing keys
//! last, and keeps rows with equal keys in the order of the left rows, each
//! with its right rows in theirs. Its `datetime64` keys are the exception:
//! NaT is sorted as the smallest integer, so it comes first. Dates are Python
//! objects in pandas, and their missing keys come last.

use crate::test_util::{Lcg, assert_bit_identical};
use crate::{DataFrame, JoinOptions, Series};
use arrow::array::{
    ArrayRef, AsArray, BooleanArray, Date32Array, Float64Array, Int64Array, StringArray,
    TimestampMicrosecondArray, UInt32Array,
};
use arrow::datatypes::Int64Type;
use std::collections::BTreeMap;
use std::sync::Arc;

// `keys` and a column `id` that numbers the rows.
fn numbered(mut keys: Vec<Series>, id: &str) -> DataFrame {
    let rows = keys[0].len() as i64;
    keys.push(Series::from(id, (0..rows).collect::<Vec<_>>()));
    DataFrame::new(keys).unwrap()
}

// The (left row, right row) pairs of a joined frame, -1 for no row.
fn pairs(df: &DataFrame) -> Vec<(i64, i64)> {
    let ids = |name: &str| -> Vec<i64> {
        let column = df.column(name).unwrap().data();
        let ids = column.as_primitive::<Int64Type>();
        ids.iter().map(|id| id.unwrap_or(-1)).collect()
    };
    ids("l").into_iter().zip(ids("r")).collect()
}

// Microseconds of 1960-01-01, 2020-01-01 and 2020-01-03.
const T1960: i64 = -315_619_200_000_000;
const T2020_1: i64 = 1_577_836_800_000_000;
const T2020_3: i64 = 1_578_009_600_000_000;
// Days of the same dates.
const D1960: i32 = -3_653;
const D2020_1: i32 = 18_262;
const D2020_3: i32 = 18_264;

fn timestamps(name: &str, values: Vec<Option<i64>>) -> Series {
    Series::new(name, Arc::new(TimestampMicrosecondArray::from(values)))
}

fn dates(name: &str, values: Vec<Option<i32>>) -> Series {
    Series::new(name, Arc::new(Date32Array::from(values)))
}

type Case = (&'static str, Vec<Series>, Vec<Series>, Vec<(i64, i64)>);

// What pandas gives for each pair of key columns.
fn pandas_cases() -> Vec<Case> {
    let s = Series::from::<Option<&str>>;
    let f = Series::from::<Option<f64>>;
    let nan = f64::NAN;
    vec![
        (
            "repeated integers",
            vec![Series::from("k", vec![3i64, 1, 2, 1])],
            vec![Series::from("k", vec![1i64, 4, 0, 1, 2])],
            vec![
                (-1, 2),
                (1, 0),
                (1, 3),
                (3, 0),
                (3, 3),
                (2, 4),
                (0, -1),
                (-1, 1),
            ],
        ),
        (
            "nothing matches",
            vec![Series::from("k", vec![3i64, 1, 2])],
            vec![Series::from("k", vec![5i64, 4])],
            vec![(1, -1), (2, -1), (0, -1), (-1, 1), (-1, 0)],
        ),
        (
            "empty right",
            vec![Series::from("k", vec![3i64, 1, 2])],
            vec![Series::from("k", Vec::<i64>::new())],
            vec![(1, -1), (2, -1), (0, -1)],
        ),
        (
            "empty left",
            vec![Series::from("k", Vec::<i64>::new())],
            vec![Series::from("k", vec![3i64, 1, 2])],
            vec![(-1, 1), (-1, 2), (-1, 0)],
        ),
        (
            "nullable integers",
            vec![Series::from("k", vec![Some(3i64), None, Some(1)])],
            vec![Series::from("k", vec![None, Some(2i64), Some(-1)])],
            vec![(-1, 2), (2, -1), (-1, 1), (0, -1), (1, 0)],
        ),
        (
            "UInt64 above i64::MAX",
            vec![Series::from("k", vec![u64::MAX, 7, 1 << 63])],
            vec![Series::from("k", vec![(1u64 << 63) + 5, 7, 0])],
            vec![(-1, 2), (1, 1), (2, -1), (-1, 0), (0, -1)],
        ),
        (
            "floats: NaN, infinities and -0.0",
            vec![Series::from(
                "k",
                vec![3.0, nan, 1.0, f64::NEG_INFINITY, nan, -0.0],
            )],
            vec![Series::from("k", vec![nan, f64::INFINITY, 1.0, 0.0, -5.0])],
            vec![
                (3, -1),
                (-1, 4),
                (5, 3),
                (2, 2),
                (0, -1),
                (-1, 1),
                (1, 0),
                (4, 0),
            ],
        ),
        (
            "integers against floats",
            vec![Series::from("k", vec![3i64, 1, 2])],
            vec![Series::from("k", vec![1.5, nan, 3.0, 0.5])],
            vec![(-1, 3), (1, -1), (-1, 0), (2, -1), (0, 2), (-1, 1)],
        ),
        (
            "strings, by code point",
            vec![s(
                "k",
                vec![Some("b"), None, Some("a"), Some("é"), Some("Z")],
            )],
            vec![s(
                "k",
                vec![
                    Some("z"),
                    None,
                    Some("a"),
                    Some(""),
                    Some("😀"),
                    Some("\u{ffff}"),
                ],
            )],
            vec![
                (-1, 3),
                (4, -1),
                (2, 2),
                (0, -1),
                (-1, 0),
                (3, -1),
                (-1, 5),
                (-1, 4),
                (1, 1),
            ],
        ),
        (
            "booleans",
            vec![Series::from("k", vec![Some(true), None])],
            vec![Series::from("k", vec![Some(false), None])],
            vec![(-1, 0), (0, -1), (1, 1)],
        ),
        (
            "timestamps: NaT first",
            vec![timestamps("k", vec![Some(T2020_3), None, Some(T1960)])],
            vec![timestamps("k", vec![None, Some(T2020_1), Some(T2020_3)])],
            vec![(1, 0), (2, -1), (-1, 1), (0, 2)],
        ),
        (
            "timestamps: NaT on the right only",
            vec![timestamps("k", vec![Some(T2020_3), Some(T1960)])],
            vec![timestamps("k", vec![None, Some(T2020_1)])],
            vec![(-1, 0), (1, -1), (-1, 1), (0, -1)],
        ),
        (
            "dates: None last",
            vec![dates("k", vec![Some(D2020_3), None, Some(D1960)])],
            vec![dates("k", vec![None, Some(D2020_1)])],
            vec![(2, -1), (-1, 1), (0, -1), (1, 0)],
        ),
        (
            "integer and string",
            vec![
                Series::from("a", vec![2i64, 1, 1, 2]),
                s("b", vec![Some("x"), Some("y"), Some("x"), None]),
            ],
            vec![
                Series::from("a", vec![1i64, 2, 0, 2, 1]),
                s("b", vec![Some("y"), None, Some("q"), Some("x"), Some("a")]),
            ],
            vec![(-1, 2), (-1, 4), (2, -1), (1, 0), (0, 3), (3, 1)],
        ),
        (
            "two floats with missing keys in both",
            vec![
                f("a", vec![Some(2.0), None, Some(1.0), None]),
                f("b", vec![Some(1.0), None, None, Some(5.0)]),
            ],
            vec![
                f("a", vec![None, None, Some(1.0), Some(0.0)]),
                f("b", vec![None, Some(2.0), Some(1.0), Some(9.0)]),
            ],
            vec![(-1, 3), (-1, 2), (2, -1), (0, -1), (-1, 1), (3, -1), (1, 0)],
        ),
        (
            "string and timestamp: None last, NaT first",
            vec![
                s("a", vec![Some("y"), Some("x"), Some("x"), None]),
                timestamps("t", vec![Some(T2020_3), Some(T2020_3), None, None]),
            ],
            vec![
                s("a", vec![Some("x"), Some("y"), Some("x"), None]),
                timestamps("t", vec![None, None, Some(T1960), Some(T2020_1)]),
            ],
            vec![(2, 0), (-1, 2), (1, -1), (-1, 1), (0, -1), (3, -1), (-1, 3)],
        ),
    ]
}

#[test]
#[ignore = "M5: outer join order not implemented yet"]
fn test_outer_join_rows_come_in_pandas_order() {
    for (what, left, right, want) in pandas_cases() {
        let on: Vec<String> = left.iter().map(|k| k.name().to_string()).collect();
        let on: Vec<&str> = on.iter().map(String::as_str).collect();
        let (left, right) = (numbered(left, "l"), numbered(right, "r"));
        let out = left.join_outer_on(&right, &on, &on).unwrap();
        assert_eq!(pairs(&out), want, "{what}");
        if let [key] = on[..] {
            let single = left.join_outer(&right, key, key).unwrap();
            assert_bit_identical(&single, &out);
        }
        let with = left.join_outer_with(&right, &on, &on, JoinOptions::new());
        assert_bit_identical(&with.unwrap(), &out);
    }
}

#[test]
#[ignore = "M5: outer join order not implemented yet"]
fn test_sort_outer_off_keeps_the_left_rows_then_the_unmatched_right_ones() {
    let left = numbered(vec![Series::from("k", vec![3i64, 1, 2, 1])], "l");
    let right = numbered(vec![Series::from("k", vec![1i64, 4, 0, 1, 2])], "r");
    let found = JoinOptions::new().sort_outer(false);
    let out = left.join_outer_with(&right, &["k"], &["k"], found).unwrap();
    let matched = [(0, -1), (1, 0), (1, 3), (2, 4), (3, 0), (3, 3)];
    assert_eq!(pairs(&out), [&matched[..], &[(-1, 1), (-1, 2)]].concat());
    // The other joins keep the left rows' order, as pandas, either way.
    for options in [JoinOptions::new(), found] {
        let out = left.join_left_with(&right, &["k"], &["k"], options);
        assert_eq!(pairs(&out.unwrap()), matched);
        let out = left.join_inner_with(&right, &["k"], &["k"], options);
        assert_eq!(pairs(&out.unwrap()), matched[1..]);
    }
}

#[test]
#[ignore = "M5: outer join order not implemented yet"]
fn test_missing_keys_that_do_not_match_are_sorted_too() {
    // There is no pandas for these options: missing keys still come last,
    // the left ones first, and NaN as a value above every number.
    let key = |values: Vec<Option<f64>>| vec![Series::from("k", values)];
    let nan = Some(f64::NAN);
    let left = numbered(key(vec![None, nan, Some(f64::INFINITY), Some(1.0)]), "l");
    let right = numbered(key(vec![nan, None, Some(0.0), nan]), "r");
    let join = |options| {
        pairs(
            &left
                .join_outer_with(&right, &["k"], &["k"], options)
                .unwrap(),
        )
    };
    let numbers = [(-1, 2), (3, -1), (2, -1)];
    let with = |rest: &[(i64, i64)]| [&numbers[..], rest].concat();
    let o = JoinOptions::new();
    assert_eq!(
        join(o),
        with(&[(0, 0), (0, 1), (0, 3), (1, 0), (1, 1), (1, 3)])
    );
    assert_eq!(
        join(o.nulls_equal(false)),
        with(&[(0, -1), (1, -1), (-1, 0), (-1, 1), (-1, 3)])
    );
    assert_eq!(join(o.nan_is_null(false)), with(&[(1, 0), (1, 3), (0, 1)]));
    assert_eq!(
        join(o.nulls_equal(false).nan_is_null(false)),
        with(&[(1, 0), (1, 3), (0, -1), (-1, 1)])
    );
}

// Kinds of random key columns, each made from numbers below `card` (`None`:
// missing) with the rank of each row's key among them: missing keys last, but
// first for timestamps.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Small,
    Sparse,
    Float,
    Text,
    Bool,
    Date,
    Time,
}

const KINDS: [Kind; 7] = [
    Kind::Small,
    Kind::Sparse,
    Kind::Float,
    Kind::Text,
    Kind::Bool,
    Kind::Date,
    Kind::Time,
];

fn random_key(rng: &mut Lcg, kind: Kind, name: &str, rows: usize, card: u64) -> (Series, Vec<i64>) {
    let card = if matches!(kind, Kind::Bool) { 2 } else { card };
    let keys: Vec<Option<i64>> = (0..rows)
        .map(|_| (rng.below(30) != 0).then(|| rng.below(card) as i64))
        .collect();
    let map = |f: fn(i64) -> i64| keys.iter().map(move |k| k.map(f));
    let missing = if matches!(kind, Kind::Time) {
        -1
    } else {
        i64::MAX
    };
    let ranks = keys.iter().map(|k| k.unwrap_or(missing)).collect();
    let array: ArrayRef = match kind {
        Kind::Small => Arc::new(Int64Array::from_iter(map(|v| v - 5))),
        Kind::Sparse => Arc::new(Int64Array::from_iter(map(|v| (v - 5) * 1_000_000_007))),
        // Null and NaN are one missing key.
        Kind::Float => Arc::new(Float64Array::from_iter(keys.iter().enumerate().map(
            |(row, k)| match k {
                None if row % 2 == 0 => Some(f64::NAN),
                k => k.map(|v| (v - 5) as f64 / 4.0),
            },
        ))),
        Kind::Text => Arc::new(StringArray::from_iter(
            keys.iter().map(|k| k.map(|v| format!("k{v:07}"))),
        )),
        Kind::Bool => Arc::new(BooleanArray::from_iter(
            keys.iter().map(|k| k.map(|v| v == 1)),
        )),
        Kind::Date => Arc::new(Date32Array::from_iter(
            keys.iter().map(|k| k.map(|v| v as i32 - 5)),
        )),
        Kind::Time => Arc::new(TimestampMicrosecondArray::from_iter(map(|v| {
            (v - 5) * 86_400_000_000
        }))),
    };
    (Series::new(name, array), ranks)
}

// The pairs of an outer join of rows with the keys `left` and `right` (a
// rank per key column) in pandas' order.
fn sorted_pairs(left: &[Vec<i64>], right: &[Vec<i64>]) -> Vec<(i64, i64)> {
    let mut by_key: BTreeMap<Vec<i64>, (Vec<i64>, Vec<i64>)> = BTreeMap::new();
    let key = |ranks: &[Vec<i64>], row: usize| ranks.iter().map(|r| r[row]).collect::<Vec<_>>();
    for row in 0..left[0].len() {
        by_key.entry(key(left, row)).or_default().0.push(row as i64);
    }
    for row in 0..right[0].len() {
        by_key
            .entry(key(right, row))
            .or_default()
            .1
            .push(row as i64);
    }
    let mut out = Vec::new();
    for (mut lefts, mut rights) in by_key.into_values() {
        for rows in [&mut lefts, &mut rights] {
            if rows.is_empty() {
                rows.push(-1);
            }
        }
        for &l in &lefts {
            out.extend(rights.iter().map(|&r| (l, r)));
        }
    }
    out
}

// `f()` on pools of 1, 3 and 22 threads with `rayon`, once without it.
fn on_each_pool<R: Send>(f: impl Fn() -> R + Sync) -> Vec<R> {
    #[cfg(feature = "rayon")]
    {
        let on = |n| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build();
            pool.unwrap().install(&f)
        };
        [1, 3, 22].map(on).into()
    }
    #[cfg(not(feature = "rayon"))]
    vec![f()]
}

#[test]
#[ignore = "M5: outer join order not implemented yet"]
fn test_sorted_outer_joins_are_the_found_rows_in_key_order_on_every_pool() {
    let mut rng = Lcg(29);
    let mut kinds: Vec<Vec<Kind>> = KINDS.iter().map(|&k| vec![k]).collect();
    kinds.extend([
        vec![Kind::Small, Kind::Text],
        vec![Kind::Time, Kind::Float],
        vec![Kind::Text, Kind::Time],
        vec![Kind::Bool, Kind::Sparse, Kind::Date],
    ]);
    for kinds in kinds {
        // Few rows, and enough on one side for the parallel paths.
        for (nl, nr, card) in [
            (0, 0, 9),
            (9, 0, 9),
            (0, 9, 9),
            (40, 30, 9),
            (70_000, 900, 4_000),
        ] {
            // Two keys would give tens of millions of rows.
            if nl > 1_000 && matches!(kinds[..], [Kind::Bool]) {
                continue;
            }
            let mut side = |rows: usize| -> (Vec<Series>, Vec<Vec<i64>>) {
                (kinds.iter().enumerate())
                    .map(|(j, &kind)| random_key(&mut rng, kind, &format!("k{j}"), rows, card))
                    .unzip()
            };
            let ((lk, left_ranks), (rk, right_ranks)) = (side(nl), side(nr));
            let on: Vec<String> = (0..kinds.len()).map(|j| format!("k{j}")).collect();
            let on: Vec<&str> = on.iter().map(String::as_str).collect();
            let (left, right) = (numbered(lk, "l"), numbered(rk, "r"));
            let found = JoinOptions::new().sort_outer(false);
            let found = left.join_outer_with(&right, &on, &on, found).unwrap();
            let want = sorted_pairs(&left_ranks, &right_ranks);
            // Every column is the unsorted join's, its rows moved.
            let at: BTreeMap<(i64, i64), u32> = pairs(&found).into_iter().zip(0..).collect();
            let order: UInt32Array = want.iter().map(|pair| Some(at[pair])).collect();
            let moved = found.take(&order).unwrap();
            for got in on_each_pool(|| left.join_outer_on(&right, &on, &on).unwrap()) {
                let what = format!("{kinds:?} {nl}x{nr}");
                assert!(pairs(&got) == want, "{what}: another order");
                assert_bit_identical(&got, &moved);
            }
        }
    }
}
