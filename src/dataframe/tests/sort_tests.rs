//! Multi-column sorting. Conventions are those of `sort_by`: missing values
//! (null, and NaN in float columns) last in both directions, floats
//! numerically (`-0.0` equals `0.0`), and ties keep row order. Every frame carries a trailing
//! `id` column holding the original row number, so tests can read back the
//! resulting order.

use crate::test_util::{Lcg, rows};
use crate::{DataFrame, RusticFramesError, Series, SortOptions};
use arrow::array::Array;
use std::cmp::Ordering;

fn id_column(n: usize) -> Series {
    Series::from("id", (0..n as i32).collect::<Vec<_>>())
}

// The `id` values of a frame, in its current row order.
fn ids(df: &DataFrame) -> Vec<usize> {
    let pos = df
        .columns()
        .iter()
        .position(|c| c.name() == "id")
        .expect("id column");
    (0..df.shape().0)
        .map(|i| df.row(i).unwrap()[pos].parse().unwrap())
        .collect()
}

// A column of a dtype that cannot be sorted.
fn unsupported_column(name: &str) -> Series {
    Series::new(
        name,
        std::sync::Arc::new(arrow::array::LargeStringArray::from(vec!["x", "y"])),
    )
}

#[test]
fn test_two_columns_mixed_directions() {
    let df = DataFrame::new(vec![
        Series::from("g", vec!["b", "a", "b", "a", "b"]),
        Series::from("v", vec![1i32, 2, 3, 1, 1]),
        id_column(5),
    ])
    .unwrap();
    let sorted = df.sort_by_columns(&[("g", true), ("v", false)]).unwrap();
    // a: v=2 (1), v=1 (3); b: v=3 (2), then the v=1 tie in row order (0, 4).
    assert_eq!(ids(&sorted), vec![1, 3, 2, 0, 4]);
    let sorted = df.sort_by_columns(&[("g", false), ("v", true)]).unwrap();
    assert_eq!(ids(&sorted), vec![0, 4, 2, 3, 1]);
}

#[test]
fn test_nulls_in_each_column_sort_last_in_both_directions() {
    let df = DataFrame::new(vec![
        Series::from("g", vec![Some("b"), None, Some("a"), None, Some("a")]),
        Series::from("v", vec![Some(1i32), Some(5), None, Some(2), Some(0)]),
        id_column(5),
    ])
    .unwrap();
    let asc = df.sort_by_columns(&[("g", true), ("v", true)]).unwrap();
    // "a" (v 0 then null last), then "b", then null g (v 2 then 5).
    assert_eq!(ids(&asc), vec![4, 2, 0, 3, 1]);
    let desc_v = df.sort_by_columns(&[("g", true), ("v", false)]).unwrap();
    assert_eq!(ids(&desc_v), vec![4, 2, 0, 1, 3]);
    // Descending g: "b", then "a" (v 0, null last), then null g.
    let desc_g = df.sort_by_columns(&[("g", false), ("v", true)]).unwrap();
    assert_eq!(ids(&desc_g), vec![0, 4, 2, 3, 1]);
}

#[test]
fn test_nan_is_missing_and_sorts_last_in_both_directions() {
    let df = DataFrame::new(vec![
        Series::from(
            "x",
            vec![1.0f64, f64::NAN, 1.0, f64::NAN, f64::NEG_INFINITY],
        ),
        Series::from("y", vec![2i32, 1, 1, 0, 5]),
        id_column(5),
    ])
    .unwrap();
    let asc = df.sort_by_columns(&[("x", true), ("y", true)]).unwrap();
    assert_eq!(ids(&asc), vec![4, 2, 0, 3, 1]);
    // NaN stays last when descending; NaN rows are one tie group (y asc).
    let desc = df.sort_by_columns(&[("x", false), ("y", true)]).unwrap();
    assert_eq!(ids(&desc), vec![2, 0, 4, 3, 1]);
}

#[test]
fn test_signed_zero_is_a_tie_in_float_keys() {
    let zeros = DataFrame::new(vec![
        Series::from("x", vec![0.0f64, -0.0, 0.0, -0.0]),
        id_column(4),
    ])
    .unwrap();
    // -0.0 == 0.0: every row ties, so row order is kept in both directions.
    for asc in [true, false] {
        let sorted = zeros.sort_by_columns(&[("x", asc)]).unwrap();
        assert_eq!(ids(&sorted), vec![0, 1, 2, 3], "asc={asc}");
        assert_eq!(ids(&zeros.top_k(&[("x", asc)], 3).unwrap()), vec![0, 1, 2]);
        assert_eq!(ids(&zeros.top_k(&[("x", asc)], 1).unwrap()), vec![0]);
    }
    // The tie is broken by the next key, not by the sign of the zero.
    let two = DataFrame::new(vec![
        Series::from("x", vec![0.0f32, -0.0, -1.0, 0.0, -0.0]),
        Series::from("y", vec![2i32, 1, 9, 0, 1]),
        id_column(5),
    ])
    .unwrap();
    let by = [("x", true), ("y", true)];
    assert_eq!(ids(&two.sort_by_columns(&by).unwrap()), vec![2, 3, 1, 4, 0]);
    assert_eq!(ids(&two.top_k(&by, 3).unwrap()), vec![2, 3, 1]);
    let by = [("x", false), ("y", true)];
    assert_eq!(ids(&two.sort_by_columns(&by).unwrap()), vec![3, 1, 4, 0, 2]);
    assert_eq!(ids(&two.top_k(&by, 2).unwrap()), vec![3, 1]);
}

#[test]
fn test_null_and_nan_are_one_missing_value_in_float_keys() {
    // Rows 1 (NaN), 2 (null), 4 (NaN) are all missing: last, in row order,
    // whatever the direction; the second key never splits them apart.
    let df = DataFrame::new(vec![
        Series::from(
            "x",
            vec![
                Some(2.0f64),
                Some(f64::NAN),
                None,
                Some(1.0),
                Some(f64::NAN),
            ],
        ),
        Series::from("y", vec![0i32, 3, 2, 0, 1]),
        id_column(5),
    ])
    .unwrap();
    for asc in [true, false] {
        let single = df.sort_by_columns(&[("x", asc)]).unwrap();
        let want = if asc {
            vec![3, 0, 1, 2, 4]
        } else {
            vec![0, 3, 1, 2, 4]
        };
        assert_eq!(ids(&single), want, "asc={asc}");
        assert_eq!(ids(&df.top_k(&[("x", asc)], 5).unwrap()), want);
        assert_eq!(ids(&df.top_k(&[("x", asc)], 3).unwrap()), want[..3]);
    }
    // With a second key, y breaks ties inside the missing group.
    let two = df.sort_by_columns(&[("x", true), ("y", true)]).unwrap();
    assert_eq!(ids(&two), vec![3, 0, 4, 2, 1]);
}

#[test]
fn test_ties_keep_row_order() {
    let n = 100;
    let df = DataFrame::new(vec![
        Series::from("a", vec![7i32; n]),
        Series::from("b", vec!["k"; n]),
        id_column(n),
    ])
    .unwrap();
    for dirs in [(true, true), (true, false), (false, true), (false, false)] {
        let sorted = df.sort_by_columns(&[("a", dirs.0), ("b", dirs.1)]).unwrap();
        assert_eq!(ids(&sorted), (0..n).collect::<Vec<_>>());
    }
}

#[test]
fn test_three_columns() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 1, 1, 1]),
        Series::from("b", vec!["x", "x", "y", "x"]),
        Series::from("c", vec![3i32, 1, 1, 1]),
        id_column(4),
    ])
    .unwrap();
    let sorted = df
        .sort_by_columns(&[("a", true), ("b", false), ("c", true)])
        .unwrap();
    assert_eq!(ids(&sorted), vec![2, 1, 3, 0]);
}

#[test]
fn test_empty_frame_keeps_schema() {
    let df = DataFrame::new(vec![
        Series::from("a", Vec::<i32>::new()),
        Series::from("b", Vec::<&str>::new()),
    ])
    .unwrap();
    let sorted = df.sort_by_columns(&[("a", true), ("b", false)]).unwrap();
    assert_eq!(sorted.shape(), (0, 2));
}

#[test]
fn test_all_columns_are_reordered_together() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![2i32, 1, 2, 1]),
        Series::from("s", vec!["p", "q", "r", "t"]),
        id_column(4),
    ])
    .unwrap();
    let sorted = df.sort_by_columns(&[("k", true)]).unwrap();
    assert_eq!(
        rows(&sorted),
        vec![
            vec!["1", "q", "1"],
            vec!["1", "t", "3"],
            vec!["2", "p", "0"],
            vec!["2", "r", "2"],
        ]
    );
}

#[test]
fn test_errors() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        // LargeUtf8 is a dtype that stays unsupported.
        unsupported_column("u"),
    ])
    .unwrap();
    assert!(matches!(
        df.sort_by_columns(&[]),
        Err(RusticFramesError::OperationNotSupported(_))
    ));
    assert!(matches!(
        df.sort_by_columns(&[("a", true), ("nope", true)]),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
    // Unsupported dtypes fail exactly like sort_by, in any key position.
    let expected = format!("{:?}", df.sort_by("u", true).unwrap_err());
    let single = df.sort_by_columns(&[("u", true)]).unwrap_err();
    let second = df.sort_by_columns(&[("a", true), ("u", true)]).unwrap_err();
    assert_eq!(format!("{single:?}"), expected);
    assert_eq!(format!("{second:?}"), expected);
}

// Random key columns, from the shared `Lcg`.
fn gen_ints(rng: &mut Lcg, n: usize, domain: u64) -> Vec<Option<i32>> {
    (0..n)
        .map(|_| {
            let r = rng.next();
            (!r.is_multiple_of(7)).then(|| ((r >> 4) % domain) as i32 - (domain / 2) as i32)
        })
        .collect()
}

fn gen_floats(rng: &mut Lcg, n: usize) -> Vec<Option<f64>> {
    let pool = [
        f64::NAN,
        -f64::NAN,
        -0.0,
        0.0,
        1.5,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        3.0,
    ];
    (0..n)
        .map(|_| {
            let r = rng.next();
            (!r.is_multiple_of(6)).then(|| pool[((r >> 4) % pool.len() as u64) as usize])
        })
        .collect()
}

fn gen_strings(rng: &mut Lcg, n: usize) -> Vec<Option<&'static str>> {
    let pool = ["", "a", "ab", "b", "B", "zz"];
    (0..n)
        .map(|_| {
            let r = rng.next();
            (!r.is_multiple_of(5)).then(|| pool[((r >> 4) % pool.len() as u64) as usize])
        })
        .collect()
}

fn gen_bools(rng: &mut Lcg, n: usize) -> Vec<Option<bool>> {
    (0..n)
        .map(|_| {
            let r = rng.next();
            (!r.is_multiple_of(4)).then_some((r >> 4) & 1 == 0)
        })
        .collect()
}

#[test]
fn test_sort_by_equals_single_column_sort_by_columns() {
    let n = 300;
    let mut rng = Lcg(42);
    let ints = gen_ints(&mut rng, n, 12);
    let cols = vec![
        Series::from("i32", ints.clone()),
        Series::from(
            "i64",
            ints.iter().map(|v| v.map(i64::from)).collect::<Vec<_>>(),
        ),
        Series::from("f64", gen_floats(&mut rng, n)),
        Series::from(
            "f32",
            gen_floats(&mut rng, n)
                .into_iter()
                .map(|v| v.map(|x| x as f32))
                .collect::<Vec<_>>(),
        ),
        Series::from("s", gen_strings(&mut rng, n)),
        Series::from("b", gen_bools(&mut rng, n)),
        id_column(n),
    ];
    let df = DataFrame::new(cols).unwrap();
    for name in ["i32", "i64", "f64", "f32", "s", "b"] {
        for asc in [true, false] {
            let a = df.sort_by(name, asc).unwrap();
            let b = df.sort_by_columns(&[(name, asc)]).unwrap();
            assert_eq!(rows(&a), rows(&b), "{name} ascending={asc}");
        }
    }
}

// Reference implementation: stable sort of the row numbers with the
// sort_by conventions, written independently of the library.
fn naive_order(n: usize, keys: &[(Vec<Option<f64>>, bool)]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        for (col, asc) in keys {
            // Missing values (null, and NaN) sort last in both directions.
            let na = |v: Option<f64>| v.filter(|x| !x.is_nan());
            let o = match (na(col[a]), na(col[b])) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                // -0.0 and 0.0 are equal.
                (Some(x), Some(y)) if x == y => Ordering::Equal,
                (Some(x), Some(y)) if *asc => x.total_cmp(&y),
                (Some(x), Some(y)) => y.total_cmp(&x),
            };
            if o != Ordering::Equal {
                return o;
            }
        }
        Ordering::Equal
    });
    idx
}

fn check_against_naive(n_cols: usize, domain: u64) {
    let n = 200;
    let mut rng = Lcg(7 + n_cols as u64);
    let data: Vec<Vec<Option<i32>>> = (0..n_cols).map(|_| gen_ints(&mut rng, n, domain)).collect();
    let mut cols: Vec<Series> = data
        .iter()
        .enumerate()
        .map(|(i, d)| Series::from(&format!("c{i}"), d.clone()))
        .collect();
    cols.push(id_column(n));
    let df = DataFrame::new(cols).unwrap();
    for pattern in 0..4u32 {
        let dirs: Vec<bool> = (0..n_cols).map(|i| (pattern >> (i % 2)) & 1 == 0).collect();
        let names: Vec<String> = (0..n_cols).map(|i| format!("c{i}")).collect();
        let by: Vec<(&str, bool)> = names
            .iter()
            .zip(&dirs)
            .map(|(n, d)| (n.as_str(), *d))
            .collect();
        let keys: Vec<(Vec<Option<f64>>, bool)> = data
            .iter()
            .zip(&dirs)
            .map(|(d, asc)| (d.iter().map(|v| v.map(f64::from)).collect(), *asc))
            .collect();
        let got = df.sort_by_columns(&by).unwrap();
        assert_eq!(ids(&got), naive_order(n, &keys), "{n_cols} cols, {dirs:?}");
    }
}

#[test]
fn test_matches_naive_reference_for_few_columns() {
    check_against_naive(2, 5);
    check_against_naive(3, 4);
}

#[test]
fn test_matches_naive_reference_for_many_columns() {
    // Enough columns that the rank tuples no longer fit in 64, then 128 bits.
    check_against_naive(9, 3);
    check_against_naive(17, 2);
}

#[test]
fn test_mixed_dtypes_match_naive_reference() {
    let n = 200;
    let mut rng = Lcg(99);
    let s = gen_strings(&mut rng, n);
    let f = gen_floats(&mut rng, n);
    let b = gen_bools(&mut rng, n);
    let df = DataFrame::new(vec![
        Series::from("s", s.clone()),
        Series::from("f", f.clone()),
        Series::from("b", b.clone()),
        id_column(n),
    ])
    .unwrap();
    // Strings and bools are mapped to f64 ranks that preserve their order.
    let sk: Vec<Option<f64>> = s
        .iter()
        .map(|v| {
            v.map(|x| {
                ["", "B", "a", "ab", "b", "zz"]
                    .iter()
                    .position(|p| *p == x)
                    .unwrap() as f64
            })
        })
        .collect();
    let bk: Vec<Option<f64>> = b.iter().map(|v| v.map(|x| x as u8 as f64)).collect();
    for (ds, df_, db) in [
        (true, false, true),
        (false, true, false),
        (true, true, true),
    ] {
        let got = df
            .sort_by_columns(&[("s", ds), ("f", df_), ("b", db)])
            .unwrap();
        let want = naive_order(n, &[(sk.clone(), ds), (f.clone(), df_), (bk.clone(), db)]);
        assert_eq!(ids(&got), want);
    }
}

// The first `k` rows of the fully sorted frame, as formatted rows.
fn head_of_full_sort(df: &DataFrame, by: &[(&str, bool)], k: usize) -> Vec<Vec<String>> {
    let sorted = df.sort_by_columns(by).unwrap();
    rows(&sorted).into_iter().take(k).collect()
}

#[test]
fn test_top_k_ties_straddling_the_boundary_keep_row_order() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 1, 1, 0, 1]),
        id_column(5),
    ])
    .unwrap();
    assert_eq!(ids(&df.top_k(&[("a", true)], 1).unwrap()), vec![3]);
    assert_eq!(ids(&df.top_k(&[("a", true)], 2).unwrap()), vec![3, 0]);
    assert_eq!(ids(&df.top_k(&[("a", true)], 3).unwrap()), vec![3, 0, 1]);
    // Descending: the three-way tie comes first, in row order.
    assert_eq!(ids(&df.top_k(&[("a", false)], 2).unwrap()), vec![0, 1]);
}

#[test]
fn test_top_k_multi_column_with_nulls_and_nan() {
    let df = DataFrame::new(vec![
        Series::from("g", vec![Some("b"), None, Some("a"), None, Some("a")]),
        Series::from(
            "x",
            vec![Some(1.0f64), Some(f64::NAN), None, Some(0.0), Some(-0.0)],
        ),
        id_column(5),
    ])
    .unwrap();
    let by = [("g", false), ("x", true)];
    // "b", then "a" (-0.0, then the missing x), then null g (x 0.0, then
    // the missing NaN).
    assert_eq!(ids(&df.top_k(&by, 5).unwrap()), vec![0, 4, 2, 3, 1]);
    assert_eq!(ids(&df.top_k(&by, 2).unwrap()), vec![0, 4]);
    assert_eq!(ids(&df.top_k(&by, 4).unwrap()), vec![0, 4, 2, 3]);
}

#[test]
fn test_top_k_zero_gives_empty_frame_with_same_schema() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![3i32, 1, 2]),
        Series::from("s", vec!["x", "y", "z"]),
    ])
    .unwrap();
    let top = df.top_k(&[("a", true)], 0).unwrap();
    assert_eq!(top.shape(), (0, 2));
    let names: Vec<_> = top.columns().iter().map(|c| c.name().to_string()).collect();
    assert_eq!(names, vec!["a", "s"]);
    assert_eq!(top.columns()[0].dtype(), df.columns()[0].dtype());
    assert_eq!(top.columns()[1].dtype(), df.columns()[1].dtype());
}

#[test]
fn test_top_k_larger_than_frame_gives_whole_sorted_frame() {
    let df = DataFrame::new(vec![Series::from("a", vec![3i32, 1, 2, 1]), id_column(4)]).unwrap();
    for k in [4, 5, 1000, usize::MAX] {
        let top = df.top_k(&[("a", false)], k).unwrap();
        assert_eq!(ids(&top), vec![0, 2, 1, 3], "k={k}");
    }
    let empty = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
    assert_eq!(empty.top_k(&[("a", true)], 3).unwrap().shape(), (0, 1));
}

#[test]
fn test_top_k_matches_full_sort_head() {
    let n = 200;
    let mut rng = Lcg(2024);
    let df = DataFrame::new(vec![
        // Few distinct values, so ties straddle almost every boundary.
        Series::from("i", gen_ints(&mut rng, n, 3)),
        Series::from("f", gen_floats(&mut rng, n)),
        Series::from("s", gen_strings(&mut rng, n)),
        Series::from("b", gen_bools(&mut rng, n)),
        id_column(n),
    ])
    .unwrap();
    let keysets: Vec<Vec<(&str, bool)>> = vec![
        vec![("i", true)],
        vec![("i", false)],
        vec![("f", true)],
        vec![("f", false)],
        vec![("s", false)],
        vec![("b", true)],
        vec![("i", true), ("f", false)],
        vec![("s", true), ("b", false), ("f", true)],
        vec![("b", false), ("i", false), ("s", true), ("f", false)],
    ];
    for by in &keysets {
        for k in [1, 2, 3, 5, 17, 50, 99, 100, 150, 199, 200, 201] {
            let top = df.top_k(by, k).unwrap();
            assert_eq!(rows(&top), head_of_full_sort(&df, by, k), "{by:?} k={k}");
        }
    }
}

#[test]
fn test_top_k_errors_match_sort_by_columns() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        // LargeUtf8 is a dtype that stays unsupported.
        unsupported_column("u"),
    ])
    .unwrap();
    for k in [0, 1, 5] {
        assert!(matches!(
            df.top_k(&[], k),
            Err(RusticFramesError::OperationNotSupported(_))
        ));
        assert!(matches!(
            df.top_k(&[("nope", true)], k),
            Err(RusticFramesError::ColumnNotFound(_))
        ));
        let expected = format!(
            "{:?}",
            df.sort_by_columns(&[("a", true), ("u", true)]).unwrap_err()
        );
        let got = df.top_k(&[("a", true), ("u", true)], k).unwrap_err();
        assert_eq!(format!("{got:?}"), expected);
    }
}

// ---- every sortable dtype, pinned before sort.rs is refactored ----

// Sorts a frame holding `column` (named "c") and an `id` column in both
// directions and checks, for each: the exact row order, that `sort_by`,
// `sort_by_columns` and `top_k` all agree, and that `top_k(k)` is the head
// of the full sort for every `k` (ties at every boundary included).
fn check_sortable(column: Series, asc_ids: &[usize], desc_ids: &[usize]) -> Vec<String> {
    let n = column.len();
    let input: Vec<String> = (0..n).map(|i| column.value_at(i).unwrap()).collect();
    let df = DataFrame::new(vec![column, id_column(n)]).unwrap();
    for (ascending, want) in [(true, asc_ids), (false, desc_ids)] {
        let sorted = df.sort_by("c", ascending).unwrap();
        assert_eq!(ids(&sorted), want, "ascending = {ascending}");
        assert_eq!(
            sorted,
            df.sort_by_columns(&[("c", ascending)]).unwrap(),
            "ascending = {ascending}"
        );
        let values: Vec<String> = (0..n).map(|i| sorted.row(i).unwrap()[0].clone()).collect();
        let expected: Vec<String> = want.iter().map(|&i| input[i].clone()).collect();
        assert_eq!(values, expected, "ascending = {ascending}");
        for k in 0..=n + 1 {
            assert_eq!(
                rows(&df.top_k(&[("c", ascending)], k).unwrap()),
                head_of_full_sort(&df, &[("c", ascending)], k),
                "ascending = {ascending}, k = {k}"
            );
        }
    }
    (0..n)
        .map(|i| df.sort_by("c", true).unwrap().row(i).unwrap()[0].clone())
        .collect()
}

// Row numbers of the integer-like pattern `[3, null, 1, 3, 2, 1, null]`:
// nulls last, ties in row order.
const INT_PATTERN: [Option<i64>; 7] = [Some(3), None, Some(1), Some(3), Some(2), Some(1), None];
const INT_ASC: [usize; 7] = [2, 5, 4, 0, 3, 1, 6];
const INT_DESC: [usize; 7] = [0, 3, 4, 2, 5, 1, 6];

fn int_pattern<T>(convert: impl Fn(i64) -> T) -> Vec<Option<T>> {
    INT_PATTERN.iter().map(|v| v.map(&convert)).collect()
}

#[test]
fn test_sort_and_top_k_int32() {
    let col = Series::from("c", int_pattern(|v| v as i32));
    let asc = check_sortable(col, &INT_ASC, &INT_DESC);
    assert_eq!(asc, ["1", "1", "2", "3", "3", "null", "null"]);
}

#[test]
fn test_sort_and_top_k_int64() {
    let col = Series::from("c", int_pattern(|v| v * 10_000_000_000));
    let asc = check_sortable(col, &INT_ASC, &INT_DESC);
    assert_eq!(asc[0], "10000000000");
    assert_eq!(asc[4], "30000000000");
}

#[test]
fn test_sort_and_top_k_float32_and_float64() {
    // Null and NaN are one missing value, last in both directions; -0.0
    // and 0.0 are equal, so they keep row order.
    let f64s = vec![
        Some(1.5f64),
        Some(f64::NAN),
        Some(-0.0),
        Some(0.0),
        None,
        Some(-1.0),
        Some(f64::NAN),
        Some(0.0),
    ];
    let asc = [5, 2, 3, 7, 0, 1, 4, 6];
    let desc = [0, 2, 3, 7, 5, 1, 4, 6];
    let shown = check_sortable(Series::from("c", f64s.clone()), &asc, &desc);
    assert_eq!(shown[0], "-1");
    assert_eq!(shown[1], (-0.0f64).to_string());
    assert_eq!(shown[2], 0.0f64.to_string());
    assert_eq!(shown[5], f64::NAN.to_string());
    assert_eq!(shown[6], "null");
    assert_eq!(shown[7], f64::NAN.to_string());
    let f32s: Vec<Option<f32>> = f64s.iter().map(|v| v.map(|x| x as f32)).collect();
    check_sortable(Series::from("c", f32s), &asc, &desc);
}

#[test]
fn test_sort_and_top_k_utf8() {
    // Byte order: "" < "Zed" < "apple" < "fig" < "pear".
    let col = Series::from(
        "c",
        vec![
            Some("pear"),
            Some("apple"),
            None,
            Some("fig"),
            Some("apple"),
            Some("Zed"),
            Some("fig"),
            Some(""),
        ],
    );
    let asc = check_sortable(col, &[7, 5, 1, 4, 3, 6, 0, 2], &[0, 3, 6, 1, 4, 5, 7, 2]);
    assert_eq!(asc[7], "null");
    assert_eq!(asc[4], "fig");
}

#[test]
fn test_sort_and_top_k_boolean() {
    let col = Series::from(
        "c",
        vec![Some(true), None, Some(false), Some(true), Some(false), None],
    );
    let asc = check_sortable(col, &[2, 4, 0, 3, 1, 5], &[0, 3, 2, 4, 1, 5]);
    assert_eq!(asc, ["false", "false", "true", "true", "null", "null"]);
}

#[test]
fn test_sort_and_top_k_date32_and_date64() {
    use arrow::array::{Date32Array, Date64Array};
    use std::sync::Arc;
    let date32 = Date32Array::from(int_pattern(|v| 19_000 + v as i32));
    let asc = check_sortable(Series::new("c", Arc::new(date32)), &INT_ASC, &INT_DESC);
    assert_eq!(asc[0], "2022-01-09");
    let date64 = Date64Array::from(int_pattern(|v| 1_640_995_200_000 + v * 86_400_000));
    let asc = check_sortable(Series::new("c", Arc::new(date64)), &INT_ASC, &INT_DESC);
    assert_eq!(asc[0], "2022-01-02 00:00:00");
}

#[test]
fn test_sort_and_top_k_timestamps_in_every_unit() {
    use arrow::array::{
        TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray,
    };
    use std::sync::Arc;
    let base = 1_700_000_000i64;
    let sec = TimestampSecondArray::from(int_pattern(|v| base + v));
    let ms = TimestampMillisecondArray::from(int_pattern(|v| base * 1_000 + v));
    let us = TimestampMicrosecondArray::from(int_pattern(|v| base * 1_000_000 + v));
    let ns = TimestampNanosecondArray::from(int_pattern(|v| base * 1_000_000_000 + v));
    check_sortable(Series::new("c", Arc::new(sec)), &INT_ASC, &INT_DESC);
    check_sortable(Series::new("c", Arc::new(ms)), &INT_ASC, &INT_DESC);
    check_sortable(Series::new("c", Arc::new(us)), &INT_ASC, &INT_DESC);
    check_sortable(Series::new("c", Arc::new(ns)), &INT_ASC, &INT_DESC);
    // With a timezone: the instant decides, the zone does not.
    let zoned =
        TimestampMillisecondArray::from(int_pattern(|v| base * 1_000 + v)).with_timezone("UTC");
    check_sortable(Series::new("c", Arc::new(zoned)), &INT_ASC, &INT_DESC);
}

// ---------------------------------------------------------------------------
// Two keys that are copies of each other against the single-key sort, and
// more than 65,536 rows (parallel paths, packed ranks) against a naive
// stable reference.
// ---------------------------------------------------------------------------

#[test]
fn test_two_keys_with_a_copied_column_match_the_single_key_sort() {
    let keys: Vec<Option<i32>> = (0..300usize)
        .map(|i| (i % 11 != 0).then(|| (i * 31 % 17) as i32))
        .collect();
    let df = DataFrame::new(vec![
        Series::from("k", keys.clone()),
        Series::from("k_copy", keys),
        id_column(300),
    ])
    .unwrap();
    for asc in [true, false] {
        let single = df.sort_by("k", asc).unwrap();
        let both = df.sort_by_columns(&[("k", asc), ("k_copy", asc)]).unwrap();
        assert_eq!(ids(&both), ids(&single), "ascending={asc}");
    }
}

// Nulls last in both directions, with the value in the given direction.
fn cmp_opt<T: Ord>(a: &Option<T>, b: &Option<T>, asc: bool) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Greater,
        (_, None) => Ordering::Less,
        (Some(x), Some(y)) if asc => x.cmp(y),
        (Some(x), Some(y)) => y.cmp(x),
    }
}

#[test]
fn test_large_four_key_sort_and_top_k_match_a_stable_reference() {
    let n = 70_000usize;
    let a: Vec<Option<i32>> = (0..n)
        .map(|i| (i % 19 != 0).then(|| (i * 7_919 % 50) as i32))
        .collect();
    let names = ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"];
    let b: Vec<Option<&str>> = (0..n)
        .map(|i| (i % 23 != 0).then(|| names[i * 31 % 9]))
        .collect();
    // Totally ordered stand-in for a float key: scaled integers.
    let c: Vec<Option<i64>> = (0..n)
        .map(|i| (i % 29 != 0).then(|| (i * 13 % 101) as i64 - 50))
        .collect();
    let d: Vec<Option<i64>> = (0..n)
        .map(|i| (i % 31 != 0).then(|| (i * 3 % 1_000) as i64))
        .collect();
    let df = DataFrame::new(vec![
        Series::from("a", a.clone()),
        Series::from("b", b.clone()),
        Series::from(
            "c",
            c.iter()
                .map(|v| v.map(|v| v as f64 / 4.0))
                .collect::<Vec<_>>(),
        ),
        Series::from("d", d.clone()),
        id_column(n),
    ])
    .unwrap();
    let by = [("a", true), ("b", false), ("c", true), ("d", false)];

    let mut want: Vec<usize> = (0..n).collect();
    want.sort_by(|&i, &j| {
        cmp_opt(&a[i], &a[j], true)
            .then_with(|| cmp_opt(&b[i], &b[j], false))
            .then_with(|| cmp_opt(&c[i], &c[j], true))
            .then_with(|| cmp_opt(&d[i], &d[j], false))
    });

    assert_eq!(ids(&df.sort_by_columns(&by).unwrap()), want);
    for k in [1usize, 100, 5_000, 40_000] {
        assert_eq!(
            ids(&df.top_k(&by, k).unwrap()),
            want[..k].to_vec(),
            "top_k {k}"
        );
    }
}

// ---------------------------------------------------------------------------
// SortOptions: `nulls_last` and `nan_is_null`, in all four combinations.
// `-0.0 == 0.0` holds in every mode.
// ---------------------------------------------------------------------------

fn opts(nulls_last: bool, nan_is_null: bool) -> SortOptions {
    SortOptions {
        nulls_last,
        nan_is_null,
    }
}

const ALL_OPTIONS: [(bool, bool); 4] = [(true, true), (false, true), (true, false), (false, false)];

fn option_frame() -> DataFrame {
    DataFrame::new(vec![
        Series::from(
            "x",
            vec![
                Some(1.0f64),
                Some(f64::NAN),
                None,
                Some(f64::NEG_INFINITY),
                Some(0.0),
                Some(-0.0),
                Some(f64::INFINITY),
                Some(f64::NAN),
                None,
                Some(-1.0),
            ],
        ),
        id_column(10),
    ])
    .unwrap()
}

#[test]
fn test_default_options_are_pandas_and_match_the_plain_methods() {
    let o = SortOptions::default();
    assert!(o.nulls_last && o.nan_is_null);
    let df = option_frame();
    for asc in [true, false] {
        let by = [("x", asc)];
        assert_eq!(
            ids(&df.sort_by_columns_with(&by, o).unwrap()),
            ids(&df.sort_by_columns(&by).unwrap())
        );
        assert_eq!(
            ids(&df.top_k_with(&by, 4, o).unwrap()),
            ids(&df.top_k(&by, 4).unwrap())
        );
    }
}

#[test]
fn test_sort_options_order_nulls_and_nan_in_every_combination() {
    let df = option_frame();
    // Present numbers ascending: -inf(3), -1(9), 0.0(4) and -0.0(5) tied in
    // row order, 1(0), inf(6). Missing: NaN rows 1 and 7, null rows 2 and 8.
    // (nulls_last, nan_is_null), ascending ids, descending ids.
    type Case = ((bool, bool), [usize; 10], [usize; 10]);
    let cases: [Case; 4] = [
        // nulls last, NaN is null: all four missing rows last, row order.
        (
            (true, true),
            [3, 9, 4, 5, 0, 6, 1, 2, 7, 8],
            [6, 0, 4, 5, 9, 3, 1, 2, 7, 8],
        ),
        // nulls first, NaN is null.
        (
            (false, true),
            [1, 2, 7, 8, 3, 9, 4, 5, 0, 6],
            [1, 2, 7, 8, 6, 0, 4, 5, 9, 3],
        ),
        // nulls last, NaN is a number above +inf: NaN last ascending and
        // first descending; nulls last either way.
        (
            (true, false),
            [3, 9, 4, 5, 0, 6, 1, 7, 2, 8],
            [1, 7, 6, 0, 4, 5, 9, 3, 2, 8],
        ),
        // nulls first, NaN is a number.
        (
            (false, false),
            [2, 8, 3, 9, 4, 5, 0, 6, 1, 7],
            [2, 8, 1, 7, 6, 0, 4, 5, 9, 3],
        ),
    ];
    for ((nulls_last, nan_is_null), asc, desc) in cases {
        let o = opts(nulls_last, nan_is_null);
        for (ascending, want) in [(true, asc), (false, desc)] {
            let by = [("x", ascending)];
            let label =
                format!("nulls_last={nulls_last} nan_is_null={nan_is_null} asc={ascending}");
            let sorted = df.sort_by_columns_with(&by, o).unwrap();
            assert_eq!(ids(&sorted), want, "{label}");
            for k in 0..=11 {
                let top = df.top_k_with(&by, k, o).unwrap();
                assert_eq!(ids(&top), want[..k.min(10)], "{label} k={k}");
            }
        }
    }
}

// Stable reference with the option semantics, written independently of the
// library: missing = null (and NaN when `nan_is_null`), NaN above +inf
// otherwise, `-0.0 == 0.0`.
fn naive_order_with(n: usize, keys: &[(Vec<Option<f64>>, bool)], o: SortOptions) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        for (col, asc) in keys {
            let missing = |v: Option<f64>| v.filter(|x| !(o.nan_is_null && x.is_nan()));
            let ord = match (missing(col[a]), missing(col[b])) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) if o.nulls_last => Ordering::Greater,
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) if o.nulls_last => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(x), Some(y)) => {
                    let ord = match (x.is_nan(), y.is_nan()) {
                        (true, true) => Ordering::Equal,
                        (true, false) => Ordering::Greater,
                        (false, true) => Ordering::Less,
                        (false, false) => x.partial_cmp(&y).unwrap(),
                    };
                    if *asc { ord } else { ord.reverse() }
                }
            };
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    });
    idx
}

#[test]
fn test_sort_options_match_a_naive_reference_on_random_floats() {
    let n = 250;
    let mut rng = Lcg(31337);
    let f1 = gen_floats(&mut rng, n);
    let f2 = gen_floats(&mut rng, n);
    let i = gen_ints(&mut rng, n, 4);
    let df = DataFrame::new(vec![
        Series::from("f1", f1.clone()),
        Series::from("f2", f2.clone()),
        Series::from(
            "f32",
            f1.iter().map(|v| v.map(|x| x as f32)).collect::<Vec<_>>(),
        ),
        Series::from("i", i.clone()),
        id_column(n),
    ])
    .unwrap();
    let ints: Vec<Option<f64>> = i.iter().map(|v| v.map(f64::from)).collect();
    let f32s: Vec<Option<f64>> = f1.iter().map(|v| v.map(|x| x as f32 as f64)).collect();
    for (nulls_last, nan_is_null) in ALL_OPTIONS {
        let o = opts(nulls_last, nan_is_null);
        for (da, db) in [(true, true), (true, false), (false, true), (false, false)] {
            type Keys = Vec<(Vec<Option<f64>>, bool)>;
            let cases: Vec<(Vec<(&str, bool)>, Keys)> = vec![
                (vec![("f1", da)], vec![(f1.clone(), da)]),
                (vec![("f32", da)], vec![(f32s.clone(), da)]),
                (
                    vec![("f1", da), ("f2", db)],
                    vec![(f1.clone(), da), (f2.clone(), db)],
                ),
                (
                    vec![("i", da), ("f1", db), ("f2", da)],
                    vec![(ints.clone(), da), (f1.clone(), db), (f2.clone(), da)],
                ),
            ];
            for (by, keys) in cases {
                let want = naive_order_with(n, &keys, o);
                let got = df.sort_by_columns_with(&by, o).unwrap();
                let label = format!("{by:?} {o:?}");
                assert_eq!(ids(&got), want, "{label}");
                for k in [0, 1, 3, 20, 31, 32, 100, 249, 250, 251] {
                    let top = df.top_k_with(&by, k, o).unwrap();
                    assert_eq!(ids(&top), want[..k.min(n)], "{label} k={k}");
                }
            }
        }
    }
}

#[test]
fn test_nulls_last_false_applies_to_every_dtype_and_direction() {
    let df = DataFrame::new(vec![
        Series::from("i", vec![Some(2i32), None, Some(1), None]),
        Series::from("s", vec![Some("b"), None, Some("a"), None]),
        Series::from("b", vec![Some(true), None, Some(false), None]),
        id_column(4),
    ])
    .unwrap();
    for col in ["i", "s", "b"] {
        let first = opts(false, true);
        assert_eq!(
            ids(&df.sort_by_columns_with(&[(col, true)], first).unwrap()),
            vec![1, 3, 2, 0],
            "{col} asc"
        );
        assert_eq!(
            ids(&df.sort_by_columns_with(&[(col, false)], first).unwrap()),
            vec![1, 3, 0, 2],
            "{col} desc"
        );
        assert_eq!(
            ids(&df.top_k_with(&[(col, false)], 3, first).unwrap()),
            vec![1, 3, 0],
            "{col} top_k"
        );
        let last = opts(true, false);
        assert_eq!(
            ids(&df.sort_by_columns_with(&[(col, false)], last).unwrap()),
            vec![0, 2, 1, 3],
            "{col} last"
        );
    }
}

#[test]
fn test_sort_options_errors_match_sort_by_columns() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![1i32, 2]),
        // LargeUtf8 is a dtype that stays unsupported.
        unsupported_column("u"),
    ])
    .unwrap();
    let o = opts(false, false);
    assert!(matches!(
        df.sort_by_columns_with(&[], o),
        Err(RusticFramesError::OperationNotSupported(_))
    ));
    assert!(matches!(
        df.top_k_with(&[("nope", true)], 1, o),
        Err(RusticFramesError::ColumnNotFound(_))
    ));
    assert!(df.sort_by_columns_with(&[("u", true)], o).is_err());
}

// Sorting on every integer width: single key, multi-key and top-k, in both
// directions, missing values last, ties in row order.
macro_rules! int_sort_tests {
    ($($name:ident: $ty:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            let df = DataFrame::new(vec![
                Series::from(
                    "v",
                    vec![Some(3 as $ty), Some(<$ty>::MIN), None, Some(<$ty>::MAX), Some(1), Some(3)],
                ),
                Series::from("g", vec!["b", "a", "a", "b", "a", "a"]),
                id_column(6),
            ])
            .unwrap();
            // pandas: sort_values("v", kind="stable", na_position="last")
            assert_eq!(ids(&df.sort_by("v", true).unwrap()), vec![1, 4, 0, 5, 3, 2]);
            assert_eq!(ids(&df.sort_by("v", false).unwrap()), vec![3, 0, 5, 4, 1, 2]);
            assert_eq!(ids(&df.sort_by_asc("v").unwrap()), vec![1, 4, 0, 5, 3, 2]);
            assert_eq!(ids(&df.sort_by_desc("v").unwrap()), vec![3, 0, 5, 4, 1, 2]);
            // g ascending, then v descending: a has ids 5, 4, 1, then the
            // null (2); b has 3, 0.
            let by_g_then_v = df.sort_by_columns(&[("g", true), ("v", false)]).unwrap();
            assert_eq!(ids(&by_g_then_v), vec![5, 4, 1, 2, 3, 0]);
            // v ascending, the tie on 3 broken by g: "a" (5) before "b" (0).
            let by_v_then_g = df.sort_by_columns(&[("v", true), ("g", true)]).unwrap();
            assert_eq!(ids(&by_v_then_g), vec![1, 4, 5, 0, 3, 2]);
            assert_eq!(ids(&df.top_k(&[("v", false)], 3).unwrap()), vec![3, 0, 5]);
            assert_eq!(ids(&df.top_k(&[("v", true)], 2).unwrap()), vec![1, 4]);
            assert_eq!(ids(&df.top_k(&[("g", true), ("v", true)], 4).unwrap()), vec![1, 4, 5, 2]);

            // Long enough for the parallel sort.
            let n = 70_000usize;
            let vals: Vec<$ty> = (0..n).map(|i| ((i * 7919) % 100) as $ty).collect();
            let big = DataFrame::new(vec![Series::from("v", vals.clone()), id_column(n)]).unwrap();
            let mut expected: Vec<usize> = (0..n).collect();
            expected.sort_by_key(|&i| vals[i]);
            assert_eq!(ids(&big.sort_by("v", true).unwrap()), expected);
        }
    )*};
}

int_sort_tests!(
    test_sort_int8: i8,
    test_sort_int16: i16,
    test_sort_uint8: u8,
    test_sort_uint16: u16,
    test_sort_uint32: u32,
    test_sort_uint64: u64,
);

// `df` cut into consecutive runs of the given lengths, each sorted by `by`
// with `options`, end to end, with the runs' lengths.
fn sorted_runs(
    df: &DataFrame,
    lens: &[usize],
    by: &[(&str, bool)],
    options: SortOptions,
) -> (DataFrame, Vec<usize>) {
    let mut start = 0;
    let runs: Vec<DataFrame> = lens
        .iter()
        .map(|&len| {
            let run = df.take_indices(&(start..start + len).collect::<Vec<_>>());
            start += len;
            run.unwrap().sort_by_columns_with(by, options).unwrap()
        })
        .collect();
    (DataFrame::concat(&runs).unwrap(), lens.to_vec())
}

#[test]
fn test_merged_sorted_runs_are_the_whole_sort() {
    // Few distinct keys, nulls, NaN and -0.0: most rows tie with rows of
    // other runs, which must come in input order. The large frame is
    // merged in parts cut inside runs of equal keys.
    for (n, seed) in [(300, 7), (140_000, 11)] {
        let mut rng = Lcg(seed);
        let df = DataFrame::new(vec![
            Series::from("i", gen_ints(&mut rng, n, 5)),
            Series::from("f", gen_floats(&mut rng, n)),
            Series::from("s", gen_strings(&mut rng, n)),
            Series::from("b", gen_bools(&mut rng, n)),
            id_column(n),
        ])
        .unwrap();
        // Runs of every length, an empty one, and the whole frame as one.
        let mut lens = Vec::new();
        let mut left = n;
        while left > 0 {
            let len = (rng.next() as usize % (n / 3 + 2)).min(left);
            lens.push(len);
            left -= len;
        }
        let o = SortOptions::new();
        let keys: [(&[(&str, bool)], SortOptions); 5] = [
            (&[("i", true)], o),
            (&[("f", false)], o.nan_is_null(false)),
            (&[("s", true), ("f", true)], o.nulls_last(false)),
            (&[("b", false), ("i", false), ("s", true)], o),
            (
                &[("f", true), ("b", true)],
                o.nulls_last(false).nan_is_null(false),
            ),
        ];
        for cut in [lens.clone(), vec![n]] {
            for (by, options) in keys {
                let (runs, lens) = sorted_runs(&df, &cut, by, options);
                let merged = runs.merge_sorted_runs(by, options, &lens).unwrap();
                let whole = df.sort_by_columns_with(by, options).unwrap();
                assert_eq!(merged, whole, "{by:?} {options:?}");
            }
        }
    }
}

#[test]
fn test_merged_sorted_runs_fail_as_the_sort_does() {
    let df = DataFrame::new(vec![
        Series::from("a", vec![2i32, 1]),
        unsupported_column("u"),
        id_column(2),
    ])
    .unwrap();
    for by in [&[][..], &[("nope", true)], &[("a", true), ("u", true)]] {
        let merged = df.merge_sorted_runs(by, SortOptions::new(), &[1, 1]);
        let sorted = df.sort_by_columns_with(by, SortOptions::new());
        assert_eq!(format!("{merged:?}"), format!("{sorted:?}"));
    }
}

#[test]
fn test_merged_short_runs_are_the_whole_sort() {
    // Enough rows to be merged in several parts, in runs shorter than the
    // spacing of the rows sampled to cut the parts.
    let n = 140_000;
    let df = DataFrame::new(vec![
        Series::from(
            "k",
            (0..n as i64).map(|i| (i * 7919) % 1000).collect::<Vec<_>>(),
        ),
        id_column(n),
    ])
    .unwrap();
    let by: &[(&str, bool)] = &[("k", true)];
    let options = SortOptions::new();
    for len in [7_000, 1, 8_191] {
        let mut lens = vec![len; n / len];
        lens.push(n - len * lens.len());
        let (runs, lens) = sorted_runs(&df, &lens, by, options);
        let merged = runs.merge_sorted_runs(by, options, &lens).unwrap();
        assert_eq!(
            merged,
            df.sort_by_columns_with(by, options).unwrap(),
            "{len}"
        );
    }
}

#[test]
fn test_sort_above_parallel_threshold_asc() {
    // Long enough to take the parallel sort when the `rayon` feature is
    // enabled; the result must be sorted either way.
    let len = 200_000usize;
    let vals: Vec<i32> = (0..len).map(|i| ((len - i - 1) % 100_000) as i32).collect();
    let df = DataFrame::new(vec![Series::from("v", vals)]).unwrap();
    let sorted = df.sort_by_asc("v").unwrap();
    let col = sorted.column("v").unwrap();
    let arr = col.as_primitive::<arrow::array::Int32Array>().unwrap();
    for i in 1..len {
        assert!(arr.value(i - 1) <= arr.value(i), "out of order at {i}");
    }
}

#[test]
fn test_sort_above_parallel_threshold_desc_with_nulls() {
    let len = 200_000usize;
    let vals: Vec<Option<f64>> = (0..len)
        .map(|i| match i % 5 {
            0 => None,
            1 => Some(f64::NAN),
            _ => Some((i % 50_000) as f64),
        })
        .collect();
    let df = DataFrame::new(vec![Series::from("v", vals)]).unwrap();
    let sorted = df.sort_by_desc("v").unwrap();
    let col = sorted.column("v").unwrap();
    let arr = col.as_primitive::<arrow::array::Float64Array>().unwrap();
    // Values descending, then the missing ones (null and NaN) last.
    let n_missing = 2 * len / 5;
    assert!(!arr.is_null(0));
    assert_eq!(arr.value(0), 49_999.0);
    for i in 0..len - n_missing {
        assert!(!arr.is_null(i) && !arr.value(i).is_nan(), "row {i}");
    }
    for i in len - n_missing..len {
        assert!(arr.is_null(i) || arr.value(i).is_nan(), "row {i}");
    }
    for i in 1..len - n_missing {
        assert!(
            arr.value(i - 1) >= arr.value(i),
            "out of order at {i}: {} >= {}",
            arr.value(i - 1),
            arr.value(i)
        );
    }
}

#[test]
fn test_sort_string_keys_above_parallel_threshold() {
    let len = 200_000usize;
    let keys: Vec<String> = (0..len)
        .map(|i| format!("k{:06}", (len - i - 1) % 50_000))
        .collect();
    let df = DataFrame::new(vec![Series::from("s", keys)]).unwrap();
    let sorted = df.sort_by_asc("s").unwrap();
    let col = sorted.column("s").unwrap();
    let arr = col.as_primitive::<arrow::array::StringArray>().unwrap();
    for i in 1..len {
        assert!(arr.value(i - 1) <= arr.value(i), "out of order at {i}");
    }
}

#[test]
fn test_sort_preserves_row_integrity() {
    let s1 = Series::from("age", vec![30, 25, 35, 25, 40]);
    let s2 = Series::from("name", vec!["Alice", "Bob", "Charlie", "David", "Eve"]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let sorted = df.sort_by_asc("age").unwrap();

    // Verify that names follow their corresponding ages
    let ages_col = sorted.column("age").unwrap();
    let names_col = sorted.column("name").unwrap();

    // Check names are with their correct ages after sort
    assert_eq!(ages_col.value_to_string(0), "25");
    assert_eq!(ages_col.value_to_string(1), "25");

    // Names should be Bob and David in some order (both age 25)
    let name_0 = names_col.value_to_string(0);
    let name_1 = names_col.value_to_string(1);
    assert!((name_0 == "Bob" && name_1 == "David") || (name_0 == "David" && name_1 == "Bob"));
}

#[test]
fn test_sort_uniform_values() {
    let s1 = Series::from("val", vec![5, 5, 5, 5, 5]);
    let s2 = Series::from("idx", vec![0, 1, 2, 3, 4]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let sorted = df.sort_by_asc("val").unwrap();
    assert_eq!(sorted.shape(), (5, 2));

    // All values should still be 5
    let vals = sorted.column("val").unwrap();
    for i in 0..5 {
        assert_eq!(vals.value_to_string(i), "5");
    }
}

#[test]
fn test_sort_descending_strings() {
    let s1 = Series::from("names", vec!["Charlie", "Alice", "Bob", "David"]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let sorted = df.sort_by_desc("names").unwrap();
    let names = sorted.column("names").unwrap();

    // Should be in reverse alphabetical order
    let v0 = names.value_to_string(0);
    let v1 = names.value_to_string(1);
    let v2 = names.value_to_string(2);
    let v3 = names.value_to_string(3);

    assert!(v0 >= v1);
    assert!(v1 >= v2);
    assert!(v2 >= v3);
}

#[test]
fn test_sort_by_int64() {
    let s = Series::from("x", vec![3i64, 1, 2]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "3");
}

#[test]
fn test_sort_by_float32() {
    let s = Series::from("x", vec![3.0f32, 1.0, 2.0]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "3");
}

#[test]
fn test_sort_large_ascending_int32() {
    let mut vals: Vec<i32> = (0..20).rev().collect();
    let s = Series::from("x", vals.clone());
    let labels: Vec<String> = (0..20).map(|i| format!("n{}", i)).collect();
    let l = Series::from("label", labels);
    let df = DataFrame::new(vec![s, l]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    vals.sort();
    for (i, &expected) in vals.iter().enumerate() {
        let val: i32 = sorted.row(i).unwrap()[0].parse().unwrap();
        assert_eq!(val, expected, "mismatch at position {}", i);
    }
}

#[test]
fn test_sort_large_descending_string() {
    let vals: Vec<&str> = vec![
        "pear",
        "apple",
        "banana",
        "kiwi",
        "orange",
        "grape",
        "mango",
        "lemon",
        "cherry",
        "apricot",
        "plum",
        "fig",
        "date",
        "elderberry",
        "coconut",
        "lime",
        "papaya",
        "tangerine",
        "pomegranate",
        "strawberry",
    ];
    let s = Series::from("fruits", vals);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("fruits").unwrap();
    for i in 1..sorted.shape().0 {
        let prev = sorted.row(i - 1).unwrap()[0].clone();
        let curr = sorted.row(i).unwrap()[0].clone();
        assert!(
            prev >= curr,
            "desc sort fail at {}: '{}' < '{}'",
            i,
            prev,
            curr
        );
    }
}

#[test]
fn test_sort_float32_with_nan() {
    let s = Series::from("x", vec![1.0f32, f32::NAN, 2.0f32, f32::NAN, 0.5f32]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.shape(), (5, 1));
}

#[test]
fn test_sort_float64_with_nan() {
    let s = Series::from("x", vec![1.0f64, f64::NAN, 2.0f64, f64::NAN, 0.5f64]);
    let df = DataFrame::new(vec![s]).unwrap();

    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.shape(), (5, 1));
    // NaN is a missing value and sorts last in both directions.
    assert_eq!(sorted.row(0).unwrap()[0], "0.5");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "2");
    assert_eq!(sorted.row(3).unwrap()[0], "NaN");
    assert_eq!(sorted.row(4).unwrap()[0], "NaN");

    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "0.5");
    assert_eq!(sorted.row(3).unwrap()[0], "NaN");
    assert_eq!(sorted.row(4).unwrap()[0], "NaN");
}

#[test]
fn test_sort_by_boolean_column() {
    let key = Series::from("key", vec![true, false, true]);
    let val = Series::from("val", vec![1i32, 2, 3]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let sorted = df.sort_by_asc("key").unwrap();
    assert_eq!(sorted.shape(), (3, 2));
}

#[test]
fn test_sort_int64_descending() {
    let s = Series::from("x", vec![1i64, 5, 3]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "5");
    assert_eq!(sorted.row(1).unwrap()[0], "3");
    assert_eq!(sorted.row(2).unwrap()[0], "1");
}

#[test]
fn test_sort_nulls_last_ascending_int() {
    let s = Series::from("x", vec![Some(2i32), None, Some(1)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_descending_int() {
    let s = Series::from("x", vec![Some(2i32), None, Some(1)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_ascending_float() {
    let s = Series::from("x", vec![Some(2.0f64), None, Some(1.0)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_descending_float() {
    let s = Series::from("x", vec![Some(2.0f64), None, Some(1.0)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_string() {
    let s = Series::from("x", vec![Some("b"), None, Some("a")]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "a");
    assert_eq!(sorted.row(1).unwrap()[0], "b");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "b");
    assert_eq!(sorted.row(1).unwrap()[0], "a");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_float32_descending() {
    let s = Series::from("x", vec![1.0f32, 3.0, 2.0]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "3");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "1");
}

#[test]
fn test_sort_empty_dataframe() {
    let s = Series::from("x", Vec::<i32>::new());
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.shape(), (0, 1));
}

#[test]
fn test_sort_timestamp_second() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![
            30i64, 10, 20,
        ])),
    );
    let df = DataFrame::new(vec![ts]).unwrap();

    let sorted = df.sort_by_asc("ts").unwrap();
    let arr = sorted
        .column("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampSecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![10, 20, 30]);

    let sorted = df.sort_by_desc("ts").unwrap();
    let arr = sorted
        .column("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampSecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![30, 20, 10]);
}

#[test]
fn test_sort_timestamp_microsecond() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampMicrosecondArray::from(vec![
            3_000_000i64,
            1_000_000,
            2_000_000,
        ])),
    );
    let df = DataFrame::new(vec![ts]).unwrap();
    let sorted = df.sort_by_asc("ts").unwrap();
    let arr = sorted
        .column("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampMicrosecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![1_000_000, 2_000_000, 3_000_000]);
}

#[test]
fn test_sort_timestamp_nanosecond() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampNanosecondArray::from(vec![
            30i64, 10, 20,
        ])),
    );
    let df = DataFrame::new(vec![ts]).unwrap();
    let sorted = df.sort_by_asc("ts").unwrap();
    let arr = sorted
        .column("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampNanosecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![10, 20, 30]);
}
