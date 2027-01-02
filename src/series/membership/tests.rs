use crate::test_util::values;
use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::Array;

#[test]
fn test_integers() {
    let s = Series::from("x", vec![1i32, 2, 3, 4]);
    let r = s.is_in(&Series::from("v", vec![4i32, 2])).unwrap();
    assert_eq!(values(&r), ["false", "true", "false", "true"]);
}

#[test]
fn test_strings() {
    let s = Series::from("mode", vec![Some("MAIL"), Some("SHIP"), Some("AIR"), None]);
    let r = s.is_in(&Series::from("v", vec!["MAIL", "SHIP"])).unwrap();
    assert_eq!(values(&r), ["true", "true", "false", "false"]);
}

#[test]
fn test_result_is_a_named_mask_without_nulls() {
    let s = Series::from("x", vec![Some(1i64), None, Some(3)]);
    let r = s.is_in(&Series::from("v", vec![3i64])).unwrap();
    assert_eq!(r.name(), "x");
    assert_eq!(r.dtype(), &arrow::datatypes::DataType::Boolean);
    assert_eq!(r.len(), 3);
    assert_eq!(r.data().null_count(), 0);
}

#[test]
fn test_null_matches_only_a_null_value() {
    let s = Series::from("x", vec![Some(1i32), None]);
    let without = s.is_in(&Series::from("v", vec![1i32])).unwrap();
    assert_eq!(values(&without), ["true", "false"]);
    let with = s.is_in(&Series::from("v", vec![None::<i32>])).unwrap();
    assert_eq!(values(&with), ["false", "true"]);
}

#[test]
fn test_nan_matches_nan() {
    let s = Series::from("x", vec![1.0f64, f64::NAN, -0.0]);
    let r = s.is_in(&Series::from("v", vec![f64::NAN, 0.0])).unwrap();
    assert_eq!(values(&r), ["false", "true", "true"]);
}

#[test]
fn test_numbers_of_different_types_compare_exactly() {
    let big = 1i64 << 53;
    let s = Series::from("x", vec![2i64, 3, big + 1]);
    let floats = Series::from("v", vec![2.0f64, 2.5, big as f64]);
    assert_eq!(
        values(&s.is_in(&floats).unwrap()),
        ["true", "false", "false"]
    );
    let small = Series::from("v", vec![3i8]);
    assert_eq!(
        values(&s.is_in(&small).unwrap()),
        ["false", "true", "false"]
    );
}

#[test]
fn test_dates() {
    let s = Series::from_date32("d", vec![19701, 19702, 19703]);
    let r = s
        .is_in(&Series::from_date32("v", vec![19703, 19701]))
        .unwrap();
    assert_eq!(values(&r), ["true", "false", "true"]);
}

#[test]
fn test_empty_values_match_nothing() {
    let s = Series::from("x", vec![1i32, 2]);
    let r = s.is_in(&Series::from("v", Vec::<i32>::new())).unwrap();
    assert_eq!(values(&r), ["false", "false"]);
}

#[test]
fn test_incompatible_domains_are_rejected() {
    let ints = Series::from("x", vec![1i32]);
    let strs = Series::from("v", vec!["1"]);
    assert!(matches!(
        ints.is_in(&strs),
        Err(RusticFramesError::TypeMismatch(_))
    ));
    assert!(matches!(
        strs.is_in(&ints),
        Err(RusticFramesError::TypeMismatch(_))
    ));
    let days = Series::from_date32("d", vec![1]);
    let millis = Series::from_timestamp_ms("t", vec![1]);
    assert!(matches!(
        days.is_in(&millis),
        Err(RusticFramesError::TypeMismatch(_))
    ));
}

// TPC-H Q12 style: one filter for `l_shipmode IN ('MAIL', 'SHIP')`.
#[test]
fn test_filters_a_dataframe() {
    let df = DataFrame::new(vec![
        Series::from("mode", vec!["MAIL", "AIR", "SHIP", "RAIL", "MAIL"]),
        Series::from("qty", vec![1i32, 2, 3, 4, 5]),
    ])
    .unwrap();
    let mask = df
        .column("mode")
        .unwrap()
        .is_in(&Series::from("v", vec!["MAIL", "SHIP"]))
        .unwrap();
    let kept = df.filter_by_mask(&mask).unwrap();
    assert_eq!(values(kept.column("qty").unwrap()), ["1", "3", "5"]);
}

// A mask computed row by row from `wanted`, for long and sliced inputs.
fn reference(own: &[Option<String>], wanted: &[Option<&str>]) -> Vec<String> {
    own.iter()
        .map(|v| wanted.contains(&v.as_deref()).to_string())
        .collect()
}

fn string_series(name: &str, values: &[Option<String>]) -> Series {
    Series::new(
        name,
        std::sync::Arc::new(arrow::array::StringArray::from(values.to_vec())),
    )
}

// Short lists, a list longer than eight values with duplicates, the
// empty string and nulls; 70 001 rows (not a multiple of 64, and long
// enough for parallel code), and the same column sliced.
#[test]
fn test_long_and_sliced_string_columns() {
    let n = 70_001usize;
    let own: Vec<Option<String>> = (0..n)
        .map(|i| match i % 37 {
            0 => None,
            1 => Some(String::new()),
            k => Some(format!("v{}", (i * 7 + k) % 23)),
        })
        .collect();
    let lists: [&[Option<&str>]; 5] = [
        &[Some("v1"), Some("v2")],
        &[Some("v3"), None],
        &[Some(""), Some("v22")],
        &[
            Some("v0"),
            Some("v4"),
            Some("v5"),
            Some("v7"),
            Some("v9"),
            Some("v11"),
            Some("v13"),
            Some("v15"),
            Some("v17"),
            Some("v4"),
            Some("nope"),
        ],
        &[
            Some("a"),
            Some("b"),
            Some("c"),
            Some("d"),
            Some("e"),
            Some("f"),
            Some("g"),
            Some("h"),
            Some("v8"),
            None,
        ],
    ];
    let col = string_series("s", &own);
    for wanted in lists {
        let w = string_series(
            "w",
            &wanted
                .iter()
                .map(|v| v.map(str::to_string))
                .collect::<Vec<_>>(),
        );
        let got = col.is_in(&w).unwrap();
        assert_eq!(got.data().null_count(), 0);
        assert_eq!(values(&got), reference(&own, wanted), "{wanted:?}");
        // A slice of the column, starting mid-word.
        let (offset, len) = (5usize, 66_000usize);
        let sliced = Series::new("s", col.data().slice(offset, len));
        assert_eq!(
            values(&sliced.is_in(&w).unwrap()),
            reference(&own[offset..offset + len], wanted),
            "sliced {wanted:?}"
        );
    }
}

#[test]
fn test_long_and_sliced_numeric_columns() {
    let n = 70_001usize;
    let own: Vec<Option<i64>> = (0..n)
        .map(|i| (i % 29 != 0).then_some((i as i64 * 13) % 101 - 50))
        .collect();
    let col = Series::from("x", own.clone());
    let wanted = Series::from("v", vec![Some(-50i64), Some(0), Some(7), None]);
    let want = |rows: &[Option<i64>]| -> Vec<String> {
        rows.iter()
            .map(|v| matches!(v, None | Some(-50) | Some(0) | Some(7)).to_string())
            .collect()
    };
    assert_eq!(values(&col.is_in(&wanted).unwrap()), want(&own));
    let sliced = Series::new("x", col.data().slice(3, 65_600));
    assert_eq!(
        values(&sliced.is_in(&wanted).unwrap()),
        want(&own[3..3 + 65_600])
    );
}

// A nullable column of the primitive type `T`.
fn ints<T: arrow::datatypes::ArrowPrimitiveType>(values: &[Option<i128>]) -> Series
where
    T::Native: TryFrom<i128, Error: std::fmt::Debug>,
{
    let arr: arrow::array::PrimitiveArray<T> = values
        .iter()
        .map(|v| v.map(|v| T::Native::try_from(v).unwrap()))
        .collect();
    Series::new("x", std::sync::Arc::new(arr))
}

// `own.is_in(wanted)` against a comparison of every pair of values.
fn check_ints<A, B>(own: &[Option<i128>], wanted: &[Option<i128>])
where
    A: arrow::datatypes::ArrowPrimitiveType,
    B: arrow::datatypes::ArrowPrimitiveType,
    A::Native: TryFrom<i128, Error: std::fmt::Debug>,
    B::Native: TryFrom<i128, Error: std::fmt::Debug>,
{
    let got = ints::<A>(own).is_in(&ints::<B>(wanted)).unwrap();
    let want: Vec<String> = own.iter().map(|v| wanted.contains(v).to_string()).collect();
    assert_eq!(got.data().null_count(), 0);
    assert_eq!(
        values(&got),
        want,
        "{} in {}: {own:?} in {wanted:?}",
        A::DATA_TYPE,
        B::DATA_TYPE
    );
}

// Every pair of integer types, over values that fit all of them: looked up
// values below, in and above the range of the wanted ones, close together
// and far apart, with and without nulls.
#[test]
fn test_every_pair_of_integer_types() {
    use arrow::datatypes::*;
    let own: Vec<Option<i128>> = (0..=127).map(Some).chain([None, Some(3)]).collect();
    let lists: [&[Option<i128>]; 7] = [
        &[Some(5), Some(6), Some(8), Some(5)],
        &[Some(1), Some(64), Some(65), Some(127), None],
        &[Some(0), Some(63)],
        &[Some(0), Some(64)],
        &[Some(70)],
        &[None, None],
        &[],
    ];
    macro_rules! pairs {
        ($($a:ident)*) => { $( pairs!(@ $a: Int8Type Int16Type Int32Type Int64Type UInt8Type UInt16Type UInt32Type UInt64Type); )* };
        (@ $a:ident: $($b:ident)*) => { $( for wanted in lists { check_ints::<$a, $b>(&own, wanted); } )* };
    }
    pairs!(Int8Type Int16Type Int32Type Int64Type UInt8Type UInt16Type UInt32Type UInt64Type);
}

// Wanted values too far apart for a bitmap of their range (the range is far
// above 64 bits per value): the lookup takes the general path and must
// agree with a comparison of every pair. The lists above stay in the bitmap.
#[test]
fn test_integers_too_far_apart_for_the_bitmap() {
    use arrow::datatypes::{Int32Type, Int64Type, UInt32Type, UInt64Type};
    let own: Vec<Option<i128>> = (0..200)
        .map(Some)
        .chain([None, Some(1_000_000), Some(2_000_000_000)])
        .collect();
    let lists: [&[Option<i128>]; 4] = [
        &[Some(5), Some(1_000_000)],
        &[Some(0), Some(2_000_000_000)],
        &[Some(199), None, Some(1_999_999_999)],
        &[Some(7), Some(1_000_001)],
    ];
    macro_rules! pairs {
        ($($a:ident)*) => { $( pairs!(@ $a: Int32Type Int64Type UInt32Type UInt64Type); )* };
        (@ $a:ident: $($b:ident)*) => { $( for wanted in lists { check_ints::<$a, $b>(&own, wanted); } )* };
    }
    pairs!(Int32Type Int64Type UInt32Type UInt64Type);
}

// The ends of the 64-bit types: values never wrap into the wanted range,
// and a signed value never matches an unsigned one of the same bits.
#[test]
fn test_integers_at_the_ends_of_their_types() {
    use arrow::datatypes::{Int64Type, UInt64Type};
    let (min, max, umax) = (
        i128::from(i64::MIN),
        i128::from(i64::MAX),
        i128::from(u64::MAX),
    );
    let signed: Vec<Option<i128>> = [min, min + 1, min + 64, -2, -1, 0, 1, max - 64, max - 1, max]
        .map(Some)
        .to_vec();
    let unsigned: Vec<Option<i128>> = [0, 1, max - 1, max, max + 1, max + 2, umax - 1, umax]
        .map(Some)
        .to_vec();
    let signed_lists = [
        vec![Some(min), Some(min + 64)],
        vec![Some(max), Some(max - 1)],
        vec![Some(-1), Some(1)],
        vec![Some(min), Some(max)],
        vec![Some(-1), None],
    ];
    let unsigned_lists = [
        vec![Some(umax), Some(umax - 1)],
        vec![Some(max + 1), Some(max)],
        vec![Some(0), Some(umax)],
        vec![Some(0), Some(1), None],
    ];
    for wanted in &signed_lists {
        check_ints::<Int64Type, Int64Type>(&signed, wanted);
        check_ints::<UInt64Type, Int64Type>(&unsigned, wanted);
    }
    for wanted in &unsigned_lists {
        check_ints::<UInt64Type, UInt64Type>(&unsigned, wanted);
        check_ints::<Int64Type, UInt64Type>(&signed, wanted);
    }
}

// Floats looked up among integers match only an equal whole value.
#[test]
fn test_floats_among_integers() {
    let s = Series::from(
        "x",
        vec![
            Some(1.0f64),
            Some(1.5),
            Some(-0.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(1e300),
            None,
        ],
    );
    let r = s.is_in(&Series::from("v", vec![0i64, 1, 2])).unwrap();
    assert_eq!(
        values(&r),
        ["true", "false", "true", "false", "false", "false", "false"]
    );
    let r = s.is_in(&Series::from("v", vec![Some(2i64), None])).unwrap();
    assert_eq!(
        values(&r),
        ["false", "false", "false", "false", "false", "false", "true"]
    );
}

// Timestamps of one unit compare as instants, whatever their time zones.
#[test]
fn test_timestamps_with_and_without_time_zone() {
    use arrow::array::TimestampMillisecondArray;
    let stamps = vec![Some(-5i64), Some(0), None, Some(1_700_000_000_000)];
    let utc = TimestampMillisecondArray::from(stamps.clone()).with_timezone("UTC");
    let own = Series::new("t", std::sync::Arc::new(utc));
    let wanted = TimestampMillisecondArray::from(vec![Some(1_700_000_000_000i64), Some(-5)]);
    let wanted = Series::new("v", std::sync::Arc::new(wanted));
    assert_eq!(
        values(&own.is_in(&wanted).unwrap()),
        ["true", "false", "false", "true"]
    );
}

// Long columns against long lists of integers (70 001 rows, both sides
// sliced from the middle of a word): a dense list, a sparse one, and one
// with a single far value.
#[test]
fn test_long_and_sliced_integer_lists() {
    use std::collections::HashSet;
    let n = 70_001i64;
    let own: Vec<Option<i64>> = (0..n)
        .map(|i| (i % 31 != 0).then_some((i * 7_919) % 90_000 - 10_000))
        .collect();
    let mix = |i: i64| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as i64;
    let lists: [Vec<Option<i64>>; 4] = [
        (0..n).map(|i| Some(i * 3 % 65_000)).collect(),
        (0..n)
            .map(|i| (i % 17 != 0).then_some(i * 3 % 65_000))
            .collect(),
        (0..n)
            .map(|i| Some(if i % 2 == 0 { mix(i) } else { i }))
            .collect(),
        (0..n)
            .map(|i| Some(if i == 40_000 { i64::MAX } else { i / 2 }))
            .collect(),
    ];
    let col = Series::from("x", own.clone());
    for (l, list) in lists.iter().enumerate() {
        let (offset, len) = (5usize, 69_000usize);
        let wanted = Series::from("v", list.clone());
        let set: HashSet<Option<i64>> = list.iter().copied().collect();
        let part: HashSet<Option<i64>> = list[offset..offset + len].iter().copied().collect();
        let want = |rows: &[Option<i64>], set: &HashSet<Option<i64>>| -> Vec<String> {
            rows.iter().map(|v| set.contains(v).to_string()).collect()
        };
        assert_eq!(
            values(&col.is_in(&wanted).unwrap()),
            want(&own, &set),
            "{l}"
        );
        let own_part = Series::new("x", col.data().slice(offset, len));
        let list_part = Series::new("v", wanted.data().slice(offset, len));
        assert_eq!(
            values(&own_part.is_in(&list_part).unwrap()),
            want(&own[offset..offset + len], &part),
            "sliced {l}"
        );
    }
}
