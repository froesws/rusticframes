//! `sum` of a boolean column and `min` and `max` of boolean and string
//! columns, as in pandas 3.0.3 (`boolean` and `string` dtypes):
//!
//! | input                              | pandas                         | here                        |
//! |------------------------------------|--------------------------------|-----------------------------|
//! | `sum` of `[T, F, T, NA]`           | `2` (int64)                    | `Int64(2)`                  |
//! | `sum` of empty or all-NA booleans  | `0`                            | `Int64(0)`                  |
//! | `sum(skipna=False)` with an NA     | `<NA>`                         | `Int64(2)`, as for integers |
//! | `min` / `max` of `[T, F, T, NA]`   | `False` / `True`               | `Boolean(false)` / `Boolean(true)` |
//! | `min` / `max` of no value          | `<NA>`                         | `Null`                      |
//! | `min` / `max` of strings           | code point order, `""` a value | `Utf8`, same                |
//! | `min` / `max` of no string         | `<NA>`                         | `Null`                      |
//! | `mean` of booleans                 | `0.666...`                     | still an error (out of scope) |
//! | `sum` of strings                   | concatenation                  | still an error (out of scope) |
//!
//! Nulls are skipped. `AggOptions::skipna(false)` changes nothing for
//! these dtypes, as for integer columns (they have no NaN, and nulls are
//! skipped either way); `all_missing_null` neither (no value is already
//! null). UTF-8 byte order is code point order, so `U+FFFF` sorts before
//! `U+1F600` here as in pandas (UTF-16 order would put it after).
//! Dictionary and run-end encoded columns, `LargeUtf8` and lists are not
//! aggregated, as before.

use crate::{AggOptions, RusticFramesError, ScalarValue, Series};
use arrow::array::{ArrayRef, ListArray};
use arrow::datatypes::{DataType, Int32Type};
use std::sync::Arc;

fn skip_false() -> AggOptions {
    AggOptions::new().skipna(false)
}

fn arrow_null() -> AggOptions {
    AggOptions::new().all_missing_null(true)
}

fn text(v: &str) -> ScalarValue {
    ScalarValue::Utf8(v.into())
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_sum_of_booleans_counts_the_true_values() {
    let s = Series::from("b", vec![Some(true), Some(false), Some(true), None]);
    assert_eq!(s.sum().unwrap(), ScalarValue::Int64(2));
    assert_eq!(s.sum_with(skip_false()).unwrap(), ScalarValue::Int64(2));
    assert_eq!(s.sum_with(arrow_null()).unwrap(), ScalarValue::Int64(2));
    assert_eq!(
        Series::from("b", vec![true; 5]).sum().unwrap(),
        ScalarValue::Int64(5)
    );
    assert_eq!(
        Series::from("b", vec![false, false]).sum().unwrap(),
        ScalarValue::Int64(0)
    );
    // A column above the parallel threshold, and a sliced one.
    let long = Series::from("b", (0..100_000).map(|i| i % 3 == 0).collect::<Vec<_>>());
    assert_eq!(long.sum().unwrap(), ScalarValue::Int64(33_334));
    assert_eq!(s.slice(1, 3).unwrap().sum().unwrap(), ScalarValue::Int64(1));
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_sum_of_no_boolean_is_zero() {
    for s in [
        Series::from("b", Vec::<bool>::new()),
        Series::from("b", vec![None::<bool>, None]),
    ] {
        assert_eq!(s.sum().unwrap(), ScalarValue::Int64(0));
        assert_eq!(s.sum_with(skip_false()).unwrap(), ScalarValue::Int64(0));
    }
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_min_max_of_booleans_put_false_before_true() {
    let s = Series::from("b", vec![Some(true), Some(false), Some(true), None]);
    for options in [AggOptions::new(), skip_false(), arrow_null()] {
        assert_eq!(s.min_with(options).unwrap(), ScalarValue::Boolean(false));
        assert_eq!(s.max_with(options).unwrap(), ScalarValue::Boolean(true));
    }
    assert_eq!(s.min().unwrap(), ScalarValue::Boolean(false));
    assert_eq!(s.max().unwrap(), ScalarValue::Boolean(true));
    let trues = Series::from("b", vec![Some(true), None, Some(true)]);
    assert_eq!(trues.min().unwrap(), ScalarValue::Boolean(true));
    assert_eq!(trues.max().unwrap(), ScalarValue::Boolean(true));
    let falses = Series::from("b", vec![false, false]);
    assert_eq!(falses.min().unwrap(), ScalarValue::Boolean(false));
    assert_eq!(falses.max().unwrap(), ScalarValue::Boolean(false));
    let one = Series::from("b", vec![None, Some(false), None]);
    assert_eq!(one.max().unwrap(), ScalarValue::Boolean(false));
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_min_max_of_no_boolean_is_null() {
    for s in [
        Series::from("b", Vec::<bool>::new()),
        Series::from("b", vec![None::<bool>, None, None]),
    ] {
        for options in [AggOptions::new(), skip_false(), arrow_null()] {
            assert_eq!(s.min_with(options).unwrap(), ScalarValue::Null);
            assert_eq!(s.max_with(options).unwrap(), ScalarValue::Null);
        }
    }
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_min_max_of_strings_follow_code_point_order() {
    let s = Series::from(
        "s",
        vec![
            Some("b"),
            Some("a"),
            None,
            Some("é"),
            Some("z"),
            Some("\u{1F600}"),
            Some("\u{ffff}"),
            Some("Z"),
        ],
    );
    for options in [AggOptions::new(), skip_false(), arrow_null()] {
        // Upper case before lower case; U+FFFF before U+1F600.
        assert_eq!(s.min_with(options).unwrap(), text("Z"));
        assert_eq!(s.max_with(options).unwrap(), text("\u{1F600}"));
    }
    assert_eq!(s.min().unwrap(), text("Z"));
    let words = Series::from("s", vec!["aa", "a", "ab", "b", "B"]);
    assert_eq!(words.min().unwrap(), text("B"));
    assert_eq!(words.max().unwrap(), text("b"));
    // A prefix sorts before the longer string.
    let prefixes = Series::from("s", vec!["abc", "ab", "abcd"]);
    assert_eq!(prefixes.min().unwrap(), text("ab"));
    assert_eq!(prefixes.max().unwrap(), text("abcd"));
    let accents = Series::from("s", vec!["z", "é", "e"]);
    assert_eq!(accents.min().unwrap(), text("e"));
    assert_eq!(accents.max().unwrap(), text("é"));
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_min_of_strings_sees_the_empty_string() {
    let s = Series::from("s", vec![Some("b"), Some(""), None, Some("a")]);
    assert_eq!(s.min().unwrap(), text(""));
    assert_eq!(s.max().unwrap(), text("b"));
    let empties = Series::from("s", vec!["", ""]);
    assert_eq!(empties.min().unwrap(), text(""));
    assert_eq!(empties.max().unwrap(), text(""));
    // The empty string is a value, not a missing one: it is not null.
    assert!(!empties.min().unwrap().is_null());
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_min_max_of_no_string_is_null() {
    for s in [
        Series::from("s", Vec::<&str>::new()),
        Series::from("s", vec![None::<&str>, None]),
    ] {
        for options in [AggOptions::new(), skip_false(), arrow_null()] {
            assert_eq!(s.min_with(options).unwrap(), ScalarValue::Null);
            assert_eq!(s.max_with(options).unwrap(), ScalarValue::Null);
        }
    }
}

#[test]
#[ignore = "M5: bool/string aggregations not implemented yet"]
fn test_the_extremes_are_comparison_operands() {
    let s = Series::from("s", vec![Some("b"), None, Some("a"), Some("b")]);
    assert_eq!(
        s.equal(s.max().unwrap()).unwrap(),
        Series::from("s", vec![Some(true), None, Some(false), Some(true)])
    );
    let b = Series::from("b", vec![Some(true), Some(false), None]);
    assert_eq!(
        b.equal(b.min().unwrap()).unwrap(),
        Series::from("b", vec![Some(false), Some(true), None])
    );
    assert_eq!(s.min().unwrap().to_string(), "a");
    assert_eq!(b.max().unwrap().to_string(), "true");
    assert_eq!(s.max().unwrap().data_type(), Some(DataType::Utf8));
    assert_eq!(b.max().unwrap().data_type(), Some(DataType::Boolean));
}

fn not_supported(r: Result<ScalarValue, RusticFramesError>, what: &str) {
    match r {
        Err(RusticFramesError::OperationNotSupported(m)) => {
            assert!(m.starts_with(what), "{m}");
        }
        other => panic!("{what}: {other:?}"),
    }
}

// The dtypes that still have no `min` or `max`.
fn still_unsupported() -> Vec<Series> {
    let utf8: ArrayRef = Arc::new(arrow::array::StringArray::from(vec!["a", "b"]));
    let dictionary = arrow::compute::cast(
        &utf8,
        &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
    )
    .unwrap();
    let runs = arrow::compute::cast(
        &utf8,
        &DataType::RunEndEncoded(
            Arc::new(arrow::datatypes::Field::new(
                "run_ends",
                DataType::Int32,
                false,
            )),
            Arc::new(arrow::datatypes::Field::new("values", DataType::Utf8, true)),
        ),
    )
    .unwrap();
    let list: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![Some(1)]),
        Some(vec![Some(2), Some(3)]),
    ]));
    let large: ArrayRef = Arc::new(arrow::array::LargeStringArray::from(vec!["a", "b"]));
    vec![
        Series::new("dictionary", dictionary),
        Series::new("runs", runs),
        Series::new("list", list),
        Series::new("large", large),
    ]
}

#[test]
fn test_min_max_of_other_dtypes_stay_errors() {
    for s in still_unsupported() {
        not_supported(s.min(), "min() not supported");
        not_supported(s.max(), "max() not supported");
        not_supported(s.min_with(arrow_null()), "min() not supported");
    }
}

#[test]
fn test_sum_of_strings_and_other_dtypes_stays_an_error() {
    for s in [
        Series::from("s", vec!["a", "b"]),
        Series::from("s", vec![None::<&str>]),
    ]
    .into_iter()
    .chain(still_unsupported())
    {
        not_supported(s.sum(), "sum() not supported");
        not_supported(s.sum_with(skip_false()), "sum() not supported");
    }
}

#[test]
fn test_mean_of_booleans_and_strings_stays_an_error() {
    for s in [
        Series::from("b", vec![true, false]),
        Series::from("s", vec!["a", "b"]),
    ] {
        assert!(matches!(
            s.mean(),
            Err(RusticFramesError::OperationNotSupported(_))
        ));
        assert!(matches!(
            s.std(),
            Err(RusticFramesError::OperationNotSupported(_))
        ));
    }
}
