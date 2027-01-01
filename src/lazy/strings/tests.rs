use super::*;
use crate::dataframe::groupby::merge;
use crate::test_util::assert_bit_identical;
use crate::{col, lit};
use arrow::array::{Int32Array, StringArray};

const ENCODED: Strings = Strings { encoded: true };

/// An encoded column of `values[keys[i]]`, null for `None`.
fn encoded(name: &str, values: &[&str], keys: &[Option<i32>]) -> Series {
    let values = Arc::new(StringArray::from(values.to_vec()));
    let keys = Int32Array::from(keys.to_vec());
    Series::new(name, Arc::new(DictionaryArray::new(keys, values)))
}

/// Twelve rows: `s` with a value twice in its dictionary, one that no row
/// has and nulls, `t` without nulls, and numbers.
fn frame() -> DataFrame {
    let s: Vec<Option<i32>> = (0..12)
        .map(|i| [Some(0), Some(2), None, Some(1), Some(4), Some(2)][i % 6])
        .collect();
    let t: Vec<Option<i32>> = (0..12).map(|i| Some(i / 5)).collect();
    DataFrame::new(vec![
        encoded("s", &["b", "a", "b", "unused", ""], &s),
        encoded("t", &["z", "y", "x"], &t),
        Series::from("n", (0..12i64).collect::<Vec<_>>()),
    ])
    .unwrap()
}

fn encoded_names(df: &DataFrame) -> Vec<&str> {
    (df.columns().iter())
        .filter(|s| ENCODED.is_encoded(s))
        .map(Series::name)
        .collect()
}

#[test]
fn test_filters_keep_columns_encoded_and_rows_like_plain_strings() {
    let df = frame();
    let plain = ENCODED.decode(df.clone()).unwrap();
    assert!(encoded_names(&plain).is_empty());
    for keep in [
        col("s").eq(lit("b")),
        col("s").neq(lit("b")),
        col("s").lt(lit("b")) | col("t").eq(lit("x")),
        col("s").is_null(),
        col("s").is_in(["a", ""]) & col("n").gt(lit(3)),
        (col("s").eq(lit("b")) & col("t").starts_with("z")).not(),
        col("s").neq(col("t")),
        col("s").eq(lit("nowhere")),
    ] {
        let (kept, mask) = ENCODED.filter(&keep, &df).unwrap();
        assert_eq!(encoded_names(&kept), ["s", "t"], "{keep}");
        let want = keep.evaluate(&plain).unwrap();
        assert_eq!(mask.data().as_boolean(), want.data().as_boolean(), "{keep}");
        assert_bit_identical(
            &ENCODED.decode(kept).unwrap(),
            &plain.filter(keep.clone()).unwrap(),
        );
    }
    // Not a boolean: an error, as without encoding.
    assert!(ENCODED.filter(&col("s"), &df).is_err());
}

#[test]
fn test_steps_decode_only_the_columns_they_compute_on() {
    let select = |exprs: &[Expr]| {
        let plan = frame().lazy().select(exprs.to_vec()).plan;
        ENCODED.step(&plan, frame()).unwrap()
    };
    let kept = select(&[col("s").alias("u"), col("t")]);
    assert_eq!(encoded_names(&kept), ["u", "t"]);
    let read = select(&[col("s"), col("s").eq(lit("b")).alias("hit"), col("t")]);
    assert_eq!(encoded_names(&read), ["t"]);
}

#[test]
fn test_partials_of_encoded_keys_are_those_of_plain_strings() {
    let df = frame();
    let plain = ENCODED.decode(df.clone()).unwrap();
    let keys: [&[&str]; 4] = [&["s"], &["t"], &["t", "s"], &["n", "s"]];
    let aggs = [
        [AggExpr::size(), AggExpr::sum("n")],
        [AggExpr::count("s"), AggExpr::max("n")],
    ];
    for keys in keys {
        for aggs in &aggs {
            for options in [GroupByOptions::new().dropna(false), GroupByOptions::new()] {
                let of = |df: &DataFrame, strings: Strings| {
                    let part = strings
                        .partial(df.clone(), keys, options, aggs, 12)
                        .unwrap();
                    merge(&[part.clone(), part], keys, options, aggs).unwrap()
                };
                assert_bit_identical(&of(&df, ENCODED), &of(&plain, Strings::PLAIN));
            }
        }
    }
}

#[test]
fn test_decoding_too_much_text_is_an_error() {
    // 1 MiB for each of 3,000 rows is past what `i32` offsets hold.
    let long = "x".repeat(1 << 20);
    let all = vec![Some(1); 3_000];
    let df = DataFrame::new(vec![encoded("s", &["", &long], &all)]).unwrap();
    assert!(ENCODED.decode(df).is_err());
    // As many rows, with few of the long ones.
    let few: Vec<Option<i32>> = (0..3_000).map(|i| Some(i32::from(i < 3))).collect();
    let df = DataFrame::new(vec![encoded("s", &["", &long], &few)]).unwrap();
    let plain = ENCODED.decode(df).unwrap();
    let text = plain.columns()[0].data().as_string::<i32>().clone();
    assert_eq!(text.value_data().len(), 3 << 20);
}

#[test]
fn test_plans_over_encoded_columns_of_their_own_are_not_encoded() {
    let own = frame().lazy();
    let plain = ENCODED.decode(frame()).unwrap().lazy();
    assert!(can_encode(&plain.filter(col("n").gt(lit(1))).plan));
    assert!(!can_encode(&own.filter(col("n").gt(lit(1))).plan));
    assert!(!can_encode(&plain.join_inner(&own, "n", "n").plan));
}
