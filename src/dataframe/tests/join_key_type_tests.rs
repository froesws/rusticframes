//! The key column an outer join gives when its two sides have different
//! dtypes: the dtype it ends up with, or the exact error, for every ordered
//! pair of dtypes a key can have. The table below was taken from the join
//! as it is; it pins the behaviour for whatever computes the common type.

use crate::{DataFrame, Series};
use arrow::array::{
    ArrayRef, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, StringArray, TimestampMillisecondArray,
    TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType;
use std::sync::Arc;

// One key column of each dtype, under the short name the table below uses,
// holding the values 1 and 2 (`true` and `false` for booleans): the left
// frame has the first, the right frame both, so that the join has a
// matched row and a right-only one.
fn keys() -> Vec<(&'static str, ArrayRef)> {
    let zoned = |tz: &str| -> ArrayRef {
        Arc::new(TimestampMillisecondArray::from(vec![1, 2]).with_timezone(tz))
    };
    vec![
        ("bool", Arc::new(BooleanArray::from(vec![true, false]))),
        ("i8", Arc::new(Int8Array::from(vec![1, 2]))),
        ("i16", Arc::new(Int16Array::from(vec![1, 2]))),
        ("i32", Arc::new(Int32Array::from(vec![1, 2]))),
        ("i64", Arc::new(Int64Array::from(vec![1, 2]))),
        ("u8", Arc::new(UInt8Array::from(vec![1, 2]))),
        ("u16", Arc::new(UInt16Array::from(vec![1, 2]))),
        ("u32", Arc::new(UInt32Array::from(vec![1, 2]))),
        ("u64", Arc::new(UInt64Array::from(vec![1, 2]))),
        ("f32", Arc::new(Float32Array::from(vec![1.0, 2.0]))),
        ("f64", Arc::new(Float64Array::from(vec![1.0, 2.0]))),
        ("str", Arc::new(StringArray::from(vec!["1", "2"]))),
        ("d32", Arc::new(Date32Array::from(vec![1, 2]))),
        ("d64", Arc::new(Date64Array::from(vec![1, 2]))),
        ("ts_s", Arc::new(TimestampSecondArray::from(vec![1, 2]))),
        (
            "ts_ms",
            Arc::new(TimestampMillisecondArray::from(vec![1, 2])),
        ),
        ("ts_utc", zoned("UTC")),
        ("ts_off", zoned("+01:00")),
    ]
}

// `left JOIN right` on a key of each dtype: the dtype of the key column, or
// the error message.
fn outcome(left: &ArrayRef, right: &ArrayRef) -> Result<DataType, String> {
    let left_frame = DataFrame::new(vec![Series::new("k", left.slice(0, 1))]).unwrap();
    let right_frame = DataFrame::new(vec![
        Series::new("k", right.clone()),
        Series::from("v", vec![0i32, 1]),
    ])
    .unwrap();
    left_frame
        .join_outer(&right_frame, "k", "k")
        .map(|joined| joined.column("k").unwrap().dtype().clone())
        .map_err(|e| e.to_string())
}

// The key dtype of the outer join of each dtype (the row) with each dtype
// (the columns, in the order of the rows), as the short name of the dtype
// of that key; `-` where the join is an error. Widths only grow; an
// unsigned side meeting a signed one needs the next width up; any float
// gives `Float64` unless both sides are `Float32`; temporal keys of one
// unit keep the left side's time zone.
#[rustfmt::skip]
const TABLE: [(&str, &str); 18] = [
    ("bool  ", "bool - - - - - - - - - - - - - - - - -"),
    ("i8    ", "- i8 i16 i32 i64 i16 i32 i64 i64 f64 f64 - - - - - - -"),
    ("i16   ", "- i16 i16 i32 i64 i16 i32 i64 i64 f64 f64 - - - - - - -"),
    ("i32   ", "- i32 i32 i32 i64 i32 i32 i64 i64 f64 f64 - - - - - - -"),
    ("i64   ", "- i64 i64 i64 i64 i64 i64 i64 i64 f64 f64 - - - - - - -"),
    ("u8    ", "- i16 i16 i32 i64 u8 u16 u32 u64 f64 f64 - - - - - - -"),
    ("u16   ", "- i32 i32 i32 i64 u16 u16 u32 u64 f64 f64 - - - - - - -"),
    ("u32   ", "- i64 i64 i64 i64 u32 u32 u32 u64 f64 f64 - - - - - - -"),
    ("u64   ", "- i64 i64 i64 i64 u64 u64 u64 u64 f64 f64 - - - - - - -"),
    ("f32   ", "- f64 f64 f64 f64 f64 f64 f64 f64 f32 f64 - - - - - - -"),
    ("f64   ", "- f64 f64 f64 f64 f64 f64 f64 f64 f64 f64 - - - - - - -"),
    ("str   ", "- - - - - - - - - - - str - - - - - -"),
    ("d32   ", "- - - - - - - - - - - - d32 - - - - -"),
    ("d64   ", "- - - - - - - - - - - - - d64 - - - -"),
    ("ts_s  ", "- - - - - - - - - - - - - - ts_s - - -"),
    ("ts_ms ", "- - - - - - - - - - - - - - - ts_ms ts_ms ts_ms"),
    ("ts_utc", "- - - - - - - - - - - - - - - ts_utc ts_utc ts_utc"),
    ("ts_off", "- - - - - - - - - - - - - - - ts_off ts_off ts_off"),
];

#[test]
fn test_outer_join_key_type_of_every_pair_of_dtypes() {
    let keys = keys();
    assert_eq!(TABLE.len(), keys.len());
    for ((left_name, left), (row_name, row)) in keys.iter().zip(TABLE) {
        assert_eq!(*left_name, row_name.trim());
        let cells: Vec<&str> = row.split(' ').collect();
        assert_eq!(cells.len(), keys.len());
        for ((right_name, right), cell) in keys.iter().zip(cells) {
            let got = outcome(left, right);
            let want = if cell == "-" {
                // Every incompatible pair fails with the same message.
                Err(format!(
                    "type mismatch: incompatible join keys: left {:?} vs right {:?} (cast one side to a common type first)",
                    left.data_type(),
                    right.data_type()
                ))
            } else {
                let dtype = keys
                    .iter()
                    .find(|(name, _)| *name == cell)
                    .unwrap()
                    .1
                    .data_type();
                Ok(dtype.clone())
            };
            assert_eq!(got, want, "{left_name} x {right_name}");
        }
    }
}

#[test]
fn test_outer_join_key_that_does_not_fit_the_common_type_is_an_error() {
    // `UInt64` meets `Int64` in `Int64`: a value above its range fails the
    // cast instead of wrapping.
    let left = DataFrame::new(vec![Series::from("k", vec![-1i64])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![u64::MAX]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    let err = left.join_outer(&right, "k", "k").unwrap_err();
    assert_eq!(
        err.to_string(),
        "arrow error: Cast error: Can't cast value 18446744073709551615 to type Int64"
    );
    // The other way round, with the same result.
    let err = right.join_outer(&left, "k", "k").unwrap_err();
    assert_eq!(
        err.to_string(),
        "arrow error: Cast error: Can't cast value 18446744073709551615 to type Int64"
    );
}
