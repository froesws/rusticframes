//! Helpers shared by the crate's unit tests.

use crate::DataFrame;
use arrow::array::{Array, AsArray};
use arrow::datatypes::{DataType, Float32Type, Float64Type};

/// Asserts that two frames are the same bit for bit: same column names,
/// dtypes, date formats, lengths and null bitmaps, and the same valid
/// values, floats compared through `to_bits` (so NaN payloads and `-0.0`
/// count) and every other type with `==`.
#[track_caller]
pub(crate) fn assert_bit_identical(left: &DataFrame, right: &DataFrame) {
    assert_eq!(left.column_names(), right.column_names(), "column names");
    for (l, r) in left.columns().iter().zip(right.columns()) {
        let name = l.name();
        assert_eq!(l.dtype(), r.dtype(), "dtype of {name}");
        assert_eq!(l.date_format, r.date_format, "date format of {name}");
        assert_eq!(l.len(), r.len(), "length of {name}");
        let (la, ra) = (l.data(), r.data());
        for i in 0..l.len() {
            assert_eq!(la.is_valid(i), ra.is_valid(i), "validity of {name}[{i}]");
        }
        match l.dtype() {
            DataType::Float32 => {
                let (lv, rv) = (
                    la.as_primitive::<Float32Type>(),
                    ra.as_primitive::<Float32Type>(),
                );
                for i in (0..l.len()).filter(|&i| la.is_valid(i)) {
                    let (a, b) = (lv.value(i), rv.value(i));
                    assert_eq!(a.to_bits(), b.to_bits(), "{name}[{i}]: {a} vs {b}");
                }
            }
            DataType::Float64 => {
                let (lv, rv) = (
                    la.as_primitive::<Float64Type>(),
                    ra.as_primitive::<Float64Type>(),
                );
                for i in (0..l.len()).filter(|&i| la.is_valid(i)) {
                    let (a, b) = (lv.value(i), rv.value(i));
                    assert_eq!(a.to_bits(), b.to_bits(), "{name}[{i}]: {a} vs {b}");
                }
            }
            _ => assert_eq!(la, ra, "values of {name}"),
        }
    }
}
