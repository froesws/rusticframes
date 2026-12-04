//! Comparison operations on `Series`.
//!
//! Generates element-wise boolean `Series` by comparing against a scalar value.
//! Results can be used directly as filter masks with [`crate::DataFrame::filter_by_mask`].
//!
//! Float comparisons follow IEEE and pandas: `-0.0 == 0.0`, and every comparison
//! with NaN is `false` except `!=`, which is `true` (so `NaN == NaN` is `false`).
//! Nulls stay null.

use crate::error::RusticFramesError;
use crate::series::Series;
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Datum, Scalar, make_array};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::{DataType, Float32Type, Float64Type};
use arrow::error::ArrowError;
use std::sync::Arc;

type Kernel = fn(&dyn Datum, &dyn Datum) -> Result<BooleanArray, ArrowError>;

/// Compares `lhs` with `rhs` using an Arrow kernel, then fixes up float
/// columns so that the result follows IEEE and pandas, not Arrow's total order:
/// `-0.0` and `0.0` are equal, and every comparison involving NaN is false
/// except `!=` (`not_equal` is `true` for the `!=` kernel). Nulls stay null.
pub(crate) fn compare(
    lhs: &Series,
    rhs: &dyn Datum,
    kernel: Kernel,
    not_equal: bool,
) -> Result<BooleanArray, RusticFramesError> {
    let (right, is_scalar) = rhs.get();
    let is_float = |t: &DataType| matches!(t, DataType::Float32 | DataType::Float64);
    if !is_float(lhs.dtype()) && !is_float(right.data_type()) {
        let left: &dyn Array = lhs.data().as_ref();
        return Ok(kernel(&left, rhs)?);
    }
    let left = without_signed_zero_array(lhs.data());
    let right = without_signed_zero_array(&make_array(right.to_data()));
    let mask = if is_scalar {
        kernel(&left, &Scalar::new(right.clone()))?
    } else {
        kernel(&left, &right)?
    };
    let right_nan = if is_scalar {
        // A NaN scalar makes every row a NaN comparison.
        nan_mask(&right).map(|_| BooleanArray::from(vec![true; left.len()]))
    } else {
        nan_mask(&right)
    };
    let nan = match (nan_mask(&left), right_nan) {
        (Some(a), Some(b)) => Some(arrow::compute::or(&a, &b)?),
        (a, b) => a.or(b),
    };
    Ok(nan.map_or(mask.clone(), |nan| apply_nan(not_equal, mask, &nan)))
}

// Arrow orders -0.0 below +0.0; IEEE (and pandas) treat them as equal.
// Adding +0.0 maps -0.0 to +0.0 and leaves every other value, NaN
// included, unchanged: a cheap pass the compiler vectorizes. Arrays of
// other types are returned as they are.
fn without_signed_zero_array(array: &ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::Float32 => Arc::new(arrow::compute::unary::<_, _, Float32Type>(
            array.as_primitive::<Float32Type>(),
            |v| v + 0.0,
        )),
        DataType::Float64 => Arc::new(arrow::compute::unary::<_, _, Float64Type>(
            array.as_primitive::<Float64Type>(),
            |v| v + 0.0,
        )),
        _ => Arc::clone(array),
    }
}

// Which elements of a float array are NaN (null elements are not), or
// `None` for other types and for float arrays without any NaN.
fn nan_mask(array: &ArrayRef) -> Option<BooleanArray> {
    match array.data_type() {
        DataType::Float32 => {
            let a = array.as_primitive::<Float32Type>();
            nan_flags(a.values(), a.nulls(), f32::is_nan)
        }
        DataType::Float64 => {
            let a = array.as_primitive::<Float64Type>();
            nan_flags(a.values(), a.nulls(), f64::is_nan)
        }
        _ => None,
    }
}

// The NaN mask of `values`. A plain scan for any NaN comes first (it
// vectorizes, and most arrays have none); the bitmap is only built when one
// is found, and is dropped again if every NaN sits under a null.
fn nan_flags<N: Copy>(
    values: &[N],
    nulls: Option<&NullBuffer>,
    is_nan: fn(N) -> bool,
) -> Option<BooleanArray> {
    if !values.iter().any(|&v| is_nan(v)) {
        return None;
    }
    let flags = BooleanBuffer::collect_bool(values.len(), |i| {
        is_nan(values[i]) && nulls.is_none_or(|n| n.is_valid(i))
    });
    (flags.count_set_bits() > 0).then(|| BooleanArray::new(flags, None))
}

// Arrow orders NaN above every number; IEEE says every comparison with NaN
// is false, except `!=`. Rewrites the values where `nan` is set, keeping
// the nulls.
fn apply_nan(not_equal: bool, mask: BooleanArray, nan: &BooleanArray) -> BooleanArray {
    let keep = !nan.values();
    let mut values = mask.values() & &keep;
    if not_equal {
        values = &values | nan.values();
    }
    BooleanArray::new(values, mask.nulls().cloned())
}

impl Series {
    impl_comparison_op!(
        greater_than,
        arrow::compute::kernels::cmp::gt,
        false,
        "Returns `true` where values are **greater than** `value`.\n\n\
         Produces a boolean `Series` suitable as a filter mask.\n\n\
         # Examples\n\n\
         ```\n\
         use rusticframes::{Series, Numeric};\n\
         \n\
         let s = Series::from(\"x\", vec![1i32, 5, 10]);\n\
         let mask = s.greater_than(Numeric::int32(4)).unwrap();\n\
         assert_eq!(mask.len(), 3);\n\
         ```"
    );
    impl_comparison_op!(
        less_than,
        arrow::compute::kernels::cmp::lt,
        false,
        "Returns `true` where values are **less than** `value`.\n\n\
         # Examples\n\n\
         ```\n\
         use rusticframes::{Series, Numeric};\n\
         \n\
         let s = Series::from(\"x\", vec![1i32, 5, 10]);\n\
         let mask = s.less_than(Numeric::int32(6)).unwrap();\n\
         assert_eq!(mask.len(), 3);\n\
         ```"
    );
    impl_comparison_op!(
        equal,
        arrow::compute::kernels::cmp::eq,
        false,
        "Returns `true` where values are **equal to** `value`.\n\n\
         Textual values are accepted directly via [`crate::IntoDatum`].\n\n\
         # Examples\n\n\
         ```\n\
         use rusticframes::{Series, Numeric};\n\
         \n\
         let s = Series::from(\"x\", vec![5i32, 5, 3]);\n\
         let mask = s.equal(Numeric::int32(5)).unwrap();\n\
         assert_eq!(mask.len(), 3);\n\
         \n\
         let names = Series::from(\"name\", vec![\"alice\", \"bob\"]);\n\
         let hits = names.equal(\"bob\").unwrap();\n\
         assert_eq!(hits.len(), 2);\n\
         ```"
    );
    impl_comparison_op!(
        not_equal,
        arrow::compute::kernels::cmp::neq,
        true,
        "Returns `true` where values are **not equal to** `value`.\n\n\
         # Examples\n\n\
         ```\n\
         use rusticframes::{Series, Numeric};\n\
         \n\
         let s = Series::from(\"x\", vec![1i32, 2, 3]);\n\
         let mask = s.not_equal(Numeric::int32(2)).unwrap();\n\
         assert_eq!(mask.len(), 3);\n\
         ```"
    );
    impl_comparison_op!(
        greater_than_or_equal,
        arrow::compute::kernels::cmp::gt_eq,
        false,
        "Returns `true` where values are **greater than or equal to** `value`.\n\n\
         # Examples\n\n\
         ```\n\
         use rusticframes::{Series, Numeric};\n\
         \n\
         let s = Series::from(\"x\", vec![5i32, 10, 15]);\n\
         let mask = s.greater_than_or_equal(Numeric::int32(10)).unwrap();\n\
         assert_eq!(mask.len(), 3);\n\
         ```"
    );
    impl_comparison_op!(
        less_than_or_equal,
        arrow::compute::kernels::cmp::lt_eq,
        false,
        "Returns `true` where values are **less than or equal to** `value`.\n\n\
         # Examples\n\n\
         ```\n\
         use rusticframes::{Series, Numeric};\n\
         \n\
         let s = Series::from(\"x\", vec![5i32, 10, 15]);\n\
         let mask = s.less_than_or_equal(Numeric::int32(10)).unwrap();\n\
         assert_eq!(mask.len(), 3);\n\
         ```"
    );
}
