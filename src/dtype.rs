//! The primitive dtype families the crate supports, each listed once.
//!
//! - `signed`: `Int8`, `Int16`, `Int32`, `Int64`;
//! - `unsigned`: `UInt8`, `UInt16`, `UInt32`, `UInt64`;
//! - `float`: `Float32`, `Float64` (not `Float16`, which nothing supports);
//! - `temporal`: `Date32`, `Date64` and `Timestamp` of every unit, with or
//!   without a timezone;
//! - `int` is `signed | unsigned`, and `number` is `int | float`.
//!
//! [`with_primitive_type!`] turns a runtime `DataType` of one of these
//! families into a type parameter; the work stays in generic functions, so
//! only the `match` arms are generated.

use crate::error::RusticFramesError;
use arrow::datatypes::DataType;

/// `with_primitive_type!(dtype, families, |T| body, fallback)`: when `dtype`
/// (a `&DataType`) belongs to one of `families` (separated by `|`), runs
/// `body` with `T` the Arrow primitive type of `dtype` (e.g. `Int8Type`);
/// otherwise evaluates `fallback`. The families are tried in order.
///
/// ```ignore
/// let (sums, counts) = with_primitive_type!(
///     dtype,
///     number,
///     |T| group_sum_counts(groups, col.primitive::<T>()?, skipna),
///     return Err(unsupported("mean()", dtype))
/// );
/// ```
macro_rules! with_primitive_type {
    (@match $dtype:expr, |$T:ident| $body:expr, $fallback:expr, $($pat:pat => $ty:ident),+) => {
        match $dtype {
            $(
                $pat => {
                    type $T = ::arrow::datatypes::$ty;
                    $body
                }
            )+
            _ => $fallback,
        }
    };
    ($dtype:expr, $first:ident | $($rest:ident)|+, |$T:ident| $body:expr, $fallback:expr) => {{
        let dtype: &::arrow::datatypes::DataType = $dtype;
        $crate::dtype::with_primitive_type!(
            dtype,
            $first,
            |$T| $body,
            $crate::dtype::with_primitive_type!(dtype, $($rest)|+, |$T| $body, $fallback)
        )
    }};
    ($dtype:expr, int, |$T:ident| $body:expr, $fallback:expr) => {
        $crate::dtype::with_primitive_type!($dtype, signed | unsigned, |$T| $body, $fallback)
    };
    ($dtype:expr, number, |$T:ident| $body:expr, $fallback:expr) => {
        $crate::dtype::with_primitive_type!($dtype, int | float, |$T| $body, $fallback)
    };
    ($dtype:expr, signed, |$T:ident| $body:expr, $fallback:expr) => {
        $crate::dtype::with_primitive_type!(@match $dtype, |$T| $body, $fallback,
            ::arrow::datatypes::DataType::Int8 => Int8Type,
            ::arrow::datatypes::DataType::Int16 => Int16Type,
            ::arrow::datatypes::DataType::Int32 => Int32Type,
            ::arrow::datatypes::DataType::Int64 => Int64Type)
    };
    ($dtype:expr, unsigned, |$T:ident| $body:expr, $fallback:expr) => {
        $crate::dtype::with_primitive_type!(@match $dtype, |$T| $body, $fallback,
            ::arrow::datatypes::DataType::UInt8 => UInt8Type,
            ::arrow::datatypes::DataType::UInt16 => UInt16Type,
            ::arrow::datatypes::DataType::UInt32 => UInt32Type,
            ::arrow::datatypes::DataType::UInt64 => UInt64Type)
    };
    ($dtype:expr, float, |$T:ident| $body:expr, $fallback:expr) => {
        $crate::dtype::with_primitive_type!(@match $dtype, |$T| $body, $fallback,
            ::arrow::datatypes::DataType::Float32 => Float32Type,
            ::arrow::datatypes::DataType::Float64 => Float64Type)
    };
    ($dtype:expr, temporal, |$T:ident| $body:expr, $fallback:expr) => {
        $crate::dtype::with_primitive_type!(@match $dtype, |$T| $body, $fallback,
            ::arrow::datatypes::DataType::Date32 => Date32Type,
            ::arrow::datatypes::DataType::Date64 => Date64Type,
            ::arrow::datatypes::DataType::Timestamp(::arrow::datatypes::TimeUnit::Second, _) =>
                TimestampSecondType,
            ::arrow::datatypes::DataType::Timestamp(::arrow::datatypes::TimeUnit::Millisecond, _) =>
                TimestampMillisecondType,
            ::arrow::datatypes::DataType::Timestamp(::arrow::datatypes::TimeUnit::Microsecond, _) =>
                TimestampMicrosecondType,
            ::arrow::datatypes::DataType::Timestamp(::arrow::datatypes::TimeUnit::Nanosecond, _) =>
                TimestampNanosecondType)
    };
}
pub(crate) use with_primitive_type;

/// Whether `dtype` is one of the integer types (`int` family).
pub(crate) fn is_integer(dtype: &DataType) -> bool {
    with_primitive_type!(dtype, int, |_T| true, false)
}

/// Whether `dtype` is `Float32` or `Float64` (`float` family).
pub(crate) fn is_float(dtype: &DataType) -> bool {
    with_primitive_type!(dtype, float, |_T| true, false)
}

/// Whether `dtype` is an integer or a float (`number` family).
pub(crate) fn is_number(dtype: &DataType) -> bool {
    with_primitive_type!(dtype, number, |_T| true, false)
}

/// The `OperationNotSupported` error of `op` (e.g. `"sum()"`) for `dtype`.
#[cold]
pub(crate) fn unsupported(op: &str, dtype: &DataType) -> RusticFramesError {
    RusticFramesError::OperationNotSupported(format!("{op} not supported for {dtype:?}"))
}

/// The numeric type two operands of types `left` and `right` are combined
/// in, numpy's `result_type` (and so pandas'), or `None` unless both are in
/// the `number` family:
///
/// - the same type: that type;
/// - two signed or two unsigned integers: the wider;
/// - a signed and an unsigned integer: the narrowest signed type holding
///   both (`Int8` and `UInt8` give `Int16`), or `Float64` next to `UInt64`,
///   which rounds values above 2^53;
/// - `Float32` with an integer of 8 or 16 bits: `Float32`;
/// - any other pair with a float: `Float64`.
pub(crate) fn common_numeric_type(left: &DataType, right: &DataType) -> Option<DataType> {
    let (l, r) = (number_width(left)?, number_width(right)?);
    if left == right {
        return Some(left.clone());
    }
    let wider = if l > r { left } else { right };
    Some(match (is_float(left), is_float(right)) {
        (true, true) => DataType::Float64,
        (false, false) => {
            let (signed, unsigned) = match (is_signed(left), is_signed(right)) {
                (true, false) => (l, r),
                (false, true) => (r, l),
                _ => return Some(wider.clone()),
            };
            match signed.max(unsigned * 2) {
                2 => DataType::Int16,
                4 => DataType::Int32,
                8 => DataType::Int64,
                _ => DataType::Float64,
            }
        }
        (left_is_float, _) => {
            let (float, integer) = if left_is_float { (l, r) } else { (r, l) };
            if float == 4 && integer <= 2 {
                DataType::Float32
            } else {
                DataType::Float64
            }
        }
    })
}

// The bytes of a value of a type of the `number` family, `None` for others.
fn number_width(dtype: &DataType) -> Option<usize> {
    if is_number(dtype) {
        dtype.primitive_width()
    } else {
        None
    }
}

// Whether `dtype` is a signed integer (`signed` family).
fn is_signed(dtype: &DataType) -> bool {
    with_primitive_type!(dtype, signed, |_T| true, false)
}

#[cfg(test)]
mod tests;
