//! Element-wise arithmetic on `Series`.
//!
//! All operations require both operands to have the same length. They take
//! every integer width, `Float32` and `Float64` (`modulo` only the integers),
//! and the result has the type of the operands: `UInt8` with `UInt8` gives
//! `UInt8`. Operands of two different numeric types are converted to their
//! common type first, as in pandas: the wider of two signed or two unsigned
//! integers, the narrowest signed type that holds a signed and an unsigned one
//! (`Int8` with `UInt8` gives `Int16`), `Float32` for an 8 or 16-bit integer
//! with a `Float32`, and `Float64` for any other pair with a float. If an
//! operand is not a number, or the common type of a `modulo` is a float, the
//! result is [`RusticFramesError::TypeMismatch`].
//!
//! A signed integer and a `UInt64` have no common integer type and meet in
//! `Float64`, so, as in pandas, their values above 2^53 are rounded.
//!
//! Null values propagate: `null + x = null`, `null / x = null`, etc.
//! An integer result outside its type returns
//! [`RusticFramesError::ArithmeticOverflow`], where pandas wraps: `200 + 100`
//! in `UInt8`, or a negative difference in any unsigned type.
//! Division or modulo by zero returns [`RusticFramesError::DivisionByZero`].
//!
//! The element-wise work runs in the vectorized kernels of `crate::kernels`
//! (SSE2 to AVX-512 chosen at runtime, blocks spread across threads with the
//! `rayon` feature). Rows are only re-checked one by one when a kernel
//! reports a possible error, to find the first offending row.

use crate::dtype::{common_numeric_type, is_integer, with_primitive_type};
use crate::error::RusticFramesError;
use crate::kernels::arith::{self, ArithElem, Op};
use crate::kernels::simd_level;
use crate::series::Series;
use arrow::array::{Array, ArrowNativeTypeOp, PrimitiveArray};
use arrow::datatypes::{ArrowPrimitiveType, DataType};
use std::sync::Arc;

impl Series {
    /// Element-wise addition: `self[i] + other[i]`.
    ///
    /// Both `Series` must have the same length. Supports every integer width,
    /// `Float32` and `Float64`; two different numeric types are added in their
    /// common type (`Int32` with `Int64` gives `Int64`), as in pandas; see the
    /// [module documentation](crate::series::arithmetic).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let a = Series::from("a", vec![1i32, 2, 3]);
    /// let b = Series::from("b", vec![4i32, 5, 6]);
    /// let c = a.add(&b).unwrap();
    /// assert_eq!(c.len(), 3);
    ///
    /// // The result keeps the type, and one outside it is an error.
    /// let bytes = Series::from("u", vec![200u8, 7]);
    /// let sum = bytes.add(&Series::from("v", vec![55u8, 1])).unwrap();
    /// assert_eq!(sum, Series::from("u + v", vec![255u8, 8]));
    /// assert!(bytes.add(&bytes).is_err());
    /// ```
    pub fn add(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary_op(self, other, Op::Add)
    }

    /// Element-wise subtraction: `self[i] - other[i]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let a = Series::from("a", vec![10i32, 20]);
    /// let b = Series::from("b", vec![3i32, 5]);
    /// let c = a.subtract(&b).unwrap();
    /// assert_eq!(c.len(), 2);
    /// ```
    pub fn subtract(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary_op(self, other, Op::Sub)
    }

    /// Element-wise multiplication: `self[i] * other[i]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let a = Series::from("a", vec![2i32, 3]);
    /// let b = Series::from("b", vec![4i32, 5]);
    /// let c = a.multiply(&b).unwrap();
    /// assert_eq!(c.len(), 2);
    /// ```
    pub fn multiply(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary_op(self, other, Op::Mul)
    }

    /// Element-wise division: `self[i] / other[i]`.
    ///
    /// Returns [`RusticFramesError::DivisionByZero`] if any element of `other` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let a = Series::from("a", vec![10i32, 20]);
    /// let b = Series::from("b", vec![2i32, 4]);
    /// let c = a.divide(&b).unwrap();
    /// assert_eq!(c.len(), 2);
    /// ```
    pub fn divide(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary_op(self, other, Op::Div)
    }

    /// Element-wise modulo: `self[i] % other[i]`. Supports every integer width
    /// (two different ones in their common type); floats are a type error, and
    /// so is a signed integer with a `UInt64`, whose common type is `Float64`.
    ///
    /// Uses Rust's `%` remainder operator, which for negative values produces
    /// negative results (e.g. `-10 % 3 == -1`). This is NOT the mathematical
    /// modulo operation (which would return 2).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let a = Series::from("a", vec![10i32, 15]);
    /// let b = Series::from("b", vec![3i32, 4]);
    /// let c = a.modulo(&b).unwrap();
    /// assert_eq!(c.len(), 2);
    /// ```
    pub fn modulo(&self, other: &Series) -> Result<Series, RusticFramesError> {
        binary_op(self, other, Op::Rem)
    }
}

// Performs an element-wise binary arithmetic operation (add/sub/mul/div/mod)
// between two Series in their common numeric type, to which operands of two
// different types are converted first. Null values propagate; overflow and
// division by zero return errors.
//
// `Op::Rem` is only supported for the integer types. Calling `.modulo()`
// on Float32/Float64 returns a type error rather than using Rust's `%`
// operator on floats, which would be the remainder operation (not true
// mathematical modulo).
fn binary_op(s1: &Series, s2: &Series, op: Op) -> Result<Series, RusticFramesError> {
    if s1.len() != s2.len() {
        return Err(RusticFramesError::MismatchedColumnLengths);
    }
    let (left, right) = (s1.dtype(), s2.dtype());
    let not_supported = || {
        RusticFramesError::TypeMismatch(format!(
            "{} not supported between {left:?} and {right:?}",
            op.symbol()
        ))
    };
    let common = common_numeric_type(left, right)
        .filter(|common| op != Op::Rem || is_integer(common))
        .ok_or_else(not_supported)?;
    if left != right {
        return binary_op(&s1.cast_to(&common)?, &s2.cast_to(&common)?, op);
    }
    with_primitive_type!(
        left,
        number,
        |T| typed_op::<T>(s1, s2, op),
        Err(not_supported())
    )
}

fn typed_op<T>(s1: &Series, s2: &Series, op: Op) -> Result<Series, RusticFramesError>
where
    T: ArrowPrimitiveType,
    T::Native: ArithElem + std::fmt::Display,
{
    let a = s1.downcast::<PrimitiveArray<T>>()?;
    let b = s2.downcast::<PrimitiveArray<T>>()?;
    let level = simd_level();
    let (result, mut flags) = arith::binary(level, op, a, b).ok_or_else(|| {
        RusticFramesError::TypeMismatch(format!(
            "{} not supported for {:?}",
            op.symbol(),
            T::DATA_TYPE
        ))
    })?;
    // Zero divisors in null rows are not errors: drop that flag cheaply
    // before falling back to the row-by-row scan.
    if flags == arith::ZERO_DIVISOR && !arith::has_valid_zero(level, b, result.nulls()) {
        flags = 0;
    }
    if flags != 0
        && let Some(err) = first_error(a, b, op)
    {
        return Err(err);
    }
    Ok(Series::new(
        format!("{} {} {}", s1.name(), op.symbol(), s2.name()),
        Arc::new(result),
    ))
}

// Slow path, run only when a kernel flagged a possible error: finds the
// first valid row with a zero divisor or an overflowing result. Flags can
// come from null slots holding arbitrary values, in which case there is no
// error and `None` is returned.
#[cold]
fn first_error<T>(a: &PrimitiveArray<T>, b: &PrimitiveArray<T>, op: Op) -> Option<RusticFramesError>
where
    T: ArrowPrimitiveType,
    T::Native: ArrowNativeTypeOp + std::fmt::Display,
{
    for i in 0..a.len() {
        if a.is_null(i) || b.is_null(i) {
            continue;
        }
        let (x, y) = (a.value(i), b.value(i));
        if op.divides() && y.is_zero() {
            return Some(RusticFramesError::DivisionByZero);
        }
        let checked = match op {
            Op::Add => x.add_checked(y),
            Op::Sub => x.sub_checked(y),
            Op::Mul => x.mul_checked(y),
            Op::Div => x.div_checked(y),
            Op::Rem => x.mod_checked(y),
        };
        if checked.is_err() {
            return Some(overflow_error(x, op.symbol(), y, i, T::DATA_TYPE));
        }
    }
    None
}

// Cold-path helper: builds the `ArithmeticOverflow` error message.
#[cold]
#[inline(never)]
fn overflow_error<T: std::fmt::Display>(
    a: T,
    op_name: &str,
    b: T,
    index: usize,
    dtype: DataType,
) -> RusticFramesError {
    RusticFramesError::ArithmeticOverflow(format!(
        "{a} {op_name} {b} overflows {dtype:?} at index {index}"
    ))
}
