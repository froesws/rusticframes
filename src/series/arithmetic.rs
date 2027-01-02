//! Element-wise arithmetic on `Series`.
//!
//! All operations require both operands to have the same length. They run in
//! `Int32`, `Int64`, `Float32` or `Float64` (`modulo` in the integer ones).
//! Operands of two different numeric types are converted to their common type
//! first, as in pandas: the wider of two signed or two unsigned integers, the
//! narrowest signed type that holds a signed and an unsigned one, `Float32`
//! for an 8 or 16-bit integer with a `Float32`, and `Float64` for any other
//! pair with a float. If the operation does not run in that type (`Int8` with
//! `Int16`), or an operand is not a number, the result is
//! [`RusticFramesError::TypeMismatch`].
//!
//! A signed integer and a `UInt64` have no common integer type and meet in
//! `Float64`, so, as in pandas, their values above 2^53 are rounded.
//!
//! Null values propagate: `null + x = null`, `null / x = null`, etc.
//! Integer overflow returns [`RusticFramesError::ArithmeticOverflow`].
//! Division or modulo by zero returns [`RusticFramesError::DivisionByZero`].
//!
//! The element-wise work runs in the vectorized kernels of `crate::kernels`
//! (SSE2 to AVX-512 chosen at runtime, blocks spread across threads with the
//! `rayon` feature). Rows are only re-checked one by one when a kernel
//! reports a possible error, to find the first offending row.

use crate::dtype::common_numeric_type;
use crate::error::RusticFramesError;
use crate::kernels::arith::{self, ArithElem, Op};
use crate::kernels::simd_level;
use crate::series::Series;
use arrow::array::{Array, ArrowNativeTypeOp, PrimitiveArray};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Float32Type, Float64Type, Int32Type, Int64Type,
};
use std::sync::Arc;

impl Series {
    /// Element-wise addition: `self[i] + other[i]`.
    ///
    /// Both `Series` must have the same length. Supports `Int32`, `Int64`,
    /// `Float32`, and `Float64`, and two different numeric types whose common
    /// type is one of these (`Int32` with `Int64` gives `Int64`), as in
    /// pandas; see the [module documentation](crate::series::arithmetic).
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

    /// Element-wise modulo: `self[i] % other[i]`. Supports `Int32` and `Int64`
    /// (and the two together, promoted to `Int64`); floats are a type error.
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
// between two Series in one type: Int32, Int64, Float32 or Float64. Operands
// of two different numeric types are converted to their common type first.
// Null values propagate; overflow and division by zero return errors.
//
// `Op::Rem` is only supported for the integer types. Calling `.modulo()`
// on Float32/Float64 returns a type error rather than using Rust's `%`
// operator on floats, which would be the remainder operation (not true
// mathematical modulo).
fn binary_op(s1: &Series, s2: &Series, op: Op) -> Result<Series, RusticFramesError> {
    if s1.len() != s2.len() {
        return Err(RusticFramesError::MismatchedColumnLengths);
    }
    match (s1.dtype(), s2.dtype()) {
        (DataType::Int32, DataType::Int32) => typed_op::<Int32Type>(s1, s2, op, "Int32"),
        (DataType::Int64, DataType::Int64) => typed_op::<Int64Type>(s1, s2, op, "Int64"),
        (DataType::Float32, DataType::Float32) if op != Op::Rem => {
            typed_op::<Float32Type>(s1, s2, op, "Float32")
        }
        (DataType::Float64, DataType::Float64) if op != Op::Rem => {
            typed_op::<Float64Type>(s1, s2, op, "Float64")
        }
        (left, right) => match promoted_type(left, right, op) {
            Some(common) => binary_op(&s1.cast_to(&common)?, &s2.cast_to(&common)?, op),
            None => Err(RusticFramesError::TypeMismatch(format!(
                "{} not supported between {left:?} and {right:?}",
                op.symbol()
            ))),
        },
    }
}

// The type to convert operands of two different types to, or `None` if they
// have no common numeric type or `op` does not run in it.
fn promoted_type(left: &DataType, right: &DataType, op: Op) -> Option<DataType> {
    if left == right {
        return None;
    }
    common_numeric_type(left, right).filter(|common| match common {
        DataType::Int32 | DataType::Int64 => true,
        DataType::Float32 | DataType::Float64 => op != Op::Rem,
        _ => false,
    })
}

fn typed_op<T>(
    s1: &Series,
    s2: &Series,
    op: Op,
    type_label: &'static str,
) -> Result<Series, RusticFramesError>
where
    T: ArrowPrimitiveType,
    T::Native: ArithElem + std::fmt::Display,
{
    let a = s1.downcast::<PrimitiveArray<T>>()?;
    let b = s2.downcast::<PrimitiveArray<T>>()?;
    let level = simd_level();
    let (result, mut flags) = arith::binary(level, op, a, b).ok_or_else(|| {
        RusticFramesError::TypeMismatch(format!("{} not supported for {}", op.symbol(), type_label))
    })?;
    // Zero divisors in null rows are not errors: drop that flag cheaply
    // before falling back to the row-by-row scan.
    if flags == arith::ZERO_DIVISOR && !arith::has_valid_zero(level, b, result.nulls()) {
        flags = 0;
    }
    if flags != 0
        && let Some(err) = first_error(a, b, op, type_label)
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
fn first_error<T>(
    a: &PrimitiveArray<T>,
    b: &PrimitiveArray<T>,
    op: Op,
    type_label: &'static str,
) -> Option<RusticFramesError>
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
            return Some(overflow_error(x, op.symbol(), y, i, type_label));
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
    type_label: &'static str,
) -> RusticFramesError {
    RusticFramesError::ArithmeticOverflow(format!(
        "{} {} {} overflows {} at index {}",
        a, op_name, b, type_label, index
    ))
}
