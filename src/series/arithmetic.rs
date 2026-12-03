//! Element-wise arithmetic on `Series`.
//!
//! All operations require both operands to have the same length and data type.
//! Null values propagate: `null + x = null`, `null / x = null`, etc.
//! Integer overflow returns [`RusticFramesError::ArithmeticOverflow`].
//! Division or modulo by zero returns [`RusticFramesError::DivisionByZero`].
//!
//! The element-wise work runs in the vectorized kernels of `crate::kernels`
//! (SSE2 to AVX-512 chosen at runtime, blocks spread across threads with the
//! `rayon` feature). Rows are only re-checked one by one when a kernel
//! reports a possible error, to find the first offending row.

use crate::error::RusticFramesError;
use crate::expected_array;
use crate::kernels::arith::{self, ArithElem, Op};
use crate::kernels::simd_level;
use crate::series::Series;
use arrow::array::{Array, ArrowNativeTypeOp, PrimitiveArray};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Float32Type, Float64Type, Int32Type, Int64Type,
};
use std::sync::Arc;

/// Arithmetic operation kind. Carries the operator symbol and the operation
/// semantics (division-by-zero check, i32-only), replacing the previous
/// `&str` plus positional-boolean dispatch in `binary_op`.
#[derive(Clone, Copy, PartialEq)]
enum OpKind {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

impl OpKind {
    fn symbol(self) -> &'static str {
        match self {
            OpKind::Add => "+",
            OpKind::Sub => "-",
            OpKind::Mul => "*",
            OpKind::Div => "/",
            OpKind::Mod => "%",
        }
    }

    fn kernel_op(self) -> Op {
        match self {
            OpKind::Add => Op::Add,
            OpKind::Sub => Op::Sub,
            OpKind::Mul => Op::Mul,
            OpKind::Div => Op::Div,
            OpKind::Mod => Op::Rem,
        }
    }

    fn checks_division_by_zero(self) -> bool {
        matches!(self, OpKind::Div | OpKind::Mod)
    }

    // Modulo is integer-only: the float arms are excluded from `OpKind::Mod`.
    fn is_mod_op(self) -> bool {
        self == OpKind::Mod
    }
}

impl Series {
    /// Element-wise addition: `self[i] + other[i]`.
    ///
    /// Both `Series` must have the same length and compatible types.
    /// Supports `Int32`, `Int64`, `Float32`, and `Float64`.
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
        binary_op(self, other, OpKind::Add)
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
        binary_op(self, other, OpKind::Sub)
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
        binary_op(self, other, OpKind::Mul)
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
        binary_op(self, other, OpKind::Div)
    }

    /// Element-wise modulo: `self[i] % other[i]`. Only supports `Int32`.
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
        binary_op(self, other, OpKind::Mod)
    }
}

// Performs an element-wise binary arithmetic operation (add/sub/mul/div/mod)
// between two Series of the same type: Int32, Int64, Float32 or Float64.
// Null values propagate; overflow and division by zero return errors.
//
// `OpKind::Mod` is only supported for the integer types. Calling `.modulo()`
// on Float32/Float64 returns a type error rather than using Rust's `%`
// operator on floats, which would be the remainder operation (not true
// mathematical modulo).
fn binary_op(s1: &Series, s2: &Series, op: OpKind) -> Result<Series, RusticFramesError> {
    if s1.len() != s2.len() {
        return Err(RusticFramesError::MismatchedColumnLengths);
    }
    match (s1.dtype(), s2.dtype()) {
        (DataType::Int32, DataType::Int32) => typed_op::<Int32Type>(s1, s2, op, "Int32"),
        (DataType::Int64, DataType::Int64) => typed_op::<Int64Type>(s1, s2, op, "Int64"),
        (DataType::Float32, DataType::Float32) if !op.is_mod_op() => {
            typed_op::<Float32Type>(s1, s2, op, "Float32")
        }
        (DataType::Float64, DataType::Float64) if !op.is_mod_op() => {
            typed_op::<Float64Type>(s1, s2, op, "Float64")
        }
        _ => Err(RusticFramesError::TypeMismatch(format!(
            "{} not supported between {:?} and {:?}",
            op.symbol(),
            s1.dtype(),
            s2.dtype()
        ))),
    }
}

fn typed_op<T>(
    s1: &Series,
    s2: &Series,
    op: OpKind,
    type_label: &'static str,
) -> Result<Series, RusticFramesError>
where
    T: ArrowPrimitiveType,
    T::Native: ArithElem + std::fmt::Display,
{
    let a = s1
        .as_primitive::<PrimitiveArray<T>>()
        .ok_or_else(|| expected_array(type_label))?;
    let b = s2
        .as_primitive::<PrimitiveArray<T>>()
        .ok_or_else(|| expected_array(type_label))?;
    let level = simd_level();
    let (result, mut flags) = arith::binary(level, op.kernel_op(), a, b).ok_or_else(|| {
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
    op: OpKind,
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
        if op.checks_division_by_zero() && y.is_zero() {
            return Some(RusticFramesError::DivisionByZero);
        }
        let checked = match op {
            OpKind::Add => x.add_checked(y),
            OpKind::Sub => x.sub_checked(y),
            OpKind::Mul => x.mul_checked(y),
            OpKind::Div => x.div_checked(y),
            OpKind::Mod => x.mod_checked(y),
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
