//! Element-wise arithmetic on `Series`.
//!
//! All operations require both operands to have the same length and data type.
//! Null values propagate: `null + x = null`, `null / x = null`, etc.
//! Integer overflow returns [`RusticFramesError::ArithmeticOverflow`].
//! Division or modulo by zero returns [`RusticFramesError::DivisionByZero`].
//!
//! With the `simd` feature enabled, `add` and `subtract` on null-free
//! `Int32` and `Int64` columns, and `add`, `subtract`, `multiply`, and
//! `divide` on null-free `Float32` and `Float64` columns, take a SIMD fast
//! path; the scalar fallback is used otherwise.

use crate::error::RusticFramesError;
use crate::expected_array;
use crate::series::Series;
use arrow::array::Array;
use arrow::datatypes::DataType;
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
        binary_op(
            self,
            other,
            OpKind::Add,
            |a, b| a.checked_add(b),
            std::ops::Add::add,
            std::ops::Add::add,
            |a, b| a.checked_add(b),
        )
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
        binary_op(
            self,
            other,
            OpKind::Sub,
            |a, b| a.checked_sub(b),
            std::ops::Sub::sub,
            std::ops::Sub::sub,
            |a, b| a.checked_sub(b),
        )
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
        binary_op(
            self,
            other,
            OpKind::Mul,
            |a, b| a.checked_mul(b),
            std::ops::Mul::mul,
            std::ops::Mul::mul,
            |a, b| a.checked_mul(b),
        )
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
        binary_op(
            self,
            other,
            OpKind::Div,
            |a, b| a.checked_div(b),
            std::ops::Div::div,
            std::ops::Div::div,
            |a, b| a.checked_div(b),
        )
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
        // The f64 and f32 closures are unused: modulo is i32-only by OpKind::Mod.
        binary_op(
            self,
            other,
            OpKind::Mod,
            |a, b| a.checked_rem(b),
            std::ops::Div::div,
            std::ops::Div::div,
            |a, b| a.checked_rem(b),
        )
    }
}

// Performs an element-wise binary arithmetic operation (add/sub/mul/div/mod)
// between two Series across Int32, Int64, Float32, and Float64 types. Null
// values propagate; overflow and division by zero return errors.
//
// Parameters:
//   op:        operation kind — carries the symbol and semantics
//   op_i32:    closure returning `Option<i32>` (None = overflow for checked ops)
//   op_f64:    closure returning `f64` (no overflow for Float64 — IEEE 754 has Inf/NaN)
//   op_f32:    closure returning `f32` (no overflow for Float32 — IEEE 754 has Inf/NaN)
//   op_i64:    closure returning `Option<i64>` (None = overflow for checked ops)
//
// `OpKind::Mod` is only supported for the integer types. Calling `.modulo()`
// on Float32/Float64 returns a type error rather than using Rust's `%`
// operator on floats, which would be the remainder operation (not true
// mathematical modulo).
fn binary_op<FI32, FF64, FF32, FI64>(
    s1: &Series,
    s2: &Series,
    op: OpKind,
    op_i32: FI32,
    op_f64: FF64,
    op_f32: FF32,
    op_i64: FI64,
) -> Result<Series, RusticFramesError>
where
    FI32: Fn(i32, i32) -> Option<i32>,
    FF64: Fn(f64, f64) -> f64,
    FF32: Fn(f32, f32) -> f32,
    FI64: Fn(i64, i64) -> Option<i64>,
{
    if s1.len() != s2.len() {
        return Err(RusticFramesError::MismatchedColumnLengths);
    }

    let op_name = op.symbol();

    match (s1.dtype(), s2.dtype()) {
        (DataType::Int32, DataType::Int32) => {
            let arr1 = s1
                .as_primitive::<arrow::array::Int32Array>()
                .ok_or_else(|| expected_array("Int32Array"))?;
            let arr2 = s2
                .as_primitive::<arrow::array::Int32Array>()
                .ok_or_else(|| expected_array("Int32Array"))?;

            #[cfg(feature = "simd")]
            {
                if arr1.null_count() == 0
                    && arr2.null_count() == 0
                    && matches!(op, OpKind::Add | OpKind::Sub)
                {
                    return simd_i32_binary_op(
                        arr1.values(),
                        arr2.values(),
                        op,
                        s1.name(),
                        s2.name(),
                        op_name,
                    );
                }
            }

            let mut builder = arrow::array::Int32Builder::with_capacity(arr1.len());
            for i in 0..arr1.len() {
                if arr1.is_valid(i) && arr2.is_valid(i) {
                    // The zero check runs in the same pass as the
                    // computation instead of a separate full scan.
                    if op.checks_division_by_zero() && arr2.value(i) == 0 {
                        return Err(RusticFramesError::DivisionByZero);
                    }
                    match op_i32(arr1.value(i), arr2.value(i)) {
                        Some(v) => builder.append_value(v),
                        None => {
                            return Err(overflow_error(
                                arr1.value(i),
                                op_name,
                                arr2.value(i),
                                i,
                                "Int32",
                            ));
                        }
                    }
                } else {
                    builder.append_null();
                }
            }
            Ok(Series::new(
                format!("{} {} {}", s1.name(), op_name, s2.name()),
                Arc::new(builder.finish()),
            ))
        }
        (DataType::Int64, DataType::Int64) => {
            let arr1 = s1
                .as_primitive::<arrow::array::Int64Array>()
                .ok_or_else(|| expected_array("Int64Array"))?;
            let arr2 = s2
                .as_primitive::<arrow::array::Int64Array>()
                .ok_or_else(|| expected_array("Int64Array"))?;

            #[cfg(feature = "simd")]
            {
                if arr1.null_count() == 0
                    && arr2.null_count() == 0
                    && matches!(op, OpKind::Add | OpKind::Sub)
                {
                    return simd_i64_binary_op(
                        arr1.values(),
                        arr2.values(),
                        op,
                        s1.name(),
                        s2.name(),
                        op_name,
                    );
                }
            }

            let mut builder = arrow::array::Int64Builder::with_capacity(arr1.len());
            for i in 0..arr1.len() {
                if arr1.is_valid(i) && arr2.is_valid(i) {
                    if op.checks_division_by_zero() && arr2.value(i) == 0 {
                        return Err(RusticFramesError::DivisionByZero);
                    }
                    match op_i64(arr1.value(i), arr2.value(i)) {
                        Some(v) => builder.append_value(v),
                        None => {
                            return Err(overflow_error(
                                arr1.value(i),
                                op_name,
                                arr2.value(i),
                                i,
                                "Int64",
                            ));
                        }
                    }
                } else {
                    builder.append_null();
                }
            }
            Ok(Series::new(
                format!("{} {} {}", s1.name(), op_name, s2.name()),
                Arc::new(builder.finish()),
            ))
        }
        (DataType::Float32, DataType::Float32) if !op.is_mod_op() => {
            let arr1 = s1
                .as_primitive::<arrow::array::Float32Array>()
                .ok_or_else(|| expected_array("Float32Array"))?;
            let arr2 = s2
                .as_primitive::<arrow::array::Float32Array>()
                .ok_or_else(|| expected_array("Float32Array"))?;

            #[cfg(feature = "simd")]
            {
                if arr1.null_count() == 0 && arr2.null_count() == 0 {
                    return simd_f32_binary_op(
                        arr1.values(),
                        arr2.values(),
                        &op_f32,
                        op,
                        s1.name(),
                        s2.name(),
                        op_name,
                    );
                }
            }

            let mut builder = arrow::array::Float32Builder::with_capacity(arr1.len());
            for i in 0..arr1.len() {
                if arr1.is_valid(i) && arr2.is_valid(i) {
                    if op.checks_division_by_zero() && arr2.value(i) == 0.0 {
                        return Err(RusticFramesError::DivisionByZero);
                    }
                    builder.append_value(op_f32(arr1.value(i), arr2.value(i)));
                } else {
                    builder.append_null();
                }
            }
            Ok(Series::new(
                format!("{} {} {}", s1.name(), op_name, s2.name()),
                Arc::new(builder.finish()),
            ))
        }
        (DataType::Float64, DataType::Float64) if !op.is_mod_op() => {
            let arr1 = s1
                .as_primitive::<arrow::array::Float64Array>()
                .ok_or_else(|| expected_array("Float64Array"))?;
            let arr2 = s2
                .as_primitive::<arrow::array::Float64Array>()
                .ok_or_else(|| expected_array("Float64Array"))?;

            #[cfg(feature = "simd")]
            {
                if arr1.null_count() == 0 && arr2.null_count() == 0 {
                    if op.checks_division_by_zero() && arr2.values().contains(&0.0) {
                        return Err(RusticFramesError::DivisionByZero);
                    }
                    return simd_f64_binary_op(
                        arr1.values(),
                        arr2.values(),
                        &op_f64,
                        op,
                        s1.name(),
                        s2.name(),
                        op_name,
                    );
                }
            }

            let mut builder = arrow::array::Float64Builder::with_capacity(arr1.len());
            for i in 0..arr1.len() {
                if arr1.is_valid(i) && arr2.is_valid(i) {
                    if op.checks_division_by_zero() && arr2.value(i) == 0.0 {
                        return Err(RusticFramesError::DivisionByZero);
                    }
                    builder.append_value(op_f64(arr1.value(i), arr2.value(i)));
                } else {
                    builder.append_null();
                }
            }
            Ok(Series::new(
                format!("{} {} {}", s1.name(), op_name, s2.name()),
                Arc::new(builder.finish()),
            ))
        }
        _ => Err(RusticFramesError::TypeMismatch(format!(
            "{} not supported between {:?} and {:?}",
            op_name,
            s1.dtype(),
            s2.dtype()
        ))),
    }
}

// Cold-path helper: builds the `ArithmeticOverflow` error with a single
// message format shared by the scalar and SIMD paths.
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

#[cfg(feature = "simd")]
fn simd_i64_binary_op(
    values1: &[i64],
    values2: &[i64],
    simd_op: OpKind,
    name1: &str,
    name2: &str,
    op_name: &str,
) -> Result<Series, RusticFramesError> {
    use wide::i64x4;

    const LANES: usize = 4;
    let len = values1.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;

    let mut builder = arrow::array::Int64Builder::with_capacity(len);

    for i in 0..num_chunks {
        let offset = i * LANES;
        let v1 = i64x4::from(&values1[offset..offset + LANES]);
        let v2 = i64x4::from(&values2[offset..offset + LANES]);
        let (result, overflow) = match simd_op {
            OpKind::Add => v1.overflowing_add(v2),
            OpKind::Sub => v1.overflowing_sub(v2),
            // Unreachable: the Int64 SIMD path is only entered for add/sub.
            _ => unreachable!("SIMD i64 path only handles add and subtract"),
        };
        if overflow.any() {
            let mask_arr: [i64; LANES] = overflow.into();
            let lane = mask_arr
                .iter()
                .position(|&m| m != 0)
                .expect("any() guarantees at least one overflowing lane");
            let index = offset + lane;
            return Err(overflow_error(
                values1[index],
                op_name,
                values2[index],
                index,
                "Int64",
            ));
        }
        let arr: [i64; LANES] = result.into();
        builder.append_slice(&arr);
    }

    for i in remainder_start..len {
        let result = match simd_op {
            OpKind::Add => values1[i].checked_add(values2[i]),
            OpKind::Sub => values1[i].checked_sub(values2[i]),
            _ => unreachable!("SIMD i64 path only handles add and subtract"),
        };
        match result {
            Some(v) => builder.append_value(v),
            None => {
                return Err(overflow_error(values1[i], op_name, values2[i], i, "Int64"));
            }
        }
    }

    Ok(Series::new(
        format!("{} {} {}", name1, op_name, name2),
        Arc::new(builder.finish()),
    ))
}

#[cfg(feature = "simd")]
fn simd_i32_binary_op(
    values1: &[i32],
    values2: &[i32],
    simd_op: OpKind,
    name1: &str,
    name2: &str,
    op_name: &str,
) -> Result<Series, RusticFramesError> {
    use wide::i32x8;

    const LANES: usize = 8;
    let len = values1.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;

    let mut builder = arrow::array::Int32Builder::with_capacity(len);

    for i in 0..num_chunks {
        let offset = i * LANES;
        let v1 = i32x8::from(&values1[offset..offset + LANES]);
        let v2 = i32x8::from(&values2[offset..offset + LANES]);
        let (result, overflow) = match simd_op {
            OpKind::Add => v1.overflowing_add(v2),
            OpKind::Sub => v1.overflowing_sub(v2),
            // Unreachable: the Int32 SIMD path is only entered for add/sub.
            _ => unreachable!("SIMD i32 path only handles add and subtract"),
        };
        if overflow.any() {
            let mask_arr: [i32; LANES] = overflow.into();
            let lane = mask_arr
                .iter()
                .position(|&m| m != 0)
                .expect("any() guarantees at least one overflowing lane");
            let index = offset + lane;
            return Err(overflow_error(
                values1[index],
                op_name,
                values2[index],
                index,
                "Int32",
            ));
        }
        let arr: [i32; LANES] = result.into();
        builder.append_slice(&arr);
    }

    for i in remainder_start..len {
        let result = match simd_op {
            OpKind::Add => values1[i].checked_add(values2[i]),
            OpKind::Sub => values1[i].checked_sub(values2[i]),
            _ => unreachable!("SIMD i32 path only handles add and subtract"),
        };
        match result {
            Some(v) => builder.append_value(v),
            None => {
                return Err(overflow_error(values1[i], op_name, values2[i], i, "Int32"));
            }
        }
    }

    Ok(Series::new(
        format!("{} {} {}", name1, op_name, name2),
        Arc::new(builder.finish()),
    ))
}

#[cfg(feature = "simd")]
fn simd_f32_binary_op<F>(
    values1: &[f32],
    values2: &[f32],
    op: &F,
    simd_op: OpKind,
    name1: &str,
    name2: &str,
    op_name: &str,
) -> Result<Series, RusticFramesError>
where
    F: Fn(f32, f32) -> f32,
{
    use wide::f32x8;

    const LANES: usize = 8;
    let len = values1.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;

    let mut builder = arrow::array::Float32Builder::with_capacity(len);

    for i in 0..num_chunks {
        let offset = i * LANES;
        let v1 = f32x8::from(&values1[offset..offset + LANES]);
        let v2 = f32x8::from(&values2[offset..offset + LANES]);
        if simd_op.checks_division_by_zero() && v2.simd_eq(f32x8::splat(0.0)).any() {
            return Err(RusticFramesError::DivisionByZero);
        }
        let result = match simd_op {
            OpKind::Add => v1 + v2,
            OpKind::Sub => v1 - v2,
            OpKind::Mul => v1 * v2,
            OpKind::Div => v1 / v2,
            // Unreachable: modulo is i32-only and never reaches the f32 SIMD path.
            OpKind::Mod => unreachable!("modulo is i32-only"),
        };
        let arr: [f32; LANES] = result.into();
        builder.append_slice(&arr);
    }

    for i in remainder_start..len {
        if simd_op.checks_division_by_zero() && values2[i] == 0.0 {
            return Err(RusticFramesError::DivisionByZero);
        }
        builder.append_value(op(values1[i], values2[i]));
    }

    Ok(Series::new(
        format!("{} {} {}", name1, op_name, name2),
        Arc::new(builder.finish()),
    ))
}

#[cfg(feature = "simd")]
fn simd_f64_binary_op<F>(
    values1: &[f64],
    values2: &[f64],
    op: &F,
    simd_op: OpKind,
    name1: &str,
    name2: &str,
    op_name: &str,
) -> Result<Series, RusticFramesError>
where
    F: Fn(f64, f64) -> f64,
{
    use wide::f64x4;

    const LANES: usize = 4;
    let len = values1.len();
    let num_chunks = len / LANES;
    let remainder_start = num_chunks * LANES;

    let mut builder = arrow::array::Float64Builder::with_capacity(len);

    for i in 0..num_chunks {
        let offset = i * LANES;
        let v1 = f64x4::from(&values1[offset..offset + LANES]);
        let v2 = f64x4::from(&values2[offset..offset + LANES]);
        let result = match simd_op {
            OpKind::Add => v1 + v2,
            OpKind::Sub => v1 - v2,
            OpKind::Mul => v1 * v2,
            OpKind::Div => v1 / v2,
            // Unreachable: modulo is i32-only and never reaches the f64 SIMD path.
            OpKind::Mod => unreachable!("modulo is i32-only"),
        };
        let arr: [f64; LANES] = result.into();
        builder.append_slice(&arr);
    }

    for i in remainder_start..len {
        builder.append_value(op(values1[i], values2[i]));
    }

    Ok(Series::new(
        format!("{} {} {}", name1, op_name, name2),
        Arc::new(builder.finish()),
    ))
}
