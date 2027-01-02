//! Evaluation of an expression against a frame, with the literal coercion
//! rules of the module docs.

use super::display::{binary_name, literal_display};
use super::{BinaryOp, Expr, Literal};
use crate::dtype::common_numeric_type;
use crate::series::comparison::{cmp_op, compare};
use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Datum, Float64Array, Int64Array,
    PrimitiveArray, Scalar, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use std::sync::Arc;

// Evaluates `left op right` against `df`, applying literal coercion.
pub(super) fn evaluate_binary(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    if op.is_comparison() {
        return evaluate_comparison(op, left, right, df);
    }
    if matches!(op, BinaryOp::And | BinaryOp::Or) {
        return evaluate_logic(op, left, right, df);
    }
    let len = df.shape().0;
    let (l, r) = match (literal_of(left), literal_of(right)) {
        (Some(a), Some(b)) => match (a, b) {
            (Literal::Int64(_), Literal::Float64(_)) => (
                literal_series(a, Some(&DataType::Float64), len)?,
                literal_series(b, None, len)?,
            ),
            (Literal::Float64(_), Literal::Int64(_)) => (
                literal_series(a, None, len)?,
                literal_series(b, Some(&DataType::Float64), len)?,
            ),
            _ => (literal_series(a, None, len)?, literal_series(b, None, len)?),
        },
        (Some(a), None) => {
            let (r, l) = literal_operands(right.evaluate(df)?, a, len)?;
            (l, r)
        }
        (None, Some(b)) => literal_operands(left.evaluate(df)?, b, len)?,
        (None, None) => (left.evaluate(df)?, right.evaluate(df)?),
    };
    let result = match op {
        BinaryOp::Add => l.add(&r),
        BinaryOp::Sub => l.subtract(&r),
        BinaryOp::Mul => l.multiply(&r),
        BinaryOp::Div => true_divide(&l, &r),
        BinaryOp::Rem => l.modulo(&r),
        _ => unreachable!("comparisons and logic are evaluated separately"),
    }?;
    let name = binary_name(op, left, right);
    Ok(result.derived(name, result.data().clone()))
}

// Evaluates a comparison `left op right` into a boolean mask.
fn evaluate_comparison(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let len = df.shape().0;
    // The column side first: a literal on the left is turned around.
    let mask = match (literal_of(left), literal_of(right)) {
        (Some(a), Some(b)) => compare_with_literal(op, &literal_column(a, len), b)?,
        (Some(a), None) => compare_with_literal(flip(op), &right.evaluate(df)?, a)?,
        (None, Some(b)) => compare_with_literal(op, &left.evaluate(df)?, b)?,
        (None, None) => compare_columns(op, &left.evaluate(df)?, &right.evaluate(df)?)?,
    };
    let name = binary_name(op, left, right);
    Ok(Series::new(name, Arc::new(mask)))
}

// The literal an operand is, looking through aliases: `lit(1).alias("one")`
// is coerced like `lit(1)`.
pub(crate) fn literal_of(expr: &Expr) -> Option<&Literal> {
    match expr.unaliased() {
        Expr::Literal(value) => Some(value),
        _ => None,
    }
}

fn literal_column(value: &Literal, len: usize) -> Series {
    Series::new("literal", repeat(value, len))
}

// The operator that gives the same result with the operands swapped.
fn flip(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::LtEq => BinaryOp::GtEq,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::GtEq => BinaryOp::LtEq,
        other => other,
    }
}

// Compares `lhs` with `rhs`, a `Scalar` or an array, as the `Series` method
// of `op` does.
fn apply_comparison(
    op: BinaryOp,
    lhs: &Series,
    rhs: &dyn Datum,
) -> Result<BooleanArray, RusticFramesError> {
    let op = cmp_op(op).expect("only comparison operators reach here");
    compare(lhs, rhs, op)
}

fn type_mismatch(op: BinaryOp, left: &DataType, right: &DataType) -> RusticFramesError {
    RusticFramesError::TypeMismatch(format!(
        "cannot compare {left} with {right} using {}",
        op.symbol()
    ))
}

// `left op right` for two columns of the same type, or of two numeric types.
fn compare_columns(
    op: BinaryOp,
    left: &Series,
    right: &Series,
) -> Result<BooleanArray, RusticFramesError> {
    if left.dtype() != right.dtype() && common_numeric_type(left.dtype(), right.dtype()).is_none() {
        return Err(type_mismatch(op, left.dtype(), right.dtype()));
    }
    apply_comparison(op, left, right.data())
}

// `column op value`, converting the literal (or, if that would lose
// information, the column) so that both sides have one type.
fn compare_with_literal(
    op: BinaryOp,
    column: &Series,
    value: &Literal,
) -> Result<BooleanArray, RusticFramesError> {
    let mut column = column.clone();
    let mut scalar = repeat(value, 1);
    if let Some(dtype) = coerced_type(value, column.dtype()) {
        if column.dtype() != &dtype {
            column = column.derived(column.name(), cast(column.data(), &dtype)?);
        }
        let weak = is_weak_float(value, &dtype);
        let converted = cast(&scalar, &dtype)
            .ok()
            .filter(|c| weak || round_trips(value, c));
        match converted {
            Some(converted) => scalar = converted,
            None => {
                // Not representable in the column's type: compare in Float64.
                let as_float = Literal::Float64(match value {
                    Literal::Int64(v) => *v as f64,
                    Literal::Float64(v) => *v,
                    _ => unreachable!("only number literals are converted"),
                });
                column = column.derived(column.name(), cast(column.data(), &DataType::Float64)?);
                scalar = repeat(&as_float, 1);
            }
        }
    }
    if column.dtype() != scalar.data_type() {
        return Err(type_mismatch(op, column.dtype(), scalar.data_type()));
    }
    apply_comparison(op, &column, &Scalar::new(scalar))
}

// Evaluates `left & right` or `left | right` (Kleene logic).
fn evaluate_logic(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let (l, r) = (left.evaluate(df)?, right.evaluate(df)?);
    let result = match op {
        BinaryOp::And => l.and(&r),
        BinaryOp::Or => l.or(&r),
        _ => unreachable!("only logical operators reach here"),
    }?;
    let name = binary_name(op, left, right);
    Ok(result.derived(name, result.data().clone()))
}

// Evaluates `!inner`.
pub(super) fn evaluate_not(inner: &Expr, df: &DataFrame) -> Result<Series, RusticFramesError> {
    inner.evaluate(df)?.not()
}

// Evaluates `inner in values`.
pub(super) fn evaluate_is_in(
    inner: &Expr,
    values: &[Literal],
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let s = inner.evaluate(df)?;
    if values.is_empty() {
        let none = BooleanArray::from(vec![false; s.len()]);
        return Ok(Series::new(s.name(), Arc::new(none)));
    }
    s.is_in(&literal_list(values)?)
}

// The literals of an `is_in` list as one series: one kind, except that
// Int64 and Float64 mix into Float64.
fn literal_list(values: &[Literal]) -> Result<Series, RusticFramesError> {
    let data: ArrayRef = match &values[0] {
        Literal::Int64(_) | Literal::Float64(_) => {
            if values.iter().all(|v| matches!(v, Literal::Int64(_))) {
                let ints = values.iter().map(|v| match v {
                    Literal::Int64(i) => *i,
                    _ => unreachable!(),
                });
                Arc::new(Int64Array::from_iter_values(ints))
            } else {
                let mut floats = Vec::with_capacity(values.len());
                for v in values {
                    floats.push(match v {
                        Literal::Float64(f) => *f,
                        Literal::Int64(_) => {
                            let one = literal_series(v, Some(&DataType::Float64), 1)?;
                            one.data().as_primitive::<Float64Type>().value(0)
                        }
                        _ => return Err(mixed_kinds()),
                    });
                }
                Arc::new(Float64Array::from(floats))
            }
        }
        Literal::Utf8(_) => Arc::new(StringArray::from_iter_values(all_of(
            values,
            |v| match v {
                Literal::Utf8(s) => Some(s.as_str()),
                _ => None,
            },
        )?)),
        Literal::Boolean(_) => Arc::new(BooleanArray::from(all_of(values, |v| match v {
            Literal::Boolean(b) => Some(*b),
            _ => None,
        })?)),
        Literal::Date32(_) => Arc::new(Date32Array::from(all_of(values, |v| match v {
            Literal::Date32(d) => Some(*d),
            _ => None,
        })?)),
    };
    Ok(Series::new("values", data))
}

// `pick` of every literal of an `is_in` list, or the mixed-kinds error if
// it rejects one.
fn all_of<'a, T>(
    values: &'a [Literal],
    pick: impl Fn(&'a Literal) -> Option<T>,
) -> Result<Vec<T>, RusticFramesError> {
    values
        .iter()
        .map(pick)
        .collect::<Option<_>>()
        .ok_or_else(mixed_kinds)
}

// The error of an `is_in` list mixing kinds (other than Int64 with Float64).
fn mixed_kinds() -> RusticFramesError {
    RusticFramesError::TypeMismatch(
        "is_in values must be of one kind (Int64 and Float64 may be mixed)".to_string(),
    )
}

// Evaluates `inner is null` (or `is not null` if `null` is false).
pub(super) fn evaluate_null(
    inner: &Expr,
    null: bool,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let s = inner.evaluate(df)?;
    if null { s.is_null() } else { s.is_not_null() }
}

// Evaluates `inner starts with prefix`.
pub(super) fn evaluate_starts_with(
    inner: &Expr,
    prefix: &str,
    df: &DataFrame,
) -> Result<Series, RusticFramesError> {
    let s = inner.evaluate(df)?;
    if s.dtype() != &DataType::Utf8 {
        return Err(RusticFramesError::TypeMismatch(format!(
            "starts_with needs strings, but '{}' is {}",
            s.name(),
            s.dtype()
        )));
    }
    let prefix = Scalar::new(StringArray::from(vec![prefix]));
    let mask = arrow::compute::kernels::comparison::starts_with(s.data(), &prefix)?;
    Ok(Series::new(s.name(), Arc::new(mask)))
}

// The type a number literal and a column of type `dtype` are combined in,
// or `None` if the literal is used as it is (not a number, or the column is
// not numeric). An `Int64` literal becomes the column's type (the caller
// checks that this loses nothing). A `Float64` literal never becomes an
// integer type: next to an integer column both sides are `Float64`, as in
// pandas.
fn coerced_type(value: &Literal, dtype: &DataType) -> Option<DataType> {
    let integer = crate::dtype::is_integer(dtype);
    let float = crate::dtype::is_float(dtype);
    match value {
        Literal::Int64(_) if integer || float => Some(dtype.clone()),
        Literal::Float64(_) if integer => Some(DataType::Float64),
        Literal::Float64(_) if float => Some(dtype.clone()),
        _ => None,
    }
}

// Whether `value` is a float literal next to a `Float32` column: it adopts
// the column's type by rounding to the nearest `f32`, whatever it loses
// (numpy 2's weak scalars).
fn is_weak_float(value: &Literal, dtype: &DataType) -> bool {
    matches!(value, Literal::Float64(_)) && dtype == &DataType::Float32
}

// `column` and the literal `value` (repeated to `len`) as two series of one
// type, following `coerced_type`.
fn literal_operands(
    column: Series,
    value: &Literal,
    len: usize,
) -> Result<(Series, Series), RusticFramesError> {
    let Some(dtype) = coerced_type(value, column.dtype()) else {
        return Ok((column, literal_series(value, None, len)?));
    };
    let literal = literal_series(value, Some(&dtype), len)?;
    if column.dtype() == &dtype {
        return Ok((column, literal));
    }
    let data = cast(column.data(), &dtype)?;
    Ok((column.derived(column.name(), data), literal))
}

// `left / right` as pandas' true division: two integer operands (of any
// widths) are divided as `Float64`, two other operands of different numeric
// types in their common type (a float one), and a zero divisor gives inf or
// NaN instead of an error. Other operands follow `Series::divide`.
fn true_divide(left: &Series, right: &Series) -> Result<Series, RusticFramesError> {
    let common = if left.dtype().is_integer() && right.dtype().is_integer() {
        Some(DataType::Float64)
    } else {
        common_numeric_type(left.dtype(), right.dtype())
    };
    let (left, right) = match common {
        Some(common) => (left.cast_to(&common)?, right.cast_to(&common)?),
        None => (left.clone(), right.clone()),
    };
    if left.len() == right.len() && left.dtype() == right.dtype() && left.dtype().is_floating() {
        let quotient = arrow::compute::kernels::numeric::div(left.data(), right.data())?;
        return Ok(left.derived(left.name(), quotient));
    }
    left.divide(&right)
}

// The literal repeated `len` times, converted to `target` if given.
fn literal_series(
    value: &Literal,
    target: Option<&DataType>,
    len: usize,
) -> Result<Series, RusticFramesError> {
    let data = match target {
        None => repeat(value, len),
        Some(dtype) => {
            let mismatch = || {
                RusticFramesError::TypeMismatch(format!(
                    "literal {} cannot be converted to {dtype} without losing information",
                    literal_display(value)
                ))
            };
            // Convert one value (and check it), then repeat the result.
            let one = cast(&repeat(value, 1), dtype).map_err(|_| mismatch())?;
            if !is_weak_float(value, dtype) && !round_trips(value, &one) {
                return Err(mismatch());
            }
            repeat_array(&one, len)?
        }
    };
    Ok(Series::new("literal", data))
}

// A one-element array repeated `len` times.
fn repeat_array(one: &ArrayRef, len: usize) -> Result<ArrayRef, RusticFramesError> {
    Ok(crate::dtype::with_primitive_type!(
        one.data_type(),
        number,
        |T| {
            let value = one.as_primitive::<T>().value(0);
            Arc::new(PrimitiveArray::<T>::from_value(value, len)) as ArrayRef
        },
        {
            let indices = arrow::array::UInt32Array::from(vec![0u32; len]);
            arrow::compute::take(one, &indices, None)?
        }
    ))
}

// Whether `converted` (one value, a conversion of `value`) converts back to
// exactly `value`. NaN counts as equal to itself.
fn round_trips(value: &Literal, converted: &ArrayRef) -> bool {
    match value {
        Literal::Int64(v) => cast(converted, &DataType::Int64).is_ok_and(|back| {
            let back = back.as_primitive::<Int64Type>();
            back.is_valid(0) && back.value(0) == *v
        }),
        Literal::Float64(v) => cast(converted, &DataType::Float64).is_ok_and(|back| {
            let back = back.as_primitive::<Float64Type>();
            back.is_valid(0) && (back.value(0) == *v || (v.is_nan() && back.value(0).is_nan()))
        }),
        _ => false,
    }
}

// An array holding `value` `len` times.
pub(super) fn repeat(value: &Literal, len: usize) -> ArrayRef {
    match value {
        Literal::Int64(v) => Arc::new(Int64Array::from(vec![*v; len])),
        Literal::Float64(v) => Arc::new(Float64Array::from(vec![*v; len])),
        Literal::Utf8(v) => Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
            v.as_str(),
            len,
        ))),
        Literal::Boolean(v) => Arc::new(BooleanArray::from(vec![*v; len])),
        Literal::Date32(v) => Arc::new(Date32Array::from(vec![*v; len])),
    }
}
