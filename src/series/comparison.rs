//! Comparison operations on `Series`.
//!
//! Generates element-wise boolean `Series` by comparing against a scalar value.
//! Results can be used directly as filter masks with [`crate::DataFrame::filter_by_mask`].
//!
//! Float comparisons follow IEEE and pandas: `-0.0 == 0.0`, and every comparison
//! with NaN is `false` except `!=`, which is `true` (so `NaN == NaN` is `false`).
//! Nulls stay null.
//!
//! The operands may be of two different numeric types, as in pandas: integers
//! of any types compare by exact value (a signed one with a `UInt64` too), a
//! `Float32` with an 8 or 16-bit integer compares in `Float32`, and any other
//! pair with a float in `Float64`, where integers above 2^53 are rounded. A
//! number and another kind of value are an error.
//!
//! Comparing with a null scalar, [`ScalarValue::Null`](crate::ScalarValue::Null)
//! or a scalar of any type whose value is null, follows pandas: `false` for
//! `==`, `<`, `<=`, `>` and `>=` and `true` for `!=` (null where the column
//! itself is null); [`CompareOptions`] gives Arrow's all-null result.

use crate::dtype::{common_numeric_type, is_float, is_integer, with_primitive_type};
use crate::error::RusticFramesError;
use crate::expr::BinaryOp;
use crate::kernels::cmp::{CmpElem, CmpOp};
use crate::kernels::{self, SimdLevel, simd_level};
use crate::series::Series;
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Datum, Scalar};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow::compute::cast;
use arrow::datatypes::*;
use arrow::error::ArrowError;
use std::sync::Arc;

/// Options for [`Series::compare_with`].
///
/// The defaults are pandas' behaviour; the other settings give Arrow's.
///
/// # Examples
///
/// ```
/// use rusticframes::{BinaryOp, CompareOptions, ScalarValue, Series};
///
/// let s = Series::from("x", vec![1i32, 2]);
/// // pandas: nothing equals a missing value, everything differs from it.
/// let eq = s.equal(ScalarValue::Null).unwrap();
/// assert_eq!(eq, Series::from("x", vec![false, false]));
/// // Arrow: comparing with a null gives null.
/// let arrow = CompareOptions::new().null_scalar_is_null(true);
/// let eq = s.compare_with(BinaryOp::Eq, ScalarValue::Null, arrow).unwrap();
/// assert_eq!(eq.data().null_count(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct CompareOptions {
    /// What a comparison with a null scalar gives: [`ScalarValue::Null`](crate::ScalarValue::Null) or a scalar of any type whose value is
    /// null (`Numeric::null_utf8()`, a null `Scalar<Int32Array>`, ...).
    /// `false` (the default, as in pandas): `false` for `==`, `<`,
    /// `<=`, `>` and `>=`, and `true` for `!=`, except where the column
    /// itself is null, which stays null. `true` (Arrow): null everywhere.
    pub null_scalar_is_null: bool,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl CompareOptions {
    /// The default options (pandas' behaviour); the same as
    /// [`CompareOptions::default`].
    #[must_use]
    pub const fn new() -> Self {
        CompareOptions {
            null_scalar_is_null: false,
        }
    }

    /// Sets [`CompareOptions::null_scalar_is_null`].
    #[must_use]
    pub const fn null_scalar_is_null(mut self, null_scalar_is_null: bool) -> Self {
        self.null_scalar_is_null = null_scalar_is_null;
        self
    }
}

/// The kernel operator of a comparison, or `None` for any other operator.
pub(crate) fn cmp_op(op: BinaryOp) -> Option<CmpOp> {
    Some(match op {
        BinaryOp::Eq => CmpOp::Eq,
        BinaryOp::NotEq => CmpOp::Ne,
        BinaryOp::Lt => CmpOp::Lt,
        BinaryOp::LtEq => CmpOp::Le,
        BinaryOp::Gt => CmpOp::Gt,
        BinaryOp::GtEq => CmpOp::Ge,
        _ => return None,
    })
}

type Kernel = fn(&dyn Datum, &dyn Datum) -> Result<BooleanArray, ArrowError>;

/// Compares `lhs` with `rhs`. Numeric and temporal columns whose values are
/// `i32`, `i64`, `f32` or `f64`, compared with a scalar or a column of the
/// same type and length, use the runtime-dispatched kernels
/// ([`kernels::cmp`](crate::kernels::cmp)). Dictionary and run-end encoded
/// floats are decoded first and use them too, since Arrow would order their
/// values in total order (`-0.0 < 0.0`, NaN equal to NaN) instead of
/// following IEEE and pandas. Operands of two different numeric types are
/// converted to one type first ([`promoted`]). Everything else (other types,
/// and mismatched types or lengths, which are errors) uses an Arrow kernel.
/// Nulls stay null.
pub(crate) fn compare(
    lhs: &Series,
    rhs: &dyn Datum,
    op: CmpOp,
) -> Result<BooleanArray, RusticFramesError> {
    compare_with_options(lhs, rhs, op, CompareOptions::new())
}

/// [`compare`] with [`CompareOptions`]. A null scalar (a scalar operand of
/// any type whose value is null) is not compared with anything: the result is `false`, or `true`
/// for `!=`, wherever the column is not null, and null where it is; with
/// `null_scalar_is_null`, null everywhere.
pub(crate) fn compare_with_options(
    lhs: &Series,
    rhs: &dyn Datum,
    op: CmpOp,
    options: CompareOptions,
) -> Result<BooleanArray, RusticFramesError> {
    let (right, is_scalar) = rhs.get();
    if is_scalar && right.logical_null_count() > 0 {
        let len = lhs.len();
        if options.null_scalar_is_null {
            return Ok(BooleanArray::new_null(len));
        }
        let value = matches!(op, CmpOp::Ne);
        let values = BooleanBuffer::collect_bool(len, |_| value);
        return Ok(BooleanArray::new(values, lhs.data().logical_nulls()));
    }
    let level = simd_level();
    let left: &dyn Array = lhs.data().as_ref();
    if let Some(mask) = kernel_compare(level, left, right, is_scalar, op) {
        return Ok(mask);
    }
    if let Some(value_type) = encoded_float(left.data_type(), right.data_type()) {
        let left = cast(left, value_type)?;
        let right = cast(right, value_type)?;
        // `None` only for different lengths: Arrow reports that below.
        if let Some(mask) = kernel_compare(level, &left, &right, is_scalar, op) {
            return Ok(mask);
        }
    }
    if let Some((left, right)) = promoted(lhs.data(), right, is_scalar)? {
        // Of one type now.
        let lhs = lhs.derived(lhs.name(), left);
        return if is_scalar {
            compare_with_options(&lhs, &Scalar::new(right), op, options)
        } else {
            compare_with_options(&lhs, &right, op, options)
        };
    }
    use arrow::compute::kernels::cmp;
    let kernel: Kernel = match op {
        CmpOp::Eq => cmp::eq,
        CmpOp::Ne => cmp::neq,
        CmpOp::Lt => cmp::lt,
        CmpOp::Le => cmp::lt_eq,
        CmpOp::Gt => cmp::gt,
        CmpOp::Ge => cmp::gt_eq,
    };
    Ok(kernel(&left, rhs)?)
}

// Operands of two different numeric types converted to one in which they
// compare as in pandas, or `None` for any other pair of types. That is their
// common type, except that integers compare by exact value: a signed integer
// and a `UInt64`, whose common type is `Float64`, meet in a decimal that
// holds both. An integer scalar that fits the column's type is converted to
// it instead, with the same result and without converting the column.
fn promoted(
    left: &ArrayRef,
    right: &dyn Array,
    is_scalar: bool,
) -> Result<Option<(ArrayRef, ArrayRef)>, RusticFramesError> {
    let (l, r) = (left.data_type(), right.data_type());
    if l == r {
        return Ok(None);
    }
    let Some(mut common) = common_numeric_type(l, r) else {
        return Ok(None);
    };
    if is_integer(l) && is_integer(r) {
        if is_scalar {
            // Null if the value does not fit.
            let narrowed = cast(right, l)?;
            if narrowed.null_count() == 0 {
                return Ok(Some((left.clone(), narrowed)));
            }
        }
        if is_float(&common) {
            common = DataType::Decimal128(20, 0);
        }
    }
    Ok(Some((cast(left, &common)?, cast(right, &common)?)))
}

// The float type behind both operands when at least one of them is
// dictionary or run-end encoded and they hold the same values type.
fn encoded_float<'a>(left: &'a DataType, right: &'a DataType) -> Option<&'a DataType> {
    fn values(dtype: &DataType) -> &DataType {
        match dtype {
            DataType::Dictionary(_, values) => values,
            DataType::RunEndEncoded(_, values) => values.data_type(),
            other => other,
        }
    }
    let (l, r) = (values(left), values(right));
    let encoded = l != left || r != right;
    (encoded && l == r && is_float(l)).then_some(l)
}

// `lhs op rhs` with the comparison kernels, or `None` when they do not
// apply. The null buffer is Arrow's: none when no input has a null, the
// column's (or the union of both columns') otherwise. A scalar is not null:
// `compare_with_options` has already answered for a null one.
fn kernel_compare(
    level: SimdLevel,
    left: &dyn Array,
    right: &dyn Array,
    is_scalar: bool,
    op: CmpOp,
) -> Option<BooleanArray> {
    if left.data_type() != right.data_type() || (!is_scalar && left.len() != right.len()) {
        return None;
    }
    type Run = fn(SimdLevel, CmpOp, &dyn Array, &dyn Array, bool) -> BooleanArray;
    let run: Run = match left.data_type() {
        DataType::Int32 => run::<Int32Type>,
        DataType::Int64 => run::<Int64Type>,
        DataType::Time32(TimeUnit::Second) => run::<Time32SecondType>,
        DataType::Time32(TimeUnit::Millisecond) => run::<Time32MillisecondType>,
        DataType::Time64(TimeUnit::Microsecond) => run::<Time64MicrosecondType>,
        DataType::Time64(TimeUnit::Nanosecond) => run::<Time64NanosecondType>,
        DataType::Duration(TimeUnit::Second) => run::<DurationSecondType>,
        DataType::Duration(TimeUnit::Millisecond) => run::<DurationMillisecondType>,
        DataType::Duration(TimeUnit::Microsecond) => run::<DurationMicrosecondType>,
        DataType::Duration(TimeUnit::Nanosecond) => run::<DurationNanosecondType>,
        // The kernels have no variant for the narrower or unsigned integers.
        dtype => with_primitive_type!(dtype, float | temporal, |T| run::<T>, return None),
    };
    Some(run(level, op, left, right, is_scalar))
}

// `kernel_compare` for one primitive type (`left` and `right` both of it).
fn run<T: ArrowPrimitiveType>(
    level: SimdLevel,
    op: CmpOp,
    left: &dyn Array,
    right: &dyn Array,
    is_scalar: bool,
) -> BooleanArray
where
    T::Native: CmpElem,
{
    let (l, r) = (left.as_primitive::<T>(), right.as_primitive::<T>());
    let l_nulls = l.nulls().filter(|n| n.null_count() > 0);
    let (words, nulls) = if is_scalar {
        debug_assert!(r.is_valid(0), "null scalars are answered earlier");
        let words = kernels::cmp::scalar(level, op, l.values(), r.value(0));
        (words, l_nulls.cloned())
    } else {
        let r_nulls = r.nulls().filter(|n| n.null_count() > 0);
        let words = kernels::cmp::pair(level, op, l.values(), r.values());
        (words, NullBuffer::union(l_nulls, r_nulls))
    };
    let values = BooleanBuffer::new(Buffer::from_vec(words), 0, l.len());
    BooleanArray::new(values, nulls)
}

// The `Series` method of one comparison operator.
macro_rules! impl_comparison_op {
    ($func_name:ident, $op:ident, $doc:expr) => {
        #[doc = $doc]
        pub fn $func_name(
            &self,
            value: impl crate::IntoDatum,
        ) -> Result<Series, RusticFramesError> {
            let mask = compare(self, &value.into_datum(), CmpOp::$op)?;
            Ok(Series::new(self.name(), Arc::new(mask)))
        }
    };
}

impl Series {
    /// Compares with `value` using the comparison `op` (`Eq`, `NotEq`, `Lt`,
    /// `LtEq`, `Gt` or `GtEq`; any other operator is an error) and
    /// [`CompareOptions`]. With the default options it is the method of the
    /// same operator ([`Series::equal`], [`Series::less_than`], ...). A null
    /// scalar ([`ScalarValue::Null`](crate::ScalarValue::Null), or a scalar
    /// of any type whose value is null) gives pandas' result unless
    /// [`CompareOptions::null_scalar_is_null`] is set.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{BinaryOp, CompareOptions, ScalarValue, Series};
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3]);
    /// let ne = s
    ///     .compare_with(BinaryOp::NotEq, ScalarValue::Null, CompareOptions::new())
    ///     .unwrap();
    /// assert_eq!(ne, Series::from("x", vec![true, true, true]));
    /// ```
    pub fn compare_with(
        &self,
        op: crate::BinaryOp,
        value: impl crate::IntoDatum,
        options: CompareOptions,
    ) -> Result<Series, RusticFramesError> {
        let op = cmp_op(op).ok_or_else(|| {
            RusticFramesError::OperationNotSupported(format!("{op:?} is not a comparison"))
        })?;
        let mask = compare_with_options(self, &value.into_datum(), op, options)?;
        Ok(Series::new(self.name(), Arc::new(mask)))
    }

    impl_comparison_op!(
        greater_than,
        Gt,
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
        Lt,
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
        Eq,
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
        Ne,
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
        Ge,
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
        Le,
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
