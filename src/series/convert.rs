//! Conversions into series and comparison values: [`IntoDatum`] and
//! [`IntoSeries`].

use super::Series;
use std::sync::Arc;

/// Converts a comparison value into an Arrow [`arrow::array::Datum`].
///
/// Implemented for the Arrow types that comparison kernels accept natively
/// (scalars built with [`crate::Numeric`], array references), plus textual
/// values (`&str` and `String`), which Arrow's `Datum` does not accept.
///
/// # Examples
///
/// ```
/// use rusticframes::{Series, IntoDatum};
///
/// let s = Series::from("name", vec!["alice", "bob"]);
/// let mask = s.equal("bob").unwrap();
/// assert_eq!(mask.len(), 2);
/// ```
pub trait IntoDatum {
    /// The concrete [`arrow::array::Datum`] type produced by this value.
    type Datum: arrow::array::Datum;

    /// Converts `self` into an Arrow datum.
    fn into_datum(self) -> Self::Datum;
}

impl<A: arrow::array::Array> IntoDatum for arrow::array::Scalar<A> {
    type Datum = arrow::array::Scalar<A>;

    fn into_datum(self) -> Self::Datum {
        self
    }
}

impl IntoDatum for arrow::array::ArrayRef {
    type Datum = arrow::array::ArrayRef;

    fn into_datum(self) -> Self::Datum {
        self
    }
}

impl<'a> IntoDatum for &'a dyn arrow::array::Array {
    type Datum = &'a dyn arrow::array::Array;

    fn into_datum(self) -> Self::Datum {
        self
    }
}

impl<'a> IntoDatum for &'a arrow::array::ArrayRef {
    type Datum = &'a arrow::array::ArrayRef;

    fn into_datum(self) -> Self::Datum {
        self
    }
}

impl IntoDatum for &str {
    type Datum = arrow::array::Scalar<arrow::array::StringArray>;

    fn into_datum(self) -> Self::Datum {
        arrow::array::Scalar::new(arrow::array::StringArray::from(vec![Some(self)]))
    }
}

impl IntoDatum for String {
    type Datum = arrow::array::Scalar<arrow::array::StringArray>;

    fn into_datum(self) -> Self::Datum {
        arrow::array::Scalar::new(arrow::array::StringArray::from(vec![Some(self.as_str())]))
    }
}

/// Trait for converting a `Vec<T>` into a named `Series`.
///
/// Implemented for all common Rust types (`i8`-`i64`, `u8`-`u64`, `f32`, `f64`,
/// `bool`, `&str`, `String`) and the `Option` variants of all but `String`.
/// Uses the `impl_into_series!` macro for every type but `String`.
///
/// # Examples
///
/// ```
/// use rusticframes::IntoSeries;
///
/// let s = vec![1i32, 2, 3].into_series("nums");
/// assert_eq!(s.name(), "nums");
/// assert_eq!(s.len(), 3);
/// ```
pub trait IntoSeries {
    /// Consumes the vector, returning a `Series` with the given name.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::IntoSeries;
    ///
    /// let s = vec![1.0, 2.0, 3.0].into_series("values");
    /// assert_eq!(s.len(), 3);
    /// ```
    fn into_series(self, name: &str) -> Series;
}

impl IntoSeries for Vec<String> {
    fn into_series(self, name: &str) -> Series {
        let array = arrow::array::StringArray::from(self);
        Series::new(name, Arc::new(array))
    }
}

macro_rules! impl_into_series {
    ($T:ty, $A:ty) => {
        impl IntoSeries for Vec<$T> {
            fn into_series(self, name: &str) -> Series {
                let array = <$A>::from(self);
                Series::new(name, Arc::new(array))
            }
        }
        impl IntoSeries for Vec<Option<$T>> {
            fn into_series(self, name: &str) -> Series {
                let array = <$A>::from(self);
                Series::new(name, Arc::new(array))
            }
        }
    };
}

impl_into_series!(&str, arrow::array::StringArray);
impl_into_series!(bool, arrow::array::BooleanArray);
impl_into_series!(i8, arrow::array::Int8Array);
impl_into_series!(i16, arrow::array::Int16Array);
impl_into_series!(i32, arrow::array::Int32Array);
impl_into_series!(i64, arrow::array::Int64Array);
impl_into_series!(u8, arrow::array::UInt8Array);
impl_into_series!(u16, arrow::array::UInt16Array);
impl_into_series!(u32, arrow::array::UInt32Array);
impl_into_series!(u64, arrow::array::UInt64Array);
impl_into_series!(f32, arrow::array::Float32Array);
impl_into_series!(f64, arrow::array::Float64Array);
