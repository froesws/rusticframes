//! Series module
//!
//! A series is a named, strongly-typed column of data.
//!
//! A `Series` is the primary unit of data in this crate. It is a wrapper
//! around an [`ArrayRef`] from the `arrow-rs` crate, which allows it to
//! efficiently hold data of different types (like `i32`, `&str`, etc.).
//!
//! ## Date formatting
//!
//! Date32, Date64, and Timestamp columns are displayed using a format string
//! stored in the `date_format` field. Supported tokens:
//!   - `YYYY` / `YY` — year (4-digit / 2-digit)
//!   - `MM` — month (01–12)
//!   - `DD` — day (01–31)
//!   - `HH` — hour (00–23)
//!   - `mm` — minute (00–59)
//!   - `ss` — second (00–59)
//!
//! Default formats: `YYYY-MM-DD` for Date32, `YYYY-MM-DD HH:mm:ss` for
//! Date64 and Timestamp. The default assumes UTC — no timezone conversion
//! is performed.
//!
//! ## Calendar conversions
//!
//! Date conversions use Howard Hinnant's O(1) `civil_from_days` algorithm
//! (<https://howardhinnant.github.io/date_algorithms.html>). The constants
//! represent:
//!   - 719468 — days from 0000-03-01 to Unix epoch (1970-01-01) in the
//!     proleptic Gregorian calendar
//!   - 146097 — days in a 400-year Gregorian cycle (400 * 365 + 97 leap days)
//!   - 1460   — days in a 4-year cycle (4 * 365 + 1 leap day)
//!   - 36524  — days in a 100-year cycle (100 * 365 + 24 leap days)
//!   - 146096 — days in a 400-year cycle minus 1 (used in negative-era math)
//!
//! For a professional-grade library, consider using [polars](https://www.pola.rs/).
//! For more information on Apache Arrow, visit [arrow-rs](https://arrow.apache.org/).
//!
//! MIT License
//!
//! Copyright (c) \[2025\] \[William Froes]
//! Project: \[rusticframes\]
//! Developed at: \[Uergs -- Universidade Estadual do Rio Grande do Sul\]
use crate::RusticFramesError;
use crate::calendar::{civil_from_days, days_from_civil, days_in_month};
use arrow::array::{Array, ArrayAccessor, ArrayRef};
use arrow::datatypes::DataType;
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

macro_rules! impl_comparison_op {
    ($func_name:ident, $op:ident, $doc:expr) => {
        #[doc = $doc]
        pub fn $func_name(
            &self,
            value: impl crate::IntoDatum,
        ) -> Result<Series, RusticFramesError> {
            let datum = value.into_datum();
            let mask =
                crate::series::comparison::compare(self, &datum, crate::kernels::cmp::CmpOp::$op)?;
            Ok(Series::new(self.name(), std::sync::Arc::new(mask)))
        }
    };
}

pub mod aggregation;
pub mod arithmetic;
pub mod comparison;
pub mod mask;
pub mod membership;
pub mod null_utils;

#[cfg(test)]
mod comparison_tests;
#[cfg(test)]
mod unit_test;

/// A named, strongly-typed column of data backed by an Apache Arrow array.
///
/// `Series` is the foundational data structure in RusticFrames. It wraps an
/// [`ArrayRef`] from the `arrow-rs` crate, providing type-safe access
/// and a rich set of transformation, comparison, arithmetic, null-handling,
/// and aggregation operations.
///
/// # Examples
///
/// ```
/// use rusticframes::Series;
///
/// let s = Series::from("age", vec![25i32, 30, 35]);
/// assert_eq!(s.len(), 3);
/// assert_eq!(s.name(), "age");
/// ```
#[derive(Debug, Clone)]
pub struct Series {
    name: String,
    data: ArrayRef,
    pub(crate) date_format: Option<String>,
}

impl PartialEq for Series {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.data.as_ref().eq(other.data.as_ref())
    }
}

/// Days since the Unix epoch for (year, month, day).
///
/// Returns a [`RusticFramesError::TypeMismatch`] when the date does not fit
/// in the `Date32` domain (i32 epoch days).
pub(crate) fn ymd_to_epoch_days(
    year: i64,
    month: u32,
    day: u32,
) -> Result<i32, crate::error::RusticFramesError> {
    i32::try_from(days_from_civil(year, month, day)).map_err(|_| {
        crate::error::RusticFramesError::TypeMismatch(format!(
            "date {}-{:02}-{:02} is out of range for Date32",
            year, month, day
        ))
    })
}

// Formats a date/time value by replacing the tokens of a format string in a
// single pass. Tokens are fixed-width ASCII, so the format is scanned once
// and each field is written directly into one output buffer (the previous
// chained .replace() approach allocated a new String per token).
fn format_date(ymd: (i64, u32, u32), ms_of_day: u32, fmt: &str) -> String {
    use std::fmt::Write;

    let (y, m, d) = ymd;
    let h = ms_of_day / 3_600_000;
    let min = (ms_of_day % 3_600_000) / 60_000;
    let s = (ms_of_day % 60_000) / 1_000;
    let mut out = String::with_capacity(fmt.len() + 16);
    let mut i = 0;
    while i < fmt.len() {
        let rest = &fmt[i..];
        if rest.starts_with("YYYY") {
            let _ = write!(out, "{:04}", y);
            i += 4;
        } else if rest.starts_with("YY") {
            let _ = write!(out, "{:02}", y % 100);
            i += 2;
        } else if rest.starts_with("MM") {
            let _ = write!(out, "{:02}", m);
            i += 2;
        } else if rest.starts_with("DD") {
            let _ = write!(out, "{:02}", d);
            i += 2;
        } else if rest.starts_with("HH") {
            let _ = write!(out, "{:02}", h);
            i += 2;
        } else if rest.starts_with("mm") {
            let _ = write!(out, "{:02}", min);
            i += 2;
        } else if rest.starts_with("ss") {
            let _ = write!(out, "{:02}", s);
            i += 2;
        } else {
            let ch = rest.chars().next().expect("i is within fmt.len()");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

// Formats a millisecond count since the epoch (floor division, so instants
// before 1970 keep their time of day) as a Date64/Timestamp value.
fn format_ms(ms: i64, date_format: Option<&str>) -> String {
    let days = ms.div_euclid(86_400_000);
    let ms_of_day = ms.rem_euclid(86_400_000) as u32;
    let fmt = date_format.unwrap_or("YYYY-MM-DD HH:mm:ss");
    format_date(civil_from_days(days), ms_of_day, fmt)
}

// Passes `f(value)` for each of `indices` to `sink`, or "null" for nulls.
fn push_each<A: ArrayAccessor>(
    arr: A,
    indices: &[usize],
    sink: &mut impl FnMut(String),
    f: impl Fn(A::Item) -> String,
) {
    for &i in indices {
        sink(if arr.is_null(i) {
            "null".to_string()
        } else {
            f(arr.value(i))
        });
    }
}

impl Series {
    /// Creates a new `Series` from an Arrow array reference.
    ///
    /// Prefer [`Series::from`] for constructing from Rust `Vec<T>` values.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3]);
    /// assert_eq!(s.len(), 3);
    /// ```
    pub fn new(name: impl Into<String>, data: ArrayRef) -> Self {
        Series {
            name: name.into(),
            data,
            date_format: None,
        }
    }

    /// Rebuilds this `Series` around a new array, preserving the name and
    /// any custom date format.
    pub(crate) fn with_data(&self, data: ArrayRef) -> Self {
        Series {
            name: self.name.clone(),
            data,
            date_format: self.date_format.clone(),
        }
    }

    /// Rebuilds this `Series` with a new name and array, preserving any
    /// custom date format.
    pub(crate) fn derived(&self, name: impl Into<String>, data: ArrayRef) -> Self {
        Series {
            name: name.into(),
            data,
            date_format: self.date_format.clone(),
        }
    }

    /// Creates a `Series` from a `Vec<T>` and a column name.
    ///
    /// Convenience constructor using the [`IntoSeries`] trait. Supports all
    /// integer, float, bool, `&str`, and `String` vectors (including `Option` variants).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("score", vec![10.0, 20.5, 15.0]);
    /// assert_eq!(s.len(), 3);
    /// ```
    pub fn from<T>(name: &str, data: Vec<T>) -> Series
    where
        T: 'static,
        Vec<T>: IntoSeries,
    {
        data.into_series(name)
    }

    /// Creates a `Date32` series from days since Unix epoch (1970-01-01).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let dates = Series::from_date32("epoch_days", vec![19701, 19702, 19703]);
    /// assert_eq!(dates.len(), 3);
    /// ```
    pub fn from_date32(name: &str, days_since_epoch: Vec<i32>) -> Series {
        Series {
            name: name.to_string(),
            data: Arc::new(arrow::array::Date32Array::from(days_since_epoch)),
            date_format: None,
        }
    }

    /// Creates a `Date64` series from milliseconds since Unix epoch.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let dates = Series::from_date64("epoch_ms", vec![1700000000000i64, 1700000086400000]);
    /// assert_eq!(dates.len(), 2);
    /// ```
    pub fn from_date64(name: &str, ms_since_epoch: Vec<i64>) -> Series {
        Series {
            name: name.to_string(),
            data: Arc::new(arrow::array::Date64Array::from(ms_since_epoch)),
            date_format: None,
        }
    }

    /// Creates a timestamp-without-timezone (`Timestamp(Millisecond)`) series.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let ts = Series::from_timestamp_ms("stamps", vec![1700000000000i64, 1700000086400000]);
    /// assert_eq!(ts.len(), 2);
    /// ```
    pub fn from_timestamp_ms(name: &str, ms_since_epoch: Vec<i64>) -> Series {
        Series {
            name: name.to_string(),
            data: Arc::new(arrow::array::TimestampMillisecondArray::from(
                ms_since_epoch,
            )),
            date_format: None,
        }
    }

    /// Returns the column name of this `Series`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("temperature", vec![22.5, 23.0]);
    /// assert_eq!(s.name(), "temperature");
    /// ```
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns a reference to the underlying Arrow array.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    /// use arrow::datatypes::DataType;
    ///
    /// let s = Series::from("x", vec![1i32, 2]);
    /// assert_eq!(*s.dtype(), DataType::Int32);
    /// ```
    #[inline]
    pub fn data(&self) -> &ArrayRef {
        &self.data
    }

    /// Returns the Arrow data type of this column.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    /// use arrow::datatypes::DataType;
    ///
    /// let s = Series::from("val", vec![1.0, 2.0]);
    /// assert_eq!(*s.dtype(), DataType::Float64);
    /// ```
    #[inline]
    pub fn dtype(&self) -> &DataType {
        self.data.data_type()
    }

    /// Returns the number of elements (including nulls).
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3, 4, 5]);
    /// assert_eq!(s.len(), 5);
    /// ```
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the `Series` contains zero elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    /// use std::sync::Arc;
    /// use arrow::array::Int32Array;
    ///
    /// let s = Series::new("empty", Arc::new(Int32Array::from(Vec::<i32>::new())));
    /// assert!(s.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attempts to downcast the internal array to a concrete Arrow array type.
    ///
    /// Returns `Some(&T)` on success, `None` if the type does not match.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let s = Series::from("x", vec![1i32, 2, 3]);
    /// let arr = s.as_primitive::<arrow::array::Int32Array>().unwrap();
    /// assert_eq!(arr.value(0), 1);
    /// ```
    pub fn as_primitive<T>(&self) -> Option<&T>
    where
        T: 'static,
    {
        self.data.as_any().downcast_ref::<T>()
    }

    /// The data as the concrete array type `A`, or a `TypeMismatch` naming
    /// `A` when the series holds another type.
    pub(crate) fn downcast<A: Array + 'static>(&self) -> Result<&A, RusticFramesError> {
        self.data
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| crate::expected_array(std::any::type_name::<A>()))
    }

    /// The data as a `PrimitiveArray<T>`, or the `TypeMismatch` of
    /// [`Series::downcast`].
    pub(crate) fn primitive<T: arrow::datatypes::ArrowPrimitiveType>(
        &self,
    ) -> Result<&arrow::array::PrimitiveArray<T>, RusticFramesError> {
        self.downcast::<arrow::array::PrimitiveArray<T>>()
    }

    /// Sets a custom date format for display. Returns a new `Series`.
    ///
    /// Tokens: `YYYY` (year), `YY` (2-digit year), `MM` (month), `DD` (day),
    /// `HH` (24h hour), `mm` (minute), `ss` (second).
    ///
    /// Default: `YYYY-MM-DD` for Date32, `YYYY-MM-DD HH:mm:ss` for
    /// Date64 and Timestamp.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let dates = Series::from_date32("d", vec![19701])
    ///     .with_date_format("DD/MM/YYYY");
    /// assert_eq!(dates.value_at(0).unwrap(), "10/12/2023");
    /// ```
    #[must_use]
    pub fn with_date_format(&self, format: &str) -> Self {
        Series {
            name: self.name.clone(),
            data: self.data.clone(),
            date_format: Some(format.to_string()),
        }
    }

    /// Returns `true` if the `Series` holds date or timestamp data.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let d = Series::from_date32("d", vec![19701]);
    /// assert!(d.is_date());
    /// ```
    pub fn is_date(&self) -> bool {
        matches!(
            self.dtype(),
            DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _)
        )
    }

    /// Parses a `Utf8` string column into a `Date32` column using the
    /// given format. Supported tokens: `YYYY`, `MM`, `DD`. Returns an
    /// error if any value cannot be parsed.
    ///
    /// Primarily useful for converting date strings loaded from CSV.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::Series;
    ///
    /// let strings = Series::from("dates", vec!["2023-12-10", "2024-01-15"]);
    /// let dates = strings.try_into_date32("YYYY-MM-DD").unwrap();
    /// assert_eq!(dates.len(), 2);
    /// assert!(dates.is_date());
    /// assert_eq!(dates.value_at(0).unwrap(), "2023-12-10");
    /// ```
    pub fn try_into_date32(&self, date_format: &str) -> Result<Series, RusticFramesError> {
        let arr = self
            .data
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .ok_or_else(|| {
                RusticFramesError::TypeMismatch(
                    "try_into_date32 requires a Utf8 column".to_string(),
                )
            })?;

        let y_pos = date_format.find("YYYY").ok_or_else(|| {
            RusticFramesError::InvalidSchema("format must contain YYYY".to_string())
        })?;
        let m_pos = date_format.find("MM").ok_or_else(|| {
            RusticFramesError::InvalidSchema("format must contain MM".to_string())
        })?;
        let d_pos = date_format.find("DD").ok_or_else(|| {
            RusticFramesError::InvalidSchema("format must contain DD".to_string())
        })?;

        let mut builder = arrow::array::Date32Builder::with_capacity(self.len());
        for i in 0..self.len() {
            if arr.is_null(i) {
                builder.append_null();
                continue;
            }
            let s = arr.value(i);
            if y_pos + 4 > s.len() || m_pos + 2 > s.len() || d_pos + 2 > s.len() {
                return Err(RusticFramesError::TypeMismatch(format!(
                    "date string '{}' too short for format '{}'",
                    s, date_format
                )));
            }
            let year: i32 = s
                .get(y_pos..y_pos + 4)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| {
                    RusticFramesError::TypeMismatch(format!("invalid year in '{}'", s))
                })?;
            let month: u32 = s
                .get(m_pos..m_pos + 2)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| {
                    RusticFramesError::TypeMismatch(format!("invalid month in '{}'", s))
                })?;
            let day: u32 = s
                .get(d_pos..d_pos + 2)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| {
                    RusticFramesError::TypeMismatch(format!("invalid day in '{}'", s))
                })?;
            if !(1..=12).contains(&month) {
                return Err(RusticFramesError::TypeMismatch(format!(
                    "month {} out of range in '{}'",
                    month, s
                )));
            }
            if !(1..=31).contains(&day) {
                return Err(RusticFramesError::TypeMismatch(format!(
                    "day {} out of range in '{}'",
                    day, s
                )));
            }
            if day > days_in_month(i64::from(year), month) {
                return Err(RusticFramesError::TypeMismatch(format!(
                    "day {} is not valid for month {} of year {} in '{}'",
                    day, month, year, s
                )));
            }

            let epoch_days = ymd_to_epoch_days(year as i64, month, day)?;
            builder.append_value(epoch_days);
        }
        Ok(Series::new(
            format!("{}_date32", self.name()),
            Arc::new(builder.finish()),
        ))
    }

    // The string form of the value at `index`.
    pub(crate) fn value_to_string(&self, index: usize) -> String {
        let mut value = String::new();
        self.format_each(&[index], &mut |s| value = s);
        value
    }

    // The data as `A`; callers match on the dtype first, so this cannot fail.
    fn typed<A: Array + 'static>(&self) -> &A {
        self.downcast::<A>()
            .expect("format_values: dtype checked by the match")
    }

    /// Formats the values at `indices` into strings, nulls as "null". The
    /// dtype is dispatched once per call, not once per cell.
    pub(crate) fn format_values(&self, indices: &[usize]) -> Vec<String> {
        let mut out = Vec::with_capacity(indices.len());
        self.format_each(indices, &mut |s| out.push(s));
        out
    }

    // Formats the values at `indices` one by one into `sink`; the shared
    // per-dtype logic behind `format_values` and `value_to_string`.
    fn format_each(&self, indices: &[usize], sink: &mut impl FnMut(String)) {
        use arrow::array::{
            BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int8Array,
            Int16Array, Int32Array, Int64Array, StringArray, TimestampMicrosecondArray,
            TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
            UInt16Array, UInt32Array, UInt64Array,
        };
        use arrow::datatypes::TimeUnit;
        let fmt = self.date_format.as_deref();
        match self.dtype() {
            DataType::Int8 => {
                push_each(self.typed::<Int8Array>(), indices, sink, |v| v.to_string())
            }
            DataType::Int16 => {
                push_each(self.typed::<Int16Array>(), indices, sink, |v| v.to_string())
            }
            DataType::Int32 => {
                push_each(self.typed::<Int32Array>(), indices, sink, |v| v.to_string())
            }
            DataType::Int64 => {
                push_each(self.typed::<Int64Array>(), indices, sink, |v| v.to_string())
            }
            DataType::UInt8 => {
                push_each(self.typed::<UInt8Array>(), indices, sink, |v| v.to_string())
            }
            DataType::UInt16 => push_each(self.typed::<UInt16Array>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::UInt32 => push_each(self.typed::<UInt32Array>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::UInt64 => push_each(self.typed::<UInt64Array>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Float32 => push_each(self.typed::<Float32Array>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Float64 => push_each(self.typed::<Float64Array>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Boolean => push_each(self.typed::<BooleanArray>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Utf8 => push_each(self.typed::<StringArray>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Date32 => push_each(self.typed::<Date32Array>(), indices, sink, |days| {
                format_date(
                    civil_from_days(i64::from(days)),
                    0,
                    fmt.unwrap_or("YYYY-MM-DD"),
                )
            }),
            DataType::Date64 => push_each(self.typed::<Date64Array>(), indices, sink, |ms| {
                format_ms(ms, fmt)
            }),
            DataType::Timestamp(TimeUnit::Second, _) => {
                push_each(self.typed::<TimestampSecondArray>(), indices, sink, |v| {
                    format_ms(v.saturating_mul(1000), fmt)
                })
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => push_each(
                self.typed::<TimestampMillisecondArray>(),
                indices,
                sink,
                |v| format_ms(v, fmt),
            ),
            DataType::Timestamp(TimeUnit::Microsecond, _) => push_each(
                self.typed::<TimestampMicrosecondArray>(),
                indices,
                sink,
                |v| format_ms(v.div_euclid(1000), fmt),
            ),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => push_each(
                self.typed::<TimestampNanosecondArray>(),
                indices,
                sink,
                |v| format_ms(v.div_euclid(1_000_000), fmt),
            ),
            other => {
                for &i in indices {
                    sink(if self.data.is_null(i) {
                        "null".to_string()
                    } else {
                        format!("Unsupported type: {:?}", other)
                    });
                }
            }
        }
    }
}

/// Trait for converting a `Vec<T>` into a named `Series`.
///
/// Implemented for all common Rust types (`i8`-`i64`, `u8`-`u64`, `f32`, `f64`,
/// `bool`, `&str`, `String`) and their `Option` variants. Uses the
/// `impl_into_series_for_numerics!` macro for numeric types.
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

impl IntoSeries for Vec<&str> {
    fn into_series(self, name: &str) -> Series {
        let array = arrow::array::StringArray::from(self);
        Series::new(name, Arc::new(array))
    }
}

impl IntoSeries for Vec<Option<&str>> {
    fn into_series(self, name: &str) -> Series {
        let array = arrow::array::StringArray::from(self);
        Series::new(name, Arc::new(array))
    }
}

impl IntoSeries for Vec<String> {
    fn into_series(self, name: &str) -> Series {
        let array = arrow::array::StringArray::from(self);
        Series::new(name, Arc::new(array))
    }
}

macro_rules! impl_into_series_for_numerics {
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

impl_into_series_for_numerics!(bool, arrow::array::BooleanArray);
impl_into_series_for_numerics!(i8, arrow::array::Int8Array);
impl_into_series_for_numerics!(i16, arrow::array::Int16Array);
impl_into_series_for_numerics!(i32, arrow::array::Int32Array);
impl_into_series_for_numerics!(i64, arrow::array::Int64Array);
impl_into_series_for_numerics!(u8, arrow::array::UInt8Array);
impl_into_series_for_numerics!(u16, arrow::array::UInt16Array);
impl_into_series_for_numerics!(u32, arrow::array::UInt32Array);
impl_into_series_for_numerics!(u64, arrow::array::UInt64Array);
impl_into_series_for_numerics!(f32, arrow::array::Float32Array);
impl_into_series_for_numerics!(f64, arrow::array::Float64Array);

impl std::fmt::Display for Series {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Number of rows shown at the top and bottom when truncating.
        const HEAD: usize = 5;
        const TAIL: usize = 5;
        let len = self.len();

        // Only display up to HEAD + TAIL rows. If the Series has more,
        // we show the first HEAD and last TAIL with an ellipsis in between.
        let display_indices: Vec<usize> = if len > HEAD + TAIL {
            (0..HEAD).chain(len - TAIL..len).collect()
        } else {
            (0..len).collect()
        };
        let values_to_display = self.format_values(&display_indices);

        // Index width = number of digits in the largest index (len - 1).
        let index_width = len.saturating_sub(1).to_string().len();

        let data_width = values_to_display
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0)
            .max(self.name().chars().count());

        // Box-drawing Unicode characters produce a bordered table.
        writeln!(f, "┌─{:─<index_width$}─┬─{:─<data_width$}─┐", "", "")?;
        writeln!(f, "│ {:>index_width$} │ {:^data_width$} │", "", self.name())?;
        writeln!(f, "├─{:─<index_width$}─┼─{:─<data_width$}─┤", "", "")?;

        if len > HEAD + TAIL {
            for (i, item) in values_to_display.iter().enumerate().take(HEAD) {
                writeln!(f, "│ {:>index_width$} │ {:<data_width$} │", i, item)?;
            }
            writeln!(f, "│ {:^index_width$} │ {:^data_width$} │", "...", "...")?;
            for i in 0..TAIL {
                let original_index = len - TAIL + i;
                let value_index = HEAD + i;
                writeln!(
                    f,
                    "│ {:>index_width$} │ {:<data_width$} │",
                    original_index, values_to_display[value_index]
                )?;
            }
        } else {
            // All rows fit: render every row without truncation.
            for (i, item) in values_to_display.iter().enumerate() {
                writeln!(f, "│ {:>index_width$} │ {:<data_width$} │", i, item)?;
            }
        }

        writeln!(f, "└─{:─<index_width$}─┴─{:─<data_width$}─┘", "", "")?;
        write!(f, "DataType: {:?}", self.dtype())?;

        Ok(())
    }
}
