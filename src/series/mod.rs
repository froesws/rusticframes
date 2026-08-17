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
use arrow::array::{Array, ArrayRef};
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
    ($func_name:ident, $kernel:path, $doc:expr) => {
        #[doc = $doc]
        pub fn $func_name(
            &self,
            value: impl crate::IntoDatum,
        ) -> Result<Series, RusticFramesError> {
            let datum = value.into_datum();
            let lhs: &dyn arrow::array::Array = self.data.as_ref();
            let boolean_array = $kernel(&lhs, &datum)?;
            Ok(Series::new(self.name(), std::sync::Arc::new(boolean_array)))
        }
    };
}

pub mod aggregation;
pub mod arithmetic;
pub mod comparison;
pub mod null_utils;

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

/// Converts days since Unix epoch (1970-01-01) to (year, month, day) in the
/// proleptic Gregorian calendar. Uses Howard Hinnant's `civil_from_days`
/// algorithm — O(1) time, no loops, no precomputed tables.
///
/// The calculation uses a March-based year internally (month 3 = March, month 14 =
/// February of the next year) to handle leap-day adjustment cleanly. The
/// `if m <= 2 { y + 1 }` adjustment at the end maps back to January-based years.
///
/// # Steps
/// 1. Shift epoch so 0000-03-01 is day 0 (add 719468).
/// 2. Compute the 400-year era (`z / 146097`) and day-of-era.
/// 3. Compute year-of-era from day-of-era using the `doe / 1460 - doe / 36524 + doe / 146096` formula.
/// 4. Compute day-of-year and convert to month/day via `(5 * doy + 2) / 153`.
///
/// See: <https://howardhinnant.github.io/date_algorithms.html>
pub(crate) fn epoch_days_to_ymd(epoch_days: i64) -> (i64, u32, u32) {
    let z = epoch_days + 719_468i64;
    let era = if z >= 0 {
        z / 146_097
    } else {
        (z - 146_096) / 146_097
    };
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

/// Converts (year, month, day) back to days since Unix epoch.
/// Inverse of `epoch_days_to_ymd`. Uses a March-based year internally:
/// months Jan–Feb are treated as month 13–14 of the previous year,
/// so leap-day falls at the end of the year.
///
/// Returns a [`RusticFramesError::TypeMismatch`] when the date does not fit
/// in the `Date32` domain (i32 epoch days).
pub(crate) fn ymd_to_epoch_days(
    year: i64,
    month: u32,
    day: u32,
) -> Result<i32, crate::error::RusticFramesError> {
    let (era, yoe): (i64, i64) = if month > 2 {
        (year.div_euclid(400), year.rem_euclid(400))
    } else {
        let y = year - 1;
        (y.div_euclid(400), y.rem_euclid(400))
    };
    let doy: i64 =
        (153 * (if month > 2 {
            month as i64 - 3
        } else {
            month as i64 + 9
        }) + 2)
            / 5
            + day as i64
            - 1;
    let doe: i64 = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days: i64 = era * 146_097 + doe - 719_468;
    i32::try_from(days).map_err(|_| {
        crate::error::RusticFramesError::TypeMismatch(format!(
            "date {}-{:02}-{:02} is out of range for Date32",
            year, month, day
        ))
    })
}

/// Returns the number of days in the given month (1-12) for the given year,
/// accounting for leap years.
fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
            if leap { 29 } else { 28 }
        }
        _ => 31, // unreachable: callers validate the month first
    }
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

/// Format a millisecond value produced by `$to_ms` from a Date64 or
/// Timestamp array.
macro_rules! format_ms_body {
    ($index:expr, $data:expr, $date_format:expr, $array_ty:ty, $to_ms:expr) => {{
        let arr = $data.as_any().downcast_ref::<$array_ty>().expect(concat!(
            "format_ms_body: ",
            stringify!($array_ty),
            " dtype mismatch"
        ));
        let ms = $to_ms(arr.value($index));
        let days = ms.div_euclid(86_400_000);
        let ms_of_day = ms.rem_euclid(86_400_000) as u32;
        let ymd = epoch_days_to_ymd(days);
        let fmt = $date_format.as_deref().unwrap_or("YYYY-MM-DD HH:mm:ss");
        format_date(ymd, ms_of_day, fmt)
    }};
}

// Produces a string representation for simple numeric/boolean types via downcast.
// Uses `expect` for consistency with `build_column!` — the caller must verify dtype.
macro_rules! simple_value_string {
    ($slf:expr, $idx:expr, $array_ty:ty, $label:expr) => {{
        let arr = $slf
            .data
            .as_any()
            .downcast_ref::<$array_ty>()
            .expect(concat!("simple_value_string: expected ", $label, " array"));
        arr.value($idx).to_string()
    }};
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
            DataType::Date32
                | DataType::Date64
                | DataType::Timestamp(arrow::datatypes::TimeUnit::Millisecond, None)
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
            if day > days_in_month(year, month) {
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

    // Converts any Series value at the given index to its string representation.
    // The `expect` calls on Date32/Date64/Timestamp downcasts are safe because the
    // match on `self.dtype()` guarantees the correct Arrow type at runtime.
    // WARNING: this invariant is fragile — if a new match arm is added without
    // the corresponding downcast check, the code will panic at runtime.
    pub(crate) fn value_to_string(&self, index: usize) -> String {
        if self.data.is_null(index) {
            return "null".to_string();
        }

        match self.dtype() {
            DataType::Int8 => simple_value_string!(self, index, arrow::array::Int8Array, "Int8"),
            DataType::Int16 => {
                simple_value_string!(self, index, arrow::array::Int16Array, "Int16")
            }
            DataType::Int32 => simple_value_string!(self, index, arrow::array::Int32Array, "Int32"),
            DataType::Int64 => simple_value_string!(self, index, arrow::array::Int64Array, "Int64"),
            DataType::UInt8 => simple_value_string!(self, index, arrow::array::UInt8Array, "UInt8"),
            DataType::UInt16 => {
                simple_value_string!(self, index, arrow::array::UInt16Array, "UInt16")
            }
            DataType::UInt32 => {
                simple_value_string!(self, index, arrow::array::UInt32Array, "UInt32")
            }
            DataType::UInt64 => {
                simple_value_string!(self, index, arrow::array::UInt64Array, "UInt64")
            }
            DataType::Float32 => {
                simple_value_string!(self, index, arrow::array::Float32Array, "Float32")
            }
            DataType::Float64 => {
                simple_value_string!(self, index, arrow::array::Float64Array, "Float64")
            }
            DataType::Utf8 => self
                .data
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .expect("value_to_string: expected StringArray")
                .value(index)
                .to_string(),
            DataType::Boolean => {
                simple_value_string!(self, index, arrow::array::BooleanArray, "Boolean")
            }
            DataType::Date32 => {
                let arr = self
                    .data
                    .as_any()
                    .downcast_ref::<arrow::array::Date32Array>()
                    .expect("Date32 dtype mismatch — caller verifies dtype");
                let days = arr.value(index) as i64;
                let ymd = epoch_days_to_ymd(days);
                let fmt = self.date_format.as_deref().unwrap_or("YYYY-MM-DD");
                format_date(ymd, 0, fmt)
            }
            DataType::Date64 => format_ms_body!(
                index,
                &self.data,
                &self.date_format,
                arrow::array::Date64Array,
                |v: i64| v
            ),
            DataType::Timestamp(unit, None) => match unit {
                arrow::datatypes::TimeUnit::Second => format_ms_body!(
                    index,
                    &self.data,
                    &self.date_format,
                    arrow::array::TimestampSecondArray,
                    |v: i64| v.saturating_mul(1000)
                ),
                arrow::datatypes::TimeUnit::Millisecond => format_ms_body!(
                    index,
                    &self.data,
                    &self.date_format,
                    arrow::array::TimestampMillisecondArray,
                    |v: i64| v
                ),
                arrow::datatypes::TimeUnit::Microsecond => format_ms_body!(
                    index,
                    &self.data,
                    &self.date_format,
                    arrow::array::TimestampMicrosecondArray,
                    |v: i64| v.div_euclid(1000)
                ),
                arrow::datatypes::TimeUnit::Nanosecond => format_ms_body!(
                    index,
                    &self.data,
                    &self.date_format,
                    arrow::array::TimestampNanosecondArray,
                    |v: i64| v.div_euclid(1_000_000)
                ),
            },
            other_type => format!("Unsupported type: {:?}", other_type),
        }
    }

    /// Formats the values at `indices` into strings, dispatching the dtype
    /// once per column instead of once per cell. Keep the match arms in sync
    /// with [`Series::value_to_string`].
    pub(crate) fn values_to_strings(&self, indices: &[usize]) -> Vec<String> {
        let mut out = Vec::with_capacity(indices.len());
        macro_rules! push_simple {
            ($array_ty:ty) => {{
                let arr = self
                    .data
                    .as_any()
                    .downcast_ref::<$array_ty>()
                    .expect(concat!(
                        "values_to_strings: expected ",
                        stringify!($array_ty)
                    ));
                for &i in indices {
                    out.push(if arr.is_null(i) {
                        "null".to_string()
                    } else {
                        arr.value(i).to_string()
                    });
                }
            }};
        }
        match self.dtype() {
            DataType::Int8 => push_simple!(arrow::array::Int8Array),
            DataType::Int16 => push_simple!(arrow::array::Int16Array),
            DataType::Int32 => push_simple!(arrow::array::Int32Array),
            DataType::Int64 => push_simple!(arrow::array::Int64Array),
            DataType::UInt8 => push_simple!(arrow::array::UInt8Array),
            DataType::UInt16 => push_simple!(arrow::array::UInt16Array),
            DataType::UInt32 => push_simple!(arrow::array::UInt32Array),
            DataType::UInt64 => push_simple!(arrow::array::UInt64Array),
            DataType::Float32 => push_simple!(arrow::array::Float32Array),
            DataType::Float64 => push_simple!(arrow::array::Float64Array),
            DataType::Boolean => push_simple!(arrow::array::BooleanArray),
            DataType::Utf8 => push_simple!(arrow::array::StringArray),
            // Date and timestamp types format through value_to_string to
            // respect the custom date format.
            _ => {
                for &i in indices {
                    out.push(self.value_to_string(i));
                }
            }
        }
        out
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
        let values_to_display = self.values_to_strings(&display_indices);

        // Index width = number of digits in the largest index (len - 1).
        let index_width = len.saturating_sub(1).to_string().len();

        let data_width = values_to_display
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
            .max(self.name().len());

        // Box-drawing Unicode characters produce a bordered table.
        writeln!(f, "┌─{:-<index_width$}─┬─{:-<data_width$}─┐", "", "")?;
        writeln!(f, "│ {:>index_width$} │ {:^data_width$} │", "", self.name())?;
        writeln!(f, "├─{:-<index_width$}─┼─{:-<data_width$}─┤", "", "")?;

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

        writeln!(f, "└─{:-<index_width$}─┴─{:-<data_width$}─┘", "", "")?;
        write!(f, "DataType: {:?}", self.dtype())?;

        Ok(())
    }
}
