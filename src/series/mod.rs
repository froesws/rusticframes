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
use crate::calendar::{days_from_civil, days_in_month};
use arrow::array::{Array, ArrayRef};
use arrow::datatypes::DataType;
use std::sync::Arc;

mod convert;
mod format;
pub use convert::{IntoDatum, IntoSeries};

pub mod aggregation;
pub mod arithmetic;
pub mod comparison;
pub mod mask;
pub mod membership;
pub mod null_utils;

#[cfg(test)]
mod tests;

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

    /// This `Series` converted to `dtype` with Arrow's cast; the array is
    /// shared, not copied, when it already has that type.
    pub(crate) fn cast_to(
        &self,
        dtype: &arrow::datatypes::DataType,
    ) -> Result<Self, RusticFramesError> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        let data = arrow::compute::cast(&self.data, dtype)?;
        Ok(self.derived(self.name(), data))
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
        Series::new(
            name,
            Arc::new(arrow::array::Date32Array::from(days_since_epoch)),
        )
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
        Series::new(
            name,
            Arc::new(arrow::array::Date64Array::from(ms_since_epoch)),
        )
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
        Series::new(
            name,
            Arc::new(arrow::array::TimestampMillisecondArray::from(
                ms_since_epoch,
            )),
        )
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
}
