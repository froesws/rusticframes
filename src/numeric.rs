//! Ergonomic typed-scalar constructors for comparison operations.
//!
//! Use [`Numeric`] to create correctly-typed scalar values for use with
//! [`crate::Series`] comparison methods like [`crate::Series::greater_than`].
//!
//! # Examples
//!
//! ```
//! use rusticframes::{Series, Numeric};
//!
//! let s = Series::from("age", vec![18i32, 25, 42]);
//! let adult = s.greater_than(Numeric::int32(21)).unwrap();
//! ```

/// Typed-scalar factory for building Arrow scalars from Rust primitives.
///
/// `Numeric` is a struct with no fields — it serves purely as a namespace
/// for ergonomic scalar constructors. This avoids the verbose
/// `Scalar::new(Int32Array::from(vec![5]))` boilerplate in comparison
/// operations.
pub struct Numeric;

macro_rules! scalar_ctor {
    ($doc:expr, $name:ident, $ty:ty, $array_ty:ty, $example:expr) => {
        #[doc = $doc]
        ///
        /// # Examples
        ///
        /// ```
        #[doc = $example]
        /// ```
        pub fn $name(v: $ty) -> arrow::array::Scalar<$array_ty> {
            arrow::array::Scalar::new(<$array_ty>::from(vec![v]))
        }
    };
}

impl Numeric {
    scalar_ctor!(
        "Creates an `Int32` scalar.",
        int32,
        i32,
        arrow::array::Int32Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![10i32, 20, 30]);
let mask = s.greater_than(Numeric::int32(15)).unwrap();"
    );

    scalar_ctor!(
        "Creates an `Int64` scalar.",
        int64,
        i64,
        arrow::array::Int64Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![100i64, 200, 300]);
let mask = s.less_than(Numeric::int64(250)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Float32` scalar.",
        float32,
        f32,
        arrow::array::Float32Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![1.5f32, 2.5, 3.5]);
let mask = s.greater_than(Numeric::float32(2.0)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Float64` scalar.",
        float64,
        f64,
        arrow::array::Float64Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![1.0, 2.0, 3.0]);
let mask = s.less_than(Numeric::float64(2.5)).unwrap();"
    );

    scalar_ctor!(
        "Creates an `Int8` scalar.",
        int8,
        i8,
        arrow::array::Int8Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![1i8, 2, 3]);
let mask = s.greater_than(Numeric::int8(1)).unwrap();"
    );

    scalar_ctor!(
        "Creates an `Int16` scalar.",
        int16,
        i16,
        arrow::array::Int16Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![100i16, 200, 300]);
let mask = s.less_than(Numeric::int16(250)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `UInt8` scalar.",
        uint8,
        u8,
        arrow::array::UInt8Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![10u8, 20, 30]);
let mask = s.greater_than(Numeric::uint8(15)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `UInt16` scalar.",
        uint16,
        u16,
        arrow::array::UInt16Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![100u16, 200, 300]);
let mask = s.less_than(Numeric::uint16(250)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `UInt32` scalar.",
        uint32,
        u32,
        arrow::array::UInt32Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![1u32, 2, 3]);
let mask = s.greater_than(Numeric::uint32(1)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `UInt64` scalar.",
        uint64,
        u64,
        arrow::array::UInt64Array,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![10u64, 20, 30]);
let mask = s.less_than(Numeric::uint64(25)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Boolean` scalar.",
        boolean,
        bool,
        arrow::array::BooleanArray,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"x\", vec![true, false, true]);
let mask = s.equal(Numeric::boolean(true)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Date32` scalar (days since Unix epoch).",
        date32,
        i32,
        arrow::array::Date32Array,
        "use rusticframes::{Series, Numeric};
let dates = Series::from_date32(\"d\", vec![19700, 19701, 19702]);
let mask = dates.greater_than(Numeric::date32(19700)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Date64` scalar (milliseconds since Unix epoch).",
        date64,
        i64,
        arrow::array::Date64Array,
        "use rusticframes::{Series, Numeric};
let ms_per_day: i64 = 86_400_000;
let dates = Series::from_date64(\"d\", vec![19700 * ms_per_day, 19701 * ms_per_day]);
let mask = dates.less_than(Numeric::date64(19701 * ms_per_day)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Timestamp(Millisecond)` scalar (milliseconds since Unix epoch).",
        timestamp_millis,
        i64,
        arrow::array::TimestampMillisecondArray,
        "use rusticframes::{Series, Numeric};
let ms: i64 = 1700000000000;
let ts = Series::from_timestamp_ms(\"ts\", vec![ms, ms + 1000]);
let mask = ts.greater_than(Numeric::timestamp_millis(ms)).unwrap();"
    );

    scalar_ctor!(
        "Creates a `Utf8` scalar.",
        utf8,
        &str,
        arrow::array::StringArray,
        "use rusticframes::{Series, Numeric};
let s = Series::from(\"name\", vec![\"alice\", \"bob\", \"carol\"]);
let mask = s.equal(Numeric::utf8(\"bob\")).unwrap();"
    );

    /// Creates a null `Utf8` scalar. Comparing with it gives the same result
    /// as with [`ScalarValue::Null`](crate::ScalarValue::Null): pandas', not
    /// Arrow's, unless `CompareOptions::null_scalar_is_null` is set.
    ///
    /// # Examples
    ///
    /// ```
    /// use rusticframes::{Series, Numeric};
    /// let s = Series::from("x", vec![Some("a"), None, Some("c")]);
    /// let mask = s.equal(Numeric::null_utf8()).unwrap();
    /// assert_eq!(mask, Series::from("x", vec![Some(false), None, Some(false)]));
    /// ```
    pub fn null_utf8() -> arrow::array::Scalar<arrow::array::StringArray> {
        arrow::array::Scalar::new(arrow::array::StringArray::from(vec![None::<&str>]))
    }
}
