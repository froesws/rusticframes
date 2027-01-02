//! Series comparison operators against scalars and columns: numeric, string,
//! boolean and date operands, null propagation, NaN and `ScalarValue` operands.

use crate::series::Series;
use crate::test_util::mask;
use crate::{Numeric, ScalarValue};

#[test]
fn test_date32_comparison_ops() {
    let d = Series::from_date32("d", vec![19700, 19701, 19702]);
    let mask = d.greater_than(crate::Numeric::date32(19700)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "false");
    assert_eq!(mask.value_at(1).unwrap(), "true");
    assert_eq!(mask.value_at(2).unwrap(), "true");

    let lte = d.less_than_or_equal(crate::Numeric::date32(19701)).unwrap();
    assert_eq!(lte.value_at(0).unwrap(), "true");
    assert_eq!(lte.value_at(1).unwrap(), "true");
    assert_eq!(lte.value_at(2).unwrap(), "false");

    let eq = d.equal(crate::Numeric::date32(19701)).unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "false");
    assert_eq!(eq.value_at(1).unwrap(), "true");

    let neq = d.not_equal(crate::Numeric::date32(19701)).unwrap();
    assert_eq!(neq.value_at(0).unwrap(), "true");
    assert_eq!(neq.value_at(1).unwrap(), "false");
}

#[test]
fn test_date64_comparison_ops() {
    let ms_per_day: i64 = 86_400_000;
    let d = Series::from_date64("d", vec![19700 * ms_per_day, 19701 * ms_per_day]);
    let mask = d
        .greater_than(crate::Numeric::date64(19700 * ms_per_day))
        .unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "false");
    assert_eq!(mask.value_at(1).unwrap(), "true");
}

#[test]
fn test_timestamp_ms_comparison_ops() {
    let ms: i64 = 1700000000000;
    let ts = Series::from_timestamp_ms("ts", vec![ms, ms + 1000, ms + 2000]);
    let mask = ts
        .less_than(crate::Numeric::timestamp_millis(ms + 1000))
        .unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "false");
    assert_eq!(mask.value_at(2).unwrap(), "false");
}

#[test]
fn test_comparison_numeric_int32() {
    let s = Series::from("x", vec![1i32, 5, 10]);
    assert_eq!(s.greater_than(Numeric::int32(4)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::int32(6)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::int32(5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::int32(5)).unwrap().len(), 3);
    assert_eq!(s.greater_than_or_equal(Numeric::int32(5)).unwrap().len(), 3);
    assert_eq!(s.less_than_or_equal(Numeric::int32(5)).unwrap().len(), 3);
}

#[test]
fn test_comparison_numeric_int64() {
    let s = Series::from("x", vec![1i64, 5, 10]);
    assert_eq!(s.greater_than(Numeric::int64(4)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::int64(6)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::int64(5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::int64(5)).unwrap().len(), 3);
}

#[test]
fn test_comparison_numeric_float32() {
    let s = Series::from("x", vec![1.0f32, 5.5, 10.0]);
    assert_eq!(s.greater_than(Numeric::float32(4.0)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::float32(6.0)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::float32(5.5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::float32(5.5)).unwrap().len(), 3);
}

#[test]
fn test_comparison_numeric_float64() {
    let s = Series::from("x", vec![1.0, 5.5, 10.0]);
    assert_eq!(s.greater_than(Numeric::float64(4.0)).unwrap().len(), 3);
    assert_eq!(s.less_than(Numeric::float64(6.0)).unwrap().len(), 3);
    assert_eq!(s.equal(Numeric::float64(5.5)).unwrap().len(), 3);
    assert_eq!(s.not_equal(Numeric::float64(5.5)).unwrap().len(), 3);
}

#[test]
fn test_greater_than_or_equal_all_types() {
    let s_i32 = Series::from("x", vec![1i32, 2, 3]);
    let s_f64 = Series::from("x", vec![1.0, 2.0, 3.0]);
    let s_date = Series::from_date32("d", vec![19700, 19701, 19702]);

    assert_eq!(
        s_i32
            .greater_than_or_equal(Numeric::int32(2))
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        s_f64
            .greater_than_or_equal(Numeric::float64(2.0))
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        s_date
            .greater_than_or_equal(Numeric::date32(19701))
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn test_less_than_or_equal_all_types() {
    let s_i32 = Series::from("x", vec![1i32, 2, 3]);
    let s_f64 = Series::from("x", vec![1.0, 2.0, 3.0]);
    let s_date = Series::from_date32("d", vec![19700, 19701, 19702]);

    assert_eq!(
        s_i32.less_than_or_equal(Numeric::int32(2)).unwrap().len(),
        3
    );
    assert_eq!(
        s_f64
            .less_than_or_equal(Numeric::float64(2.0))
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        s_date
            .less_than_or_equal(Numeric::date32(19701))
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn test_comparison_null_propagation() {
    let s = Series::from("x", vec![Some(1i32), None, Some(3)]);
    let mask = s.greater_than(Numeric::int32(0)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "null");
    assert_eq!(mask.value_at(2).unwrap(), "true");

    let eq = s.equal(Numeric::int32(3)).unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "false");
    assert_eq!(eq.value_at(1).unwrap(), "null");
    assert_eq!(eq.value_at(2).unwrap(), "true");

    let neq = s.not_equal(Numeric::int32(3)).unwrap();
    assert_eq!(neq.value_at(0).unwrap(), "true");
    assert_eq!(neq.value_at(1).unwrap(), "null");
    assert_eq!(neq.value_at(2).unwrap(), "false");
}

#[test]
fn test_comparison_boolean() {
    let s = Series::from("x", vec![true, false, true]);
    let eq = s.equal(Numeric::boolean(true)).unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "true");
    assert_eq!(eq.value_at(1).unwrap(), "false");
    assert_eq!(eq.value_at(2).unwrap(), "true");
}

#[test]
fn test_comparison_string_literals() {
    let s = Series::from("name", vec!["alice", "bob", "carol"]);

    let eq = s.equal("bob").unwrap();
    assert_eq!(eq.value_at(0).unwrap(), "false");
    assert_eq!(eq.value_at(1).unwrap(), "true");
    assert_eq!(eq.value_at(2).unwrap(), "false");

    let neq = s.not_equal("bob").unwrap();
    assert_eq!(neq.value_at(1).unwrap(), "false");

    let gt = s.greater_than("bob").unwrap();
    assert_eq!(gt.value_at(0).unwrap(), "false");
    assert_eq!(gt.value_at(1).unwrap(), "false");
    assert_eq!(gt.value_at(2).unwrap(), "true");

    let gte = s.greater_than_or_equal("bob").unwrap();
    assert_eq!(gte.value_at(1).unwrap(), "true");

    let lt = s.less_than("bob").unwrap();
    assert_eq!(lt.value_at(0).unwrap(), "true");
    assert_eq!(lt.value_at(2).unwrap(), "false");

    let lte = s.less_than_or_equal("bob").unwrap();
    assert_eq!(lte.value_at(1).unwrap(), "true");

    let owned = s.equal("bob".to_string()).unwrap();
    assert_eq!(owned.value_at(1).unwrap(), "true");
}

#[test]
fn test_comparison_string_numeric_ctrs() {
    let s = Series::from("name", vec!["alice", "bob", "carol"]);

    let eq = s.equal(Numeric::utf8("bob")).unwrap();
    assert_eq!(eq.value_at(1).unwrap(), "true");

    let null = Series::from("x", vec![Some("a"), None, Some("c")]);
    let arrow = crate::CompareOptions::new().null_scalar_is_null(true);
    let op = crate::BinaryOp::Eq;
    let null_eq = null.compare_with(op, Numeric::null_utf8(), arrow).unwrap();
    assert_eq!(null_eq.value_at(0).unwrap(), "null");
    assert_eq!(null_eq.value_at(1).unwrap(), "null");
    assert_eq!(null_eq.value_at(2).unwrap(), "null");

    let mask = s.compare_with(op, Numeric::null_utf8(), arrow).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "null");
    assert_eq!(mask.value_at(1).unwrap(), "null");
    assert_eq!(mask.value_at(2).unwrap(), "null");
}

#[test]
fn test_comparison_string_null_propagation() {
    let s = Series::from("x", vec![Some("a"), None, Some("c")]);
    let mask = s.equal("a").unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "null");
    assert_eq!(mask.value_at(2).unwrap(), "false");
}

#[test]
fn test_comparison_date64() {
    let s = Series::from_date64("d", vec![0, 86_400_000, 2 * 86_400_000]);
    let gt = s.greater_than(Numeric::date64(0)).unwrap();
    assert_eq!(gt.value_at(0).unwrap(), "false");
    assert_eq!(gt.value_at(1).unwrap(), "true");
    assert_eq!(gt.value_at(2).unwrap(), "true");
}

// A mask as one word per row: "true", "false" or "null".
fn mask_words(mask: &Series) -> Vec<String> {
    (0..mask.len()).map(|i| mask.value_at(i).unwrap()).collect()
}

// Float columns compare like IEEE and pandas: NaN is never ordered or
// equal (only `!=` holds), -0.0 equals 0.0, nulls stay null.
macro_rules! nan_semantics_tests {
    ($scalar_test:ident, $series_test:ident, $ty:ty, $ctor:path) => {
        #[test]
        fn $scalar_test() {
            let s = Series::from(
                "x",
                vec![Some(<$ty>::NAN), Some(1.0), Some(-0.0), Some(0.0), None],
            );
            let words = |m: Series| mask_words(&m);
            // pandas: s > 1, s == nan, s != nan, s < 0, s == 0, s >= 0, s != 0
            assert_eq!(
                words(s.greater_than($ctor(1.0)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.equal($ctor(<$ty>::NAN)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.not_equal($ctor(<$ty>::NAN)).unwrap()),
                ["true", "true", "true", "true", "null"]
            );
            assert_eq!(
                words(s.less_than($ctor(0.0)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.equal($ctor(0.0)).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.greater_than_or_equal($ctor(0.0)).unwrap()),
                ["false", "true", "true", "true", "null"]
            );
            assert_eq!(
                words(s.less_than_or_equal($ctor(0.0)).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.not_equal($ctor(0.0)).unwrap()),
                ["true", "true", "false", "false", "null"]
            );
            // A NaN scalar: nothing is ordered against it.
            assert_eq!(
                words(s.less_than($ctor(<$ty>::NAN)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
            assert_eq!(
                words(s.greater_than_or_equal($ctor(<$ty>::NAN)).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
        }

        #[test]
        fn $series_test() {
            let s = Series::from(
                "x",
                vec![Some(<$ty>::NAN), Some(1.0), Some(-0.0), Some(0.0), None],
            );
            let t = Series::from(
                "y",
                vec![
                    Some(<$ty>::NAN),
                    Some(<$ty>::NAN),
                    Some(0.0),
                    Some(-0.0),
                    Some(1.0),
                ],
            );
            let words = |m: Series| mask_words(&m);
            // pandas: s.gt(t) / lt / ge / le / eq / ne
            let none = ["false", "false", "false", "false", "null"];
            assert_eq!(words(s.greater_than(t.data().clone()).unwrap()), none);
            assert_eq!(words(s.less_than(t.data().clone()).unwrap()), none);
            assert_eq!(
                words(s.greater_than_or_equal(t.data().clone()).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.less_than_or_equal(t.data().clone()).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.equal(t.data().clone()).unwrap()),
                ["false", "false", "true", "true", "null"]
            );
            assert_eq!(
                words(s.not_equal(t.data().clone()).unwrap()),
                ["true", "true", "false", "false", "null"]
            );
            // The other way round: NaN on the right only.
            assert_eq!(
                words(t.less_than(s.data().clone()).unwrap()),
                ["false", "false", "false", "false", "null"]
            );
        }
    };
}

nan_semantics_tests!(
    test_float64_comparison_scalar_follows_pandas,
    test_float64_comparison_series_follows_pandas,
    f64,
    Numeric::float64
);

nan_semantics_tests!(
    test_float32_comparison_scalar_follows_pandas,
    test_float32_comparison_series_follows_pandas,
    f32,
    Numeric::float32
);

// ---------------------------------------------------------------------------
// ScalarValue as a comparison operand: compared in its own type, with the
// same IEEE/pandas float rules as any other operand.
// ---------------------------------------------------------------------------

macro_rules! scalar_operand_tests {
    ($($name:ident: $t:ty),* $(,)?) => {$(
        #[test]
        fn $name() {
            let s = Series::from("x", vec![Some(1 as $t), Some(2 as $t), None, Some(3 as $t)]);
            let two = ScalarValue::from(2 as $t);
            let (t, f) = (Some(true), Some(false));
            assert_eq!(mask(&s.greater_than(two.clone()).unwrap()), [f, f, None, t]);
            assert_eq!(mask(&s.greater_than_or_equal(&two).unwrap()), [f, t, None, t]);
            assert_eq!(mask(&s.less_than(&two).unwrap()), [t, f, None, f]);
            assert_eq!(mask(&s.less_than_or_equal(&two).unwrap()), [t, t, None, f]);
            assert_eq!(mask(&s.equal(&two).unwrap()), [f, t, None, f]);
            assert_eq!(mask(&s.not_equal(two).unwrap()), [t, f, None, t]);
            assert_eq!(s.equal(ScalarValue::from(2 as $t)).unwrap().name(), "x");
        }
    )*};
}

scalar_operand_tests!(
    test_scalar_operand_int8: i8,
    test_scalar_operand_int16: i16,
    test_scalar_operand_int32: i32,
    test_scalar_operand_int64: i64,
    test_scalar_operand_uint8: u8,
    test_scalar_operand_uint16: u16,
    test_scalar_operand_uint32: u32,
    test_scalar_operand_uint64: u64,
    test_scalar_operand_float32: f32,
    test_scalar_operand_float64: f64,
);

#[test]
fn test_scalar_operand_dates_and_timestamps() {
    let (t, f) = (Some(true), Some(false));
    let d = Series::from_date32("d", vec![19700, 19701, 19702]);
    let m = d.greater_than(ScalarValue::Date32(19700)).unwrap();
    assert_eq!(mask(&m), [f, t, t]);

    let day: i64 = 86_400_000;
    let d = Series::from_date64("d", vec![19700 * day, 19701 * day]);
    let m = d.equal(ScalarValue::Date64(19701 * day)).unwrap();
    assert_eq!(mask(&m), [f, t]);

    let ms: i64 = 1_700_000_000_000;
    let ts = Series::from_timestamp_ms("ts", vec![ms, ms + 1000, ms + 2000]);
    let at = ScalarValue::Timestamp(ms + 1000, arrow::datatypes::TimeUnit::Millisecond, None);
    assert_eq!(mask(&ts.less_than(at).unwrap()), [t, f, f]);
}

#[test]
fn test_scalar_operand_float_follows_ieee() {
    let (t, f) = (Some(true), Some(false));
    let s = Series::from("x", vec![-0.0f64, f64::NAN, 1.0]);
    // -0.0 == 0.0, NaN compares false except with !=.
    assert_eq!(mask(&s.equal(ScalarValue::from(0.0)).unwrap()), [t, f, f]);
    assert_eq!(
        mask(&s.not_equal(ScalarValue::from(0.0)).unwrap()),
        [f, t, t]
    );
    assert_eq!(mask(&s.equal(ScalarValue::from(-0.0)).unwrap()), [t, f, f]);
    assert_eq!(
        mask(&s.greater_than(ScalarValue::from(f64::NAN)).unwrap()),
        [f, f, f]
    );
    assert_eq!(
        mask(&s.not_equal(ScalarValue::from(f64::NAN)).unwrap()),
        [t, t, t]
    );
}

#[test]
fn test_scalar_operand_from_an_aggregate() {
    // The result of min/max compares against its own column, exactly even
    // above 2^53.
    let s = Series::from("x", vec![u64::MAX - 1, u64::MAX, 5]);
    let max = s.max().unwrap();
    let m = s.equal(&max).unwrap();
    assert_eq!(mask(&m), [Some(false), Some(true), Some(false)]);
    let m = s.less_than(s.min().unwrap()).unwrap();
    assert_eq!(mask(&m), [Some(false); 3]);
}

#[test]
fn test_scalar_operand_type_mismatch_is_an_error() {
    let s = Series::from("x", vec![1i64, 2]);
    assert!(s.equal(ScalarValue::Date32(1)).is_err());
    assert!(s.equal(ScalarValue::Date64(1)).is_err());
}
