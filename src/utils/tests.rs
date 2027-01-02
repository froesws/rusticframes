use super::*;

fn keys(s: &crate::Series) -> Vec<Option<NumKey>> {
    numeric_keys(s).unwrap()
}

#[test]
fn test_int64_keys_above_2_pow_53_stay_distinct() {
    let base = 1i64 << 53;
    let s = crate::Series::from("id", vec![base, base + 1, i64::MAX, i64::MAX - 1]);
    let k = keys(&s);
    assert_ne!(k[0], k[1]);
    assert_ne!(k[2], k[3]);
}

#[test]
fn test_uint64_keys_full_range_distinct_and_ordered() {
    let s = crate::Series::from("id", vec![0u64, u64::MAX - 1, u64::MAX]);
    let k = keys(&s);
    assert!(k[0] < k[1] && k[1] < k[2]);
}

#[test]
fn test_float_and_int_keys_unify_only_on_exact_values() {
    let i = keys(&crate::Series::from("i", vec![1i64, -3, (1i64 << 53) + 1]));
    let f = keys(&crate::Series::from(
        "f",
        vec![1.0f64, -3.0, (1i64 << 53) as f64],
    ));
    assert_eq!(i[0], f[0]);
    assert_eq!(i[1], f[1]);
    assert_ne!(i[2], f[2]);
}

#[test]
fn test_key_order_matches_numeric_order() {
    let vals = [
        f64::NEG_INFINITY,
        -1e300,
        -9_223_372_036_854_775_808.0,
        -2.5,
        -1.0,
        -0.5,
        0.0,
        0.25,
        0.5,
        1.0,
        1.5,
        9_007_199_254_740_992.0,
        1.8e19,
        1e300,
        f64::INFINITY,
        f64::NAN,
    ];
    let k: Vec<NumKey> = vals.iter().map(|&v| f64_key(v)).collect();
    for w in k.windows(2) {
        assert!(w[0] < w[1], "{w:?}");
    }
    assert_eq!(f64_key(-0.0), f64_key(0.0));
    assert_eq!(f64_key(f64::NAN), f64_key(-f64::NAN));
    assert!(int_key(i64::MIN.into()) < f64_key(-2.5));
    assert!(int_key(u64::MAX.into()) < f64_key(1.9e19));
}

#[test]
fn test_key_domain_rejects_mixed_temporal_units() {
    use arrow::datatypes::{DataType, TimeUnit};
    assert_eq!(key_domain(&DataType::Int32), key_domain(&DataType::Float64));
    assert_ne!(key_domain(&DataType::Date32), key_domain(&DataType::Date64));
    assert_ne!(
        key_domain(&DataType::Date32),
        key_domain(&DataType::Timestamp(TimeUnit::Second, None))
    );
    assert_eq!(
        key_domain(&DataType::Timestamp(TimeUnit::Second, None)),
        key_domain(&DataType::Timestamp(TimeUnit::Second, Some("UTC".into())))
    );
    assert_ne!(key_domain(&DataType::Boolean), key_domain(&DataType::Int8));
}

#[cfg(feature = "rayon")]
mod rayon_tests {
    use super::*;
    use arrow::datatypes::Float64Type;

    #[test]
    fn test_fill_keys_above_parallel_threshold_matches_reference() {
        let len = 200_000usize;
        let vals: Vec<Option<f64>> = (0..len)
            .map(|i| match i % 11 {
                0 => None,
                1 => Some(0.0),
                2 => Some(-0.0),
                3 => Some(f64::NAN),
                _ => Some((i % 1000) as f64 - 500.0),
            })
            .collect();
        let col = crate::Series::from("x", vals.clone());
        let mut keys = vec![None; len];
        fill_keys::<Float64Type>(&col, &mut keys, f64_key).unwrap();
        let expected: Vec<Option<NumKey>> = vals.iter().map(|v| v.map(f64_key)).collect();
        assert_eq!(keys, expected);
    }

    #[test]
    fn test_fill_keys_below_parallel_threshold_matches_reference() {
        let vals: Vec<Option<f64>> = vec![Some(1.5), None, Some(-3.0), Some(f64::NAN)];
        let col = crate::Series::from("x", vals.clone());
        let mut keys = vec![None; vals.len()];
        fill_keys::<Float64Type>(&col, &mut keys, f64_key).unwrap();
        let expected: Vec<Option<NumKey>> = vals.iter().map(|v| v.map(f64_key)).collect();
        assert_eq!(keys, expected);
    }
}
