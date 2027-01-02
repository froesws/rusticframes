use super::*;

#[test]
fn test_levels_are_ordered_and_named() {
    assert!(SimdLevel::Sse2 < SimdLevel::Avx512);
    for l in SimdLevel::ALL {
        assert_eq!(SimdLevel::from_name(l.name()), Some(l));
    }
    assert_eq!(SimdLevel::from_name("AVX2"), Some(SimdLevel::Avx2));
    assert_eq!(SimdLevel::from_name("mmx"), None);
}

#[test]
fn test_active_level_never_exceeds_cpu() {
    assert!(simd_level() <= cpu_level());
    assert_eq!(SimdLevel::Avx512.supported(), cpu_level());
}

#[test]
fn test_block_validity_handles_offsets() {
    let bools: Vec<bool> = (0..300).map(|i| i % 3 != 0).collect();
    let nulls = NullBuffer::from(bools.clone()).slice(5, 200);
    let mut words = [0u64; BLOCK_WORDS];
    let w = block_validity(&nulls, 10..140, &mut words);
    assert_eq!(w.len(), 3);
    for i in 0..130 {
        assert_eq!(bit(w, i), bools[5 + 10 + i], "row {i}");
    }
}
