//! The options structs, used from outside the crate: built with their
//! builder methods (one per field, taking `self` by value), compared and
//! hashed.

use rusticframes::{AggOptions, GroupByOptions, JoinOptions, SortOptions};
use std::collections::HashSet;

const BOOLS: [bool; 2] = [false, true];

#[test]
fn sort_options_builder_sets_each_field() {
    for nulls_last in BOOLS {
        for nan_is_null in BOOLS {
            let o = SortOptions::default()
                .nulls_last(nulls_last)
                .nan_is_null(nan_is_null);
            assert_eq!(o.nulls_last, nulls_last);
            assert_eq!(o.nan_is_null, nan_is_null);
        }
    }
    // Each method leaves the other field alone.
    let d = SortOptions::default();
    assert_eq!(d.nulls_last(false).nan_is_null, d.nan_is_null);
    assert_eq!(d.nan_is_null(false).nulls_last, d.nulls_last);
}

#[test]
fn join_options_builder_sets_each_field() {
    for nulls_equal in BOOLS {
        for nan_is_null in BOOLS {
            let o = JoinOptions::default()
                .nulls_equal(nulls_equal)
                .nan_is_null(nan_is_null);
            assert_eq!(o.nulls_equal, nulls_equal);
            assert_eq!(o.nan_is_null, nan_is_null);
        }
    }
    let d = JoinOptions::default();
    assert_eq!(d.nulls_equal(false).nan_is_null, d.nan_is_null);
    assert_eq!(d.nan_is_null(false).nulls_equal, d.nulls_equal);
}

#[test]
fn group_by_options_builder_sets_each_field() {
    for dropna in BOOLS {
        for nan_is_null in BOOLS {
            let o = GroupByOptions::default()
                .dropna(dropna)
                .nan_is_null(nan_is_null);
            assert_eq!(o.dropna, dropna);
            assert_eq!(o.nan_is_null, nan_is_null);
        }
    }
    let d = GroupByOptions::default();
    assert_eq!(d.dropna(true).nan_is_null, d.nan_is_null);
    assert_eq!(d.nan_is_null(false).dropna, d.dropna);
}

#[test]
fn builders_with_default_values_equal_default() {
    assert_eq!(
        SortOptions::default().nulls_last(true).nan_is_null(true),
        SortOptions::default()
    );
    assert_eq!(
        JoinOptions::default().nulls_equal(true).nan_is_null(true),
        JoinOptions::default()
    );
    assert_eq!(
        GroupByOptions::default().dropna(true).nan_is_null(true),
        GroupByOptions::default()
    );
}

#[test]
fn options_are_equal_and_hash_by_their_fields() {
    let sorts: HashSet<SortOptions> = BOOLS
        .iter()
        .flat_map(|&a| BOOLS.map(|b| SortOptions::default().nulls_last(a).nan_is_null(b)))
        .collect();
    assert_eq!(sorts.len(), 4);
    assert_ne!(
        SortOptions::default().nulls_last(false),
        SortOptions::default()
    );

    let joins: HashSet<JoinOptions> = BOOLS
        .iter()
        .flat_map(|&a| BOOLS.map(|b| JoinOptions::default().nulls_equal(a).nan_is_null(b)))
        .collect();
    assert_eq!(joins.len(), 4);
    assert_ne!(
        JoinOptions::default().nulls_equal(false),
        JoinOptions::default()
    );

    let groups: HashSet<GroupByOptions> = BOOLS
        .iter()
        .flat_map(|&a| BOOLS.map(|b| GroupByOptions::default().dropna(a).nan_is_null(b)))
        .collect();
    assert_eq!(groups.len(), 4);
    assert_ne!(
        GroupByOptions::default().dropna(false),
        GroupByOptions::default()
    );
}

#[test]
fn new_equals_default() {
    assert_eq!(SortOptions::new(), SortOptions::default());
    assert_eq!(JoinOptions::new(), JoinOptions::default());
    assert_eq!(GroupByOptions::new(), GroupByOptions::default());
}

#[test]
fn agg_options_builder_sets_skipna() {
    for skipna in BOOLS {
        assert_eq!(AggOptions::default().skipna(skipna).skipna, skipna);
    }
    // pandas' default: NaN is skipped.
    assert!(AggOptions::new().skipna);
    assert_eq!(AggOptions::new(), AggOptions::default());
    assert_eq!(AggOptions::default().skipna(true), AggOptions::default());
    assert_ne!(AggOptions::new().skipna(false), AggOptions::default());
    let all: HashSet<AggOptions> = BOOLS.map(|b| AggOptions::new().skipna(b)).into();
    assert_eq!(all.len(), 2);
}

#[test]
#[ignore = "M5: outer join order not implemented yet"]
fn join_options_builder_sets_sort_outer() {
    let d = JoinOptions::default();
    // pandas' default: an outer join's rows are sorted by key.
    assert!(d.sort_outer);
    for sort_outer in BOOLS {
        let o = JoinOptions::new().sort_outer(sort_outer);
        assert_eq!(o.sort_outer, sort_outer);
        assert_eq!(
            (o.nulls_equal, o.nan_is_null),
            (d.nulls_equal, d.nan_is_null)
        );
    }
    assert_eq!(d.sort_outer(true), d);
    assert_ne!(d.sort_outer(false), d);
    assert!(!d.sort_outer(false).nulls_equal(false).sort_outer);
}
