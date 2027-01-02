//! Tests of the eager `DataFrame` API, one file per group of operations.
//! `join_reference` is the slow reference join the join tests compare to.

mod agg_bool_string;
mod agg_tests;
mod groupby_bits_tests;
mod groupby_tests;
mod join_edge_tests;
mod join_key_type_tests;
pub(crate) mod join_reference;
mod join_tests;
mod outer_order_tests;
mod sort_tests;
mod unit_test;
mod zero_row_tests;
