//! Tests of the frame basics: construction, display, shape, columns, rows,
//! filter, shuffle, `head`, equality and error messages.

use crate::{DataFrame, Numeric, RusticFramesError, Series};

// Helper for groupby tests: builds a DataFrame from a list of (name, Vec<i32>) pairs.
// All columns are Int32; useful for quick construction of test DataFrames.
pub(super) fn make_int_df(columns: Vec<(&str, Vec<i32>)>) -> DataFrame {
    let series: Vec<Series> = columns
        .into_iter()
        .map(|(name, vals)| Series::from(name, vals))
        .collect();
    DataFrame::new(series).unwrap()
}

// Group output order is nondeterministic (HashMap iteration), so value
// assertions sort the rows before comparing.
pub(super) fn sorted_rows(df: &DataFrame) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = (0..df.shape().0).map(|i| df.row(i).unwrap()).collect();
    rows.sort();
    rows
}

pub(super) fn ts_dtype() -> &'static arrow::datatypes::DataType {
    &arrow::datatypes::DataType::Timestamp(arrow::datatypes::TimeUnit::Second, None)
}

pub(super) fn ts_series(name: &str, unit: arrow::datatypes::TimeUnit, vals: Vec<i64>) -> Series {
    use arrow::array::*;
    use arrow::datatypes::TimeUnit;
    let arr: arrow::array::ArrayRef = match unit {
        TimeUnit::Second => std::sync::Arc::new(TimestampSecondArray::from(vals)),
        TimeUnit::Millisecond => std::sync::Arc::new(TimestampMillisecondArray::from(vals)),
        TimeUnit::Microsecond => std::sync::Arc::new(TimestampMicrosecondArray::from(vals)),
        TimeUnit::Nanosecond => std::sync::Arc::new(TimestampNanosecondArray::from(vals)),
    };
    Series::new(name, arr)
}

// Creates a simple 2-column DataFrame for quick assertion tests.
fn create_test_dataframe() -> DataFrame {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let s2 = Series::from("col B", vec!["a", "b", "c"]);
    DataFrame::new(vec![s1, s2]).unwrap()
}

#[test]
fn test_dataframe_display_shape_and_columns() {
    let df = create_test_dataframe();
    let out = format!("{}", df);
    assert!(out.contains("Shape: (3, 2)"), "output: {out}");
    assert!(out.contains("col A"));
    assert!(out.contains("col B"));
}

#[test]
fn test_dataframe_display_truncation() {
    let s = Series::from("x", (0..15).collect::<Vec<i32>>());
    let df = DataFrame::new(vec![s]).unwrap();
    let out = format!("{}", df);
    assert!(out.contains("..."), "output: {out}");
    assert!(out.contains("Shape: (15, 1)"));
}

#[test]
fn test_dataframe_display_empty() {
    let df = DataFrame::new(vec![]).unwrap();
    let out = format!("{}", df);
    assert!(out.contains("DataFrame (0 columns, 0 rows)"));
}

#[test]
fn test_dataframe_display_zero_rows() {
    let df = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
    let out = format!("{}", df);
    assert!(out.contains("Shape: (0, 1)"), "output: {out}");
    assert!(out.contains("a"));
}

#[test]
fn test_new_dataframe_success() {
    let s1 = Series::from("col A", vec![1i64, 2, 3]);
    let s2 = Series::from("col B", vec![4.0f64, 5.0, 6.0]);
    let df = DataFrame::new(vec![s1, s2]);
    assert!(df.is_ok());
    let df = df.unwrap();
    assert_eq!(df.shape(), (3, 2));
}

#[test]
fn test_new_dataframe_empty() {
    let df = DataFrame::new(vec![]);
    assert!(df.is_ok());
    let df = df.unwrap();
    assert_eq!(df.shape(), (0, 0));
}

#[test]
fn test_new_dataframe_mismatched_lengths() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let s2 = Series::from("col B", vec![4, 5]);
    let df = DataFrame::new(vec![s1, s2]);
    assert!(df.is_err());
    assert!(matches!(
        df.err().unwrap(),
        RusticFramesError::MismatchedColumnLengths
    ));
}

#[test]
fn test_new_dataframe_duplicate_names() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let s2 = Series::from("col A", vec![4, 5, 6]);
    let df = DataFrame::new(vec![s1, s2]);
    assert!(df.is_err());
    assert!(matches!(
        df.err().unwrap(),
        RusticFramesError::DuplicateColumnName(name) if name == "col A"
    ));
}

#[test]
fn test_shape() {
    let df = create_test_dataframe();
    assert_eq!(df.shape(), (3, 2));
}

#[test]
fn test_shape_empty_dataframe() {
    let df = DataFrame::new(vec![]).unwrap();
    assert_eq!(df.shape(), (0, 0));
}

#[test]
fn test_shape_zero_rows() {
    let s1: Series = Series::from("col A", Vec::<i32>::new());
    let s2: Series = Series::from("col B", Vec::<&str>::new());
    let df = DataFrame::new(vec![s1, s2]).unwrap();
    assert_eq!(df.shape(), (0, 2));
}

#[test]
fn test_column_names() {
    let df = create_test_dataframe();
    let names = df.column_names();
    assert_eq!(names, vec!["col A", "col B"]);
}

#[test]
fn test_column_names_empty_dataframe() {
    let df = DataFrame::new(vec![]).unwrap();
    let names = df.column_names();
    assert!(names.is_empty());
}

#[test]
fn test_select_column_success() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let s2 = Series::from("col B", vec!["a", "b", "c"]);
    let df = DataFrame::new(vec![s1.clone(), s2]).unwrap();

    let selected_series = df.column("col A");
    assert!(selected_series.is_ok());

    let selected_series = selected_series.unwrap();
    assert_eq!(selected_series.name(), s1.name());
    assert_eq!(selected_series.len(), s1.len());
}

#[test]
fn test_select_column_not_found() {
    let df = create_test_dataframe();
    let result = df.column("col C");
    assert!(result.is_err());
    assert!(matches!(
        result.err().unwrap(),
        RusticFramesError::ColumnNotFound(name) if name == "col C"
    ));
}

#[test]
fn test_single_row_dataframe_operations() {
    let s1 = Series::from("col A", vec![42]);
    let s2 = Series::from("col B", vec!["x"]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    assert_eq!(df.shape(), (1, 2));
    assert_eq!(df.column_names(), vec!["col A", "col B"]);

    let row = df.row(0).unwrap();
    assert_eq!(row.len(), 2);
}

#[test]
fn test_single_column_dataframe() {
    let s = Series::from("only_col", vec![1, 2, 3, 4]);
    let df = DataFrame::new(vec![s]).unwrap();

    assert_eq!(df.shape(), (4, 1));
    assert_eq!(df.column_names(), vec!["only_col"]);
}

#[test]
fn test_single_row_filter() {
    let s1 = Series::from("val", vec![100]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let mask = Series::from("mask", vec![true]);
    let filtered = df.filter_by_mask(&mask).unwrap();
    assert_eq!(filtered.shape(), (1, 1));

    let mask_false = Series::from("mask", vec![false]);
    let empty = df.filter_by_mask(&mask_false).unwrap();
    assert_eq!(empty.shape(), (0, 1));
}

#[test]
fn test_single_row_sort() {
    let s1 = Series::from("val", vec![42]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let sorted_asc = df.sort_by_asc("val").unwrap();
    assert_eq!(sorted_asc.shape(), (1, 1));
    assert_eq!(sorted_asc.row(0).unwrap()[0], "42");
}

#[test]
fn test_filter_all_false_mask() {
    let s1 = Series::from("col A", vec![1, 2, 3, 4, 5]);
    let s2 = Series::from("col B", vec!["a", "b", "c", "d", "e"]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let all_false = Series::from("mask", vec![false, false, false, false, false]);
    let result = df.filter_by_mask(&all_false).unwrap();
    assert_eq!(result.shape(), (0, 2));
    assert_eq!(result.column_names(), vec!["col A", "col B"]);
}

#[test]
fn test_filter_all_true_mask() {
    let s1 = Series::from("col A", vec![1, 2, 3, 4, 5]);
    let s2 = Series::from("col B", vec!["a", "b", "c", "d", "e"]);
    let df = DataFrame::new(vec![s1.clone(), s2.clone()]).unwrap();

    let all_true = Series::from("mask", vec![true, true, true, true, true]);
    let result = df.filter_by_mask(&all_true).unwrap();
    assert_eq!(result.shape(), df.shape());

    // Verify data is preserved
    for i in 0..5 {
        let orig_row = df.row(i).unwrap();
        let filt_row = result.row(i).unwrap();
        assert_eq!(orig_row, filt_row);
    }
}

#[test]
fn test_filter_mask_wrong_length() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let wrong_len_mask = Series::from("mask", vec![true, false]);
    let result = df.filter_by_mask(&wrong_len_mask);
    assert!(result.is_err());
}

#[test]
fn test_filter_result_to_new_dataframe() {
    let s1 = Series::from("val", vec![1, 2, 3, 4, 5]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let mask = Series::from("mask", vec![true, false, true, false, true]);
    let filtered = df.filter_by_mask(&mask).unwrap();
    assert_eq!(filtered.shape(), (3, 1));

    // Verify the filtered result can be used as a new DataFrame
    let re_filtered = filtered
        .filter_by_mask(&Series::from("mask2", vec![true, true, true]))
        .unwrap();
    assert_eq!(re_filtered.shape(), (3, 1));
}

#[test]
fn test_add_column_wrong_length() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let wrong_len = Series::from("col B", vec![1, 2]);
    let result = df.add_column(wrong_len);
    assert!(result.is_err());
}

#[test]
fn test_add_column_duplicate_name() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let duplicate = Series::from("col A", vec![4, 5, 6]);
    let result = df.add_column(duplicate);
    assert!(result.is_err());
}

#[test]
fn test_rename_to_existing_name() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let s2 = Series::from("col B", vec![4, 5, 6]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let result = df.rename_column("col A", "col B");
    assert!(result.is_err());
}

#[test]
fn test_rename_nonexistent_column() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let result = df.rename_column("col X", "col Y");
    assert!(result.is_err());
}

#[test]
fn test_remove_nonexistent_column() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let result = df.remove_column("col B");
    assert!(result.is_err());
}

#[test]
fn test_column_operations_sequence() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    // Add column
    let bonus = Series::from("bonus", vec![10, 20, 30]);
    let df = df.add_column(bonus).unwrap();
    assert_eq!(df.shape(), (3, 2));

    // Rename column
    let df = df.rename_column("bonus", "bonus_new").unwrap();
    assert!(df.column("bonus_new").is_ok());

    // Remove column
    let df = df.remove_column("bonus_new").unwrap();
    assert_eq!(df.shape(), (3, 1));
}

#[test]
fn test_row_last_row() {
    let s1 = Series::from("val", vec![1, 2, 3, 4, 5]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let last_row = df.row(4).unwrap();
    assert_eq!(last_row[0], "5");

    let out_of_bounds = df.row(5);
    assert!(out_of_bounds.is_err());
}

#[test]
fn test_rows_empty_indices() {
    let s1 = Series::from("val", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let rows = df.rows(&[]).unwrap();
    assert_eq!(rows.len(), 0);
}

#[test]
fn test_rows_duplicates() {
    let s1 = Series::from("val", vec![1, 2, 3]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let rows = df.rows(&[0, 0, 1, 1]).unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0][0], "1");
    assert_eq!(rows[1][0], "1");
    assert_eq!(rows[2][0], "2");
    assert_eq!(rows[3][0], "2");
}

#[test]
fn test_rows_out_of_order() {
    let s1 = Series::from("val", vec![1, 2, 3, 4, 5]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let rows = df.rows(&[4, 2, 0]).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][0], "5");
    assert_eq!(rows[1][0], "3");
    assert_eq!(rows[2][0], "1");
}

#[test]
fn test_filter_by_mask_non_boolean() {
    let df = create_test_dataframe();
    let int_mask = Series::from("mask", vec![0i32, 1, 0]);
    let err = df.filter_by_mask(&int_mask);
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::TypeMismatch(_))));
}

#[test]
fn test_filter_by_mask_bool_mask() {
    let df = create_test_dataframe();
    let bool_mask = Series::from("mask", vec![true, false, true]);
    let err = df.filter_by_mask(&bool_mask);
    assert!(err.is_ok());
}

#[test]
fn test_duplicate_column_error_message() {
    let s1 = Series::from("name", vec![1i32, 2, 3]);
    let s2 = Series::from("name", vec![4i32, 5, 6]);
    let err = DataFrame::new(vec![s1, s2]).unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("duplicate column name"), "msg: {}", msg);
}

#[test]
fn test_mismatched_length_error_message() {
    let s1 = Series::from("a", vec![1i32, 2, 3]);
    let s2 = Series::from("b", vec![1i32, 2]);
    let err = DataFrame::new(vec![s1, s2]).unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("same length"), "msg: {}", msg);
}

#[test]
fn test_column_not_found_error_message() {
    let df = create_test_dataframe();
    let err = df.column("nonexistent").unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("column not found"), "msg: {}", msg);
}

#[test]
fn test_filter_large_partial_mask() {
    let vals: Vec<i32> = (0..25).collect();
    let s = Series::from("x", vals);
    let df = DataFrame::new(vec![s]).unwrap();
    let mask_vals: Vec<bool> = (0..25).map(|i| i % 2 == 0).collect();
    let mask = Series::from("mask", mask_vals);
    let filtered = df.filter_by_mask(&mask).unwrap();
    assert_eq!(filtered.shape().0, 13);
    for i in 0..filtered.shape().0 {
        let val: i32 = filtered.row(i).unwrap()[0].parse().unwrap();
        assert_eq!(val % 2, 0, "all values should be even, got {}", val);
    }
}

#[test]
fn test_shuffle_large_preserves_values() {
    let a: Vec<i32> = (0..25).collect();
    let b: Vec<String> = (0..25).map(|i| format!("v{}", i)).collect();
    let sa = Series::from("num", a);
    let sb = Series::from("label", b);
    let df = DataFrame::new(vec![sa, sb]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (25, 2));
    assert_eq!(shuffled.column_names(), vec!["num", "label"]);

    let mut orig_nums: Vec<i32> = (0..df.shape().0)
        .map(|i| df.row(i).unwrap()[0].parse::<i32>().unwrap())
        .collect();
    let mut shuf_nums: Vec<i32> = (0..shuffled.shape().0)
        .map(|i| shuffled.row(i).unwrap()[0].parse::<i32>().unwrap())
        .collect();
    orig_nums.sort();
    shuf_nums.sort();
    assert_eq!(orig_nums, shuf_nums);
}

#[test]
fn test_filter_dataframe_with_int64_column() {
    let a = Series::from("a", vec![1i64, 2, 3]);
    let mask = Series::from("m", vec![true, false, true]);
    let df = DataFrame::new(vec![a, mask.clone()]).unwrap();
    let result = df.filter_by_mask(&mask).unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_filter_dataframe_with_float32_column() {
    let a = Series::from("a", vec![1.0f32, 2.0, 3.0]);
    let mask = Series::from("m", vec![true, false, true]);
    let df = DataFrame::new(vec![a, mask.clone()]).unwrap();
    let result = df.filter_by_mask(&mask).unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_filter_dataframe_with_bool_column() {
    let a = Series::from("a", vec![true, false, true]);
    let mask = Series::from("m", vec![true, false, true]);
    let df = DataFrame::new(vec![a, mask.clone()]).unwrap();
    let result = df.filter_by_mask(&mask).unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_filter_mask_with_nulls() {
    let val = Series::from("v", vec![1i32, 2, 3]);
    let mask_values: Vec<Option<bool>> = vec![Some(true), None, Some(true)];
    let mask = Series::from("m", mask_values);
    let df = DataFrame::new(vec![val, mask.clone()]).unwrap();
    let result = df.filter_by_mask(&mask).unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_rename_column_preserves_date_format() {
    let d = Series::from_date32("d", vec![19701]).with_date_format("DD/MM/YYYY");
    let df = DataFrame::new(vec![d]).unwrap();
    let renamed = df.rename_column("d", "created").unwrap();
    assert_eq!(
        renamed.column("created").unwrap().value_at(0).unwrap(),
        "10/12/2023"
    );
}

#[test]
fn test_has_column() {
    let df = create_test_dataframe();
    assert!(df.has_column("col A"));
    assert!(!df.has_column("nonexistent"));
}

#[test]
fn test_dataframe_partial_eq_identical() {
    let df1 = create_test_dataframe();
    let df2 = create_test_dataframe();
    assert_eq!(df1, df2);
}

#[test]
fn test_dataframe_partial_eq_different_values() {
    let s1 = Series::from("col A", vec![1, 2, 3]);
    let s2 = Series::from("col B", vec!["a", "b", "c"]);
    let df1 = DataFrame::new(vec![s1, s2]).unwrap();
    let s3 = Series::from("col A", vec![1, 2, 4]);
    let s4 = Series::from("col B", vec!["a", "b", "c"]);
    let df2 = DataFrame::new(vec![s3, s4]).unwrap();
    assert_ne!(df1, df2);
}

#[test]
fn test_comparison_numeric_uint_types() {
    let s = Series::from("x", vec![1u32, 2, 3]);
    let mask = s.equal(Numeric::uint32(2)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "false");
    assert_eq!(mask.value_at(1).unwrap(), "true");
    assert_eq!(mask.value_at(2).unwrap(), "false");
}

#[test]
fn test_comparison_numeric_int8_int16() {
    let s = Series::from("x", vec![1i16, 2, 3]);
    let mask = s.greater_than(Numeric::int16(1)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "false");
    assert_eq!(mask.value_at(1).unwrap(), "true");
    assert_eq!(mask.value_at(2).unwrap(), "true");
}

#[test]
fn test_comparison_boolean_scalar() {
    let s = Series::from("x", vec![true, false, true]);
    let mask = s.equal(Numeric::boolean(true)).unwrap();
    assert_eq!(mask.value_at(0).unwrap(), "true");
    assert_eq!(mask.value_at(1).unwrap(), "false");
    assert_eq!(mask.value_at(2).unwrap(), "true");
}

#[test]
fn test_comparison_float64_nan_scalar() {
    let s = Series::from("x", vec![1.0, f64::NAN, 2.0]);
    let result = s.greater_than(Numeric::float64(0.0)).unwrap();
    assert_eq!(result.len(), 3);
}

#[test]
fn test_shuffle_float32_column() {
    let a = Series::from("a", vec![1.0f32, 2.0, 3.0]);
    let df = DataFrame::new(vec![a]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (3, 1));
}

#[test]
fn test_shuffle_float64_column() {
    let a = Series::from("a", vec![1.0, 2.0, 3.0]);
    let df = DataFrame::new(vec![a]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (3, 1));
}

#[test]
fn test_shuffle_int64_column() {
    let a = Series::from("a", vec![1i64, 2, 3]);
    let df = DataFrame::new(vec![a]).unwrap();
    let shuffled = df.shuffle().unwrap();
    assert_eq!(shuffled.shape(), (3, 1));
}

#[test]
fn test_display_aligns_non_ascii_and_uses_box_borders() {
    let df = DataFrame::new(vec![
        Series::from("nome", vec!["José", "Ana"]),
        Series::from("cidade", vec!["São Paulo", "Rio"]),
    ])
    .unwrap();
    let out = format!("{df}");
    assert!(
        !out.contains('-'),
        "ASCII '-' fill mixed into borders:\n{out}"
    );
    let widths: Vec<usize> = out
        .lines()
        .filter(|l| l.starts_with('│') || l.starts_with('┌') || l.starts_with('└'))
        .map(|l| l.chars().count())
        .collect();
    assert!(widths.windows(2).all(|w| w[0] == w[1]), "{out}");
    // Width follows characters, not bytes: "São Paulo" is 9 chars.
    assert!(out.contains("│ São Paulo │"), "{out}");
}

#[test]
fn test_display_timestamp_with_timezone() {
    use arrow::array::TimestampSecondArray;
    let s = Series::new(
        "ts",
        std::sync::Arc::new(TimestampSecondArray::from(vec![0i64]).with_timezone("UTC")),
    );
    assert_eq!(s.value_at(0).unwrap(), "1970-01-01 00:00:00");
    assert!(s.is_date());
    assert!(!format!("{s}").contains("Unsupported"));
}

// A frame with nulls, a NaN and a date column with its own format, for `head`.
fn head_sample() -> DataFrame {
    DataFrame::new(vec![
        Series::from("i", vec![Some(1i32), None, Some(3), Some(4), Some(5)]),
        Series::from(
            "f",
            vec![Some(0.5f64), Some(f64::NAN), None, Some(-0.0), Some(2.0)],
        ),
        Series::from("s", vec![Some("a"), Some("b"), None, Some("d"), Some("e")]),
        Series::from_date32("d", vec![19701, 19702, 19703, 19704, 19705])
            .with_date_format("DD/MM/YYYY"),
    ])
    .unwrap()
}

// Checks that `head` is the first `n` rows of `df` column by column: same
// names, dtypes and date formats, values equal to `Series::slice(0, n)`.
fn assert_head_of(df: &DataFrame, head: &DataFrame, n: usize) {
    assert_eq!(head.column_names(), df.column_names());
    assert_eq!(head.shape(), (n, df.shape().1));
    for (h, s) in head.columns().iter().zip(df.columns()) {
        assert_eq!(h.name(), s.name());
        assert_eq!(h.dtype(), s.dtype());
        assert_eq!(h.date_format, s.date_format);
        assert_eq!(h.data().as_ref(), s.slice(0, n).unwrap().data().as_ref());
    }
}

#[test]
fn test_head_takes_the_first_n_rows() {
    let df = head_sample();
    let head = df.head(2);
    assert_head_of(&df, &head, 2);
    assert_eq!(head.row(0).unwrap(), ["1", "0.5", "a", "10/12/2023"]);
    assert_eq!(head.row(1).unwrap(), ["null", "NaN", "b", "11/12/2023"]);
}

#[test]
fn test_head_of_exactly_len_rows_is_the_whole_frame() {
    let df = head_sample();
    let head = df.head(5);
    assert_head_of(&df, &head, 5);
    assert_eq!(head, df);
}

#[test]
fn test_head_past_the_end_is_the_whole_frame() {
    let df = head_sample();
    for n in [6, 100, usize::MAX] {
        let head = df.head(n);
        assert_head_of(&df, &head, 5);
        assert_eq!(head, df);
    }
}

#[test]
fn test_head_of_zero_keeps_names_dtypes_and_date_formats() {
    let df = head_sample();
    let head = df.head(0);
    assert_head_of(&df, &head, 0);
    assert_eq!(head.shape(), (0, 4));
    assert_eq!(
        head.column("d").unwrap().date_format.as_deref(),
        Some("DD/MM/YYYY")
    );
}

#[test]
fn test_head_of_an_empty_frame() {
    let no_columns = DataFrame::new(vec![]).unwrap();
    assert_eq!(no_columns.head(3).shape(), (0, 0));
    let no_rows = head_sample().head(0);
    let head = no_rows.head(3);
    assert_head_of(&no_rows, &head, 0);
}
