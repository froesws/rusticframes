use crate::{DataFrame, Numeric, RusticFramesError, Series};
use arrow::array::Array;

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

    let selected_series = df.select("col A");
    assert!(selected_series.is_ok());

    let selected_series = selected_series.unwrap();
    assert_eq!(selected_series.name(), s1.name());
    assert_eq!(selected_series.len(), s1.len());
}

#[test]
fn test_select_column_not_found() {
    let df = create_test_dataframe();
    let result = df.select("col C");
    assert!(result.is_err());
    assert!(matches!(
        result.err().unwrap(),
        RusticFramesError::ColumnNotFound(name) if name == "col C"
    ));
}

// ============================================================================
// NEW TESTS: EDGE CASES & HIGH PRIORITY COVERAGE
// ============================================================================

// --- SINGLE ROW DATAFRAME OPERATIONS ---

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

// --- FILTER EDGE CASES ---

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

// --- SORT EDGE CASES ---

#[test]
fn test_sort_above_parallel_threshold_asc() {
    // Long enough to take the parallel sort when the `rayon` feature is
    // enabled; the result must be sorted either way.
    let len = 200_000usize;
    let vals: Vec<i32> = (0..len).map(|i| ((len - i - 1) % 100_000) as i32).collect();
    let df = DataFrame::new(vec![Series::from("v", vals)]).unwrap();
    let sorted = df.sort_by_asc("v").unwrap();
    let col = sorted.select("v").unwrap();
    let arr = col.as_primitive::<arrow::array::Int32Array>().unwrap();
    for i in 1..len {
        assert!(arr.value(i - 1) <= arr.value(i), "out of order at {i}");
    }
}

#[test]
fn test_sort_above_parallel_threshold_desc_with_nulls() {
    let len = 200_000usize;
    let vals: Vec<Option<f64>> = (0..len)
        .map(|i| match i % 5 {
            0 => None,
            1 => Some(f64::NAN),
            _ => Some((i % 50_000) as f64),
        })
        .collect();
    let df = DataFrame::new(vec![Series::from("v", vals)]).unwrap();
    let sorted = df.sort_by_desc("v").unwrap();
    let col = sorted.select("v").unwrap();
    let arr = col.as_primitive::<arrow::array::Float64Array>().unwrap();
    // Values descending, then the missing ones (null and NaN) last.
    let n_missing = 2 * len / 5;
    assert!(!arr.is_null(0));
    assert_eq!(arr.value(0), 49_999.0);
    for i in 0..len - n_missing {
        assert!(!arr.is_null(i) && !arr.value(i).is_nan(), "row {i}");
    }
    for i in len - n_missing..len {
        assert!(arr.is_null(i) || arr.value(i).is_nan(), "row {i}");
    }
    for i in 1..len - n_missing {
        assert!(
            arr.value(i - 1) >= arr.value(i),
            "out of order at {i}: {} >= {}",
            arr.value(i - 1),
            arr.value(i)
        );
    }
}

#[test]
fn test_sort_string_keys_above_parallel_threshold() {
    let len = 200_000usize;
    let keys: Vec<String> = (0..len)
        .map(|i| format!("k{:06}", (len - i - 1) % 50_000))
        .collect();
    let df = DataFrame::new(vec![Series::from("s", keys)]).unwrap();
    let sorted = df.sort_by_asc("s").unwrap();
    let col = sorted.select("s").unwrap();
    let arr = col.as_primitive::<arrow::array::StringArray>().unwrap();
    for i in 1..len {
        assert!(arr.value(i - 1) <= arr.value(i), "out of order at {i}");
    }
}

#[test]
fn test_sort_preserves_row_integrity() {
    let s1 = Series::from("age", vec![30, 25, 35, 25, 40]);
    let s2 = Series::from("name", vec!["Alice", "Bob", "Charlie", "David", "Eve"]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let sorted = df.sort_by_asc("age").unwrap();

    // Verify that names follow their corresponding ages
    let ages_col = sorted.select("age").unwrap();
    let names_col = sorted.select("name").unwrap();

    // Check names are with their correct ages after sort
    assert_eq!(ages_col.value_to_string(0), "25");
    assert_eq!(ages_col.value_to_string(1), "25");

    // Names should be Bob and David in some order (both age 25)
    let name_0 = names_col.value_to_string(0);
    let name_1 = names_col.value_to_string(1);
    assert!((name_0 == "Bob" && name_1 == "David") || (name_0 == "David" && name_1 == "Bob"));
}

#[test]
fn test_sort_uniform_values() {
    let s1 = Series::from("val", vec![5, 5, 5, 5, 5]);
    let s2 = Series::from("idx", vec![0, 1, 2, 3, 4]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let sorted = df.sort_by_asc("val").unwrap();
    assert_eq!(sorted.shape(), (5, 2));

    // All values should still be 5
    let vals = sorted.select("val").unwrap();
    for i in 0..5 {
        assert_eq!(vals.value_to_string(i), "5");
    }
}

#[test]
fn test_sort_descending_strings() {
    let s1 = Series::from("names", vec!["Charlie", "Alice", "Bob", "David"]);
    let df = DataFrame::new(vec![s1]).unwrap();

    let sorted = df.sort_by_desc("names").unwrap();
    let names = sorted.select("names").unwrap();

    // Should be in reverse alphabetical order
    let v0 = names.value_to_string(0);
    let v1 = names.value_to_string(1);
    let v2 = names.value_to_string(2);
    let v3 = names.value_to_string(3);

    assert!(v0 >= v1);
    assert!(v1 >= v2);
    assert!(v2 >= v3);
}

// --- COLUMN MANAGEMENT EDGE CASES ---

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
    assert!(df.select("bonus_new").is_ok());

    // Remove column
    let df = df.remove_column("bonus_new").unwrap();
    assert_eq!(df.shape(), (3, 1));
}

// --- GET ROW/ROWS EDGE CASES ---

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

// --- GROUP BY EDGE CASES ---

#[test]
fn test_groupby_single_group() {
    let s1 = Series::from("category", vec!["A", "A", "A", "A"]);
    let s2 = Series::from("value", vec![10, 20, 30, 40]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let grouped = df.group_by("category").unwrap();
    let result = grouped.count().unwrap();

    assert_eq!(result.shape().0, 1);
    assert_eq!(result.row(0).unwrap()[1], "4");
}

#[test]
fn test_groupby_all_unique() {
    let s1 = Series::from("id", vec![1, 2, 3, 4, 5]);
    let s2 = Series::from("val", vec![10, 20, 30, 40, 50]);
    let df = DataFrame::new(vec![s1, s2]).unwrap();

    let grouped = df.group_by("id").unwrap();
    let result = grouped.count().unwrap();

    assert_eq!(result.shape().0, 5);
    for i in 0..5 {
        assert_eq!(result.row(i).unwrap()[1], "1");
    }
}

#[test]
fn test_groupby_above_parallel_threshold() {
    // 2000 groups: enough to take the parallel path when the `rayon`
    // feature is enabled. Keys must come out in deterministic order and
    // the aggregations must match either way.
    let n_groups = 2000usize;
    let rows_per_group = 100usize;
    let len = n_groups * rows_per_group;
    let keys: Vec<i32> = (0..len).map(|i| (i / rows_per_group) as i32).collect();
    let vals: Vec<i32> = (0..len).map(|i| (i % rows_per_group) as i32).collect();
    let df = DataFrame::new(vec![Series::from("k", keys), Series::from("v", vals)]).unwrap();

    let grouped = df.group_by("k").unwrap();
    assert_eq!(grouped.count().unwrap().shape(), (n_groups, 2));

    let sums = grouped.sum("v").unwrap();
    let means = grouped.mean("v").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();

    let expected_sum = ((rows_per_group as f64) * (rows_per_group as f64 - 1.0) / 2.0).to_string();
    let expected_mean = ((rows_per_group as f64 - 1.0) / 2.0).to_string();
    for g in 0..n_groups {
        assert_eq!(sums.row(g).unwrap()[0], g.to_string(), "sum key order");
        assert_eq!(sums.row(g).unwrap()[1], expected_sum, "sum group {g}");
        assert_eq!(means.row(g).unwrap()[1], expected_mean, "mean group {g}");
        assert_eq!(mins.row(g).unwrap()[1], "0", "min group {g}");
        assert_eq!(maxs.row(g).unwrap()[1], "99", "max group {g}");
    }
}

#[test]
fn test_groupby_string_above_parallel_threshold() {
    // String keys exercise the borrowed-key group map in the parallel path.
    let n_groups = 1500usize;
    let len = n_groups * 50;
    let keys: Vec<String> = (0..len).map(|i| format!("group-{:04}", i / 50)).collect();
    let vals: Vec<i32> = (0..len).map(|i| (i % 50) as i32).collect();
    let df = DataFrame::new(vec![Series::from("k", keys), Series::from("v", vals)]).unwrap();

    let grouped = df.group_by("k").unwrap();
    let counts = grouped.count().unwrap();
    assert_eq!(counts.shape(), (n_groups, 2));
    for g in 0..n_groups {
        assert_eq!(counts.row(g).unwrap()[0], format!("group-{g:04}"));
        assert_eq!(counts.row(g).unwrap()[1], "50");
    }
}

#[test]
fn test_groupby_min_max_nan_above_parallel_threshold() {
    // At scale, NaN must still be skipped per group, and an all-NaN group
    // must return NaN (not +/- infinity from the sentinels).
    let n_groups = 1500usize;
    let per_group = 100usize;
    let len = n_groups * per_group;
    let keys: Vec<i32> = (0..len).map(|i| (i / per_group) as i32).collect();
    let vals: Vec<f64> = (0..len)
        .map(|i| {
            let g = i / per_group;
            let pos = i % per_group;
            if g == 7 || pos == 0 {
                f64::NAN
            } else {
                pos as f64
            }
        })
        .collect();
    let df = DataFrame::new(vec![Series::from("k", keys), Series::from("v", vals)]).unwrap();

    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();
    for g in 0..n_groups {
        let min_row = mins.row(g).unwrap();
        let max_row = maxs.row(g).unwrap();
        if g == 7 {
            assert_eq!(min_row[1], "null", "all-NaN group min {g}");
            assert_eq!(max_row[1], "null", "all-NaN group max {g}");
        } else {
            assert_eq!(min_row[1], "1", "min group {g}");
            assert_eq!(max_row[1], "99", "max group {g}");
        }
    }
}

// Helper for join tests: creates a departments DataFrame (4 rows, 2 cols).
fn load_departments() -> DataFrame {
    let dept_id = Series::from("department_id", vec![10i32, 20, 30, 50]);
    let dept_name = Series::from(
        "department_name",
        vec!["Engineering", "Marketing", "Sales", "Finance"],
    );
    DataFrame::new(vec![dept_id, dept_name]).unwrap()
}

// Helper for join tests: creates an employees DataFrame (5 rows, 3 cols).
fn load_employees() -> DataFrame {
    let emp_id = Series::from("employee_id", vec![1i32, 2, 3, 4, 5]);
    let emp_name = Series::from(
        "employee_name",
        vec!["Alice", "Bob", "Charlie", "David", "Eve"],
    );
    let dept_id = Series::from("department_id", vec![10i32, 20, 40, 10, 30]);
    DataFrame::new(vec![emp_id, emp_name, dept_id]).unwrap()
}

// Helper for groupby tests: builds a DataFrame from a list of (name, Vec<i32>) pairs.
// All columns are Int32; useful for quick construction of test DataFrames.
fn make_int_df(columns: Vec<(&str, Vec<i32>)>) -> DataFrame {
    let series: Vec<Series> = columns
        .into_iter()
        .map(|(name, vals)| Series::from(name, vals))
        .collect();
    DataFrame::new(series).unwrap()
}

#[test]
fn test_join_inner_basic() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_inner(&dept, "department_id", "department_id")
        .unwrap();

    assert_eq!(result.shape().0, 4);
    let cols = result.column_names();
    assert!(cols.contains(&"employee_name"));
    assert!(cols.contains(&"department_name"));
    assert!(!cols.contains(&"employee_id_right"));

    let mut names: Vec<_> = (0..result.shape().0)
        .map(|i| {
            let r = result.row(i).unwrap();
            format!("{}|{}", r[1], r[3])
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec![
            "Alice|Engineering",
            "Bob|Marketing",
            "David|Engineering",
            "Eve|Sales",
        ]
    );
}

#[test]
fn test_join_inner_no_matches_returns_empty() {
    let emp = load_employees();
    let small = make_int_df(vec![("id", vec![99i32]), ("x", vec![0])]);
    let result = emp.join_inner(&small, "employee_id", "id").unwrap();
    assert_eq!(result.shape().0, 0);
}

#[test]
fn test_join_inner_one_to_many() {
    let left = make_int_df(vec![("a", vec![1i32, 2]), ("b", vec![10, 20])]);
    let right = DataFrame::new(vec![
        Series::from("a", vec![1i32, 1, 2]),
        Series::from("c", vec!["foo", "bar", "baz"]),
    ])
    .unwrap();
    let result = left.join_inner(&right, "a", "a").unwrap();
    assert_eq!(result.shape().0, 3);
}

#[test]
fn test_join_left_keeps_unmatched() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_left(&dept, "department_id", "department_id")
        .unwrap();

    assert_eq!(result.shape().0, 5);
    let charlie = result.rows(&[2]).unwrap();
    assert_eq!(charlie[0][1], "Charlie");
    assert_eq!(charlie[0][3], "null");
}

#[test]
fn test_join_left_all_right_cols_null_for_unmatched() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_left(&dept, "department_id", "department_id")
        .unwrap();

    let row3 = result.row(2).unwrap();
    assert_eq!(row3[1], "Charlie");
    assert!(row3[3] == "null");
}

#[test]
fn test_join_inner_above_parallel_threshold() {
    // Left side long enough to take the parallel path when the `rayon`
    // feature is enabled; output must keep left-row order either way.
    let len = 200_000usize;
    let left_ids: Vec<i32> = (0..len).map(|i| i as i32).collect();
    let left_vals: Vec<i32> = (0..len).map(|i| (i % 1000) as i32).collect();
    let left = DataFrame::new(vec![
        Series::from("id", left_ids),
        Series::from("v", left_vals),
    ])
    .unwrap();

    let right_ids: Vec<i32> = (0..len).step_by(2).map(|i| i as i32).collect();
    let right_vals: Vec<i32> = right_ids.iter().map(|i| i * 10).collect();
    let right = DataFrame::new(vec![
        Series::from("id", right_ids),
        Series::from("w", right_vals),
    ])
    .unwrap();

    let joined = left.join_inner(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len / 2, 3));
    // Spot-check that left-row order is preserved in the output.
    let first = joined.row(0).unwrap();
    assert_eq!(first[0], "0");
    assert_eq!(first[2], "0");
    let last = joined.row(len / 2 - 1).unwrap();
    assert_eq!(last[0], (len - 2).to_string());
}

#[test]
fn test_join_left_above_parallel_threshold_with_unmatched() {
    // Every third left row matches; the rest must produce null right columns
    // while the output keeps left-row order.
    let len = 200_000usize;
    let left_ids: Vec<i32> = (0..len).map(|i| i as i32).collect();
    let left = DataFrame::new(vec![Series::from("id", left_ids)]).unwrap();
    let right_ids: Vec<i32> = (0..len).step_by(3).map(|i| i as i32).collect();
    let right = DataFrame::new(vec![
        Series::from("id", right_ids),
        Series::from("w", vec![1i32; (0..len).step_by(3).count()]),
    ])
    .unwrap();

    let joined = left.join_left(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len, 2));
    assert_eq!(joined.row(0).unwrap()[1], "1");
    assert_eq!(joined.row(1).unwrap()[1], "null");
    assert_eq!(joined.row(2).unwrap()[1], "null");
    assert_eq!(joined.row(3).unwrap()[1], "1");
}

#[test]
fn test_join_outer_above_parallel_threshold() {
    // Outer join through the parallel scan, including the sequential
    // right-only row append: half the left rows match, half are unmatched,
    // and one right row has no left counterpart.
    let len = 200_000usize;
    let left = DataFrame::new(vec![Series::from(
        "id",
        (0..len).map(|i| i as i32).collect::<Vec<_>>(),
    )])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", (0..100_000).collect::<Vec<i32>>()),
        Series::from("w", vec![7i32; 100_000]),
    ])
    .unwrap();

    let joined = left.join_outer(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len, 2));
    assert_eq!(joined.row(0).unwrap()[1], "7");
    assert_eq!(joined.row(99_999).unwrap()[1], "7");
    assert_eq!(joined.row(100_000).unwrap()[0], "100000");
    assert_eq!(joined.row(100_000).unwrap()[1], "null");
    assert_eq!(joined.row(len - 1).unwrap()[0], "199999");
    assert_eq!(joined.row(len - 1).unwrap()[1], "null");
}

#[test]
fn test_join_outer_above_parallel_threshold_right_only_rows() {
    // The right-only row (id 300000) must be appended after the matched
    // and unmatched-left rows, with the key overlaid on the key column.
    let len = 200_000usize;
    let left = DataFrame::new(vec![Series::from(
        "id",
        (0..len).map(|i| i as i32).collect::<Vec<_>>(),
    )])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", (0..100_000).chain([300_000]).collect::<Vec<i32>>()),
        Series::from("w", vec![7i32; 100_001]),
    ])
    .unwrap();

    let joined = left.join_outer(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (len + 1, 2));
    let last = joined.row(len).unwrap();
    assert_eq!(last[0], "300000");
    assert_eq!(last[1], "7");
}

#[test]
fn test_join_inner_string_keys_above_parallel_threshold() {
    let len = 200_000usize;
    let left = DataFrame::new(vec![Series::from(
        "k",
        (0..len)
            .map(|i| format!("key-{}", i % 100_000))
            .collect::<Vec<_>>(),
    )])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from(
            "k",
            (0..100_000)
                .map(|i| format!("key-{}", i))
                .collect::<Vec<_>>(),
        ),
        Series::from("w", vec![3i32; 100_000]),
    ])
    .unwrap();

    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (len, 2));
    assert_eq!(joined.row(0).unwrap()[0], "key-0");
    assert_eq!(joined.row(1).unwrap()[0], "key-1");
    assert_eq!(joined.row(len - 1).unwrap()[0], "key-99999");
}

#[test]
fn test_join_outer_keeps_all_both_sides() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_outer(&dept, "department_id", "department_id")
        .unwrap();

    let rows = result.shape().0;
    assert!(rows >= 5);
    assert!(rows <= 7);

    let seen_depts: Vec<String> = (0..rows)
        .map(|i| {
            let r = result.row(i).unwrap();
            format!("{}|{}", r[3], r[1])
        })
        .collect();

    assert!(seen_depts.contains(&"Finance|null".to_string()));
    assert!(seen_depts.contains(&"null|Charlie".to_string()));
}

#[test]
fn test_join_outer_unmatched_right_row() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_outer(&dept, "department_id", "department_id")
        .unwrap();

    let finance_row = (0..result.shape().0)
        .find(|&i| {
            let r = result.row(i).unwrap();
            r[3] == "Finance"
        })
        .map(|i| result.row(i).unwrap());

    assert!(finance_row.is_some());
    let fr = finance_row.unwrap();
    assert_eq!(fr[3], "Finance");
    assert_eq!(fr[1], "null");
}

#[test]
fn test_join_outer_unmatched_left_row() {
    let emp = load_employees();
    let dept = load_departments();
    let result = emp
        .join_outer(&dept, "department_id", "department_id")
        .unwrap();

    let charlie_row = (0..result.shape().0)
        .find(|&i| {
            let r = result.row(i).unwrap();
            r[1] == "Charlie"
        })
        .map(|i| result.row(i).unwrap());

    assert!(charlie_row.is_some());
    let cr = charlie_row.unwrap();
    assert_eq!(cr[1], "Charlie");
    assert_eq!(cr[3], "null");
}

#[test]
fn test_join_outer_null_left_key_keeps_null() {
    // Regression: the outer-join key overlay used to read the raw buffer
    // value for null left keys instead of producing a null.
    let left = DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), None]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![Some(1i32), Some(2)]),
        Series::from("rv", vec![100i32, 200]),
    ])
    .unwrap();

    let joined = left.join_outer(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 3);

    let rows: Vec<Vec<String>> = (0..joined.shape().0)
        .map(|i| joined.row(i).unwrap())
        .collect();
    // Unmatched left row with null key: key column stays null.
    assert!(rows.contains(&vec![
        "null".to_string(),
        "20".to_string(),
        "null".to_string()
    ]));
    // Right-only row overlays the right key value.
    assert!(rows.contains(&vec![
        "2".to_string(),
        "null".to_string(),
        "200".to_string()
    ]));
}

#[test]
fn test_join_column_collision_renames() {
    let left = make_int_df(vec![("id", vec![1i32]), ("name", vec![10])]);
    let right = make_int_df(vec![("id", vec![1i32]), ("name", vec![20])]);
    let result = left.join_inner(&right, "id", "id").unwrap();
    let cols = result.column_names();
    assert!(cols.contains(&"name"));
    assert!(cols.contains(&"name_right"));
}

#[test]
fn test_join_column_collision_double_rename_unique() {
    let left = make_int_df(vec![("id", vec![1i32]), ("name", vec![10])]);
    let right = make_int_df(vec![
        ("id", vec![1i32]),
        ("name", vec![20]),
        ("name_right", vec![30]),
    ]);
    let result = left.join_inner(&right, "id", "id").unwrap();
    let cols = result.column_names();
    assert!(cols.contains(&"name"));
    assert!(cols.contains(&"name_right"));
    assert!(cols.contains(&"name_right_right"));
    assert_eq!(cols.len(), 4);
}

#[test]
fn test_groupby_string_null_keys_form_a_group() {
    let key = Series::from("k", vec![Some("a"), None, Some("a")]);
    let val = Series::from("v", vec![1i32, 2, 3]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let counts = grouped.count().unwrap();
    assert_eq!(counts.shape().0, 2);
    assert_eq!(counts.row(1).unwrap(), ["null", "1"]);
    let keys = counts.column_names();
    assert_eq!(keys.len(), 2);
}

#[test]
fn test_join_string_null_key_does_not_match_literal_null() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![Some("null"), None]),
        Series::from("lv", vec![1i32, 2]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![Some("null")]),
        Series::from("rv", vec![10i32]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 1);
}

#[test]
fn test_join_error_key_not_found() {
    let df = load_employees();
    let err = df.join_inner(&df, "missing", "employee_id");
    assert!(err.is_err());
    assert!(matches!(err, Err(RusticFramesError::ColumnNotFound(_))));
}

// ============================================================================
// NEW TESTS: Error paths, unsupported types, date joins
// ============================================================================

// --- GROUP H: DataFrame error paths ---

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
fn test_groupby_sum_unsupported_type() {
    let cat = Series::from("cat", vec!["a", "b", "a"]);
    let val = Series::from("val", vec!["x", "y", "z"]);
    let df = DataFrame::new(vec![cat, val]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let err = grouped.sum("val");
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_groupby_mean_unsupported_type() {
    let cat = Series::from("cat", vec!["a", "b"]);
    let val = Series::from("val", vec!["x", "y"]);
    let df = DataFrame::new(vec![cat, val]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let err = grouped.mean("val");
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

#[test]
fn test_groupby_min_unsupported_type() {
    let cat = Series::from("cat", vec!["a", "b"]);
    let val = Series::from("val", vec!["x", "y"]);
    let df = DataFrame::new(vec![cat, val]).unwrap();
    let grouped = df.group_by("cat").unwrap();
    let err = grouped.min("val");
    assert!(err.is_err());
    assert!(matches!(
        err,
        Err(RusticFramesError::OperationNotSupported(_))
    ));
}

// --- GROUP I: Join with Date64 and TimestampMs keys ---

#[test]
fn test_join_with_date64_key() {
    let left = DataFrame::new(vec![
        Series::from_date64("d", vec![0, 86400000, 2 * 86400000]),
        Series::from("val", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from_date64("d", vec![0, 2 * 86400000]),
        Series::from("score", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "d", "d").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_with_timestamp_ms_key() {
    let left = DataFrame::new(vec![
        Series::from_timestamp_ms("ts", vec![0, 1000, 2000]),
        Series::from("val", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from_timestamp_ms("ts", vec![0, 2000]),
        Series::from("score", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "ts", "ts").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_groupby_timestamp_second_key() {
    let key = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![1i64, 1, 2])),
    );
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("ts").unwrap();
    let counts = grouped.count().unwrap();
    assert_eq!(counts.shape().0, 2);
}

#[test]
fn test_join_with_timestamp_second_key() {
    let left = DataFrame::new(vec![
        Series::new(
            "ts",
            std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![0i64, 1, 2])),
        ),
        Series::from("val", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::new(
            "ts",
            std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![0i64, 2])),
        ),
        Series::from("score", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "ts", "ts").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_groupby_float_distinct_values_not_merged() {
    let key = Series::from("k", vec![1.5f64, 1.500_000_000_000_000_2, 1.5]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let counts = grouped.count().unwrap();
    assert_eq!(counts.shape().0, 2);
}

#[test]
fn test_groupby_float_key_column_keeps_type() {
    let key = Series::from("k", vec![1.5f64, 2.0, 1.5]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().count().unwrap();
    // The key column keeps the original Float64 dtype, so values render as
    // numbers instead of raw bit patterns.
    assert_eq!(sorted_rows(&counts), vec![vec!["1.5", "2"], vec!["2", "1"]]);
}

#[test]
fn test_groupby_date32_key_column_keeps_type() {
    let key = Series::from_date32("d", vec![19701, 19702, 19701]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("d").unwrap().count().unwrap();
    assert_eq!(
        sorted_rows(&counts),
        vec![vec!["2023-12-10", "2"], vec!["2023-12-11", "1"]]
    );
}

#[test]
fn test_groupby_deterministic_key_order() {
    let key = Series::from("k", vec!["b", "a", "c", "a"]);
    let val = Series::from("v", vec![1i32, 2, 3, 4]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().count().unwrap();
    let keys: Vec<String> = (0..counts.shape().0)
        .map(|i| counts.row(i).unwrap()[0].clone())
        .collect();
    assert_eq!(keys, vec!["a", "b", "c"]);
}

#[test]
fn test_join_utf8_numeric_key_domain_error() {
    let left = DataFrame::new(vec![Series::from("k", vec!["a", "b"])]).unwrap();
    let right = DataFrame::new(vec![Series::from("k", vec![1i32, 2])]).unwrap();
    let err = left.join_inner(&right, "k", "k").unwrap_err();
    assert!(matches!(err, RusticFramesError::TypeMismatch(_)));
}

#[test]
fn test_join_cross_numeric_domain_unified() {
    // Int32 and Float64 keys compare in the f64 domain: 1 == 1.0.
    let left = DataFrame::new(vec![
        Series::from("k", vec![1i32, 2]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0f64, 3.0]),
        Series::from("rv", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 1);
    assert_eq!(joined.row(0).unwrap(), vec!["1", "10", "100"]);
}

// --- GROUP J: Sort with Int64 and Float32 ---

#[test]
fn test_sort_by_int64() {
    let s = Series::from("x", vec![3i64, 1, 2]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "3");
}

#[test]
fn test_sort_by_float32() {
    let s = Series::from("x", vec![3.0f32, 1.0, 2.0]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "3");
}

// --- GROUP K: Error message assertions ---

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
    let err = df.select("nonexistent").unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("column not found"), "msg: {}", msg);
}

// ============================================================================
// GROUP M: Larger data tests (20-30 elements)
// ============================================================================

#[test]
fn test_sort_large_ascending_int32() {
    let mut vals: Vec<i32> = (0..20).rev().collect();
    let s = Series::from("x", vals.clone());
    let labels: Vec<String> = (0..20).map(|i| format!("n{}", i)).collect();
    let l = Series::from("label", labels);
    let df = DataFrame::new(vec![s, l]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    vals.sort();
    for (i, &expected) in vals.iter().enumerate() {
        let val: i32 = sorted.row(i).unwrap()[0].parse().unwrap();
        assert_eq!(val, expected, "mismatch at position {}", i);
    }
}

#[test]
fn test_sort_large_descending_string() {
    let vals: Vec<&str> = vec![
        "pear",
        "apple",
        "banana",
        "kiwi",
        "orange",
        "grape",
        "mango",
        "lemon",
        "cherry",
        "apricot",
        "plum",
        "fig",
        "date",
        "elderberry",
        "coconut",
        "lime",
        "papaya",
        "tangerine",
        "pomegranate",
        "strawberry",
    ];
    let s = Series::from("fruits", vals);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("fruits").unwrap();
    for i in 1..sorted.shape().0 {
        let prev = sorted.row(i - 1).unwrap()[0].clone();
        let curr = sorted.row(i).unwrap()[0].clone();
        assert!(
            prev >= curr,
            "desc sort fail at {}: '{}' < '{}'",
            i,
            prev,
            curr
        );
    }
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
fn test_groupby_large_three_groups() {
    let cats: Vec<&str> = (0..30)
        .map(|i| match i % 3 {
            0 => "a",
            1 => "b",
            _ => "c",
        })
        .collect();
    let vals: Vec<i32> = (1..=30).collect();
    let cat_s = Series::from("cat", cats);
    let val_s = Series::from("val", vals);
    let df = DataFrame::new(vec![cat_s, val_s]).unwrap();
    let grouped = df.group_by("cat").unwrap();

    let counts = grouped.count().unwrap();
    for i in 0..counts.shape().0 {
        let c: i32 = counts.row(i).unwrap()[1].parse().unwrap();
        assert_eq!(c, 10, "each group should have 10 rows");
    }

    let sums = grouped.sum("val").unwrap();
    for i in 0..sums.shape().0 {
        let s: f64 = sums.row(i).unwrap()[1].parse().unwrap();
        assert!(s > 0.0, "sum should be positive");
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

// ============================================================================
// EXPANDED COVERAGE: Sort NaN, join String/Float64/Boolean, groupby numeric keys,
// filter types, comparison, has_column, PartialEq
// ============================================================================

#[test]
fn test_sort_float32_with_nan() {
    let s = Series::from("x", vec![1.0f32, f32::NAN, 2.0f32, f32::NAN, 0.5f32]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.shape(), (5, 1));
}

#[test]
fn test_sort_float64_with_nan() {
    let s = Series::from("x", vec![1.0f64, f64::NAN, 2.0f64, f64::NAN, 0.5f64]);
    let df = DataFrame::new(vec![s]).unwrap();

    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.shape(), (5, 1));
    // NaN is a missing value and sorts last in both directions.
    assert_eq!(sorted.row(0).unwrap()[0], "0.5");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "2");
    assert_eq!(sorted.row(3).unwrap()[0], "NaN");
    assert_eq!(sorted.row(4).unwrap()[0], "NaN");

    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "0.5");
    assert_eq!(sorted.row(3).unwrap()[0], "NaN");
    assert_eq!(sorted.row(4).unwrap()[0], "NaN");
}

#[test]
fn test_sort_by_boolean_column() {
    let key = Series::from("key", vec![true, false, true]);
    let val = Series::from("val", vec![1i32, 2, 3]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let sorted = df.sort_by_asc("key").unwrap();
    assert_eq!(sorted.shape(), (3, 2));
}

#[test]
fn test_sort_int64_descending() {
    let s = Series::from("x", vec![1i64, 5, 3]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "5");
    assert_eq!(sorted.row(1).unwrap()[0], "3");
    assert_eq!(sorted.row(2).unwrap()[0], "1");
}

#[test]
fn test_sort_nulls_last_ascending_int() {
    let s = Series::from("x", vec![Some(2i32), None, Some(1)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_descending_int() {
    let s = Series::from("x", vec![Some(2i32), None, Some(1)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_ascending_float() {
    let s = Series::from("x", vec![Some(2.0f64), None, Some(1.0)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "1");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_descending_float() {
    let s = Series::from("x", vec![Some(2.0f64), None, Some(1.0)]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "2");
    assert_eq!(sorted.row(1).unwrap()[0], "1");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_nulls_last_string() {
    let s = Series::from("x", vec![Some("b"), None, Some("a")]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "a");
    assert_eq!(sorted.row(1).unwrap()[0], "b");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "b");
    assert_eq!(sorted.row(1).unwrap()[0], "a");
    assert_eq!(sorted.row(2).unwrap()[0], "null");
}

#[test]
fn test_sort_float32_descending() {
    let s = Series::from("x", vec![1.0f32, 3.0, 2.0]);
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_desc("x").unwrap();
    assert_eq!(sorted.row(0).unwrap()[0], "3");
    assert_eq!(sorted.row(1).unwrap()[0], "2");
    assert_eq!(sorted.row(2).unwrap()[0], "1");
}

#[test]
fn test_sort_empty_dataframe() {
    let s = Series::from("x", Vec::<i32>::new());
    let df = DataFrame::new(vec![s]).unwrap();
    let sorted = df.sort_by_asc("x").unwrap();
    assert_eq!(sorted.shape(), (0, 1));
}

#[test]
fn test_sort_timestamp_second() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![
            30i64, 10, 20,
        ])),
    );
    let df = DataFrame::new(vec![ts]).unwrap();

    let sorted = df.sort_by_asc("ts").unwrap();
    let arr = sorted
        .select("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampSecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![10, 20, 30]);

    let sorted = df.sort_by_desc("ts").unwrap();
    let arr = sorted
        .select("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampSecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![30, 20, 10]);
}

#[test]
fn test_sort_timestamp_microsecond() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampMicrosecondArray::from(vec![
            3_000_000i64,
            1_000_000,
            2_000_000,
        ])),
    );
    let df = DataFrame::new(vec![ts]).unwrap();
    let sorted = df.sort_by_asc("ts").unwrap();
    let arr = sorted
        .select("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampMicrosecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![1_000_000, 2_000_000, 3_000_000]);
}

#[test]
fn test_sort_timestamp_nanosecond() {
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampNanosecondArray::from(vec![
            30i64, 10, 20,
        ])),
    );
    let df = DataFrame::new(vec![ts]).unwrap();
    let sorted = df.sort_by_asc("ts").unwrap();
    let arr = sorted
        .select("ts")
        .unwrap()
        .as_primitive::<arrow::array::TimestampNanosecondArray>()
        .unwrap();
    let vals: Vec<i64> = (0..arr.len()).map(|i| arr.value(i)).collect();
    assert_eq!(vals, vec![10, 20, 30]);
}

#[test]
fn test_join_on_string_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec!["a", "b", "c"]),
        Series::from("lv", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec!["a", "c", "d"]),
        Series::from("rv", vec![10i32, 30, 40]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_on_string_key_outer() {
    let left = DataFrame::new(vec![
        Series::from("k", vec!["a", "b"]),
        Series::from("lv", vec![1i32, 2]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec!["b", "c"]),
        Series::from("rv", vec![20i32, 30]),
    ])
    .unwrap();
    let joined = left.join_outer(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_on_string_key_left() {
    let left = DataFrame::new(vec![
        Series::from("k", vec!["a", "b", "c"]),
        Series::from("lv", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec!["a", "c"]),
        Series::from("rv", vec![10i32, 30]),
    ])
    .unwrap();
    let joined = left.join_left(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_on_float64_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![1.0, 2.0, 3.0]),
        Series::from("lv", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0, 3.0]),
        Series::from("rv", vec![100i32, 300]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_on_float64_key_outer() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![1.0, 2.0]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![2.0, 3.0]),
        Series::from("rv", vec![200i32, 300]),
    ])
    .unwrap();
    let joined = left.join_outer(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_on_float32_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![1.0f32, 2.0]),
        Series::from("lv", vec![10i32, 20]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0f32, 2.0]),
        Series::from("rv", vec![100i32, 200]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (2, 3));
}

#[test]
fn test_join_on_boolean_key_inner() {
    let left = DataFrame::new(vec![
        Series::from("k", vec![true, false, true]),
        Series::from("lv", vec![1i32, 2, 3]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![true, false]),
        Series::from("rv", vec![10i32, 20]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape(), (3, 3));
}

#[test]
fn test_join_int64_non_key_columns() {
    let left = DataFrame::new(vec![
        Series::from("id", vec![1i32, 2, 3]),
        Series::from("big", vec![100i64, 200, 300]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![1i32, 3]),
        Series::from("score", vec![10i64, 30]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (2, 3));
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
fn test_groupby_float32_key() {
    let key = Series::from("k", vec![1.0f32, 2.0, 1.0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let result = grouped.sum("v").unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_float64_key() {
    let key = Series::from("k", vec![1.0, 2.0, 1.0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let result = grouped.mean("v").unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_date64_key() {
    let key = Series::from_date64("d", vec![0, 86400000, 0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("d").unwrap();
    let result = grouped.sum("v").unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_timestamp_ms_key() {
    let key = Series::from_timestamp_ms("ts", vec![0, 1000, 0]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("ts").unwrap();
    let result = grouped.count().unwrap();
    assert_eq!(result.shape(), (2, 2));
}

#[test]
fn test_groupby_sum_int64() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![100i64, 200, 300]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let sums = grouped.sum("v").unwrap();
    assert_eq!(sums.shape(), (2, 2));
}

#[test]
fn test_groupby_mean_int64() {
    let key = Series::from("k", vec!["x", "x", "y"]);
    let val = Series::from("v", vec![10i64, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let means = grouped.mean("v").unwrap();
    assert_eq!(means.shape(), (2, 2));
}

#[test]
fn test_groupby_min_max_int64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let val = Series::from("v", vec![5i64, 10, 20]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();
    assert_eq!(mins.shape(), (2, 2));
    assert_eq!(maxs.shape(), (2, 2));
}

#[test]
fn test_groupby_min_float32() {
    let key = Series::from("k", vec!["x", "x"]);
    let val = Series::from("v", vec![3.0f32, 1.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    assert_eq!(mins.shape(), (1, 2));
}

#[test]
fn test_groupby_max_float64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let val = Series::from("v", vec![1.5, 2.5, 3.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let maxs = grouped.max("v").unwrap();
    assert_eq!(maxs.shape(), (2, 2));
}

// Group output order is nondeterministic (HashMap iteration), so value
// assertions sort the rows before comparing.
fn sorted_rows(df: &DataFrame) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = (0..df.shape().0).map(|i| df.row(i).unwrap()).collect();
    rows.sort();
    rows
}

#[test]
fn test_groupby_sum_int32() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(sorted_rows(&sums), vec![vec!["a", "40"], vec!["b", "20"]]);
}

#[test]
fn test_groupby_sum_float32() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![1.5f32, 2.5, 3.5]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let sums = df.group_by("k").unwrap().sum("v").unwrap();
    assert_eq!(sorted_rows(&sums), vec![vec!["a", "5"], vec!["b", "2.5"]]);
}

#[test]
fn test_groupby_mean_float64() {
    let key = Series::from("k", vec!["a", "b", "a"]);
    let val = Series::from("v", vec![10.0f64, 20.0, 30.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let means = df.group_by("k").unwrap().mean("v").unwrap();
    assert_eq!(sorted_rows(&means), vec![vec!["a", "20"], vec!["b", "20"]]);
}

#[test]
fn test_groupby_min_date32() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let d = Series::from_date32("d", vec![19702, 19701, 19703]);
    let df = DataFrame::new(vec![key, d]).unwrap();
    let mins = df.group_by("k").unwrap().min("d").unwrap();
    assert_eq!(
        sorted_rows(&mins),
        vec![vec!["a", "2023-12-10"], vec!["b", "2023-12-12"]]
    );
}

#[test]
fn test_groupby_max_date64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let d = Series::from_date64("d", vec![0, 86_400_000, 2 * 86_400_000]);
    let df = DataFrame::new(vec![key, d]).unwrap();
    let maxs = df.group_by("k").unwrap().max("d").unwrap();
    assert_eq!(
        sorted_rows(&maxs),
        vec![
            vec!["a", "1970-01-02 00:00:00"],
            vec!["b", "1970-01-03 00:00:00"]
        ]
    );
}

#[test]
fn test_rename_column_preserves_date_format() {
    let d = Series::from_date32("d", vec![19701]).with_date_format("DD/MM/YYYY");
    let df = DataFrame::new(vec![d]).unwrap();
    let renamed = df.rename_column("d", "created").unwrap();
    assert_eq!(
        renamed.select("created").unwrap().value_at(0).unwrap(),
        "10/12/2023"
    );
}

fn ts_dtype() -> &'static arrow::datatypes::DataType {
    &arrow::datatypes::DataType::Timestamp(arrow::datatypes::TimeUnit::Second, None)
}

#[test]
fn test_groupby_min_max_timestamp_second() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let ts = Series::new(
        "ts",
        std::sync::Arc::new(arrow::array::TimestampSecondArray::from(vec![
            20i64, 10, 30,
        ])),
    );
    let df = DataFrame::new(vec![key, ts]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("ts").unwrap();
    assert_eq!(mins.select("ts_min").unwrap().dtype(), ts_dtype());
    assert_eq!(
        sorted_rows(&mins),
        vec![
            vec!["a", "1970-01-01 00:00:10"],
            vec!["b", "1970-01-01 00:00:30"]
        ]
    );
    let maxs = grouped.max("ts").unwrap();
    assert_eq!(
        sorted_rows(&maxs),
        vec![
            vec!["a", "1970-01-01 00:00:20"],
            vec!["b", "1970-01-01 00:00:30"]
        ]
    );
}

#[test]
fn test_groupby_min_max_timestamp_ms() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let ts = Series::from_timestamp_ms("ts", vec![2000, 1000, 3000]);
    let df = DataFrame::new(vec![key, ts]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("ts").unwrap();
    let maxs = grouped.max("ts").unwrap();
    assert_eq!(
        sorted_rows(&mins),
        vec![
            vec!["a", "1970-01-01 00:00:01"],
            vec!["b", "1970-01-01 00:00:03"]
        ]
    );
    assert_eq!(
        sorted_rows(&maxs),
        vec![
            vec!["a", "1970-01-01 00:00:02"],
            vec!["b", "1970-01-01 00:00:03"]
        ]
    );
}

#[test]
fn test_groupby_min_max_all_nan_group_returns_null() {
    // A group containing only NaN values has no valid value, so min/max
    // return null like an empty group (and the dtype stays Float64).
    let key = Series::from("k", vec!["a", "a", "b"]);
    let val = Series::from("v", vec![f64::NAN, f64::NAN, 1.0]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let grouped = df.group_by("k").unwrap();
    let mins = grouped.min("v").unwrap();
    let maxs = grouped.max("v").unwrap();
    assert_eq!(sorted_rows(&mins), vec![vec!["a", "null"], vec!["b", "1"]]);
    assert_eq!(sorted_rows(&maxs), vec![vec!["a", "null"], vec!["b", "1"]]);
}

#[test]
fn test_groupby_numeric_null_keys_form_a_group() {
    let key = Series::from("k", vec![Some(1i32), None, Some(1)]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().count().unwrap();
    assert_eq!(counts.shape().0, 2);
    assert_eq!(counts.row(0).unwrap(), ["1", "2"]);
    assert_eq!(counts.row(1).unwrap(), ["null", "1"]);
}

#[test]
fn test_groupby_uint64_key_keeps_type() {
    let key = Series::from("k", vec![1u64, 2, 1]);
    let val = Series::from("v", vec![10i32, 20, 30]);
    let df = DataFrame::new(vec![key, val]).unwrap();
    let counts = df.group_by("k").unwrap().count().unwrap();
    assert_eq!(sorted_rows(&counts), vec![vec!["1", "2"], vec!["2", "1"]]);
}

#[test]
fn test_groupby_count_column_is_int64() {
    let key = Series::from("k", vec!["a", "a", "b"]);
    let df = DataFrame::new(vec![key]).unwrap();
    let counts = df.group_by("k").unwrap().count().unwrap();
    assert_eq!(
        counts.select("count").unwrap().dtype(),
        &arrow::datatypes::DataType::Int64
    );
}

#[test]
fn test_groupby_key_name_collision_deduplicated() {
    // The aggregation output column must not collide with the group key name.
    let key = Series::from("count", vec!["a", "a", "b"]);
    let df = DataFrame::new(vec![key]).unwrap();
    let counts = df.group_by("count").unwrap().count().unwrap();
    let names = counts.column_names();
    assert_eq!(names, vec!["count", "count_agg"]);
}

#[test]
fn test_groupby_unsupported_dtype_errors() {
    let key = Series::new(
        "k",
        std::sync::Arc::new(arrow::array::LargeStringArray::from(vec!["a", "b"])),
    );
    let df = DataFrame::new(vec![key]).unwrap();
    let err = df.group_by("k").unwrap_err();
    assert!(matches!(err, RusticFramesError::OperationNotSupported(_)));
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

// ---------------------------------------------------------------------------
// Regression tests: exact keys, key domains, typed min/max, display.
// ---------------------------------------------------------------------------

fn ts_series(name: &str, unit: arrow::datatypes::TimeUnit, vals: Vec<i64>) -> Series {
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

#[test]
fn test_join_int64_ids_above_2_pow_53_do_not_merge() {
    let base = 1i64 << 53;
    let left = DataFrame::new(vec![
        Series::from("id", vec![base, base + 1]),
        Series::from("l", vec!["x", "y"]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![base + 1]),
        Series::from("r", vec!["only-y"]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "id", "id").unwrap();
    assert_eq!(joined.shape().0, 1);
    assert_eq!(joined.row(0).unwrap()[1], "y");
}

#[test]
fn test_join_uint64_near_max_is_exact() {
    let left = DataFrame::new(vec![Series::from("id", vec![u64::MAX, u64::MAX - 1])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![u64::MAX]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    assert_eq!(left.join_inner(&right, "id", "id").unwrap().shape().0, 1);
}

#[test]
fn test_join_int_float_match_only_exact_values() {
    let left = DataFrame::new(vec![Series::from("k", vec![1i64, 2, (1i64 << 53) + 1])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1.0f64, 2.5, (1i64 << 53) as f64]),
        Series::from("v", vec![10i32, 20, 30]),
    ])
    .unwrap();
    let joined = left.join_inner(&right, "k", "k").unwrap();
    assert_eq!(joined.shape().0, 1);
    assert_eq!(joined.row(0).unwrap(), vec!["1", "10"]);
}

#[test]
fn test_groupby_timestamp_ns_100ns_apart_are_distinct_groups() {
    use arrow::datatypes::TimeUnit;
    let t = 1_700_000_000_000_000_000i64;
    let ts = ts_series("ts", TimeUnit::Nanosecond, vec![t, t + 100, t + 100]);
    let df = DataFrame::new(vec![ts, Series::from("v", vec![1i32, 2, 3])]).unwrap();
    let counts = df.group_by("ts").unwrap().count().unwrap();
    assert_eq!(counts.shape().0, 2);
    assert_eq!(counts.row(0).unwrap()[1], "1");
    assert_eq!(counts.row(1).unwrap()[1], "2");
}

#[test]
fn test_join_rejects_mixed_temporal_units() {
    use arrow::datatypes::TimeUnit;
    let left = DataFrame::new(vec![Series::from_date32("k", vec![19701])]).unwrap();
    let right = DataFrame::new(vec![
        ts_series("k", TimeUnit::Second, vec![19701]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    for res in [
        left.join_inner(&right, "k", "k"),
        left.join_left(&right, "k", "k"),
        left.join_outer(&right, "k", "k"),
    ] {
        assert!(matches!(res, Err(RusticFramesError::TypeMismatch(_))));
    }

    let ms = DataFrame::new(vec![ts_series("k", TimeUnit::Millisecond, vec![1])]).unwrap();
    let s = DataFrame::new(vec![ts_series("k", TimeUnit::Second, vec![1])]).unwrap();
    assert!(ms.join_inner(&s, "k", "k").is_err());
}

#[test]
fn test_join_rejects_bool_with_int() {
    let left = DataFrame::new(vec![Series::from("k", vec![true, false])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![1i32, 0]),
        Series::from("v", vec![1i32, 2]),
    ])
    .unwrap();
    assert!(matches!(
        left.join_inner(&right, "k", "k"),
        Err(RusticFramesError::TypeMismatch(_))
    ));
}

#[test]
fn test_join_timestamps_same_unit_different_tz_match() {
    use arrow::array::TimestampSecondArray;
    let utc = Series::new(
        "k",
        std::sync::Arc::new(TimestampSecondArray::from(vec![10i64]).with_timezone("UTC")),
    );
    let naive = ts_series("k", arrow::datatypes::TimeUnit::Second, vec![10]);
    let left = DataFrame::new(vec![utc]).unwrap();
    let right = DataFrame::new(vec![naive, Series::from("v", vec![1i32])]).unwrap();
    assert_eq!(left.join_inner(&right, "k", "k").unwrap().shape().0, 1);
    assert_eq!(left.join_outer(&right, "k", "k").unwrap().shape().0, 1);
}

#[test]
fn test_join_outer_int32_with_int64_keys() {
    let left = DataFrame::new(vec![
        Series::from("id", vec![1i32, 2]),
        Series::from("l", vec!["a", "b"]),
    ])
    .unwrap();
    let right = DataFrame::new(vec![
        Series::from("id", vec![2i64, 3]),
        Series::from("r", vec![20i32, 30]),
    ])
    .unwrap();
    let joined = left.join_outer(&right, "id", "id").unwrap();
    assert_eq!(joined.shape(), (3, 3));
    let id = joined.select("id").unwrap();
    assert_eq!(id.dtype(), &arrow::datatypes::DataType::Int64);
    assert_eq!(
        sorted_rows(&joined),
        vec![
            vec!["1", "a", "null"],
            vec!["2", "b", "20"],
            vec!["3", "null", "30"]
        ]
    );
}

#[test]
fn test_join_outer_mixed_widths_and_signedness() {
    // u32 x i8 -> Int64; u8 x u16 -> UInt16; i32 x f32 -> Float64.
    let cases: Vec<(Series, Series, arrow::datatypes::DataType)> = vec![
        (
            Series::from("k", vec![1u32, 4_000_000_000]),
            Series::from("k", vec![-1i8, 1]),
            arrow::datatypes::DataType::Int64,
        ),
        (
            Series::from("k", vec![1u8]),
            Series::from("k", vec![1u16, 300]),
            arrow::datatypes::DataType::UInt16,
        ),
        (
            Series::from("k", vec![1i32]),
            Series::from("k", vec![1.0f32, 2.5]),
            arrow::datatypes::DataType::Float64,
        ),
    ];
    for (l, r, expected) in cases {
        let left = DataFrame::new(vec![l]).unwrap();
        let right = DataFrame::new(vec![r, Series::from("v", vec![0i32, 1])]).unwrap();
        let joined = left.join_outer(&right, "k", "k").unwrap();
        assert_eq!(joined.select("k").unwrap().dtype(), &expected);
        assert_eq!(joined.select("k").unwrap().data().null_count(), 0);
    }
}

#[test]
fn test_join_outer_uint64_overflowing_int64_errors_instead_of_wrapping() {
    let left = DataFrame::new(vec![Series::from("k", vec![-1i64])]).unwrap();
    let right = DataFrame::new(vec![
        Series::from("k", vec![u64::MAX]),
        Series::from("v", vec![1i32]),
    ])
    .unwrap();
    assert!(left.join_outer(&right, "k", "k").is_err());
}

#[test]
fn test_groupby_min_max_int64_exact_above_2_pow_53() {
    let base = 1i64 << 53;
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a", "a"]),
        Series::from("v", vec![base + 3, base + 1, base + 2]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    let min = g.min("v").unwrap();
    let max = g.max("v").unwrap();
    assert_eq!(
        min.select("v_min").unwrap().dtype(),
        &arrow::datatypes::DataType::Int64
    );
    assert_eq!(min.row(0).unwrap()[1], (base + 1).to_string());
    assert_eq!(max.row(0).unwrap()[1], (base + 3).to_string());
}

#[test]
fn test_groupby_min_max_uint_and_small_ints() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![1i32, 1, 2]),
        Series::from("u", vec![5u8, 3, 9]),
        Series::from("s", vec![-5i16, 3, 9]),
    ])
    .unwrap();
    let g = df.group_by("k").unwrap();
    assert_eq!(
        sorted_rows(&g.min("u").unwrap()),
        vec![vec!["1", "3"], vec!["2", "9"]]
    );
    assert_eq!(
        sorted_rows(&g.max("s").unwrap()),
        vec![vec!["1", "3"], vec!["2", "9"]]
    );
}

#[test]
fn test_groupby_min_keeps_date_format() {
    let df = DataFrame::new(vec![
        Series::from("k", vec!["a", "a"]),
        Series::from_date32("d", vec![19702, 19701]).with_date_format("DD/MM/YYYY"),
    ])
    .unwrap();
    let min = df.group_by("k").unwrap().min("d").unwrap();
    assert_eq!(min.row(0).unwrap()[1], "10/12/2023");
}

#[test]
fn test_groupby_numeric_key_order_is_numeric() {
    let df = DataFrame::new(vec![
        Series::from("k", vec![2.5f64, -1.0, 10.0, 0.0, -0.5]),
        Series::from("v", vec![1i32, 1, 1, 1, 1]),
    ])
    .unwrap();
    let counts = df.group_by("k").unwrap().count().unwrap();
    let keys: Vec<String> = (0..counts.shape().0)
        .map(|i| counts.row(i).unwrap()[0].clone())
        .collect();
    assert_eq!(keys, vec!["-1", "-0.5", "0", "2.5", "10"]);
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
#[ignore = "M2: DataFrame::head not implemented yet"]
fn test_head_takes_the_first_n_rows() {
    let df = head_sample();
    let head = df.head(2);
    assert_head_of(&df, &head, 2);
    assert_eq!(head.row(0).unwrap(), ["1", "0.5", "a", "10/12/2023"]);
    assert_eq!(head.row(1).unwrap(), ["null", "NaN", "b", "11/12/2023"]);
}

#[test]
#[ignore = "M2: DataFrame::head not implemented yet"]
fn test_head_of_exactly_len_rows_is_the_whole_frame() {
    let df = head_sample();
    let head = df.head(5);
    assert_head_of(&df, &head, 5);
    assert_eq!(head, df);
}

#[test]
#[ignore = "M2: DataFrame::head not implemented yet"]
fn test_head_past_the_end_is_the_whole_frame() {
    let df = head_sample();
    for n in [6, 100, usize::MAX] {
        let head = df.head(n);
        assert_head_of(&df, &head, 5);
        assert_eq!(head, df);
    }
}

#[test]
#[ignore = "M2: DataFrame::head not implemented yet"]
fn test_head_of_zero_keeps_names_dtypes_and_date_formats() {
    let df = head_sample();
    let head = df.head(0);
    assert_head_of(&df, &head, 0);
    assert_eq!(head.shape(), (0, 4));
    assert_eq!(
        head.select("d").unwrap().date_format.as_deref(),
        Some("DD/MM/YYYY")
    );
}

#[test]
#[ignore = "M2: DataFrame::head not implemented yet"]
fn test_head_of_an_empty_frame() {
    let no_columns = DataFrame::new(vec![]).unwrap();
    assert_eq!(no_columns.head(3).shape(), (0, 0));
    let no_rows = head_sample().head(0);
    let head = no_rows.head(3);
    assert_head_of(&no_rows, &head, 0);
}
