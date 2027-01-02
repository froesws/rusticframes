use super::*;
use crate::io::test_util::TempFile;
use crate::{DataFrame, RusticFramesError, Series};

#[test]
fn csv_roundtrip_all_types_with_nulls() {
    let df = DataFrame::new(vec![
        Series::from("int", vec![1i32, 2, 3]),
        Series::from("float", vec![1.5f64, 2.5, 3.5]),
        Series::from("text", vec![Some("a"), None, Some("c")]),
        Series::from("flag", vec![true, false, true]),
    ])
    .unwrap();
    let file = TempFile::new("roundtrip", "csv");
    write_csv(&df, file.path.to_str().unwrap()).unwrap();

    let back = read_csv(file.path.to_str().unwrap()).unwrap();
    assert_eq!(back.shape(), (3, 4));
    assert_eq!(back.column_names(), vec!["int", "float", "text", "flag"]);
    assert_eq!(back.row(0).unwrap(), vec!["1", "1.5", "a", "true"]);
    assert_eq!(back.row(1).unwrap(), vec!["2", "2.5", "null", "false"]);
    assert_eq!(back.row(2).unwrap(), vec!["3", "3.5", "c", "true"]);
    // Arrow infers integers as Int64 and floats as Float64.
    assert_eq!(
        back.column("int").unwrap().dtype(),
        &arrow::datatypes::DataType::Int64
    );
    assert_eq!(
        back.column("float").unwrap().dtype(),
        &arrow::datatypes::DataType::Float64
    );
    assert_eq!(
        back.column("flag").unwrap().dtype(),
        &arrow::datatypes::DataType::Boolean
    );
}

#[test]
fn csv_empty_dataframe_roundtrip() {
    let df = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
    let file = TempFile::new("empty", "csv");
    write_csv(&df, file.path.to_str().unwrap()).unwrap();

    let back = read_csv(file.path.to_str().unwrap()).unwrap();
    assert_eq!(back.shape().0, 0);
    assert_eq!(back.column_names(), vec!["a"]);
}

#[test]
fn csv_missing_file_errors() {
    let err = read_csv("/nonexistent/definitely_missing_rusticframes.csv").unwrap_err();
    assert!(matches!(err, RusticFramesError::IoError(_)));
}

#[test]
fn csv_empty_file_errors() {
    // A zero-byte file is not a schema mismatch; it should be rejected
    // with a clear message before type inference runs.
    let file = TempFile::new("empty_file", "csv");
    std::fs::write(&file.path, b"").unwrap();
    let err = read_csv(file.path.to_str().unwrap()).unwrap_err();
    assert!(matches!(err, RusticFramesError::InvalidSchema(_)));
}

#[test]
fn csv_empty_file_error_message() {
    let file = TempFile::new("empty_file_message", "csv");
    std::fs::write(&file.path, b"").unwrap();
    let err = read_csv(file.path.to_str().unwrap()).unwrap_err();
    assert!(matches!(err, RusticFramesError::InvalidSchema(m) if m == "file is empty"));
}
