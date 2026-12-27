use super::*;
use crate::io::test_util::TempFile;
use crate::lazy::scan_parquet;
use crate::test_util::assert_bit_identical;
use crate::{DataFrame, RusticFramesError, Series};
use arrow::array::{
    Date32Array, Int32Array, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
};
use parquet::basic::{Compression, Encoding};
use parquet::column::page::Page;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterPropertiesBuilder};
use parquet::file::reader::{FileReader, SerializedFileReader};

#[test]
fn parquet_roundtrip_with_nulls() {
    // Reading the file back also regresses the footer bug: before the
    // writer was finalized with close(), the produced file had no footer
    // and could not be read at all.
    let df = DataFrame::new(vec![
        Series::from("int", vec![1i32, 2, 3]),
        Series::from("text", vec![Some("a"), None, Some("c")]),
        Series::from("float", vec![1.5f64, 2.5, 3.5]),
        Series::from("flag", vec![true, false, true]),
    ])
    .unwrap();
    let file = TempFile::new("roundtrip", "parquet");
    write_parquet(&df, file.path.to_str().unwrap()).unwrap();

    let back = read_parquet(file.path.to_str().unwrap()).unwrap();
    assert_eq!(back.shape(), (3, 4));
    assert_eq!(back.column_names(), vec!["int", "text", "float", "flag"]);
    assert_eq!(back.row(1).unwrap(), vec!["2", "null", "2.5", "false"]);
}

#[test]
fn parquet_empty_dataframe_roundtrip() {
    let df = DataFrame::new(vec![Series::from("a", Vec::<i32>::new())]).unwrap();
    let file = TempFile::new("empty", "parquet");
    write_parquet(&df, file.path.to_str().unwrap()).unwrap();

    let back = read_parquet(file.path.to_str().unwrap()).unwrap();
    assert_eq!(back.shape().0, 0);
    assert_eq!(back.column_names(), vec!["a"]);
}

// Four columns of different types, with nulls, for the projection specs.
fn sample_file(stem: &str) -> TempFile {
    let df = DataFrame::new(vec![
        Series::from("int", vec![1i32, 2, 3]),
        Series::from("text", vec![Some("a"), None, Some("c")]),
        Series::from("float", vec![1.5f64, 2.5, 3.5]),
        Series::from("flag", vec![true, false, true]),
    ])
    .unwrap();
    let file = TempFile::new(stem, "parquet");
    write_parquet(&df, file.path.to_str().unwrap()).unwrap();
    file
}

#[test]
fn parquet_columns_returns_requested_columns_in_requested_order() {
    let file = sample_file("proj_order");
    let df = read_parquet_columns(file.path.to_str().unwrap(), &["float", "text"]).unwrap();
    assert_eq!(df.shape(), (3, 2));
    assert_eq!(df.column_names(), vec!["float", "text"]);
    assert_eq!(df.row(1).unwrap(), vec!["2.5", "null"]);
}

#[test]
fn parquet_columns_match_full_read() {
    let file = sample_file("proj_full");
    let path = file.path.to_str().unwrap();
    let full = read_parquet(path).unwrap();
    let all = read_parquet_columns(path, &["int", "text", "float", "flag"]).unwrap();
    assert_eq!(all.column_names(), full.column_names());
    for name in full.column_names() {
        assert_eq!(
            all.column(name).unwrap().data(),
            full.column(name).unwrap().data(),
            "{name}"
        );
    }
}

#[test]
fn parquet_columns_unknown_name_errors() {
    let file = sample_file("proj_missing");
    let err = read_parquet_columns(file.path.to_str().unwrap(), &["int", "nope"]).unwrap_err();
    assert!(matches!(err, RusticFramesError::ColumnNotFound(ref c) if c == "nope"));
}

#[test]
fn parquet_columns_duplicate_name_errors() {
    let file = sample_file("proj_dup");
    let err = read_parquet_columns(file.path.to_str().unwrap(), &["int", "int"]).unwrap_err();
    assert!(matches!(err, RusticFramesError::DuplicateColumnName(ref c) if c == "int"));
}

#[test]
fn parquet_columns_empty_selection_has_no_columns() {
    let file = sample_file("proj_none");
    let df = read_parquet_columns(file.path.to_str().unwrap(), &[]).unwrap();
    assert_eq!(df.shape(), (0, 0));
}

#[test]
fn parquet_columns_across_row_groups() {
    // Several row groups and batches: values must come back in order.
    let n = 10_000i64;
    let df = DataFrame::new(vec![
        Series::from("id", (0..n).collect::<Vec<i64>>()),
        Series::from("half", (0..n).map(|i| i as f64 / 2.0).collect::<Vec<f64>>()),
    ])
    .unwrap();
    let file = TempFile::new("proj_groups", "parquet");
    let batch = crate::io::df_to_record_batch(&df).unwrap();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_max_row_group_row_count(Some(1_000))
        .build();
    let mut writer = parquet::arrow::ArrowWriter::try_new(
        File::create(&file.path).unwrap(),
        batch.schema(),
        Some(props),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let back = read_parquet_columns(file.path.to_str().unwrap(), &["id"]).unwrap();
    assert_eq!(back.shape(), (n as usize, 1));
    assert_eq!(
        back.column("id").unwrap().data(),
        df.column("id").unwrap().data()
    );
}

#[test]
fn parquet_columns_missing_and_empty_files_error_like_read_parquet() {
    let err =
        read_parquet_columns("/nonexistent/missing_rusticframes.parquet", &["a"]).unwrap_err();
    assert!(matches!(err, RusticFramesError::IoError(_)));
    let file = TempFile::new("proj_empty_file", "parquet");
    std::fs::write(&file.path, b"").unwrap();
    let err = read_parquet_columns(file.path.to_str().unwrap(), &["a"]).unwrap_err();
    assert!(matches!(err, RusticFramesError::InvalidSchema(_)));
}

#[test]
fn parquet_missing_file_errors() {
    let err = read_parquet("/nonexistent/definitely_missing_rusticframes.parquet").unwrap_err();
    assert!(matches!(err, RusticFramesError::IoError(_)));
}

#[test]
fn parquet_empty_file_errors() {
    let file = TempFile::new("empty_file", "parquet");
    std::fs::write(&file.path, b"").unwrap();
    let err = read_parquet(file.path.to_str().unwrap()).unwrap_err();
    assert!(matches!(err, RusticFramesError::InvalidSchema(_)));
}

#[test]
fn parquet_empty_file_error_message() {
    let file = TempFile::new("empty_file_message", "parquet");
    std::fs::write(&file.path, b"").unwrap();
    let path = file.path.to_str().unwrap();
    for err in [
        read_parquet(path).unwrap_err(),
        read_parquet_columns(path, &["a"]).unwrap_err(),
    ] {
        assert!(matches!(err, RusticFramesError::InvalidSchema(m) if m == "file is empty"));
    }
}

// `array`'s element `i` for every row of `0..n`, null on every `k`th.
fn nullable<T>(n: usize, k: usize, value: impl Fn(usize) -> T) -> Vec<Option<T>> {
    (0..n).map(|i| (i % k != 0).then(|| value(i))).collect()
}

// `n` rows of every kind of column the reads are checked on, with nulls
// (a whole run of pages of them in `i32`), NaN and -0.0. `high` has a
// different string on every row, `low` repeats eleven.
fn wide_frame(n: usize) -> DataFrame {
    let float = |i: usize| match i % 7 {
        1 => f64::NAN,
        2 => -0.0,
        3 => 0.0,
        _ => i as f64 / 3.0,
    };
    let i32s = Int32Array::from_iter(
        (0..n).map(|i| (i % 13 != 0 && !(10_000..13_000).contains(&i)).then_some(i as i32 - 500)),
    );
    let dates = Date32Array::from(nullable(n, 5, |i| 9_000 + (i % 3_000) as i32));
    let millis = TimestampMillisecondArray::from(nullable(n, 17, |i| i as i64 * 1_001));
    let micros =
        TimestampMicrosecondArray::from(nullable(n, 19, |i| -(i as i64))).with_timezone("UTC");
    let low = StringArray::from(nullable(n, 3, |i| format!("k{}", i % 11)));
    let high = StringArray::from(nullable(n, 23, |i| format!("row-{i:08}")));
    DataFrame::new(vec![
        Series::new("i32", Arc::new(i32s)),
        Series::from("i64", (0..n).map(|i| i as i64 * 3).collect::<Vec<_>>()),
        Series::from("u8", nullable(n, 29, |i| (i % 256) as u8)),
        Series::from("f32", nullable(n, 11, |i| float(i) as f32)),
        Series::from("f64", nullable(n, 9, float)),
        Series::from("flag", nullable(n, 4, |i| i % 3 == 0)),
        Series::new("low", Arc::new(low)),
        Series::new("high", Arc::new(high)),
        Series::new("date", Arc::new(dates)),
        Series::new("millis", Arc::new(millis)),
        Series::new("micros_utc", Arc::new(micros)),
    ])
    .unwrap()
}

// Row groups of 40,000 rows, data pages of 1,000, and a dictionary small
// enough for high-cardinality strings to fall back to plain pages.
fn small_pages() -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_row_count(Some(40_000))
        .set_data_page_row_count_limit(1_000)
        .set_write_batch_size(500)
        .set_dictionary_page_size_limit(64 * 1024)
}

fn file_with(df: &DataFrame, stem: &str, props: WriterProperties) -> TempFile {
    let file = TempFile::new(stem, "parquet");
    let batch = crate::io::df_to_record_batch(df).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(
        File::create(&file.path).unwrap(),
        batch.schema(),
        Some(props),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    file
}

// Every way of reading the file at `path`, whole or projected, against
// `written`, the frame it was written from.
#[track_caller]
fn assert_reads(path: &str, written: &DataFrame) {
    let scan = || scan_parquet(path).unwrap();
    assert_bit_identical(&read_parquet(path).unwrap(), written);
    assert_bit_identical(&scan().collect().unwrap(), written);

    let all: Vec<&str> = written.column_names();
    let reversed: Vec<&str> = all.iter().rev().copied().collect();
    let some = vec!["high", "f64", "i32", "micros_utc", "flag"];
    for names in [all, reversed, some, vec!["low"]] {
        let expected = written.select(names.iter().copied()).unwrap();
        assert_bit_identical(&read_parquet_columns(path, &names).unwrap(), &expected);
        let selected = scan().select(names.iter().copied()).collect().unwrap();
        assert_bit_identical(&selected, &expected);
    }
}

#[test]
fn parquet_reads_return_the_written_values_across_row_groups_and_pages() {
    let written = wide_frame(150_000);
    let file = file_with(&written, "pages", small_pages().build());
    let path = file.path.to_str().unwrap();

    // The file has the layout this test is about.
    let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
    assert_eq!(reader.metadata().num_row_groups(), 4);
    let high = written.column_names().iter().position(|&n| n == "high");
    let pages = reader.get_row_group(0).unwrap();
    let encodings: Vec<Encoding> = pages
        .get_column_page_reader(high.unwrap())
        .unwrap()
        .map(Result::unwrap)
        .filter(|page| matches!(page, Page::DataPage { .. }))
        .map(|page| page.encoding())
        .collect();
    assert!(encodings.len() >= 40, "{}", encodings.len());
    assert!(encodings.contains(&Encoding::RLE_DICTIONARY));
    assert!(encodings.contains(&Encoding::PLAIN));

    assert_reads(path, &written);
}

#[test]
fn parquet_reads_a_file_without_a_page_index() {
    // Neither column nor offset index, as pandas writes by default.
    let written = wide_frame(70_000);
    let props = small_pages()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .build();
    let file = file_with(&written, "no_index", props);
    let path = file.path.to_str().unwrap();

    let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
    for group in reader.metadata().row_groups() {
        for column in group.columns() {
            assert_eq!(column.column_index_offset(), None);
            assert_eq!(column.offset_index_offset(), None);
        }
    }

    assert_reads(path, &written);
}

#[test]
fn parquet_reads_zero_rows_with_every_column() {
    let written = wide_frame(0);
    let file = file_with(&written, "zero_rows", small_pages().build());
    assert_reads(file.path.to_str().unwrap(), &written);
}

// The `(offset, length)` of page `page` of column `column` in row group
// `group`, from the offset index.
fn page_at(path: &str, group: usize, column: usize, page: usize) -> (usize, usize) {
    let metadata = ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Required)
        .parse_and_finish(&File::open(path).unwrap())
        .unwrap();
    let location = &metadata.offset_index().unwrap()[group][column].page_locations()[page];
    (
        location.offset as usize,
        location.compressed_page_size as usize,
    )
}

#[test]
fn parquet_corrupt_pages_fail_with_the_first_corrupt_column_in_file_order() {
    let n = 70_000;
    let written = DataFrame::new(vec![
        Series::from("early", (0..n).collect::<Vec<i64>>()),
        Series::from("middle", (0..n).map(|i| i * 2).collect::<Vec<i64>>()),
        Series::from("late", (0..n).map(|i| i * 3).collect::<Vec<i64>>()),
    ])
    .unwrap();
    // `late` is gzip, whose checksum tells it from a bad page header.
    let props = small_pages()
        .set_column_compression("late".into(), Compression::GZIP(Default::default()))
        .build();
    let file = file_with(&written, "corrupt", props);
    let path = file.path.to_str().unwrap();
    let sound = std::fs::read(path).unwrap();
    // The header of a page of `early` in the last row group, and the
    // trailer of a page of `late` in the first one.
    let (early, _) = page_at(path, 1, 0, 1);
    let (late, late_len) = page_at(path, 0, 2, 1);
    let corrupt = |ranges: &[std::ops::Range<usize>]| {
        let mut bytes = sound.clone();
        for range in ranges {
            bytes[range.clone()].fill(0xFF);
        }
        std::fs::write(path, bytes).unwrap();
    };
    let (bad_header, bad_checksum) = (early..early + 8, late + late_len - 8..late + late_len);

    // Every read of `names` (and of the whole file when `None`).
    let errors = |names: Option<&[&str]>| {
        let scan = scan_parquet(path).unwrap();
        match names {
            None => [read_parquet(path).unwrap_err(), scan.collect().unwrap_err()],
            Some(names) => [
                read_parquet_columns(path, names).unwrap_err(),
                scan.select(names.iter().copied()).collect().unwrap_err(),
            ],
        }
    };
    #[track_caller]
    fn assert_arrow(errors: [RusticFramesError; 2], message: &str) {
        for err in errors {
            assert!(matches!(err, RusticFramesError::Arrow(_)), "{err:?}");
            assert_eq!(err.to_string(), message);
        }
    }
    let header =
        "arrow error: Parquet argument error: Parquet error: Unexpected struct field type 15";
    let checksum = "arrow error: Parquet argument error: External: corrupt gzip stream does not have a matching checksum";

    corrupt(std::slice::from_ref(&bad_checksum));
    assert_arrow(errors(None), checksum);
    assert_arrow(errors(Some(&["late", "early"])), checksum);

    corrupt(std::slice::from_ref(&bad_header));
    assert_arrow(errors(None), header);

    // Both: the earlier column of the file wins, although its bad page
    // comes in a later row group and is asked for last.
    corrupt(&[bad_header, bad_checksum]);
    assert_arrow(errors(None), header);
    assert_arrow(errors(Some(&["late", "early"])), header);
    assert_arrow(errors(Some(&["late", "middle"])), checksum);

    // A column that is not asked for is not decoded.
    let middle = written.select(["middle"]).unwrap();
    assert_bit_identical(&read_parquet_columns(path, &["middle"]).unwrap(), &middle);
    let selected = scan_parquet(path).unwrap().select(["middle"]).collect();
    assert_bit_identical(&selected.unwrap(), &middle);
}

// The frames of `batches` stacked.
fn stacked(batches: Vec<DataFrame>) -> DataFrame {
    DataFrame::concat(&batches).unwrap()
}

#[test]
fn parquet_scan_chunks_hold_whole_row_groups_in_batches() {
    // Row groups of 40,000, 40,000, 40,000 and 30,000 rows.
    let written = wide_frame(150_000);
    let file = file_with(&written, "chunks", small_pages().build());
    let path = file.path.to_str().unwrap();
    let schema = parquet_schema(path).unwrap();

    // As few row groups as give 50,000 rows: two of them, then two.
    let chunks = scan_chunks(path, &schema, None, 50_000).unwrap();
    assert_eq!((chunks.len(), chunks.rows()), (2, 150_000));
    assert_eq!(chunks.schema(), &schema);
    let first = chunks.read(0, 65_536).unwrap();
    let second = chunks.read(1, 65_536).unwrap();
    let rows = |batches: &[DataFrame]| batches.iter().map(|b| b.shape().0).collect::<Vec<_>>();
    assert_eq!(rows(&first), [65_536, 14_464]);
    assert_eq!(rows(&second), [65_536, 4_464]);
    assert!(chunks.read(2, 65_536).is_none());
    let all: Vec<DataFrame> = first.into_iter().chain(second).collect();
    assert_bit_identical(&stacked(all), &written);

    // One row group each, projected; any batch size.
    let names: Vec<Arc<str>> = vec!["f64".into(), "low".into(), "micros_utc".into()];
    let chunks = scan_chunks(path, &schema, Some(&names), 1).unwrap();
    assert_eq!(chunks.len(), 4);
    let all: Vec<DataFrame> = (0..4)
        .flat_map(|i| chunks.read(i, 7_000).unwrap())
        .collect();
    assert_eq!(all[0].shape(), (7_000, 3));
    let expected = written.select(["f64", "low", "micros_utc"]).unwrap();
    assert_bit_identical(&stacked(all), &expected);
}

#[test]
fn parquet_scan_chunks_fail_like_read_scan() {
    let written = wide_frame(1_000);
    let file = file_with(&written, "chunks_errors", small_pages().build());
    let path = file.path.to_str().unwrap();
    let schema = parquet_schema(path).unwrap();
    let errors = |expected: &SchemaRef, projection: Option<&[Arc<str>]>| {
        let chunks = scan_chunks(path, expected, projection, 1).err().unwrap();
        let read = read_scan(path, expected, projection).unwrap_err();
        assert_eq!(format!("{chunks:?}"), format!("{read:?}"));
    };
    // The file changed since the plan was built.
    let other = SchemaRef::new(schema.project(&[0, 1]).unwrap());
    errors(&other, None);
    // A missing file.
    let gone = TempFile::new("chunks_gone", "parquet");
    let missing = gone.path.to_str().unwrap();
    let (chunks, read) = (
        scan_chunks(missing, &schema, None, 1).err().unwrap(),
        read_scan(missing, &schema, None).unwrap_err(),
    );
    assert_eq!(format!("{chunks:?}"), format!("{read:?}"));
    // An unknown column (which a plan never asks for).
    errors(&schema, Some(&["nope".into()]));
}

#[test]
fn parquet_scan_chunks_do_not_read_a_corrupt_chunk() {
    let n = 70_000;
    let written = DataFrame::new(vec![
        Series::from("early", (0..n).collect::<Vec<i64>>()),
        Series::from("late", (0..n).map(|i| i * 3).collect::<Vec<i64>>()),
    ])
    .unwrap();
    let file = file_with(&written, "chunks_corrupt", small_pages().build());
    let path = file.path.to_str().unwrap();
    let schema = parquet_schema(path).unwrap();
    // A page header of `late` in the second row group.
    let (late, _) = page_at(path, 1, 1, 1);
    let mut bytes = std::fs::read(path).unwrap();
    bytes[late..late + 8].fill(0xFF);
    std::fs::write(path, bytes).unwrap();

    let chunks = scan_chunks(path, &schema, None, 1).unwrap();
    assert_eq!(chunks.len(), 2);
    let first = stacked(chunks.read(0, 10_000).unwrap());
    assert_bit_identical(&first, &written.head(40_000));
    assert!(chunks.read(1, 10_000).is_none());
    // Without the corrupt column, both read.
    let early: Vec<Arc<str>> = vec!["early".into()];
    let chunks = scan_chunks(path, &schema, Some(&early), 1).unwrap();
    assert!(chunks.read(1, 10_000).is_some());
}

// ---- Whole reads (`read_parquet`, `read_parquet_columns`) around empty
// row groups, nested columns and the size from which columns are decoded
// in parallel. ----

// A flat file written row group by row group, `groups[i]` rows in group
// `i` (zero for an empty row group), with the columns `a` (required
// i64), `b` (optional i64), `s` (optional string) and `d` (required f64)
// in that file order, small pages, and the frame it holds.
fn file_of_row_groups(stem: &str, groups: &[usize]) -> (TempFile, DataFrame) {
    use parquet::data_type::{ByteArray, DoubleType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    let n: usize = groups.iter().sum();
    let a: Vec<i64> = (0..n as i64).map(|g| g * 3 - 5).collect();
    let b: Vec<Option<i64>> = nullable(n, 5, |g| g as i64 * 7);
    let s: Vec<Option<String>> = nullable(n, 4, |g| format!("s{}", g % 97));
    let d: Vec<f64> = (0..n).map(|g| g as f64 / 4.0).collect();
    let schema = Arc::new(
        parse_message_type(
            "message m { required int64 a; optional int64 b; \
             optional binary s (STRING); required double d; }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_data_page_row_count_limit(2_000)
            .set_write_batch_size(500)
            .build(),
    );
    let file = TempFile::new(stem, "parquet");
    let mut writer =
        SerializedFileWriter::new(File::create(&file.path).unwrap(), schema, props).unwrap();
    let mut start = 0;
    for &rows in groups {
        let range = start..start + rows;
        start += rows;
        let mut group = writer.next_row_group().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(&a[range.clone()], None, None)
            .unwrap();
        column.close().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        let levels: Vec<i16> = b[range.clone()]
            .iter()
            .map(|v| v.is_some() as i16)
            .collect();
        let values: Vec<i64> = b[range.clone()].iter().flatten().copied().collect();
        column
            .typed::<Int64Type>()
            .write_batch(&values, Some(&levels), None)
            .unwrap();
        column.close().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        let levels: Vec<i16> = s[range.clone()]
            .iter()
            .map(|v| v.is_some() as i16)
            .collect();
        let values: Vec<ByteArray> = s[range.clone()]
            .iter()
            .flatten()
            .map(|v| ByteArray::from(v.as_str()))
            .collect();
        column
            .typed::<parquet::data_type::ByteArrayType>()
            .write_batch(&values, Some(&levels), None)
            .unwrap();
        column.close().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        column
            .typed::<DoubleType>()
            .write_batch(&d[range], None, None)
            .unwrap();
        column.close().unwrap();
        group.close().unwrap();
    }
    writer.close().unwrap();
    let frame = DataFrame::new(vec![
        Series::from("a", a),
        Series::from("b", b),
        Series::new("s", Arc::new(StringArray::from(s))),
        Series::from("d", d),
    ])
    .unwrap();
    (file, frame)
}

// The rows of each row group of the file at `path`.
fn row_group_rows(path: &str) -> Vec<i64> {
    let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
    reader
        .metadata()
        .row_groups()
        .iter()
        .map(|group| group.num_rows())
        .collect()
}

// The whole file and every projection of it in several orders (the file
// order is `a`, `b`, `s`, `d`), against the frame it was written from.
#[track_caller]
fn assert_whole_reads(path: &str, written: &DataFrame) {
    assert_bit_identical(&read_parquet(path).unwrap(), written);
    let all: Vec<&str> = written.column_names();
    let reversed: Vec<&str> = all.iter().rev().copied().collect();
    for names in [
        all,
        reversed,
        vec!["s", "a"],
        vec!["d", "b", "a"],
        vec!["b", "s", "d"],
        vec!["s"],
        vec!["d"],
    ] {
        let expected = written.select(names.iter().copied()).unwrap();
        let got = read_parquet_columns(path, &names).unwrap();
        assert_eq!(got.column_names(), names);
        assert_bit_identical(&got, &expected);
    }
}

#[test]
fn parquet_whole_reads_skip_over_empty_row_groups() {
    // 20,000 rows, past the size from which columns decode in parallel.
    for (stem, groups) in [
        ("empty_middle", vec![9_000, 0, 11_000]),
        ("empty_end", vec![20_000, 0]),
        ("empty_ends", vec![0, 8_000, 0, 0, 12_000, 0, 0]),
        ("empty_front", vec![0, 20_000]),
        ("empty_pairs", vec![5_000, 0, 5_000, 0, 5_000, 0, 5_000, 0]),
        ("tiny_groups", vec![1, 0, 19_998, 0, 1]),
    ] {
        let (file, written) = file_of_row_groups(stem, &groups);
        let path = file.path.to_str().unwrap();
        let expected: Vec<i64> = groups.iter().map(|&n| n as i64).collect();
        assert_eq!(row_group_rows(path), expected, "{stem}");
        assert_eq!(written.shape(), (20_000, 4));
        assert_whole_reads(path, &written);
    }
}

#[test]
fn parquet_whole_reads_are_the_same_on_both_sides_of_the_parallel_threshold() {
    for n in [16_382, 16_383, 16_384, 16_385] {
        for (stem, groups) in [
            ("limit_one", vec![n]),
            ("limit_two", vec![n / 2, n - n / 2]),
            ("limit_empty_end", vec![n, 0]),
            ("limit_empty_middle", vec![n - 1, 0, 1]),
            ("limit_empty_front", vec![0, n]),
        ] {
            let (file, written) = file_of_row_groups(stem, &groups);
            let path = file.path.to_str().unwrap();
            assert_eq!(written.shape().0, n, "{stem}");
            assert_whole_reads(path, &written);
        }
    }
}

#[test]
fn parquet_whole_reads_of_empty_files_and_small_groups() {
    // Only empty row groups: no rows, but the columns and their types.
    let (file, written) = file_of_row_groups("only_empty_groups", &[0, 0, 0]);
    let path = file.path.to_str().unwrap();
    assert_eq!(row_group_rows(path), [0, 0, 0]);
    assert_eq!(written.shape(), (0, 4));
    assert_whole_reads(path, &written);
    // Few rows in several groups.
    let (file, written) = file_of_row_groups("small_groups", &[3, 0, 2, 1, 0]);
    assert_whole_reads(file.path.to_str().unwrap(), &written);
}

#[test]
fn parquet_whole_reads_of_one_column_and_of_many() {
    let n = 20_000;
    let one = DataFrame::new(vec![Series::from(
        "only",
        nullable(n, 6, |i| i as i64 * 11),
    )])
    .unwrap();
    let props = small_pages()
        .set_max_row_group_row_count(Some(6_000))
        .build();
    let file = file_with(&one, "one_column", props);
    let path = file.path.to_str().unwrap();
    assert_eq!(row_group_rows(path), [6_000, 6_000, 6_000, 2_000]);
    assert_bit_identical(&read_parquet(path).unwrap(), &one);
    assert_bit_identical(&read_parquet_columns(path, &["only"]).unwrap(), &one);

    // The same values among many columns, in the file and projected out.
    let many = DataFrame::new(vec![
        Series::from("x1", (0..n as i64).collect::<Vec<_>>()),
        one.column("only").unwrap().clone(),
        Series::from("x2", (0..n).map(|i| i as f32 * 0.5).collect::<Vec<_>>()),
        Series::new(
            "x3",
            Arc::new(StringArray::from(nullable(n, 3, |i| format!("v{}", i % 5)))),
        ),
    ])
    .unwrap();
    let props = small_pages()
        .set_max_row_group_row_count(Some(6_000))
        .build();
    let file = file_with(&many, "many_columns", props);
    let path = file.path.to_str().unwrap();
    assert_bit_identical(&read_parquet(path).unwrap(), &many);
    assert_bit_identical(&read_parquet_columns(path, &["only"]).unwrap(), &one);
    let names = ["x3", "only", "x1"];
    let expected = many.select(names).unwrap();
    assert_bit_identical(&read_parquet_columns(path, &names).unwrap(), &expected);
}

#[test]
fn parquet_columns_in_requested_order_other_than_the_file_order() {
    let (file, written) = file_of_row_groups("requested_order", &[7_000, 0, 7_000, 6_000, 0]);
    let path = file.path.to_str().unwrap();
    for names in [
        vec!["d", "s", "b", "a"],
        vec!["s", "d"],
        vec!["b", "a"],
        vec!["d", "a", "s"],
    ] {
        let got = read_parquet_columns(path, &names).unwrap();
        assert_eq!(got.column_names(), names);
        assert_eq!(got.shape(), (20_000, names.len()));
        assert_bit_identical(&got, &written.select(names.iter().copied()).unwrap());
    }
    // Names that fail before any data is read.
    let err = read_parquet_columns(path, &["d", "nope"]).unwrap_err();
    assert!(matches!(err, RusticFramesError::ColumnNotFound(ref n) if n == "nope"));
    let err = read_parquet_columns(path, &["d", "a", "d"]).unwrap_err();
    assert!(matches!(err, RusticFramesError::DuplicateColumnName(ref n) if n == "d"));
}

// Root columns of every nested kind next to flat ones, so that a root's
// leaves shift the leaf index of every column after it: `st` is a
// struct with three leaves (one of them a list), `li` a list of nullable
// integers, `dict` a dictionary of strings.
fn nested_batch(n: usize) -> arrow::array::RecordBatch {
    use arrow::array::builder::{Int64Builder, ListBuilder, StringDictionaryBuilder};
    use arrow::array::{ArrayRef, Int64Array, RecordBatch, StructArray};
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::{DataType, Field, Int32Type};
    let list_of = |n: usize, modulus: usize, item_null: usize| -> ArrayRef {
        let mut builder = ListBuilder::new(Int64Builder::new());
        for i in 0..n {
            if i % 9 == 4 {
                builder.append_null();
                continue;
            }
            for j in 0..i % modulus {
                if (i + j) % item_null == 0 {
                    builder.values().append_null();
                } else {
                    builder.values().append_value((i * 10 + j) as i64);
                }
            }
            builder.append(true);
        }
        Arc::new(builder.finish())
    };
    let x = Int32Array::from(nullable(n, 6, |i| i as i32 - 100));
    let y = StringArray::from(nullable(n, 7, |i| format!("y{}", i % 13)));
    let z = list_of(n, 3, 4);
    let fields = vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Utf8, true),
        Field::new("z", z.data_type().clone(), true),
    ];
    let valid = NullBuffer::from((0..n).map(|i| i % 11 != 10).collect::<Vec<_>>());
    let st = StructArray::new(
        fields.into(),
        vec![Arc::new(x), Arc::new(y), z],
        Some(valid),
    );
    let mut dict = StringDictionaryBuilder::<Int32Type>::new();
    for i in 0..n {
        if i % 8 == 3 {
            dict.append_null();
        } else {
            dict.append_value(format!("word{}", i % 6));
        }
    }
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "before",
            Arc::new(Int64Array::from_iter_values(0..n as i64)),
        ),
        ("st", Arc::new(st)),
        ("li", list_of(n, 4, 5)),
        ("dict", Arc::new(dict.finish())),
        (
            "after",
            Arc::new(StringArray::from(nullable(n, 3, |i| format!("a{i}")))),
        ),
    ];
    RecordBatch::try_from_iter_with_nullable(
        columns.into_iter().map(|(name, array)| (name, array, true)),
    )
    .unwrap()
}

fn write_batch(stem: &str, batch: &arrow::array::RecordBatch, rows_per_group: usize) -> TempFile {
    let file = TempFile::new(stem, "parquet");
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_group))
        .set_data_page_row_count_limit(1_500)
        .set_write_batch_size(500)
        .build();
    let mut writer = parquet::arrow::ArrowWriter::try_new(
        File::create(&file.path).unwrap(),
        batch.schema(),
        Some(props),
    )
    .unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    file
}

// `df`'s column `name` is `expected`, type and values.
#[track_caller]
fn assert_column(df: &DataFrame, name: &str, expected: &arrow::array::ArrayRef) {
    let got = df.column(name).unwrap();
    assert_eq!(got.dtype(), expected.data_type(), "dtype of {name}");
    assert_eq!(got.len(), expected.len(), "length of {name}");
    assert_eq!(got.data().to_data(), expected.to_data(), "values of {name}");
}

#[test]
fn parquet_whole_reads_of_nested_and_dictionary_columns() {
    for n in [1_000, 16_383, 16_384, 20_000] {
        let batch = nested_batch(n);
        let file = write_batch("nested", &batch, 7_000);
        let path = file.path.to_str().unwrap();
        let reader = SerializedFileReader::new(File::open(path).unwrap()).unwrap();
        // The leaves of the roots: before, st (x, y, z.item), li, dict, after.
        assert_eq!(
            reader
                .metadata()
                .file_metadata()
                .schema_descr()
                .num_columns(),
            7
        );
        assert_eq!(
            reader
                .metadata()
                .file_metadata()
                .schema_descr()
                .root_schema()
                .get_fields()
                .len(),
            5
        );

        let schema = batch.schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let whole = read_parquet(path).unwrap();
        assert_eq!(whole.column_names(), names);
        assert_eq!(whole.shape(), (n, 5));
        for name in &names {
            assert_column(&whole, name, batch.column_by_name(name).unwrap());
        }
        assert_eq!(
            whole.column("dict").unwrap().dtype(),
            &arrow::datatypes::DataType::Dictionary(
                Box::new(arrow::datatypes::DataType::Int32),
                Box::new(arrow::datatypes::DataType::Utf8)
            )
        );

        // One root at a time, and several in an order other than the file's.
        for name in &names {
            let one = read_parquet_columns(path, &[name]).unwrap();
            assert_eq!(one.column_names(), [*name]);
            assert_column(&one, name, batch.column_by_name(name).unwrap());
        }
        for asked in [
            vec!["after", "st", "before"],
            vec!["li", "dict"],
            vec!["dict", "st"],
            vec!["after", "dict", "li", "st", "before"],
            vec!["st", "after"],
        ] {
            let got = read_parquet_columns(path, &asked).unwrap();
            assert_eq!(got.column_names(), asked);
            for name in &asked {
                assert_column(&got, name, batch.column_by_name(name).unwrap());
            }
        }
    }
}

// `k` flat columns of `n` i64s, the first `a` of them plain and the rest
// gzip, so that a corrupt page header and a corrupt gzip checksum give
// different errors.
fn corruptible(n: usize, group_rows: usize) -> (TempFile, DataFrame) {
    let columns: Vec<Series> = (0..5)
        .map(|c| {
            let values = (0..n as i64).map(|i| i * (c + 1)).collect::<Vec<_>>();
            Series::from(format!("c{c}").as_str(), values)
        })
        .collect();
    let written = DataFrame::new(columns).unwrap();
    let mut props = small_pages().set_max_row_group_row_count(Some(group_rows));
    for c in [3, 4] {
        props = props.set_column_compression(
            format!("c{c}").as_str().into(),
            Compression::GZIP(Default::default()),
        );
    }
    let file = file_with(&written, "corrupt_whole", props.build());
    (file, written)
}

#[test]
fn parquet_whole_reads_fail_with_the_first_corrupt_column_in_file_order() {
    const HEADER: &str =
        "arrow error: Parquet argument error: Parquet error: Unexpected struct field type 15";
    const CHECKSUM: &str = "arrow error: Parquet argument error: External: corrupt gzip stream does not have a matching checksum";
    // Both sides of the size from which the columns decode in parallel.
    for (n, group_rows) in [(16_383, 16_383), (16_384, 16_384), (20_000, 6_000)] {
        let (file, written) = corruptible(n, group_rows);
        let path = file.path.to_str().unwrap();
        let sound = std::fs::read(path).unwrap();
        let last_group = row_group_rows(path).len() - 1;
        // A page header of `c1` in the last row group, a page of `c3`
        // (gzip) and the end of a page of `c4` (gzip) in the first one.
        let (c1, _) = page_at(path, last_group, 1, 1);
        let (c3, c3_len) = page_at(path, 0, 3, 1);
        let (c4, c4_len) = page_at(path, 0, 4, 1);
        let header = |at: usize| at..at + 8;
        let checksum = |at: usize, len: usize| at + len - 8..at + len;
        let corrupt = |ranges: &[std::ops::Range<usize>]| {
            let mut bytes = sound.clone();
            for range in ranges {
                bytes[range.clone()].fill(0xFF);
            }
            std::fs::write(path, bytes).unwrap();
        };
        #[track_caller]
        fn fails(result: Result<DataFrame, RusticFramesError>, message: &str) {
            let err = result.unwrap_err();
            assert!(matches!(err, RusticFramesError::Arrow(_)), "{err:?}");
            assert_eq!(err.to_string(), message);
        }

        // The last column alone.
        corrupt(&[checksum(c4, c4_len)]);
        fails(read_parquet(path), CHECKSUM);
        fails(read_parquet_columns(path, &["c4"]), CHECKSUM);
        fails(read_parquet_columns(path, &["c4", "c0"]), CHECKSUM);
        // The columns before it are fine.
        let names = ["c3", "c2", "c0"];
        let got = read_parquet_columns(path, &names).unwrap();
        assert_bit_identical(&got, &written.select(names).unwrap());

        // Two columns: the first in file order wins, whatever the order
        // asked, and although its bad page is in a later row group.
        corrupt(&[checksum(c4, c4_len), checksum(c3, c3_len)]);
        fails(read_parquet(path), CHECKSUM);
        corrupt(&[checksum(c4, c4_len), header(c1)]);
        fails(read_parquet(path), HEADER);
        fails(read_parquet_columns(path, &["c4", "c1"]), HEADER);
        fails(read_parquet_columns(path, &["c1", "c4", "c0"]), HEADER);
        fails(read_parquet_columns(path, &["c4", "c3", "c0"]), CHECKSUM);
        corrupt(&[header(c1), checksum(c3, c3_len), checksum(c4, c4_len)]);
        fails(read_parquet(path), HEADER);
        fails(read_parquet_columns(path, &["c4", "c3"]), CHECKSUM);
    }
}

#[test]
fn parquet_scan_chunks_encode_strings_with_small_dictionaries() {
    // Row groups of 700 rows, each with other values of `few`; the
    // dictionary of `many` is too large in the first group only.
    let n = 3_000;
    let few = |i: usize| (i % 7 != 3).then(|| format!("v{}", i % 3 + i / 700));
    let many = |i: usize| format!("{:040}", if i < 700 { i * 7_919 } else { 0 });
    let df = DataFrame::new(vec![
        Series::from("n", (0..n as i64).collect::<Vec<_>>()),
        Series::new("few", Arc::new(StringArray::from_iter((0..n).map(few)))),
        Series::from("many", (0..n).map(many).collect::<Vec<_>>()),
    ])
    .unwrap();
    let file = TempFile::new("encoded", "parquet");
    let batch = df_to_record_batch(&df).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(700))
        .build();
    let out = File::create(&file.path).unwrap();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let path = file.path.to_str().unwrap();
    let schema = parquet_schema(path).unwrap();
    let dtype = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    for min_rows in [1, 1_000, n] {
        let plain = scan_chunks(path, &schema, None, min_rows).unwrap();
        assert!(!plain.encodes_strings());
        let encoded = scan_chunks(path, &schema, None, min_rows).unwrap();
        let encoded = encoded.encode_strings(&dtype);
        assert!(encoded.encodes_strings());
        assert_eq!(encoded.schema(), plain.schema());
        // Batches inside a row group, on its end and over several.
        for batch_rows in [64, 350, 700, 1_500, n] {
            for i in 0..plain.len() {
                let want = plain.read(i, batch_rows).unwrap();
                let got = encoded.read(i, batch_rows).unwrap();
                assert_eq!(got.len(), want.len());
                for (got, want) in got.iter().zip(&want) {
                    let dtypes: Vec<_> = got.columns().iter().map(Series::dtype).collect();
                    assert_eq!(dtypes, [&DataType::Int64, &dtype, &DataType::Utf8]);
                    let text = |s: &Series| {
                        s.with_data(arrow::compute::cast(s.data(), &DataType::Utf8).unwrap())
                    };
                    let [n, few, many] = got.columns() else {
                        unreachable!()
                    };
                    let got = DataFrame::new(vec![n.clone(), text(few), many.clone()]).unwrap();
                    assert_bit_identical(&got, want);
                }
            }
        }
    }
    // Nothing to encode among the columns read.
    let names = [Arc::from("n"), Arc::from("many")];
    let chunks = scan_chunks(path, &schema, Some(&names), 1).unwrap();
    assert!(!chunks.encode_strings(&dtype).encodes_strings());
}

// Whether `encode_strings` encodes the only column of `path`.
fn encodes_the_column(path: &str) -> bool {
    let schema = parquet_schema(path).unwrap();
    let dtype = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let chunks = scan_chunks(path, &schema, None, 1).unwrap();
    chunks.encode_strings(&dtype).encodes_strings()
}

#[test]
fn parquet_scan_chunks_do_not_encode_json_columns() {
    // JSON columns read as `Utf8`, but the dictionary decoder types their
    // values as binary: reading them as dictionaries of strings would
    // panic in release builds.
    use parquet::data_type::ByteArray;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    for annotation in ["JSON", "ENUM", "UTF8"] {
        let text = format!("message m {{ required binary j ({annotation}); }}");
        let schema = Arc::new(parse_message_type(&text).unwrap());
        let file = TempFile::new("json", "parquet");
        let out = File::create(&file.path).unwrap();
        let mut writer = SerializedFileWriter::new(out, schema, Arc::default()).unwrap();
        let mut group = writer.next_row_group().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        let values: Vec<ByteArray> = (0..100)
            .map(|i| ByteArray::from(format!("{{\"k\":{}}}", i % 3).as_str()))
            .collect();
        (column.typed::<parquet::data_type::ByteArrayType>())
            .write_batch(&values, None, None)
            .unwrap();
        column.close().unwrap();
        group.close().unwrap();
        writer.close().unwrap();
        let path = file.path.to_str().unwrap();
        // Only text columns are read as dictionaries.
        assert_eq!(
            encodes_the_column(path),
            annotation == "UTF8",
            "{annotation}"
        );
    }
}

#[test]
fn parquet_scan_chunks_do_not_encode_after_the_dictionary_is_given_up() {
    // The writer gives its dictionary up after a few values: the dictionary
    // page is tiny, but most of the pages are plain.
    let n = 5_000;
    let df = DataFrame::new(vec![Series::from(
        "s",
        (0..n)
            .map(|i| format!("value-{:06}", i % 50))
            .collect::<Vec<_>>(),
    )])
    .unwrap();
    let batch = df_to_record_batch(&df).unwrap();
    for (limit, encoded) in [(64, false), (1 << 20, true)] {
        let file = TempFile::new("fallback", "parquet");
        let props = WriterProperties::builder()
            .set_dictionary_page_size_limit(limit)
            .set_data_page_row_count_limit(500)
            .build();
        let out = File::create(&file.path).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(out, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let path = file.path.to_str().unwrap();
        assert_eq!(encodes_the_column(path), encoded, "limit {limit}");
        // Either way, scans give the same rows.
        let got = read_parquet(path).unwrap();
        assert_bit_identical(&got, &df);
    }
}
