//! A join computed the slow, obvious way, for tests to compare the join
//! engines with: the pairs of rows come from grouping the rows by their
//! keys' values, read straight from the Arrow arrays, and nothing of the
//! engines' key numbering, hash tables, blocks or swapping is used. Only
//! the generic row gather (`DataFrame::take`) and Arrow's cast and zip
//! kernels build the output columns.

use crate::{DataFrame, JoinOptions, RusticFramesError, Series};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Int64Array, UInt32Array};
use arrow::datatypes::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RefHow {
    Inner,
    Left,
    Outer,
}

// The expected (left row, right row) pairs of rows whose keys are given as
// text (`None`: matches nothing): the left rows in order, each with its
// matching right rows in ascending order (or once with no right row in a
// left or outer join when it has none), then, in an outer join, the right
// rows nothing matched, in order.
pub(crate) fn ref_pairs(
    left: &[Option<String>],
    right: &[Option<String>],
    how: RefHow,
) -> Vec<(Option<i64>, Option<i64>)> {
    let mut by_key: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
    for (j, k) in right.iter().enumerate() {
        if let Some(k) = k {
            by_key.entry(k.as_str()).or_default().push(j);
        }
    }
    let mut seen = vec![false; right.len()];
    let mut out = Vec::new();
    for (i, k) in left.iter().enumerate() {
        match k.as_deref().and_then(|k| by_key.get(k)) {
            Some(js) => {
                for &j in js {
                    seen[j] = true;
                    out.push((Some(i as i64), Some(j as i64)));
                }
            }
            None if how != RefHow::Inner => out.push((Some(i as i64), None)),
            None => {}
        }
    }
    if how == RefHow::Outer {
        out.extend(
            (0..right.len())
                .filter(|&j| !seen[j])
                .map(|j| (None, Some(j as i64))),
        );
    }
    out
}

// The `Int64` column `name` of `df`.
pub(crate) fn row_ids(df: &DataFrame, name: &str) -> Vec<Option<i64>> {
    let arr = df
        .column(name)
        .unwrap()
        .as_primitive::<Int64Array>()
        .unwrap();
    arr.iter().collect()
}

// One key value, as the arrays hold it.
enum Value {
    Null,
    Int(i128),
    Float(f64),
    Str(String),
}

fn primitive_values<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    value: impl Fn(T::Native) -> Value,
) -> Vec<Value> {
    let array = array.as_primitive::<T>();
    (0..array.len())
        .map(|i| {
            if array.is_null(i) {
                Value::Null
            } else {
                value(array.value(i))
            }
        })
        .collect()
}

fn values(series: &Series) -> Vec<Value> {
    let a = series.data();
    let int = |v: i128| Value::Int(v);
    match a.data_type() {
        DataType::Int8 => primitive_values::<Int8Type>(a, |v| int(v.into())),
        DataType::Int16 => primitive_values::<Int16Type>(a, |v| int(v.into())),
        DataType::Int32 => primitive_values::<Int32Type>(a, |v| int(v.into())),
        DataType::Int64 => primitive_values::<Int64Type>(a, |v| int(v.into())),
        DataType::UInt8 => primitive_values::<UInt8Type>(a, |v| int(v.into())),
        DataType::UInt16 => primitive_values::<UInt16Type>(a, |v| int(v.into())),
        DataType::UInt32 => primitive_values::<UInt32Type>(a, |v| int(v.into())),
        DataType::UInt64 => primitive_values::<UInt64Type>(a, |v| int(v.into())),
        DataType::Float32 => primitive_values::<Float32Type>(a, |v| Value::Float(v.into())),
        DataType::Float64 => primitive_values::<Float64Type>(a, Value::Float),
        DataType::Date32 => primitive_values::<Date32Type>(a, |v| int(v.into())),
        DataType::Date64 => primitive_values::<Date64Type>(a, |v| int(v.into())),
        DataType::Timestamp(TimeUnit::Second, _) => {
            primitive_values::<TimestampSecondType>(a, |v| int(v.into()))
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            primitive_values::<TimestampMillisecondType>(a, |v| int(v.into()))
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            primitive_values::<TimestampMicrosecondType>(a, |v| int(v.into()))
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            primitive_values::<TimestampNanosecondType>(a, |v| int(v.into()))
        }
        DataType::Boolean => {
            let a = a.as_boolean();
            (0..a.len())
                .map(|i| {
                    if a.is_null(i) {
                        Value::Null
                    } else {
                        int(a.value(i).into())
                    }
                })
                .collect()
        }
        DataType::Utf8 => {
            let a = a.as_string::<i32>();
            (0..a.len())
                .map(|i| {
                    if a.is_null(i) {
                        Value::Null
                    } else {
                        Value::Str(a.value(i).to_string())
                    }
                })
                .collect()
        }
        other => panic!("the reference join has no keys of type {other:?}"),
    }
}

// What a value matches under `options`, as text: equal texts match, `None`
// matches nothing. Integers, dates and timestamps are compared by value,
// also against floats with the same value (-0.0 is 0.0); null and, unless
// `nan_is_null` is off, NaN are one missing key, which matches itself only
// when `nulls_equal`.
fn canonical(value: &Value, options: JoinOptions) -> Option<String> {
    let missing = || options.nulls_equal.then(|| "missing".to_string());
    match value {
        Value::Null => missing(),
        Value::Float(f) if f.is_nan() => {
            if options.nan_is_null {
                missing()
            } else {
                Some("nan".to_string())
            }
        }
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 1e30 => Some(format!("i{}", *f as i128)),
        Value::Float(f) => Some(format!("f{}", f.to_bits())),
        Value::Int(i) => Some(format!("i{i}")),
        Value::Str(s) => Some(format!("s{s}")),
    }
}

// The text of each row's key over the columns `on`: `None` when any of its
// values matches nothing.
fn row_keys(df: &DataFrame, on: &[&str], options: JoinOptions) -> Vec<Option<String>> {
    let columns: Vec<Vec<Option<String>>> = on
        .iter()
        .map(|name| {
            values(df.column(name).unwrap())
                .iter()
                .map(|v| canonical(v, options))
                .collect()
        })
        .collect();
    (0..df.shape().0)
        .map(|i| {
            columns
                .iter()
                .map(|c| c[i].as_deref())
                .collect::<Option<Vec<_>>>()
                .map(|parts| parts.join("\u{1}"))
        })
        .collect()
}

// The type of an outer join's key column when its two sides differ:
// integers widen to the smallest type holding both (a signed and an
// unsigned one need twice the unsigned width), any float side makes
// `Float64`, other types keep the left one.
fn common_type(left: &DataType, right: &DataType) -> DataType {
    use DataType::*;
    if left == right {
        return left.clone();
    }
    let int = |t: &DataType| match t {
        Int8 => Some((true, 8)),
        Int16 => Some((true, 16)),
        Int32 => Some((true, 32)),
        Int64 => Some((true, 64)),
        UInt8 => Some((false, 8)),
        UInt16 => Some((false, 16)),
        UInt32 => Some((false, 32)),
        UInt64 => Some((false, 64)),
        _ => None,
    };
    match (int(left), int(right)) {
        (Some((ls, lw)), Some((rs, rw))) => {
            let signed = ls || rs;
            let need = |s: bool, w: u32| if signed && !s { w * 2 } else { w };
            match (signed, need(ls, lw).max(need(rs, rw))) {
                (true, 8) => Int8,
                (true, 16) => Int16,
                (true, 32) => Int32,
                (true, _) => Int64,
                (false, 8) => UInt8,
                (false, 16) => UInt16,
                (false, 32) => UInt32,
                (false, _) => UInt64,
            }
        }
        (None, None) if !left.is_numeric() => left.clone(),
        _ => Float64,
    }
}

// `array` as `target`, failing when a value does not fit; timestamps of one
// unit only change their label.
fn cast_to(array: &ArrayRef, target: &DataType) -> Result<ArrayRef, RusticFramesError> {
    if array.data_type() == target {
        return Ok(array.clone());
    }
    if let (DataType::Timestamp(a, _), DataType::Timestamp(b, _)) = (array.data_type(), target)
        && a == b
    {
        let data = array
            .to_data()
            .into_builder()
            .data_type(target.clone())
            .build()?;
        return Ok(arrow::array::make_array(data));
    }
    let strict = arrow::compute::CastOptions {
        safe: false,
        ..Default::default()
    };
    Ok(arrow::compute::cast_with_options(array, target, &strict)?)
}

// The frame `left` joined with `right` on the columns `left_on` and
// `right_on`: the left columns, then the right ones but the keys, a right
// name that is taken getting `_right` (then `_right2`, ...); in an outer
// join the key columns take the right key at right-only rows, cast to the
// common type of both sides.
pub(crate) fn reference_join(
    left: &DataFrame,
    right: &DataFrame,
    left_on: &[&str],
    right_on: &[&str],
    how: RefHow,
    options: JoinOptions,
) -> Result<DataFrame, RusticFramesError> {
    let pairs = ref_pairs(
        &row_keys(left, left_on, options),
        &row_keys(right, right_on, options),
        how,
    );
    let left_idx: UInt32Array = pairs.iter().map(|p| p.0.map(|i| i as u32)).collect();
    let right_idx: UInt32Array = pairs.iter().map(|p| p.1.map(|i| i as u32)).collect();

    let mut columns = left.take(&left_idx)?.columns().to_vec();
    if how == RefHow::Outer {
        let from_left: BooleanArray = left_idx.iter().map(|i| Some(i.is_some())).collect();
        for (&l, &r) in left_on.iter().zip(right_on) {
            let pos = left.columns().iter().position(|c| c.name() == l).unwrap();
            let right_taken =
                arrow::compute::take(right.column(r)?.data().as_ref(), &right_idx, None)?;
            let target = common_type(columns[pos].dtype(), right_taken.data_type());
            let overlaid = arrow::compute::kernels::zip::zip(
                &from_left,
                &cast_to(columns[pos].data(), &target)?,
                &cast_to(&right_taken, &target)?,
            )?;
            columns[pos] = columns[pos].derived(l, overlaid);
        }
    }
    let left_names = left.column_names();
    let mut emitted: Vec<String> = Vec::new();
    let taken = right.take(&right_idx)?;
    for column in taken
        .columns()
        .iter()
        .filter(|c| !right_on.contains(&c.name()))
    {
        let taken_name = |n: &str| left_names.contains(&n) || emitted.iter().any(|e| e == n);
        let mut name = column.name().to_string();
        if taken_name(&name) {
            name = format!("{}_right", column.name());
            let mut suffix = 2;
            while taken_name(&name) {
                name = format!("{}_right{suffix}", column.name());
                suffix += 1;
            }
        }
        emitted.push(name.clone());
        columns.push(column.derived(&name, column.data().clone()));
    }
    DataFrame::new(columns)
}
