//! The eight integer dtypes in every operation: the limits of each dtype
//! survive aggregation, sorting, joins, membership, comparisons and I/O, and
//! which pairs of integers arithmetic accepts, with the exact error of the
//! others.

use crate::dtype::{is_float, is_integer, with_primitive_type};
use crate::io::test_util::TempFile;
use crate::numeric_promotion_tests::{ARITHMETIC, arithmetic, binary, err_text, pairs};
use crate::test_util::{assert_bit_identical, values};
use crate::{
    AggExpr, BinaryOp, DataFrame, GroupByOptions, ScalarValue, Series, col, read_csv, read_parquet,
    write_csv, write_parquet,
};
use arrow::array::{ArrayRef, ArrowNativeTypeOp, PrimitiveArray};
use arrow::datatypes::{ArrowPrimitiveType, DataType};
use std::sync::Arc;

const INTEGERS: [DataType; 8] = [
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::UInt8,
    DataType::UInt16,
    DataType::UInt32,
    DataType::UInt64,
];

// The least and the greatest value of an integer dtype.
fn limits(dtype: &DataType) -> (i128, i128) {
    with_primitive_type!(
        dtype,
        int,
        |T| {
            type N = <T as ArrowPrimitiveType>::Native;
            (N::MIN_TOTAL_ORDER as i128, N::MAX_TOTAL_ORDER as i128)
        },
        panic!("not an integer: {dtype:?}")
    )
}

// A column of an integer dtype holding `values`, which it must be able to.
fn ints(name: &str, dtype: &DataType, values: &[Option<i128>]) -> Series {
    let data = with_primitive_type!(
        dtype,
        int,
        |T| {
            let exact = |v: i128| <T as ArrowPrimitiveType>::Native::try_from(v).unwrap();
            let values = values.iter().map(|v| v.map(exact));
            Arc::new(values.collect::<PrimitiveArray<T>>()) as ArrayRef
        },
        panic!("not an integer: {dtype:?}")
    );
    Series::new(name, data)
}

// The widest integer dtype of the same signedness, which sums have.
fn widest(dtype: &DataType) -> DataType {
    if limits(dtype).0 == 0 {
        DataType::UInt64
    } else {
        DataType::Int64
    }
}

// The text of each value of an integer column.
fn shown(values: &[Option<i128>]) -> Vec<String> {
    let text = |v: &Option<i128>| v.map_or("null".to_string(), |v| v.to_string());
    values.iter().map(text).collect()
}

#[test]
fn test_series_operations_take_the_limits_of_every_integer() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let all = [Some(max), None, Some(min), Some(1)];
        let s = ints("v", &dtype, &all);
        assert_eq!(values(&s), shown(&all));
        assert_eq!(s.min().unwrap().to_string(), min.to_string());
        assert_eq!(s.max().unwrap().to_string(), max.to_string());
        assert_eq!(s.max().unwrap().data_type(), Some(dtype.clone()));
        assert_eq!(s.count(), 3);
        // Exact, in the widest dtype of the family.
        let ends = ints("v", &dtype, &all[..3]);
        let sum = ends.sum().unwrap();
        assert_eq!(sum.data_type(), Some(widest(&dtype)));
        assert_eq!(sum.to_string(), (min + max).to_string());
        assert_eq!(ends.mean().unwrap(), (min + max) as f64 / 2.0);
        // Two values a distance d apart have the variance d * d / 2.
        let var = ends.var().unwrap();
        let d = max as f64 - min as f64;
        assert!((var / (d * d / 2.0) - 1.0).abs() < 1e-12, "{dtype:?} {var}");
        assert_eq!(ends.std().unwrap(), var.sqrt());
        // Membership and comparisons, with the limits of the dtype itself.
        let hits = s.is_in(&ints("w", &dtype, &[Some(max)])).unwrap();
        assert_eq!(values(&hits), ["true", "false", "false", "false"]);
        let below = s.less_than(s.max().unwrap()).unwrap();
        assert_eq!(values(&below), ["false", "null", "true", "true"]);
        let same = s.equal(s.data()).unwrap();
        assert_eq!(values(&same), ["true", "null", "true", "true"]);
        // Nulls are filled and dropped in the dtype.
        let filled = s.fill_null(&ints("f", &dtype, &[Some(1); 4])).unwrap();
        assert_eq!(filled.dtype(), &dtype);
        assert_eq!(values(&filled)[1], "1");
        let kept = s.drop_null().unwrap();
        assert_eq!(values(&kept), shown(&[Some(max), Some(min), Some(1)]));
    }
}

#[test]
fn test_frame_operations_take_the_limits_of_every_integer() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let df = DataFrame::new(vec![
            ints("k", &dtype, &[Some(max), None, Some(min), Some(max)]),
            ints("v", &dtype, &[Some(min), Some(1), Some(max), Some(max)]),
        ])
        .unwrap();
        let column = |df: &DataFrame, name: &str| {
            let s = df.column(name).unwrap();
            (s.dtype().clone(), values(s))
        };
        let sorted = df.sort_by("k", true).unwrap();
        let want = shown(&[Some(min), Some(max), Some(max), None]);
        assert_eq!(column(&sorted, "k"), (dtype.clone(), want));
        let top = df.top_k(&[("k", false)], 2).unwrap();
        assert_eq!(column(&top, "k").1, shown(&[Some(max); 2]));
        // Keys and aggregates of a group-by.
        let aggs = [
            AggExpr::sum("v").alias("sum"),
            AggExpr::mean("v").alias("mean"),
            AggExpr::min("v").alias("min"),
            AggExpr::max("v").alias("max"),
            AggExpr::count("v").alias("count"),
        ];
        let options = GroupByOptions::new().dropna(false);
        let out = df.group_by_with(&["k"], options).unwrap();
        let out = out.agg(&aggs).unwrap();
        let keys = [Some(min), Some(max), None];
        assert_eq!(column(&out, "k"), (dtype.clone(), shown(&keys)));
        let sums = [Some(max), Some(min + max), Some(1)];
        assert_eq!(column(&out, "sum"), (widest(&dtype), shown(&sums)));
        assert_eq!(column(&out, "mean").0, DataType::Float64);
        let least = [Some(max), Some(min), Some(1)];
        assert_eq!(column(&out, "min"), (dtype.clone(), shown(&least)));
        let most = [Some(max), Some(max), Some(1)];
        assert_eq!(column(&out, "max"), (dtype.clone(), shown(&most)));
        assert_eq!(column(&out, "count").1, ["1", "2", "1"]);
        // Joined with the same keys in the widest dtype.
        let right = DataFrame::new(vec![ints("k", &widest(&dtype), &[Some(max)])]).unwrap();
        let inner = df.join_inner(&right, "k", "k").unwrap();
        assert_eq!(column(&inner, "k"), (dtype.clone(), shown(&[Some(max); 2])));
        // Stacked, and selected by a mask.
        let twice = DataFrame::concat(&[df.clone(), df.clone()]).unwrap();
        assert_eq!(column(&twice, "k").0, dtype);
        assert_eq!(twice.shape(), (8, 2));
        let kept = df.filter(col("k").eq(col("v"))).unwrap();
        assert_eq!(column(&kept, "v").1, shown(&[Some(max)]));
    }
}

#[test]
fn test_files_keep_the_limits_of_every_integer() {
    let columns = INTEGERS.iter().map(|dtype| {
        let (min, max) = limits(dtype);
        ints(&dtype.to_string(), dtype, &[Some(max), None, Some(min)])
    });
    let df = DataFrame::new(columns.collect()).unwrap();
    let file = TempFile::new("integers", "parquet");
    let path = file.path.to_str().unwrap();
    write_parquet(&df, path).unwrap();
    assert_bit_identical(&read_parquet(path).unwrap(), &df);
    // A CSV file has no dtypes: integers are read as Int64, as in pandas.
    let df = DataFrame::new(df.columns()[..7].to_vec()).unwrap();
    let file = TempFile::new("integers", "csv");
    let path = file.path.to_str().unwrap();
    write_csv(&df, path).unwrap();
    let back = read_csv(path).unwrap();
    for (read, written) in back.columns().iter().zip(df.columns()) {
        assert_eq!(read.dtype(), &DataType::Int64);
        assert_eq!(values(read), values(written));
    }
}

#[test]
fn test_true_division_of_every_two_integers_is_float64() {
    for (l, r, _) in pairs() {
        if !is_integer(&l) || !is_integer(&r) {
            continue;
        }
        let (a, b) = (limits(&l).1, limits(&r).1);
        let df = DataFrame::new(vec![
            ints("a", &l, &[Some(a), Some(1), None]),
            ints("b", &r, &[Some(b), Some(0), Some(1)]),
        ])
        .unwrap();
        let ratio = (col("a") / col("b")).evaluate(&df).unwrap();
        let want = vec![Some(a as f64 / b as f64), Some(f64::INFINITY), None];
        assert_eq!(ratio, Series::from("a / b", want), "{l:?} {r:?}");
    }
}

// Whether arithmetic `op` runs in the type `common`.
fn runs_in(op: BinaryOp, common: &DataType) -> bool {
    match common {
        DataType::Int32 | DataType::Int64 => true,
        _ => is_float(common) && op != BinaryOp::Rem,
    }
}

#[test]
fn test_integer_pairs_arithmetic_rejects() {
    for (l, r, common) in pairs() {
        if !is_integer(&l) || !is_integer(&r) {
            continue;
        }
        let (a, b) = (ints("a", &l, &[Some(6)]), ints("b", &r, &[Some(3)]));
        let df = DataFrame::new(vec![a.clone(), b.clone()]).unwrap();
        for (op, symbol) in ARITHMETIC {
            let expr = binary(op, col("a"), col("b"));
            if runs_in(op, &common) {
                assert_eq!(arithmetic(op, &a, &b).unwrap().dtype(), &common);
                continue;
            }
            let want = format!("TypeMismatch(\"{symbol} not supported between {l:?} and {r:?}\")");
            assert_eq!(err_text(arithmetic(op, &a, &b)), want);
            // `/` of two integers is a true division in expressions.
            if op != BinaryOp::Div {
                assert_eq!(err_text(expr.evaluate(&df)), want);
                assert_eq!(err_text(df.clone().lazy().select([expr]).collect()), want);
            }
        }
    }
}

#[test]
fn test_scalars_of_every_integer_convert_exactly() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let s = ints("v", &dtype, &[Some(min), Some(max)]);
        let (least, most) = (s.min().unwrap(), s.max().unwrap());
        assert_eq!(least.as_i64(), Some(min as i64));
        assert_eq!(least.as_u64(), u64::try_from(min).ok());
        assert_eq!(most.as_i64(), i64::try_from(max).ok());
        assert_eq!(most.as_u64(), Some(max as u64));
        assert_eq!(most.as_f64(), Some(max as f64));
        assert_ne!(most, ScalarValue::Null);
    }
}
