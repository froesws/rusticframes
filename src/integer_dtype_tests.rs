//! The eight integer dtypes in every operation: the limits of each dtype
//! survive aggregation, sorting, joins, membership, comparisons and I/O, and
//! which pairs of integers arithmetic accepts, with the exact error of the
//! others.

use crate::dtype::{is_integer, with_primitive_type};
use crate::io::test_util::TempFile;
use crate::numeric_promotion_tests::{ARITHMETIC, arithmetic, binary, err_text, pairs};
use crate::test_util::{assert_bit_identical, values};
use crate::{
    AggExpr, BinaryOp, DataFrame, Expr, GroupByOptions, ScalarValue, Series, col, lit, read_csv,
    read_parquet, write_csv, write_parquet,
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

// Whether arithmetic `op` runs in the type `common`: `%` is integer-only, and a
// signed integer meets a UInt64 in Float64.
fn runs_in(op: BinaryOp, common: &DataType) -> bool {
    op != BinaryOp::Rem || is_integer(common)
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

// What `x op y` gives in the integer dtype `common`, or its error at row 0:
// a zero divisor, or a result outside the dtype. `MIN % -1` is 0, which fits.
fn computed(op: BinaryOp, x: i128, y: i128, common: &DataType) -> Result<i128, String> {
    let (min, max) = limits(common);
    let symbol = ARITHMETIC.iter().find(|(o, _)| *o == op).unwrap().1;
    if matches!(op, BinaryOp::Div | BinaryOp::Rem) && y == 0 {
        return Err("DivisionByZero".to_string());
    }
    let exact = match op {
        BinaryOp::Add => Some(x + y),
        BinaryOp::Sub => Some(x - y),
        // `None`: two UInt64 can have a product above an i128.
        BinaryOp::Mul => x.checked_mul(y),
        BinaryOp::Div => Some(x / y),
        BinaryOp::Rem => Some(x % y),
        _ => unreachable!("not arithmetic"),
    };
    exact.filter(|v| (min..=max).contains(v)).ok_or_else(|| {
        format!("ArithmeticOverflow(\"{x} {symbol} {y} overflows {common:?} at index 0\")")
    })
}

// The limits of an integer dtype, their neighbours and small values.
fn edges(dtype: &DataType) -> Vec<i128> {
    let (min, max) = limits(dtype);
    let mut out = vec![min, min + 1, -9, -1, 0, 1, 2, 7, max - 1, max];
    out.retain(|v| (min..=max).contains(v));
    out.dedup();
    out
}

// Every pair of integers whose common type is an integer too (all but a
// signed one with a UInt64), with that type.
fn integer_pairs() -> Vec<(DataType, DataType, DataType)> {
    let mut out = pairs();
    out.retain(|(l, r, common)| is_integer(l) && is_integer(r) && is_integer(common));
    out
}

#[test]
fn test_arithmetic_runs_in_every_integer_type() {
    for (l, r, common) in integer_pairs() {
        for (op, symbol) in ARITHMETIC {
            let what = format!("{l:?} {symbol} {r:?}");
            // The pairs that fail, one at a time; then the others, and
            // nulls, as one column.
            let (mut xs, mut ys) = (vec![None, Some(1), None], vec![Some(1), None, None]);
            let mut want = vec![None; 3];
            for x in edges(&l) {
                for y in edges(&r) {
                    match computed(op, x, y, &common) {
                        Ok(v) => {
                            xs.push(Some(x));
                            ys.push(Some(y));
                            want.push(Some(v));
                        }
                        Err(error) => {
                            let a = ints("a", &l, &[Some(x)]);
                            let b = ints("b", &r, &[Some(y)]);
                            assert_eq!(err_text(arithmetic(op, &a, &b)), error, "{what}");
                        }
                    }
                }
            }
            let (a, b) = (ints("a", &l, &xs), ints("b", &r, &ys));
            let want = ints(&format!("a {symbol} b"), &common, &want);
            assert_eq!(arithmetic(op, &a, &b).unwrap(), want, "{what}");
            if op != BinaryOp::Div {
                let df = DataFrame::new(vec![a, b]).unwrap();
                let got = binary(op, col("a"), col("b")).evaluate(&df).unwrap();
                assert_eq!(got, want, "expression {what}");
            }
        }
    }
}

// One failing row is found wherever it is (in a vector, in the rest after
// the last one, in a later block of a parallel run), and it is the first.
#[test]
fn test_integer_arithmetic_reports_the_first_failing_row() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let failing = [
            (BinaryOp::Add, max, 1),
            (BinaryOp::Sub, min, 1),
            (BinaryOp::Mul, max, 2),
            (BinaryOp::Div, 1, 0),
            (BinaryOp::Rem, 1, 0),
        ];
        for (op, x, y) in failing {
            let error = computed(op, x, y, &dtype).unwrap_err();
            let check = |len: usize, at: usize| {
                let (mut xs, mut ys) = (vec![Some(2); len], vec![Some(1); len]);
                for i in [at, len - 1] {
                    (xs[i], ys[i]) = (Some(x), Some(y));
                }
                let (a, b) = (ints("a", &dtype, &xs), ints("b", &dtype, &ys));
                let want = error.replace("index 0", &format!("index {at}"));
                assert_eq!(err_text(arithmetic(op, &a, &b)), want, "{dtype:?} {len}");
            };
            (0..130).for_each(|at| check(130, at));
            check(200_000, 0);
            check(200_000, 123_457);
            check(200_000, 199_999);
        }
    }
}

// The value under a null is arbitrary: it neither overflows nor divides.
#[test]
fn test_integer_arithmetic_ignores_values_under_nulls() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let nulls: Vec<bool> = (0..150).map(|i| i % 3 != 0).collect();
        let under = |name: &str, null: i128, valid: i128| {
            let values: Vec<_> = nulls
                .iter()
                .map(|&v| if v { valid } else { null })
                .collect();
            let values: Vec<_> = values.into_iter().map(Some).collect();
            let data = ints(name, &dtype, &values).data().to_data();
            let nulls = arrow::buffer::NullBuffer::from(nulls.clone());
            let data = data.into_builder().nulls(Some(nulls)).build().unwrap();
            Series::new(name, arrow::array::make_array(data))
        };
        for (op, symbol) in ARITHMETIC {
            let (x, y) = match op {
                BinaryOp::Add | BinaryOp::Mul => (max, max),
                BinaryOp::Sub => (min, max),
                _ => (min, 0),
            };
            let got = arithmetic(op, &under("a", x, 7), &under("b", y, 3)).unwrap();
            let value = computed(op, 7, 3, &dtype).unwrap();
            let want: Vec<_> = nulls.iter().map(|&v| v.then_some(value)).collect();
            assert_eq!(got, ints(&format!("a {symbol} b"), &dtype, &want));
        }
    }
}

// Lengths around a validity word, a kernel block and the parallel threshold.
const LENGTHS: [usize; 9] = [1, 63, 64, 65, 130, 1_025, 16_385, 65_535, 65_601];

// A null holds a 0, as Arrow builders leave it, so that it underflows or
// divides by zero without being an error: nulls on the left, on the right and
// on both sides, in whole columns and in slices that start inside a word.
#[test]
fn test_nullable_integer_arithmetic_matches_the_reference() {
    for dtype in INTEGERS {
        for len in LENGTHS {
            let column = |name: &str, period: usize, value: fn(usize) -> i128| {
                let row = |i: usize| (i % period != period - 1).then(|| value(i));
                let values: Vec<_> = (0..len + 3).map(row).collect();
                (ints(name, &dtype, &values), values)
            };
            // One null in every `period` rows: 1 is a column of nulls.
            let none = usize::MAX;
            for (left, right) in [(7, none), (none, 7), (7, 5), (1, none), (none, 1)] {
                let (a, xs) = column("a", left, |i| (i % 5 + 6) as i128);
                let (b, ys) = column("b", right, |i| (i % 6 + 1) as i128);
                for start in [0, 3] {
                    let (a, b) = (a.slice(start, len).unwrap(), b.slice(start, len).unwrap());
                    let rows = || xs[start..].iter().zip(&ys[start..]).take(len);
                    for (op, symbol) in ARITHMETIC {
                        let value = |x, y| computed(op, x, y, &dtype).unwrap();
                        let want: Vec<_> = rows()
                            .map(|(x, y)| x.zip(*y).map(|(x, y)| value(x, y)))
                            .collect();
                        let want = ints(&format!("a_slice {symbol} b_slice"), &dtype, &want);
                        let got = arithmetic(op, &a, &b).unwrap();
                        assert_eq!(got, want, "{dtype:?} {len} {left} {right} {start}");
                    }
                }
            }
        }
    }
}

// Null rows that would fail come before, between and after the valid ones
// that do: the error names the first valid one. The nulls of `ints` hold 0,
// which fails only a division, a remainder or an unsigned difference; the
// next test gives them overflowing values too.
#[test]
fn test_nullable_integer_arithmetic_reports_the_first_valid_failing_row() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let failing = [
            (BinaryOp::Add, max, 1),
            (BinaryOp::Sub, min, 1),
            (BinaryOp::Mul, max, 2),
            (BinaryOp::Div, 1, 0),
            (BinaryOp::Rem, 1, 0),
        ];
        for (op, x, y) in failing {
            let error = computed(op, x, y, &dtype).unwrap_err();
            let check = |len: usize, at: usize| {
                let (mut xs, mut ys) = (vec![Some(x); len], vec![Some(y); len]);
                for i in 0..len {
                    // Every other row is valid and fine, but for two.
                    match i % 4 {
                        _ if i == at || i == len - 1 => {}
                        0 => xs[i] = None,
                        2 => ys[i] = None,
                        _ => (xs[i], ys[i]) = (Some(2), Some(1)),
                    }
                }
                let (a, b) = (ints("a", &dtype, &xs), ints("b", &dtype, &ys));
                let want = error.replace("index 0", &format!("index {at}"));
                assert_eq!(err_text(arithmetic(op, &a, &b)), want, "{dtype:?} {len}");
            };
            (0..130).for_each(|at| check(130, at));
            for len in LENGTHS {
                check(len, len / 2);
                check(len, len - 1);
            }
        }
    }
}

// Long columns take the parallel path: the same values as row by row.
#[test]
fn test_long_integer_columns_match_the_reference() {
    const ROWS: i128 = 200_003;
    for dtype in INTEGERS {
        let min = limits(&dtype).0;
        // Between -11 and 11, so that no product leaves an Int8; the
        // subtrahend is never above the minuend where that is an error.
        let x = |i: i128| {
            if min < 0 {
                i * 7 % 23 - 11
            } else {
                i * 7 % 7 + 4
            }
        };
        let y = |i: i128| if min < 0 { i % 11 - 11 } else { i % 4 + 1 };
        let null = |i: i128, v| (i % 13 != 5).then_some(v);
        let xs: Vec<_> = (0..ROWS).map(|i| null(i, x(i))).collect();
        let ys: Vec<_> = (0..ROWS).map(|i| null(i / 2, y(i))).collect();
        let (a, b) = (ints("a", &dtype, &xs), ints("b", &dtype, &ys));
        for (op, symbol) in ARITHMETIC {
            let rows = xs.iter().zip(&ys);
            let want: Vec<_> = rows
                .map(|(x, y)| x.zip(*y).map(|(x, y)| computed(op, x, y, &dtype).unwrap()))
                .collect();
            let want = ints(&format!("a {symbol} b"), &dtype, &want);
            assert_eq!(arithmetic(op, &a, &b).unwrap(), want, "{dtype:?}");
        }
    }
}

#[test]
fn test_literals_take_the_type_of_every_integer_column() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let df = DataFrame::new(vec![ints("v", &dtype, &[Some(7), None, Some(3)])]).unwrap();
        let data = |e: Expr| e.evaluate(&df).unwrap().data().clone();
        let want = |values: &[Option<i128>]| ints("", &dtype, values).data().clone();
        let v = || col("v");
        assert_eq!(&data(v() + lit(1)), &want(&[Some(8), None, Some(4)]));
        assert_eq!(&data(lit(9) - v()), &want(&[Some(2), None, Some(6)]));
        assert_eq!(&data(v() * lit(2)), &want(&[Some(14), None, Some(6)]));
        assert_eq!(&data(v() % lit(4)), &want(&[Some(3), None, Some(3)]));
        assert_eq!(err_text((v() % lit(0)).evaluate(&df)), "DivisionByZero");
        // A literal the dtype does not hold is an error, as in numpy 2, and
        // a float one moves the operation to Float64.
        for outside in [min - 1, max + 1] {
            let Ok(outside) = i64::try_from(outside) else {
                continue;
            };
            let want = format!(
                "TypeMismatch(\"literal {outside} cannot be converted to {dtype} without losing \
                 information\")"
            );
            assert_eq!(err_text((v() + lit(outside)).evaluate(&df)), want);
        }
        let halves = vec![Some(3.5), None, Some(1.5)];
        assert_eq!(&data(v() * lit(0.5)), Series::from("", halves).data());
    }
}

// Results keep the narrow dtype through nested expressions, and sums of them
// widen as sums of any other column of that dtype.
#[test]
fn test_computed_integer_columns_aggregate_and_nest() {
    for dtype in INTEGERS {
        let df = DataFrame::new(vec![
            ints("k", &dtype, &[Some(1), Some(2), Some(1), Some(3)]),
            ints("v", &dtype, &[Some(60), Some(5), Some(60), None]),
        ])
        .unwrap();
        let computed = df
            .with_columns([
                (col("k") % lit(2)).alias("odd"),
                ((col("v") + col("k")) * lit(2)).alias("x"),
            ])
            .unwrap();
        let out = computed.group_by("odd").unwrap().sum("x").unwrap();
        let odd = ints("odd", &dtype, &[Some(0), Some(1)]);
        let sums = ints("x_sum", &widest(&dtype), &[Some(14), Some(244)]);
        assert_bit_identical(&out, &DataFrame::new(vec![odd, sums]).unwrap());
    }
}

// `MIN % -1` is 0 in every signed width, as in Arrow and numpy: the
// remainder fits, unlike the quotient of `MIN / -1`.
const SIGNED: [DataType; 4] = [
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
];

// Rows of `MIN % -1` among other pairs and nulls, `len` long, with the
// remainders each row has.
fn min_rem_columns(dtype: &DataType, len: usize) -> (Series, Series, Vec<Option<i128>>) {
    let (min, max) = limits(dtype);
    let pairs = [(min, -1), (7, -1), (min, 1), (min, 3), (max, -1), (-9, 4)];
    let (mut xs, mut ys, mut want) = (vec![], vec![], vec![]);
    for i in 0..len {
        let (x, y) = pairs[i % pairs.len()];
        // Every seventh row has a null on one side or on both.
        let null = i % 7 == 5;
        let (x, y) = (
            (!(null && i % 2 == 0)).then_some(x),
            (!(null && i % 3 == 0)).then_some(y),
        );
        xs.push(x);
        ys.push(y);
        want.push(
            x.zip(y)
                .map(|(x, y)| if x == min && y == -1 { 0 } else { x % y }),
        );
    }
    (ints("a", dtype, &xs), ints("b", dtype, &ys), want)
}

#[test]
fn test_series_min_rem_minus_one_is_zero() {
    for dtype in SIGNED {
        let (min, _) = limits(&dtype);
        let (a, b) = (
            ints("a", &dtype, &[Some(min)]),
            ints("b", &dtype, &[Some(-1)]),
        );
        let want = ints("a % b", &dtype, &[Some(0)]);
        assert_eq!(a.modulo(&b).unwrap(), want, "{dtype:?}");
        for len in LENGTHS {
            let (a, b, want) = min_rem_columns(&dtype, len + 3);
            let whole = ints("a % b", &dtype, &want);
            assert_eq!(a.modulo(&b).unwrap(), whole, "{dtype:?} {len}");
            // A slice that starts inside a validity word.
            let (sa, sb) = (a.slice(3, len).unwrap(), b.slice(3, len).unwrap());
            let part = ints("a_slice % b_slice", &dtype, &want[3..]);
            assert_eq!(sa.modulo(&sb).unwrap(), part, "{dtype:?} {len} sliced");
        }
    }
}

#[test]
fn test_expression_min_rem_minus_one_is_zero() {
    for dtype in SIGNED {
        for len in [1, 65, 1_025, 70_000] {
            let (a, b, want) = min_rem_columns(&dtype, len);
            let want = ints("a % b", &dtype, &want);
            let df = DataFrame::new(vec![a, b]).unwrap();
            let expr = binary(BinaryOp::Rem, col("a"), col("b"));
            assert_eq!(expr.clone().evaluate(&df).unwrap(), want, "{dtype:?} {len}");
            let lazy = df.clone().lazy().select([expr]).collect().unwrap();
            assert_eq!(lazy.column("a % b").unwrap(), &want, "lazy {dtype:?} {len}");
        }
    }
}

// The quotient of `MIN / -1` does not fit, so it stays an error.
#[test]
fn test_min_div_minus_one_is_still_an_overflow() {
    for dtype in SIGNED {
        let (min, _) = limits(&dtype);
        let (a, b) = (
            ints("a", &dtype, &[Some(min)]),
            ints("b", &dtype, &[Some(-1)]),
        );
        let want = format!("ArithmeticOverflow(\"{min} / -1 overflows {dtype:?} at index 0\")");
        assert_eq!(err_text(a.divide(&b)), want);
    }
}

// A column of `values` whose rows are null where `null` says so, keeping the
// value under the null: arbitrary, and here one that would overflow.
fn nulls_over(
    name: &str,
    dtype: &DataType,
    values: &[i128],
    null: impl Fn(usize) -> bool,
) -> Series {
    let all: Vec<_> = values.iter().copied().map(Some).collect();
    let data = ints(name, dtype, &all).data().to_data();
    let nulls =
        arrow::buffer::NullBuffer::from((0..values.len()).map(|i| !null(i)).collect::<Vec<_>>());
    let data = data.into_builder().nulls(Some(nulls)).build().unwrap();
    Series::new(name, arrow::array::make_array(data))
}

// Null rows holding values that overflow (on either side, or both) are no
// errors, and the first valid row that does overflow is the one reported,
// wherever it is in a vector, a validity word or a parallel block.
#[test]
fn test_overflowing_values_under_nulls_are_no_errors() {
    for dtype in INTEGERS {
        let (min, max) = limits(&dtype);
        let failing = [
            (BinaryOp::Add, max, 1),
            (BinaryOp::Add, max, max),
            (BinaryOp::Sub, min, 1),
            (BinaryOp::Sub, min, max),
            (BinaryOp::Mul, max, 2),
            (BinaryOp::Mul, max, max),
        ];
        for (op, x, y) in failing {
            let error = computed(op, x, y, &dtype).unwrap_err();
            let check = |len: usize, at: usize| {
                let (mut xs, mut ys) = (vec![x; len], vec![y; len]);
                for i in 0..len {
                    // A valid row that is fine, but for `at` and the last.
                    if i != at && i != len - 1 && i % 3 != 0 && i % 5 != 0 {
                        (xs[i], ys[i]) = (2, 1);
                    }
                }
                // Left nulls every third row, right ones every fifth, and
                // the failing rows are valid on both sides.
                let keep = |i: usize| i == at || i == len - 1;
                let a = nulls_over("a", &dtype, &xs, |i| !keep(i) && i % 3 == 0);
                let b = nulls_over("b", &dtype, &ys, |i| !keep(i) && i % 5 == 0);
                let want = error.replace("index 0", &format!("index {at}"));
                assert_eq!(
                    err_text(arithmetic(op, &a, &b)),
                    want,
                    "{dtype:?} {len} {at}"
                );
                // Without the valid failing rows, the same values are fine.
                if len > 2 && at == 1 {
                    let (mut xs, mut ys) = (xs.clone(), ys.clone());
                    (xs[at], ys[at]) = (2, 1);
                    (xs[len - 1], ys[len - 1]) = (2, 1);
                    let a = nulls_over("a", &dtype, &xs, |i| i % 3 == 0 && i != len - 1);
                    let b = nulls_over("b", &dtype, &ys, |i| i % 5 == 0 && i != len - 1);
                    assert!(arithmetic(op, &a, &b).is_ok(), "{dtype:?} {len}");
                }
            };
            // Row 0 null over an overflow, row 1 valid and failing.
            check(2, 1);
            (1..130).for_each(|at| check(130, at));
            for len in LENGTHS.into_iter().filter(|&len| len > 1) {
                check(len, len / 2);
                check(len, len - 2);
            }
            check(200_000, 123_457);
        }
    }
}
