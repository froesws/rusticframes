//! Group-bys in parts, for the streaming executor, and the aggregate
//! states that the eager group-by's `agg` also runs on.
//!
//! A frame cut into consecutive parts is aggregated one part at a time
//! ([`partial`]), and the partials, merged in the parts' order
//! ([`merge`]), give what [`agg`](super::GroupedDataFrame::agg) gives over
//! the whole frame: the same groups in the same order, with the same keys
//! (each group's first row, null for a missing key), names and dtypes.
//!
//! Counts, integer sums, `min` and `max` are exact, so they are the same as
//! over the whole frame. Float sums and means are not: each part sums its
//! rows in order, then the partial sums are added in part order, so they
//! are rounded differently, which can change more than the last digits
//! when values cancel or overflow, and depend on where the parts begin. A
//! `mean` of `Int64` values above 2^53 is accumulated in `f64` per part, so
//! it can differ too. Each part's state of a
//! float aggregate is accumulated in `f64` (a `Float32` sum is rounded only
//! at the end), and NaN, skipped or not, is handled as over the whole
//! frame.
//!
//! A part's integer sum that leaves `i64` (or `u64`) fails, although the
//! sum of the whole group might fit: callers then aggregate the whole
//! frame, which gives the right result or error.

use super::{
    AggExpr, AggKind, DataFrame, GroupByOptions, GroupedDataFrame, RusticFramesError, Series,
    group_arg_extremes, group_sum_counts, group_sums, group_sums_exact,
};
use crate::dtype::{unsupported, with_primitive_type};
use arrow::array::{
    Array, ArrayRef, AsArray, Float64Array, Int64Array, PrimitiveArray, UInt64Array,
};
use arrow::datatypes::{DataType, Float32Type, Float64Type, Int64Type, UInt64Type};
use std::sync::Arc;

/// One part's group-by: the key columns of its groups, as `agg` gives
/// them, and the state of each aggregate per group.
#[derive(Debug, Clone)]
pub(crate) struct Partial {
    // The rows of the part.
    rows: usize,
    keys: Vec<Series>,
    states: Vec<State>,
}

// What a part keeps of one aggregate, per group.
#[derive(Debug, Clone)]
pub(super) enum State {
    // `count`, or the exact sum of an integer column: `Int64` or `UInt64`.
    Exact(ArrayRef),
    // The `f64` sum of a float column, `Float32` when `narrow`.
    FloatSum { sums: ArrayRef, narrow: bool },
    // The `f64` sum and the `Int64` count of the values `mean` divides.
    Mean { sums: ArrayRef, counts: ArrayRef },
    // `min` or `max`, as a column of the aggregated column's dtype.
    Extreme(Series),
}

/// The partial aggregate of `df` (a part) grouped by `keys` with
/// `options`, aggregated by `aggs`, for [`merge`]. Fails as the group-by
/// and `agg` fail, and when an integer sum leaves `i64` (or `u64`).
///
/// Integer keys are numbered with a direct table, without hashing, when
/// their range is small next to the part's rows or to `room` (the rows it
/// was cut from, say, before a filter); see `keys::dense_ids`.
pub(crate) fn partial(
    df: &DataFrame,
    keys: &[&str],
    options: GroupByOptions,
    aggs: &[AggExpr],
    room: usize,
) -> Result<Partial, RusticFramesError> {
    df.grouped(keys, options, room)?.partial(aggs)
}

impl GroupedDataFrame {
    // `partial` of this group-by.
    fn partial(&self, aggs: &[AggExpr]) -> Result<Partial, RusticFramesError> {
        let states = aggs
            .iter()
            .map(|agg| self.state(agg))
            .collect::<Result<_, _>>()?;
        Ok(Partial {
            rows: self.dataframe.shape().0,
            keys: self.key_series()?,
            states,
        })
    }

    // One aggregate's state per group.
    pub(super) fn state(&self, agg: &AggExpr) -> Result<State, RusticFramesError> {
        let column = || {
            self.dataframe
                .column(agg.column.as_deref().unwrap_or_default())
        };
        Ok(match agg.kind {
            AggKind::Count => {
                let counts: Vec<i64> = self.groups.counts.iter().map(|&c| c as i64).collect();
                State::Exact(Arc::new(Int64Array::from(counts)))
            }
            AggKind::Sum => {
                let col = column()?;
                let dtype = col.dtype();
                let float = |sums: Vec<f64>, narrow| State::FloatSum {
                    sums: Arc::new(Float64Array::from(sums)),
                    narrow,
                };
                let skipna = agg.options.skipna;
                match dtype {
                    DataType::Float32 => float(
                        group_sums(&self.groups, col.primitive::<Float32Type>()?, skipna),
                        true,
                    ),
                    DataType::Float64 => float(
                        group_sums(&self.groups, col.primitive::<Float64Type>()?, skipna),
                        false,
                    ),
                    _ => with_primitive_type!(
                        dtype,
                        signed,
                        |T| State::Exact(self.exact_sums::<T, Int64Type>(col, "i64")?),
                        with_primitive_type!(
                            dtype,
                            unsigned,
                            |T| State::Exact(self.exact_sums::<T, UInt64Type>(col, "u64")?),
                            return Err(unsupported("sum()", dtype))
                        )
                    ),
                }
            }
            AggKind::Mean => {
                let col = column()?;
                let (sums, counts) = with_primitive_type!(
                    col.dtype(),
                    number,
                    |T| group_sum_counts(&self.groups, col.primitive::<T>()?, agg.options.skipna),
                    return Err(unsupported("mean()", col.dtype()))
                );
                let counts: Vec<i64> = counts.into_iter().map(|c| c as i64).collect();
                State::Mean {
                    sums: Arc::new(Float64Array::from(sums)),
                    counts: Arc::new(Int64Array::from(counts)),
                }
            }
            AggKind::Min | AggKind::Max => {
                let name = agg.column.as_deref().unwrap_or_default();
                State::Extreme(self.agg_extreme(name, agg.kind == AggKind::Max, "")?)
            }
        })
    }
}

/// The group-by by `keys` with `options`, aggregated by `aggs`, of a frame
/// cut into the parts whose partials are `parts`, in order: what
/// [`GroupedDataFrame::agg`] gives over the whole frame, but for the last
/// digits of float sums and means (see the [module documentation](self)).
/// An error means that the parts cannot be merged (an integer sum leaves
/// its type, or the partials do not match): aggregate the whole frame for
/// its result or error.
pub(crate) fn merge(
    parts: &[Partial],
    keys: &[&str],
    options: GroupByOptions,
    aggs: &[AggExpr],
) -> Result<DataFrame, RusticFramesError> {
    let first = parts.first().ok_or_else(mismatch)?;
    if parts
        .iter()
        .any(|p| p.keys.len() != keys.len() || p.states.len() != aggs.len())
    {
        return Err(mismatch());
    }
    let key_columns = (0..keys.len())
        .map(|j| {
            let data = concat(parts.iter().map(|p| p.keys[j].data()))?;
            Ok(first.keys[j].with_data(data))
        })
        .collect::<Result<Vec<Series>, RusticFramesError>>()?;
    // Integer keys are numbered with a direct table whenever the whole
    // frame's would be (see `keys::dense_ids`), not only when the partials'
    // keys are dense enough on their own.
    let rows = parts.iter().map(|p| p.rows).sum();
    let grouped = DataFrame::new(key_columns)?.grouped(keys, options, rows)?;
    let names = grouped.agg_names(aggs)?;
    let columns = aggs
        .iter()
        .zip(&names)
        .enumerate()
        .map(|(j, (agg, name))| {
            let states: Vec<&State> = parts.iter().map(|p| &p.states[j]).collect();
            State::concat(&states)?.finish(&grouped, agg, name)
        })
        .collect::<Result<Vec<_>, _>>()?;
    grouped.with_keys(columns)
}

impl State {
    // The states of consecutive parts, one after the other.
    fn concat(states: &[&State]) -> Result<State, RusticFramesError> {
        // The arrays `pick` takes from each state, concatenated.
        let field = |pick: fn(&State) -> Option<&ArrayRef>| {
            let arrays: Vec<&ArrayRef> = states
                .iter()
                .map(|s| pick(s).ok_or_else(mismatch))
                .collect::<Result<_, _>>()?;
            concat(arrays.into_iter())
        };
        Ok(match states.first().ok_or_else(mismatch)? {
            State::Exact(_) => State::Exact(field(|s| match s {
                State::Exact(a) => Some(a),
                _ => None,
            })?),
            State::FloatSum { narrow, .. } => State::FloatSum {
                sums: field(|s| match s {
                    State::FloatSum { sums, .. } => Some(sums),
                    _ => None,
                })?,
                narrow: *narrow,
            },
            State::Mean { .. } => State::Mean {
                sums: field(|s| match s {
                    State::Mean { sums, .. } => Some(sums),
                    _ => None,
                })?,
                counts: field(|s| match s {
                    State::Mean { counts, .. } => Some(counts),
                    _ => None,
                })?,
            },
            State::Extreme(first) => State::Extreme(first.with_data(field(|s| match s {
                State::Extreme(series) => Some(series.data()),
                _ => None,
            })?)),
        })
    }

    // The aggregate `agg`, named `name`, per group of `grouped`, from this
    // state of its rows.
    fn finish(
        self,
        grouped: &GroupedDataFrame,
        agg: &AggExpr,
        name: &str,
    ) -> Result<Series, RusticFramesError> {
        let groups = &grouped.groups;
        let overflow = || {
            RusticFramesError::ArithmeticOverflow(format!(
                "a merged {} does not fit in its type",
                agg.kind.name()
            ))
        };
        let float_sums = |sums: &ArrayRef| -> ArrayRef {
            Arc::new(Float64Array::from(group_sums(groups, f64s(sums), false)))
        };
        let counts = |counts: &ArrayRef| -> Result<ArrayRef, RusticFramesError> {
            let sums = group_sums_exact::<Int64Type, i64>(groups, i64s(counts));
            Ok(Arc::new(Int64Array::from(sums.ok_or_else(overflow)?)))
        };
        // The state of the group-by's rows taken as one part.
        let whole = match self {
            State::Exact(totals) => State::Exact(match totals.data_type() {
                DataType::Int64 => counts(&totals)?,
                DataType::UInt64 => {
                    let totals = totals.as_any().downcast_ref().ok_or_else(mismatch)?;
                    let sums = group_sums_exact::<UInt64Type, u64>(groups, totals);
                    Arc::new(UInt64Array::from(sums.ok_or_else(overflow)?))
                }
                _ => return Err(mismatch()),
            }),
            State::FloatSum { sums, narrow } => State::FloatSum {
                sums: float_sums(&sums),
                narrow,
            },
            State::Mean { sums, counts: n } => {
                let n = counts(&n)?;
                State::Mean {
                    sums: float_sums(&sums),
                    counts: n,
                }
            }
            State::Extreme(column) => {
                let is_max = agg.kind == AggKind::Max;
                let winners = with_primitive_type!(
                    column.dtype(),
                    number | temporal,
                    |T| group_arg_extremes(groups, column.primitive::<T>()?, is_max),
                    return Err(mismatch())
                );
                let idx = crate::utils::opt_indices_to_u32(&winners)?;
                let values = crate::utils::take_rows(column.data().as_ref(), &idx)?;
                State::Extreme(column.with_data(values))
            }
        };
        Ok(whole.column(name))
    }

    // The aggregate's column, named `name`, from the state of one part,
    // whose groups are the column's rows: float sums are rounded to the
    // column's type and means divided here only, so a whole frame and a
    // merge of parts finish alike.
    pub(super) fn column(self, name: &str) -> Series {
        match self {
            State::Exact(totals) => Series::new(name, totals),
            State::FloatSum { sums, narrow } => {
                if narrow {
                    // Accumulated in f64, rounded to f32 once per group.
                    let sums: Vec<f32> = f64s(&sums).values().iter().map(|&v| v as f32).collect();
                    Series::from(name, sums)
                } else {
                    Series::new(name, sums)
                }
            }
            State::Mean { sums, counts } => {
                let means: Vec<f64> = f64s(&sums)
                    .values()
                    .iter()
                    .zip(i64s(&counts).values())
                    .map(|(&s, &c)| if c > 0 { s / c as f64 } else { f64::NAN })
                    .collect();
                Series::from(name, means)
            }
            State::Extreme(column) => column.derived(name, column.data().clone()),
        }
    }
}

// The error of partials that do not belong together.
fn mismatch() -> RusticFramesError {
    RusticFramesError::OperationNotSupported("partial aggregates that do not match".to_string())
}

// The arrays one after the other.
fn concat<'a>(arrays: impl Iterator<Item = &'a ArrayRef>) -> Result<ArrayRef, RusticFramesError> {
    let refs: Vec<&dyn Array> = arrays.map(AsRef::as_ref).collect();
    Ok(arrow::compute::concat(&refs)?)
}

// A `Float64` state's values.
fn f64s(a: &ArrayRef) -> &PrimitiveArray<Float64Type> {
    a.as_primitive()
}

// An `Int64` state's values.
fn i64s(a: &ArrayRef) -> &PrimitiveArray<Int64Type> {
    a.as_primitive()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_bit_identical, assert_close, relative_difference};
    use crate::{AggOptions, Series};
    use arrow::datatypes::Float64Type;
    use std::ops::Range;
    use std::sync::Arc;

    // Rows `range` of `df`.
    fn rows(df: &DataFrame, range: Range<usize>) -> DataFrame {
        let columns = df
            .columns()
            .iter()
            .map(|s| s.with_data(s.data().slice(range.start, range.len())))
            .collect();
        DataFrame::new(columns).unwrap()
    }

    // `df` cut before each row of `cuts` (in order, repeats making empty
    // parts), each part aggregated with a table for `room` rows, merged.
    fn in_parts(
        df: &DataFrame,
        cuts: &[usize],
        keys: &[&str],
        options: GroupByOptions,
        aggs: &[AggExpr],
        room: usize,
    ) -> Result<DataFrame, RusticFramesError> {
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(df.shape().0);
        let parts = bounds
            .windows(2)
            .map(|w| partial(&rows(df, w[0]..w[1]), keys, options, aggs, room))
            .collect::<Result<Vec<_>, _>>()?;
        merge(&parts, keys, options, aggs)
    }

    // Ways to cut `n` rows: whole, one row a part, two and three rows a
    // part, and uneven parts with empty ones.
    fn cuts(n: usize) -> Vec<Vec<usize>> {
        vec![
            vec![],
            (1..n).collect(),
            (2..n).step_by(2).collect(),
            (3..n).step_by(3).collect(),
            vec![0, 1, 1, 5.min(n), n],
        ]
    }

    // Twelve rows of keys of every kind (missing ones, NaN with both signs,
    // -0.0 and 0.0, dates with a format) and values whose sums are exact
    // in any order (small multiples of powers of two), with nulls, NaN,
    // -0.0 and integers at their limits.
    fn mixed() -> DataFrame {
        let nan = f64::NAN;
        let dates = arrow::array::Date32Array::from(vec![
            Some(9000),
            None,
            Some(9100),
            Some(9000),
            Some(8000),
            Some(9500),
            None,
            Some(9100),
            Some(9000),
            Some(8000),
            Some(9500),
            Some(9100),
        ]);
        DataFrame::new(vec![
            Series::from(
                "ki",
                vec![
                    Some(3i32),
                    None,
                    Some(-1),
                    Some(3),
                    Some(0),
                    Some(7),
                    None,
                    Some(3),
                    Some(-1),
                    Some(0),
                    Some(7),
                    Some(3),
                ],
            ),
            Series::from(
                "kf",
                vec![
                    Some(0.5),
                    Some(-nan),
                    Some(-0.0),
                    None,
                    Some(0.0),
                    Some(nan),
                    Some(0.5),
                    None,
                    Some(-0.0),
                    Some(nan),
                    Some(2.0),
                    Some(-nan),
                ],
            ),
            Series::from(
                "ks",
                vec![
                    Some("b"),
                    Some("a"),
                    None,
                    Some("b"),
                    Some(""),
                    Some("a"),
                    None,
                    Some("b"),
                    Some("a"),
                    Some(""),
                    Some("b"),
                    Some("a"),
                ],
            ),
            Series::new("kd", Arc::new(dates)).with_date_format("DD/MM/YYYY"),
            Series::from(
                "vi",
                vec![
                    Some(1i32),
                    None,
                    Some(i32::MAX),
                    Some(-4),
                    Some(i32::MIN),
                    Some(2),
                    Some(3),
                    None,
                    Some(5),
                    Some(-1),
                    Some(0),
                    Some(7),
                ],
            ),
            Series::from("vu", vec![1u64, 2, 0, u64::MAX / 4, 3, 5, 8, 0, 1, 2, 4, 6]),
            Series::from(
                "vf",
                vec![
                    Some(0.25),
                    None,
                    Some(nan),
                    Some(-0.0),
                    Some(0.0),
                    Some(1.5),
                    Some(-2.5),
                    Some(0.25),
                    Some(-0.0),
                    Some(nan),
                    Some(3.0),
                    Some(0.0),
                ],
            ),
            Series::from(
                "vs",
                vec![
                    Some(1.5f32),
                    Some(f32::NAN),
                    None,
                    Some(-0.0),
                    Some(0.0),
                    Some(2.5),
                    Some(-1.0),
                    Some(1.5),
                    Some(0.5),
                    None,
                    Some(-0.0),
                    Some(4.0),
                ],
            ),
        ])
        .unwrap()
    }

    // Every aggregate of `mixed`'s values.
    fn every_agg() -> Vec<AggExpr> {
        let keep_nan = AggOptions::new().skipna(false);
        vec![
            AggExpr::count(),
            AggExpr::sum("vi"),
            AggExpr::sum("vu"),
            AggExpr::sum("vf"),
            AggExpr::sum_with("vf", keep_nan).alias("vf_nan"),
            AggExpr::sum("vs"),
            AggExpr::sum_with("vs", keep_nan).alias("vs_nan"),
            AggExpr::mean("vi"),
            AggExpr::mean("vu"),
            AggExpr::mean("vf"),
            AggExpr::mean_with("vs", keep_nan),
            AggExpr::min("vf"),
            AggExpr::max("vf"),
            AggExpr::min("vs"),
            AggExpr::max("vi"),
            AggExpr::min("kd").alias("first"),
            AggExpr::max("vu"),
        ]
    }

    // Every option, on keys of each kind alone and together.
    fn group_bys() -> Vec<(Vec<&'static str>, GroupByOptions)> {
        let keys: [&[&str]; 7] = [
            &["ki"],
            &["kf"],
            &["ks"],
            &["kd"],
            &["ks", "ki"],
            &["kf", "ks"],
            &["kd", "kf", "ki"],
        ];
        let mut out = Vec::new();
        for k in keys {
            for dropna in [false, true] {
                for nan_is_null in [true, false] {
                    let options = GroupByOptions::new()
                        .dropna(dropna)
                        .nan_is_null(nan_is_null);
                    out.push((k.to_vec(), options));
                }
            }
        }
        out
    }

    #[test]
    fn test_parts_merge_to_the_whole_group_by() {
        // Exact sums: the same frame bit for bit, however the rows are
        // cut, with or without a table for the integer keys.
        let df = mixed();
        let aggs = every_agg();
        for (keys, options) in group_bys() {
            let whole = df
                .group_by_with(&keys, options)
                .unwrap()
                .agg(&aggs)
                .unwrap();
            for cut in cuts(df.shape().0) {
                for room in [0, 1 << 20] {
                    let merged = in_parts(&df, &cut, &keys, options, &aggs, room).unwrap();
                    let same = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        assert_bit_identical(&merged, &whole)
                    }));
                    assert!(same.is_ok(), "{keys:?} {options:?} cut at {cut:?}");
                }
            }
        }
    }

    #[test]
    fn test_parts_change_only_the_last_digits_of_float_sums() {
        // Tenths do not add exactly: each part's sum rounds on its own.
        let n = 1_000;
        let df = DataFrame::new(vec![
            Series::from("k", (0..n).map(|i| i % 7).collect::<Vec<i64>>()),
            Series::from("x", (0..n).map(|i| i as f64 / 10.0).collect::<Vec<_>>()),
            Series::from("y", (0..n).map(|i| i as f32 / 10.0).collect::<Vec<_>>()),
        ])
        .unwrap();
        let aggs = [
            AggExpr::sum("x"),
            AggExpr::mean("x"),
            AggExpr::sum("y"),
            AggExpr::mean("y"),
        ];
        let whole = df.group_by("k").unwrap().agg(&aggs).unwrap();
        let cut: Vec<usize> = (64..n as usize).step_by(64).collect();
        let merged = in_parts(&df, &cut, &["k"], GroupByOptions::new(), &aggs, 0).unwrap();
        assert_close(&merged, &whole);
        // The same parts merge to the same bits every time.
        let again = in_parts(&df, &cut, &["k"], GroupByOptions::new(), &aggs, 0).unwrap();
        assert_bit_identical(&again, &merged);
        let mut worst = 0.0f64;
        for name in ["x_sum", "x_mean"] {
            let (a, b) = (merged.column(name).unwrap(), whole.column(name).unwrap());
            let (a, b) = (
                a.primitive::<Float64Type>().unwrap(),
                b.primitive::<Float64Type>().unwrap(),
            );
            for (x, y) in a.values().iter().zip(b.values()) {
                worst = worst.max(relative_difference(*x, *y));
            }
        }
        assert!(worst < 1e-14, "{worst}");
    }

    #[test]
    fn test_parts_fail_when_an_integer_sum_leaves_its_type() {
        let max = i64::MAX;
        let df = DataFrame::new(vec![
            Series::from("k", vec![1i32; 4]),
            Series::from("v", vec![max, max, -max, -max]),
            Series::from("u", vec![u64::MAX, 0, 1, 0]),
        ])
        .unwrap();
        let options = GroupByOptions::new();
        let sum = |c: &str| [AggExpr::sum(c)];
        // A part's sum leaves i64, the group's does not.
        assert!(df.group_by("k").unwrap().agg(&sum("v")).is_ok());
        let err = in_parts(&df, &[2], &["k"], options, &sum("v"), 0).unwrap_err();
        assert!(
            matches!(err, RusticFramesError::ArithmeticOverflow(_)),
            "{err:?}"
        );
        // With one row a part, the merge adds them exactly.
        let merged = in_parts(&df, &[1, 2, 3], &["k"], options, &sum("v"), 0).unwrap();
        assert_bit_identical(&merged, &df.group_by("k").unwrap().agg(&sum("v")).unwrap());
        // The group's sum leaves u64: the merge fails.
        assert!(df.group_by("k").unwrap().agg(&sum("u")).is_err());
        let err = in_parts(&df, &[1, 2, 3], &["k"], options, &sum("u"), 0).unwrap_err();
        assert!(
            matches!(err, RusticFramesError::ArithmeticOverflow(_)),
            "{err:?}"
        );
    }

    #[test]
    fn test_parts_fail_as_the_group_by_fails() {
        let df = mixed();
        let options = GroupByOptions::new();
        let fails = |keys: &[&str], aggs: &[AggExpr]| {
            let eager = df.group_by_with(keys, options).and_then(|g| g.agg(aggs));
            let part = partial(&df, keys, options, aggs, 0).map(|_| ());
            assert_eq!(format!("{:?}", part), format!("{:?}", eager.map(|_| ())));
        };
        fails(&["nope"], &[AggExpr::count()]);
        fails(&["ks"], &[AggExpr::sum("nope")]);
        fails(&["ks"], &[AggExpr::sum("kd")]);
        fails(&["ks"], &[AggExpr::mean("ks")]);
        fails(&[], &[AggExpr::count()]);
        // No parts at all.
        assert!(merge(&[], &["ks"], options, &[AggExpr::count()]).is_err());
    }
}
