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
    AggExpr, AggKind, CountMode, DataFrame, GroupByOptions, GroupedDataFrame, RusticFramesError,
    Series, group_sum_counts, group_sums, group_sums_exact, group_winners,
};
use crate::dtype::{unsupported, with_primitive_type};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, PrimitiveArray, UInt64Array,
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

impl Partial {
    /// This partial with each key column, given its position and itself,
    /// replaced by what `f` gives, a column of as many groups.
    pub(crate) fn map_keys(
        mut self,
        f: impl Fn(usize, Series) -> Result<Series, RusticFramesError>,
    ) -> Result<Partial, RusticFramesError> {
        self.keys = (self.keys.into_iter().enumerate())
            .map(|(j, key)| f(j, key))
            .collect::<Result<_, _>>()?;
        Ok(self)
    }
}

// What a part keeps of one aggregate, per group.
#[derive(Debug, Clone)]
pub(super) enum State {
    // `count`, `size`, or the exact sum of an integer column: `Int64` or
    // `UInt64`.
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
            AggKind::Count(mode) => {
                let col = column()?;
                let valid = || {
                    let valid = crate::utils::not_missing(col.data().as_ref(), agg.options.skipna);
                    self.groups.valid_counts(valid.as_ref())
                };
                let counts = match mode {
                    CountMode::Valid => valid(),
                    CountMode::Null => (self.groups.counts.iter().zip(valid()))
                        .map(|(&rows, valid)| rows - valid)
                        .collect(),
                    CountMode::All => self.groups.counts.clone(),
                };
                let counts: Vec<i64> = counts.into_iter().map(|c| c as i64).collect();
                State::Exact(Arc::new(Int64Array::from(counts)))
            }
            AggKind::Size => {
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
                    // The number of true values per group, nulls skipped.
                    DataType::Boolean => {
                        let arr = col.downcast::<BooleanArray>()?;
                        let mut totals = vec![0i64; self.groups.len()];
                        self.groups.for_each_valid(arr, |g, row| {
                            totals[g] += i64::from(arr.value(row));
                        });
                        State::Exact(Arc::new(Int64Array::from(totals)))
                    }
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
/// its result or error. With `rayon`, when several aggregates fail in the
/// finish, which of their errors is returned is unspecified.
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
    let partials = DataFrame::new(key_columns)?;
    #[cfg(feature = "rayon")]
    let partial_rows = partials.shape().0;
    let grouped = partials.grouped(keys, options, rows)?;
    let names = grouped.agg_names(aggs)?;
    // Each aggregate is finished on its own, so they can run on several
    // threads: every one sums its groups in the parts' order whatever the
    // schedule, and the columns keep the aggregates' order. The work of
    // each scales with the partial groups, not with the input rows.
    let finish = |(j, (agg, name)): (usize, (&AggExpr, &String))| {
        let states: Vec<&State> = parts.iter().map(|p| &p.states[j]).collect();
        State::concat(&states)?.finish(&grouped, agg, name)
    };
    let jobs: Vec<_> = aggs.iter().zip(&names).enumerate().collect();
    #[cfg(feature = "rayon")]
    let columns = if jobs.len() > 1 && partial_rows >= crate::utils::PAR_MIN_LEN {
        use rayon::prelude::*;
        jobs.into_par_iter()
            .map(finish)
            .collect::<Result<Vec<_>, _>>()
    } else {
        jobs.into_iter().map(finish).collect::<Result<Vec<_>, _>>()
    }?;
    #[cfg(not(feature = "rayon"))]
    let columns = jobs
        .into_iter()
        .map(finish)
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
                let winners = group_winners(groups, &column, is_max)?;
                let idx = crate::utils::opt_indices_to_u32(&winners)?;
                let values = crate::utils::take_rows(column.data().as_ref(), &idx)?;
                State::Extreme(column.with_data(values))
            }
        };
        Ok(super::with_nan_for_all_missing(whole.column(name), agg))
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
mod tests;
