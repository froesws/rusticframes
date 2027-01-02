//! [`AggExpr`]: one named aggregate of a group-by.

use crate::{AggOptions, CountMode};
use std::fmt;
use std::sync::Arc;

// What an `AggExpr` computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AggKind {
    Count(CountMode),
    Size,
    Sum,
    Mean,
    Min,
    Max,
}

impl AggKind {
    pub(super) fn name(self) -> &'static str {
        match self {
            AggKind::Count(_) => "count",
            AggKind::Size => "size",
            AggKind::Sum => "sum",
            AggKind::Mean => "mean",
            AggKind::Min => "min",
            AggKind::Max => "max",
        }
    }
}

/// One aggregate of a group-by, for [`GroupedDataFrame::agg`].
///
/// Each constructor matches the [`GroupedDataFrame`] method of the same
/// name: the column `agg` computes for it is the one that method returns
/// after the keys, bit for bit, with the same default name (`v_sum`,
/// `v_count`, `size`, with `_agg` appended when it equals a key name).
/// [`AggExpr::alias`] names it instead, like pandas named aggregation.
///
/// It prints as `size()`, `sum(v)`, `sum(v, skipna=false)`,
/// `min(v, all_missing_null=true)` (options only when they differ from the
/// default), `count(v, mode=null)` and
/// `mean(q) AS avg_qty`.
///
/// # Examples
///
/// ```
/// use rusticframes::{AggExpr, AggOptions, CountMode};
///
/// assert_eq!(AggExpr::sum("v").to_string(), "sum(v)");
/// let arrow = AggExpr::sum_with("v", AggOptions::new().skipna(false));
/// assert_eq!(arrow.to_string(), "sum(v, skipna=false)");
/// assert_eq!(AggExpr::mean("q").alias("avg_qty").to_string(), "mean(q) AS avg_qty");
/// assert_eq!(AggExpr::size().alias("n").to_string(), "size() AS n");
/// assert_eq!(AggExpr::count("v").to_string(), "count(v)");
/// assert_eq!(AggExpr::count_with("v", CountMode::Null).to_string(), "count(v, mode=null)");
/// ```
///
/// It is `Eq` and `Hash`, like the options structs, so aggregates can be
/// deduplicated or used as map keys:
///
/// ```
/// use rusticframes::AggExpr;
/// use std::collections::HashSet;
///
/// let aggs = [AggExpr::sum("v"), AggExpr::size(), AggExpr::sum("v")];
/// let distinct: HashSet<&AggExpr> = aggs.iter().collect();
/// assert_eq!(distinct.len(), 2);
/// assert_ne!(AggExpr::sum("v"), AggExpr::sum("v").alias("total"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AggExpr {
    pub(super) kind: AggKind,
    pub(super) column: Option<Arc<str>>,
    pub(super) options: AggOptions,
    pub(super) alias: Option<Arc<str>>,
}

impl AggExpr {
    fn new(kind: AggKind, column: Option<&str>, options: AggOptions) -> AggExpr {
        AggExpr {
            kind,
            column: column.map(Arc::from),
            options,
            alias: None,
        }
    }

    /// The non-missing values of `column` per group, as
    /// [`GroupedDataFrame::count`]: an `Int64` column named `column_count`.
    pub fn count(column: &str) -> AggExpr {
        AggExpr::count_with(column, CountMode::Valid)
    }

    /// The values of `column` per group that `mode` counts, as
    /// [`GroupedDataFrame::count_with`].
    pub fn count_with(column: &str, mode: CountMode) -> AggExpr {
        AggExpr::count_with_options(column, mode, AggOptions::new())
    }

    /// The values of `column` per group that `mode` counts, with
    /// [`AggOptions`], as [`GroupedDataFrame::count_with_options`].
    pub fn count_with_options(column: &str, mode: CountMode, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Count(mode), Some(column), options)
    }

    /// Rows per group, as [`GroupedDataFrame::size`]: an `Int64` column
    /// named `size`, like pandas' `groupby(...).size()`.
    pub fn size() -> AggExpr {
        AggExpr::new(AggKind::Size, None, AggOptions::new())
    }

    /// The sum of `column` per group, as [`GroupedDataFrame::sum`].
    pub fn sum(column: &str) -> AggExpr {
        AggExpr::sum_with(column, AggOptions::new())
    }

    /// The sum of `column` per group, as [`GroupedDataFrame::sum_with`].
    pub fn sum_with(column: &str, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Sum, Some(column), options)
    }

    /// The mean of `column` per group, as [`GroupedDataFrame::mean`].
    pub fn mean(column: &str) -> AggExpr {
        AggExpr::mean_with(column, AggOptions::new())
    }

    /// The mean of `column` per group, as [`GroupedDataFrame::mean_with`].
    pub fn mean_with(column: &str, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Mean, Some(column), options)
    }

    /// The minimum of `column` per group, as [`GroupedDataFrame::min`]: NaN
    /// for a group of a float column without a value.
    pub fn min(column: &str) -> AggExpr {
        AggExpr::min_with(column, AggOptions::new())
    }

    /// The maximum of `column` per group, as [`GroupedDataFrame::max`]: NaN
    /// for a group of a float column without a value.
    pub fn max(column: &str) -> AggExpr {
        AggExpr::max_with(column, AggOptions::new())
    }

    /// The minimum of `column` per group with [`AggOptions`], as
    /// [`GroupedDataFrame::min_with`].
    pub fn min_with(column: &str, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Min, Some(column), options)
    }

    /// The maximum of `column` per group with [`AggOptions`], as
    /// [`GroupedDataFrame::max_with`].
    pub fn max_with(column: &str, options: AggOptions) -> AggExpr {
        AggExpr::new(AggKind::Max, Some(column), options)
    }

    /// Names the result column `name` instead of the default name.
    #[must_use]
    pub fn alias(mut self, name: &str) -> AggExpr {
        self.alias = Some(Arc::from(name));
        self
    }

    /// The aggregated column (`None` for `size`).
    pub(crate) fn column(&self) -> Option<&Arc<str>> {
        self.column.as_ref()
    }

    /// What the aggregate computes.
    pub(crate) fn kind(&self) -> AggKind {
        self.kind
    }

    // The default name, before the `_agg` suffix for a clash with a key.
    pub(super) fn base_name(&self) -> String {
        match &self.column {
            Some(column) => format!("{column}_{}", self.kind.name()),
            None => self.kind.name().to_string(),
        }
    }
}

impl fmt::Display for AggExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.kind.name())?;
        if let Some(column) = &self.column {
            f.write_str(column)?;
        }
        if self.options.skipna != AggOptions::new().skipna {
            write!(f, ", skipna={}", self.options.skipna)?;
        }
        if self.options.all_missing_null != AggOptions::new().all_missing_null {
            write!(f, ", all_missing_null={}", self.options.all_missing_null)?;
        }
        match self.kind {
            AggKind::Count(CountMode::Null) => f.write_str(", mode=null")?,
            AggKind::Count(CountMode::All) => f.write_str(", mode=all")?,
            _ => {}
        }
        f.write_str(")")?;
        if let Some(alias) = &self.alias {
            write!(f, " AS {alias}")?;
        }
        Ok(())
    }
}
