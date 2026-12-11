//! The streaming executor: a chain of filters, `select`s and
//! `with_columns` over one source runs as a pipeline over morsels.
//! Not implemented yet (M4).

/// Rows per morsel (measured on TPC-H q1 and q6 at SF1: faster than
/// 262,144 rows or whole row groups of 1,048,576).
pub(super) const MORSEL_ROWS: usize = 65_536;

/// Consecutive Parquet row groups are decoded together until they hold at
/// least this many rows (one row group as pandas and `tpchgen` write
/// them), so that small row groups do not make tiny decoding tasks.
const CHUNK_ROWS: usize = 1_048_576;

/// How a pipeline cuts its input: [`Morsels::DEFAULT`] outside tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct Morsels {
    /// Rows per morsel.
    pub(super) rows: usize,
    /// Minimum rows of a chunk of Parquet row groups decoded together.
    pub(super) chunk_rows: usize,
}

impl Morsels {
    /// The sizes `collect` uses.
    pub(super) const DEFAULT: Morsels = Morsels {
        rows: MORSEL_ROWS,
        chunk_rows: CHUNK_ROWS,
    };
}

/// Morsels started so far by every pipeline in the process, for the tests
/// to check that a plan was streamed.
#[cfg(test)]
pub(super) fn morsels_run() -> usize {
    todo!("M4: streaming executor")
}
