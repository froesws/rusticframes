//! The ordered Collect sink of the streaming executor.
//!
//! The results of a pipeline's morsels are appended, in morsel order, to
//! columns that grow, and each result is freed as soon as it is copied.
//! Concatenating all the results at the end would also copy every value
//! once, but it keeps all of them alive until then; freed together at the
//! end, the allocator's arenas keep most of their memory, and the process
//! peaks at about twice the result. Appending as the morsels finish lets
//! the next morsels reuse that memory.
//!
//! The input's row count is only a hint (a join can give more rows than
//! its input, one-to-many or with an outer join's unmatched right rows,
//! and a filter fewer; buffers just grow), so each fixed-width,
//! boolean, validity and offsets buffer starts with room for that many
//! rows, up to [`FIRST_BYTES`]: only the pages written are ever resident,
//! and while the rows fit it no buffer is copied to grow. Past it a buffer
//! doubles as it fills, so the reservation made up front stays modest
//! however large the input (a filtered scan of a huge file would otherwise
//! ask for more than the allocator may grant). Growing copies the buffer:
//! Arrow aligns buffers to 64 bytes or more, past what `realloc` keeps, so
//! the standard allocator allocates, copies and frees. A finished buffer
//! more than half empty, as one is when a filter drops most rows, is
//! copied to one that fits, so a result never holds more than about twice
//! the memory it uses.
//!
//! Fixed-width columns (numbers, dates, timestamps, decimals), booleans and
//! `Utf8`/`Binary` columns grow in place. Any other column keeps its parts
//! and concatenates them at the end, [`CONCAT_COLUMNS`] at a time.

use crate::{DataFrame, Series};
use arrow::array::{Array, ArrayRef, AsArray, BinaryArray, BooleanArray, StringArray, make_array};
use arrow::array::{ArrayData, BooleanBufferBuilder};
use arrow::buffer::{BooleanBuffer, Buffer, MutableBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::DataType;

/// Columns of other types concatenate their parts at the end this many at
/// a time, each part freed once its column is whole, so that needs memory
/// for two more columns, not for a second copy of the result.
const CONCAT_COLUMNS: usize = 2;

/// The most bytes a buffer has room for before it first grows: the 8-byte
/// values of 8,388,608 rows (TPC-H `lineitem` has 6,001,215 at SF1).
const FIRST_BYTES: usize = 64 << 20;

/// Morsel results stacked in order (see the [module documentation](self)).
pub(super) struct Collector {
    // The first result's columns without rows: the names, dtypes and date
    // formats every result must have.
    template: Vec<Series>,
    columns: Vec<Column>,
}

impl Collector {
    /// A collector of frames with `first`'s columns (names, dtypes and date
    /// formats), holding no rows yet, for at most `rows` rows (more only
    /// cost reallocations; see the [module documentation](self)).
    pub(super) fn new(first: &DataFrame, rows: usize) -> Collector {
        let template = first.head(0).columns().to_vec();
        let columns = template
            .iter()
            .map(|s| Column::new(s.dtype(), rows))
            .collect();
        Collector { template, columns }
    }

    /// Appends the rows of `frames`, in order. `false`, leaving the
    /// collector unusable, when a frame does not have the collector's
    /// columns, or a column cannot hold the rows (a `Utf8` column past
    /// 2 GiB).
    #[must_use]
    pub(super) fn append(&mut self, frames: Vec<DataFrame>) -> bool {
        let same = |df: &DataFrame| {
            df.columns().len() == self.template.len()
                && df.columns().iter().zip(&self.template).all(|(s, t)| {
                    s.name() == t.name() && s.dtype() == t.dtype() && s.date_format == t.date_format
                })
        };
        if !frames.iter().all(same) {
            return false;
        }
        let grow = |(j, column): (usize, &mut Column)| {
            frames
                .iter()
                .all(|df| column.append(df.columns()[j].data()))
        };
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            let grown: Vec<bool> = self.columns.par_iter_mut().enumerate().map(grow).collect();
            grown.into_iter().all(|ok| ok)
        }
        #[cfg(not(feature = "rayon"))]
        {
            let grown: Vec<bool> = self.columns.iter_mut().enumerate().map(grow).collect();
            grown.into_iter().all(|ok| ok)
        }
    }

    /// The stacked rows, every column named, typed and with the date format
    /// of the first frame's. `None` if a column cannot be built.
    pub(super) fn finish(self) -> Option<DataFrame> {
        let mut series = Vec::with_capacity(self.template.len());
        let mut templates = self.template.iter();
        let mut columns = self.columns.into_iter();
        loop {
            let group: Vec<Column> = columns.by_ref().take(CONCAT_COLUMNS).collect();
            if group.is_empty() {
                break;
            }
            #[cfg(feature = "rayon")]
            let arrays: Vec<Option<ArrayRef>> = {
                use rayon::prelude::*;
                group.into_par_iter().map(Column::finish).collect()
            };
            #[cfg(not(feature = "rayon"))]
            let arrays: Vec<Option<ArrayRef>> = group.into_iter().map(Column::finish).collect();
            for array in arrays {
                let t = templates.next().expect("one template per column");
                series.push(t.derived(t.name(), array?));
            }
        }
        DataFrame::new(series).ok()
    }
}

// One growing column.
struct Column {
    dtype: DataType,
    // The rows it will have at most.
    rows: usize,
    len: usize,
    // The validity of the rows so far, once some row is null.
    nulls: Option<BooleanBufferBuilder>,
    values: Values,
}

enum Values {
    // `width` bytes per row.
    Fixed {
        width: usize,
        bytes: MutableBuffer,
    },
    Boolean(BooleanBufferBuilder),
    // `Utf8` or `Binary`: `i32` offsets (starting with a 0) into `bytes`.
    Bytes {
        offsets: MutableBuffer,
        bytes: MutableBuffer,
    },
    // Any other type: the parts, concatenated at the end.
    Parts(Vec<ArrayRef>),
}

impl Column {
    // An empty column of `dtype` for at most `rows` rows, with room for
    // them up to [`FIRST_BYTES`] a buffer.
    fn new(dtype: &DataType, rows: usize) -> Column {
        let values = match dtype {
            DataType::Boolean => Values::Boolean(BooleanBufferBuilder::new(bits_room(rows))),
            DataType::Utf8 | DataType::Binary => {
                let mut offsets = MutableBuffer::new(bytes_room(rows + 1, size_of::<i32>()));
                offsets.push(0i32);
                Values::Bytes {
                    offsets,
                    bytes: MutableBuffer::new(0),
                }
            }
            _ => match dtype.primitive_width() {
                Some(width) => Values::Fixed {
                    width,
                    bytes: MutableBuffer::new(bytes_room(rows, width)),
                },
                None => Values::Parts(Vec::new()),
            },
        };
        Column {
            dtype: dtype.clone(),
            rows,
            len: 0,
            nulls: None,
            values,
        }
    }

    // Appends the rows of `array` (of the column's dtype); `false` if the
    // offsets of a `Utf8`/`Binary` column would pass `i32::MAX`.
    fn append(&mut self, array: &ArrayRef) -> bool {
        let n = array.len();
        match &mut self.values {
            Values::Parts(parts) => {
                parts.push(ArrayRef::clone(array));
                self.len += n;
                return true;
            }
            Values::Fixed { width, bytes } => {
                let data = array.to_data();
                let start = data.offset() * *width;
                bytes.extend_from_slice(&data.buffers()[0].as_slice()[start..start + n * *width]);
            }
            Values::Boolean(bits) => bits.append_buffer(array.as_boolean().values()),
            Values::Bytes { offsets, bytes } => {
                let (ends, values) = match self.dtype {
                    DataType::Utf8 => {
                        let a = array.as_string::<i32>();
                        (a.value_offsets(), a.values().as_slice())
                    }
                    _ => {
                        let a = array.as_binary::<i32>();
                        (a.value_offsets(), a.values().as_slice())
                    }
                };
                let (first, last) = (ends[0] as usize, ends[n] as usize);
                let Ok(shift) = i32::try_from(bytes.len()).map(|base| base - ends[0]) else {
                    return false;
                };
                if i32::try_from(bytes.len() + (last - first)).is_err() {
                    return false;
                }
                offsets.extend(ends[1..].iter().map(|end| end + shift));
                bytes.extend_from_slice(&values[first..last]);
            }
        }
        match (array.nulls(), &mut self.nulls) {
            (Some(valid), Some(nulls)) => nulls.append_buffer(valid.inner()),
            (Some(valid), None) => {
                let mut nulls = BooleanBufferBuilder::new(bits_room(self.rows).max(self.len + n));
                nulls.append_n(self.len, true);
                nulls.append_buffer(valid.inner());
                self.nulls = Some(nulls);
            }
            (None, Some(nulls)) => nulls.append_n(n, true),
            (None, None) => {}
        }
        self.len += n;
        true
    }

    // The column as one array, its buffers no larger than they need be.
    fn finish(self) -> Option<ArrayRef> {
        let nulls = self
            .nulls
            .map(|mut b| NullBuffer::new(shrunk_bits(b.finish())));
        match self.values {
            Values::Parts(parts) => {
                let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
                arrow::compute::concat(&refs).ok()
            }
            Values::Fixed { bytes, .. } => {
                let data = ArrayData::builder(self.dtype)
                    .len(self.len)
                    .add_buffer(shrunk(bytes))
                    .nulls(nulls)
                    .build()
                    .ok()?;
                Some(make_array(data))
            }
            Values::Boolean(mut bits) => Some(std::sync::Arc::new(BooleanArray::new(
                shrunk_bits(bits.finish()),
                nulls,
            ))),
            Values::Bytes { offsets, bytes } => {
                let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(shrunk(offsets)));
                let bytes = shrunk(bytes);
                Some(match self.dtype {
                    DataType::Utf8 => {
                        std::sync::Arc::new(StringArray::try_new(offsets, bytes, nulls).ok()?)
                            as ArrayRef
                    }
                    _ => std::sync::Arc::new(BinaryArray::try_new(offsets, bytes, nulls).ok()?),
                })
            }
        }
    }
}

// The bytes of room for `rows` values of `width` bytes, up to
// [`FIRST_BYTES`].
fn bytes_room(rows: usize, width: usize) -> usize {
    rows.saturating_mul(width).min(FIRST_BYTES)
}

// The bits of room for `rows` bits, up to [`FIRST_BYTES`].
fn bits_room(rows: usize) -> usize {
    rows.min(FIRST_BYTES * 8)
}

// `bytes` as a buffer, copied to one that fits if it is more than half
// empty.
fn shrunk(bytes: MutableBuffer) -> Buffer {
    fit(bytes.into())
}

// `bits` (built from offset 0), copied to a buffer that fits if theirs is
// more than half empty.
fn shrunk_bits(bits: BooleanBuffer) -> BooleanBuffer {
    let len = bits.len();
    BooleanBuffer::new(fit(bits.into_inner()), 0, len)
}

// `buffer`, copied to one that fits if it is more than half empty.
fn fit(mut buffer: Buffer) -> Buffer {
    if buffer.capacity() > 2 * buffer.len() {
        buffer.shrink_to_fit();
    }
    buffer
}
