//! The ordered Collect sink of the streaming executor.
//!
//! The results of a pipeline's morsels are appended, in morsel order, to
//! columns that grow (by `realloc`, which large buffers do without copying),
//! and each result is freed as soon as it is copied. Concatenating all the
//! results at the end would also copy every value once, but it keeps
//! all of them alive until then; freed together at the end, the
//! allocator's arenas keep most of their memory, and the process peaks at
//! about twice the result. Appending as the morsels finish lets the
//! next morsels reuse that memory. A pipeline never has more rows than its
//! input, so fixed-width values, booleans, validity and offsets are
//! allocated once for that many rows: only the pages written are ever
//! resident, and no buffer is copied to grow.
//!
//! Fixed-width columns (numbers, dates, timestamps, decimals), booleans and
//! `Utf8`/`Binary` columns grow in place. Any other column keeps its parts
//! and concatenates them at the end, [`CONCAT_COLUMNS`] at a time.

use crate::{DataFrame, Series};
use arrow::array::{Array, ArrayRef, AsArray, BinaryArray, BooleanArray, StringArray, make_array};
use arrow::array::{ArrayData, BooleanBufferBuilder};
use arrow::buffer::{MutableBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::DataType;

/// Columns of other types concatenate their parts at the end this many at
/// a time, each part freed once its column is whole, so that needs memory
/// for two more columns, not for a second copy of the result.
const CONCAT_COLUMNS: usize = 2;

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
    /// cost reallocations).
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
    // The rows it has room for.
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
    // An empty column of `dtype` with room for `rows` rows.
    fn new(dtype: &DataType, rows: usize) -> Column {
        let values = match dtype {
            DataType::Boolean => Values::Boolean(BooleanBufferBuilder::new(rows)),
            DataType::Utf8 | DataType::Binary => {
                let mut offsets = MutableBuffer::new((rows + 1) * size_of::<i32>());
                offsets.push(0i32);
                Values::Bytes {
                    offsets,
                    bytes: MutableBuffer::new(0),
                }
            }
            _ => match dtype.primitive_width() {
                Some(width) => Values::Fixed {
                    width,
                    bytes: MutableBuffer::new(rows * width),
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
                let mut nulls = BooleanBufferBuilder::new(self.rows.max(self.len + n));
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

    // The column as one array.
    fn finish(self) -> Option<ArrayRef> {
        let nulls = self.nulls.map(|mut b| NullBuffer::new(b.finish()));
        match self.values {
            Values::Parts(parts) => {
                let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
                arrow::compute::concat(&refs).ok()
            }
            Values::Fixed { bytes, .. } => {
                let data = ArrayData::builder(self.dtype)
                    .len(self.len)
                    .add_buffer(bytes.into())
                    .nulls(nulls)
                    .build()
                    .ok()?;
                Some(make_array(data))
            }
            Values::Boolean(mut bits) => {
                Some(std::sync::Arc::new(BooleanArray::new(bits.finish(), nulls)))
            }
            Values::Bytes { offsets, bytes } => {
                let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(offsets));
                Some(match self.dtype {
                    DataType::Utf8 => std::sync::Arc::new(
                        StringArray::try_new(offsets, bytes.into(), nulls).ok()?,
                    ) as ArrayRef,
                    _ => std::sync::Arc::new(
                        BinaryArray::try_new(offsets, bytes.into(), nulls).ok()?,
                    ),
                })
            }
        }
    }
}
