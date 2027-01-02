//! Text form of a series: date formatting, per-cell values and `Display`.

use super::Series;
use crate::calendar::civil_from_days;
use arrow::array::{Array, ArrayAccessor};
use arrow::datatypes::DataType;

// Formats a date/time value by replacing the tokens of a format string in a
// single pass. Tokens are fixed-width ASCII, so the format is scanned once
// and each field is written directly into one output buffer (the previous
// chained .replace() approach allocated a new String per token).
fn format_date(ymd: (i64, u32, u32), ms_of_day: u32, fmt: &str) -> String {
    use std::fmt::Write;

    let (y, m, d) = ymd;
    let h = ms_of_day / 3_600_000;
    let min = (ms_of_day % 3_600_000) / 60_000;
    let s = (ms_of_day % 60_000) / 1_000;
    let mut out = String::with_capacity(fmt.len() + 16);
    let mut i = 0;
    while i < fmt.len() {
        let rest = &fmt[i..];
        if rest.starts_with("YYYY") {
            let _ = write!(out, "{:04}", y);
            i += 4;
        } else if rest.starts_with("YY") {
            let _ = write!(out, "{:02}", y % 100);
            i += 2;
        } else if rest.starts_with("MM") {
            let _ = write!(out, "{:02}", m);
            i += 2;
        } else if rest.starts_with("DD") {
            let _ = write!(out, "{:02}", d);
            i += 2;
        } else if rest.starts_with("HH") {
            let _ = write!(out, "{:02}", h);
            i += 2;
        } else if rest.starts_with("mm") {
            let _ = write!(out, "{:02}", min);
            i += 2;
        } else if rest.starts_with("ss") {
            let _ = write!(out, "{:02}", s);
            i += 2;
        } else {
            let ch = rest.chars().next().expect("i is within fmt.len()");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

// Formats a millisecond count since the epoch (floor division, so instants
// before 1970 keep their time of day) as a Date64/Timestamp value.
fn format_ms(ms: i64, date_format: Option<&str>) -> String {
    let days = ms.div_euclid(86_400_000);
    let ms_of_day = ms.rem_euclid(86_400_000) as u32;
    let fmt = date_format.unwrap_or("YYYY-MM-DD HH:mm:ss");
    format_date(civil_from_days(days), ms_of_day, fmt)
}

// Passes `f(value)` for each of `indices` to `sink`, or "null" for nulls.
fn push_each<A: ArrayAccessor>(
    arr: A,
    indices: &[usize],
    sink: &mut impl FnMut(String),
    f: impl Fn(A::Item) -> String,
) {
    for &i in indices {
        sink(if arr.is_null(i) {
            "null".to_string()
        } else {
            f(arr.value(i))
        });
    }
}

impl Series {
    // The string form of the value at `index`.
    pub(crate) fn value_to_string(&self, index: usize) -> String {
        let mut value = String::new();
        self.format_each(&[index], &mut |s| value = s);
        value
    }

    // The data as `A`; callers match on the dtype first, so this cannot fail.
    fn typed<A: Array + 'static>(&self) -> &A {
        self.downcast::<A>()
            .expect("format_values: dtype checked by the match")
    }

    /// Formats the values at `indices` into strings, nulls as "null". The
    /// dtype is dispatched once per call, not once per cell.
    pub(crate) fn format_values(&self, indices: &[usize]) -> Vec<String> {
        let mut out = Vec::with_capacity(indices.len());
        self.format_each(indices, &mut |s| out.push(s));
        out
    }

    // Formats the values at `indices` one by one into `sink`; the shared
    // per-dtype logic behind `format_values` and `value_to_string`.
    fn format_each(&self, indices: &[usize], sink: &mut impl FnMut(String)) {
        use arrow::array::{
            BooleanArray, Date32Array, Date64Array, PrimitiveArray, StringArray,
            TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
            TimestampSecondArray,
        };
        use arrow::datatypes::TimeUnit;
        let fmt = self.date_format.as_deref();
        match self.dtype() {
            DataType::Boolean => push_each(self.typed::<BooleanArray>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Utf8 => push_each(self.typed::<StringArray>(), indices, sink, |v| {
                v.to_string()
            }),
            DataType::Date32 => push_each(self.typed::<Date32Array>(), indices, sink, |days| {
                format_date(
                    civil_from_days(i64::from(days)),
                    0,
                    fmt.unwrap_or("YYYY-MM-DD"),
                )
            }),
            DataType::Date64 => push_each(self.typed::<Date64Array>(), indices, sink, |ms| {
                format_ms(ms, fmt)
            }),
            DataType::Timestamp(TimeUnit::Second, _) => {
                push_each(self.typed::<TimestampSecondArray>(), indices, sink, |v| {
                    format_ms(v.saturating_mul(1000), fmt)
                })
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => push_each(
                self.typed::<TimestampMillisecondArray>(),
                indices,
                sink,
                |v| format_ms(v, fmt),
            ),
            DataType::Timestamp(TimeUnit::Microsecond, _) => push_each(
                self.typed::<TimestampMicrosecondArray>(),
                indices,
                sink,
                |v| format_ms(v.div_euclid(1000), fmt),
            ),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => push_each(
                self.typed::<TimestampNanosecondArray>(),
                indices,
                sink,
                |v| format_ms(v.div_euclid(1_000_000), fmt),
            ),
            dtype => crate::dtype::with_primitive_type!(
                dtype,
                number,
                |T| {
                    let arr = self.typed::<PrimitiveArray<T>>();
                    push_each(arr, indices, sink, |v| v.to_string())
                },
                for &i in indices {
                    sink(if self.data.is_null(i) {
                        "null".to_string()
                    } else {
                        format!("Unsupported type: {:?}", dtype)
                    });
                }
            ),
        }
    }
}

impl std::fmt::Display for Series {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Number of rows shown at the top and bottom when truncating.
        const HEAD: usize = 5;
        const TAIL: usize = 5;
        let len = self.len();

        // Only display up to HEAD + TAIL rows. If the Series has more,
        // we show the first HEAD and last TAIL with an ellipsis in between.
        let display_indices: Vec<usize> = if len > HEAD + TAIL {
            (0..HEAD).chain(len - TAIL..len).collect()
        } else {
            (0..len).collect()
        };
        let values_to_display = self.format_values(&display_indices);

        // Index width = number of digits in the largest index (len - 1).
        let index_width = len.saturating_sub(1).to_string().len();

        let data_width = values_to_display
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0)
            .max(self.name().chars().count());

        // Box-drawing Unicode characters produce a bordered table.
        writeln!(f, "┌─{:─<index_width$}─┬─{:─<data_width$}─┐", "", "")?;
        writeln!(f, "│ {:>index_width$} │ {:^data_width$} │", "", self.name())?;
        writeln!(f, "├─{:─<index_width$}─┼─{:─<data_width$}─┤", "", "")?;

        if len > HEAD + TAIL {
            for (i, item) in values_to_display.iter().enumerate().take(HEAD) {
                writeln!(f, "│ {:>index_width$} │ {:<data_width$} │", i, item)?;
            }
            writeln!(f, "│ {:^index_width$} │ {:^data_width$} │", "...", "...")?;
            for i in 0..TAIL {
                let original_index = len - TAIL + i;
                let value_index = HEAD + i;
                writeln!(
                    f,
                    "│ {:>index_width$} │ {:<data_width$} │",
                    original_index, values_to_display[value_index]
                )?;
            }
        } else {
            // All rows fit: render every row without truncation.
            for (i, item) in values_to_display.iter().enumerate() {
                writeln!(f, "│ {:>index_width$} │ {:<data_width$} │", i, item)?;
            }
        }

        writeln!(f, "└─{:─<index_width$}─┴─{:─<data_width$}─┘", "", "")?;
        write!(f, "DataType: {:?}", self.dtype())?;

        Ok(())
    }
}
