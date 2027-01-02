//! Windows of morsels: the source's rows cut for the pipeline, with the
//! read-time row filter of a scan.

use super::*;

/// The morsels of a window of a pipeline's source, the pipeline's first
/// step (`first`, given each morsel's index in the window) when the window
/// has its own, and how many of the pipeline's first steps the morsels
/// have been through, `first` included.
pub(super) struct Window<'a> {
    pub(super) morsels: Vec<Morsel>,
    pub(super) first: Option<FirstStep<'a>>,
    pub(super) done: usize,
}

pub(super) type FirstStep<'a> =
    Box<dyn Fn(usize, DataFrame) -> Option<DataFrame> + Send + Sync + 'a>;

/// A morsel: rows of the source (`rows` of them), or what is left of them
/// after the pipeline's first steps.
pub(super) struct Morsel {
    pub(super) df: DataFrame,
    pub(super) rows: usize,
}

impl Window<'_> {
    // Morsels straight from the source.
    pub(super) fn new<'a>(morsels: Vec<DataFrame>) -> Window<'a> {
        Window {
            morsels: morsels
                .into_iter()
                .map(|df| Morsel {
                    rows: df.shape().0,
                    df,
                })
                .collect(),
            first: None,
            done: 0,
        }
    }
}

/// A pipeline's first step, a filter, applied while its Parquet scan reads
/// each chunk, when earlier chunks show it pays. A chunk is read whole and
/// filtered by its morsels, as without it, unless the filter dropped most
/// rows of an earlier chunk in long runs: then the columns the predicate
/// reads are decoded first, the predicate runs over each morsel of them,
/// and the other columns are decoded only for the rows it keeps, skipping
/// the pages without any. Either way each morsel is the source's morsel
/// filtered as the filter step filters it, by the same eager calls, so
/// morsels, results and errors do not change: a predicate that fails, or a
/// chunk that cannot be read, makes the pipeline run again eagerly, as any
/// failing morsel does. The choice depends only on the data, so it is the
/// same for any thread count.
pub(super) struct ReadFilter<'a> {
    predicate: &'a Expr,
    // The columns the predicate reads and the others, as positions in the
    // scan's schema.
    tested: Vec<usize>,
    rest: Vec<usize>,
    // For each chunk, whether its other columns were read only for the
    // rows kept, and the runs of rows its filter kept and dropped, by
    // morsel.
    sparse: Vec<OnceLock<bool>>,
    runs: Vec<Mutex<Vec<(usize, Runs)>>>,
    // Rows of a morsel: dropped runs at least this long count as long.
    gap: usize,
    // Whether the chunks have encoded strings.
    strings: Strings,
}

impl<'a> ReadFilter<'a> {
    // The filter of `ops` (pipeline steps over `chunks`) that the scan can
    // apply: their first step, a filter of some of the scan's columns, not
    // of all of them, whose other columns take at least as many bytes in
    // the file.
    pub(super) fn new(
        chunks: &ScanChunks,
        ops: &[Op<'a>],
        gap: usize,
        strings: Strings,
    ) -> Option<ReadFilter<'a>> {
        let Op::Step(LogicalPlan::Filter { predicate, .. }) = ops.first()? else {
            return None;
        };
        let schema = chunks.schema();
        let mut tested = column_refs(predicate)
            .iter()
            .map(|name| schema.index_of(name).ok())
            .collect::<Option<Vec<_>>>()?;
        tested.sort_unstable();
        let rest: Vec<usize> = (0..schema.fields().len())
            .filter(|c| !tested.contains(c))
            .collect();
        // Decoding the predicate's columns first only pays when the others
        // hold at least as many bytes.
        if tested.is_empty() || rest.is_empty() || chunks.bytes(&rest) < chunks.bytes(&tested) {
            return None;
        }
        Some(ReadFilter {
            predicate,
            tested,
            rest,
            sparse: (0..chunks.len()).map(|_| OnceLock::new()).collect(),
            runs: (0..chunks.len()).map(|_| Mutex::default()).collect(),
            gap,
            strings,
        })
    }

    // `df` (a morsel of chunk `i`, `m`-th in it, with at least the columns
    // the predicate reads) filtered as the filter step filters it, and its
    // mask, whose runs are noted. `None` if the predicate fails or is not
    // boolean.
    fn filter(&self, i: usize, m: usize, df: &DataFrame) -> Option<(DataFrame, Series)> {
        let (kept, mask) = self.strings.filter(self.predicate, df).ok()?;
        let runs = Runs::of(&mask, self.gap);
        self.runs[i].lock().ok()?.push((m, runs));
        Some((kept, mask))
    }

    // Whether chunk `j`'s filter dropped most of its rows in long runs.
    fn drops_runs(&self, j: usize) -> Option<bool> {
        let mut runs = self.runs[j].lock().ok()?.clone();
        runs.sort_unstable_by_key(|(m, _)| *m);
        let long = |gap: usize| if gap >= self.gap { gap } else { 0 };
        let (mut rows, mut open, mut skipped) = (0, 0, 0);
        for (_, r) in runs {
            rows += r.rows;
            match r.kept {
                None => open += r.rows,
                Some((lead, inner, trail)) => {
                    skipped += long(open + lead) + inner;
                    open = trail;
                }
            }
        }
        skipped += long(open);
        Some(2 * skipped > rows)
    }

    // Chunk `i`, read whole as `morsels`, with the filter to run over each
    // of them.
    pub(super) fn whole(&'a self, i: usize, morsels: Vec<DataFrame>) -> Window<'a> {
        let _ = self.sparse[i].set(false);
        let mut window = Window::new(morsels);
        window.first = Some(Box::new(move |m, df| Some(self.filter(i, m, &df)?.0)));
        window.done = 1;
        window
    }

    // Chunk `i` of `chunks` in morsels of `rows` rows, with the filter to
    // run over each, or filtered. `None` when it cannot be read or the
    // predicate fails. Called for each chunk in order, each call after the
    // morsels of the chunk two before have run.
    pub(super) fn read(&'a self, chunks: &ScanChunks, i: usize, rows: usize) -> Option<Window<'a>> {
        // The last chunk whose runs are known: the one before if it was
        // read sparse, else the one before it.
        let sparse = match i {
            0 => false,
            1 => *self.sparse[0].get()? && self.drops_runs(0)?,
            _ => match *self.sparse[i - 1].get()? {
                true => self.drops_runs(i - 1)?,
                false => self.drops_runs(i - 2)?,
            },
        };
        if !sparse {
            return Some(self.whole(i, chunks.read(i, rows)?));
        }
        let _ = self.sparse[i].set(true);
        let tested = chunks.read_columns(i, rows, &self.tested)?;
        // Each morsel's predicate columns filtered, with its mask and its
        // rows.
        let indexed: Vec<(usize, DataFrame)> = tested.into_iter().enumerate().collect();
        let filtered = par_map(indexed, true, |(m, df)| {
            let (kept, mask) = self.filter(i, m, &df)?;
            Some((kept, keep_mask(&mask), df.shape().0))
        })
        .into_iter()
        .collect::<Option<Vec<_>>>()?;
        let keep: Vec<BooleanArray> = filtered.iter().map(|(_, k, _)| k.clone()).collect();
        let rest = chunks.read_selected(i, &self.rest, &keep)?;
        let mut start = 0;
        let morsels = filtered
            .into_iter()
            .map(|(kept, _, n)| {
                let len = kept.shape().0;
                let mut kept = kept.columns().iter();
                let mut rest = rest.iter();
                let columns: Vec<Series> = (0..chunks.schema().fields().len())
                    .map(|c| match self.tested.contains(&c) {
                        true => kept.next().cloned(),
                        false => rest.next().map(|s| s.with_data(s.data().slice(start, len))),
                    })
                    .collect::<Option<_>>()?;
                start += len;
                Some(Morsel {
                    df: DataFrame::new(columns).ok()?,
                    rows: n,
                })
            })
            .collect::<Option<_>>()?;
        Some(Window {
            morsels,
            first: None,
            done: 1,
        })
    }
}

/// The runs of rows a mask of `rows` rows keeps and drops: `None` if it
/// keeps none, else the rows it drops before the first kept one, the rows
/// it drops between kept ones in runs of at least `gap` rows, and the rows
/// it drops after the last kept one.
#[derive(Clone, Copy)]
struct Runs {
    rows: usize,
    kept: Option<(usize, usize, usize)>,
}

impl Runs {
    fn of(mask: &Series, gap: usize) -> Runs {
        let keep = keep_mask(mask);
        let rows = keep.len();
        let mut slices = SlicesIterator::new(&keep);
        let kept = slices.next().map(|(lead, mut end)| {
            let mut inner = 0;
            for (start, stop) in slices {
                if start - end >= gap {
                    inner += start - end;
                }
                end = stop;
            }
            (lead, inner, rows - end)
        });
        Runs { rows, kept }
    }
}

// `mask` (a boolean series) as a mask without nulls, a null as false.
fn keep_mask(mask: &Series) -> BooleanArray {
    let mask = mask.data().as_boolean();
    match mask.null_count() {
        0 => mask.clone(),
        _ => prep_null_mask_filter(mask),
    }
}
