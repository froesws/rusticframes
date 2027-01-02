//! The pump: a pipeline's ends and the loop that runs the morsels of each
//! window through the steps while the next window loads.

use super::*;

// A source's morsels and the steps they go through. Each of the ends a
// pipeline can have is a method, which gives `None` as soon as a window
// cannot be loaded, a morsel fails or the results cannot be collected or
// merged.
pub(super) struct Pipeline<'p, 'o, L> {
    // The windows of morsels `load` gives (`None`: it cannot).
    pub(super) windows: usize,
    pub(super) load: L,
    // The rows of all of them.
    pub(super) rows: usize,
    pub(super) ops: &'p [Op<'o>],
    pub(super) strings: Strings,
}

impl<'a, L: Fn(usize) -> Option<Window<'a>> + Sync> Pipeline<'_, '_, L> {
    // The morsels through the steps and into `end`.
    pub(super) fn drive(&self, end: End) -> Option<Outcome> {
        match end {
            End::Collect => self.collected(),
            End::Aggregate(node) => self.aggregated(node),
            End::Sort(node) => self.sorted(node),
            End::TopK(node) => self.top_k(node),
            End::Head { node, early } => self.first_rows(node, early),
        }
    }

    // `pump` over the morsels: `Some(None)` when it ended with every part
    // the end needs given to `append`, else the rows held before a join,
    // stacked, which are the outcome whatever the end.
    fn run<P: Send>(
        &self,
        part: impl Fn(DataFrame, usize) -> Option<P> + Sync,
        append: impl FnMut(Vec<P>) -> bool + Send,
        enough: impl FnMut(&[P]) -> bool,
    ) -> Option<Option<Outcome>> {
        let (ops, strings) = (self.ops, self.strings);
        match pump(self.windows, &self.load, ops, strings, part, append, enough)? {
            Pumped::Done => Some(None),
            Pumped::Held { at, frames } => {
                let rows = frames.iter().map(|df| df.shape().0).sum();
                let mut left: Option<Collector> = None;
                if !collect(&mut left, frames, rows) {
                    return None;
                }
                let left = left?.finish()?;
                Some(Some(Outcome::Held { at, left }))
            }
        }
    }

    // The morsels' rows, stacked.
    fn collected(&self) -> Option<Outcome> {
        let mut sink: Option<Collector> = None;
        let held = self.run(
            |df, _| self.strings.decode(df).ok(),
            |frames| collect(&mut sink, frames, self.rows),
            |_| false,
        )?;
        if held.is_some() {
            return held;
        }
        Some(Outcome::Done(Ok(sink?.finish()?)))
    }

    // The group-by of the rows by the `Aggregate` node `node`.
    fn aggregated(&self, node: &LogicalPlan) -> Option<Outcome> {
        let LogicalPlan::Aggregate {
            keys,
            options,
            aggs,
            ..
        } = node
        else {
            unreachable!("an aggregate pipeline ends in an `Aggregate` node")
        };
        let keys = strs(keys);
        let partial = |df: DataFrame, rows: usize| {
            self.strings
                .partial(df, &keys, *options, aggs, TABLE_ROOM * rows)
                .ok()
        };
        let mut parts = Vec::new();
        let held = self.run(
            partial,
            |done| {
                parts.extend(done);
                true
            },
            |_| false,
        )?;
        if held.is_some() {
            return held;
        }
        let merged = merge(&parts, &keys, *options, aggs).ok()?;
        Some(Outcome::Done(Ok(merged)))
    }

    // The rows sorted by the `Sort` node `node`.
    fn sorted(&self, node: &LogicalPlan) -> Option<Outcome> {
        let LogicalPlan::Sort { by, options, .. } = node else {
            unreachable!("a sort pipeline ends in a `Sort` node")
        };
        let by = pairs(by);
        // Each morsel's rows, sorted.
        let sorted = |df: DataFrame, _| {
            #[cfg(test)]
            SORTED_MORSELS.fetch_add(1, Ordering::Relaxed);
            let df = self.strings.decode(df).ok()?;
            df.sort_by_columns_with(&by, *options).ok()
        };
        let mut sink: Option<Collector> = None;
        let mut runs: Vec<usize> = Vec::new();
        let held = self.run(
            sorted,
            |done| {
                runs.extend(done.iter().map(|df| df.shape().0));
                collect(&mut sink, done, self.rows)
            },
            |_| false,
        )?;
        if held.is_some() {
            return held;
        }
        let sorted = sink?.finish()?;
        let merged = sorted.merge_sorted_runs(&by, *options, &runs).ok()?;
        Some(Outcome::Done(Ok(merged)))
    }

    // The first rows of their sort, by the `TopK` node `node`.
    fn top_k(&self, node: &LogicalPlan) -> Option<Outcome> {
        let LogicalPlan::TopK { by, k, options, .. } = node else {
            unreachable!("a top-k pipeline ends in a `TopK` node")
        };
        let (by, k) = (pairs(by), *k);
        // Each morsel's first `k` rows by the eager top-k, which are all
        // the rows of the morsel that can be in the result, with the rows
        // it had.
        let selected = |df: DataFrame, _| {
            #[cfg(test)]
            TOP_K_MORSELS.fetch_add(1, Ordering::Relaxed);
            let df = self.strings.decode(df).ok()?;
            let n = df.shape().0;
            let top = match n > k {
                true => df.top_k_with(&by, k, *options).ok()?,
                false => df,
            };
            Some((top, n))
        };
        let mut sink: Option<Collector> = None;
        let mut seen = 0usize;
        let held = self.run(
            selected,
            |done| {
                let (frames, counts): (Vec<DataFrame>, Vec<usize>) = done.into_iter().unzip();
                seen += counts.iter().sum::<usize>();
                collect(&mut sink, frames, k.min(self.rows))
            },
            |_| false,
        )?;
        if held.is_some() {
            return held;
        }
        // The eager top-k fails on more rows than `u32` indexes.
        u32::try_from(seen).ok()?;
        let top = sink?.finish()?.top_k_with(&by, k, *options).ok()?;
        Some(Outcome::Done(Ok(top)))
    }

    // The first rows, as many as the `Head` node `node` keeps, stopping
    // once the morsels have given them if `early`.
    fn first_rows(&self, node: &LogicalPlan, early: bool) -> Option<Outcome> {
        let LogicalPlan::Head { n, .. } = node else {
            unreachable!("a head pipeline ends in a `Head` node")
        };
        let n = *n;
        // The rows still wanted, and the rows the morsels gave so far.
        let (mut wanted, mut given) = (n, 0usize);
        let mut sink: Option<Collector> = None;
        let held = self.run(
            |df, _| self.strings.decode(df).ok(),
            |frames| {
                let first: Vec<DataFrame> = frames
                    .into_iter()
                    .map(|df| {
                        let first = df.head(wanted);
                        wanted -= first.shape().0;
                        first
                    })
                    .collect();
                collect(&mut sink, first, n.min(self.rows))
            },
            |frames| {
                given += frames.iter().map(|df| df.shape().0).sum::<usize>();
                early && given >= n
            },
        )?;
        if held.is_some() {
            return held;
        }
        Some(Outcome::Done(Ok(sink?.finish()?)))
    }
}

// How `pump` ended.
enum Pumped {
    // Every morsel went through every op.
    Done,
    // The morsels' rows that reached the join of op `at`, in order: it
    // builds on its left side.
    Held { at: usize, frames: Vec<DataFrame> },
}

// What the morsels of a window gave: their parts, or their rows that
// reached a join not yet built.
enum Ran<P> {
    Parts(Vec<P>),
    Held(Vec<Morsel>),
}

// Runs the morsels of each window `load` gives through `ops`, then `part`,
// and gives `append` their parts in morsel order, then the parts of the
// outer joins' unmatched rows: while the morsels of a window run, the next
// window is loaded and the parts of the last one are appended. A join that
// does not build on its right side yet holds back the rows that reach it,
// until they are enough to (they then go on, before the next window), or
// until the source ends (`Pumped::Held`). `None` as soon as a window
// cannot be loaded, a morsel or its part fails, or `append` returns
// `false`. Once `enough`, given each window's parts in order, returns
// `true`, those parts are the last appended: the windows after them are
// not run (the next one has been loaded, or failed to be, meanwhile), and
// the unmatched rows not joined.
fn pump<'a, P: Send>(
    windows: usize,
    load: impl Fn(usize) -> Option<Window<'a>> + Sync,
    ops: &[Op],
    strings: Strings,
    part: impl Fn(DataFrame, usize) -> Option<P> + Sync,
    mut append: impl FnMut(Vec<P>) -> bool + Send,
    mut enough: impl FnMut(&[P]) -> bool,
) -> Option<Pumped> {
    let failed = AtomicBool::new(false);
    let mut done: Vec<P> = Vec::new();
    // The windows to run next, in order, and how many `load` gave.
    let mut ready: VecDeque<Window> = VecDeque::from([load(0)?]);
    let mut loaded = 1;
    // The first join not built, and the rows held before it.
    let mut held_at = unbuilt(ops, 0);
    let mut held: Vec<Morsel> = Vec::new();
    let hold = |df: DataFrame, rows: usize| {
        let df = strings.decode(df).ok()?;
        Some(Morsel { df, rows })
    };
    while let Some(window) = ready.pop_front() {
        let Window {
            morsels,
            first,
            done: ran_ops,
        } = window;
        let last = std::mem::take(&mut done);
        let more = ready.is_empty() && loaded < windows;
        let ((ran, appended), ahead) = join(
            || {
                join(
                    || match held_at {
                        None => {
                            run_morsels(morsels, first, &ops[ran_ops..], strings, &part, &failed)
                                .map(Ran::Parts)
                        }
                        Some(at) => {
                            run_morsels(morsels, first, &ops[ran_ops..at], strings, &hold, &failed)
                                .map(Ran::Held)
                        }
                    },
                    || append(last),
                )
            },
            || if more { load(loaded) } else { None },
        );
        if !appended {
            return None;
        }
        let ran = match ran {
            Some(Ran::Parts(parts)) if enough(&parts) => {
                return append(parts).then_some(Pumped::Done);
            }
            ran => ran,
        };
        if more {
            ready.push_back(ahead?);
            loaded += 1;
        }
        match ran? {
            Ran::Parts(parts) => done = parts,
            Ran::Held(morsels) => {
                held.extend(morsels);
                let at = held_at.expect("rows are held before a join");
                let rows = held.iter().map(|m| m.df.shape().0).sum();
                if builds(ops, at, rows) {
                    ready.push_front(Window {
                        morsels: std::mem::take(&mut held),
                        first: None,
                        done: at,
                    });
                    held_at = unbuilt(ops, at + 1);
                }
            }
        }
    }
    match held_at {
        None => {
            let tails = tails(ops, ops.len(), strings)?;
            for (df, rows) in tails {
                done.push(part(df, rows)?);
            }
            append(done).then_some(Pumped::Done)
        }
        Some(at) => {
            let mut frames: Vec<DataFrame> = held.into_iter().map(|m| m.df).collect();
            for (df, _) in tails(ops, at, strings)? {
                frames.push(strings.decode(df).ok()?);
            }
            (append(done)).then_some(Pumped::Held { at, frames })
        }
    }
}

// Appends `frames` to `sink`, which the first frame starts, for `rows`
// rows at most; `false` if they cannot be collected.
fn collect(sink: &mut Option<Collector>, frames: Vec<DataFrame>, rows: usize) -> bool {
    let Some(first) = frames.first() else {
        return true;
    };
    sink.get_or_insert_with(|| Collector::new(first, rows))
        .append(frames)
}

// `inputs` (morsels) through `first`, if any, then `ops`, then `part`
// (given the rows the morsel had in the source), one task each, parts in
// order. `None` if any fails (and then `failed` is set, so the tasks not
// yet started do nothing).
fn run_morsels<P: Send>(
    inputs: Vec<Morsel>,
    first: Option<FirstStep>,
    ops: &[Op],
    strings: Strings,
    part: &(impl Fn(DataFrame, usize) -> Option<P> + Sync),
    failed: &AtomicBool,
) -> Option<Vec<P>> {
    let morsel = |(m, Morsel { df, rows }): (usize, Morsel)| -> Option<P> {
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        #[cfg(test)]
        MORSELS_RUN.fetch_add(1, Ordering::Relaxed);
        let input = match &first {
            Some(first) => first(m, df),
            None => Some(df),
        };
        let out = input
            .and_then(|df| steps(df, ops, strings).ok())
            .and_then(|df| part(df, rows));
        if out.is_none() {
            failed.store(true, Ordering::Relaxed);
        }
        out
    };
    let inputs: Vec<(usize, Morsel)> = inputs.into_iter().enumerate().collect();
    par_map(inputs, true, morsel).into_iter().collect()
}
