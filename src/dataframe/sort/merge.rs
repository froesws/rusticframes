//! Merging of sorted runs of row numbers, in parallel parts for large
//! inputs.

use crate::utils::par_map;
use std::cmp::Ordering;

/// Rows a task of [`merge_runs`] merges, about.
const MERGE_PART: usize = 65_536;

/// Samples [`merge_runs`] takes per part, to choose where the parts begin.
const MERGE_SAMPLES: usize = 8;

// The rows of `runs`, each sorted by `total` (a total order), merged into
// one sorted order. Large inputs are cut into parts at rows sampled from
// the runs: each part takes, from every run, the rows between two of
// them, so the parts can be merged on their own (in parallel with
// `rayon`) and put end to end. The result does not depend on the cut,
// since `total` orders every pair of rows.
pub(super) fn merge_runs(
    runs: &[&[u32]],
    total: &(impl Fn(u32, u32) -> Ordering + Sync),
) -> Vec<u32> {
    let n: usize = runs.iter().map(|run| run.len()).sum();
    let parts = n / MERGE_PART;
    if parts < 2 || runs.len() < 2 {
        return merge_slices(runs.to_vec(), total);
    }
    // Every `step`-th row of each run, sorted: the parts begin at evenly
    // spaced ones.
    let step = (MERGE_PART / MERGE_SAMPLES).max(1);
    let mut samples: Vec<u32> = runs
        .iter()
        .flat_map(|run| {
            // A run shorter than a step still gives its middle row.
            let first = if run.len() < step {
                run.len() / 2
            } else {
                step - 1
            };
            run.iter().skip(first).step_by(step).copied()
        })
        .collect();
    // Parts need a splitter each; with too few samples, merge in one.
    if samples.len() < parts {
        return merge_slices(runs.to_vec(), total);
    }
    samples.sort_unstable_by(|&a, &b| total(a, b));
    let splitters: Vec<u32> = (1..parts)
        .map(|j| samples[j * samples.len() / parts])
        .collect();
    // For each run, where each part begins in it: at its first row not
    // below the part's first splitter.
    let bounds: Vec<Vec<usize>> = runs
        .iter()
        .map(|run| {
            let mut b = Vec::with_capacity(parts + 1);
            b.push(0);
            b.extend(
                splitters
                    .iter()
                    .map(|&s| run.partition_point(|&r| total(r, s) == Ordering::Less)),
            );
            b.push(run.len());
            b
        })
        .collect();
    let part = |j: usize| {
        let slices = runs
            .iter()
            .zip(&bounds)
            .map(|(run, b)| &run[b[j]..b[j + 1]])
            .collect();
        merge_slices(slices, total)
    };
    par_map((0..parts).collect(), true, part).concat()
}

// `slices`, each sorted by `total`, merged two by two until one is left.
fn merge_slices(slices: Vec<&[u32]>, total: &impl Fn(u32, u32) -> Ordering) -> Vec<u32> {
    let mut runs: Vec<Vec<u32>> = slices
        .into_iter()
        .filter(|s| !s.is_empty())
        .map(<[u32]>::to_vec)
        .collect();
    while runs.len() > 1 {
        let mut pairs = runs.into_iter();
        let mut next = Vec::new();
        while let Some(a) = pairs.next() {
            next.push(match pairs.next() {
                Some(b) => merge_two(&a, &b, total),
                None => a,
            });
        }
        runs = next;
    }
    runs.pop().unwrap_or_default()
}

// `a` and `b`, each sorted by `total`, merged.
fn merge_two(a: &[u32], b: &[u32], total: &impl Fn(u32, u32) -> Ordering) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if total(b[j], a[i]) == Ordering::Less {
            out.push(b[j]);
            j += 1;
        } else {
            out.push(a[i]);
            i += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}
