//! The `datasci` suite: table and array-analytics workloads (sort, group-by, quantiles,
//! histograms, filters, joins, scans, rolling windows, column statistics, whole pipelines).
//!
//! Sizes: `big` is 10M rows on a GPU in a full run, 4M on the CPU backend and 1M with `--quick`;
//! `huge` (100M) only runs on a GPU in a full run. A case name carries its size only where a
//! family has several (`sort/f32_rand_1m`); the `size` column always has the exact count.

use std::fmt::Debug;

mod grouping;
mod pipeline;
mod reducing;
mod selection;
mod small;
mod sorting;
mod tables;

use self::grouping::{factorize_cases, group_cases, hist_cases, quantile_cases, topk_cases};
use self::pipeline::pipeline_cases;
use self::reducing::{reduce_cases, reduce_extra_cases, scan_cases, scan_extra_cases};
use self::selection::{filter_cases, rolling_cases, search_cases, take_cases};
use self::small::{small_cases, spill_cases};
use self::sorting::{argsort_cases, argsort_extra_cases, sort_cases, sort_extra_cases};
use self::tables::{pivot_cases, pivot_extra_cases, table_cases};

mod file;
mod half;
mod stats;

use crate::harness::*;
use luma::*;

pub fn run(h: &mut Harness) {
    h.guarded("sort", sort_cases);
    h.guarded("sort", sort_extra_cases);
    h.guarded("argsort", argsort_cases);
    h.guarded("argsort", argsort_extra_cases);
    h.guarded("reduce", reduce_cases);
    h.guarded("reduce", reduce_extra_cases);
    h.guarded("reduce", stats::run);
    h.guarded("scan", scan_cases);
    h.guarded("scan", scan_extra_cases);
    h.guarded("group", group_cases);
    h.guarded("factorize", factorize_cases);
    h.guarded("quantile", quantile_cases);
    h.guarded("hist", hist_cases);
    h.guarded("topk", topk_cases);
    h.guarded("filter", filter_cases);
    h.guarded("search", search_cases);
    h.guarded("take", take_cases);
    h.guarded("table", table_cases);
    h.guarded("pivot", pivot_cases);
    h.guarded("pivot", pivot_extra_cases);
    h.guarded("rolling", rolling_cases);
    h.guarded("pipeline", pipeline_cases);
    h.guarded("small", small_cases);
    h.guarded("half", half::run);
    h.guarded("spill", spill_cases);
    h.guarded("file", file::run);
}

// -------------------------------------------------------------------------------------------------
// Sizes and small helpers
// -------------------------------------------------------------------------------------------------

/// The large size: 10M rows on a GPU, 4M on the CPU backend, 1M in quick runs.
fn big(h: &Harness) -> usize {
    if h.quick {
        1_000_000
    } else if h.ctx.is_cpu() {
        4_000_000
    } else {
        10_000_000
    }
}

/// 100M, only on a GPU in a full run.
fn huge(h: &Harness) -> Option<usize> {
    (!h.ctx.is_cpu() && !h.quick).then_some(100_000_000)
}

fn label(n: usize) -> String {
    if n >= 1_000_000 && n.is_multiple_of(1_000_000) {
        format!("{}m", n / 1_000_000)
    } else if n >= 1_000 && n.is_multiple_of(1_000) {
        format!("{}k", n / 1_000)
    } else {
        n.to_string()
    }
}

/// `sizes` plus `big` and (if any) `huge`, ascending and distinct.
fn ladder(h: &Harness, sizes: &[usize], with_huge: bool) -> Vec<usize> {
    let mut v = sizes.to_vec();
    v.push(big(h));
    if with_huge {
        v.extend(huge(h));
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn up<C: HasCtx, T: GpuType>(c: &C, data: &[T]) -> Array<T> {
    Array::from_slice_on(c.ctx(), data, data.len()).unwrap()
}

fn exact<T: PartialEq + Debug>(name: &str, got: &[T], want: &[T]) {
    if !crate::verify::on() {
        return;
    }
    assert_eq!(got.len(), want.len(), "{name}: length");
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!("{name}: index {i}: got {:?}, want {:?}", got[i], want[i]);
    }
}

pub trait HasCtx {
    fn ctx(&self) -> &Context;
}
impl HasCtx for Harness {
    fn ctx(&self) -> &Context {
        &self.ctx
    }
}
impl HasCtx for Context {
    fn ctx(&self) -> &Context {
        self
    }
}

/// [`Harness::case`] after releasing the pooled idle buffers of the earlier cases, so that the
/// `mem MiB` column is this case's own footprint (its arrays plus what its calls allocate)
/// instead of the pool the whole run has grown.
fn case_trim(h: &mut Harness, name: &str, size: &str, work: Work, f: &mut dyn FnMut()) {
    if h.want(name) {
        h.ctx.trim().unwrap();
    }
    h.case(name, size, work, f);
}

struct Cols {
    mean: Vec<f64>,
    std: Vec<f64>,
    min: Vec<f32>,
    max: Vec<f32>,
}

// -------------------------------------------------------------------------------------------------
// more sorts, scans, reductions
// -------------------------------------------------------------------------------------------------

/// Rows of the 64-column tables of the sort and quantile cases: 1M on a GPU, 64k on the CPU
/// backend and in quick runs.
fn table_rows(h: &Harness) -> usize {
    if h.ctx.is_cpu() || h.quick { 1 << 16 } else { 1 << 20 }
}
