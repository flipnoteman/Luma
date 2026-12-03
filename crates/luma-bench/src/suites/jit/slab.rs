//! Slabs below segments (W3-P4): arrays at twice the memory budget, at the default segment rule (`budget / 8`), run by the planner's
//! slabs (ghosts for shifts). Cases are `slab/<row>/auto`; each row's result is checked against a context without a budget.

use super::common::*;
use crate::harness::*;
use luma::*;

/// A context with a memory budget of `budget` bytes (segments of `budget / 8`).
fn context(budget: u64) -> Context {
    Context::with_options(ContextOptions::from_env().memory_budget(budget)).expect("a device is available")
}

type Row = fn(&A, usize) -> A;

fn map_k8(x: &A, _: usize) -> A {
    (0..8).fold(x.clone(), |acc, k| (&acc * 1.0001 + 0.5 * (k as f32 + 1.0)).abs())
}

fn shift1(x: &A, _: usize) -> A {
    x.shift(1) + x
}

fn stencil5(x: &A, side: usize) -> A {
    let e = (x * 0.5 + 1.0).abs();
    let g = e.reshape([side, side]);
    (g.shift([1, 0]) + g.shift([-1, 0]) + g.shift([0, 1]) + g.shift([0, -1]) - &g * 4.0).reshape([side * side])
}

fn pad_edge(x: &A, _: usize) -> A {
    x.pad([(16, 16)], PadMode::Edge).slice(0, 0..x.len()) + x
}

pub fn run(h: &mut Harness) {
    h.guarded("slab", |h| {
        let budget: u64 = if h.quick { 8 << 20 } else { 64 << 20 };
        let side = ((2 * budget / 4) as f64).sqrt() as usize;
        let n = side * side;
        let xh = values(n, 21, 0.0, 1.0);
        let rows: [(&str, Row); 4] = [("map_k8_2x", map_k8), ("shift1_2x", shift1), ("stencil5_2x", stencil5), ("pad_edge_2x", pad_edge)];
        // The harness's own context (no budget) is the reference: a second device would slow the wgpu rows.
        let whole = h.ctx.clone();
        let xw = A::from_slice_on(&whole, &xh, n).unwrap();
        for (name, row) in rows.iter() {
            let ctx = context(budget);
            let x = A::from_slice_on(&ctx, &xh, n).unwrap();
            let got = row(&x, side).to_vec().unwrap();
            let want = row(&xw, side).to_vec().unwrap();
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "slab/{name}: the slabs differ from a context without a budget");
            let case = format!("slab/{name}/auto");
            let stats_before = ctx.stream_stats();
            // The harness profiles its own context: it must be the one the row runs on.
            let saved = std::mem::replace(&mut h.ctx, ctx.clone());
            h.case(&case, &format!("n={n}"), Work::Bytes(8.0 * n as f64), &mut || {
                force(&row(&x, side));
                ctx.sync().unwrap();
            });
            h.ctx = saved;
            let stats = ctx.stream_stats();
            println!("   {case}: slabs {} ghost_bytes {} upload {} download {}", stats.slabs - stats_before.slabs, stats.ghost_bytes - stats_before.ghost_bytes, stats.upload_bytes - stats_before.upload_bytes, stats.download_bytes - stats_before.download_bytes);
        }
    });
}
