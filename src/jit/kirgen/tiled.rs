//! The store kernel variants that run per tile: the runs and the staged tiles.

use luma_core::kir::{
    BarrierScope, BuiltinVar, FnBuilder, IrAtomicOp,
    KirType, LocalId, ScalarTy, Val,
};

use crate::jit::codegen::Tile;
use crate::jit::inline::Lowered;
use crate::jit::program::{Instr, Ref};

use super::helpers::{StagedCell, ballot, for_cells, li, lu, shared_target};
use super::emit::{u_div, u_rem};
use super::build::{Build, Prog};

impl<'a> Build<'a> {
    /// The kernel of a region write ([`Tail::StoreMapped`]) with `bool` outputs when the region is
    /// made of runs of consecutive elements of the base (`p.run` elements; the first element of
    /// run `r` is `view(r * p.run)`; a run spans at most `p.words` words of the base). The
    /// invocations are the 32 bits of every word a run spans, 32 neighbours to a word: the bit of
    /// base element `at` computes the element `i` of the region that goes there (if the run holds
    /// `at`: otherwise the invocation only takes part in packing, as a bit nobody writes), so the
    /// 32 neighbours build the whole word in registers (a ballot, or an OR in workgroup memory),
    /// as [`Build::packed`] does, and the word is stored as it is if all 32 bits belong to the
    /// run. The words at the ends of a run, shared with elements that the write leaves alone (and
    /// with the neighbouring runs), only change the bits of the run.
    pub(super) fn runs(&self, fb: &mut FnBuilder<'_>) {
        debug_assert!(self.wg.is_multiple_of(32));
        let key = self.key;
        let (wg, ballot_words) = (self.wg, self.tuning.subgroup32);
        let words = wg / 32;
        let Some(view) = self.env.mapped_view(key.tail) else {
            self.env.fail(fb, "runs are for region writes");
            return;
        };
        let bits = self.bit_outputs();
        let gid = fb.builtin(BuiltinVar::GlobalInvocationId);
        let lid = fb.builtin(BuiltinVar::LocalInvocationId);
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let lane = ballot_words.then(|| fb.builtin(BuiltinVar::SubgroupInvocationId));
        let (gx, gy, lx, nx) = (fb.field(gid, 0, KirType::U32), fb.field(gid, 1, KirType::U32), fb.field(lid, 0, KirType::U32), fb.field(nwg, 0, KirType::U32));
        let g = fb.let_val("g", gx + gy * nx * lu(fb, wg));
        let slot = fb.let_val("slot", g >> lu(fb, 5));
        let bit = fb.let_val("bit", g & lu(fb, 31));
        let (run_len, run_words) = (self.env.named(fb, "run"), self.env.named(fb, "words"));
        let run = fb.let_val("run", slot / run_words);
        let start = fb.call(view, &[run * run_len], KirType::U32);
        let rb = fb.let_val("rb", start);
        let wd = fb.let_val("wd", (rb >> lu(fb, 5)) + (slot - run * run_words));
        let element = fb.let_val("element", (wd << lu(fb, 5)) + bit);
        let ok = fb.and(fb.and(fb.lt(g, fb.grid_size(0)), fb.ge(element, rb)), fb.lt(element - rb, run_len));
        let ok = fb.let_val("ok", ok);
        let i = fb.let_val("i", run * run_len + (element - rb));
        // The shared arrays: `luma_valid`, then the words of the `bool` outputs.
        let valid = (!ballot_words).then(|| self.shared[0]);
        if let Some(valid) = valid {
            let first = fb.lt(lx, lu(fb, words));
            fb.if_then(first, |b| b.atomic_store(shared_target(valid, lx), lu(b, 0)));
            for n in 0..bits.len() {
                let shared = self.shared[1 + n];
                let first = fb.lt(lx, lu(fb, words));
                fb.if_then(first, |b| b.atomic_store(shared_target(shared, lx), lu(b, 0)));
            }
            fb.barrier(BarrierScope::Workgroup);
        }
        let vars: Vec<(usize, LocalId)> = bits.iter().map(|&j| (j, fb.var_decl(&format!("b{j}"), KirType::U32, Some(lu(fb, 0))))).collect();
        fb.if_then(ok, |b| {
            let index = self.global(b, i);
            let prog = self.program(b, i, index);
            for (j, &at) in self.outputs.iter().enumerate() {
                let value = self.value(b, &prog, at);
                match vars.iter().find(|&&(bit, _)| bit == j) {
                    Some(&(_, local)) => b.assign_var(local, value),
                    None => {
                        let o = b.call(view, &[i], KirType::U32);
                        self.env.store(b, self.out_elem(at), self.env.outs[j], o, value);
                    }
                }
            }
        });
        if let Some(lane) = lane {
            let m = ballot(fb, ok);
            let m = fb.let_val("m", m);
            for &(j, local) in &vars {
                let bit_set = fb.ne(fb.read_var(local), lu(fb, 0));
                let word = ballot(fb, bit_set);
                let word = fb.let_val(&format!("v{j}"), word);
                let writes = fb.and(fb.eq(lane, lu(fb, 0)), fb.ne(m, lu(fb, 0)));
                fb.if_then(writes, |b| self.store_word(b, j, word, wd, m));
            }
        } else if let Some(valid) = valid {
            for (n, &(_, local)) in vars.iter().enumerate() {
                let shared = self.shared[1 + n];
                let shifted = fb.read_var(local) << bit;
                fb.atomic_rmw(None, IrAtomicOp::Or, ScalarTy::U32, shared_target(shared, lx >> lu(fb, 5)), shifted);
            }
            let mine = fb.select(ok, lu(fb, 1) << bit, lu(fb, 0));
            fb.atomic_rmw(None, IrAtomicOp::Or, ScalarTy::U32, shared_target(valid, lx >> lu(fb, 5)), mine);
            fb.barrier(BarrierScope::Workgroup);
            let first = fb.lt(lx, lu(fb, words));
            fb.if_then(first, |b| {
                let m = b.atomic_load(shared_target(valid, lx), ScalarTy::U32);
                let m = b.let_val("m", m);
                let any = b.ne(m, lu(b, 0));
                b.if_then(any, |b| {
                    let s = b.let_val("s", ((g - lx) >> lu(b, 5)) + lx);
                    let r = b.let_val("r", s / run_words);
                    let first_word = b.call(view, &[r * run_len], KirType::U32);
                    let wd = b.let_val("wd", (first_word >> lu(b, 5)) + (s - r * run_words));
                    for (n, &(j, _)) in vars.iter().enumerate() {
                        let v = b.atomic_load(shared_target(self.shared[1 + n], lx), ScalarTy::U32);
                        let v = b.let_val("v", v);
                        self.store_word(b, j, v, wd, m);
                    }
                });
            });
        }
    }

    /// The kernel of a key with its sub-programs staged as `tile` says, running one workgroup per
    /// tile of the array.
    pub(super) fn tiled(&self, fb: &mut FnBuilder<'_>) {
        let key = self.key;
        let Some(tile) = &key.tile else { return };
        let env = &self.env;
        let (tx, ty) = tile.tile;
        let region = |j: usize| (tx + 2 * tile.need[j].0, ty + 2 * tile.need[j].1);
        // The extents are literals, or words of the uniform.
        let (one_d, w, h, tiles_x) = match tile.slots {
            Some(slots) => (slots.one_d, env.scalar(fb, slots.base), env.scalar(fb, slots.base + 1), env.scalar(fb, slots.base + 2)),
            None => (tile.dims.1 == 1, lu(fb, tile.dims.0), lu(fb, tile.dims.1), lu(fb, tile.dims.0.div_ceil(tx))),
        };
        let lid = fb.builtin(BuiltinVar::LocalInvocationIndex);
        let wid = fb.builtin(BuiltinVar::WorkgroupId);
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let (wx, wy, nx) = (fb.field(wid, 0, KirType::U32), fb.field(wid, 1, KirType::U32), fb.field(nwg, 0, KirType::U32));
        let g = fb.let_val("g", wx + wy * nx);
        let tile_x = fb.let_val("tile_x", (g % tiles_x) * lu(fb, tx));
        let tile_y = fb.let_val("tile_y", (g / tiles_x) * lu(fb, ty));
        for (k, instrs) in key.subs.iter().enumerate() {
            let ((nx, ny), (lw, lh)) = (tile.need[k], region(k));
            let last = instrs.len().saturating_sub(1);
            let shared = self.shared[k];
            for_cells(fb, lid, lw * lh, |b, e| {
                let lx = b.let_val("lx", b.convert(u_rem(b, e, lw), KirType::I32) - li(b, nx as i32));
                let ly = b.let_val("ly", b.convert(u_div(b, e, lw), KirType::I32) - li(b, ny as i32));
                // Cell (lx, ly) relative to the tile origin, as a global element.
                let across = env.wrap(b, b.convert(tile_x, KirType::I32) + lx, w);
                let element = if one_d { across } else { across + env.wrap(b, b.convert(tile_y, KirType::I32) + ly, h) * w };
                let i = b.let_val("i", element);
                let index = self.global(b, i);
                let staged = |at: usize, instr: &Instr, fb: &FnBuilder<'_>| self.tile_read(fb, tile, k + 1, at, instr, lx, ly, one_d);
                let frame = env.body_with(b, instrs, &key.input_tys, i, index, false, false, None, &staged);
                let value = match frame.t(last) {
                    Some(value) => value,
                    None => env.fail(b, "a staged sub-program without instructions"),
                };
                b.shared_store(shared, e, value);
            });
            fb.barrier(BarrierScope::Workgroup);
        }
        for_cells(fb, lid, tx * ty, |b, e| {
            let lx_word = b.let_val("lx_word", u_rem(b, e, tx));
            let lx = b.let_val("lx", b.convert(lx_word, KirType::I32));
            let ly_word = b.let_val("ly_word", u_div(b, e, tx));
            let ly = b.let_val("ly", b.convert(ly_word, KirType::I32));
            let x = b.let_val("x", tile_x + lx_word);
            let y = b.let_val("y", tile_y + ly_word);
            let inside = b.and(b.lt(x, w), b.lt(y, h));
            b.if_then(inside, |b| {
                let i = b.let_val("i", x + y * w);
                let index = self.global(b, i);
                let staged = |at: usize, instr: &Instr, fb: &FnBuilder<'_>| self.tile_read(fb, tile, 0, at, instr, lx, ly, one_d);
                let frame = env.body_with(b, &key.instrs, &key.input_tys, i, index, false, true, None, &staged);
                self.emit_stores(b, &Prog { frame, map: None }, i);
            });
        });
    }

    /// The value of instruction `at` of program `p` (0 = main, `1 + k` = `subs[k]`) of a tiled
    /// kernel if it is the read of a staged sub-program: the cell of its region at `(lx, ly)`
    /// plus the baked offset.
    #[allow(clippy::too_many_arguments)]
    fn tile_read(&self, fb: &FnBuilder<'_>, tile: &Tile, p: usize, at: usize, instr: &Instr, lx: Val, ly: Val, one_d: bool) -> Option<Val> {
        let (ox, oy) = tile.offsets.get(p)?.get(at).copied().flatten()?;
        let Ref::Sub(j) = instr.args[0] else { return None };
        let j = j as usize;
        let (nx, ny) = tile.need[j];
        let lw = tile.tile.0 + 2 * nx;
        let delta = (ox + nx as i32) + if one_d { 0 } else { (oy + ny as i32) * (lw as i32) };
        let base = if one_d { lx } else { lx + ly * li(fb, lw as i32) };
        let index = fb.bitcast(if delta == 0 { base } else { base + li(fb, delta) }, KirType::U32);
        Some(fb.shared_load(*self.shared.get(j)?, index))
    }

    /// The kernel of a key with its sub-programs staged as `staging` says: one workgroup per tile
    /// of output cells. Every level of staged sub-programs fills its workgroup-memory arrays
    /// (each cell of its region, strided over the invocations; `programs.groups` are the lowered
    /// bodies) before a barrier, then the main program reads them.
    pub(super) fn staged(&self, fb: &mut FnBuilder<'_>) {
        let key = self.key;
        let (Some(Lowered::Staged(programs)), Some(staging)) = (self.lowered, &key.staging) else { return };
        let env = &self.env;
        let [tx, ty] = staging.tile;
        // The extents are literals, or words of the uniform.
        let (w, h, tiles_x) = match staging.slots {
            Some(slots) => (env.scalar(fb, slots.base), env.scalar(fb, slots.base + 1), env.scalar(fb, slots.base + 2)),
            None => (lu(fb, staging.dims[0]), lu(fb, staging.dims[1]), lu(fb, staging.dims[0].div_ceil(tx))),
        };
        let lid = fb.builtin(BuiltinVar::LocalInvocationIndex);
        let wid = fb.builtin(BuiltinVar::WorkgroupId);
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let (wx, wy, nx) = (fb.field(wid, 0, KirType::U32), fb.field(wid, 1, KirType::U32), fb.field(nwg, 0, KirType::U32));
        let g = fb.let_val("g", wx + wy * nx);
        let tile_x = fb.let_val("tile_x", (g % tiles_x) * lu(fb, tx));
        let tile_y = fb.let_val("tile_y", (g / tiles_x) * lu(fb, ty));
        for level in staging.levels.windows(2) {
            for group in programs.groups.iter().filter(|group| {
                group.members.first().is_some_and(|&first| (level[0] as usize..level[1] as usize).contains(&first))
            }) {
                let Some(&first) = group.members.first() else { continue };
                let Some(entry) = staging.subs.get(first) else { continue };
                let (dw_i, dh_i, dw_u) = match staging.slots {
                    Some(slots) => {
                        let at = slots.sub(first);
                        let width = env.scalar(fb, at);
                        (fb.bitcast(width, KirType::I32), fb.bitcast(env.scalar(fb, at + 1), KirType::I32), width)
                    }
                    None => (li(fb, entry.dims[0] as i32), li(fb, entry.dims[1] as i32), lu(fb, entry.dims[0])),
                };
                let rw = entry.width();
                for_cells(fb, lid, entry.cells(), |b, e| {
                    let lx = b.let_val("lx", b.convert(u_rem(b, e, rw), KirType::I32) + li(b, entry.lo[0]));
                    let ly = b.let_val("ly", b.convert(u_div(b, e, rw), KirType::I32) + li(b, entry.lo[1]));
                    let x = b.let_val("x", b.convert(tile_x, KirType::I32) + lx);
                    let y = b.let_val("y", b.convert(tile_y, KirType::I32) + ly);
                    let zero = li(b, 0);
                    let inside = b.and(b.and(b.ge(x, zero), b.lt(x, dw_i)), b.and(b.ge(y, zero), b.lt(y, dh_i)));
                    b.if_then(inside, |b| {
                        let i = b.let_val("i", b.bitcast(x, KirType::U32) + b.bitcast(y, KirType::U32) * dw_u);
                        let index = self.global(b, i);
                        let cell = StagedCell { staging, lx, ly, shared: &self.shared_w };
                        let frame = env.lowered_body(b, key, &group.body, i, index, false, Some(&cell), None, &group.values);
                        for (&member, &last) in group.members.iter().zip(&group.values) {
                            let Some(sub) = staging.subs.get(member) else { continue };
                            let Some(shared) = self.shared_w.get(sub.sub as usize).copied().flatten() else { continue };
                            let value = match frame.t(last as usize) {
                                Some(value) => value,
                                None => env.fail(b, "a staged value is not computed"),
                            };
                            b.shared_store(shared, e, value);
                        }
                    });
                });
            }
            fb.barrier(BarrierScope::Workgroup);
        }
        for_cells(fb, lid, tx * ty, |b, e| {
            let lx_word = b.let_val("lx_word", u_rem(b, e, tx));
            let lx = b.let_val("lx", b.convert(lx_word, KirType::I32));
            let ly_word = b.let_val("ly_word", u_div(b, e, tx));
            let ly = b.let_val("ly", b.convert(ly_word, KirType::I32));
            let x = b.let_val("x", tile_x + lx_word);
            let y = b.let_val("y", tile_y + ly_word);
            let inside = b.and(b.lt(x, w), b.lt(y, h));
            b.if_then(inside, |b| {
                let i = b.let_val("i", x + y * w);
                let index = self.global(b, i);
                let cell = StagedCell { staging, lx, ly, shared: &self.shared_w };
                let frame = env.lowered_body(b, key, &programs.main, i, index, true, Some(&cell), None, &[]);
                self.emit_stores(b, &Prog { frame, map: Some(&programs.main) }, i);
            });
        });
    }

}
