//! The layouts of the store kernel: plain, vector, word-wise, privatised scatter, staged and packed.

use luma_core::kir::{
    BarrierScope, BuiltinVar, FnBuilder, IrAtomicOp, IrBinOp,
    KirType, LocalId, ScalarTy, Val,
};

use crate::jit::program::{AtomicOp, Tail};
use crate::jit::ElemTy;

use super::helpers::{ballot, element_index, lf, li, lu, shared_target, storage_target, vec_elem};
use super::build::{Build, PRIVATE_COPIES_BYTES, PRIVATE_UNROLL, Prog, atomic_op, atomic_scalar, seed_bits};

impl<'a> Build<'a> {
    /// The plain store kernel: one element per invocation, or `key.coarsen` elements spaced by
    /// the number of invocations of the launch (see `jit::coarsen`): the elements of one warp stay
    /// contiguous, and the loads of all of them are issued before the first store.
    pub(super) fn plain(&self, fb: &mut FnBuilder<'_>) {
        let i = element_index(fb, self.wg);
        self.guard(fb, i);
        let index = self.global(fb, i);
        let prog = self.program(fb, i, index);
        let c = self.key.coarsen;
        if c <= 1 {
            self.emit_stores(fb, &prog, i);
            return;
        }
        debug_assert!(crate::jit::coarsen::coarsenable(self.key), "a coarsened kernel of a variant that cannot be");
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let (nx, ny) = (fb.field(nwg, 0, KirType::U32), fb.field(nwg, 1, KirType::U32));
        let stride = fb.let_val("stride", nx * ny * lu(fb, self.wg));
        let last = fb.grid_size(0) - lu(fb, 1);
        let mut rest = Vec::with_capacity(c as usize - 1);
        for k in 1..u32::from(c) {
            let e = fb.let_val("e", i + stride * lu(fb, k));
            let inside = fb.let_val("ok", fb.lt(e, fb.grid_size(0)));
            // Elements past the end read the last one, so that the loads need no branch; their
            // stores are skipped.
            let at = fb.let_val("ec", fb.select(inside, e, last));
            let index = self.global(fb, at);
            rest.push((e, inside, self.program(fb, at, index)));
        }
        self.emit_stores(fb, &prog, i);
        for (e, inside, prog) in &rest {
            fb.if_then(*inside, |b| self.emit_stores(b, prog, *e));
        }
    }

    /// The vector variant of the plain store kernel (see `coarsen::vectorizable`): every array is bound as `vec4`s, and invocation `w`
    /// computes `key.coarsen` groups of 4 adjacent elements, group `k` being `w + k * stride` (a grid-stride layout at the granularity of
    /// groups, so that the 32 invocations of a warp read 512 contiguous bytes with one instruction): one 16-byte load of each input
    /// per group, the program written out once per lane, and one 16-byte store of each output. All the loads come before the first
    /// store. The arithmetic of every element is that of the scalar kernel, so the results are bit-identical.
    pub(super) fn vector(&self, fb: &mut FnBuilder<'_>) {
        let (key, env) = (self.key, &self.env);
        let w = element_index(fb, self.wg);
        let groups = fb.let_val("groups", fb.grid_size(0) >> lu(fb, 2));
        let outside = fb.ge(w, groups);
        fb.if_then(outside, |b| b.ret(None));
        let c = u32::from(key.coarsen.max(1));
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let (nx, ny) = (fb.field(nwg, 0, KirType::U32), fb.field(nwg, 1, KirType::U32));
        let stride = fb.let_val("stride", nx * ny * lu(fb, self.wg));
        let last = groups - lu(fb, 1);
        // Per group: its index, whether it is inside the array, and the program at each lane.
        let mut done: Vec<(Val, Option<Val>, Vec<Prog<'a>>)> = Vec::with_capacity(c as usize);
        for k in 0..c {
            let (g, inside, at) = if k == 0 {
                (w, None, w)
            } else {
                let g = fb.let_val("g", w + stride * lu(fb, k));
                let inside = fb.let_val("ok", fb.lt(g, groups));
                // Groups past the end read the last one, so that the loads need no branch; their stores are skipped.
                (g, Some(inside), fb.let_val("gc", fb.select(inside, g, last)))
            };
            let mut ins = vec![None; key.input_tys.len()];
            for (k_in, slot) in ins.iter_mut().enumerate() {
                if let Some(binding) = env.ins[k_in] {
                    *slot = Some(fb.let_val(&format!("v{k_in}"), fb.load(binding, at)));
                }
            }
            let mut outs = vec![None; env.outs.len()];
            for &(_, j) in &key.in_place {
                outs[j as usize] = Some(fb.let_val(&format!("o{j}"), fb.load(env.outs[j as usize], at)));
            }
            *env.vec_ins.borrow_mut() = ins;
            *env.vec_outs.borrow_mut() = outs;
            let mut lanes = Vec::with_capacity(4);
            for lane in 0..4 {
                env.vec_lane.set(Some(lane));
                let e = fb.let_val("e", (at << lu(fb, 2)) + lu(fb, lane));
                let index = self.global(fb, e);
                lanes.push(self.program(fb, e, index));
            }
            env.vec_lane.set(None);
            done.push((g, inside, lanes));
        }
        for (g, inside, lanes) in &done {
            for (j, &at) in self.outputs.iter().enumerate() {
                let ty = self.out_elem(at);
                let parts: Vec<Val> = lanes.iter().map(|prog| self.value(fb, prog, at)).collect();
                let value = fb.compose(vec_elem(ty), &parts);
                match inside {
                    None => fb.store(env.outs[j], *g, value),
                    Some(inside) => fb.if_then(*inside, |b| b.store(env.outs[j], *g, value)),
                }
            }
        }
    }

    /// A store kernel with 8-bit or 16-bit integer outputs: invocation `w` computes the
    /// `key.pack_factor()` consecutive elements `w * p ..` that make up whole words of every such
    /// output and writes the words itself, so no two invocations write one word (the elements
    /// past the end of the array contribute zeros, so the unused bytes of the last word are 0).
    /// The other outputs are stored element by element. The program is written out once per
    /// element, with all the loads before the first store, like a coarsened kernel's.
    pub(super) fn words(&self, fb: &mut FnBuilder<'_>) {
        let p = self.key.pack_factor();
        let w = element_index(fb, self.wg);
        let size = fb.grid_size(0);
        let first = fb.let_val("first", w * lu(fb, p));
        let outside = fb.ge(first, size);
        fb.if_then(outside, |b| b.ret(None));
        let last = size - lu(fb, 1);
        let mut elems = Vec::with_capacity(p as usize);
        for k in 0..p {
            let e = fb.let_val("e", first + lu(fb, k));
            if k == 0 {
                let index = self.global(fb, e);
                elems.push((e, None, self.program(fb, e, index)));
            } else {
                let inside = fb.let_val("ok", fb.lt(e, size));
                // Elements past the end read the last one, so that the loads need no branch.
                let at = fb.let_val("ec", fb.select(inside, e, last));
                let index = self.global(fb, at);
                elems.push((e, Some(inside), self.program(fb, at, index)));
            }
        }
        for (j, &at) in self.outputs.iter().enumerate() {
            let ty = self.out_elem(at);
            let out = self.env.outs[j];
            if !ty.is_small() {
                for (e, inside, prog) in &elems {
                    let value = self.value(fb, prog, at);
                    match inside {
                        None => self.env.store(fb, ty, out, *e, value),
                        Some(inside) => fb.if_then(*inside, |b| self.env.store(b, ty, out, *e, value)),
                    }
                }
                continue;
            }
            let bits = ty.small_bits();
            let per = 32 / bits;
            for m in 0..p / per {
                let mut word = lu(fb, 0);
                for t in 0..per {
                    let (_, inside, prog) = &elems[(m * per + t) as usize];
                    let field = self.env.field_bits(fb, ty, self.value(fb, prog, at));
                    let field = if t == 0 { field } else { field << lu(fb, bits * t) };
                    let field = match inside {
                        None => field,
                        Some(inside) => fb.select(*inside, field, lu(fb, 0)),
                    };
                    word = word | field;
                }
                let word = fb.let_val("word", word);
                let index = w * lu(fb, p / per) + lu(fb, m);
                match &elems[(m * per) as usize].1 {
                    None => fb.store(out, index, word),
                    Some(inside) => fb.if_then(*inside, |b| b.store(out, index, word)),
                }
            }
        }
    }

    /// Private copies of the accumulators of an `f32` add scatter: one per warp (a power of two)
    /// while they fit the budget, so the warps of a workgroup stop contending on the same words.
    pub(super) fn private_copies(&self) -> u32 {
        let Tail::ScatterAdd { len, op, .. } = self.key.tail else { return 1 };
        let ty = self.outputs.first().map_or(ElemTy::F32, |&at| self.out_elem(at));
        if !(self.tuning.subgroup32 && ty == ElemTy::F32 && op == AtomicOp::Add) {
            return 1;
        }
        let budget = PRIVATE_COPIES_BYTES.min(self.tuning.workgroup_storage);
        let bins = (len as usize).next_multiple_of(self.wg as usize) as u32;
        let mut copies = (self.wg / 32).max(1).next_power_of_two().min(self.wg / 32).max(1);
        while copies > 1 && bins.saturating_mul(copies).saturating_mul(4) > budget {
            copies /= 2;
        }
        copies
    }

    /// An atomic scatter whose workgroups first accumulate into workgroup memory (the target is
    /// small next to the number of elements) and merge it into the buffer once.
    pub(super) fn scatter_private(&self, fb: &mut FnBuilder<'_>) {
        let key = self.key;
        let (wg, acc) = (self.wg, self.shared.first().copied().unwrap_or(0));
        let Tail::ScatterAdd { len, op, .. } = key.tail else { return };
        let (stored, slot) = (key.outputs.first().copied().unwrap_or(0), key.outputs.get(1).copied().unwrap_or(0));
        let ty = self.out_elem(self.outputs.first().copied().unwrap_or(0));
        let bins = (len as usize).next_multiple_of(wg as usize) as u32;
        let copies = self.private_copies();
        let seed = seed_bits(ty, op);
        let scalar = atomic_scalar(ty);
        let literal = move |fb: &FnBuilder<'_>, bits: u32| match scalar {
            ScalarTy::F32 => lf(fb, f32::from_bits(bits)),
            ScalarTy::I32 => li(fb, bits as i32),
            _ => lu(fb, bits),
        };
        let lid = fb.builtin(BuiltinVar::LocalInvocationId);
        let wid = fb.builtin(BuiltinVar::WorkgroupId);
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let lx = fb.field(lid, 0, KirType::U32);
        let (wx, wy, nx, ny) = (fb.field(wid, 0, KirType::U32), fb.field(wid, 1, KirType::U32), fb.field(nwg, 0, KirType::U32), fb.field(nwg, 1, KirType::U32));
        let group = fb.let_val("group", wx + wy * nx);
        let copy_base = if copies > 1 { fb.let_val("cb", ((lx >> lu(fb, 5)) & lu(fb, copies - 1)) * lu(fb, bins)) } else { lu(fb, 0) };
        fb.for_range("b", lx, lu(fb, bins * copies), lu(fb, wg), |b, bin| {
            let seed = literal(b, seed);
            b.atomic_store(shared_target(acc, bin), seed);
        });
        fb.barrier(BarrierScope::Workgroup);
        let (start, size, step) = (group * lu(fb, wg) + lx, fb.grid_size(0), nx * ny * lu(fb, wg));
        let last = size - lu(fb, 1);
        let unroll = if scalar == ScalarTy::F32 { 1 } else { PRIVATE_UNROLL };
        fb.for_range("i", start, size, step * lu(fb, unroll), |b, i| {
            // The loads of all the elements come before the first atomic; elements past the end
            // read the last one (no branch around the loads) and add nothing.
            let mut elements = Vec::with_capacity(unroll as usize);
            for k in 0..unroll {
                let e = if k == 0 { i } else { b.let_val("e", i + step * lu(b, k)) };
                let at = if k == 0 { e } else { b.let_val("ec", b.select(b.lt(e, size), e, last)) };
                let index = self.global(b, at);
                let prog = self.program(b, at, index);
                let j = self.value(b, &prog, slot as usize);
                let value = self.value(b, &prog, stored as usize);
                let j = b.let_val("j", j);
                let value = b.let_val("v", value);
                elements.push((e, j, value));
            }
            for (e, j, value) in elements {
                let inside = b.and(b.lt(e, size), b.lt(j, lu(b, len)));
                b.if_then(inside, |b| b.atomic_rmw(None, atomic_op(op), scalar, shared_target(acc, copy_base + j), value));
            }
        });
        fb.barrier(BarrierScope::Workgroup);
        let target = self.env.outs.first().copied().unwrap_or(0);
        fb.for_range("b", lx, lu(fb, len), lu(fb, wg), |b, bin| {
            let a = b.atomic_load(shared_target(acc, bin), scalar);
            let a = b.let_val("a", a);
            let bits = if scalar == ScalarTy::U32 { a } else { b.bitcast(a, KirType::U32) };
            let mut touched = b.ne(bits, lu(b, seed));
            let mut a = a;
            for c in 1..copies {
                let x = b.atomic_load(shared_target(acc, bin + lu(b, c * bins)), scalar);
                let x = b.let_val("x", x);
                let xb = b.bitcast(x, KirType::U32);
                touched = b.or(touched, b.ne(xb, lu(b, seed)));
                a = b.let_val("a", a + x);
            }
            b.if_then(touched, |b| b.atomic_rmw(None, atomic_op(op), scalar, storage_target(target, bin), a));
        });
    }

    /// A stack that writes through workgroup memory: each invocation computes its cell's `total`
    /// values into workgroup memory, then the workgroup writes its contiguous stretch of the
    /// result, coalesced.
    pub(super) fn stack_staged(&self, fb: &mut FnBuilder<'_>) {
        let key = self.key;
        let Tail::Stack { total, .. } = key.tail else { return };
        let (wg, stage) = (self.wg, self.shared.first().copied().unwrap_or(0));
        let gid = fb.builtin(BuiltinVar::GlobalInvocationId);
        let lid = fb.builtin(BuiltinVar::LocalInvocationId);
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let (gx, gy, lx, nx) = (fb.field(gid, 0, KirType::U32), fb.field(gid, 1, KirType::U32), fb.field(lid, 0, KirType::U32), fb.field(nwg, 0, KirType::U32));
        let base = fb.let_val("base", gx - lx + gy * nx * lu(fb, wg));
        let i = fb.let_val("i", base + lx);
        let inside = fb.lt(i, fb.grid_size(0));
        fb.if_then(inside, |b| {
            let index = self.global(b, i);
            let prog = self.program(b, i, index);
            for (j, &at) in key.outputs.iter().enumerate() {
                let value = self.value(b, &prog, at as usize);
                b.shared_store(stage, lx * lu(b, total) + lu(b, j as u32), value);
            }
        });
        fb.barrier(BarrierScope::Workgroup);
        let cells = fb.binary(IrBinOp::Min, lu(fb, wg), fb.grid_size(0) - base);
        let cells = fb.let_val("cells", cells);
        let out = self.env.outs.first().copied().unwrap_or(0);
        let end = cells * lu(fb, total);
        fb.for_range("e", lx, end, lu(fb, wg), |b, e| {
            let value = b.shared_load(stage, e);
            b.store(out, base * lu(b, total) + e, value);
        });
    }

    /// A store kernel with `bool` outputs, which are `bits` (the numbers of the outputs): a
    /// workgroup of `wg` invocations (a multiple of 32) owns `wg` consecutive elements, which are
    /// `wg / 32` whole words of every bool output, so it packs the bits it computes and writes
    /// the words itself. The invocations past the end take part (the packing is a barrier, or a
    /// ballot) and contribute false, so the unused bits of the last word are 0. With `ballot`
    /// (the subgroups have exactly 32 invocations, which are consecutive in the workgroup) one
    /// ballot gives a word and its first invocation writes it; otherwise the invocations OR their
    /// bits into workgroup memory and the first `wg / 32` of them write the words after a barrier.
    pub(super) fn packed(&self, fb: &mut FnBuilder<'_>) {
        debug_assert!(self.wg.is_multiple_of(32));
        let (wg, ballot_words) = (self.wg, self.tuning.subgroup32);
        let words = wg / 32;
        let bits = self.bit_outputs();
        let gid = fb.builtin(BuiltinVar::GlobalInvocationId);
        let lid = fb.builtin(BuiltinVar::LocalInvocationId);
        let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
        let lane = ballot_words.then(|| fb.builtin(BuiltinVar::SubgroupInvocationId));
        let (gx, gy, lx, nx) = (fb.field(gid, 0, KirType::U32), fb.field(gid, 1, KirType::U32), fb.field(lid, 0, KirType::U32), fb.field(nwg, 0, KirType::U32));
        let base = fb.let_val("base", gx - lx + gy * nx * lu(fb, wg));
        let i = fb.let_val("i", base + lx);
        let size = fb.grid_size(0);
        if !ballot_words {
            for &shared in self.shared.iter().take(bits.len()) {
                let first = fb.lt(lx, lu(fb, words));
                fb.if_then(first, |b| b.atomic_store(shared_target(shared, lx), lu(b, 0)));
            }
            fb.barrier(BarrierScope::Workgroup);
        }
        let vars: Vec<(usize, LocalId)> = bits.iter().map(|&j| (j, fb.var_decl(&format!("b{j}"), KirType::U32, Some(lu(fb, 0))))).collect();
        let inside = fb.lt(i, size);
        fb.if_then(inside, |b| {
            let index = self.global(b, i);
            let prog = self.program(b, i, index);
            for (j, &at) in self.outputs.iter().enumerate() {
                let value = self.value(b, &prog, at);
                match vars.iter().find(|&&(bit, _)| bit == j) {
                    Some(&(_, local)) => b.assign_var(local, value),
                    None => self.env.store(b, self.out_elem(at), self.env.outs[j], i, value),
                }
            }
        });
        for (n, &(j, local)) in vars.iter().enumerate() {
            let out = self.env.outs[j];
            let bit = fb.read_var(local);
            if let Some(lane) = lane {
                let word = ballot(fb, fb.ne(bit, lu(fb, 0)));
                let word = fb.let_val("m", word);
                let writes = fb.and(fb.eq(lane, lu(fb, 0)), fb.lt(i, size));
                fb.if_then(writes, |b| b.atomic_store(storage_target(out, i >> lu(b, 5)), word));
            } else {
                let shared = self.shared[n];
                let shifted = bit << (lx & lu(fb, 31));
                fb.atomic_rmw(None, IrAtomicOp::Or, ScalarTy::U32, shared_target(shared, lx >> lu(fb, 5)), shifted);
            }
        }
        if !ballot_words {
            fb.barrier(BarrierScope::Workgroup);
            for (n, &(j, _)) in vars.iter().enumerate() {
                let (out, shared) = (self.env.outs[j], self.shared[n]);
                let writes = fb.and(fb.lt(lx, lu(fb, words)), fb.lt(base + lx * lu(fb, 32), size));
                fb.if_then(writes, |b| {
                    let word = b.atomic_load(shared_target(shared, lx), ScalarTy::U32);
                    b.atomic_store(storage_target(out, (base >> lu(b, 5)) + lx), word);
                });
            }
        }
    }

    /// The write of the word `v` of the output `j` into the base word `wd`, `m` being the bits of
    /// the run: a whole word is stored as it is, at the ends of a run an atomic AND clears the
    /// bits the run writes and an atomic OR sets those that are true.
    pub(super) fn store_word(&self, fb: &mut FnBuilder<'_>, j: usize, v: Val, wd: Val, m: Val) {
        let out = self.env.outs[j];
        let target = move || storage_target(out, wd);
        let full = fb.eq(m, lu(fb, 0xFFFF_FFFF));
        fb.if_else(
            full,
            |b| b.atomic_store(target(), v),
            |b| {
                b.atomic_rmw(None, IrAtomicOp::And, ScalarTy::U32, target(), !m);
                let any = b.ne(v, lu(b, 0));
                b.if_then(any, |b| b.atomic_rmw(None, IrAtomicOp::Or, ScalarTy::U32, target(), v));
            },
        );
    }

}
