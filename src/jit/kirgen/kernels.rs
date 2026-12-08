//! The kernels built whole: the store kernel and the register loop.

use luma_core::kir::{
    KernelModule,
    KirType, ModuleBuilder,
};

use crate::error::{LumaError, Result};
use crate::gpu::lower::finish;
use crate::tuning::Tuning;

use crate::jit::codegen::{direct, generates, reads_scalars, views_of, views_of_inlined};
use crate::jit::inline::{Inlined, Lowered};
use crate::jit::params::{self};
use crate::jit::program::{FusedKey, Instr, Tail, MAX_STRIPS};
use crate::jit::stencil::WORKGROUP;
use crate::jit::ElemTy;

use super::helpers::{Frame, Uni, element_index, lu, read_elem, reg, vec_elem, write_elem};
use super::lower::Lower;
use super::functions::helper_library;
use super::build::{Build, Variant, atomic_scalar};

/// The kernel of the pure tail of `key` (a store, a region write, a scatter, an atomic scatter
/// or a stack), with the workgroup shapes `tuning` gives. `segment_len` (a power of two) is the
/// elements per segment of the arrays the segmented variant (`key.spans` not empty) runs on.
/// `lowered` is the lowering of `key` (see `jit::inline`) if it [`inlines`](FusedKey::inlines):
/// the body then computes every sub-program at the indices it is read at, and no `sub{k}`
/// functions exist; for a [`Lowered::Staged`] key (`key.staging` set) the staged sub-programs are
/// computed into workgroup memory instead.
pub(in crate::jit) fn store_module(key: &FusedKey, tuning: &Tuning, segment_len: u32, lowered: Option<&Lowered>) -> Result<KernelModule> {
    let inlined = match lowered {
        Some(Lowered::Plain(inlined)) => Some(inlined),
        Some(Lowered::Staged(programs)) => Some(&programs.main),
        None => None,
    };
    let wg = tuning.elementwise_workgroup;
    let segmented = !key.spans.is_empty();
    let slots = |k: usize| key.spans.get(k).map_or(0, |span| span.slots());
    let ghost = |k: usize| key.spans.get(k).is_some_and(|span| span.is_ghost());
    // A product reads its operands at their own element indices: nothing is relative to a segment.
    let based = generates(key) && !segmented;
    let uniform = (!key.scalar_tys.is_empty() && reads_scalars(key)) || segmented || based || key.runs;
    let outputs: Vec<usize> = match key.tail {
        Tail::Store | Tail::StoreMapped(_) | Tail::ParamStoreMapped { .. } => key.outputs.iter().map(|&at| at as usize).collect(),
        Tail::Scatter { .. } | Tail::ParamScatter { .. } | Tail::ScatterAdd { .. } | Tail::Stack { .. } | Tail::ParamStack { .. } => {
            key.outputs.iter().take(1).map(|&at| at as usize).collect()
        }
        _ => return Err(LumaError::Gpu(format!("the tail {:?} is not a store kernel", key.tail))),
    };
    let out_elem = |at: usize| key.instrs.get(at).map_or(ElemTy::F32, |instr| instr.op.out_ty());

    let views = match lowered {
        Some(Lowered::Plain(inlined)) => views_of_inlined(key, &[inlined]),
        Some(Lowered::Staged(programs)) => views_of_inlined(key, &programs.bodies().collect::<Vec<_>>()),
        None => views_of(key),
    };
    let mut pviews = if key.params.is_some() {
        let bodies: Vec<&Inlined> = match lowered {
            Some(Lowered::Plain(inlined)) => vec![inlined],
            Some(Lowered::Staged(programs)) => programs.bodies().collect(),
            None => Vec::new(),
        };
        params::views_used(key, &bodies)
    } else {
        Vec::new()
    };
    let programs: Vec<&[Instr]> = std::iter::once(key.instrs.as_slice()).chain(key.subs.iter().map(Vec::as_slice)).collect();
    let lib = helper_library(&programs, tuning, !views.is_empty() || !pviews.is_empty(), key.params.is_some())?;
    // The views of a lowered program are written in place, but for the one a region write goes through.
    if lowered.is_some() {
        pviews.retain(|&(id, _)| matches!(key.tail, Tail::ParamStoreMapped { id: store, .. } if store == id));
    }

    let mut build = Build {
        key,
        tuning,
        lowered,
        inlined,
        env: Lower::new(lib.clone(), &key.in_place),
        outputs,
        segmented,
        based,
        wg,
        shared: Vec::new(),
        shared_w: Vec::new(),
    };
    let size = match build.variant() {
        Variant::Tiled | Variant::Staged => WORKGROUP,
        _ => wg,
    };
    let mut mb = ModuleBuilder::new(key.label(), "main", [size, 1, 1]);

    // The bindings, in the order of the arguments of the launch.
    build.env.plain_words = build.variant() == Variant::Words;
    for (j, &at) in build.outputs.iter().enumerate() {
        // An atomic scatter binds its target as atomics.
        let elem = match key.tail {
            Tail::ScatterAdd { .. } => KirType::Atomic(atomic_scalar(out_elem(at))),
            _ if build.env.plain_words && out_elem(at).is_small() => KirType::U32,
            _ if key.vec > 1 => vec_elem(out_elem(at)),
            _ => write_elem(out_elem(at)),
        };
        build.env.outs.push(mb.add_storage_read_write(&format!("out{j}"), elem));
    }
    for (k, &ty) in key.input_tys.iter().enumerate() {
        build.env.ins.push(None);
        build.env.segs.push(Vec::new());
        build.env.ghosts.push(None);
        if key.in_place.iter().any(|&(paired, _)| paired == k as u32) {
            continue;
        }
        if !segmented || direct(&key.instrs, k as u32) || ghost(k) {
            let elem = if key.vec > 1 { vec_elem(ty) } else { read_elem(ty) };
            build.env.ins[k] = Some(mb.add_storage_read(&format!("in{k}"), elem));
        }
        for s in 0..slots(k) {
            let binding = mb.add_storage_read(&format!("in{k}_{s}"), read_elem(ty));
            build.env.segs[k].push(binding);
        }
        // A ghost input: the window above, then the buffer of the strips beside it.
        if ghost(k) {
            build.env.ghosts[k] = Some(mb.add_storage_read(&format!("in{k}_g"), read_elem(ty)));
        }
    }
    if uniform {
        let mut fields: Vec<(String, KirType)> = Vec::new();
        if segmented {
            fields.push(("base".to_owned(), KirType::U32));
            fields.push(("total".to_owned(), KirType::U32));
            for k in 0..key.input_tys.len() {
                for s in 0..slots(k) {
                    fields.push((format!("c{k}_{s}"), KirType::U32));
                }
                if ghost(k) {
                    // The window, then the strips of the ghost buffer: first element, length, position in the buffer.
                    fields.push((format!("w{k}_lo"), KirType::U32));
                    fields.push((format!("w{k}_len"), KirType::U32));
                    for s in 0..MAX_STRIPS {
                        for part in ["lo", "len", "at"] {
                            fields.push((format!("g{k}_{s}_{part}"), KirType::U32));
                        }
                    }
                }
            }
        } else if based {
            fields.push(("base".to_owned(), KirType::U32));
        }
        if key.runs {
            fields.push(("run".to_owned(), KirType::U32));
            fields.push(("words".to_owned(), KirType::U32));
        }
        for (k, &ty) in key.scalar_tys.iter().enumerate() {
            fields.push((format!("s{k}"), reg(ty)));
        }
        let uni = Uni::declare(&mut mb, fields);
        build.env.set_uniform(uni);
    }

    build.env.declare_functions(&mut mb, key, &views, &pviews, segmented.then_some(segment_len), key.tile.is_none() && lowered.is_none());
    if let Variant::Tiled = build.variant()
        && let Some(tile) = &key.tile
    {
        build.env.declare_wrap(&mut mb, tile.slots.map_or_else(|| tile.fits(), |slots| slots.small));
    }
    build.declare_shared(&mut mb);
    {
        let mut fb = mb.entry_builder();
        build.entry(&mut fb);
        fb.finish();
    }
    if let Some(message) = build.env.error() {
        return Err(LumaError::Gpu(format!("{}: {message}", key.label())));
    }
    Ok(finish(mb, lib.as_deref()))
}

/// A kernel running `p.steps` iterations of the store program `key` per element, with the state
/// in registers. `states[k]` is the state that input `k` reads (`None`: a loop-invariant
/// input). Bindings: one output and one initial value per state, the invariant inputs, `p`.
pub(in crate::jit) fn loop_module(key: &FusedKey, states: &[Option<usize>], tuning: &Tuning) -> Result<KernelModule> {
    let wg = tuning.elementwise_workgroup;
    let count = key.outputs.len();
    // The type of the states (`run_loop_fused` checked that they agree).
    let state_elem = key.outputs.first().and_then(|&at| key.instrs.get(at as usize)).map_or(ElemTy::F32, |instr| instr.op.out_ty());
    // The tests of the class of a value come with the double-float library.
    let lib = helper_library(&[key.instrs.as_slice()], tuning, false, false)?;
    let label = format!("Loop{}", key.label().trim_start_matches("Fused"));
    let mut mb = ModuleBuilder::new(label, "main", [wg, 1, 1]);
    let mut env = Lower::new(lib.clone(), &[]);
    let inits: Vec<u32>;
    {
        for j in 0..count {
            env.outs.push(mb.add_storage_read_write(&format!("out{j}"), write_elem(state_elem)));
        }
        inits = (0..count).map(|j| mb.add_storage_read(&format!("init{j}"), reg(state_elem))).collect();
        for (k, &ty) in key.input_tys.iter().enumerate() {
            let binding = states.get(k).copied().flatten().is_none().then(|| mb.add_storage_read(&format!("in{k}"), read_elem(ty)));
            env.ins.push(binding);
        }
        let mut fields: Vec<(String, KirType)> = vec![("steps".to_owned(), KirType::U32)];
        for (k, &ty) in key.scalar_tys.iter().enumerate() {
            fields.push((format!("s{k}"), reg(ty)));
        }
        let uni = Uni::declare(&mut mb, fields);
        env.set_uniform(uni);
    }
    {
        let mut fb = mb.entry_builder();
        let i = element_index(&mut fb, wg);
        let size = fb.grid_size(0);
        let outside = fb.ge(i, size);
        fb.if_then(outside, |b| b.ret(None));
        let mut locals = Vec::with_capacity(count);
        for (j, &init) in inits.iter().enumerate() {
            let value = env.load_in(&mut fb, state_elem, init, i);
            locals.push(fb.var_decl(&format!("s{j}"), reg(state_elem), Some(value)));
        }
        let mut frame = Frame::with_len(key.instrs.len());
        for (k, &ty) in key.input_tys.iter().enumerate() {
            if states.get(k).copied().flatten().is_none() && direct(&key.instrs, k as u32) {
                let value = env.input_load(&mut fb, ty, k as u32, i, true);
                let value = fb.let_val(&format!("a{k}"), value);
                frame.a.insert((k as u32, 0), value);
            }
        }
        let steps = env.named(&fb, "steps");
        let (zero, one) = (lu(&fb, 0), lu(&fb, 1));
        let env_ref = &env;
        fb.for_range("step", zero, steps, one, |b, _| {
            let mut frame = frame;
            for (k, state) in states.iter().enumerate() {
                if let Some(j) = state {
                    let value = b.read_var(locals[*j]);
                    let value = b.let_val(&format!("a{k}"), value);
                    frame.a.insert((k as u32, 0), value);
                }
            }
            for (k, instr) in key.instrs.iter().enumerate() {
                env_ref.bind_instr(b, &mut frame, k, instr, i, false, true, None);
            }
            for (j, &at) in key.outputs.iter().enumerate() {
                if let Some(value) = frame.t(at as usize) {
                    b.assign_var(locals[j], value);
                }
            }
        });
        for (j, &local) in locals.iter().enumerate() {
            let value = fb.read_var(local);
            env.store(&mut fb, state_elem, env.outs[j], i, value);
        }
        fb.finish();
    }
    if let Some(message) = env.error() {
        return Err(LumaError::Gpu(format!("loop kernel: {message}")));
    }
    Ok(finish(mb, lib.as_deref()))
}
