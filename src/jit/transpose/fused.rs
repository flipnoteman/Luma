//! Fusing an elementwise program with a transposed operand: the plan, its cache and the fused kernel source.

use std::fmt::Write;
use std::sync::{Arc, Mutex};
use std::sync::atomic::Ordering;

use luma_core::KernelTrust;

use crate::kernel;
use crate::array::Storage;
use crate::context::{Context, RawArg};
use crate::error::LumaError;
use crate::gpu::lock;
use crate::gpu::hash::{FxHasher, FxMap};
use crate::kernel::{KernelCore, KernelKey};
use crate::ops::{fold_workgroups, len_u32};
use crate::profile::{Decision, DecisionSite, Verdict};

use super::{Geometry, geometry};
use super::super::{codegen, Edge, ElemTy, OpKind, ShiftKind, ViewMap};
use super::super::program::{FusedKey, Instr, Ref, Tail};

/// Most transposed operands one fused kernel stages in workgroup memory (4.1 KB each: three fit
/// the 16 KB every device offers).
const MAX_TILED: usize = 3;

/// Fewest elements a fused kernel with a transposed operand tiles: below it the generic kernel's
/// strided reads stay in cache, and building the source per launch would cost more than it saves.
const MIN_FUSED_LEN: usize = 1 << 16;

/// Whether registers and buffers of `ty` are one word that is the element itself.
fn is_word(ty: ElemTy) -> bool {
    matches!(ty, ElemTy::F32 | ElemTy::U32 | ElemTy::I32)
}

/// What a launch of a store program that [`plan_fused`] sends to the fused transpose kernel runs.
pub(in super::super) struct FusedPlan {
    program: Arc<Program>,
    /// The words of the uniform: the geometry (see [`source`]), then the scalars of the program.
    params: Vec<u32>,
    tiles: u32,
}

/// The kernel of a [`FusedKey`] and what it needs of the inputs it is launched on; it depends on
/// the key only, so [`FusedCache`] keeps it and a repeated launch builds no source.
pub(in super::super) struct Program {
    core: Arc<KernelCore>,
    /// The transposing view every staged operand is read through.
    map: ViewMap,
    out_ty: ElemTy,
    /// The inputs of the kernel in binding order: (input of the key, its place among the inputs
    /// the launch is given, which lack the in-place ones).
    bound: Vec<(usize, usize)>,
    /// Per input of the key, the elements it must have, one entry per way the program reads it.
    sized: Vec<(u32, usize)>,
}

/// The [`Program`]s of a context by the key they were made for (`None`: the key is not covered).
#[derive(Default)]
pub(in super::super) struct FusedCache(Mutex<FxMap<u64, Vec<CacheEntry>>>);

impl std::fmt::Debug for FusedCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedCache").finish_non_exhaustive()
    }
}

struct CacheEntry {
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    input_tys: Vec<ElemTy>,
    scalar_tys: Vec<ElemTy>,
    outputs: Vec<u32>,
    in_place: Vec<(u32, u32)>,
    program: Option<Arc<Program>>,
}

impl CacheEntry {
    fn matches(&self, key: &FusedKey) -> bool {
        (Arc::ptr_eq(&self.instrs, &key.instrs) || self.instrs == key.instrs)
            && (Arc::ptr_eq(&self.subs, &key.subs) || self.subs == key.subs)
            && self.in_place == key.in_place
            && self.input_tys == key.input_tys
            && self.scalar_tys == key.scalar_tys
            && self.outputs == key.outputs
    }
}

/// The hash a program is cached by: what [`FusedKey::shape`] leaves out.
fn cache_hash(key: &FusedKey) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = FxHasher::default();
    key.shape.hash(&mut hasher);
    key.in_place.hash(&mut hasher);
    hasher.finish()
}

/// Whether [`plan_fused`] looks further at the store program `key` over `len` elements: it has a transposed operand and is long enough.
pub(in super::super) fn may_fuse(key: &FusedKey, len: usize) -> bool {
    len >= MIN_FUSED_LEN
        && matches!(key.tail, Tail::Store)
        && key.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) if map.axes[0].from != 0 && map.out_len() == len))
}

/// Whether the store program `key` over `inputs` (without those `key.in_place` names), computing
/// `len` elements with the scalar words `scalars`, is an elementwise expression of operands that
/// are read at the element computed, through views (broadcasts, slices) and through transposes
/// that [`geometry`] tiles, with at least one transpose; the kernel then stages every transposed
/// operand through workgroup memory (see [`fused_source`]), so that its reads and the writes of the
/// result are coalesced. Everything else (shifts other than views, sub-programs, generators,
/// elements other than `f32`, `u32` and `i32`, several outputs, a transposed operand of another
/// geometry than the others) is left to the generic kernel, which is also what the CPU backend runs.
pub(in super::super) fn plan_fused(ctx: &Context, key: &FusedKey, inputs: &[Arc<Storage>], scalars: &[u32], len: usize, op: &'static str, location: &'static std::panic::Location<'static>) -> Result<Option<FusedPlan>, LumaError> {
    // The cheap tests first: most store programs have no transposed operand.
    if !may_fuse(key, len) {
        return Ok(None);
    }
    // The CPU backend runs the generic kernel faster (a tile and a barrier cost more than the strided reads do).
    let found = if ctx.is_cpu() { None } else { fused_plan(ctx, key, inputs, scalars, len)? };
    let jit = ctx.jit();
    if jit.recording_decisions() {
        let decision = match &found {
            Some(_) => Decision::new(op, location, DecisionSite::TransposeFusion, "fused transpose"),
            None if ctx.is_cpu() => Decision::new(op, location, DecisionSite::TransposeFusion, "generic").candidate("fused transpose", Verdict::Rejected("cpu")),
            None => Decision::new(op, location, DecisionSite::TransposeFusion, "generic").candidate("fused transpose", Verdict::Rejected("not covered")),
        };
        jit.note_decision(decision);
    }
    Ok(found)
}

/// [`plan_fused`] for a program that has a transposed operand.
fn fused_plan(ctx: &Context, key: &FusedKey, inputs: &[Arc<Storage>], scalars: &[u32], len: usize) -> Result<Option<FusedPlan>, LumaError> {
    let jit = ctx.jit();
    let hash = cache_hash(key);
    let known = lock(&jit.fused.0).get(&hash).and_then(|list| list.iter().find(|entry| entry.matches(key)).map(|entry| entry.program.clone()));
    let program = match known {
        Some(program) => program,
        None => {
            let program = analyze(ctx, key, len).map(|analysis| build(ctx, analysis)).transpose()?.map(Arc::new);
            let mut cache = lock(&jit.fused.0);
            if cache.len() >= 4096 {
                cache.clear();
            }
            cache.entry(hash).or_default().push(CacheEntry {
                instrs: Arc::clone(&key.instrs),
                subs: Arc::clone(&key.subs),
                input_tys: key.input_tys.clone(),
                scalar_tys: key.scalar_tys.clone(),
                outputs: key.outputs.clone(),
                in_place: key.in_place.clone(),
                program: program.clone(),
            });
            program
        }
    };
    let Some(program) = program else { return Ok(None) };
    if program.map.out_len() != len || scalars.len() != key.scalar_tys.len() || len > crate::array::segment_len_of_stride(ctx, program.out_ty.stride() as usize) {
        return Ok(None);
    }
    for &(k, at) in &program.bound {
        let input = &inputs[at];
        if input.layout() != key.input_tys[k].layout()
            || input.segments() != 1
            || input.is_window()
            || program.sized.iter().any(|&(of, n)| of as usize == k && input.len() != n)
        {
            return Ok(None);
        }
    }
    let Some(Geometry { params, tiles }) = geometry(ctx, &program.map) else { return Ok(None) };
    let mut params = params.to_vec();
    params.extend_from_slice(scalars);
    Ok(Some(FusedPlan { program, params, tiles }))
}

/// What [`plan_fused`] makes of a key before the kernel is built: [`Program`] without it, and the
/// kernel's source and label. `None` if the key is not covered; `len` is the elements it computes.
fn analyze(ctx: &Context, key: &FusedKey, len: usize) -> Option<Analysis> {
    if key.outputs.len() != 1
        || key.guard.is_some()
        || key.staging.is_some()
        || key.tile.is_some()
        || key.runs
        || !key.spans.is_empty()
        || key.params.is_some()
        || !key.scalar_tys.iter().all(|&ty| is_word(ty))
        || !key.input_tys.iter().all(|&ty| is_word(ty))
    {
        return None;
    }
    let out_at = key.outputs[0] as usize;
    let out_ty = key.instrs.get(out_at)?.op.out_ty();
    if !is_word(out_ty) {
        return None;
    }
    let keep = codegen::needed(&key.instrs, &[out_at]);
    let mut geo: Option<ViewMap> = None;
    // What the workgroup stages: an input, or a sub-program computed at the elements of the source.
    let mut tiles_of: Vec<Staged> = Vec::new();
    // The elements the program reads of an input, at least: its length must be that.
    let mut sized: Vec<(u32, usize)> = Vec::new();
    let mut direct = vec![false; key.input_tys.len()];
    let mut used = vec![false; key.input_tys.len()];
    let mut sub_used = vec![false; key.subs.len()];
    let mut tiled_at: Vec<Option<usize>> = vec![None; key.instrs.len()];
    for (at, instr) in key.instrs.iter().enumerate().filter(|&(at, _)| keep[at]) {
        if !word_or_bool(instr.op.ty) || !word_or_bool(instr.op.out_ty()) {
            return None;
        }
        let skip = match instr.op.kind {
            OpKind::Shift(ShiftKind::View { map, edge }) => {
                if map.out_len() != len {
                    return None;
                }
                let source = match instr.args[0] {
                    Ref::Input(k) => Staged::Input(k),
                    Ref::Sub(s) => Staged::Sub(s),
                    _ => return None,
                };
                let elements = map.src.iter().map(|&d| d as usize).product();
                if edge == Edge::None && geometry(ctx, &map).is_some() {
                    if geo.is_some_and(|known| known != map) {
                        return None;
                    }
                    geo = Some(map);
                    tiled_at[at] = Some(match tiles_of.iter().position(|&known| known == source) {
                        Some(n) => n,
                        None => {
                            tiles_of.push(source);
                            tiles_of.len() - 1
                        }
                    });
                    if let Staged::Sub(s) = source {
                        // The sub-program runs at the elements of the source: its inputs have them all.
                        let sub = key.subs.get(s as usize)?;
                        if !sub_is_plain(sub) || !is_word(sub.last()?.op.out_ty()) {
                            return None;
                        }
                        sub_used[s as usize] = true;
                        for instr in sub {
                            for arg in instr.args {
                                if let Ref::Input(k) = arg {
                                    used[k as usize] = true;
                                    sized.push((k, elements));
                                }
                            }
                        }
                    }
                }
                match (instr.args[0], tiled_at[at]) {
                    (Ref::Input(k), _) => sized.push((k, elements)),
                    // A view that is not staged reads an input only.
                    (_, None) => return None,
                    _ => {}
                }
                1
            }
            OpKind::Shift(_) | OpKind::Generate(_) => return None,
            _ => 0,
        };
        for (n, arg) in instr.args.iter().enumerate() {
            match *arg {
                Ref::Input(k) => {
                    used[k as usize] = true;
                    if n >= skip {
                        direct[k as usize] = true;
                        sized.push((k, len));
                    }
                }
                Ref::Sub(_) if n == 0 && skip == 1 => {}
                Ref::Sub(_) => return None,
                _ => {}
            }
        }
    }
    let map = geo?;
    if tiles_of.len() > MAX_TILED {
        return None;
    }
    geometry(ctx, &map)?;
    // The generic views: whichever the transposes are not.
    let views: Vec<(ViewMap, Edge)> = codegen::views_of(key).into_iter().filter(|&(view, edge)| !(edge == Edge::None && view == map)).collect();
    // Which of the inputs the launch is given each kernel input is.
    let mut bound = Vec::new();
    for (k, &is_used) in used.iter().enumerate() {
        if !is_used {
            continue;
        }
        if key.in_place.iter().any(|&(paired, _)| paired as usize == k) {
            // Read from the output buffer at the element, and nowhere else.
            if !direct[k] || sized.iter().any(|&(of, n)| of as usize == k && n != len) {
                return None;
            }
            continue;
        }
        bound.push((k, k - key.in_place.iter().filter(|&&(paired, _)| (paired as usize) < k).count()));
    }
    let bound_inputs: Vec<usize> = bound.iter().map(|&(k, _)| k).collect();
    let source = fused_source(key, out_at, &keep, &tiled_at, &tiles_of, &sub_used, &bound_inputs, &views);
    let label = format!("Transposed {}", key.label());
    Some(Analysis { map, out_ty, bound, sized, source, label })
}

struct Analysis {
    map: ViewMap,
    out_ty: ElemTy,
    bound: Vec<(usize, usize)>,
    sized: Vec<(u32, usize)>,
    source: String,
    label: String,
}

/// The [`Program`] of `analysis`: its kernel compiled, or fetched from the context's cache of
/// kernels by source.
fn build(ctx: &Context, analysis: Analysis) -> Result<Program, LumaError> {
    let Analysis { map, out_ty, bound, sized, source, label } = analysis;
    let key = KernelKey::trusted(source, &label);
    let (core, _) = ctx.kernel_cache().get_or_build(&key, || ctx.jit().indexed(ctx, &("kernel", &key), &label, || kernel::build_core(ctx, &key, Some(&label), KernelTrust::Trusted).map(Arc::new)))?;
    Ok(Program { core, map, out_ty, bound, sized })
}

/// What a workgroup stages in workgroup memory (see [`fused_source`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Staged {
    /// The elements of an input.
    Input(u32),
    /// The values of a sub-program of the key.
    Sub(u32),
}

/// Whether registers of `ty` are a word that is the element or a boolean.
fn word_or_bool(ty: ElemTy) -> bool {
    is_word(ty) || ty == ElemTy::Bool
}

/// Whether `sub` is elementwise arithmetic on its inputs and scalars only: no shifts, generators or
/// other sub-programs, elements of word types.
fn sub_is_plain(sub: &[Instr]) -> bool {
    sub.iter().all(|instr| {
        !matches!(instr.op.kind, OpKind::Shift(_) | OpKind::Generate(_))
            && word_or_bool(instr.op.ty)
            && word_or_bool(instr.op.out_ty())
            && instr.args.iter().all(|arg| !matches!(arg, Ref::Sub(_)))
    })
}

/// The WGSL of the fused transpose kernel of `key`. Arguments: the output `out0`, the `bound`
/// inputs (`in{k}`, one binding each), the uniform `p` of the geometry (the fields of
/// [`source`]) and the scalars `s{k}`. Every workgroup computes a tile of 32 x 32 elements of the
/// output: it stages the same tile of every transposed operand (`tile{n}`, as in [`source`]: an
/// input, or a sub-program computed at the source's elements, which is how the transpose of a
/// sum is staged), then computes each element of its tile with the program, reading the staged
/// operands from workgroup memory and every other operand at the element of the output, and
/// writes it; the invocations of a row of 32 are consecutive elements of the output.
#[allow(clippy::too_many_arguments)]
fn fused_source(key: &FusedKey, out_at: usize, keep: &[bool], tiled_at: &[Option<usize>], staged: &[Staged], sub_used: &[bool], bound: &[usize], views: &[(ViewMap, Edge)]) -> String {
    let elem = |k: usize| key.input_tys[k].wgsl();
    let out = key.instrs[out_at].op.out_ty().wgsl();
    let mut src = String::from("struct Params { a: u32, b: u32, tx: u32, ty: u32, n1: u32, ss_p: u32, ss_1: u32, ss_2: u32, os_q: u32, os_1: u32, os_2: u32, tiles: u32, ");
    for (k, ty) in key.scalar_tys.iter().enumerate() {
        let _ = write!(src, "s{k}: {}, ", ty.wgsl());
    }
    src.push_str("}\n");
    let _ = writeln!(src, "@group(1) @binding(0) var<storage, read_write> out0: array<{out}>;");
    for (n, &k) in bound.iter().enumerate() {
        let _ = writeln!(src, "@group(1) @binding({}) var<storage, read> in{k}: array<{}>;", n + 1, elem(k));
    }
    let _ = writeln!(src, "@group(1) @binding({}) var<uniform> p: Params;", bound.len() + 1);
    let tile_ty = |from: &Staged| match *from {
        Staged::Input(k) => elem(k as usize),
        Staged::Sub(s) => key.subs[s as usize].last().map_or("f32", |instr| instr.op.out_ty().wgsl()),
    };
    for (n, from) in staged.iter().enumerate() {
        let _ = writeln!(src, "var<workgroup> tile{n}: array<{}, 1056>;", tile_ty(from));
    }
    src.push_str(&codegen::view_helpers(views));
    let names = codegen::Names { views, in_place: &key.in_place };
    for (s, instrs) in key.subs.iter().enumerate().filter(|&(s, _)| sub_used[s]) {
        let ty = instrs.last().map_or(ElemTy::F32, |instr| instr.op.out_ty()).wgsl();
        let body = codegen::body_with(instrs, &key.input_tys, &names, "i", false, None, &|_, _| None);
        let _ = write!(src, "\nfn sub{s}(i: u32) -> {ty} {{\n{body}    return t{};\n}}\n", instrs.len() - 1);
    }
    let body = codegen::body_with(&key.instrs, &key.input_tys, &names, "i", false, Some(keep), &|at, _| tiled_at[at].map(|n| format!("tile{n}[lid.x * 33u + col]")));
    src.push_str(
        "
@compute @workgroup_size(32, 8)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x + wid.y * nwg.x;
    if (t >= p.tiles) { return; }
    let ta = t % p.tx;
    let rest = t / p.tx;
    let tb = rest % p.ty;
    let batch = rest / p.ty;
    let c1 = batch % p.n1;
    let c2 = batch / p.n1;
    let a0 = ta * 32u;
    let b0 = tb * 32u;
    let sbase = c1 * p.ss_1 + c2 * p.ss_2;
    let obase = c1 * p.os_1 + c2 * p.os_2;
    let la = a0 + lid.x;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let row = lid.y + k * 8u;
        let b = b0 + row;
        if (la < p.a && b < p.b) {
            let o = sbase + b * p.ss_p + la;
",
    );
    for (n, from) in staged.iter().enumerate() {
        let load = match *from {
            Staged::Input(k) => format!("in{k}[o]"),
            Staged::Sub(s) => format!("sub{s}(o)"),
        };
        let _ = writeln!(src, "            tile{n}[row * 33u + lid.x] = {load};");
    }
    src.push_str(
        "        }
    }
    workgroupBarrier();
    let sb = b0 + lid.x;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let col = lid.y + k * 8u;
        let a = a0 + col;
        if (a < p.a && sb < p.b) {
            let i = obase + a * p.os_q + sb;
",
    );
    src.push_str(&body.lines().map(|line| format!("    {line}\n")).collect::<String>());
    let _ = writeln!(src, "            out0[i] = t{out_at};\n        }}\n    }}\n}}");
    if src.contains("luma_udiv") || src.contains("luma_urem") {
        src.push_str(codegen::DIV_HELPERS);
    }
    src
}

/// Runs the fused transpose kernel of `plan` over `inputs` (the launch's, without the in-place
/// ones) into `reused` (the buffer of the in-place input) or a new array of `len` elements.
pub(in super::super) fn run_fused(ctx: &Context, plan: &FusedPlan, inputs: &[Arc<Storage>], len: usize, reused: Option<Storage>) -> Result<Storage, LumaError> {
    let program = &plan.program;
    let out = match reused {
        Some(storage) => storage,
        None => Storage::new(ctx, len, program.out_ty.layout()),
    };
    {
        let out_pin = out.pin(0)?;
        let pins = program.bound.iter().map(|&(_, at)| inputs[at].pin(0).map(|pin| (pin, inputs[at].byte_len()))).collect::<Result<Vec<_>, _>>()?;
        let mut raw = Vec::with_capacity(pins.len() + 2);
        raw.push(RawArg::write(out_pin.buffer(), out.byte_len()));
        raw.extend(pins.iter().map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes)));
        raw.push(RawArg::Uniform(bytemuck::cast_slice(&plan.params)));
        ctx.launch(&program.core, fold_workgroups(ctx, plan.tiles)?, [len_u32(len)?, 1, 1], &raw)?;
    }
    let stats = &ctx.jit().stats;
    stats.elementwise_launches.fetch_add(1, Ordering::Relaxed);
    stats.transposes.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}
