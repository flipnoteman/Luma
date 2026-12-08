//! The tiled transpose: a store program that only moves the elements of one materialized array
//! through an axis permutation runs as [`Builtin::Transpose`](crate::builtin::Builtin::Transpose)
//! instead of the generic kernel, which reads or writes with a stride whenever the permutation
//! moves the fastest axis.
//!
//! Workgroups of 32 x 8 invocations move tiles of 32 x 32 elements (4 each): the tile is loaded
//! into workgroup memory with consecutive invocations reading consecutive elements of the
//! source's axis 0, and written with consecutive invocations writing consecutive elements of the
//! output's axis 0. The other two axes are batch axes, folded with the tile coordinates into the
//! workgroup index.
//!
//! A store program that reads transposed operands elementwise (`a.t() + b`, `a.t() * s + b`, the
//! transpose of a sum) runs the same way ([`plan_fused`]): a workgroup stages its tile of every
//! transposed operand in workgroup memory, then computes the elements of its tile of the output
//! with the whole program, reading the staged operands from workgroup memory and every other
//! operand at the output's element. Loads of the transposed operands and the writes of the result
//! are both coalesced; the generic kernel reads the transposed operand with a stride.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::array::Storage;
use crate::builtin::{Builtin, UnOp};
use crate::context::{Context, RawArg};
use crate::error::LumaError;
use crate::ops::{fold_workgroups, len_u32};

use super::program::{FusedKey, Ref, Tail};
use super::{Edge, ElemTy, OpKind, ShiftKind, ViewMap};

mod fused;
#[cfg(test)]
mod tests;

pub(super) use self::fused::{FusedCache, may_fuse, plan_fused, run_fused};

/// Edge of a tile, in elements.
const TILE: u32 = 32;

/// A store program that [`plan`] sends to the transpose kernel.
pub(super) struct Plan {
    ty: ElemTy,
    /// The words of the kernel's uniform (see [`source`]).
    params: [u32; 12],
    /// Workgroups of the launch, before folding into a grid.
    tiles: u32,
}

/// The type the kernel moves: any 4-byte element is a `u32` (a copy of the bits), a `Df32` its
/// two words, a small integer the bits of a field of a word (`"u8"` or `"u16"`, which
/// [`source`] reads as the packed kernel).
fn word_ty(ty: ElemTy) -> Option<&'static str> {
    match ty {
        ElemTy::F32 | ElemTy::U32 | ElemTy::I32 => Some("u32"),
        ElemTy::Df32 | ElemTy::C32 => Some("vec2<f32>"),
        ElemTy::U8 | ElemTy::I8 => Some("u8"),
        ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => Some("u16"),
        ElemTy::Bool | ElemTy::F64 => None,
    }
}

/// Whether `key` over `inputs`, writing `len` elements, is exactly a materialized permutation of
/// the axes of one input whose output axis 0 is not the input's axis 0:
///
/// - the tail is a plain store of one output and the program one instruction, optionally followed
///   by the copy of its value that is the output (no sub-programs, no in-place input), reading input 0 through a [`ShiftKind::View`] with [`Edge::None`] whose
///   output type is the input's, of a type of 4 bytes (`f32`, `u32`, `i32`) or a `Df32`;
/// - every source axis starts at 0 with step 1 (no offset, no stride other than the
///   permutation), `axes[a].from` is a permutation of the 4 axes with `out[axes[a].from] ==
///   src[a]`, and the shapes multiply to `len`;
/// - `axes[0].from != 0` (the fastest output axis reads another source axis than axis 0) and the
///   tile is not degenerate: both exchanged axes have more than one element;
/// - the input is one buffer of its own (not a window of a pack) and so is the output.
pub(super) fn plan(ctx: &Context, key: &FusedKey, inputs: &[Arc<Storage>], len: usize) -> Option<Plan> {
    // The view, then at most a copy of it (what `x.transpose() * 1.0` simplifies to).
    let (instr, last) = match key.instrs.as_slice() {
        [view] => (view, 0),
        [view, copy] if matches!(copy.op.kind, OpKind::Unary(UnOp::Id)) && copy.op.ty == view.op.ty && copy.args[0] == Ref::Tmp(0) => (view, 1),
        _ => return None,
    };
    let [input] = inputs else { return None };
    let OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) = instr.op.kind else { return None };
    let ty = instr.op.out_ty();
    word_ty(ty)?;
    if !matches!(key.tail, Tail::Store)
        || key.outputs.as_slice() != [last]
        || !key.subs.is_empty()
        || !key.in_place.is_empty()
        || instr.args[0] != Ref::Input(0)
        || key.input_tys.as_slice() != [ty]
        || input.layout() != ty.layout()
        || input.segments() != 1
        || input.is_window()
        || len > crate::array::segment_len_of_stride(ctx, ty.stride() as usize)
        || map.out_len() != len
        || input.len() != map.src.iter().map(|&d| d as usize).product::<usize>()
    {
        return None;
    }
    let Geometry { params, tiles } = geometry(ctx, &map)?;
    // Small integers are written as whole words: every row of the output the tile writes, and every
    // batch, must start on a word and be made of whole words (see `source`).
    if ty.is_small() {
        let per = 32 / ty.small_bits();
        if [params[1], params[8], params[9], params[10]].iter().any(|&v| v % per != 0) {
            return None;
        }
    }
    Some(Plan { ty, params, tiles })
}

/// How the tiled kernels walk a transposing [`ViewMap`]: the words of their uniform's first twelve
/// fields (see [`source`]) and the workgroups they launch before folding.
struct Geometry {
    params: [u32; 12],
    tiles: u32,
}

/// The geometry of `map` if it is a permutation of the four axes that takes every source axis whole
/// (start 0, step 1), moves the fastest axis, and exchanges two axes of more than one element,
/// and the grid of its tiles fits the device.
fn geometry(ctx: &Context, map: &ViewMap) -> Option<Geometry> {
    let mut seen = [false; 4];
    for (a, axis) in map.axes.iter().enumerate() {
        let from = axis.from as usize;
        if axis.start != 0 || axis.step != 1 || from >= 4 || std::mem::replace(&mut seen[from], true) || map.out[from] != map.src[a] {
            return None;
        }
    }
    let q = map.axes[0].from as usize;
    if q == 0 {
        return None;
    }
    // The source axis the output's axis 0 reads, and the two batch axes.
    let p = (1..4).find(|&a| map.axes[a].from == 0)?;
    let [r1, r2] = {
        let mut rest = (1..4).filter(|&a| a != p);
        [rest.next()?, rest.next()?]
    };
    let (a, b) = (map.src[0], map.src[p]);
    if a < 2 || b < 2 {
        return None;
    }
    let stride = |dims: &[u32; 4], axis: usize| -> u32 { dims[..axis].iter().product() };
    let (tx, ty_tiles) = (a.div_ceil(TILE), b.div_ceil(TILE));
    let tiles = u32::try_from(u64::from(tx) * u64::from(ty_tiles) * u64::from(map.src[r1]) * u64::from(map.src[r2])).ok()?;
    let params = [
        a,
        b,
        tx,
        ty_tiles,
        map.src[r1],
        stride(&map.src, p),
        stride(&map.src, r1),
        stride(&map.src, r2),
        stride(&map.out, q),
        stride(&map.out, map.axes[r1].from as usize),
        stride(&map.out, map.axes[r2].from as usize),
        tiles,
    ];
    // The grid must fit the device; otherwise the generic kernel runs.
    fold_workgroups(ctx, tiles).ok()?;
    Some(Geometry { params, tiles })
}

/// Runs the transpose of `input` into a new array of `len` elements.
pub(super) fn run(ctx: &Context, plan: &Plan, input: &Storage, len: usize) -> Result<Storage, LumaError> {
    let wgsl = word_ty(plan.ty).ok_or_else(|| LumaError::Gpu("transpose of an element type that cannot be tiled".into()))?;
    let core = ctx.builtin(Builtin::Transpose, wgsl)?;
    let out = Storage::new(ctx, len, plan.ty.layout());
    {
        let out_pin = out.pin(0)?;
        let in_pin = input.pin(0)?;
        let raw = [
            RawArg::write(out_pin.buffer(), out.byte_len()),
            RawArg::read(in_pin.buffer(), input.byte_len()),
            RawArg::Uniform(bytemuck::cast_slice(&plan.params)),
        ];
        ctx.launch(&core, fold_workgroups(ctx, plan.tiles)?, [len_u32(len)?, 1, 1], &raw)?;
    }
    let stats = &ctx.jit().stats;
    stats.elementwise_launches.fetch_add(1, Ordering::Relaxed);
    stats.transposes.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// The WGSL of [`Builtin::Transpose`] for elements of the WGSL type `ty`. Arguments: out, src,
/// uniform `Params`: `a` the extent of the source's axis 0, `b` that of the source axis the
/// output's axis 0 reads, `tx`/`ty` the tiles along them, `n1` the extent of the first batch
/// axis, the source strides of the `b` axis and of both batch axes (`ss_*`), the output strides
/// of the axis that holds source axis 0 and of both batch axes (`os_*`), and the tile count.
/// The tile is stored row by row of `b` with a row pitch of 33 words, so that neither the loads
/// (along `a`) nor the stores (down a row of `b`) hit one bank.
pub(crate) fn source(ty: &str) -> String {
    if let Some(bits) = match ty {
        "u8" => Some(8u32),
        "u16" => Some(16),
        _ => None,
    } {
        return packed_source(bits);
    }
    format!(
        "struct Params {{ a: u32, b: u32, tx: u32, ty: u32, n1: u32, ss_p: u32, ss_1: u32, ss_2: u32, os_q: u32, os_1: u32, os_2: u32, tiles: u32 }}
@group(1) @binding(0) var<storage, read_write> out: array<{ty}>;
@group(1) @binding(1) var<storage, read> src: array<{ty}>;
@group(1) @binding(2) var<uniform> p: Params;

var<workgroup> tile: array<{ty}, 1056>;

@compute @workgroup_size(32, 8)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let t = wid.x + wid.y * nwg.x;
    if (t >= p.tiles) {{ return; }}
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
    for (var k = 0u; k < 4u; k = k + 1u) {{
        let row = lid.y + k * 8u;
        let b = b0 + row;
        if (la < p.a && b < p.b) {{
            tile[row * 33u + lid.x] = src[sbase + b * p.ss_p + la];
        }}
    }}
    workgroupBarrier();
    let sb = b0 + lid.x;
    for (var k = 0u; k < 4u; k = k + 1u) {{
        let col = lid.y + k * 8u;
        let a = a0 + col;
        if (a < p.a && sb < p.b) {{
            out[obase + a * p.os_q + sb] = tile[lid.x * 33u + col];
        }}
    }}
}}
"
    )
}

/// [`source`] for elements of `bits` (8 or 16) bits sharing the words of both buffers. Loads read
/// the field of an element out of its word, as the tile's slot; stores write whole words: a word is
/// `32 / bits` neighbouring elements of a row of the output, which [`plan`] has made start on a
/// word and end on one (the extent of the source axis the output's axis 0 reads, and the output
/// strides, are multiples of the elements to a word), so no two invocations write one word. The
/// invocations of a workgroup number the words of the tile (`32` columns of `32 / per` words) and
/// each takes every 256th.
fn packed_source(bits: u32) -> String {
    let per = 32 / bits;
    let shift = per.trailing_zeros();
    let mask = (1u64 << bits) - 1;
    format!(
        "struct Params {{ a: u32, b: u32, tx: u32, ty: u32, n1: u32, ss_p: u32, ss_1: u32, ss_2: u32, os_q: u32, os_1: u32, os_2: u32, tiles: u32 }}
@group(1) @binding(0) var<storage, read_write> out: array<u32>;
@group(1) @binding(1) var<storage, read> src: array<u32>;
@group(1) @binding(2) var<uniform> p: Params;

var<workgroup> tile: array<u32, 1056>;

@compute @workgroup_size(32, 8)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let t = wid.x + wid.y * nwg.x;
    if (t >= p.tiles) {{ return; }}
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
    for (var k = 0u; k < 4u; k = k + 1u) {{
        let row = lid.y + k * 8u;
        let b = b0 + row;
        if (la < p.a && b < p.b) {{
            let e = sbase + b * p.ss_p + la;
            tile[row * 33u + lid.x] = (src[e >> {shift}u] >> ((e & {low}u) * {bits}u)) & {mask}u;
        }}
    }}
    workgroupBarrier();
    let id = lid.y * 32u + lid.x;
    for (var m = id; m < {words}u; m = m + 256u) {{
        let col = m / {wpc}u;
        let wj = m % {wpc}u;
        let a = a0 + col;
        let sb = b0 + wj * {per}u;
        if (a < p.a && sb < p.b) {{
            var word = 0u;
            for (var j = 0u; j < {per}u; j = j + 1u) {{
                word = word | (tile[(wj * {per}u + j) * 33u + col] << (j * {bits}u));
            }}
            out[(obase + a * p.os_q + sb) >> {shift}u] = word;
        }}
    }}
}}
",
        low = per - 1,
        words = 32 * (32 / per),
        wpc = 32 / per,
    )
}
