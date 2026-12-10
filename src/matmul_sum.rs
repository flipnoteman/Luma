//! The second kernel of a product split over `K`: [`Builtin::MatmulSum`](crate::builtin::Builtin::MatmulSum) and
//! [`Builtin::MatmulSumEpilogue`](crate::builtin::Builtin::MatmulSumEpilogue) add the partial products.
//!
//! The additions are the same in both [`Layout`]s, bit for bit: eight partial sums `a_r`, `a_r` the slices `z = r (mod 8)` added in
//! turn from `0.0`, then `((a_0 + a_1) + (a_2 + a_3)) + ((a_4 + a_5) + (a_6 + a_7))` (`a_r = 0.0` where there is no such slice). What
//! differs is who adds what, and that decides what the kernel waits for:
//!
//! - [`Layout::Wide`]: the partial sums are read, not computed on, and the kernel is bound by how many loads are in flight. An invocation
//!   owns [`PER_THREAD`] outputs, a workgroup's neighbours the neighbouring outputs of each (so every load of a warp is a run of 128
//!   bytes), and adds all eight chains of them. With many outputs the invocations hide each other's latency and the kernel reads at
//!   DRAM rate; with two or three slices it is the fastest layout there is (a third of the time of `Lanes` at 2^24 outputs).
//! - [`Layout::Lanes`]: a workgroup of 32x8 invocations covers 32 outputs, row `ty` of it adding the chain `a_ty`, so the eight chains
//!   of an output run side by side and an invocation walks an eighth of the slices. With few outputs (the gradient `x^T r` of 16
//!   columns over a million rows is split in thousands of slices) the walk of one invocation over every slice is what `Wide` waits
//!   for, with nothing to hide it behind: 4 to 5 times the time of `Lanes` at 4096 outputs of 512 to 2048 slices (RTX 3090).

use luma_core::kir::{BarrierScope, BuiltinVar, FnBuilder, KernelModule, KirType, LocalId, ModuleBuilder, Val};

use std::sync::Arc;

use crate::builtin::Builtin;
use crate::context::Context;
use crate::error::Result;
use crate::kernel::KernelCore;
use crate::gpu::lower::finish;
use crate::jit::cost::{device_ns, Kernel};
use luma_core::hal::params::DeviceParams;

/// The invocations of a `Wide` workgroup.
const WORKGROUP: u32 = 256;
/// The outputs of a `Wide` invocation: `WORKGROUP` apart, so that neighbouring invocations read neighbouring elements.
const PER_THREAD: u32 = 2;
/// The partial sums of the tree that adds the slices.
const LANES: u32 = 8;
/// The outputs of a `Lanes` workgroup.
const LANE_OUTPUTS: u32 = 32;

/// Who adds what in a launch of the sum (see the module's documentation).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Layout {
    Wide,
    Lanes,
}

/// The layout for `outputs` sums of `slices` partial products: the one the cost model (COST-MODEL §3.1) finds faster, `Wide` where they tie.
/// `Wide`'s invocation walks its `slices` one after another, each load waiting the last (D9 a load), and there are `outputs / 2` of them to
/// keep DRAM busy (Little's law: it takes `dram_gbs * latency_ns / 4`); `Lanes` has an invocation for each chain of each output
/// (`outputs * min(slices, 8)`) that walks an eighth of the slices, and is a barrier kernel (the phase latency of its tree).
fn layout_on(p: &DeviceParams, outputs: u32, slices: u32) -> Layout {
    let (n, s) = (f64::from(outputs), f64::from(slices));
    let bytes = 4.0 * n * (s + 1.0);
    let wide = Kernel { walk: s, ..Kernel::flat(bytes, n * s, (n / f64::from(PER_THREAD)).ceil()) };
    let lanes = Kernel {
        groups: u64::from(outputs.div_ceil(LANE_OUTPUTS)),
        threads: LANE_OUTPUTS * LANES,
        uniform_groups: true,
        walk: (s / f64::from(LANES)).ceil(),
        ..Kernel::flat(bytes, n * s, n * s.min(f64::from(LANES)))
    };
    if device_ns(p, &lanes) < device_ns(p, &wide) { Layout::Lanes } else { Layout::Wide }
}

/// [`layout_on`] the context's device.
pub(crate) fn layout(ctx: &Context, outputs: u32, slices: u32) -> Layout {
    layout_on(&ctx.params(), outputs, slices)
}

/// The workgroups that sum `outputs` elements in `layout`.
fn groups(ctx: &Context, outputs: u32, layout: Layout) -> Result<[u32; 3]> {
    let per_group = match layout {
        Layout::Wide => WORKGROUP * PER_THREAD,
        Layout::Lanes => LANE_OUTPUTS,
    };
    crate::ops::fold_workgroups(ctx, outputs.div_ceil(per_group))
}

/// The kernel of [`Builtin::MatmulSum`] that adds `slices` partial products of each of `outputs` elements, and the workgroups to launch it with.
pub(crate) fn kernel(ctx: &Context, outputs: u32, slices: u32) -> Result<(Arc<KernelCore>, [u32; 3])> {
    let layout = layout(ctx, outputs, slices);
    Ok((ctx.builtin(Builtin::MatmulSum(layout), "f32")?, groups(ctx, outputs, layout)?))
}

/// [`kernel`] of [`Builtin::MatmulSumEpilogue`], with the epilogue of the interned form `form`.
pub(crate) fn epilogue_kernel(ctx: &Context, form: u32, outputs: u32, slices: u32) -> Result<(Arc<KernelCore>, [u32; 3])> {
    let layout = layout(ctx, outputs, slices);
    Ok((ctx.builtin(Builtin::MatmulSumEpilogue { form, layout }, "f32")?, groups(ctx, outputs, layout)?))
}

/// `((a_0 + a_1) + (a_2 + a_3)) + ((a_4 + a_5) + (a_6 + a_7))`.
fn tree(a: &[Val; LANES as usize]) -> Val {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

/// [`Builtin::MatmulSum`](crate::builtin::Builtin::MatmulSum): sums the partial products of a split product.
pub(crate) fn module(layout: Layout) -> KernelModule {
    match layout {
        Layout::Wide => wide_module(),
        Layout::Lanes => lanes_module(),
    }
}

fn wide_module() -> KernelModule {
    let mut mb = ModuleBuilder::new("matmul_sum", "main", [WORKGROUP, 1, 1]);
    let params = mb.add_uniform_u32_struct("Params", &["s"]);
    let out = mb.add_storage_read_write("out", KirType::F32);
    let part = mb.add_storage_read("part", KirType::F32);
    let p = mb.add_uniform("p", KirType::Struct(params));
    let mut f = mb.entry_builder();
    let lid = f.builtin(BuiltinVar::LocalInvocationId);
    let wid = f.builtin(BuiltinVar::WorkgroupId);
    let nwg = f.builtin(BuiltinVar::NumWorkgroups);
    let tx = f.field(lid, 0, KirType::U32);
    let group = f.field(wid, 0, KirType::U32) + f.field(wid, 1, KirType::U32) * f.field(nwg, 0, KirType::U32);
    let mn = f.grid_size(0);
    let slices = f.uniform_field(p, 0, KirType::U32);
    // The outputs `first + j * WORKGROUP` of the invocation; its first is the lowest, so none of them is inside if it is not.
    let first = f.let_val("first", group * f.lit_u32(WORKGROUP * PER_THREAD) + tx);
    let outside = f.ge(first, mn);
    f.if_then(outside, |f| f.ret(None));
    let top = f.sub(mn, f.lit_u32(1));
    let at: Vec<Val> = (0..PER_THREAD).map(|j| f.let_val("i", first + f.lit_u32(j * WORKGROUP))).collect();
    // Where output `j` is read: its own place, or the last element for those past the end (read and not stored).
    let col: Vec<Val> = at.iter().map(|&i| f.let_val("c", f.select(f.lt(i, mn), i, top))).collect();
    let zero = f.lit_f32(0.0);
    let vars = |f: &mut FnBuilder<'_>, name: &str| -> Vec<[LocalId; LANES as usize]> {
        (0..PER_THREAD).map(|_| std::array::from_fn(|_| f.var_decl(name, KirType::F32, Some(zero)))).collect()
    };
    let acc = vars(&mut f, "acc");
    let term = vars(&mut f, "term");
    let (start, step) = (f.lit_u32(0), f.lit_u32(LANES));
    f.for_range("base", start, slices, step, |f, base| {
        // The loads of the chunk first, the additions after them.
        for r in 0..LANES {
            let z = base + f.lit_u32(r);
            let live = f.lt(z, slices);
            f.if_else(
                live,
                |f| {
                    for j in 0..PER_THREAD as usize {
                        let v = f.load(part, z * mn + col[j]);
                        f.assign_var(term[j][r as usize], v);
                    }
                },
                |f| {
                    for lanes in &term {
                        f.assign_var(lanes[r as usize], zero);
                    }
                },
            );
        }
        for j in 0..PER_THREAD as usize {
            for r in 0..LANES as usize {
                let next = f.read_var(acc[j][r]) + f.read_var(term[j][r]);
                f.assign_var(acc[j][r], next);
            }
        }
    });
    for j in 0..PER_THREAD as usize {
        let inside = f.lt(at[j], mn);
        f.if_then(inside, |f| {
            let sums: [Val; LANES as usize] = std::array::from_fn(|r| f.read_var(acc[j][r]));
            f.store(out, at[j], tree(&sums));
        });
    }
    f.finish();
    finish(mb, None)
}

/// `Lanes`: a workgroup of 32x8 invocations covers 32 outputs, row `ty` of it summing every eighth slice from `ty`.
fn lanes_module() -> KernelModule {
    let mut mb = ModuleBuilder::new("matmul_sum", "main", [LANE_OUTPUTS, LANES, 1]);
    let params = mb.add_uniform_u32_struct("Params", &["s"]);
    let out = mb.add_storage_read_write("out", KirType::F32);
    let part = mb.add_storage_read("part", KirType::F32);
    let p = mb.add_uniform("p", KirType::Struct(params));
    let tile = mb.add_shared("tile", KirType::F32, LANE_OUTPUTS * LANES);
    let mut f = mb.entry_builder();
    let lid = f.builtin(BuiltinVar::LocalInvocationId);
    let wid = f.builtin(BuiltinVar::WorkgroupId);
    let nwg = f.builtin(BuiltinVar::NumWorkgroups);
    let (tx, ty) = (f.field(lid, 0, KirType::U32), f.field(lid, 1, KirType::U32));
    let group = f.field(wid, 0, KirType::U32) + f.field(wid, 1, KirType::U32) * f.field(nwg, 0, KirType::U32);
    let i = f.let_val("i", group * f.lit_u32(LANE_OUTPUTS) + tx);
    let mn = f.grid_size(0);
    let slices = f.uniform_field(p, 0, KirType::U32);
    let zero = f.lit_f32(0.0);
    let acc = f.var_decl("acc", KirType::F32, Some(zero));
    let inside = f.lt(i, mn);
    f.if_then(inside, |f| {
        let step = f.lit_u32(LANES);
        f.for_range("z", ty, slices, step, |f, z| {
            let term = f.load(part, z * f.grid_size(0) + i);
            let next = f.read_var(acc) + term;
            f.assign_var(acc, next);
        });
    });
    let slot = ty * f.lit_u32(LANE_OUTPUTS) + tx;
    let partial = f.read_var(acc);
    f.shared_store(tile, slot, partial);
    f.barrier(BarrierScope::Workgroup);
    let first = f.and(f.eq(ty, f.lit_u32(0)), inside);
    f.if_then(first, |f| {
        let at = |f: &FnBuilder<'_>, row: u32| f.shared_load(tile, tx + f.lit_u32(row * LANE_OUTPUTS));
        let sums: [Val; LANES as usize] = std::array::from_fn(|r| at(f, r as u32));
        f.store(out, i, tree(&sums));
    });
    f.finish();
    finish(mb, None)
}

/// The kernel of [`Builtin::MatmulSumEpilogue`](crate::builtin::Builtin::MatmulSumEpilogue): the sum of [`module`], the same additions in the
/// same order, with the epilogue of the interned form `form` applied to every total before it is stored. Its inputs are the buffers
/// `e0, ..` after `part`, its scalars the fields of the uniform after `{s, m, n}`.
pub(crate) fn epilogue_source(form: u32, layout: Layout) -> String {
    match layout {
        Layout::Wide => wide_epilogue_source(form),
        Layout::Lanes => lanes_epilogue_source(form),
    }
}

fn wide_epilogue_source(form: u32) -> String {
    use std::fmt::Write;

    let form = crate::jit::comprehension::lower::contract::form(form);
    let mut binding = 2;
    let inputs = crate::jit::epilogue_bindings(&form, &mut binding);
    let (outputs, per_thread) = (WORKGROUP * PER_THREAD, 0..PER_THREAD);
    let mut body = String::new();
    for j in per_thread.clone() {
        let _ = writeln!(body, "    let i{j} = first + {}u;\n    let c{j} = select(top, i{j}, i{j} < mn);", j * WORKGROUP);
        for r in 0..LANES {
            let _ = writeln!(body, "    var a{j}_{r} = 0.0;\n    var t{j}_{r} = 0.0;");
        }
    }
    body.push_str("    for (var base = 0u; base < p.s; base += 8u) {\n");
    for r in 0..LANES {
        let _ = writeln!(body, "        if (base + {r}u < p.s) {{");
        for j in per_thread.clone() {
            let _ = writeln!(body, "            t{j}_{r} = part[(base + {r}u) * mn + c{j}];");
        }
        body.push_str("        } else {\n");
        for j in per_thread.clone() {
            let _ = writeln!(body, "            t{j}_{r} = 0.0;");
        }
        body.push_str("        }\n");
    }
    for j in per_thread.clone() {
        for r in 0..LANES {
            let _ = writeln!(body, "        a{j}_{r} = a{j}_{r} + t{j}_{r};");
        }
    }
    body.push_str("    }\n");
    for j in per_thread {
        let a = |r: u32| format!("a{j}_{r}");
        let _ = writeln!(
            body,
            "    if (i{j} < mn) {{\n        out[i{j}] = luma_store(i{j} / p.n, i{j} % p.n, (({} + {}) + ({} + {})) + (({} + {}) + ({} + {})));\n    }}",
            a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7)
        );
    }
    format!(
        "struct Params {{ s: u32, m: u32, n: u32, {} }}
@group(1) @binding(0) var<storage, read_write> out: array<f32>;
@group(1) @binding(1) var<storage, read> part: array<f32>;
{inputs}@group(1) @binding({binding}) var<uniform> p: Params;
{}
@compute @workgroup_size({WORKGROUP}, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let group = wid.x + wid.y * nwg.x;
    let mn = p.m * p.n;
    let first = group * {outputs}u + lid.x;
    if (first >= mn) {{
        return;
    }}
    let top = mn - 1u;
{body}}}
",
        crate::jit::epilogue_fields(&form, 0),
        crate::jit::epilogue_function(&form, 0),
    )
}

/// [`epilogue_source`] of `Lanes`: a workgroup of 32x8 covers 32 outputs, row `ty` of it summing every eighth slice from `ty`.
fn lanes_epilogue_source(form: u32) -> String {
    let form = crate::jit::comprehension::lower::contract::form(form);
    let mut binding = 2;
    let inputs = crate::jit::epilogue_bindings(&form, &mut binding);
    format!(
        "struct Params {{ s: u32, m: u32, n: u32, {} }}
@group(1) @binding(0) var<storage, read_write> out: array<f32>;
@group(1) @binding(1) var<storage, read> part: array<f32>;
{inputs}@group(1) @binding({binding}) var<uniform> p: Params;
var<workgroup> tile: array<f32, 256>;
{}
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let group = wid.x + wid.y * nwg.x;
    let i = group * 32u + lid.x;
    let mn = p.m * p.n;
    var acc = 0.0;
    if (i < mn) {{
        for (var z = lid.y; z < p.s; z += 8u) {{
            acc = acc + part[z * mn + i];
        }}
    }}
    tile[lid.y * 32u + lid.x] = acc;
    workgroupBarrier();
    if (lid.y == 0u && i < mn) {{
        let a = tile[lid.x] + tile[lid.x + 32u];
        let b = tile[lid.x + 64u] + tile[lid.x + 96u];
        let c = tile[lid.x + 128u] + tile[lid.x + 160u];
        let d = tile[lid.x + 192u] + tile[lid.x + 224u];
        let total = (a + b) + (c + d);
        out[i] = luma_store(i / p.n, i % p.n, total);
    }}
}}
",
        crate::jit::epilogue_fields(&form, 0),
        crate::jit::epilogue_function(&form, 0),
    )
}

#[cfg(test)]
mod tests {
    use crate::builtin::Builtin;
    use super::Layout;
    use luma_core::hal::params::DeviceParams;
    use crate::context::{Context, ContextOptions, RawArg, STORAGE_USAGE};

    /// The sum the kernel is specified by: the slices `z = r (mod 8)` added in turn from `0.0`, the eight sums as a tree.
    fn reference(part: &[f32], mn: usize, slices: usize) -> Vec<f32> {
        (0..mn)
            .map(|i| {
                let mut a = [0.0f32; 8];
                for z in 0..slices {
                    a[z % 8] += part[z * mn + i];
                }
                ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
            })
            .collect()
    }

    /// Values of every magnitude and sign, zeros of both signs among them, so that a different order of the additions, or a sum that
    /// does not start from `+0.0`, changes bits.
    fn values(len: usize) -> Vec<f32> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bits = (state >> 33) as u32;
                match bits % 16 {
                    0 => -0.0,
                    1 => 0.0,
                    _ => {
                        let sign = if bits & 0x10 == 0 { 1.0 } else { -1.0 };
                        sign * (1.0 + (bits >> 8) as f32 / (1u32 << 24) as f32) * f32::from_bits(((bits >> 5) % 40 + 100) << 23)
                    }
                }
            })
            .collect()
    }

    #[test]
    fn the_sum_adds_in_the_order_of_eight_partial_sums() {
        let ctx = Context::with_options(ContextOptions::from_env()).unwrap();
        for layout in [Layout::Wide, Layout::Lanes] {
            let sum = ctx.builtin(Builtin::MatmulSum(layout), "f32").unwrap();
            // Short of a workgroup, over a group of outputs by a few, and several groups; up to and past two rounds of eight slices.
            for mn in [1usize, 5, 1023, 1024, 1025, 3001] {
                for slices in [2usize, 3, 7, 8, 9, 15, 16, 17, 19] {
                    let part = values(slices * mn);
                    let (part_bytes, out_bytes) = ((slices * mn * 4) as u64, (mn * 4) as u64);
                    let input = ctx.alloc_buffer(part_bytes, STORAGE_USAGE).unwrap();
                    ctx.upload(&input, bytemuck::cast_slice(&part)).unwrap();
                    let out = ctx.alloc_buffer(out_bytes, STORAGE_USAGE).unwrap();
                    let words = [slices as u32];
                    let args = [RawArg::write(&out, out_bytes), RawArg::read(&input, part_bytes), RawArg::Uniform(bytemuck::bytes_of(&words))];
                    ctx.launch(&sum, super::groups(&ctx, mn as u32, layout).unwrap(), [mn as u32, 1, 1], &args).unwrap();
                    let got: Vec<u32> = ctx.read::<f32>(&out, out_bytes).unwrap().iter().map(|x| x.to_bits()).collect();
                    let want: Vec<u32> = reference(&part, mn, slices).iter().map(|x| x.to_bits()).collect();
                    assert_eq!(got, want, "{layout:?}: {slices} slices of {mn}");
                }
            }
        }
    }

    /// The decisions the probe of the sum kernels (RTX 3090, device microseconds of the wide and the lanes layout) calls: lanes where the outputs are
    /// few and the slices many (4096 outputs: 6.3 / 4.1 us at 64 slices, 51 / 13 at 512), the wide layout where DRAM is the limit already
    /// (65536 outputs: 23.6 / 22.5 at 64 slices) or the slices are few (2^24 outputs of 2 slices: 240 / 720).
    #[test]
    fn the_layout_follows_the_walk_of_the_wide_invocation() {
        let rtx3090 = DeviceParams::TEST.with(|p| {
            p.dram_gbs = 900.0;
            p.latency_ns = Some(36.4);
            p.units = Some(82);
            p.kernel_floor_ns = 2000.0;
        });
        let at = |outputs, slices| super::layout_on(&rtx3090, outputs, slices);
        assert_eq!(at(16, 2048), Layout::Lanes, "a gradient of 16 columns split in 2048 slices");
        assert_eq!(at(4096, 64), Layout::Lanes);
        assert_eq!(at(4096, 512), Layout::Lanes);
        assert_eq!(at(4096, 8), Layout::Wide, "a chain of one slice: nothing for the lanes to share");
        assert_eq!(at(65536, 64), Layout::Wide);
        assert_eq!(at(65536, 512), Layout::Wide);
        assert_eq!(at(524_288, 8), Layout::Wide);
        assert_eq!(at(1 << 24, 2), Layout::Wide);
        assert_eq!(at(1 << 24, 3), Layout::Wide);
    }
}
