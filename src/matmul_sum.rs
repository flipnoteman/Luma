//! The second kernel of a product split over `K`: [`Builtin::MatmulSum`](crate::builtin::Builtin::MatmulSum) and [`Builtin::MatmulSumEpilogue`](crate::builtin::Builtin::MatmulSumEpilogue) add the partial products.

use luma_core::kir::{BarrierScope, BuiltinVar, FnBuilder, KernelModule, KirType, ModuleBuilder};

use crate::gpu::lower::finish;

/// [`Builtin::MatmulSum`](crate::builtin::Builtin::MatmulSum): sums the partial products of a split product. A workgroup of 32x8
/// invocations covers 32 outputs, row `ty` of it summing every eighth slice from `ty`.
pub(crate) fn module() -> KernelModule {
    let mut mb = ModuleBuilder::new("matmul_sum", "main", [32, 8, 1]);
    let params = mb.add_uniform_u32_struct("Params", &["s"]);
    let out = mb.add_storage_read_write("out", KirType::F32);
    let part = mb.add_storage_read("part", KirType::F32);
    let p = mb.add_uniform("p", KirType::Struct(params));
    let tile = mb.add_shared("tile", KirType::F32, 256);
    let mut f = mb.entry_builder();
    let lid = f.builtin(BuiltinVar::LocalInvocationId);
    let wid = f.builtin(BuiltinVar::WorkgroupId);
    let nwg = f.builtin(BuiltinVar::NumWorkgroups);
    let (tx, ty) = (f.field(lid, 0, KirType::U32), f.field(lid, 1, KirType::U32));
    let group = f.field(wid, 0, KirType::U32) + f.field(wid, 1, KirType::U32) * f.field(nwg, 0, KirType::U32);
    let i = f.let_val("i", group * f.lit_u32(32) + tx);
    let mn = f.grid_size(0);
    let slices = f.uniform_field(p, 0, KirType::U32);
    let zero = f.lit_f32(0.0);
    let acc = f.var_decl("acc", KirType::F32, Some(zero));
    let inside = f.lt(i, mn);
    f.if_then(inside, |f| {
        let step = f.lit_u32(8);
        f.for_range("z", ty, slices, step, |f, z| {
            let term = f.load(part, z * f.grid_size(0) + i);
            let next = f.read_var(acc) + term;
            f.assign_var(acc, next);
        });
    });
    let slot = ty * f.lit_u32(32) + tx;
    let partial = f.read_var(acc);
    f.shared_store(tile, slot, partial);
    f.barrier(BarrierScope::Workgroup);
    let first = f.and(f.eq(ty, f.lit_u32(0)), inside);
    f.if_then(first, |f| {
        let at = |f: &FnBuilder<'_>, row: u32| f.shared_load(tile, tx + f.lit_u32(row * 32));
        let (a, b) = (at(f, 0) + at(f, 1), at(f, 2) + at(f, 3));
        let (c, d) = (at(f, 4) + at(f, 5), at(f, 6) + at(f, 7));
        let total = (a + b) + (c + d);
        f.store(out, i, total);
    });
    f.finish();
    finish(mb, None)
}

/// The kernel of [`Builtin::MatmulSumEpilogue`](crate::builtin::Builtin::MatmulSumEpilogue): the sum of [`Builtin::MatmulSum`](crate::builtin::Builtin::MatmulSum) (a workgroup of 32x8 covers 32 outputs, row `ty` of it
/// summing every eighth slice from `ty`, the eight partial sums added as `(a + b) + (c + d)`: the same additions in the same order) with
/// the epilogue of the interned form `form` applied to every total before it is stored. Its inputs are the buffers `e0, ..` after
/// `part`, its scalars the fields of the uniform after `{s, m, n}`.
pub(crate) fn epilogue_source(form: u32) -> String {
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
