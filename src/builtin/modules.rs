//! The built-in kernels that are built directly as Kernel IR modules: fills, the non-finite test, the convolution, the gate of `iterate_until` and the matmul sum.

use luma_core::kir::{BarrierScope, BuiltinVar, FnBuilder, KernelModule, KirType, ModuleBuilder, ScalarTy, Val};

use crate::gpu::lower::finish;

/// `gid.x + gid.y * nwg.x * wg`: the element of the invocation of a launch folded over x and y.
fn element_index(f: &mut FnBuilder<'_>, wg: u32) -> Val {
    let gid = f.builtin(BuiltinVar::GlobalInvocationId);
    let nwg = f.builtin(BuiltinVar::NumWorkgroups);
    let (gx, gy, nx) = (f.field(gid, 0, KirType::U32), f.field(gid, 1, KirType::U32), f.field(nwg, 0, KirType::U32));
    let width = f.lit_u32(wg);
    let index = gx + gy * nx * width;
    f.let_val("i", index)
}

/// `if (i >= luma.size.x) { return; }`
fn guard_size(f: &mut FnBuilder<'_>, i: Val) {
    let size = f.grid_size(0);
    let outside = f.ge(i, size);
    f.if_then(outside, |f| f.ret(None));
}

/// The scalar or vector type named by the WGSL `ty` of an element.
fn element_type(ty: &str) -> KirType {
    match ty {
        "f32" => KirType::F32,
        "u32" => KirType::U32,
        "i32" => KirType::I32,
        "f64" => KirType::Scalar(ScalarTy::F64),
        "vec2<f32>" => KirType::vec(ScalarTy::F32, 2),
        other => unreachable!("no fill for elements of type {other}"),
    }
}

/// [`Builtin::Fill`]: `out[i] = p.s`.
pub(super) fn fill_module(ty: &str, wg: u32) -> KernelModule {
    let ty = element_type(ty);
    let mut mb = ModuleBuilder::new("fill", "main", [wg, 1, 1]);
    let params = mb.add_struct_layout("Params", &[("s", ty.clone())]);
    let out = mb.add_storage_read_write("out", ty.clone());
    let p = mb.add_uniform("p", KirType::Struct(params));
    let mut f = mb.entry_builder();
    let i = element_index(&mut f, wg);
    guard_size(&mut f, i);
    let value = f.uniform_field(p, 0, ty);
    f.store(out, i, value);
    f.finish();
    finish(mb, None)
}

/// [`Builtin::FillBits`]: the words of a bool array filled with `p.s`, the bits past `p.len` zero.
pub(super) fn fill_bits_module(wg: u32) -> KernelModule {
    let mut mb = ModuleBuilder::new("fill_bits", "main", [wg, 1, 1]);
    let params = mb.add_uniform_u32_struct("Params", &["s", "len"]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    let p = mb.add_uniform("p", KirType::Struct(params));
    let mut f = mb.entry_builder();
    let i = element_index(&mut f, wg);
    guard_size(&mut f, i);
    let (s, len) = (f.uniform_field(p, 0, KirType::U32), f.uniform_field(p, 1, KirType::U32));
    let (zero, one, mask) = (f.lit_u32(0), f.lit_u32(1), f.lit_u32(31));
    let low = f.let_val("low", len & mask);
    let last = f.grid_size(0) - one;
    let partial = f.and(f.eq(i, last), f.ne(low, zero));
    let bits = f.shl(one, low) - one;
    let full = f.lit_u32(0xFFFF_FFFF);
    let tail = f.select(partial, bits, full);
    let word = f.select(f.ne(s, zero), tail, zero);
    f.store(out, i, word);
    f.finish();
    finish(mb, None)
}

/// [`Builtin::NonFinite`]: `out[i] = 1` where the bits of `a[i]` are those of an `Inf` or a `NaN`.
pub(super) fn non_finite_module(wg: u32) -> KernelModule {
    let mut mb = ModuleBuilder::new("non_finite", "main", [wg, 1, 1]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    let a = mb.add_storage_read("a", KirType::U32);
    let mut f = mb.entry_builder();
    let i = element_index(&mut f, wg);
    guard_size(&mut f, i);
    let exponent = f.lit_u32(0x7f80_0000);
    let special = f.eq(f.load(a, i) & exponent, exponent);
    let (zero, one) = (f.lit_u32(0), f.lit_u32(1));
    let flag = f.select(special, one, zero);
    f.store(out, i, flag);
    f.finish();
    finish(mb, None)
}

/// [`Builtin::Conv1d`]: spatial 1D convolution (cross-correlation). Launched with one invocation
/// per output element, folded over x and y workgroups. Buffers may be larger than the arrays they
/// hold, so lengths come from the parameters, never from the length of a binding.
pub(super) fn conv1d_module() -> KernelModule {
    const WG: u32 = 64;
    let mut mb = ModuleBuilder::new("conv1d", "main", [WG, 1, 1]);
    let params = mb.add_uniform_u32_struct("Params", &["kernel_len", "stride", "padding", "input_len", "output_len"]);
    let output = mb.add_storage_read_write("output", KirType::F32);
    let input = mb.add_storage_read("input_data", KirType::F32);
    let kernel = mb.add_storage_read("kernel", KirType::F32);
    let p = mb.add_uniform("params", KirType::Struct(params));
    let mut f = mb.entry_builder();
    let i = element_index(&mut f, WG);
    let field = |f: &FnBuilder<'_>, at: u32| f.uniform_field(p, at, KirType::U32);
    let (kernel_len, stride, padding, input_len, output_len) =
        (field(&f, 0), field(&f, 1), field(&f, 2), field(&f, 3), field(&f, 4));
    let outside = f.ge(i, output_len);
    f.if_then(outside, |f| f.ret(None));
    let first = f.convert(i * stride, KirType::I32) - f.convert(padding, KirType::I32);
    let in_start = f.let_val("in_start", first);
    let zero = f.lit_f32(0.0);
    let sum = f.var_decl("sum", KirType::F32, Some(zero));
    let (start, step) = (f.lit_u32(0), f.lit_u32(1));
    f.for_range("k", start, kernel_len, step, |f, k| {
        let at = f.let_val("in_idx", in_start + f.convert(k, KirType::I32));
        let inside = f.and(f.ge(at, f.lit_i32(0)), f.lt(f.convert(at, KirType::U32), input_len));
        f.if_then(inside, |f| {
            let term = f.load(input, f.convert(at, KirType::U32)) * f.load(kernel, k);
            let next = f.read_var(sum) + term;
            f.assign_var(sum, next);
        });
    });
    let total = f.read_var(sum);
    f.store(output, i, total);
    f.finish();
    finish(mb, None)
}

/// Writes the indirect arguments of the next step of `iterate_until`: the template, or zeros
/// once the residual is within the tolerance (a NaN residual never is) so that the steps after
/// convergence dispatch no workgroups.
pub(super) fn until_gate_module() -> KernelModule {
    let mut mb = ModuleBuilder::new("until_gate", "main", [64, 1, 1]);
    let params = mb.add_struct_layout("Params", &[("tol", KirType::F32), ("step", KirType::U32), ("words", KirType::U32)]);
    let res = mb.add_storage_read("res", KirType::F32);
    let st = mb.add_storage_read_write("st", KirType::U32);
    let args = mb.add_storage_read_write("args", KirType::U32);
    let tmpl = mb.add_storage_read("tmpl", KirType::U32);
    let p = mb.add_uniform("p", KirType::Struct(params));
    let mut f = mb.entry_builder();
    let gid = f.builtin(BuiltinVar::GlobalInvocationId);
    let g = f.field(gid, 0, KirType::U32);
    let g = f.let_val("g", g);
    let (zero, one) = (f.lit_u32(0), f.lit_u32(1));
    let residual = f.load(res, zero);
    let residual = f.let_val("residual", residual);
    // Fast math may not honour NaN comparisons, so the bits are tested too.
    let bits = f.bitcast(residual, KirType::U32);
    let finite = f.le(bits & f.lit_u32(0x7fff_ffff), f.lit_u32(0x7f80_0000));
    let tol = f.uniform_field(p, 0, KirType::F32);
    let reached = f.and(finite, f.le(residual, tol));
    let hit = f.let_val("hit", reached);
    let stopped = f.ne(f.load(st, zero), zero);
    let done = f.let_val("done", f.or(stopped, hit));
    let first = f.and(f.eq(g, zero), f.eq(f.load(st, zero), zero));
    f.if_then(first, |f| {
        f.if_then(hit, |f| f.store(st, zero, one));
        let step = f.uniform_field(p, 1, KirType::U32);
        f.store(st, one, step + one);
    });
    let words = f.uniform_field(p, 2, KirType::U32);
    let within = f.lt(g, words);
    f.if_then(within, |f| {
        let value = f.select(done, zero, f.load(tmpl, g));
        f.store(args, g, value);
    });
    f.finish();
    finish(mb, None)
}

/// [`Builtin::MatmulSum`]: sums the partial products of a split product. A workgroup of 32x8
/// invocations covers 32 outputs, row `ty` of it summing every eighth slice from `ty`.
pub(super) fn matmul_sum_module() -> KernelModule {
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
