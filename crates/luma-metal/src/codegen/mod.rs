//! Kernel IR to Metal Shading Language.
//!
//! Pure Rust and OS independent: the MSL text is produced anywhere and only compiled by the Metal
//! runtime compiler on Apple hardware.
//!
//! ABI of the emitted `luma_main` kernel:
//!
//! - `buffer(0)`: `LumaGrid` (16 bytes: `packed_uint3 size; uint _pad`).
//! - [`MslAbi::Direct`]: the *active* buffer bindings (those `used` selects, ascending) at
//!   `buffer(1..=m)` and, when the kernel calls `arrayLength`, one `constant uint*` of element counts
//!   (ascending binding order, see [`MslTranslated::array_lengths`]) at `buffer(m + 1)`. Used when the
//!   total buffer slot count is at most 31.
//! - [`MslAbi::ArgBuffer`]: `constant LumaArgs& _luma_args` at `buffer(1)`, holding one 64-bit
//!   pointer per active buffer binding followed by the `uint` element counts.
//! - Active texture and sampler bindings are direct parameters in both ABIs, numbered from 0 in
//!   ascending binding order in the `texture(t)` and `sampler(s)` namespaces, which share no slots
//!   with the buffers.
//!
//! Every name in the output is numeric-prefixed (`b3`, `l7`, `f0`, `S2`, `m1`, ...) so no WGSL name
//! can collide with an MSL or C++ keyword.

mod expr;
mod helpers;
mod layout;
mod params;
mod place;
mod stmt;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use luma_core::BindingKind;
use luma_core::kir::*;

use self::helpers::{Res, atomic_res, builtin_attr, lvalue_res};

/// How the active bindings reach the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MslAbi {
    Direct,
    ArgBuffer,
}

/// The result of lowering one [`KernelModule`].
#[derive(Clone, Debug)]
pub struct MslTranslated {
    pub source: String,
    pub entry_name: String,
    pub abi: MslAbi,
    /// Bindings whose element count the kernel reads (`arrayLength`), ascending. The runtime packs
    /// `bytes / element_stride` of each, in this order, into the length buffer (Direct) or after the
    /// pointers of `LumaArgs` (ArgBuffer).
    pub array_lengths: Vec<u32>,
}

/// Whether a binding is a texture or a sampler, passed outside the buffer slots.
fn is_image(d: &BindingDecl) -> bool {
    matches!(d.kind, BindingKind::Texture2d | BindingKind::Sampler)
}

/// The sampler fetches that filter or gather use: the first one the module declares.
fn sampler_binding(m: &KernelModule) -> Option<u32> {
    m.bindings.iter().position(|d| d.kind == BindingKind::Sampler).map(|b| b as u32)
}

const LANES: [&str; 4] = ["x", "y", "z", "w"];
const MIN_I32: &str = "(-2147483647 - 1)";

struct Em<'a> {
    res: Vec<Res>,
    m: &'a KernelModule,
    /// Whether each binding number is passed to the kernel.
    rank: Vec<Option<usize>>,
    lens: Vec<u32>,
    helpers: BTreeMap<String, String>,
    strided: bool,
    locals: Vec<(String, KirType, bool)>,
    params: Vec<(String, KirType)>,
    hoisted: HashSet<u32>,
    labels: u32,
}

/// Lowers `module` to MSL. `used[b]` says whether binding `b` is passed to the kernel; `None`
/// passes all of them.
pub fn emit(module: &KernelModule, used: Option<&[bool]>) -> MslTranslated {
    emit_with_workgroup_init(module, used, true)
}

/// Like [`emit`]; `initialize` zero-fills workgroup memory at kernel start (WGSL semantics, needed
/// for untrusted kernels). Trusted kernels that initialize it themselves pass `false`.
pub fn emit_with_workgroup_init(module: &KernelModule, used: Option<&[bool]>, initialize: bool) -> MslTranslated {
    let m = module;
    let mut rank = vec![None; m.bindings.len()];
    let mut next = 0;
    for (b, r) in rank.iter_mut().enumerate() {
        if used.is_none_or(|u| u.get(b).copied().unwrap_or(false)) {
            *r = Some(next);
            next += 1;
        }
    }

    // Element counts the kernel reads.
    let reachable = m.reachable_functions();
    let mut lens: Vec<u32> = Vec::new();
    let mut scan = |block: &[Stmt]| {
        walk_stmts(block, &mut |s| {
            s.for_each_expr(&mut |e| {
                e.walk(&mut |x| {
                    if let Expr::ArrayLength { binding } = x
                        && rank.get(*binding as usize).is_some_and(|r| r.is_some())
                        && !lens.contains(binding)
                    {
                        lens.push(*binding);
                    }
                })
            })
        });
    };
    scan(&m.entry_body);
    for (f, live) in m.functions.iter().zip(&reachable) {
        if *live {
            scan(&f.body);
        }
    }
    lens.sort_unstable();

    let buffers = (0..m.bindings.len()).filter(|&b| rank[b].is_some() && !is_image(&m.bindings[b])).count();
    let slots = 1 + buffers + usize::from(!lens.is_empty());
    let abi = if slots <= 31 { MslAbi::Direct } else { MslAbi::ArgBuffer };

    let mut res: Vec<Res> = vec![Res::default(); m.functions.len()];
    for (f, r) in m.functions.iter().zip(res.iter_mut()) {
        walk_stmts(&f.body, &mut |s| {
            match s {
                Stmt::Store { binding, .. } => {
                    r.binds.insert(*binding);
                }
                Stmt::SharedStore { shared, .. } => {
                    r.shared.insert(*shared);
                }
                Stmt::Assign { dst, .. } => lvalue_res(dst, r),
                Stmt::AtomicStore { target, .. }
                | Stmt::AtomicRmw { target, .. }
                | Stmt::AtomicCompareExchange { target, .. } => atomic_res(target, r),
                _ => {}
            }
            s.for_each_expr(&mut |e| {
                e.walk(&mut |x| match x {
                    Expr::UniformRead { binding, .. } | Expr::Load { binding, .. } | Expr::StorageRead { binding, .. } => {
                        r.binds.insert(*binding);
                    }
                    Expr::Texture { op, binding, .. } => {
                        r.binds.insert(*binding);
                        if !matches!(op, TextureOp::Load)
                            && let Some(sampler) = sampler_binding(m)
                        {
                            r.binds.insert(sampler);
                        }
                    }
                    Expr::SharedLoad { shared, .. } | Expr::SharedRead { shared, .. } => {
                        r.shared.insert(*shared);
                    }
                    Expr::Private(_) => r.privs = true,
                    Expr::GridSize(_) => r.grid = true,
                    Expr::ArrayLength { binding } => {
                        if rank.get(*binding as usize).is_some_and(|x| x.is_some()) {
                            r.lens = true;
                        }
                    }
                    Expr::AtomicLoad { target, .. } => atomic_res(target, r),
                    Expr::Call { func, .. } => {
                        r.calls.insert(func.0);
                    }
                    _ => {}
                })
            });
        });
    }
    loop {
        let mut changed = false;
        for i in 0..res.len() {
            for c in res[i].calls.clone() {
                let callee = res[c as usize].clone();
                let r = &mut res[i];
                let before = (r.grid, r.lens, r.privs, r.binds.len(), r.shared.len());
                r.grid |= callee.grid;
                r.lens |= callee.lens;
                r.privs |= callee.privs;
                r.binds.extend(callee.binds);
                r.shared.extend(callee.shared);
                changed |= before != (r.grid, r.lens, r.privs, r.binds.len(), r.shared.len());
            }
        }
        if !changed {
            break;
        }
    }

    let mut em = Em {
        res,
        m,
        rank,
        lens,
        helpers: BTreeMap::new(),
        strided: false,
        locals: Vec::new(),
        params: Vec::new(),
        hoisted: HashSet::new(),
        labels: 0,
    };

    // Structs, dependencies first.
    let mut structs = String::new();
    let mut done = vec![false; m.structs.len()];
    fn visit(em: &mut Em, i: usize, done: &mut Vec<bool>, out: &mut String) {
        if done[i] {
            return;
        }
        done[i] = true;
        let m = em.m;
        fn deps(t: &KirType, v: &mut Vec<usize>) {
            match t {
                KirType::Struct(s) => v.push(*s as usize),
                KirType::Array { elem, .. } => deps(elem, v),
                _ => {}
            }
        }
        let mut d = Vec::new();
        for f in &m.structs[i].fields {
            deps(&f.ty, &mut d);
        }
        for j in d {
            visit(em, j, done, out);
        }
        em.struct_text(i, out);
    }
    for i in 0..m.structs.len() {
        visit(&mut em, i, &mut done, &mut structs);
    }

    // Privates.
    let mut privs = String::new();
    if !m.privates.is_empty() {
        privs.push_str("struct _LumaPriv {\n    uint _d;\n");
        for (i, p) in m.privates.iter().enumerate() {
            let t = em.ty(&p.ty, false);
            let _ = writeln!(privs, "    {t} p{i};");
        }
        privs.push_str("};\n");
    }

    // Helper functions.
    let mut funcs = String::new();
    let mut prototypes = String::new();
    for (i, f) in m.functions.iter().enumerate() {
        if !reachable[i] {
            continue;
        }
        em.locals = f.locals.clone();
        em.params = f.params.clone();
        em.hoisted.clear();
        let mut ps = em.ctx_params(i);
        for (j, (_, t)) in f.params.iter().enumerate() {
            let t = em.ty(t, false);
            ps.push(format!("{t} a{j}"));
        }
        let ret = match &f.ret_ty {
            Some(t) => em.ty(t, false),
            None => "void".to_owned(),
        };
        let signature = format!("static inline __attribute__((always_inline)) {ret} f{i}({})", ps.join(", "));
        let _ = writeln!(prototypes, "{signature};");
        let _ = writeln!(funcs, "{signature} {{");
        em.block(&f.body, &mut funcs, 1);
        funcs.push_str("}\n");
    }

    // Kernel.
    em.locals = m.entry_locals.clone();
    em.params = Vec::new();
    em.hoisted.clear();
    let mut args: Vec<String> = vec!["constant LumaGrid& luma [[buffer(0)]]".to_owned()];
    let mut args_struct = String::new();
    let mut prologue = String::new();
    let active = em.active();
    match abi {
        MslAbi::Direct => {
            let mut slot = 1;
            for b in active.iter().filter(|&&b| !is_image(&m.bindings[b as usize])) {
                let p = em.binding_param(*b);
                args.push(format!("{p} [[buffer({slot})]]"));
                slot += 1;
            }
            if !em.lens.is_empty() {
                args.push(format!("constant uint* _luma_lengths [[buffer({slot})]]"));
                prologue.push_str("    constant uint* _ll = _luma_lengths;\n");
            }
        }
        MslAbi::ArgBuffer => {
            args.push("constant LumaArgs& _luma_args [[buffer(1)]]".to_owned());
            args_struct.push_str("struct LumaArgs {\n");
            for b in active.iter().filter(|&&b| !is_image(&m.bindings[b as usize])) {
                let space = em.binding_space(*b);
                let e = em.binding_elem(*b);
                let _ = writeln!(args_struct, "    {space} {e}* b{b};");
                let d = &m.bindings[*b as usize];
                if d.is_unsized_array {
                    let restrict = if matches!(d.elem_ty, KirType::Atomic(_)) { "" } else { " __restrict" };
                    let _ = writeln!(prologue, "    {space} {e}*{restrict} b{b} = _luma_args.b{b};");
                } else {
                    let _ = writeln!(prologue, "    {space} {e}& b{b} = *_luma_args.b{b};");
                }
            }
            if !em.lens.is_empty() {
                let _ = writeln!(args_struct, "    uint _lens[{}];", em.lens.len());
                prologue.push_str("    constant uint* _ll = _luma_args._lens;\n");
            }
            args_struct.push_str("};\n");
        }
    }
    let (mut textures, mut samplers) = (0, 0);
    for b in active.iter().filter(|&&b| is_image(&m.bindings[b as usize])) {
        let p = em.binding_param(*b);
        if m.bindings[*b as usize].kind == BindingKind::Texture2d {
            args.push(format!("{p} [[texture({textures})]]"));
            textures += 1;
        } else {
            args.push(format!("{p} [[sampler({samplers})]]"));
            samplers += 1;
        }
    }
    for (k, (b, _)) in m.entry_builtins.iter().enumerate() {
        let t = em.ty(&b.ty(), false);
        args.push(format!("{t} _bi{k} [[{}]]", builtin_attr(*b)));
    }
    let reuse = m.entry_builtins.iter().position(|(b, _)| *b == BuiltinVar::LocalInvocationIndex);
    let init_shared = initialize && !m.shared.is_empty();
    let tidx = match reuse {
        Some(k) => format!("_bi{k}"),
        None => "_tidx".to_owned(),
    };
    if init_shared && reuse.is_none() {
        args.push("uint _tidx [[thread_index_in_threadgroup]]".to_owned());
    }

    let mut body = String::new();
    body.push_str(&prologue);
    for (k, (b, l)) in m.entry_builtins.iter().enumerate() {
        let t = em.ty(&b.ty(), false);
        let _ = writeln!(body, "    const {t} l{} = _bi{k};", l.0);
    }
    for (i, s) in m.shared.iter().enumerate() {
        let t = em.ty(&s.elem_ty, false);
        match s.len {
            Some(n) => {
                let _ = writeln!(body, "    threadgroup {t} s{i}[{n}];");
            }
            None => {
                let _ = writeln!(body, "    threadgroup {t} s{i};");
            }
        }
    }
    if init_shared {
        let wg: u64 = m.workgroup_size.iter().map(|&x| u64::from(x.max(1))).product();
        for (i, s) in m.shared.iter().enumerate() {
            let atomic = matches!(s.elem_ty, KirType::Atomic(_));
            let zero = em.zero(&s.elem_ty);
            let target = match s.len {
                Some(_) => format!("s{i}[_z]"),
                None => format!("s{i}"),
            };
            let stmt = if atomic {
                format!("atomic_store_explicit(&{target}, 0, memory_order_relaxed);")
            } else {
                format!("{target} = {zero};")
            };
            match s.len {
                Some(n) => {
                    let _ = writeln!(body, "    for (uint _z = {tidx}; _z < {n}u; _z += {wg}u) {{ {stmt} }}");
                }
                None => {
                    let _ = writeln!(body, "    if ({tidx} == 0u) {{ {stmt} }}");
                }
            }
        }
        body.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    if !m.privates.is_empty() {
        body.push_str("    _LumaPriv _pv{};\n");
    }
    for (i, p) in m.privates.iter().enumerate() {
        if let Some(init) = &p.init {
            let e = em.expr(init);
            let _ = writeln!(body, "    _pv.p{i} = {e};");
        }
    }
    em.block(&m.entry_body, &mut body, 1);

    let wg_total: u64 = m.workgroup_size.iter().map(|&x| u64::from(x.max(1))).product();
    let entry_name = "luma_main".to_owned();

    let mut src = String::new();
    src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
    if m.uses_exact_f32 {
        src.push_str("#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n");
    } else {
        // The runtime compiles in safe math (a sum keeps its order); a multiply and an add still fuse, wherever they are written.
        src.push_str("#pragma METAL fp contract(fast)\n");
    }
    src.push_str("struct LumaGrid { packed_uint3 size; uint _pad; };\n");
    src.push_str("static_assert(sizeof(LumaGrid) == 16, \"LumaGrid layout\");\n");
    if em.strided {
        src.push_str("template <typename T, uint PAD> struct _LumaStrided { T v; uchar _p[PAD]; };\n");
    }
    src.push_str(&structs);
    for h in em.helpers.values() {
        src.push_str(h);
    }
    src.push_str(&args_struct);
    src.push_str(&privs);
    src.push_str(&prototypes);
    src.push_str(&funcs);
    let _ = writeln!(src, "[[max_total_threads_per_threadgroup({wg_total})]]");
    let _ = writeln!(src, "kernel void {entry_name}(\n    {}) {{", args.join(",\n    "));
    src.push_str(&body);
    src.push_str("}\n");

    MslTranslated { source: src, entry_name, abi, array_lengths: em.lens }
}
