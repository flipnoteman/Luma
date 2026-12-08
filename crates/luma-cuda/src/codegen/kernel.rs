//! The kernel and its functions: the parameter ABI, the entry function and the hook.

use luma_core::BindingKind;
use luma_core::kir::*;

use super::fb::{Fb, Op, Val, align_of, llty, size_of};
use super::ops;

use super::{CudaArgAbi, CudaTranslated, DATALAYOUT, Em, FnCx, MAX_INLINE_UNIFORM, PARAM_BYTES, TBAA, TRIPLE};
use super::analysis::{Res, scan, ssa_locals};
use super::place::{scalar_val, sreg};

impl<'a> Em<'a> {
    /// Bytes of the kernel parameter area, laying each parameter out at its natural alignment.
    fn param_bytes(&self, n_lens: usize) -> usize {
        let m = self.m;
        // LumaGrid (16 bytes, align 4), then `luma_indirect` (8, align 8).
        let mut off = 16usize.next_multiple_of(4);
        off = off.next_multiple_of(8) + 8;
        for (i, b) in m.bindings.iter().enumerate() {
            if !self.active[i] {
                continue;
            }
            let (size, align) = match self.abi[i] {
                Some(CudaArgAbi::InlineUniform { size }) => (size, align_of(&b.elem_ty, &m.structs) as usize),
                _ => (8, 8),
            };
            off = off.next_multiple_of(align) + size;
        }
        for _ in 0..n_lens {
            off = off.next_multiple_of(4) + 4;
        }
        off
    }

    fn plan_abi(&mut self, lens: &[u32]) {
        let m = self.m;
        let mut uniforms: Vec<(usize, usize)> = (0..m.bindings.len())
            .filter(|&i| self.active[i] && m.bindings[i].kind == BindingKind::Uniform)
            .map(|i| (size_of(&m.bindings[i].elem_ty, &m.structs) as usize, i))
            .collect();
        for (i, b) in m.bindings.iter().enumerate() {
            if self.active[i] {
                self.abi[i] = Some(match b.kind {
                    BindingKind::Uniform => CudaArgAbi::UniformPtr,
                    BindingKind::Texture2d => CudaArgAbi::Texture,
                    BindingKind::Sampler => CudaArgAbi::Unbound,
                    BindingKind::StorageRead | BindingKind::StorageReadWrite => CudaArgAbi::DevicePtr,
                });
            }
        }
        // Smallest first: each uniform goes inline only if it is at most MAX_INLINE_UNIFORM bytes
        // and the whole parameter area, alignment padding included, stays within PARAM_BYTES.
        uniforms.sort();
        for (size, i) in uniforms {
            if size > MAX_INLINE_UNIFORM {
                continue;
            }
            self.abi[i] = Some(CudaArgAbi::InlineUniform { size });
            if self.param_bytes(lens.len()) > PARAM_BYTES {
                self.abi[i] = Some(CudaArgAbi::UniformPtr);
            }
        }
    }

    /// Moves what `fb` collected (declarations, helper functions) into the module and renders it.
    fn absorb(&mut self, mut fb: Fb) -> String {
        self.decls.append(&mut fb.decls);
        self.helpers.append(&mut fb.helpers);
        fb.finish()
    }

    fn function(&mut self, i: usize, f: &KirFunction) -> String {
        let r = self.res[i].clone();
        let mut fb = Fb::new();
        let mut cx = FnCx::new(&f.locals, &f.params);
        let mut params: Vec<String> = Vec::new();
        let rt = match &f.ret_ty {
            None => "void",
            Some(KirType::Scalar(s) | KirType::Atomic(s)) => llty(*s),
            Some(t) => {
                params.push("i8* %ret".into());
                cx.ret = Some(("%ret".into(), t.clone()));
                "void"
            }
        };
        for (k, (_, t)) in f.params.iter().enumerate() {
            match t {
                KirType::Scalar(s) | KirType::Atomic(s) => {
                    params.push(format!("{} %a{k}", llty(*s)));
                    cx.param_vals.push(scalar_val(*s, format!("%a{k}")));
                }
                KirType::Vec { elem, lanes } => {
                    let names: Vec<Op> = (0..*lanes).map(|l| format!("%a{k}_{l}")).collect();
                    params.extend(names.iter().map(|n| format!("{} {n}", llty(*elem))));
                    cx.param_vals.push(Val::Lanes { elem: *elem, ops: names });
                }
                _ => {
                    params.push(format!("i8* %a{k}"));
                    cx.param_vals.push(Val::Mem { ptr: format!("%a{k}"), ty: t.clone() });
                }
            }
        }
        params.extend(self.ctx_params(&r, &mut cx));
        for o in cx.grid.iter().chain(cx.binds.values()).chain(cx.shared.values()).chain(cx.privs.values()) {
            fb.mark_entry(o);
        }
        if let Some((ret, _)) = &cx.ret {
            fb.mark_entry(ret);
        }
        for v in &cx.param_vals {
            if let Val::Mem { ptr, .. } = v {
                fb.mark_entry(ptr);
            }
        }
        cx.ssa = ssa_locals(&f.locals, &f.body, &[]);
        cx.local_ptrs = f.locals.iter().enumerate().map(|(i, (_, t, _))| if cx.ssa[i] { Op::new() } else { fb.alloca(self.sz(t), self.al(t)) }).collect();
        self.jumps.clear();
        self.stmts(&mut fb, &f.body, &cx);
        if !fb.terminated {
            match &f.ret_ty {
                Some(KirType::Scalar(s) | KirType::Atomic(s)) => fb.ret(&format!("ret {} {}", llty(*s), ops::zero(*s))),
                _ => fb.ret("ret void"),
            }
        }
        let body = self.absorb(fb);
        format!("define internal {rt} @f{i}({}) alwaysinline nounwind {{\n{body}}}\n", params.join(", "))
    }

    /// The kernel definition and its function type (for the annotation node).
    fn kernel(&mut self, lens: &[u32]) -> (String, String, Vec<CudaArgAbi>) {
        let m = self.m;
        let [wx, wy, wz] = m.workgroup_size;
        let total = wx * wy * wz;
        let mut fb = Fb::new();
        let mut cx = FnCx::new(&m.entry_locals, &[]);
        let mut kparams: Vec<String> = vec!["%LumaGrid* byval align 4 %luma".into(), "i8* %luma_indirect".into()];
        let mut ktypes: Vec<String> = vec!["%LumaGrid*".into(), "i8*".into()];
        cx.grid = Some(fb.def_entry("bitcast %LumaGrid* %luma to i8*"));
        let ind: Op = "%luma_indirect".into();
        fb.mark_entry(&ind);
        let mut param_abis = Vec::new();
        for (i, d) in m.bindings.iter().enumerate() {
            if !self.active[i] {
                continue;
            }
            let abi = self.abi[i].unwrap_or(CudaArgAbi::DevicePtr);
            param_abis.push(abi);
            let i32_ = i as u32;
            match (d.kind, abi) {
                (BindingKind::StorageRead, _) => {
                    kparams.push(format!("i8* noalias %buf{i}"));
                    ktypes.push("i8*".into());
                    cx.binds.insert(i32_, format!("%buf{i}"));
                    fb.mark_entry(&format!("%buf{i}"));
                }
                (BindingKind::StorageReadWrite, _) => {
                    kparams.push(format!("i8* %buf{i}"));
                    ktypes.push("i8*".into());
                    cx.binds.insert(i32_, format!("%buf{i}"));
                    fb.mark_entry(&format!("%buf{i}"));
                }
                (BindingKind::Uniform, CudaArgAbi::InlineUniform { size }) => {
                    let n = size.max(1);
                    let a = align_of(&d.elem_ty, &m.structs);
                    kparams.push(format!("[{n} x i8]* byval align {a} %unib{i}"));
                    ktypes.push(format!("[{n} x i8]*"));
                    let p = fb.def_entry(&format!("bitcast [{n} x i8]* %unib{i} to i8*"));
                    cx.binds.insert(i32_, p);
                }
                (BindingKind::Texture2d, _) => {
                    kparams.push(format!("i64 %tex{i}"));
                    ktypes.push("i64".into());
                    let p = fb.def_entry(&format!("inttoptr i64 %tex{i} to i8*"));
                    cx.binds.insert(i32_, p);
                }
                (BindingKind::Sampler, _) => {}
                (BindingKind::Uniform, _) => {
                    kparams.push(format!("i8* noalias %uni{i}"));
                    ktypes.push("i8*".into());
                    cx.binds.insert(i32_, format!("%uni{i}"));
                    fb.mark_entry(&format!("%uni{i}"));
                }
            }
        }
        for l in lens {
            kparams.push(format!("i32 %_luma_len{l}"));
            ktypes.push("i32".into());
            cx.lens.insert(*l, format!("%_luma_len{l}"));
        }

        // 1. Thread coordinates.
        // A dimension of one is never anything but 0 at launch.
        let w = [wx, wy, wz];
        let tid: Vec<Op> = (0..3).map(|k| if w[k] == 1 { "0".to_string() } else { sreg(&mut fb, "tid", k) }).collect();
        let ctaid: Vec<Op> = (0..3).map(|k| sreg(&mut fb, "ctaid", k)).collect();
        let nctaid: Vec<Op> = (0..3).map(|k| sreg(&mut fb, "nctaid", k)).collect();
        let t = fb.def(&format!("mul i32 {}, {wy}", tid[2]));
        let t = fb.def(&format!("add i32 {}, {t}", tid[1]));
        let t = fb.def(&format!("mul i32 {t}, {wx}"));
        let linear = fb.def(&format!("add i32 {}, {t}", tid[0]));

        // 2. Indirect-dispatch guard.
        let has_ind = fb.def(&format!("icmp ne i8* {ind}, null"));
        let chk = fb.label();
        let go = fb.label();
        let bail = fb.label();
        fb.cond_br(&has_ind, &chk, &go);
        fb.start(&chk);
        let mut oob: Op = "false".into();
        for (k, c) in ctaid.iter().enumerate() {
            let lim = fb.load(&ind, 4 * k as u32, ScalarTy::U32, true);
            let c = fb.def(&format!("icmp uge i32 {c}, {lim}"));
            oob = if k == 0 { c } else { fb.def(&format!("or i1 {oob}, {c}")) };
        }
        fb.cond_br(&oob, &bail, &go);
        fb.start(&bail);
        fb.ret("ret void");
        fb.start(&go);

        // 3. Workgroup memory, zero-initialised cooperatively.
        let mut any_init = false;
        for i in 0..m.shared.len() {
            let bytes = self.shared_bytes(i as u32);
            let n = bytes.max(1);
            let p = fb.def_entry(&format!(
                "addrspacecast i8 addrspace(3)* getelementptr inbounds ([{n} x i8], [{n} x i8] addrspace(3)* @sh{i}, i64 0, i64 0) to i8*"
            ));
            cx.shared.insert(i as u32, p.clone());
            if self.init_shared {
                any_init = true;
                // Cleared with the widest aligned stores the size allows: a byte store per thread and byte made the
                // zeroing of a 16 KiB workgroup array the longest part of a small batched solve.
                let w: u32 = if bytes.is_multiple_of(16) && self.shared_align(i as u32) >= 16 {
                    16
                } else if bytes.is_multiple_of(4) {
                    4
                } else {
                    1
                };
                let zp = fb.alloca(4, 4);
                let start = if w == 1 { linear.clone() } else { fb.def(&format!("mul i32 {linear}, {w}")) };
                fb.store(&zp, 0, ScalarTy::U32, &start, false);
                let (head, body, exit) = (fb.label(), fb.label(), fb.label());
                fb.start(&head);
                let z = fb.load(&zp, 0, ScalarTy::U32, false);
                let c = fb.def(&format!("icmp ult i32 {z}, {bytes}"));
                fb.cond_br(&c, &body, &exit);
                fb.start(&body);
                let z64 = fb.def(&format!("zext i32 {z} to i64"));
                let q = fb.gep(&p, &z64);
                match w {
                    16 => {
                        let qv = fb.def(&format!("bitcast i8* {q} to <4 x i32>*"));
                        fb.ins(&format!("store <4 x i32> zeroinitializer, <4 x i32>* {qv}, align 16"));
                    }
                    4 => {
                        let qv = fb.def(&format!("bitcast i8* {q} to i32*"));
                        fb.ins(&format!("store i32 0, i32* {qv}, align 4"));
                    }
                    _ => fb.ins(&format!("store i8 0, i8* {q}")),
                }
                let zn = fb.def(&format!("add i32 {z}, {}", total * w));
                fb.store(&zp, 0, ScalarTy::U32, &zn, false);
                fb.br(&head);
                fb.start(&exit);
            }
        }
        if any_init {
            fb.declare("declare void @llvm.nvvm.barrier0()");
            fb.ins("call void @llvm.nvvm.barrier0()");
        }

        // 4. Privates and locals.
        for (i, p) in m.privates.iter().enumerate() {
            let ptr = fb.alloca(self.sz(&p.ty), self.al(&p.ty));
            cx.privs.insert(i as u32, ptr);
        }
        let builtin_locals: Vec<LocalId> = m.entry_builtins.iter().map(|(_, l)| *l).collect();
        cx.ssa = ssa_locals(&m.entry_locals, &m.entry_body, &builtin_locals);
        cx.local_ptrs = m.entry_locals.iter().enumerate().map(|(i, (_, t, _))| if cx.ssa[i] { Op::new() } else { fb.alloca(self.sz(t), self.al(t)) }).collect();
        for (i, p) in m.privates.iter().enumerate() {
            let ptr = cx.privs[&(i as u32)].clone();
            match &p.init {
                Some(e) => {
                    let v = self.expr(&mut fb, e, &cx);
                    self.write_place(&mut fb, &ptr, &p.ty, &v, true);
                }
                None => self.zero(&mut fb, &ptr, &p.ty),
            }
        }

        // 5. Builtins: SSA values where the local is never written, else stored to its slot.
        for (b, l) in &m.entry_builtins {
            let vals: Vec<Op> = match b {
                BuiltinVar::GlobalInvocationId => (0..3)
                    .map(|k| {
                        let t = fb.def(&format!("mul i32 {}, {}", ctaid[k], w[k]));
                        fb.def(&format!("add i32 {t}, {}", tid[k]))
                    })
                    .collect(),
                BuiltinVar::LocalInvocationId => tid.clone(),
                BuiltinVar::LocalInvocationIndex => vec![linear.clone()],
                BuiltinVar::WorkgroupId => ctaid.clone(),
                BuiltinVar::NumWorkgroups => {
                    let (from_ind, from_grid, done) = (fb.label(), fb.label(), fb.label());
                    fb.cond_br(&has_ind, &from_ind, &from_grid);
                    fb.start(&from_ind);
                    let loaded: Vec<Op> = (0..3).map(|k| fb.load(&ind, 4 * k as u32, ScalarTy::U32, true)).collect();
                    fb.br(&done);
                    fb.start(&from_grid);
                    fb.br(&done);
                    fb.start(&done);
                    (0..3).map(|k| fb.def(&format!("phi i32 [ {}, %{from_ind} ], [ {}, %{from_grid} ]", loaded[k], nctaid[k]))).collect()
                }
                BuiltinVar::SubgroupInvocationId => vec![ops::lane_id(&mut fb)],
                BuiltinVar::SubgroupSize => vec!["32".to_string()],
            };
            self.bind_local(&mut fb, &cx, *l, vals);
        }

        // 6. Body.
        self.jumps.clear();
        self.stmts(&mut fb, &m.entry_body, &cx);
        if !fb.terminated {
            fb.ret("ret void");
        }
        let body = self.absorb(fb);
        let def = format!("define void @luma_main({}) nounwind {{\n{body}}}\n", kparams.join(", "));
        (def, format!("void ({})*", ktypes.join(", ")), param_abis)
    }

    /// Bytes of the global behind shared variable `i`.
    /// The alignment the global of shared variable `i` is declared with: 16 where the zeroing stores 16 bytes at a time.
    fn shared_align(&self, i: u32) -> u32 {
        let a = align_of(&self.m.shared[i as usize].elem_ty, &self.m.structs);
        if self.init_shared && self.shared_bytes(i).is_multiple_of(16) { a.max(16) } else { a }
    }

    fn shared_bytes(&self, i: u32) -> u32 {
        let d = &self.m.shared[i as usize];
        match d.len {
            Some(n) => n * self.shared_stride(i),
            None => self.sz(&d.elem_ty),
        }
    }

    pub(super) fn run(mut self) -> CudaTranslated {
        let m = self.m;
        let live = m.reachable_functions();

        // Resources per function, closed over calls.
        let direct: Vec<Res> = m.functions.iter().map(|f| scan(&f.body)).collect();
        let mut total = direct.clone();
        loop {
            let mut changed = false;
            for i in 0..total.len() {
                for c in direct[i].calls.clone() {
                    let other = total[c as usize].clone();
                    if total[i].merge(&other) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.res = total;
        let mut entry_res = scan(&m.entry_body);
        for c in entry_res.calls.clone() {
            let o = self.res[c as usize].clone();
            entry_res.merge(&o);
        }
        let lens: Vec<u32> = entry_res.lens.iter().copied().filter(|&b| self.active.get(b as usize).copied().unwrap_or(false)).collect();
        self.plan_abi(&lens);

        let mut fns = String::new();
        for (i, f) in m.functions.iter().enumerate() {
            if live[i] {
                fns.push_str(&self.function(i, f));
            }
        }
        let (kernel, ktype, param_abis) = self.kernel(&lens);

        let [wx, wy, wz] = m.workgroup_size;
        let mut src = String::new();
        src.push_str(&format!("; {}\n", m.label.replace(['\n', '\r'], " ")));
        src.push_str(TRIPLE);
        src.push_str(DATALAYOUT);
        src.push_str("%LumaGrid = type { [3 x i32], i32 }\n");
        for i in 0..m.shared.len() {
            let n = self.shared_bytes(i as u32).max(1);
            let a = self.shared_align(i as u32);
            src.push_str(&format!("@sh{i} = internal addrspace(3) global [{n} x i8] undef, align {a}\n"));
        }
        for h in self.helpers.values() {
            src.push_str(h);
        }
        src.push_str(&fns);
        src.push_str(&kernel);
        for d in &self.decls {
            src.push_str(d);
            src.push('\n');
        }
        src.push_str("!nvvm.annotations = !{!20}\n");
        src.push_str(&format!("!20 = !{{{ktype} @luma_main, !\"kernel\", i32 1, !\"maxntidx\", i32 {wx}, !\"maxntidy\", i32 {wy}, !\"maxntidz\", i32 {wz}}}\n"));
        src.push_str("!nvvmir.version = !{!21}\n!21 = !{i32 2, i32 0}\n");
        src.push_str(TBAA);

        CudaTranslated { source: src, param_abis, array_lengths: lens, counted: !self.nuw.is_empty() }
    }

    /// The NVVM IR of an epilogue hook (see [`emit_hook`]): function 0 of the module behind a plain `luma_epi` that takes the
    /// extra operands as 64-bit addresses.
    pub(super) fn run_hook(mut self) -> Result<String, String> {
        let m = self.m;
        let live = m.reachable_functions();
        let direct: Vec<Res> = m.functions.iter().map(|f| scan(&f.body)).collect();
        let mut total = direct.clone();
        loop {
            let mut changed = false;
            for i in 0..total.len() {
                for c in direct[i].calls.clone() {
                    let other = total[c as usize].clone();
                    if total[i].merge(&other) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.res = total;
        let Some(hook) = m.functions.first() else { return Err("the hook module has no function".into()) };
        let r = self.res[0].clone();
        if r.grid || !r.shared.is_empty() || !r.privs.is_empty() || !r.lens.is_empty() {
            return Err("an epilogue hook reads only its operands".into());
        }
        if hook.ret_ty != Some(KirType::Scalar(ScalarTy::F32)) {
            return Err("an epilogue hook returns an f32".into());
        }
        let extras = m.bindings.len().saturating_sub(1);
        if extras > 4 || r.binds.iter().any(|&b| b as usize >= extras) {
            return Err("an epilogue hook reads at most four extra operands".into());
        }
        let mut fns = String::new();
        for (i, f) in m.functions.iter().enumerate() {
            if i == 0 || live[i] {
                fns.push_str(&self.function(i, f));
            }
        }
        let mut params: Vec<String> = Vec::new();
        let mut args: Vec<String> = Vec::new();
        for (k, (_, t)) in hook.params.iter().enumerate() {
            let KirType::Scalar(s) = t else { return Err("an epilogue hook takes scalar parameters".into()) };
            params.push(format!("{} %a{k}", llty(*s)));
            args.push(format!("{} %a{k}", llty(*s)));
        }
        let mut body = String::new();
        for b in 0..extras {
            params.push(format!("i64 %p{b}"));
        }
        for &b in &r.binds {
            // Global memory: the operands are device buffers (the cast lets NVVM load them from the global space).
            body.push_str(&format!("  %g{b} = inttoptr i64 %p{b} to i8 addrspace(1)*\n  %buf{b} = addrspacecast i8 addrspace(1)* %g{b} to i8*\n"));
            args.push(format!("i8* %buf{b}"));
        }
        let mut src = String::new();
        src.push_str(&format!("; {}\n", m.label.replace(['\n', '\r'], " ")));
        src.push_str(TRIPLE);
        src.push_str(DATALAYOUT);
        for h in self.helpers.values() {
            src.push_str(h);
        }
        src.push_str(&fns);
        src.push_str(&format!("define float @luma_epi({}) nounwind {{\nentry:\n{body}  %r = call float @f0({})\n  ret float %r\n}}\n", params.join(", "), args.join(", ")));
        for d in &self.decls {
            src.push_str(d);
            src.push('\n');
        }
        src.push_str("!nvvmir.version = !{!21}\n!21 = !{i32 2, i32 0}\n");
        src.push_str(TBAA);
        Ok(src)
    }

}
