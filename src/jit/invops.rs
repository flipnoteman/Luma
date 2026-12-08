//! The per-invocation work of a kernel, counted from the Kernel IR the code generator built (COST-MODEL §3.1 revision 3, `ops_inv`).
//!
//! A kernel's time is `elements * ops_elem + invocations * ops_inv` operations: what an invocation does however many elements it
//! computes (the conversions of the program's scalar operands, the operators on them, the element index) is paid once per invocation, so
//! coarsening amortises it. The count is read off the generated IR, never fitted; `tools/w5replay.py` checks it against the measured
//! coarsening curves (REPLAY.md §5.2).

use std::collections::HashSet;

/// A hash of the text of `e`, written into the hasher as it is formatted (no string is built: the walk runs in the call that generated the
/// kernel, and a string per operand was most of its cost).
fn fingerprint(e: &luma_core::kir::Expr) -> u64 {
    use std::fmt::Write;
    use std::hash::Hasher;
    struct Sink(crate::gpu::hash::FxHasher);
    impl Write for Sink {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0.write(text.as_bytes());
            Ok(())
        }
    }
    let mut sink = Sink(crate::gpu::hash::FxHasher::default());
    let _ = write!(sink, "{e:?}");
    sink.0.finish()
}

/// What a kernel's invocation does that does not depend on the element it computes, counted from the generated Kernel IR: the operators
/// whose operands are literals, uniform reads and the launch size only (the conversions and arithmetic on the program's scalar operands:
/// one evaluation per invocation however many elements it computes, since the compiler shares equal ones, so each distinct one counts
/// once), and the operators that make the element index `i` from the builtins. The `f64` operations are counted apart from the rest (the
/// weight of one is the device's, known where the count is used, not where it is made), and so are the uniform reads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct InvOps {
    /// Operations that are not `f64` ones, each one `f32` operation.
    pub(crate) narrow: f64,
    /// `f64` operations.
    pub(crate) wide: f64,
    /// Uniform reads (not operations, see below).
    pub(crate) reads: usize,
}

impl InvOps {
    /// The operations of one invocation in units of one `f32` operation, an `f64` one weighing `f64_factor`.
    pub(crate) fn ops(&self, f64_factor: f64) -> f64 {
        self.narrow + self.wide * f64_factor
    }
}

pub(crate) fn invocation_ops(module: &luma_core::kir::KernelModule) -> InvOps {
    use luma_core::kir::{AccessStep, Expr, LValue, ScalarTy, Stmt};
    const BUILTIN: u8 = 1;
    const DATA: u8 = 2;
    struct Walk<'a> {
        module: &'a luma_core::kir::KernelModule,
        deps: Vec<u8>,
        seen: HashSet<u64>,
        ops: InvOps,
    }
    impl Walk<'_> {
        fn count(&mut self, e: &Expr, ty: Option<ScalarTy>) {
            if self.seen.insert(fingerprint(e)) {
                if ty == Some(ScalarTy::F64) {
                    self.ops.wide += 1.0;
                } else {
                    self.ops.narrow += 1.0;
                }
            }
        }

        fn expr(&mut self, e: &Expr) -> u8 {
            let mut children = 0u8;
            e.for_each_child(&mut |child| children |= self.expr_ref(child));
            match e {
                Expr::LitBool(_) | Expr::LitU32(_) | Expr::LitI32(_) | Expr::LitF16(_) | Expr::LitF32(_) | Expr::LitF64(_) | Expr::ZeroVal(_) | Expr::FnParam(_) | Expr::GridSize(_) | Expr::Private(_) => 0,
                Expr::Local(id) => self.deps.get(id.0 as usize).copied().unwrap_or(DATA),
                Expr::Load { .. } | Expr::StorageRead { .. } | Expr::SharedLoad { .. } | Expr::SharedRead { .. } | Expr::AtomicLoad { .. } | Expr::Subgroup { .. } | Expr::ArrayLength { .. } | Expr::Texture { .. } => children | DATA,
                Expr::UniformRead { .. } => {
                    // A uniform read is a load every lane of a warp shares (one broadcast through the constant cache), not an arithmetic
                    // operation of the invocation: it is counted for the trace, not in the operations. `fusion/wide_scalars` (192 scalars
                    // against 256 operations per element) ran within 2 % with 1 and with 8 elements per invocation on both GPUs and both
                    // backends, where one operation per read estimated 38 % less.
                    if children == 0 && self.seen.insert(fingerprint(e)) {
                        self.ops.reads += 1;
                    }
                    children
                }
                Expr::Access { .. } | Expr::Swizzle { .. } | Expr::Compose { .. } | Expr::Splat { .. } => children,
                Expr::Unary { ty, .. } | Expr::Binary { ty, .. } | Expr::Ternary { ty, .. } => {
                    if children == 0 {
                        self.count(e, ty.elem_scalar());
                    }
                    children
                }
                Expr::Cast { dst_ty, .. } => {
                    if children == 0 {
                        self.count(e, dst_ty.elem_scalar());
                    }
                    children
                }
                Expr::Call { ty, .. } => {
                    if children == 0 {
                        self.count(e, ty.as_ref().and_then(|ty| ty.elem_scalar()));
                    }
                    children
                }
            }
        }

        fn expr_ref(&mut self, e: &Expr) -> u8 {
            self.expr(e)
        }

        /// The operators of `e`, whatever they depend on.
        fn operators(e: &Expr) -> f64 {
            let mut n = f64::from(u8::from(matches!(e, Expr::Unary { .. } | Expr::Binary { .. } | Expr::Ternary { .. } | Expr::Cast { .. } | Expr::Call { .. })));
            e.for_each_child(&mut |child| n += Self::operators(child));
            n
        }

        fn path(&mut self, path: &[AccessStep]) -> u8 {
            let mut d = 0;
            for step in path {
                if let AccessStep::Index(e) = step {
                    d |= self.expr(e);
                }
            }
            d
        }

        fn lvalue(&mut self, lv: &LValue, d: u8) {
            match lv {
                LValue::Local(id) => {
                    if let Some(slot) = self.deps.get_mut(id.0 as usize) {
                        *slot |= d;
                    }
                }
                LValue::Index { base, index } => {
                    self.expr(index);
                    self.lvalue(base, d);
                }
                LValue::Field { base, .. } => self.lvalue(base, d),
                LValue::Storage { path, .. } | LValue::Shared { path, .. } => {
                    self.path(path);
                }
                LValue::Private(_) => {}
            }
        }

        fn body(&mut self, body: &[Stmt]) {
            for stmt in body {
                match stmt {
                    Stmt::Let { local, init } | Stmt::Var { local, init: Some(init) } => {
                        let d = self.expr(init);
                        if let Some(slot) = self.deps.get_mut(local.0 as usize) {
                            *slot = d;
                        }
                        if d == BUILTIN && self.module.entry_locals.get(local.0 as usize).is_some_and(|(name, _, _)| name == "i") {
                            self.ops.narrow += Self::operators(init);
                        }
                    }
                    Stmt::Var { init: None, .. } | Stmt::Break | Stmt::Continue | Stmt::Return(None) | Stmt::Barrier(_) => {}
                    Stmt::Assign { dst, val } => {
                        let d = self.expr(val);
                        self.lvalue(dst, d);
                    }
                    Stmt::Store { index, val, .. } | Stmt::SharedStore { index, val, .. } => {
                        self.expr(index);
                        self.expr(val);
                    }
                    Stmt::If { cond, then_body, else_body } => {
                        self.expr(cond);
                        self.body(then_body);
                        self.body(else_body);
                    }
                    Stmt::Loop { body, continuing, break_if } => {
                        self.body(body);
                        self.body(continuing);
                        if let Some(e) = break_if {
                            self.expr(e);
                        }
                    }
                    Stmt::Switch { selector, cases, default } => {
                        self.expr(selector);
                        for (_, body, _) in cases {
                            self.body(body);
                        }
                        self.body(default);
                    }
                    Stmt::Return(Some(e)) | Stmt::Discard(e) => {
                        self.expr(e);
                    }
                    Stmt::AtomicStore { val, .. } | Stmt::AtomicRmw { val, .. } => {
                        self.expr(val);
                    }
                    Stmt::AtomicCompareExchange { cmp, val, .. } => {
                        self.expr(cmp);
                        self.expr(val);
                    }
                }
            }
        }
    }
    let mut deps = vec![0u8; module.entry_locals.len()];
    for &(_, local) in &module.entry_builtins {
        if let Some(slot) = deps.get_mut(local.0 as usize) {
            *slot = BUILTIN;
        }
    }
    let mut walk = Walk { module, deps, seen: HashSet::new(), ops: InvOps::default() };
    walk.body(&module.entry_body);
    walk.ops
}
