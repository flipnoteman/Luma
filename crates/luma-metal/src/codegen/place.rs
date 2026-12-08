//! Places and atomics: access paths into bindings and shared memory, and the helper functions of the lane-wise operations.

use luma_core::kir::*;

use super::{Em, LANES, MIN_I32};
use super::helpers::{is_vec3, scalar_name, vec_name};

impl<'a> Em<'a> {
    // ---- places ------------------------------------------------------------------------------

    pub(super) fn binding_root(&mut self, b: u32) -> (String, KirType) {
        let d = &self.m.bindings[b as usize];
        let base = format!("b{b}");
        if d.is_unsized_array {
            let elem = d.elem_ty.clone();
            let stride = d.element_stride.unwrap_or_else(|| self.natural_stride(&elem));
            (base, KirType::Array { elem: Box::new(elem), len: 0, stride })
        } else {
            (base, d.elem_ty.clone())
        }
    }

    pub(super) fn shared_root(&mut self, s: u32) -> (String, KirType) {
        let d = &self.m.shared[s as usize];
        let base = format!("s{s}");
        match d.len {
            Some(n) => {
                let elem = d.elem_ty.clone();
                let stride = self.natural_stride(&elem);
                (base, KirType::Array { elem: Box::new(elem), len: n, stride })
            }
            None => (base, d.elem_ty.clone()),
        }
    }

    pub(super) fn index_step(&mut self, cur: &KirType, idx: &Expr) -> (String, KirType) {
        let i = self.expr(idx);
        match cur {
            KirType::Array { elem, stride, .. } => {
                let suffix = if self.stride_pad(elem, *stride).is_some() { ".v" } else { "" };
                (format!("[{i}]{suffix}"), (**elem).clone())
            }
            KirType::Vec { elem, .. } => (format!("[{i}]"), KirType::Scalar(*elem)),
            other => (format!("[{i}]"), other.clone()),
        }
    }

    fn field_step(&self, cur: &KirType, f: u32) -> (String, KirType) {
        match cur {
            KirType::Struct(s) => (format!(".m{f}"), self.m.structs[*s as usize].fields[f as usize].ty.clone()),
            KirType::Vec { elem, .. } => (format!(".{}", LANES[(f as usize).min(3)]), KirType::Scalar(*elem)),
            other => (format!(".m{f}"), other.clone()),
        }
    }

    pub(super) fn step(&mut self, cur: &KirType, st: &AccessStep) -> (String, KirType) {
        match st {
            AccessStep::Field(f) => self.field_step(cur, *f),
            AccessStep::Index(e) => self.index_step(cur, e),
        }
    }

    pub(super) fn path(&mut self, mut s: String, mut cur: KirType, steps: &[AccessStep]) -> (String, KirType) {
        for st in steps {
            let (t, n) = self.step(&cur, st);
            s.push_str(&t);
            cur = n;
        }
        (s, cur)
    }

    pub(super) fn wrap_vec3(&mut self, s: String, t: &KirType) -> String {
        if is_vec3(t) { format!("{}({s})", self.ty(t, false)) } else { s }
    }

    pub(super) fn lvalue(&mut self, lv: &LValue) -> (String, KirType) {
        match lv {
            LValue::Local(l) => (format!("l{}", l.0), self.locals[l.0 as usize].1.clone()),
            LValue::Private(p) => (format!("_pv.p{p}"), self.m.privates[*p as usize].ty.clone()),
            LValue::Storage { binding, path } => {
                let (b, r) = self.binding_root(*binding);
                self.path(b, r, path)
            }
            LValue::Shared { shared, path } => {
                let (b, r) = self.shared_root(*shared);
                self.path(b, r, path)
            }
            LValue::Index { base, index } => {
                let (s, t) = self.lvalue(base);
                let (a, n) = self.index_step(&t, index);
                (s + &a, n)
            }
            LValue::Field { base, field } => {
                let (s, t) = self.lvalue(base);
                let (a, n) = self.field_step(&t, *field);
                (s + &a, n)
            }
        }
    }

    // ---- atomics -----------------------------------------------------------------------------

    /// `(pointer expression, address space)` of an atomic of scalar `elem`.
    pub(super) fn atomic_ptr(&mut self, t: &AtomicTarget, elem: ScalarTy) -> (String, &'static str) {
        let (place, declared, space) = match t {
            AtomicTarget::Storage { binding, index } => {
                let d = &self.m.bindings[*binding as usize];
                let declared = d.elem_ty.clone();
                let p = match index {
                    Some(i) => format!("b{binding}[{}]", self.expr(i)),
                    None => format!("b{binding}"),
                };
                (p, declared, "device")
            }
            AtomicTarget::Shared { shared, index } => {
                let declared = self.m.shared[*shared as usize].elem_ty.clone();
                let p = match index {
                    Some(i) => format!("s{shared}[{}]", self.expr(i)),
                    None => format!("s{shared}"),
                };
                (p, declared, "threadgroup")
            }
        };
        if matches!(declared, KirType::Atomic(_)) {
            (format!("(&{place})"), space)
        } else {
            let a = if elem == ScalarTy::I32 { "atomic_int" } else { "atomic_uint" };
            (format!("reinterpret_cast<{space} {a}*>(&{place})"), space)
        }
    }

    fn f32_atomic_helper(&mut self, op: IrAtomicOp, space: &str) -> String {
        let name = match op {
            IrAtomicOp::Add => "add",
            IrAtomicOp::Sub => "sub",
            IrAtomicOp::Min => "min",
            _ => "max",
        };
        let fname = format!("_luma_af32_{name}_{space}");
        let key = format!("af32_{name}_{space}");
        self.helpers.entry(key).or_insert_with(|| {
            let combine = match op {
                IrAtomicOp::Add => "cur + v",
                IrAtomicOp::Sub => "cur - v",
                IrAtomicOp::Min => "fmin(cur, v)",
                _ => "fmax(cur, v)",
            };
            format!(
                "static inline __attribute__((always_inline)) float {fname}({space} atomic_uint* p, float v) {{\n    uint old = atomic_load_explicit(p, memory_order_relaxed);\n    for (;;) {{\n        float cur = as_type<float>(old);\n        if (atomic_compare_exchange_weak_explicit(p, &old, as_type<uint>({combine}), memory_order_relaxed, memory_order_relaxed)) {{ break; }}\n    }}\n    return as_type<float>(old);\n}}\n"
            )
        });
        fname
    }

    pub(super) fn rmw_expr(&mut self, op: IrAtomicOp, elem: ScalarTy, ptr: &str, space: &str, val: &str) -> String {
        let order = "memory_order_relaxed";
        if elem == ScalarTy::F32 {
            return match op {
                IrAtomicOp::Add | IrAtomicOp::Sub | IrAtomicOp::Min | IrAtomicOp::Max => {
                    let f = self.f32_atomic_helper(op, space);
                    format!("{f}({ptr}, {val})")
                }
                IrAtomicOp::Exchange => format!("as_type<float>(atomic_exchange_explicit({ptr}, as_type<uint>({val}), {order}))"),
                IrAtomicOp::And => format!("as_type<float>(atomic_fetch_and_explicit({ptr}, as_type<uint>({val}), {order}))"),
                IrAtomicOp::Or => format!("as_type<float>(atomic_fetch_or_explicit({ptr}, as_type<uint>({val}), {order}))"),
                IrAtomicOp::Xor => format!("as_type<float>(atomic_fetch_xor_explicit({ptr}, as_type<uint>({val}), {order}))"),
            };
        }
        let f = match op {
            IrAtomicOp::Add => "atomic_fetch_add_explicit",
            IrAtomicOp::Sub => "atomic_fetch_sub_explicit",
            IrAtomicOp::Min => "atomic_fetch_min_explicit",
            IrAtomicOp::Max => "atomic_fetch_max_explicit",
            IrAtomicOp::And => "atomic_fetch_and_explicit",
            IrAtomicOp::Or => "atomic_fetch_or_explicit",
            IrAtomicOp::Xor => "atomic_fetch_xor_explicit",
            IrAtomicOp::Exchange => "atomic_exchange_explicit",
        };
        format!("{f}({ptr}, {val}, {order})")
    }

    // ---- helper functions --------------------------------------------------------------------

    /// Registers `scalar_text` as the 1-lane overload and generates 2..=4 lane overloads that apply
    /// it per lane.
    #[allow(clippy::too_many_arguments)]
    fn lanes_helper(&mut self, family: &str, fname: &str, elem: ScalarTy, ret: ScalarTy, nargs: usize, lanes: u8, scalar_text: impl Fn(&str, &str) -> String) {
        let k1 = format!("{family}_1");
        self.helpers.entry(k1).or_insert_with(|| {
            let t = scalar_name(elem);
            let r = scalar_name(ret);
            scalar_text(t, r)
        });
        if lanes > 1 {
            let key = format!("{family}_{lanes}");
            self.helpers.entry(key).or_insert_with(|| {
                let t = vec_name(elem, lanes);
                let r = vec_name(ret, lanes);
                let params: Vec<String> = (0..nargs).map(|i| format!("{t} a{i}")).collect();
                let comps: Vec<String> = (0..lanes as usize)
                    .map(|l| {
                        let args: Vec<String> = (0..nargs).map(|i| format!("a{i}.{}", LANES[l])).collect();
                        format!("{fname}({})", args.join(", "))
                    })
                    .collect();
                format!("static inline __attribute__((always_inline)) {r} {fname}({}) {{ return {r}({}); }}\n", params.join(", "), comps.join(", "))
            });
        }
    }

    pub(super) fn div_rem(&mut self, rem: bool, elem: ScalarTy, lanes: u8) -> String {
        let fname = if rem { "_luma_rem" } else { "_luma_div" };
        let signed = elem == ScalarTy::I32;
        let family = format!("{}_{}", if rem { "rem" } else { "div" }, if signed { "i" } else { "u" });
        let op = if rem { "%" } else { "/" };
        self.lanes_helper(&family, fname, elem, elem, 2, lanes, |t, _| {
            let safe = if signed {
                format!("((b == 0 || (a == {MIN_I32} && b == -1)) ? 1 : b)")
            } else {
                "(b == 0u ? 1u : b)".to_owned()
            };
            format!("static inline __attribute__((always_inline)) {t} {fname}({t} a, {t} b) {{ return a {op} {safe}; }}\n")
        });
        fname.to_owned()
    }

    pub(super) fn sat_conv(&mut self, dst: ScalarTy, lanes: u8) -> String {
        let (fname, family) = if dst == ScalarTy::I32 { ("_luma_f2i", "f2i") } else { ("_luma_f2u", "f2u") };
        self.lanes_helper(family, fname, ScalarTy::F32, dst, 1, lanes, |_, r| {
            if dst == ScalarTy::I32 {
                format!("static inline __attribute__((always_inline)) {r} {fname}(float x) {{ return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u ? 0 : (x <= -2147483648.0f ? {MIN_I32} : (x >= 2147483648.0f ? 2147483647 : int(x))); }}\n")
            } else {
                format!("static inline __attribute__((always_inline)) {r} {fname}(float x) {{ return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u ? 0u : (x <= 0.0f ? 0u : (x >= 4294967296.0f ? 0xffffffffu : uint(x))); }}\n")
            }
        });
        fname.to_owned()
    }

    pub(super) fn tanh_fn(&mut self, lanes: u8) -> String {
        self.lanes_helper("tanh", "_luma_tanh", ScalarTy::F32, ScalarTy::F32, 1, lanes, |_, _| {
            "static inline __attribute__((always_inline)) float _luma_tanh(float x) { return select(tanh(x), select(-1.0f, 1.0f, x > 0.0f), fabs(x) > 15.0f); }\n".to_owned()
        });
        "_luma_tanh".into()
    }

}
