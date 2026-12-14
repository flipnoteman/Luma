//! Lowering of expressions to MSL.

use luma_core::kir::*;

use super::{Em, LANES, MIN_I32};
use super::helpers::{f32_lit, uname, vec_name};

impl<'a> Em<'a> {
    // ---- expressions -------------------------------------------------------------------------

    pub(super) fn expr(&mut self, e: &Expr) -> String {
        match e {
            Expr::LitBool(b) => b.to_string(),
            Expr::LitU32(v) => format!("{v}u"),
            Expr::LitI32(v) => {
                if *v == i32::MIN {
                    MIN_I32.to_owned()
                } else if *v < 0 {
                    format!("({v})")
                } else {
                    v.to_string()
                }
            }
            Expr::LitF16(v) => format!("half({})", f32_lit(*v)),
            Expr::LitF32(v) => f32_lit(*v),
            Expr::LitF64(v) => format!("({v:?})"),
            Expr::ZeroVal(t) => self.zero(t),
            Expr::Local(l) => format!("l{}", l.0),
            Expr::FnParam(i) => format!("a{i}"),
            Expr::Private(i) => format!("_pv.p{i}"),
            Expr::GridSize(a) => format!("luma.size.{}", LANES[(*a as usize).min(2)]),
            Expr::UniformRead { binding, path, ty } | Expr::StorageRead { binding, path, ty } => {
                let (b, r) = self.binding_root(*binding);
                let (s, _) = self.path(b, r, path);
                self.wrap_vec3(s, ty)
            }
            Expr::Load { binding, index, ty } => {
                let (b, r) = self.binding_root(*binding);
                let (a, _) = self.index_step(&r, index);
                self.wrap_vec3(b + &a, ty)
            }
            Expr::SharedLoad { shared, index, ty } => {
                let (b, r) = self.shared_root(*shared);
                let (a, _) = self.index_step(&r, index);
                self.wrap_vec3(b + &a, ty)
            }
            Expr::SharedRead { shared, path, ty } => {
                let (b, r) = self.shared_root(*shared);
                let (s, _) = self.path(b, r, path);
                self.wrap_vec3(s, ty)
            }
            Expr::Access { base, step, ty } => {
                let bt = self.ety(base);
                let b = self.expr(base);
                let (a, _) = self.step(&bt, step);
                let s = format!("({b}){a}");
                self.wrap_vec3(s, ty)
            }
            Expr::Swizzle { base, indices, len, .. } => {
                let b = self.expr(base);
                let sw: String = indices.iter().take(*len as usize).map(|i| LANES[(*i as usize).min(3)]).collect();
                format!("({b}).{sw}")
            }
            Expr::Compose { ty, comps } => {
                let parts: Vec<String> = comps.iter().map(|c| self.expr(c)).collect();
                match ty {
                    KirType::Struct(i) => {
                        let f = self.struct_ctor(*i);
                        format!("{f}({})", parts.join(", "))
                    }
                    KirType::Array { elem, stride, .. } => {
                        let t = self.ty(ty, false);
                        if self.stride_pad(elem, *stride).is_some() {
                            let inner: Vec<String> = parts.iter().map(|p| format!("{{{p}}}")).collect();
                            format!("{t}{{{}}}", inner.join(", "))
                        } else {
                            format!("{t}{{{}}}", parts.join(", "))
                        }
                    }
                    _ => format!("{}({})", self.ty(ty, false), parts.join(", ")),
                }
            }
            Expr::Splat { elem, lanes, val } => {
                let v = self.expr(val);
                format!("{}({v})", vec_name(*elem, *lanes))
            }
            Expr::Unary { op, arg, ty } => self.unary(*op, arg, ty),
            Expr::Binary { op, lhs, rhs, ty } => self.binary(*op, lhs, rhs, ty),
            Expr::Ternary { op, a, b, c, ty } => {
                let ct = self.ety(a);
                let (sa, sb, sc) = (self.expr(a), self.expr(b), self.expr(c));
                match op {
                    IrTernaryOp::Fma => format!("fma({sa}, {sb}, {sc})"),
                    IrTernaryOp::Clamp => format!("clamp({sa}, {sb}, {sc})"),
                    IrTernaryOp::Select => {
                        if ct.lanes() > 1 {
                            format!("select({sc}, {sb}, {sa})")
                        } else {
                            let _ = ty;
                            format!("(({sa}) ? ({sb}) : ({sc}))")
                        }
                    }
                }
            }
            Expr::Cast { kind, expr, src_ty, dst_ty } => {
                let s = self.expr(expr);
                let d = self.ty(dst_ty, false);
                match kind {
                    CastKind::Convert => format!("{d}({s})"),
                    CastKind::Bitcast => {
                        if src_ty == dst_ty { s } else { format!("as_type<{d}>({s})") }
                    }
                    CastKind::FloatToIntSat => {
                        let dst = dst_ty.elem_scalar().unwrap_or(ScalarTy::U32);
                        let f = self.sat_conv(dst, dst_ty.lanes());
                        format!("{f}({}({s}))", vec_name(ScalarTy::F32, dst_ty.lanes()))
                    }
                }
            }
            Expr::Call { func, args, .. } => {
                let mut a = self.ctx_args(func.0 as usize);
                for x in args {
                    a.push(self.expr(x));
                }
                format!("f{}({})", func.0, a.join(", "))
            }
            Expr::AtomicLoad { target, ty } => {
                let (p, _) = self.atomic_ptr(target, *ty);
                if *ty == ScalarTy::F32 {
                    format!("as_type<float>(atomic_load_explicit({p}, memory_order_relaxed))")
                } else {
                    format!("atomic_load_explicit({p}, memory_order_relaxed)")
                }
            }
            Expr::Subgroup { op, arg, lane, .. } => {
                let a = match arg {
                    Some(a) => self.expr(a),
                    None => "true".to_owned(),
                };
                match op {
                    IrSubgroupOp::Ballot => format!("uint4(ulong(simd_ballot({a})), 0u, 0u, 0u)"),
                    IrSubgroupOp::Add => format!("simd_sum({a})"),
                    IrSubgroupOp::Min => format!("simd_min({a})"),
                    IrSubgroupOp::Max => format!("simd_max({a})"),
                    IrSubgroupOp::ExclusiveAdd => format!("simd_prefix_exclusive_sum({a})"),
                    IrSubgroupOp::Shuffle => match lane {
                        Some(l) => {
                            let l = self.expr(l);
                            format!("simd_shuffle({a}, ushort({l}))")
                        }
                        None => format!("simd_broadcast_first({a})"),
                    },
                }
            }
            Expr::ArrayLength { binding } => match self.lens.iter().position(|b| b == binding) {
                Some(i) => format!("_ll[{i}]"),
                None => "0u".to_owned(),
            },
            Expr::Texture { op, binding, coords } => self.texture(*op, *binding, coords),
        }
    }

    fn texture(&mut self, op: TextureOp, binding: u32, coords: &Expr) -> String {
        let c = self.expr(coords);
        let sampler = || match super::sampler_binding(self.m) {
            Some(s) => format!("b{s}"),
            None => "luma_missing_sampler".to_owned(),
        };
        match op {
            TextureOp::Load => {
                let f = "_luma_texture_load";
                self.helpers.entry(f.to_owned()).or_insert_with(|| {
                    format!(
                        "static inline __attribute__((always_inline)) float4 {f}(texture2d<float, access::sample> t, int2 c) {{\n    return t.read(uint2(clamp(c, int2(0), int2(int(t.get_width()), int(t.get_height())) - 1)));\n}}\n"
                    )
                });
                format!("{f}(b{binding}, int2({c}))")
            }
            TextureOp::Gather(k) => {
                let comp = ["component::x", "component::y", "component::z", "component::w"][usize::from(k & 3)];
                format!("b{binding}.gather({}, float2({c}), int2(0), {comp})", sampler())
            }
            TextureOp::Sample => format!("b{binding}.sample({}, float2({c}), level(0.0f))", sampler()),
        }
    }

    fn unary(&mut self, op: IrUnOp, arg: &Expr, ty: &KirType) -> String {
        let a = self.expr(arg);
        let t = self.ty(ty, false);
        let at = self.ety(arg);
        let elem = at.elem_scalar().unwrap_or(ScalarTy::F32);
        let lanes = at.lanes();
        let u = uname(&at);
        let is_f32 = elem == ScalarTy::F32;
        match op {
            IrUnOp::Neg => {
                if elem == ScalarTy::I32 {
                    format!("{t}({u}(0u) - {u}({a}))")
                } else {
                    format!("(-{a})")
                }
            }
            IrUnOp::F32ToF16Bits => format!("uint(as_type<ushort>(half({a})))"),
            IrUnOp::RoundF16 => format!("float(half({a}))"),
            IrUnOp::F16BitsToF32 => format!("float(as_type<half>(ushort({a})))"),
            IrUnOp::Not => format!("(!{a})"),
            IrUnOp::BitNot => format!("(~{a})"),
            IrUnOp::Abs => match elem {
                ScalarTy::I32 => format!("{t}(abs({a}))"),
                ScalarTy::U32 => a,
                _ => format!("fabs({a})"),
            },
            IrUnOp::Sqrt => format!("sqrt({a})"),
            IrUnOp::Exp => format!("exp({a})"),
            IrUnOp::Ln => format!("log({a})"),
            IrUnOp::Sin => format!("sin({a})"),
            IrUnOp::Cos => format!("cos({a})"),
            IrUnOp::Tan => format!("tan({a})"),
            IrUnOp::Tanh => {
                let f = self.tanh_fn(lanes);
                if is_f32 {
                    format!("{f}({a})")
                } else {
                    format!("{t}({f}({}({a})))", vec_name(ScalarTy::F32, lanes))
                }
            }
            IrUnOp::Sign => {
                if elem.is_float() {
                    format!("sign({a})")
                } else {
                    format!("({t}({a} > {t}(0)) - {t}({a} < {t}(0)))")
                }
            }
            IrUnOp::Floor => format!("floor({a})"),
            IrUnOp::Ceil => format!("ceil({a})"),
            IrUnOp::Trunc => format!("trunc({a})"),
            IrUnOp::Round => format!("rint({a})"),
            IrUnOp::CountOneBits => format!("popcount({a})"),
            IrUnOp::FirstTrailingBit => format!("select(ctz({a}), {t}(0xffffffffu), ({a}) == {t}(0))"),
            IrUnOp::IsNan => {
                if is_f32 {
                    format!("(({u}(as_type<{u}>({a})) & {u}(0x7fffffffu)) > {u}(0x7f800000u))")
                } else {
                    format!("isnan({a})")
                }
            }
            IrUnOp::IsInf => {
                if is_f32 {
                    format!("(({u}(as_type<{u}>({a})) & {u}(0x7fffffffu)) == {u}(0x7f800000u))")
                } else {
                    format!("isinf({a})")
                }
            }
            IrUnOp::OpaqueGuard => format!("({a})"),
            IrUnOp::InverseSqrt => format!("rsqrt({a})"),
            IrUnOp::Exp2 => format!("exp2({a})"),
            IrUnOp::Log2 => format!("log2({a})"),
            IrUnOp::Asin => format!("asin({a})"),
            IrUnOp::Acos => format!("acos({a})"),
            IrUnOp::Atan => format!("atan({a})"),
            IrUnOp::Sinh => format!("sinh({a})"),
            IrUnOp::Cosh => format!("cosh({a})"),
            IrUnOp::Asinh => format!("asinh({a})"),
            IrUnOp::Acosh => format!("acosh({a})"),
            IrUnOp::Atanh => format!("atanh({a})"),
            IrUnOp::Log10 => format!("log10({a})"),
            // MSL has no function for these: the library lowers the `f32` ones to its own code,
            // and `f64` does not exist on Metal.
            IrUnOp::Cbrt | IrUnOp::Erf | IrUnOp::Erfc | IrUnOp::Lgamma | IrUnOp::Tgamma | IrUnOp::Log1p | IrUnOp::Expm1 => {
                format!("luma_unsupported_{op:?}({a})")
            }
            IrUnOp::FirstLeadingBit => {
                if elem == ScalarTy::I32 {
                    format!("({t}(31) - clz(select({a}, ~({a}), ({a}) < {t}(0))))")
                } else {
                    format!("({t}(31u) - clz({a}))")
                }
            }
            IrUnOp::CountLeadingZeros => format!("clz({a})"),
            IrUnOp::CountTrailingZeros => format!("ctz({a})"),
            IrUnOp::All => format!("all({a})"),
            IrUnOp::Any => format!("any({a})"),
        }
    }

    fn binary(&mut self, op: IrBinOp, lhs: &Expr, rhs: &Expr, ty: &KirType) -> String {
        let a = self.expr(lhs);
        let b = self.expr(rhs);
        let t = self.ty(ty, false);
        let elem = ty.elem_scalar().unwrap_or(ScalarTy::F32);
        let lanes = ty.lanes();
        let u = uname(ty);
        let signed_int = elem == ScalarTy::I32;
        let sym = |s: &str| format!("({a} {s} {b})");
        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul => {
                let s = match op {
                    IrBinOp::Add => "+",
                    IrBinOp::Sub => "-",
                    _ => "*",
                };
                if signed_int { format!("{t}({u}({a}) {s} {u}({b}))") } else { sym(s) }
            }
            IrBinOp::AddExact => sym("+"),
            IrBinOp::SubExact => sym("-"),
            IrBinOp::MulExact => sym("*"),
            IrBinOp::Div => {
                if elem.is_float() {
                    sym("/")
                } else if let (ScalarTy::U32, 1, Expr::LitU32(n)) = (elem, lanes, rhs)
                    && *n != 0
                {
                    if *n == 1 {
                        a
                    } else if n.is_power_of_two() {
                        format!("({a} >> {}u)", n.trailing_zeros())
                    } else {
                        sym("/")
                    }
                } else if let (ScalarTy::I32, 1, Expr::LitI32(n)) = (elem, lanes, rhs)
                    && *n != 0
                    && *n != -1
                {
                    sym("/")
                } else {
                    let f = self.div_rem(false, elem, lanes);
                    format!("{f}({t}({a}), {t}({b}))")
                }
            }
            IrBinOp::Rem => {
                if elem.is_float() {
                    format!("fmod({t}({a}), {t}({b}))")
                } else if let (ScalarTy::U32, 1, Expr::LitU32(n)) = (elem, lanes, rhs)
                    && *n != 0
                {
                    if n.is_power_of_two() {
                        format!("({a} & {}u)", n - 1)
                    } else {
                        sym("%")
                    }
                } else if let (ScalarTy::I32, 1, Expr::LitI32(n)) = (elem, lanes, rhs)
                    && *n != 0
                    && *n != -1
                {
                    sym("%")
                } else {
                    let f = self.div_rem(true, elem, lanes);
                    format!("{f}({t}({a}), {t}({b}))")
                }
            }
            IrBinOp::Min => format!("{}({a}, {b})", if elem.is_float() { "fmin" } else { "min" }),
            IrBinOp::Max => format!("{}({a}, {b})", if elem.is_float() { "fmax" } else { "max" }),
            IrBinOp::Pow => format!("pow({a}, {b})"),
            IrBinOp::Atan2 => format!("atan2({a}, {b})"),
            IrBinOp::Copysign => format!("copysign({a}, {b})"),
            IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor if elem == ScalarTy::Bool => {
                let s = match op {
                    IrBinOp::BitAnd => "&",
                    IrBinOp::BitOr => "|",
                    _ => "^",
                };
                format!("{t}({u}({a}) {s} {u}({b}))")
            }
            IrBinOp::BitAnd => sym("&"),
            IrBinOp::BitOr => sym("|"),
            IrBinOp::BitXor => sym("^"),
            IrBinOp::Shl => {
                if let (1, Expr::LitU32(n)) = (lanes, rhs)
                    && *n < 32
                {
                    if signed_int { format!("{t}({u}({a}) << {n}u)") } else { format!("({a} << {n}u)") }
                } else {
                    format!("{t}({u}({a}) << ({u}({b}) & {u}(31u)))")
                }
            }
            IrBinOp::Shr => {
                if let (1, Expr::LitU32(n)) = (lanes, rhs)
                    && *n < 32
                {
                    format!("({a} >> {n}u)")
                } else if signed_int {
                    format!("({a} >> {t}({u}({b}) & {u}(31u)))")
                } else {
                    format!("({a} >> ({u}({b}) & {u}(31u)))")
                }
            }
            IrBinOp::Rotl => format!("rotate({a}, {t}({u}({b}) & {u}(31u)))"),
            IrBinOp::MulHiU32 => format!("mulhi({a}, {b})"),
            IrBinOp::Eq => sym("=="),
            IrBinOp::Ne => sym("!="),
            IrBinOp::Lt => sym("<"),
            IrBinOp::Le => sym("<="),
            IrBinOp::Gt => sym(">"),
            IrBinOp::Ge => sym(">="),
            IrBinOp::And => sym("&&"),
            IrBinOp::Or => sym("||"),
        }
    }

}
