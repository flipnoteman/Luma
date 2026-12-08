//! Conversions: `f16` rounding and the casts between scalar types.

use super::*;

impl<'a, 'f> Lower<'a, 'f> {
    pub(super) fn f32_to_f16bits(&mut self, x: Value) -> Value {
        let bits = self.bitcast_ty(I32X4, x);
        let sh = self.shr_n(bits, 16);
        let sign = self.and_c(sh, 0x8000);
        let abs = self.and_c(bits, 0x7fff_ffff);
        let off = self.splat_u32(0x3800_0000);
        let t = self.b.ins().isub(abs, off);
        let s13 = self.shr_n(abs, 13);
        let lsb = self.and_c(s13, 1);
        let k = self.splat_u32(0xfff);
        let t = self.b.ins().iadd(t, k);
        let t = self.b.ins().iadd(t, lsb);
        let normal = self.shr_n(t, 13);
        let cap = self.splat_u32(0x7c00);
        let normal = self.b.ins().umin(normal, cap);
        let absf = self.bitcast_ty(F32X4, abs);
        let scale = self.splat_f32(16777216.0);
        let scaled = self.b.ins().fmul(absf, scale);
        let scaled = self.b.ins().nearest(scaled);
        let sub = self.b.ins().fcvt_to_sint_sat(I32X4, scaled);
        let is_sub = self.icmp_c(IntCC::UnsignedLessThan, abs, 0x3880_0000);
        let r = self.bsel(is_sub, sub, normal);
        let is_nan = self.icmp_c(IntCC::UnsignedGreaterThan, abs, 0x7f80_0000);
        let nan = self.splat_u32(0x7e00);
        let r = self.bsel(is_nan, nan, r);
        self.b.ins().bor(r, sign)
    }

    pub(super) fn f16bits_to_f32(&mut self, h: Value) -> Value {
        let s = self.and_c(h, 0x8000);
        let sign = self.shl_n(s, 16);
        let e = self.shr_n(h, 10);
        let exp = self.and_c(e, 0x1f);
        let man = self.and_c(h, 0x3ff);
        let bias = self.splat_u32(112);
        let e2 = self.b.ins().iadd(exp, bias);
        let e2 = self.shl_n(e2, 23);
        let m13 = self.shl_n(man, 13);
        let normal = self.b.ins().bor(e2, m13);
        let mf32 = self.b.ins().fcvt_from_sint(F32X4, man);
        let sc = self.splat_f32(1.0 / 16777216.0);
        let subf = self.b.ins().fmul(mf32, sc);
        let sub = self.bitcast_ty(I32X4, subf);
        let inf = self.splat_u32(0x7f80_0000);
        let infnan = self.b.ins().bor(inf, m13);
        let is_zero = self.icmp_c(IntCC::Equal, exp, 0);
        let is_max = self.icmp_c(IntCC::Equal, exp, 31);
        let r = self.bsel(is_max, infnan, normal);
        let r = self.bsel(is_zero, sub, r);
        let r = self.b.ins().bor(r, sign);
        self.bitcast_ty(F32X4, r)
    }

    pub(super) fn round_f16(&mut self, x: Value) -> Value {
        let h = self.f32_to_f16bits(x);
        self.f16bits_to_f32(h)
    }

    pub(super) fn cast(&mut self, kind: CastKind, v: Val, dst: &KirType) -> Val {
        let d = dst.elem_scalar().unwrap_or(ScalarTy::U32);
        let leaves = v
            .leaves
            .iter()
            .map(|&l| self.cast_leaf(kind, l, d))
            .collect();
        Val {
            ty: dst.clone(),
            leaves,
        }
    }

    fn scalar_cast(&mut self, src: ScalarTy, dst: ScalarTy, x: Value) -> Value {
        match (src, dst) {
            (ScalarTy::F64, ScalarTy::F32 | ScalarTy::F16) => self.b.ins().fdemote(types::F32, x),
            (ScalarTy::F64, ScalarTy::I32) => self.b.ins().fcvt_to_sint_sat(types::I32, x),
            (ScalarTy::F64, ScalarTy::U32) => self.b.ins().fcvt_to_uint_sat(types::I32, x),
            (ScalarTy::F64, ScalarTy::Bool) => {
                let z = self.b.ins().f64const(Ieee64::with_float(0.0));
                let c = self.b.ins().fcmp(FloatCC::NotEqual, x, z);
                let t = self.b.ins().iconst(types::I32, -1);
                let f = self.b.ins().iconst(types::I32, 0);
                self.b.ins().select(c, t, f)
            }
            (ScalarTy::F32 | ScalarTy::F16, ScalarTy::F64) => self.b.ins().fpromote(types::F64, x),
            (ScalarTy::I32, ScalarTy::F64) => self.b.ins().fcvt_from_sint(types::F64, x),
            (ScalarTy::U32, ScalarTy::F64) => self.b.ins().fcvt_from_uint(types::F64, x),
            (ScalarTy::Bool, ScalarTy::F64) => {
                let one = self.b.ins().ushr_imm(x, 31);
                self.b.ins().fcvt_from_uint(types::F64, one)
            }
            _ => x,
        }
    }

    fn cast_leaf(&mut self, kind: CastKind, l: Leaf, d: ScalarTy) -> Leaf {
        let s = l.s;
        let keep = if matches!(d, ScalarTy::U32 | ScalarTy::I32)
            && matches!(s, ScalarTy::U32 | ScalarTy::I32)
        {
            l.k
        } else {
            Kind::Gen
        };
        if s == d {
            return l;
        }
        if s == ScalarTy::F64 || d == ScalarTy::F64 {
            let sc = self.lane_scalars(l);
            let out = [0usize, 1, 2, 3].map(|i| self.scalar_cast(s, d, sc[i]));
            return self.leaf_from_scalars(d, out);
        }
        let is_f = |t: ScalarTy| matches!(t, ScalarTy::F32 | ScalarTy::F16);
        let a = l.a;
        let v = if kind == CastKind::Bitcast
            && !matches!(s, ScalarTy::Bool)
            && !matches!(d, ScalarTy::Bool)
        {
            if is_f(d) {
                self.bitcast_ty(F32X4, a)
            } else {
                self.bitcast_ty(I32X4, a)
            }
        } else {
            match (s, d) {
                (ScalarTy::U32, ScalarTy::I32) | (ScalarTy::I32, ScalarTy::U32) => a,
                (ScalarTy::I32, f) if is_f(f) => self.b.ins().fcvt_from_sint(F32X4, a),
                (ScalarTy::U32, f) if is_f(f) => self.b.ins().fcvt_from_uint(F32X4, a),
                (f, ScalarTy::I32) if is_f(f) => self.b.ins().fcvt_to_sint_sat(I32X4, a),
                (f, ScalarTy::U32) if is_f(f) => self.b.ins().fcvt_to_uint_sat(I32X4, a),
                (ScalarTy::F32, ScalarTy::F16) => self.round_f16(a),
                (ScalarTy::F16, ScalarTy::F32) => a,
                (ScalarTy::Bool, ScalarTy::U32 | ScalarTy::I32) => self.shr_n(a, 31),
                (ScalarTy::Bool, f) if is_f(f) => {
                    let w = self.shr_n(a, 31);
                    self.b.ins().fcvt_from_sint(F32X4, w)
                }
                (ScalarTy::U32 | ScalarTy::I32, ScalarTy::Bool) => {
                    let z = self.splat_i32(0);
                    self.b.ins().icmp(IntCC::NotEqual, a, z)
                }
                (f, ScalarTy::Bool) if is_f(f) => {
                    let z = self.splat_f32(0.0);
                    self.b.ins().fcmp(FloatCC::NotEqual, a, z)
                }
                _ => a,
            }
        };
        Leaf {
            s: d,
            a: v,
            b: None,
            k: keep,
        }
    }

}
