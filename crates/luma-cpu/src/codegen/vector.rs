//! Vector constants, lane masks, per-lane scalar escapes and the calls into the packet math table.

use super::*;
use super::layout::{scalars_of, vty};

impl<'a, 'f> Lower<'a, 'f> {
    // -----------------------------------------------------------------------------------------
    // Constants and small helpers
    // -----------------------------------------------------------------------------------------

    pub(super) fn iconst(&mut self, v: i32) -> Value {
        self.b.ins().iconst(types::I32, i64::from(v))
    }

    pub(super) fn splat_i32(&mut self, v: i32) -> Value {
        let c = self.iconst(v);
        self.b.ins().splat(I32X4, c)
    }

    pub(super) fn splat_u32(&mut self, v: u32) -> Value {
        self.splat_i32(v as i32)
    }

    pub(super) fn splat_f32(&mut self, v: f32) -> Value {
        let c = self.b.ins().f32const(Ieee32::with_float(v));
        self.b.ins().splat(F32X4, c)
    }

    pub(super) fn splat_f32_bits(&mut self, bits: u32) -> Value {
        let c = self.b.ins().f32const(Ieee32::with_bits(bits));
        self.b.ins().splat(F32X4, c)
    }

    pub(super) fn splat_f64(&mut self, v: f64) -> Value {
        let c = self.b.ins().f64const(Ieee64::with_float(v));
        self.b.ins().splat(F64X2, c)
    }

    pub(super) fn splat_f64_bits(&mut self, bits: u64) -> Value {
        let c = self.b.ins().f64const(Ieee64::with_bits(bits));
        self.b.ins().splat(F64X2, c)
    }

    pub(super) fn vconst(&mut self, ty: Type, bytes: [u8; 16]) -> Value {
        let c = self
            .b
            .func
            .dfg
            .constants
            .insert(ConstantData::from(&bytes[..]));
        self.b.ins().vconst(ty, c)
    }

    pub(super) fn iota(&mut self) -> Value {
        self.vconst(I32X4, [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0])
    }

    pub(super) fn zero_mask(&mut self) -> Value {
        self.splat_i32(0)
    }

    pub(super) fn lf(&self, s: ScalarTy, a: Value) -> Leaf {
        Leaf {
            s,
            a,
            b: None,
            k: Kind::Gen,
        }
    }

    pub(super) fn uni(&self, s: ScalarTy, a: Value) -> Leaf {
        Leaf {
            s,
            a,
            b: None,
            k: Kind::Uni,
        }
    }

    pub(super) fn scalar_val(&self, s: ScalarTy, l: Leaf) -> Val {
        Val {
            ty: KirType::Scalar(s),
            leaves: vec![l],
        }
    }

    pub(super) fn zero_leaf(&mut self, s: ScalarTy) -> Leaf {
        match s {
            ScalarTy::F64 => {
                let z = self.splat_f64(0.0);
                Leaf {
                    s,
                    a: z,
                    b: Some(z),
                    k: Kind::Uni,
                }
            }
            ScalarTy::F32 | ScalarTy::F16 => {
                let z = self.splat_f32(0.0);
                self.uni(s, z)
            }
            _ => {
                let z = self.splat_i32(0);
                self.uni(s, z)
            }
        }
    }

    pub(super) fn zero_val(&mut self, ty: &KirType) -> Val {
        let scs = scalars_of(ty, self.structs());
        let leaves = scs.into_iter().map(|s| self.zero_leaf(s)).collect();
        Val {
            ty: ty.clone(),
            leaves,
        }
    }

    pub(super) fn bitcast_ty(&mut self, ty: Type, v: Value) -> Value {
        if self.b.func.dfg.value_type(v) == ty {
            v
        } else {
            self.b.ins().bitcast(ty, mf_bc(), v)
        }
    }

    pub(super) fn shl_n(&mut self, v: Value, n: i32) -> Value {
        let c = self.iconst(n);
        self.b.ins().ishl(v, c)
    }

    pub(super) fn shr_n(&mut self, v: Value, n: i32) -> Value {
        let c = self.iconst(n);
        self.b.ins().ushr(v, c)
    }

    pub(super) fn and_c(&mut self, v: Value, c: u32) -> Value {
        let k = self.splat_u32(c);
        self.b.ins().band(v, k)
    }

    pub(super) fn icmp_c(&mut self, cc: IntCC, v: Value, c: u32) -> Value {
        let k = self.splat_u32(c);
        self.b.ins().icmp(cc, v, k)
    }

    /// Bitwise select with an `I32X4` lane mask, for any 128-bit vector type.
    pub(super) fn bsel(&mut self, mask: Value, x: Value, y: Value) -> Value {
        let mask = self.bitcast_ty(I32X4, mask);
        let t = self.b.func.dfg.value_type(x);
        let xi = self.bitcast_ty(I32X4, x);
        let yi = self.bitcast_ty(I32X4, y);
        let r = self.b.ins().bitselect(mask, xi, yi);
        self.bitcast_ty(t, r)
    }

    /// Expands an `I32X4` lane mask to the two `I32X4`-shaped masks covering `f64` pairs.
    fn mask_pair(&mut self, m: Value) -> (Value, Value) {
        let l: Vec<Value> = (0..4u8).map(|i| self.b.ins().extractlane(m, i)).collect();
        let mut out = [m, m];
        for h in 0..2 {
            let v = self.b.ins().splat(I32X4, l[2 * h]);
            let v = self.b.ins().insertlane(v, l[2 * h + 1], 2u8);
            let v = self.b.ins().insertlane(v, l[2 * h + 1], 3u8);
            // Lanes 0,1 hold m[2h]; lanes 2,3 hold m[2h+1].
            out[h] = v;
        }
        (out[0], out[1])
    }

    pub(super) fn select_leaf(&mut self, mask: Value, x: Leaf, y: Leaf) -> Leaf {
        if x.s == ScalarTy::F64 {
            let (ml, mh) = self.mask_pair(mask);
            let a = self.bsel(ml, x.a, y.a);
            let b = self.bsel(mh, x.b.unwrap(), y.b.unwrap());
            Leaf {
                s: x.s,
                a,
                b: Some(b),
                k: Kind::Gen,
            }
        } else {
            let a = self.bsel(mask, x.a, y.a);
            Leaf {
                s: x.s,
                a,
                b: None,
                k: Kind::Gen,
            }
        }
    }

    pub(super) fn narrow_mask64(&mut self, lo: Value, hi: Value) -> Value {
        let mut out: Option<Value> = None;
        for i in 0..4u8 {
            let src = if i < 2 { lo } else { hi };
            let m = self.b.ins().extractlane(src, i % 2);
            let m = self.b.ins().ireduce(types::I32, m);
            out = Some(match out {
                None => self.b.ins().splat(I32X4, m),
                Some(v) => self.b.ins().insertlane(v, m, i),
            });
        }
        out.unwrap()
    }

    /// Applies a scalar function lane by lane and repacks the results into a vector of `ty`.
    pub(super) fn lanewise(
        &mut self,
        ty: Type,
        srcs: &[Value],
        f: &dyn Fn(&mut FunctionBuilder<'f>, &[Value]) -> Value,
    ) -> Value {
        let lanes = ty.lane_count() as u8;
        let mut out: Option<Value> = None;
        for i in 0..lanes {
            let args: Vec<Value> = srcs
                .iter()
                .map(|&v| self.b.ins().extractlane(v, i))
                .collect();
            let r = f(&mut self.b, &args);
            out = Some(match out {
                None => self.b.ins().splat(ty, r),
                Some(v) => self.b.ins().insertlane(v, r, i),
            });
        }
        out.unwrap()
    }

    pub(super) fn lane_scalars(&mut self, l: Leaf) -> [Value; 4] {
        if l.s == ScalarTy::F64 {
            let b = l.b.unwrap();
            [
                self.b.ins().extractlane(l.a, 0u8),
                self.b.ins().extractlane(l.a, 1u8),
                self.b.ins().extractlane(b, 0u8),
                self.b.ins().extractlane(b, 1u8),
            ]
        } else {
            [
                self.b.ins().extractlane(l.a, 0u8),
                self.b.ins().extractlane(l.a, 1u8),
                self.b.ins().extractlane(l.a, 2u8),
                self.b.ins().extractlane(l.a, 3u8),
            ]
        }
    }

    pub(super) fn leaf_from_scalars(&mut self, s: ScalarTy, v: [Value; 4]) -> Leaf {
        if s == ScalarTy::F64 {
            let lo = self.b.ins().splat(F64X2, v[0]);
            let lo = self.b.ins().insertlane(lo, v[1], 1u8);
            let hi = self.b.ins().splat(F64X2, v[2]);
            let hi = self.b.ins().insertlane(hi, v[3], 1u8);
            Leaf {
                s,
                a: lo,
                b: Some(hi),
                k: Kind::Gen,
            }
        } else {
            let mut a = self.b.ins().splat(vty(s), v[0]);
            for (i, &x) in v.iter().enumerate().skip(1) {
                a = self.b.ins().insertlane(a, x, i as u8);
            }
            Leaf {
                s,
                a,
                b: None,
                k: Kind::Gen,
            }
        }
    }

    fn math_sig(&mut self, nargs: u8, is64: bool) -> SigRef {
        if let Some(&s) = self.sigs.get(&(nargs, is64)) {
            return s;
        }
        let t = if is64 { types::F64 } else { types::F32 };
        let mut sig = Signature::new(self.b.func.signature.call_conv);
        for _ in 0..nargs {
            sig.params.push(AbiParam::new(t));
        }
        sig.returns.push(AbiParam::new(t));
        let r = self.b.import_signature(sig);
        self.sigs.insert((nargs, is64), r);
        r
    }

    /// Calls a `CpuMathTable` routine: once per packet when there is a vectorised `f32` one, else once per lane.
    pub(super) fn math_call(&mut self, off32: i32, off64: i32, is64: bool, args: &[Value]) -> Value {
        if !is64
            && args.len() == 1
            && let Some(poff) = CpuMathTable::packet_offset(off32)
        {
            // One call per packet: F32X4 in and out of `xmm0` (see `crate::vecmath`).
            let mut sig = Signature::new(self.b.func.signature.call_conv);
            sig.params.push(AbiParam::new(F32X4));
            sig.returns.push(AbiParam::new(F32X4));
            let sig = self.b.import_signature(sig);
            let table = self.b.ins().load(self.ptr, mf_ro(), self.ctx, WorkgroupCtx::OFFSET_MATH);
            let fp = self.b.ins().load(self.ptr, mf_ro(), table, poff);
            let call = self.b.ins().call_indirect(sig, fp, args);
            return self.b.inst_results(call)[0];
        }
        let sig = self.math_sig(args.len() as u8, is64);
        let table = self
            .b
            .ins()
            .load(self.ptr, mf_ro(), self.ctx, WorkgroupCtx::OFFSET_MATH);
        let fp = self
            .b
            .ins()
            .load(self.ptr, mf_ro(), table, if is64 { off64 } else { off32 });
        let ty = if is64 { F64X2 } else { F32X4 };
        let lanes = ty.lane_count() as u8;
        let mut out: Option<Value> = None;
        for i in 0..lanes {
            let a: Vec<Value> = args
                .iter()
                .map(|&v| self.b.ins().extractlane(v, i))
                .collect();
            let call = self.b.ins().call_indirect(sig, fp, &a);
            let r = self.b.inst_results(call)[0];
            out = Some(match out {
                None => self.b.ins().splat(ty, r),
                Some(v) => self.b.ins().insertlane(v, r, i),
            });
        }
        out.unwrap()
    }

}
