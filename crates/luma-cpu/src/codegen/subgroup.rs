//! Subgroup operations (one 4-lane packet is one subgroup).

use super::*;

impl<'a, 'f> Lower<'a, 'f> {
    fn sc_zero(&mut self, s: ScalarTy) -> Value {
        match s {
            ScalarTy::F64 => self.b.ins().f64const(Ieee64::with_float(0.0)),
            ScalarTy::F32 | ScalarTy::F16 => self.b.ins().f32const(Ieee32::with_float(0.0)),
            _ => self.b.ins().iconst(types::I32, 0),
        }
    }

    /// Identity element of `min` (`max == false`) or `max` for scalar type `s`.
    fn sc_ident(&mut self, s: ScalarTy, max: bool) -> Value {
        match s {
            ScalarTy::F64 => self.b.ins().f64const(Ieee64::with_float(if max {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            })),
            ScalarTy::F32 | ScalarTy::F16 => self.b.ins().f32const(Ieee32::with_float(if max {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            })),
            ScalarTy::I32 => self
                .b
                .ins()
                .iconst(types::I32, i64::from(if max { i32::MIN } else { i32::MAX })),
            _ => self.b.ins().iconst(types::I32, if max { 0 } else { -1 }),
        }
    }

    fn sc_add(&mut self, s: ScalarTy, a: Value, b: Value) -> Value {
        if s.is_float() {
            self.b.ins().fadd(a, b)
        } else {
            self.b.ins().iadd(a, b)
        }
    }

    /// One step of `subgroupMin`/`subgroupMax`; floats combine as the `min`/`max` builtins do
    /// ([`Self::fminmax`]: a NaN operand yields the other), so the order lanes meet in is moot.
    fn sc_minmax(&mut self, s: ScalarTy, max: bool, a: Value, b: Value) -> Value {
        match (s.is_float(), s == ScalarTy::I32, max) {
            (true, _, _) => {
                let m = if max { self.b.ins().fmax(a, b) } else { self.b.ins().fmin(a, b) };
                let na = self.b.ins().fcmp(FloatCC::Unordered, a, a);
                let nb = self.b.ins().fcmp(FloatCC::Unordered, b, b);
                let r = self.b.ins().select(nb, a, m);
                self.b.ins().select(na, b, r)
            }
            (false, true, false) => self.b.ins().smin(a, b),
            (false, true, true) => self.b.ins().smax(a, b),
            (false, false, false) => self.b.ins().umin(a, b),
            (false, false, true) => self.b.ins().umax(a, b),
        }
    }

    pub(super) fn subgroup(
        &mut self,
        op: IrSubgroupOp,
        arg: Option<&Expr>,
        lane: Option<&Expr>,
        ty: &KirType,
    ) -> Val {
        let exec = self.exec();
        if op == IrSubgroupOp::Ballot {
            let pred = match arg {
                Some(e) => self.expr(e).leaves[0].a,
                None => self.splat_i32(-1),
            };
            let m = self.b.ins().band(pred, exec);
            let mut bits: Option<Value> = None;
            for i in 0..4u8 {
                let l = self.b.ins().extractlane(m, i);
                let b = self.b.ins().band_imm(l, 1);
                let b = self.b.ins().ishl_imm(b, i64::from(i));
                bits = Some(match bits {
                    None => b,
                    Some(x) => self.b.ins().bor(x, b),
                });
            }
            let v = self.b.ins().splat(I32X4, bits.unwrap());
            let z = self.splat_i32(0);
            let mut leaves = vec![self.uni(ScalarTy::U32, v)];
            leaves.extend((1..ty.lanes().max(1)).map(|_| self.uni(ScalarTy::U32, z)));
            return Val {
                ty: ty.clone(),
                leaves,
            };
        }
        let a = self.expr(arg.expect("subgroup op needs an argument"));
        let lane_idx = lane.map(|e| self.expr(e).leaves[0].a);
        let act: Vec<Value> = (0..4u8)
            .map(|i| {
                let m = self.b.ins().extractlane(exec, i);
                self.b.ins().icmp_imm(IntCC::NotEqual, m, 0)
            })
            .collect();
        let mut leaves = Vec::with_capacity(a.leaves.len());
        for l in &a.leaves {
            let s = l.s;
            let sc = self.lane_scalars(*l);
            let out = match op {
                IrSubgroupOp::Add | IrSubgroupOp::ExclusiveAdd => {
                    let z = self.sc_zero(s);
                    let mx: Vec<Value> = (0..4)
                        .map(|i| self.b.ins().select(act[i], sc[i], z))
                        .collect();
                    if op == IrSubgroupOp::Add {
                        let mut r = mx[0];
                        for &x in &mx[1..] {
                            r = self.sc_add(s, r, x);
                        }
                        [r; 4]
                    } else {
                        let r1 = mx[0];
                        let r2 = self.sc_add(s, r1, mx[1]);
                        let r3 = self.sc_add(s, r2, mx[2]);
                        [z, r1, r2, r3]
                    }
                }
                IrSubgroupOp::Min | IrSubgroupOp::Max => {
                    let max = op == IrSubgroupOp::Max;
                    let id = self.sc_ident(s, max);
                    let mx: Vec<Value> = (0..4)
                        .map(|i| self.b.ins().select(act[i], sc[i], id))
                        .collect();
                    let mut r = mx[0];
                    for &x in &mx[1..] {
                        r = self.sc_minmax(s, max, r, x);
                    }
                    [r; 4]
                }
                IrSubgroupOp::Shuffle => {
                    let mut out = [sc[0]; 4];
                    for (i, slot) in out.iter_mut().enumerate() {
                        let src = match lane_idx {
                            Some(idx) => {
                                let li = self.b.ins().extractlane(idx, i as u8);
                                let q = self.b.ins().band_imm(li, 3);
                                let e0 = self.b.ins().icmp_imm(IntCC::Equal, q, 0);
                                let e1 = self.b.ins().icmp_imm(IntCC::Equal, q, 1);
                                let e2 = self.b.ins().icmp_imm(IntCC::Equal, q, 2);
                                let r = self.b.ins().select(e2, sc[2], sc[3]);
                                let r = self.b.ins().select(e1, sc[1], r);
                                self.b.ins().select(e0, sc[0], r)
                            }
                            None => {
                                let r = self.b.ins().select(act[2], sc[2], sc[3]);
                                let r = self.b.ins().select(act[1], sc[1], r);
                                self.b.ins().select(act[0], sc[0], r)
                            }
                        };
                        *slot = src;
                    }
                    out
                }
                IrSubgroupOp::Ballot => unreachable!(),
            };
            let mut leaf = self.leaf_from_scalars(s, out);
            if matches!(
                op,
                IrSubgroupOp::Add | IrSubgroupOp::Min | IrSubgroupOp::Max
            ) {
                leaf.k = Kind::Uni;
            }
            leaves.push(leaf);
        }
        Val {
            ty: ty.clone(),
            leaves,
        }
    }

}
