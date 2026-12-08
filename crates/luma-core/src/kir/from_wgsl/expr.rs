//! Lowering of expressions.

use naga::{Expression, Handle};

use crate::kir::ir::*;
use crate::hal::{BackendError, BindingKind};

use super::{R, unsupported};
use super::ctx::{ArgInfo, FnCtx, GRID_STRUCT, Low, Lowerer, Place, Root, Slot, bool_like};

impl<'m> Lowerer<'m> {
    // Expressions.

    pub(super) fn val(&mut self, ctx: &mut FnCtx<'m>, h: Handle<Expression>) -> R<(Expr, KirType)> {
        match self.expr(ctx, h)? {
            Low::Val(e, t) => Ok((e, t)),
            Low::Place(_) => unsupported("a pointer used as a value"),
            Low::Pair(..) => unsupported("the whole result of an atomic compare-exchange"),
        }
    }

    fn literal(&self, l: naga::Literal) -> R<(Expr, KirType)> {
        use naga::Literal as L;
        Ok(match l {
            L::F64(v) => (Expr::LitF64(v), KirType::Scalar(ScalarTy::F64)),
            L::F32(v) => (Expr::LitF32(v), KirType::F32),
            L::F16(v) => (Expr::LitF16(f32::from(v)), KirType::Scalar(ScalarTy::F16)),
            L::U32(v) => (Expr::LitU32(v), KirType::U32),
            L::I32(v) => (Expr::LitI32(v), KirType::I32),
            L::Bool(v) => (Expr::LitBool(v), KirType::BOOL),
            L::AbstractInt(v) => (Expr::LitI32(v as i32), KirType::I32),
            L::AbstractFloat(v) => (Expr::LitF32(v as f32), KirType::F32),
            other => return unsupported(format!("literal {other:?}")),
        })
    }

    pub(super) fn expr(&mut self, ctx: &mut FnCtx<'m>, h: Handle<Expression>) -> R<Low> {
        if let Some((l, ty)) = &ctx.baked[h.index()] {
            return Ok(Low::Val(Expr::Local(*l), ty.clone()));
        }
        if let Some(&(a, b)) = ctx.pairs.get(&h.index()) {
            return Ok(Low::Pair(a, b));
        }
        let arena = ctx.arena;
        let m = self.m;
        match &arena[h] {
            Expression::Literal(l) => {
                let (e, t) = self.literal(*l)?;
                Ok(Low::Val(e, t))
            }
            Expression::Constant(c) => {
                let (e, t) = self.global_expr(m.constants[*c].init)?;
                Ok(Low::Val(e, t))
            }
            Expression::ZeroValue(t) => {
                let ty = self.ty(*t)?;
                Ok(Low::Val(Expr::ZeroVal(ty.clone()), ty))
            }
            Expression::Compose { ty, components } => {
                let ty = self.ty(*ty)?;
                let mut comps = Vec::with_capacity(components.len());
                for c in components {
                    comps.push(self.val(ctx, *c)?.0);
                }
                Ok(Low::Val(Expr::Compose { ty: ty.clone(), comps }, ty))
            }
            Expression::Access { base, index } => {
                let (idx, _) = self.val(ctx, *index)?;
                let step = AccessStep::Index(idx.boxed());
                match self.expr(ctx, *base)? {
                    Low::Place(p) => Ok(Low::Place(self.extend_place(p, step)?)),
                    Low::Val(e, t) => {
                        let ty = self.step_ty(&t, &step)?;
                        Ok(Low::Val(self.access_val(e, step, ty.clone()), ty))
                    }
                    Low::Pair(..) => unsupported("indexing an atomic compare-exchange result"),
                }
            }
            Expression::AccessIndex { base, index } => {
                if let Expression::FunctionArgument(i) = &arena[*base]
                    && let Some(ArgInfo::Members(locals)) = ctx.args.get(*i as usize)
                {
                    let local = *locals.get(*index as usize).ok_or_else(|| BackendError::Unsupported("argument member out of range".into()))?;
                    let ty = ctx.locals[local.0 as usize].1.clone();
                    return Ok(Low::Val(Expr::Local(local), ty));
                }
                match self.expr(ctx, *base)? {
                    Low::Place(p) => {
                        let step = Self::index_step(&p.ty, *index);
                        Ok(Low::Place(self.extend_place(p, step)?))
                    }
                    Low::Val(e, t) => {
                        let step = Self::index_step(&t, *index);
                        let ty = self.step_ty(&t, &step)?;
                        Ok(Low::Val(self.access_val(e, step, ty.clone()), ty))
                    }
                    Low::Pair(old, exchanged) => {
                        let (local, ty) = if *index == 0 {
                            (old, ctx.locals[old.0 as usize].1.clone())
                        } else {
                            (exchanged, KirType::BOOL)
                        };
                        Ok(Low::Val(Expr::Local(local), ty))
                    }
                }
            }
            Expression::Splat { size, value } => {
                let (v, t) = self.val(ctx, *value)?;
                let elem = t.scalar().ok_or_else(|| BackendError::Unsupported("splat of a non-scalar".into()))?;
                let lanes = u8::from(*size);
                Ok(Low::Val(Expr::Splat { elem, lanes, val: v.boxed() }, KirType::vec(elem, lanes)))
            }
            Expression::Swizzle { size, vector, pattern } => {
                let (v, t) = self.val(ctx, *vector)?;
                let elem = t.elem_scalar().ok_or_else(|| BackendError::Unsupported("swizzle of a non-vector".into()))?;
                let len = u8::from(*size);
                let indices = [pattern[0] as u8, pattern[1] as u8, pattern[2] as u8, pattern[3] as u8];
                let ty = KirType::vec(elem, len);
                Ok(Low::Val(Expr::Swizzle { base: v.boxed(), indices, len, ty: ty.clone() }, ty))
            }
            Expression::FunctionArgument(i) => match ctx.args.get(*i as usize) {
                Some(ArgInfo::Value(ty)) => Ok(Low::Val(Expr::FnParam(*i), ty.clone())),
                Some(ArgInfo::Builtin(l, ty)) => Ok(Low::Val(Expr::Local(*l), ty.clone())),
                _ => unsupported("an entry point argument struct used as a whole"),
            },
            Expression::GlobalVariable(g) => self.global_place(*g).map(Low::Place),
            Expression::LocalVariable(l) => {
                let ty = self.ty(ctx.func.expect("function").local_variables[*l].ty)?;
                let local = ctx.var_locals[l.index()];
                Ok(Low::Place(Place { root: Root::Local(local), root_ty: ty.clone(), path: Vec::new(), ty }))
            }
            Expression::Load { pointer } => {
                let place = self.place(ctx, *pointer)?;
                let (e, t) = self.read_place(&place)?;
                Ok(Low::Val(e, t))
            }
            Expression::Unary { op, expr } => {
                let (e, ty) = self.val(ctx, *expr)?;
                let op = match op {
                    naga::UnaryOperator::Negate => IrUnOp::Neg,
                    naga::UnaryOperator::LogicalNot => IrUnOp::Not,
                    naga::UnaryOperator::BitwiseNot => IrUnOp::BitNot,
                };
                Ok(Low::Val(Expr::Unary { op, arg: e.boxed(), ty: ty.clone() }, ty))
            }
            Expression::Binary { op, left, right } => {
                use naga::BinaryOperator as B;
                let (l, lt) = self.val(ctx, *left)?;
                let (r, rt) = self.val(ctx, *right)?;
                if Self::mat_shape(&lt).is_some() || Self::mat_shape(&rt).is_some() {
                    let (e, t) = self.matrix_binary(ctx, *op, l, lt, r, rt)?;
                    return Ok(Low::Val(e, t));
                }
                let op = match op {
                    B::Add => IrBinOp::Add,
                    B::Subtract => IrBinOp::Sub,
                    B::Multiply => IrBinOp::Mul,
                    B::Divide => IrBinOp::Div,
                    B::Modulo => IrBinOp::Rem,
                    B::Equal => IrBinOp::Eq,
                    B::NotEqual => IrBinOp::Ne,
                    B::Less => IrBinOp::Lt,
                    B::LessEqual => IrBinOp::Le,
                    B::Greater => IrBinOp::Gt,
                    B::GreaterEqual => IrBinOp::Ge,
                    B::And => IrBinOp::BitAnd,
                    B::ExclusiveOr => IrBinOp::BitXor,
                    B::InclusiveOr => IrBinOp::BitOr,
                    B::LogicalAnd => IrBinOp::And,
                    B::LogicalOr => IrBinOp::Or,
                    B::ShiftLeft => IrBinOp::Shl,
                    B::ShiftRight => IrBinOp::Shr,
                };
                let ty = if op.is_comparison() {
                    bool_like(if matches!(lt, KirType::Vec { .. }) { &lt } else { &rt })
                } else if matches!(op, IrBinOp::And | IrBinOp::Or) {
                    KirType::BOOL
                } else if matches!(lt, KirType::Vec { .. }) || !matches!(rt, KirType::Vec { .. }) {
                    lt
                } else {
                    rt
                };
                Ok(Low::Val(Expr::Binary { op, lhs: l.boxed(), rhs: r.boxed(), ty: ty.clone() }, ty))
            }
            Expression::Select { condition, accept, reject } => {
                let (c, _) = self.val(ctx, *condition)?;
                let (a, ty) = self.val(ctx, *accept)?;
                let (r, _) = self.val(ctx, *reject)?;
                Ok(Low::Val(Expr::Ternary { op: IrTernaryOp::Select, a: c.boxed(), b: a.boxed(), c: r.boxed(), ty: ty.clone() }, ty))
            }
            Expression::Relational { fun, argument } => {
                let (e, t) = self.val(ctx, *argument)?;
                let (op, ty) = match fun {
                    naga::RelationalFunction::All => (IrUnOp::All, KirType::BOOL),
                    naga::RelationalFunction::Any => (IrUnOp::Any, KirType::BOOL),
                    naga::RelationalFunction::IsNan => (IrUnOp::IsNan, bool_like(&t)),
                    naga::RelationalFunction::IsInf => (IrUnOp::IsInf, bool_like(&t)),
                };
                Ok(Low::Val(Expr::Unary { op, arg: e.boxed(), ty: ty.clone() }, ty))
            }
            Expression::Math { fun, arg, arg1, arg2, .. } => {
                let mut args = vec![self.val(ctx, *arg)?];
                for a in [arg1, arg2].into_iter().flatten() {
                    args.push(self.val(ctx, *a)?);
                }
                let (e, t) = self.math(ctx, *fun, args)?;
                Ok(Low::Val(e, t))
            }
            Expression::As { expr, kind, convert } => {
                let (e, src) = self.val(ctx, *expr)?;
                if let Some(shape) = Self::mat_shape(&src) {
                    let (e, t) = self.matrix_cast(ctx, e, src, shape, *kind, *convert)?;
                    return Ok(Low::Val(e, t));
                }
                let from = src.elem_scalar().ok_or_else(|| BackendError::Unsupported("cast of an aggregate".into()))?;
                let width = convert.unwrap_or(from.size_bytes() as u8);
                let to = self.scalar(naga::Scalar { kind: *kind, width: if *kind == naga::ScalarKind::Bool { 1 } else { width } })?;
                if to == from {
                    return Ok(Low::Val(e, src));
                }
                let dst = match &src {
                    KirType::Vec { lanes, .. } => KirType::vec(to, *lanes),
                    _ => KirType::Scalar(to),
                };
                let cast = match convert {
                    None => CastKind::Bitcast,
                    Some(_) if from.is_float() && to.is_int() => CastKind::FloatToIntSat,
                    Some(_) => CastKind::Convert,
                };
                Ok(Low::Val(Expr::Cast { kind: cast, expr: e.boxed(), src_ty: src, dst_ty: dst.clone() }, dst))
            }
            Expression::ImageLoad { image, coordinate, array_index: None, sample: None, level: _ } => {
                let binding = self.image_binding(ctx, *image)?;
                let (coords, ty) = self.val(ctx, *coordinate)?;
                let coords = match ty {
                    KirType::Vec { elem: ScalarTy::I32, lanes: 2 } => coords,
                    KirType::Vec { elem: ScalarTy::U32, lanes: 2 } => {
                        let to = KirType::vec(ScalarTy::I32, 2);
                        Expr::Cast { kind: CastKind::Bitcast, expr: coords.boxed(), src_ty: ty, dst_ty: to }
                    }
                    other => return unsupported(format!("texture coordinates of type {other:?}")),
                };
                Ok(Low::Val(Expr::Texture { op: TextureOp::Load, binding, coords: coords.boxed() }, KirType::vec(ScalarTy::F32, 4)))
            }
            Expression::ImageSample { image, sampler: _, gather, coordinate, array_index: None, offset: None, level, depth_ref: None, clamp_to_edge: false } => {
                let binding = self.image_binding(ctx, *image)?;
                let (coords, ty) = self.val(ctx, *coordinate)?;
                if ty != KirType::vec(ScalarTy::F32, 2) {
                    return unsupported(format!("texture coordinates of type {ty:?}"));
                }
                let op = match (gather, level) {
                    (Some(component), naga::SampleLevel::Zero) => TextureOp::Gather(*component as u8),
                    (None, naga::SampleLevel::Zero | naga::SampleLevel::Exact(_)) => TextureOp::Sample,
                    _ => return unsupported("a texture sample that is neither `textureGather` nor `textureSampleLevel`"),
                };
                Ok(Low::Val(Expr::Texture { op, binding, coords: coords.boxed() }, KirType::vec(ScalarTy::F32, 4)))
            }
            Expression::ArrayLength(p) => match self.place(ctx, *p)? {
                Place { root: Root::Storage(binding), path, .. } if path.is_empty() => Ok(Low::Val(Expr::ArrayLength { binding }, KirType::U32)),
                _ => unsupported("arrayLength of anything but a storage binding"),
            },
            Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. } => unsupported("a statement result used before its statement"),
            other => unsupported(format!("expression {other:?}")),
        }
    }

    /// The binding number of the `texture_2d<f32>` global that `image` names.
    fn image_binding(&mut self, ctx: &FnCtx<'m>, image: Handle<Expression>) -> R<u32> {
        match &ctx.arena[image] {
            Expression::GlobalVariable(g) => match self.slots[g.index()] {
                Slot::Binding(b) if self.bindings[b as usize].kind == BindingKind::Texture2d => Ok(b),
                _ => unsupported("a texture that is not a kernel argument"),
            },
            _ => unsupported("a texture that is not a global variable"),
        }
    }

    fn global_place(&mut self, g: Handle<naga::GlobalVariable>) -> R<Place> {
        let m = self.m;
        let var = &m.global_variables[g];
        let place = |root, root_ty: KirType| Place { root, ty: root_ty.clone(), root_ty, path: Vec::new() };
        match self.slots[g.index()] {
            Slot::Grid => Ok(place(Root::Grid, KirType::Struct(GRID_STRUCT))),
            Slot::Binding(b) => {
                let decl = &self.bindings[b as usize];
                let root = if decl.kind == BindingKind::Uniform { Root::Uniform(b) } else { Root::Storage(b) };
                let root_ty = if decl.is_unsized_array {
                    KirType::Array { elem: Box::new(decl.elem_ty.clone()), len: 0, stride: decl.element_stride.unwrap_or(0) }
                } else {
                    decl.elem_ty.clone()
                };
                Ok(place(root, root_ty))
            }
            Slot::Shared(s) => {
                let decl = &self.shared[s as usize];
                let root_ty = match decl.len {
                    Some(len) => {
                        let (size, align) = decl.elem_ty.layout(&self.structs);
                        KirType::Array { elem: Box::new(decl.elem_ty.clone()), len, stride: size.next_multiple_of(align) }
                    }
                    None => decl.elem_ty.clone(),
                };
                Ok(place(Root::Shared(s), root_ty))
            }
            Slot::Private(p) => Ok(place(Root::Private(p), self.privates[p as usize].ty.clone())),
            Slot::None => unsupported(format!("global variable `{}`", var.name.as_deref().unwrap_or(""))),
        }
    }

}
