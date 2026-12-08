//! Lowering of statements.

use naga::{Expression, Handle, Statement};

use crate::kir::ir::*;
use crate::hal::BackendError;

use super::{R, unsupported};
use super::ctx::{FnCtx, Low, Lowerer, intrinsic_of, is_trivial};

impl<'m> Lowerer<'m> {
    // Statements.

    fn block(&mut self, ctx: &mut FnCtx<'m>, block: &naga::Block) -> R<Vec<Stmt>> {
        ctx.out.push(Vec::new());
        let r = self.stmts(ctx, block);
        let out = ctx.out.pop().expect("block");
        r.map(|()| out)
    }

    pub(super) fn stmts(&mut self, ctx: &mut FnCtx<'m>, block: &naga::Block) -> R<()> {
        for s in block.iter() {
            self.stmt(ctx, s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, ctx: &mut FnCtx<'m>, s: &Statement) -> R<()> {
        match s {
            Statement::Emit(range) => {
                for h in range.clone() {
                    self.bake(ctx, h)?;
                }
            }
            Statement::Block(b) => self.stmts(ctx, b)?,
            Statement::If { condition, accept, reject } => {
                let (cond, _) = self.val(ctx, *condition)?;
                let then_body = self.block(ctx, accept)?;
                let else_body = self.block(ctx, reject)?;
                ctx.emit(Stmt::If { cond, then_body, else_body });
            }
            Statement::Switch { selector, cases } => {
                let (selector, _) = self.val(ctx, *selector)?;
                let mut out = Vec::new();
                let mut default = Vec::new();
                for case in cases {
                    let body = self.block(ctx, &case.body)?;
                    match case.value {
                        naga::SwitchValue::I32(v) => out.push((SwitchCase::I32(v), body, case.fall_through)),
                        naga::SwitchValue::U32(v) => out.push((SwitchCase::U32(v), body, case.fall_through)),
                        naga::SwitchValue::Default => default = body,
                    }
                }
                ctx.emit(Stmt::Switch { selector, cases: out, default });
            }
            Statement::Loop { body, continuing, break_if } => {
                let body = self.block(ctx, body)?;
                // The break condition is evaluated after the continuing block, in its scope.
                ctx.out.push(Vec::new());
                let r = self.stmts(ctx, continuing).and_then(|()| match break_if {
                    Some(h) => self.val(ctx, *h).map(|(e, _)| Some(e)),
                    None => Ok(None),
                });
                let continuing = ctx.out.pop().expect("block");
                ctx.emit(Stmt::Loop { body, continuing, break_if: r? });
            }
            Statement::Break => ctx.emit(Stmt::Break),
            Statement::Continue => ctx.emit(Stmt::Continue),
            Statement::Return { value } => {
                let value = match value {
                    Some(h) => Some(self.val(ctx, *h)?.0),
                    None => None,
                };
                ctx.emit(Stmt::Return(value));
            }
            Statement::ControlBarrier(b) | Statement::MemoryBarrier(b) => {
                let storage = b.contains(naga::Barrier::STORAGE);
                let group = b.contains(naga::Barrier::WORK_GROUP);
                let scope = match (storage, group) {
                    (true, true) => BarrierScope::StorageAndWorkgroup,
                    (false, true) => BarrierScope::Workgroup,
                    (true, false) => BarrierScope::Storage,
                    (false, false) => return unsupported(format!("barrier {b:?}")),
                };
                ctx.emit(Stmt::Barrier(scope));
            }
            Statement::Store { pointer, value } => {
                let place = self.place(ctx, *pointer)?;
                let (val, _) = self.val(ctx, *value)?;
                let stmt = self.write_place(place, val)?;
                ctx.emit(stmt);
            }
            Statement::Atomic { pointer, fun, value, result } => self.atomic(ctx, *pointer, fun, *value, *result)?,
            Statement::WorkGroupUniformLoad { pointer, result } => {
                let place = self.place(ctx, *pointer)?;
                let (read, ty) = self.read_place(&place)?;
                ctx.emit(Stmt::Barrier(BarrierScope::Workgroup));
                self.bind(ctx, *result, read, ty);
                ctx.emit(Stmt::Barrier(BarrierScope::Workgroup));
            }
            Statement::Call { function, arguments, result: Some(result) }
                if intrinsic_of(self.m.functions[*function].name.as_deref()).is_some() && arguments.len() == 1 =>
            {
                // A call of a stub named `luma_ir_<op>`: the operation itself, for the types
                // WGSL has no function for (`f64` `erf`, `lgamma`, ...).
                let op = intrinsic_of(self.m.functions[*function].name.as_deref()).expect("checked by the guard");
                let (arg, ty) = self.val(ctx, arguments[0])?;
                self.bind(ctx, *result, Expr::Unary { op, arg: arg.boxed(), ty: ty.clone() }, ty);
            }
            Statement::Call { function, arguments, result } => {
                let func = *self.fn_ids.get(function).ok_or_else(|| BackendError::Unsupported("call of an unreachable function".into()))?;
                let mut args = Vec::with_capacity(arguments.len());
                for a in arguments {
                    args.push(self.val(ctx, *a)?.0);
                }
                let ret = match &self.m.functions[*function].result {
                    Some(r) => Some(self.ty(r.ty)?),
                    None => None,
                };
                let call = Expr::Call { func, args, ty: ret.clone() };
                match (result, ret) {
                    (Some(r), Some(ty)) => self.bind(ctx, *r, call, ty),
                    _ => ctx.emit(Stmt::Discard(call)),
                }
            }
            Statement::SubgroupBallot { result, predicate } => {
                let arg = match predicate {
                    Some(p) => Some(self.val(ctx, *p)?.0.boxed()),
                    None => None,
                };
                let ty = KirType::vec(ScalarTy::U32, 4);
                let e = Expr::Subgroup { op: IrSubgroupOp::Ballot, arg, lane: None, ty: ty.clone() };
                self.bind(ctx, *result, e, ty);
            }
            Statement::SubgroupGather { mode, argument, result } => {
                let (arg, ty) = self.val(ctx, *argument)?;
                let lane = match mode {
                    naga::GatherMode::BroadcastFirst => None,
                    naga::GatherMode::Broadcast(l) | naga::GatherMode::Shuffle(l) => Some(self.val(ctx, *l)?.0.boxed()),
                    other => return unsupported(format!("subgroup gather {other:?}")),
                };
                let e = Expr::Subgroup { op: IrSubgroupOp::Shuffle, arg: Some(arg.boxed()), lane, ty: ty.clone() };
                self.bind(ctx, *result, e, ty);
            }
            Statement::SubgroupCollectiveOperation { op, collective_op, argument, result } => {
                use naga::{CollectiveOperation as C, SubgroupOperation as O};
                let (arg, ty) = self.val(ctx, *argument)?;
                let sub = |op: IrSubgroupOp, arg: Expr, ty: &KirType| Expr::Subgroup {
                    op,
                    arg: Some(arg.boxed()),
                    lane: None,
                    ty: ty.clone(),
                };
                let e = match (collective_op, op) {
                    (C::Reduce, O::Add) => sub(IrSubgroupOp::Add, arg, &ty),
                    (C::Reduce, O::Min) => sub(IrSubgroupOp::Min, arg, &ty),
                    (C::Reduce, O::Max) => sub(IrSubgroupOp::Max, arg, &ty),
                    (C::ExclusiveScan, O::Add) => sub(IrSubgroupOp::ExclusiveAdd, arg, &ty),
                    (C::InclusiveScan, O::Add) => {
                        let arg = self.stable(ctx, arg, &ty, "scan");
                        let ex = sub(IrSubgroupOp::ExclusiveAdd, arg.clone(), &ty);
                        Expr::Binary { op: IrBinOp::Add, lhs: ex.boxed(), rhs: arg.boxed(), ty: ty.clone() }
                    }
                    (c, o) => return unsupported(format!("subgroup operation {o:?} ({c:?})")),
                };
                self.bind(ctx, *result, e, ty);
            }
            other => return unsupported(format!("statement {other:?}")),
        }
        Ok(())
    }

    /// Names the value of expression `h`: `let t = e;`.
    fn bind(&mut self, ctx: &mut FnCtx<'m>, h: Handle<Expression>, e: Expr, ty: KirType) {
        let name = ctx
            .func
            .and_then(|f| f.named_expressions.get(&h))
            .cloned()
            .unwrap_or_else(|| format!("t{}", h.index()));
        let local = ctx.local(&name, ty.clone(), false);
        ctx.emit(Stmt::Let { local, init: e });
        ctx.baked[h.index()] = Some((local, ty));
    }

    /// At an `Emit`: names the loads (their value depends on when they run) and the values used
    /// more than once.
    fn bake(&mut self, ctx: &mut FnCtx<'m>, h: Handle<Expression>) -> R<()> {
        let arena = ctx.arena;
        let is_load = matches!(arena[h], Expression::Load { .. } | Expression::ImageLoad { .. } | Expression::ImageSample { .. });
        if !is_load && ctx.uses[h.index()] < 2 {
            return Ok(());
        }
        if let Low::Val(e, ty) = self.expr(ctx, h)? {
            let cheap = matches!(e, Expr::GridSize(_) | Expr::UniformRead { .. } | Expr::LitU32(_) | Expr::LitI32(_) | Expr::LitF32(_) | Expr::LitBool(_));
            if !(is_trivial(&e) && !is_load) && !cheap {
                self.bind(ctx, h, e, ty);
            }
        }
        Ok(())
    }

    /// Emits `let name = e;` for a value that is used more than once inside a lowered expansion;
    /// constant expressions have nowhere to put it and repeat `e`.
    pub(super) fn stable(&mut self, ctx: &mut FnCtx<'m>, e: Expr, ty: &KirType, name: &str) -> Expr {
        if is_trivial(&e) || ctx.func.is_none() {
            return e;
        }
        let local = ctx.local(name, ty.clone(), false);
        ctx.emit(Stmt::Let { local, init: e });
        Expr::Local(local)
    }

    fn atomic(&mut self, ctx: &mut FnCtx<'m>, pointer: Handle<Expression>, fun: &naga::AtomicFunction, value: Handle<Expression>, result: Option<Handle<Expression>>) -> R<()> {
        use naga::AtomicFunction as A;
        let place = self.place(ctx, pointer)?;
        let KirType::Atomic(elem_ty) = place.ty else {
            return unsupported("atomic operation on a non-atomic pointer");
        };
        let target = self.atomic_target(&place)?;
        let (val, _) = self.val(ctx, value)?;
        let op = match fun {
            A::Add => IrAtomicOp::Add,
            A::Subtract => IrAtomicOp::Sub,
            A::And => IrAtomicOp::And,
            A::InclusiveOr => IrAtomicOp::Or,
            A::ExclusiveOr => IrAtomicOp::Xor,
            A::Min => IrAtomicOp::Min,
            A::Max => IrAtomicOp::Max,
            A::Exchange { compare: None } => IrAtomicOp::Exchange,
            A::Exchange { compare: Some(cmp) } => {
                let (cmp, _) = self.val(ctx, *cmp)?;
                let old = ctx.local("old_value", KirType::Scalar(elem_ty), false);
                let ex = ctx.local("exchanged", KirType::BOOL, false);
                if let Some(r) = result {
                    ctx.pairs.insert(r.index(), (old, ex));
                }
                ctx.emit(Stmt::AtomicCompareExchange { dst_old: old, dst_exchanged: ex, elem_ty, target, cmp, val });
                return Ok(());
            }
        };
        let dst = result.map(|r| {
            let local = ctx.local(&format!("t{}", r.index()), KirType::Scalar(elem_ty), false);
            ctx.baked[r.index()] = Some((local, KirType::Scalar(elem_ty)));
            local
        });
        ctx.emit(Stmt::AtomicRmw { dst, op, elem_ty, target, val });
        Ok(())
    }

}
