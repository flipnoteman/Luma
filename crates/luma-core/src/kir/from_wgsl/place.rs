//! Lowering of places: access paths into bindings, shared memory and locals, and reads and writes through them.

use naga::{Expression, Handle};

use crate::kir::ir::*;
use crate::hal::BackendError;

use super::{R, unsupported};
use super::ctx::{FnCtx, GRID_STRUCT, Low, Lowerer, Place, Root};

impl<'m> Lowerer<'m> {
    // Places.

    pub(super) fn step_ty(&self, base: &KirType, step: &AccessStep) -> R<KirType> {
        match (base, step) {
            (KirType::Struct(GRID_STRUCT), AccessStep::Field(0)) => Ok(KirType::vec(ScalarTy::U32, 3)),
            (KirType::Struct(GRID_STRUCT), AccessStep::Field(1)) => Ok(KirType::U32),
            (KirType::Struct(s), AccessStep::Field(i)) => self
                .structs
                .get(*s as usize)
                .and_then(|d| d.fields.get(*i as usize))
                .map(|f| f.ty.clone())
                .ok_or_else(|| BackendError::Unsupported("struct field out of range".into())),
            (KirType::Vec { elem, .. }, _) => Ok(KirType::Scalar(*elem)),
            (KirType::Array { elem, .. }, AccessStep::Index(_)) => Ok((**elem).clone()),
            (base, step) => unsupported(format!("access {step:?} into {base:?}")),
        }
    }

    /// The step of `AccessIndex(base, i)`.
    pub(super) fn index_step(base: &KirType, i: u32) -> AccessStep {
        match base {
            KirType::Array { .. } => AccessStep::Index(Expr::LitU32(i).boxed()),
            _ => AccessStep::Field(i),
        }
    }

    pub(super) fn extend_place(&self, mut place: Place, step: AccessStep) -> R<Place> {
        place.ty = self.step_ty(&place.ty, &step)?;
        place.path.push(step);
        Ok(place)
    }

    pub(super) fn place(&mut self, ctx: &mut FnCtx<'m>, h: Handle<Expression>) -> R<Place> {
        match self.expr(ctx, h)? {
            Low::Place(p) => Ok(p),
            _ => unsupported("a pointer that is not a variable access"),
        }
    }

    pub(super) fn atomic_target(&self, place: &Place) -> R<AtomicTarget> {
        let index = match place.path.as_slice() {
            [] => None,
            [AccessStep::Index(i)] => Some(i.clone()),
            _ => return unsupported("atomic in a struct field"),
        };
        match place.root {
            Root::Storage(binding) => Ok(AtomicTarget::Storage { binding, index }),
            Root::Shared(shared) => Ok(AtomicTarget::Shared { shared, index }),
            _ => unsupported("atomic outside storage or workgroup memory"),
        }
    }

    pub(super) fn read_place(&self, place: &Place) -> R<(Expr, KirType)> {
        if let KirType::Atomic(s) = place.ty {
            let target = self.atomic_target(place)?;
            return Ok((Expr::AtomicLoad { target, ty: s }, KirType::Scalar(s)));
        }
        let ty = place.ty.clone();
        let fold = |mut e: Expr| -> R<(Expr, KirType)> {
            let mut cur = place.root_ty.clone();
            for step in &place.path {
                cur = self.step_ty(&cur, step)?;
                e = self.access_val(e, step.clone(), cur.clone());
            }
            Ok((e, cur))
        };
        match place.root {
            Root::Grid => self.read_grid(&place.path),
            Root::Local(l) => fold(Expr::Local(l)),
            Root::Private(p) => fold(Expr::Private(p)),
            Root::Uniform(binding) => Ok((Expr::UniformRead { binding, path: place.path.clone(), ty: ty.clone() }, ty)),
            Root::Storage(binding) => {
                if self.bindings[binding as usize].is_unsized_array
                    && let [AccessStep::Index(i)] = place.path.as_slice()
                {
                    return Ok((Expr::Load { binding, index: i.clone(), ty: ty.clone() }, ty));
                }
                Ok((Expr::StorageRead { binding, path: place.path.clone(), ty: ty.clone() }, ty))
            }
            Root::Shared(shared) => {
                if self.shared[shared as usize].len.is_some()
                    && let [AccessStep::Index(i)] = place.path.as_slice()
                {
                    return Ok((Expr::SharedLoad { shared, index: i.clone(), ty: ty.clone() }, ty));
                }
                Ok((Expr::SharedRead { shared, path: place.path.clone(), ty: ty.clone() }, ty))
            }
        }
    }

    fn read_grid(&self, path: &[AccessStep]) -> R<(Expr, KirType)> {
        let vec3 = KirType::vec(ScalarTy::U32, 3);
        let size = || Expr::Compose { ty: vec3.clone(), comps: (0..3).map(Expr::GridSize).collect() };
        match path {
            [AccessStep::Field(0)] => Ok((size(), vec3.clone())),
            [AccessStep::Field(0), AccessStep::Field(k)] if *k < 3 => Ok((Expr::GridSize(*k as u8), KirType::U32)),
            [AccessStep::Field(0), AccessStep::Index(i)] => match **i {
                Expr::LitU32(k) if k < 3 => Ok((Expr::GridSize(k as u8), KirType::U32)),
                _ => Ok((Expr::Access { base: size().boxed(), step: AccessStep::Index(i.clone()), ty: KirType::U32 }, KirType::U32)),
            },
            [AccessStep::Field(1)] => Ok((Expr::LitU32(0), KirType::U32)),
            _ => unsupported("this use of the luma grid uniform"),
        }
    }

    pub(super) fn write_place(&self, place: Place, val: Expr) -> R<Stmt> {
        if matches!(place.ty, KirType::Atomic(_)) {
            let target = self.atomic_target(&place)?;
            return Ok(Stmt::AtomicStore { target, val });
        }
        let fold = |mut lv: LValue| {
            for step in place.path.iter().cloned() {
                lv = match step {
                    AccessStep::Field(field) => LValue::Field { base: Box::new(lv), field },
                    AccessStep::Index(index) => LValue::Index { base: Box::new(lv), index },
                };
            }
            lv
        };
        Ok(match place.root {
            Root::Local(l) => Stmt::Assign { dst: fold(LValue::Local(l)), val },
            Root::Private(p) => Stmt::Assign { dst: fold(LValue::Private(p)), val },
            Root::Storage(binding) => {
                if self.bindings[binding as usize].is_unsized_array
                    && let [AccessStep::Index(i)] = place.path.as_slice()
                {
                    Stmt::Store { binding, index: (**i).clone(), val }
                } else {
                    Stmt::Assign { dst: LValue::Storage { binding, path: place.path }, val }
                }
            }
            Root::Shared(shared) => {
                if self.shared[shared as usize].len.is_some()
                    && let [AccessStep::Index(i)] = place.path.as_slice()
                {
                    Stmt::SharedStore { shared, index: (**i).clone(), val }
                } else {
                    Stmt::Assign { dst: LValue::Shared { shared, path: place.path }, val }
                }
            }
            Root::Uniform(_) | Root::Grid => return unsupported("a store to a uniform"),
        })
    }

    pub(super) fn access_val(&self, base: Expr, step: AccessStep, ty: KirType) -> Expr {
        // A lane of a vector built from scalars is that scalar.
        if let (Expr::Compose { comps, ty: KirType::Vec { lanes, .. } }, AccessStep::Field(k)) = (&base, &step)
            && comps.len() == usize::from(*lanes)
            && let Some(c) = comps.get(*k as usize)
        {
            return c.clone();
        }
        Expr::Access { base: base.boxed(), step, ty }
    }

}
