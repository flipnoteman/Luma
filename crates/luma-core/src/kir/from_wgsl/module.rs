//! Lowering of the entry point and the functions it calls: types, builtins and the module-level state.

use std::collections::{HashMap, HashSet};

use naga::{Expression, Function, Handle};

use crate::kir::ir::*;
use crate::hal::{BackendError, BindingKind};

use super::{R, unsupported};
use super::reflect::reflect_kind;
use super::ctx::{ArgInfo, FnCtx, Lowered, Lowerer, Slot, block_operands, collect_calls, expr_operands};

impl<'m> Lowerer<'m> {
    pub(super) fn new(m: &'m naga::Module) -> R<Self> {
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(m.to_ctx()).map_err(|e| BackendError::ShaderCompile(format!("{e:?}")))?;
        Ok(Lowerer {
            m,
            layouter,
            types: HashMap::new(),
            structs: Vec::new(),
            slots: vec![Slot::None; m.global_variables.len()],
            bindings: Vec::new(),
            shared: Vec::new(),
            privates: Vec::new(),
            fn_ids: HashMap::new(),
        })
    }

    // Types.

    pub(super) fn scalar(&self, s: naga::Scalar) -> R<ScalarTy> {
        use naga::ScalarKind as K;
        Ok(match (s.kind, s.width) {
            (K::Bool, _) => ScalarTy::Bool,
            (K::Sint | K::AbstractInt, 4 | 8) => ScalarTy::I32,
            (K::Uint, 4) => ScalarTy::U32,
            (K::Float | K::AbstractFloat, 4) => ScalarTy::F32,
            (K::Float, 2) => ScalarTy::F16,
            (K::Float, 8) => ScalarTy::F64,
            (kind, width) => return unsupported(format!("{kind:?} of {width} bytes")),
        })
    }

    pub(super) fn ty(&mut self, h: Handle<naga::Type>) -> R<KirType> {
        if let Some(t) = self.types.get(&h) {
            return Ok(t.clone());
        }
        use naga::TypeInner as T;
        let m = self.m;
        let ty = match &m.types[h].inner {
            T::Scalar(s) => KirType::Scalar(self.scalar(*s)?),
            T::Vector { size, scalar } => KirType::Vec { elem: self.scalar(*scalar)?, lanes: u8::from(*size) },
            T::Atomic(s) => KirType::Atomic(self.scalar(*s)?),
            T::Array { base, size: naga::ArraySize::Constant(n), stride } => {
                KirType::Array { elem: Box::new(self.ty(*base)?), len: n.get(), stride: *stride }
            }
            T::Struct { members, span } => {
                let mut fields = Vec::with_capacity(members.len());
                for (i, member) in members.iter().enumerate() {
                    let name = member.name.clone().unwrap_or_else(|| format!("f{i}"));
                    fields.push(StructField { name, ty: self.ty(member.ty)?, offset: member.offset });
                }
                let name = m.types[h].name.clone().unwrap_or_else(|| format!("S{}", self.structs.len()));
                let align = self.layouter[h].alignment.round_up(1);
                self.structs.push(StructDecl { name, fields, size: *span, align });
                KirType::Struct(self.structs.len() as u32 - 1)
            }
            // A matrix is its columns, as in memory: `array<vecR<T>, C>` at the matrix's stride.
            T::Matrix { columns, rows, scalar } => {
                let col = KirType::Vec { elem: self.scalar(*scalar)?, lanes: u8::from(*rows) };
                let (size, align) = col.layout(&self.structs);
                KirType::Array { elem: Box::new(col), len: u32::from(*columns), stride: size.next_multiple_of(align) }
            }
            other => return unsupported(format!("type {other:?}")),
        };
        self.types.insert(h, ty.clone());
        Ok(ty)
    }

    // Declarations.

    pub(super) fn lower(mut self, entry_index: usize, used: &naga::valid::FunctionInfo, decl_order: &[Handle<naga::GlobalVariable>]) -> R<KernelModule> {
        let m = self.m;
        // Bindings, by binding number.
        for (number, &h) in decl_order.iter().enumerate() {
            let var = &m.global_variables[h];
            let name = var.name.clone().unwrap_or_default();
            let kind = reflect_kind(m, var)
                .ok_or_else(|| BackendError::KernelBinding(format!("`{name}` is neither a storage buffer, a uniform, a `texture_2d<f32>` nor a `sampler`")))?;
            let inner = &m.types[var.ty].inner;
            let decl = match (kind, inner) {
                (BindingKind::Texture2d, _) => BindingDecl {
                    name,
                    kind,
                    elem_ty: KirType::vec(ScalarTy::F32, 4),
                    is_unsized_array: false,
                    element_stride: None,
                    min_size: None,
                },
                (BindingKind::Sampler, _) => BindingDecl { name, kind, elem_ty: KirType::U32, is_unsized_array: false, element_stride: None, min_size: None },
                (BindingKind::Uniform, inner) => BindingDecl {
                    name,
                    kind,
                    elem_ty: self.ty(var.ty)?,
                    is_unsized_array: false,
                    element_stride: None,
                    min_size: inner.try_size(m.to_ctx()),
                },
                (_, naga::TypeInner::Array { base, size: naga::ArraySize::Dynamic, stride }) => BindingDecl {
                    name,
                    kind,
                    elem_ty: self.ty(*base)?,
                    is_unsized_array: true,
                    element_stride: Some(*stride),
                    min_size: None,
                },
                (_, naga::TypeInner::Array { stride, .. }) => BindingDecl {
                    name,
                    kind,
                    elem_ty: self.ty(var.ty)?,
                    is_unsized_array: false,
                    element_stride: Some(*stride),
                    min_size: None,
                },
                _ => BindingDecl { name, kind, elem_ty: self.ty(var.ty)?, is_unsized_array: false, element_stride: None, min_size: None },
            };
            self.bindings.push(decl);
            self.slots[h.index()] = Slot::Binding(number as u32);
        }
        // Grid, workgroup and private variables the entry point uses.
        for (h, var) in m.global_variables.iter() {
            if used[h].is_empty() {
                continue;
            }
            match var.space {
                naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. } => {
                    if var.binding.is_some_and(|rb| rb.group == 0) {
                        self.slots[h.index()] = Slot::Grid;
                    }
                }
                naga::AddressSpace::WorkGroup => {
                    let name = var.name.clone().unwrap_or_else(|| format!("shared{}", self.shared.len()));
                    let (elem_ty, len) = match &m.types[var.ty].inner {
                        naga::TypeInner::Array { base, size: naga::ArraySize::Constant(n), .. } => (self.ty(*base)?, Some(n.get())),
                        _ => (self.ty(var.ty)?, None),
                    };
                    self.shared.push(SharedDecl { name, elem_ty, len });
                    self.slots[h.index()] = Slot::Shared(self.shared.len() as u32 - 1);
                }
                naga::AddressSpace::Private => {
                    let name = var.name.clone().unwrap_or_else(|| format!("private{}", self.privates.len()));
                    let ty = self.ty(var.ty)?;
                    let init = match var.init {
                        Some(init) => Some(self.global_expr(init)?.0),
                        None => None,
                    };
                    self.privates.push(PrivateDecl { name, ty, init });
                    self.slots[h.index()] = Slot::Private(self.privates.len() as u32 - 1);
                }
                // Textures and samplers are bindings (declared above).
                naga::AddressSpace::Handle if matches!(self.slots[h.index()], Slot::Binding(_)) => {}
                other => return unsupported(format!("global variable `{}` in address space {other:?}", var.name.as_deref().unwrap_or(""))),
            }
        }

        // Functions the entry point reaches, callees first (naga keeps its arena in that order).
        let entry = &m.entry_points[entry_index];
        let mut reached: HashSet<Handle<Function>> = HashSet::new();
        let mut work = Vec::new();
        collect_calls(&entry.function.body, &mut work);
        while let Some(f) = work.pop() {
            if reached.insert(f) {
                collect_calls(&m.functions[f].body, &mut work);
            }
        }
        let order: Vec<Handle<Function>> = m.functions.iter().map(|(h, _)| h).filter(|h| reached.contains(h)).collect();
        for (i, h) in order.iter().enumerate() {
            self.fn_ids.insert(*h, FnId(i as u32));
        }
        let mut functions = Vec::with_capacity(order.len());
        for h in &order {
            functions.push(self.lower_function(&m.functions[*h], false)?.into_function());
        }
        let lowered = self.lower_function(&entry.function, true)?;
        Ok(KernelModule {
            label: entry.name.clone(),
            entry: entry.name.clone(),
            workgroup_size: entry.workgroup_size,
            uses_exact_f32: false,
            relaxed_atomic_loads: false,
            structs: self.structs,
            bindings: self.bindings,
            shared: self.shared,
            privates: self.privates,
            functions,
            entry_builtins: lowered.builtins,
            entry_locals: lowered.locals,
            entry_body: lowered.body,
        })
    }

    pub(super) fn global_expr(&mut self, h: Handle<Expression>) -> R<(Expr, KirType)> {
        let m = self.m;
        let mut ctx = FnCtx::new(&m.global_expressions, None);
        self.val(&mut ctx, h)
    }

    // Functions.

    fn lower_function(&mut self, f: &'m Function, is_entry: bool) -> R<Lowered> {
        let mut ctx = FnCtx::new(&f.expressions, Some(f));
        let mut params = Vec::new();
        let mut builtins = Vec::new();
        for (i, arg) in f.arguments.iter().enumerate() {
            let name = arg.name.clone().unwrap_or_else(|| format!("arg{i}"));
            if !is_entry {
                let ty = self.ty(arg.ty)?;
                params.push((name, ty.clone()));
                ctx.args.push(ArgInfo::Value(ty));
                continue;
            }
            if let Some(naga::Binding::BuiltIn(b)) = &arg.binding {
                let var = self.builtin(*b)?;
                let local = ctx.local(&name, var.ty(), false);
                builtins.push((var, local));
                ctx.args.push(ArgInfo::Builtin(local, var.ty()));
            } else if let naga::TypeInner::Struct { members, .. } = &self.m.types[arg.ty].inner {
                let mut locals = Vec::new();
                for (k, member) in members.iter().enumerate() {
                    let Some(naga::Binding::BuiltIn(b)) = &member.binding else {
                        return unsupported(format!("entry point argument `{name}` member without a builtin binding"));
                    };
                    let var = self.builtin(*b)?;
                    let local = ctx.local(&format!("{name}_{}", member.name.as_deref().unwrap_or(&k.to_string())), var.ty(), false);
                    builtins.push((var, local));
                    locals.push(local);
                }
                ctx.args.push(ArgInfo::Members(locals));
            } else {
                return unsupported(format!("entry point argument `{name}` without a builtin binding"));
            }
        }
        let ret_ty = match (&f.result, is_entry) {
            (Some(r), false) => Some(self.ty(r.ty)?),
            (Some(_), true) => return unsupported("an entry point that returns a value"),
            (None, _) => None,
        };

        // Uses of each expression, to decide which values get a name.
        let mut uses = vec![0u32; f.expressions.len()];
        for (_, e) in f.expressions.iter() {
            expr_operands(e, &mut |h| uses[h.index()] += 1);
        }
        block_operands(&f.body, &mut |h| uses[h.index()] += 1);
        ctx.uses = uses;

        for (_, var) in f.local_variables.iter() {
            let ty = self.ty(var.ty)?;
            let local = ctx.local(var.name.as_deref().unwrap_or("v"), ty, true);
            ctx.var_locals.push(local);
        }
        for ((_, var), local) in f.local_variables.iter().zip(ctx.var_locals.clone()) {
            let init = match var.init {
                Some(h) => Some(self.val(&mut ctx, h)?.0),
                None => None,
            };
            ctx.emit(Stmt::Var { local, init });
        }
        self.stmts(&mut ctx, &f.body)?;
        let body = ctx.out.pop().expect("body");
        Ok(Lowered {
            name: f.name.clone().unwrap_or_default(),
            params,
            ret_ty,
            locals: ctx.locals,
            body,
            builtins,
        })
    }

    fn builtin(&self, b: naga::BuiltIn) -> R<BuiltinVar> {
        use naga::BuiltIn as B;
        Ok(match b {
            B::GlobalInvocationId => BuiltinVar::GlobalInvocationId,
            B::LocalInvocationId => BuiltinVar::LocalInvocationId,
            B::LocalInvocationIndex => BuiltinVar::LocalInvocationIndex,
            B::WorkGroupId => BuiltinVar::WorkgroupId,
            B::NumWorkGroups => BuiltinVar::NumWorkgroups,
            B::SubgroupInvocationId => BuiltinVar::SubgroupInvocationId,
            B::SubgroupSize => BuiltinVar::SubgroupSize,
            other => return unsupported(format!("builtin {other:?}")),
        })
    }

}
