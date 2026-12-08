//! The state of the lowering: places, lowered values, the per-function context and the walks over a naga function that find what it calls and reads.

use std::collections::HashMap;

use naga::{Arena, Expression, Function, Handle, Statement};

use crate::kir::ir::*;

#[derive(Clone, Copy)]
pub(super) enum Slot {
    None,
    Grid,
    Binding(u32),
    Shared(u32),
    Private(u32),
}

#[derive(Clone)]
pub(super) enum Root {
    Local(LocalId),
    Private(u32),
    Storage(u32),
    Shared(u32),
    Uniform(u32),
    Grid,
}

/// A pointer: where in memory, and the type it points to.
#[derive(Clone)]
pub(super) struct Place {
    pub(super) root: Root,
    pub(super) root_ty: KirType,
    pub(super) path: Vec<AccessStep>,
    pub(super) ty: KirType,
}

pub(super) enum Low {
    Val(Expr, KirType),
    Place(Place),
    /// Result of an atomic compare-exchange: `(old_value, exchanged)`.
    Pair(LocalId, LocalId),
}

pub(super) enum ArgInfo {
    Value(KirType),
    Builtin(LocalId, KirType),
    /// A struct argument whose members are builtins.
    Members(Vec<LocalId>),
}

/// Marker type index of `LumaGrid`, which has no declaration in the IR.
pub(super) const GRID_STRUCT: u32 = u32::MAX;

pub(super) struct FnCtx<'m> {
    pub(super) arena: &'m Arena<Expression>,
    pub(super) func: Option<&'m Function>,
    pub(super) locals: Vec<(String, KirType, bool)>,
    pub(super) uses: Vec<u32>,
    pub(super) baked: Vec<Option<(LocalId, KirType)>>,
    pub(super) var_locals: Vec<LocalId>,
    pub(super) args: Vec<ArgInfo>,
    pub(super) pairs: HashMap<usize, (LocalId, LocalId)>,
    pub(super) out: Vec<Vec<Stmt>>,
}

/// The operation a stub function named `luma_ir_<op>` of a WGSL module stands for: calls of it
/// lower to the operation, whatever the stub's body says.
pub(super) fn intrinsic_of(name: Option<&str>) -> Option<IrUnOp> {
    if name? == "luma_half_round_f16" {
        // The helper of the half-float library has a body (for the sources that are not lowered); the operation is the same.
        return Some(IrUnOp::RoundF16);
    }
    Some(match name?.strip_prefix("luma_ir_")? {
        "erf" => IrUnOp::Erf,
        "erfc" => IrUnOp::Erfc,
        "lgamma" => IrUnOp::Lgamma,
        "tgamma" => IrUnOp::Tgamma,
        "cbrt" => IrUnOp::Cbrt,
        "log10" => IrUnOp::Log10,
        "log1p" => IrUnOp::Log1p,
        "expm1" => IrUnOp::Expm1,
        _ => return None,
    })
}

impl<'m> FnCtx<'m> {
    pub(super) fn new(arena: &'m Arena<Expression>, func: Option<&'m Function>) -> Self {
        FnCtx {
            arena,
            func,
            locals: Vec::new(),
            uses: vec![0; arena.len()],
            baked: vec![None; arena.len()],
            var_locals: Vec::new(),
            args: Vec::new(),
            pairs: HashMap::new(),
            out: vec![Vec::new()],
        }
    }

    pub(super) fn local(&mut self, name: &str, ty: KirType, mutable: bool) -> LocalId {
        self.locals.push((name.to_owned(), ty, mutable));
        LocalId(self.locals.len() as u32 - 1)
    }

    pub(super) fn emit(&mut self, s: Stmt) {
        self.out.last_mut().expect("block").push(s);
    }
}

pub(super) fn expr_operands(e: &Expression, f: &mut impl FnMut(Handle<Expression>)) {
    match e {
        Expression::Compose { components, .. } => components.iter().for_each(|c| f(*c)),
        Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        Expression::AccessIndex { base, .. } => f(*base),
        Expression::Splat { value, .. } => f(*value),
        Expression::Swizzle { vector, .. } => f(*vector),
        Expression::Load { pointer } => f(*pointer),
        Expression::Unary { expr, .. } | Expression::As { expr, .. } | Expression::Derivative { expr, .. } => f(*expr),
        Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        Expression::Select { condition, accept, reject } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        Expression::Relational { argument, .. } => f(*argument),
        Expression::Math { arg, arg1, arg2, arg3, .. } => {
            f(*arg);
            [arg1, arg2, arg3].into_iter().flatten().for_each(|a| f(*a));
        }
        Expression::ArrayLength(p) => f(*p),
        Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            f(*image);
            f(*coordinate);
            [array_index, sample, level].into_iter().flatten().for_each(|a| f(*a));
        }
        Expression::ImageSample { image, sampler, coordinate, array_index, offset, level, depth_ref, .. } => {
            f(*image);
            f(*sampler);
            f(*coordinate);
            [array_index, offset, depth_ref].into_iter().flatten().for_each(|a| f(*a));
            if let naga::SampleLevel::Exact(l) | naga::SampleLevel::Bias(l) = level {
                f(*l);
            }
        }
        _ => {}
    }
}

pub(super) fn block_operands(block: &naga::Block, f: &mut impl FnMut(Handle<Expression>)) {
    for s in block.iter() {
        match s {
            Statement::Block(b) => block_operands(b, f),
            Statement::If { condition, accept, reject } => {
                f(*condition);
                block_operands(accept, f);
                block_operands(reject, f);
            }
            Statement::Switch { selector, cases } => {
                f(*selector);
                cases.iter().for_each(|c| block_operands(&c.body, f));
            }
            Statement::Loop { body, continuing, break_if } => {
                block_operands(body, f);
                block_operands(continuing, f);
                if let Some(b) = break_if {
                    f(*b);
                }
            }
            Statement::Return { value: Some(v) } => f(*v),
            Statement::Store { pointer, value } => {
                f(*pointer);
                f(*value);
            }
            Statement::Atomic { pointer, fun, value, .. } => {
                f(*pointer);
                f(*value);
                if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                    f(*c);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, .. } => f(*pointer),
            Statement::Call { arguments, .. } => arguments.iter().for_each(|a| f(*a)),
            Statement::SubgroupBallot { predicate: Some(p), .. } => f(*p),
            Statement::SubgroupGather { mode, argument, .. } => {
                f(*argument);
                use naga::GatherMode as G;
                match mode {
                    G::Broadcast(l) | G::Shuffle(l) | G::ShuffleDown(l) | G::ShuffleUp(l) | G::ShuffleXor(l) | G::QuadBroadcast(l) => f(*l),
                    G::BroadcastFirst | G::QuadSwap(_) => {}
                }
            }
            Statement::SubgroupCollectiveOperation { argument, .. } => f(*argument),
            _ => {}
        }
    }
}

pub(super) fn collect_calls(block: &naga::Block, out: &mut Vec<Handle<Function>>) {
    for s in block.iter() {
        match s {
            Statement::Call { function, .. } => out.push(*function),
            Statement::Block(b) => collect_calls(b, out),
            Statement::If { accept, reject, .. } => {
                collect_calls(accept, out);
                collect_calls(reject, out);
            }
            Statement::Switch { cases, .. } => cases.iter().for_each(|c| collect_calls(&c.body, out)),
            Statement::Loop { body, continuing, .. } => {
                collect_calls(body, out);
                collect_calls(continuing, out);
            }
            _ => {}
        }
    }
}

pub(super) struct Lowerer<'m> {
    pub(super) m: &'m naga::Module,
    pub(super) layouter: naga::proc::Layouter,
    pub(super) types: HashMap<Handle<naga::Type>, KirType>,
    pub(super) structs: Vec<StructDecl>,
    pub(super) slots: Vec<Slot>,
    pub(super) bindings: Vec<BindingDecl>,
    pub(super) shared: Vec<SharedDecl>,
    pub(super) privates: Vec<PrivateDecl>,
    pub(super) fn_ids: HashMap<Handle<Function>, FnId>,
}

pub(super) fn is_trivial(e: &Expr) -> bool {
    matches!(
        e,
        Expr::LitBool(_)
            | Expr::LitU32(_)
            | Expr::LitI32(_)
            | Expr::LitF16(_)
            | Expr::LitF32(_)
            | Expr::LitF64(_)
            | Expr::ZeroVal(_)
            | Expr::Local(_)
            | Expr::FnParam(_)
            | Expr::GridSize(_)
    )
}

pub(super) fn bool_like(t: &KirType) -> KirType {
    match t {
        KirType::Vec { lanes, .. } => KirType::vec(ScalarTy::Bool, *lanes),
        _ => KirType::BOOL,
    }
}

pub(super) struct Lowered {
    pub(super) name: String,
    pub(super) params: Vec<(String, KirType)>,
    pub(super) ret_ty: Option<KirType>,
    pub(super) locals: Vec<(String, KirType, bool)>,
    pub(super) body: Vec<Stmt>,
    pub(super) builtins: Vec<(BuiltinVar, LocalId)>,
}

impl Lowered {
    pub(super) fn into_function(self) -> KirFunction {
        KirFunction { name: self.name, params: self.params, ret_ty: self.ret_ty, locals: self.locals, body: self.body }
    }
}
