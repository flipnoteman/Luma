//! The structure a kernel is generated and cached by: the fused key, and the fused program with its runtime data.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::array::Storage;
use crate::builtin::UnOp;

use crate::jit::codegen::Tile;
use crate::jit::params::Parameterized;
use crate::jit::staging::Staging;
use crate::jit::{
    ElemTy, Node, OpKind, ShiftKind,
};

use super::instr::{Instr, Ref, Span, Tail};

/// Everything the source of a fused kernel depends on, and nothing it does not (buffers and
/// scalar *values* are not part of it).
///
/// The instructions are behind `Arc`s that [`JitState::intern`](crate::jit::JitState::intern) makes
/// the same for equal programs, so that looking a key up compares them by address (equal keys
/// are found, and kernels and judgements cached, once per program) and the hash of the
/// instructions is made once.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct FusedKey {
    /// Hash of `instrs` and `subs` (see [`shape_of`]); first so that unequal keys are told
    /// apart before their instructions are looked at.
    pub(in crate::jit) shape: u64,
    pub(crate) instrs: Arc<Vec<Instr>>,
    pub(crate) input_tys: Vec<ElemTy>,
    pub(crate) scalar_tys: Vec<ElemTy>,
    /// The instructions whose values a store kernel writes, one output buffer each.
    pub(crate) outputs: Vec<u32>,
    /// Programs of expressions read through shifts; sub-program `k` defines `sub{k}(i)`, its
    /// last instruction being the value.
    pub(crate) subs: Arc<Vec<Vec<Instr>>>,
    pub(crate) tail: Tail,
    /// Pairs (input `k`, output `j`): input `k` is not bound separately, it is the buffer of
    /// output `j`, read at element `i` before being overwritten (see `launch::in_place_eligible`
    /// and `launch::run_mapped`).
    pub(crate) in_place: Vec<(u32, u32)>,
    /// Set by `launch::run_mapped` like `in_place`: the region write with `bool` outputs runs
    /// as the kernel of `kirgen::Build::runs`, which builds the words of the runs of consecutive
    /// elements the region is made of (the uniform has their length and the words they span).
    pub(crate) runs: bool,
    /// Per input, how the program reads it through shifts (see [`Span`]): the program is the
    /// segmented variant of the generated kernel, run once per segment (or slab) of arrays
    /// spanning several buffers. Empty when the program runs unsegmented or has no shift.
    pub(crate) spans: Vec<Span>,
    /// Set by `launch::run_store` like `spans` and `in_place`: the source stages the sub-programs
    /// in workgroup memory (see [`Tile`]) instead of calling them per shift.
    pub(crate) tile: Option<Tile>,
    /// Set by `JitState::judgement` (and cleared by `launch::run_store` where staging cannot run):
    /// the source stages sub-programs read through views in workgroup memory (see [`Staging`]).
    pub(crate) staging: Option<Staging>,
    /// The uniform slot (a `u32`, always 0) the double-float library hides its operations behind
    /// (see `builtin::df_library`); set when the program runs arithmetic or casts of a `Df32`
    /// (`reads_guard`), or reduces one.
    pub(crate) guard: Option<u32>,
    /// Set by `JitState::kernel`: the numbers of views, gathers and the scatter are read from the
    /// uniform, and this is what the lowering of the key is (see `params`).
    pub(crate) params: Option<Arc<Parameterized>>,
    /// Set by `launch::run_store` (see `jit::coarsen`): how many elements each invocation of a
    /// plain store kernel computes (1, 2, 4 or 8); 1 for every other kernel.
    pub(crate) coarsen: u8,
    /// Set by `launch::run_store` (see `coarsen::vector_plan`): 4 if the plain store kernel loads and stores 16 bytes per array
    /// (`vec4`) and each of its invocations computes `coarsen` groups of 4 adjacent elements; 1 for every other kernel.
    pub(crate) vec: u8,
}

impl std::hash::Hash for FusedKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
        self.input_tys.hash(state);
        self.scalar_tys.hash(state);
        self.outputs.hash(state);
        self.tail.hash(state);
        self.in_place.hash(state);
        self.runs.hash(state);
        self.spans.hash(state);
        self.tile.hash(state);
        self.staging.hash(state);
        self.guard.hash(state);
        self.params.hash(state);
        self.coarsen.hash(state);
        self.vec.hash(state);
    }
}

/// The hash of the instructions of a program and its sub-programs, as [`FusedKey::shape`] has it.
pub(in crate::jit) fn shape_of(instrs: &[Instr], subs: &[Vec<Instr>]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = crate::gpu::hash::FxHasher::default();
    instrs.hash(&mut hasher);
    subs.hash(&mut hasher);
    hasher.finish()
}

impl FusedKey {
    /// Whether every value the program reads, computes or writes is 4 bytes wide (or a `bool`, a
    /// word in registers): what the kernels of the fused reductions need.
    pub(crate) fn narrow(&self) -> bool {
        self.input_tys.iter().all(|ty| ty.slots() == 1)
            && self.instrs.iter().chain(self.subs.iter().flatten()).all(|instr| instr.op.ty.slots() == 1 && instr.op.out_ty().slots() == 1)
    }

    /// [`FusedKey::narrow`] and no value that is a small integer: the register loops, stencils,
    /// tiles and speculation only handle words that are the elements (a small integer's elements
    /// share words in buffers).
    pub(crate) fn plain_words(&self) -> bool {
        self.narrow()
            && !self.input_tys.iter().any(|ty| ty.is_small())
            && !self.instrs.iter().chain(self.subs.iter().flatten()).any(|instr| instr.op.ty.is_small() || instr.op.out_ty().is_small())
    }

    /// Whether the program is a store with a `bool` output: the workgroup packs the bits it
    /// computes into whole words (see `kirgen::Build::packed`), so the kernel is not tiled or staged.
    pub(crate) fn writes_bits(&self) -> bool {
        matches!(self.tail, Tail::Store)
            && self.outputs.iter().any(|&at| self.instrs.get(at as usize).is_some_and(|instr| instr.op.out_ty() == ElemTy::Bool))
    }

    /// Whether the program is a store with an 8-bit or 16-bit integer output: unless it also
    /// writes bits, each invocation computes the elements of whole words and writes them as words
    /// (see `kirgen::Build::words`), so the kernel is not tiled, staged or coarsened.
    pub(crate) fn writes_small(&self) -> bool {
        matches!(self.tail, Tail::Store)
            && self.outputs.iter().any(|&at| self.instrs.get(at as usize).is_some_and(|instr| instr.op.out_ty().is_small()))
    }

    /// The elements each invocation of the store kernel computes: 4 if it writes an 8-bit
    /// integer, 2 for a 16-bit one, else 1 (a kernel that also writes bits packs by workgroup and
    /// writes its small integers one element at a time).
    /// The elements each invocation of the store kernel's launch computes: `coarsen` groups of `vec` elements, or the packed
    /// elements of a word.
    pub(crate) fn per_invocation(&self) -> u32 {
        u32::from(self.coarsen.max(1)) * u32::from(self.vec.max(1)) * self.pack_factor()
    }

    pub(crate) fn pack_factor(&self) -> u32 {
        if !self.writes_small() || self.writes_bits() {
            return 1;
        }
        let narrow = self.outputs.iter().any(|&at| self.instrs.get(at as usize).is_some_and(|instr| instr.op.out_ty().small_bits() == 8));
        if narrow { 4 } else { 2 }
    }

    /// Whether some instruction reads a sub-program through a view or a gather: the kernel is
    /// then generated from the lowered program of `jit::inline` instead of calling `sub{k}`
    /// functions. Keys whose sub-programs are read through circular shifts only keep the latter
    /// (and the workgroup-memory staging of `codegen::plan_tile`).
    pub(crate) fn inlines(&self) -> bool {
        self.instrs.iter().chain(self.subs.iter().flatten()).any(|instr| {
            matches!(instr.op.kind, OpKind::Shift(ShiftKind::View { .. } | ShiftKind::ParamView { .. } | ShiftKind::Take { .. } | ShiftKind::ParamTake { .. })) && matches!(instr.args[0], Ref::Sub(_))
        }) || self.selects_what_it_may_not_read()
    }

    /// Whether the program selects, by a mask of the coordinates alone, between an input and
    /// another value: where the mask does not take the input it need not be read (a triangle of a
    /// stored matrix), which only the lowered program (see `jit::inline`) can do.
    fn selects_what_it_may_not_read(&self) -> bool {
        if !self.subs.is_empty()
            || !self.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Select))
            || self.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Shift(_)))
        {
            return false;
        }
        let mut coordinates = vec![false; self.instrs.len()];
        for (at, instr) in self.instrs.iter().enumerate() {
            coordinates[at] = match instr.op.kind {
                OpKind::Generate(crate::jit::Gen::Index | crate::jit::Gen::RangePow2 | crate::jit::Gen::RangeConst { .. } | crate::jit::Gen::ParamRange { .. }) => true,
                OpKind::Unary(_) | OpKind::Binary(_) | OpKind::Compare(_) | OpKind::Classify(_) | OpKind::Cast(_) | OpKind::Clamp | OpKind::Select | OpKind::Call { .. } => {
                    instr.args.iter().take(instr.op.kind.arity()).all(|arg| match *arg {
                        Ref::Tmp(t) => coordinates.get(t as usize).copied().unwrap_or(false),
                        Ref::Scalar(_) | Ref::Unused => true,
                        _ => false,
                    })
                }
                _ => false,
            };
        }
        self.instrs.iter().any(|instr| {
            matches!(instr.op.kind, OpKind::Select)
                && matches!(instr.args[0], Ref::Tmp(mask) if coordinates.get(mask as usize).copied().unwrap_or(false))
                && (matches!(instr.args[1], Ref::Input(_)) || matches!(instr.args[2], Ref::Input(_)))
        })
    }

    /// A profile label naming the operations fused into the kernel, for example
    /// `Fused(Mul, Add, Sqrt) f32` or `FusedReduce(Sum: Mul, Add) f32`. Long programs are cut
    /// short. A trailing copy (the reader a reduction keeps of its operand, the store of an
    /// assignment) computes nothing and is not named unless it is the whole program.
    pub(crate) fn label(&self) -> String {
        const SHOWN: usize = 6;
        let copy = |instr: &Instr| matches!(instr.op.kind, OpKind::Unary(UnOp::Id));
        let named = match self.instrs.split_last() {
            Some((last, rest)) if copy(last) && !rest.is_empty() => rest,
            _ => &self.instrs[..],
        };
        let mut names: Vec<String> = named
            .iter()
            .take(SHOWN)
            .map(|instr| match instr.op.kind {
                OpKind::Unary(op) => format!("{op:?}"),
                OpKind::Binary(op) => format!("{op:?}"),
                OpKind::Compare(op) => format!("{op:?}"),
                OpKind::Classify(class) => class.name().to_owned(),
                OpKind::Call { id, .. } => crate::jit::calls::fn_name(id),
                other => format!("{other:?}"),
            })
            .collect();
        if named.len() > SHOWN {
            names.push(format!("+{} more", named.len() - SHOWN));
        }
        let ty = self.instrs.last().map_or("f32", |instr| instr.op.out_ty().wgsl());
        let names = names.join(", ");
        match self.tail {
            Tail::Store if self.outputs.len() > 1 => format!("Fused[{}]({names}) {ty}", self.outputs.len()),
            Tail::Store => format!("Fused({names}) {ty}"),
            Tail::StoreMapped(_) | Tail::ParamStoreMapped { .. } => format!("FusedAssign({names}) {ty}"),
            Tail::Scatter { .. } | Tail::ParamScatter { .. } => format!("FusedPut({names}) {ty}"),
            Tail::ScatterAdd { op, .. } => format!("FusedPut{op:?}({names}) {ty}"),
            Tail::Stack { .. } | Tail::ParamStack { .. } => format!("FusedStack({names}) {ty}"),
            Tail::Matmul { .. } => format!("FusedMatmul({names}) {ty}"),
            Tail::AxisReduce(pass) => {
                let ops: Vec<String> = pass.ops.as_slice().iter().map(|op| format!("{op:?}")).collect();
                format!("FusedAxisReduce({}: {names}) {ty}", ops.join("+"))
            }
            Tail::Radix(_) => format!("FusedRadix({names}) {ty}"),
            Tail::Solve(_) => format!("FusedSolve({names}) {ty}"),
            Tail::Reduce(ops) => {
                let list: Vec<String> = ops.as_slice().iter().map(|op| format!("{op:?}")).collect();
                if ops.roots().is_some() {
                    format!("FusedReduce[{}]({names}) {ty}", list.len())
                } else {
                    format!("FusedReduce({}: {names}) {ty}", list.join("+"))
                }
            }
        }
    }
}

/// A flattened expression ready to run.
#[derive(Clone, Debug)]
pub(in crate::jit) struct Fused {
    pub(in crate::jit) key: FusedKey,
    pub(in crate::jit) inputs: Vec<Arc<Storage>>,
    /// Bit patterns of the scalars, in the order of `key.scalar_tys`.
    pub(in crate::jit) scalars: Vec<u32>,
    /// Nodes computed inside this program (not as outputs of their own); marked fused once run.
    pub(in crate::jit) fused_nodes: Vec<Arc<Node>>,
    /// The node whose value main-program instruction `k` computes (`None` for instructions made
    /// up while flattening). Empty for traced steps.
    pub(in crate::jit) instr_nodes: Vec<Option<Arc<Node>>>,
    /// The node every `key.subs[k]` computes, the expression a view reads lazily. Callers that
    /// keep the program drop them like `fused_nodes`: they hold their operands.
    pub(in crate::jit) sub_roots: Vec<Arc<Node>>,
}

impl Fused {
    pub(in crate::jit) fn mark_fused(&self) {
        for node in &self.fused_nodes {
            node.fused.store(true, Ordering::Relaxed);
        }
    }
}
