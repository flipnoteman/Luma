//! Cranelift SIMD codegen for `luma-cpu`.
//!
//! Every barrier-free segment of the plan runs in 4-lane packets: each KIR scalar leaf is one
//! 128-bit vector (`F32X4` / `I32X4`, or a pair of `F64X2` for `f64`). `bool` lives as `-1`/`0`
//! lane masks. Divergence is handled with per-scope execution masks.

#![allow(deprecated)]

mod arith;
mod cast;
mod elem;
mod expr;
mod isa;
mod layout;
mod locals;
mod lvalue;
mod mem;
mod packet;
mod stmt;
mod subgroup;
#[cfg(test)]
mod tests;
mod vector;

pub use self::isa::host_isa_key;

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use cranelift_codegen::Context;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64};
use cranelift_codegen::ir::types::{self, F32X4, F64X2, I32X4};
use cranelift_codegen::ir::{
    AbiParam, ValueDef, AtomicRmwOp, Block, BlockArg, ConstantData, Endianness, Function, InstBuilder,
    MemFlagsData, SigRef, Signature, Type, UserFuncName, Value,
};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use luma_core::kir::{
    AccessStep, AtomicTarget, BuiltinVar, CastKind, Expr, IrAtomicOp, IrBinOp, IrSubgroupOp,
    IrTernaryOp, IrUnOp, KernelModule, KirType, LValue, LocalId, ScalarTy, Stmt, StructDecl,
    SwitchCase, walk_stmts,
};
use luma_core::{BackendError, BindingKind, NativeKernel};

use crate::abi::{CpuMathTable, CpuPlan, PhaseStmt, WorkgroupCtx};
use crate::exec::{CostHint, ExecBlob};

use self::isa::{ISA_FAST, ISA_SPEED};
use self::layout::let_only_locals;

/// The sources of this module, which `backend::code_revision` hashes: a change to any of them must not reuse a cached blob.
pub(crate) const SOURCES: [&str; 14] = [
    include_str!("mod.rs"),
    include_str!("arith.rs"),
    include_str!("cast.rs"),
    include_str!("elem.rs"),
    include_str!("expr.rs"),
    include_str!("isa.rs"),
    include_str!("layout.rs"),
    include_str!("locals.rs"),
    include_str!("lvalue.rs"),
    include_str!("mem.rs"),
    include_str!("packet.rs"),
    include_str!("stmt.rs"),
    include_str!("subgroup.rs"),
    include_str!("vector.rs"),
];

/// A compiled workgroup function plus the plan it was lowered against.
#[derive(Debug)]
pub struct CompiledCpuKernel {
    pub exec: Arc<ExecBlob>,
    pub plan: CpuPlan,
    /// Learned run time, steering how many threads a launch uses.
    pub cost: CostHint,
}

impl NativeKernel for CompiledCpuKernel {}

/// Kernels with more IR instructions than this skip Cranelift's optimiser, unless they have run-time
/// contiguity checks (see [`CONTIG_COMPILE_INSTS`]) or deeply nested loops (see [`NESTED_LOOP_DEPTH`]). The optimiser is not always a gain: it makes
/// compute-bound kernels of up to 3300 instructions faster (the all-pairs force of the `nbody`
/// benchmark 1.6x), but the code it makes for larger ones was slower than the unoptimised one in
/// every case measured (`cfd` MUSCL steps of 4000 instructions 1.3-1.5x, `fractal/mandelbrot_unrolled`
/// of 7400 1.6x, the FFT passes of `conv1d_fft` of 13000 to 16000 1.2-1.6x, the Euler steps).
const FAST_COMPILE_INSTS: usize = 3_500;

/// The limit for a kernel with run-time contiguity checks (see `Lower::load_elem`): its taps share
/// one condition that the optimiser merges, which makes `ml/conv/stencil5x5` (25 `shift_clamp`
/// loads, 5200 instructions) 2.5x faster than the unoptimised code.
const CONTIG_COMPILE_INSTS: usize = 16_000;

/// Loops nested this deep (the lane packets of a launch count as one level) make a kernel one whose
/// run time dominates its compile time and whose hot loop the optimiser improves, whatever its size:
/// the tiled `conv1d` (`ml/conv/conv1d` k1023 s1 of 13500 instructions, 7.6 to 6.4 ms, k7 s2 of 8600
/// 0.176 to 0.120 ms, `compute/fft/conv1d_direct` 15 % faster) loops over chunks, taps and
/// outputs. The kernels that lost to the optimiser had one level (`fractal/mandelbrot_unrolled`, the
/// larger `conv1d_fft` passes) or two (the other `conv1d_fft` passes, the MUSCL time-blocked stencil).
const NESTED_LOOP_DEPTH: usize = 3;

/// Largest kernel with [`NESTED_LOOP_DEPTH`] loops that is optimised (compiling takes about 3 ms per
/// thousand instructions optimised).
const NESTED_COMPILE_INSTS: usize = 40_000;

/// The deepest loop nest of `func` (0 without loops).
fn max_loop_depth(func: &cranelift_codegen::ir::Function) -> usize {
    use cranelift_codegen::dominator_tree::DominatorTree;
    use cranelift_codegen::flowgraph::ControlFlowGraph;
    use cranelift_codegen::loop_analysis::LoopAnalysis;
    let cfg = ControlFlowGraph::with_function(func);
    let domtree = DominatorTree::with_function(func, &cfg);
    let mut loops = LoopAnalysis::new();
    loops.compute(func, &cfg, &domtree);
    func.layout.blocks().map(|block| loops.loop_level(block).level()).max().unwrap_or(0)
}

/// Revision of the generated code, part of the disk-cache key: bump it whenever the code this
/// module generates for the same kernel changes, so cached blobs from older builds are not reused.
pub(crate) const REVISION: u32 = 6;

// ---------------------------------------------------------------------------------------------
// Memory flags
// ---------------------------------------------------------------------------------------------

fn mf() -> MemFlagsData {
    MemFlagsData::new().with_notrap()
}

fn mf_ro() -> MemFlagsData {
    MemFlagsData::new()
        .with_notrap()
        .with_readonly()
        .with_can_move()
}

fn mf_bc() -> MemFlagsData {
    MemFlagsData::new().with_endianness(Endianness::Little)
}
// ---------------------------------------------------------------------------------------------
// Value model
// ---------------------------------------------------------------------------------------------

/// What is known about the lanes of a leaf: unknown, all equal, or `base + [0, 1, 2, 3]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Gen,
    Uni,
    Lin,
}

/// One scalar component of a KIR value across the 4 lanes of a packet.
#[derive(Clone, Copy)]
struct Leaf {
    s: ScalarTy,
    a: Value,
    /// High pair (lanes 2, 3) of an `f64` leaf.
    b: Option<Value>,
    k: Kind,
}

#[derive(Clone)]
struct Val {
    ty: KirType,
    leaves: Vec<Leaf>,
}

type VarPair = (Variable, Option<Variable>);

struct LocalVars {
    ty: KirType,
    scs: Vec<ScalarTy>,
    vars: Vec<VarPair>,
    kinds: Vec<Kind>,
    /// A local that one `Let` defines and nothing else writes, and that no later segment reads:
    /// it is an SSA value (`direct`), not a `Variable`. Every `Variable` costs the frontend a map
    /// over all blocks, which for thousands of locals in a kernel of thousands of blocks is tens
    /// of gigabytes.
    let_only: bool,
    direct: Vec<Leaf>,
}

struct Frame {
    locals: Vec<LocalVars>,
    params: Vec<Val>,
    ret: Option<(KirType, Vec<ScalarTy>, Vec<VarPair>)>,
    entry: bool,
}

#[derive(Clone, Copy)]
enum ScopeKind {
    Root,
    CallRoot,
    Plain,
    Switch,
    Loop(Variable),
}

#[derive(Clone, Copy)]
struct Scope {
    var: Variable,
    full: bool,
    kind: ScopeKind,
}

struct PhaseLoop {
    cont: Block,
    exit: Block,
}

enum Step<'e> {
    Field(u32),
    Index(&'e Expr),
}

enum Root {
    Local(LocalId),
    Private(u32),
    Storage(u32),
    Shared(u32),
}

struct Builtins {
    li: Leaf,
    lid: [Leaf; 3],
    gid: [Leaf; 3],
    wid: [Leaf; 3],
    nwg: [Leaf; 3],
    sg_id: Leaf,
    sg_size: Leaf,
}

/// Lowers `module` into position-independent machine code. Returns the kernel and its code bytes.
pub fn compile(
    module: &KernelModule,
    used: Option<&[bool]>,
    initialize_shared: bool,
) -> Result<(CompiledCpuKernel, Vec<u8>), BackendError> {
    let isa = ISA_SPEED.as_ref().map_err(Clone::clone)?;
    let ptr = isa.pointer_type();
    if ptr != types::I64 {
        return Err(BackendError::ShaderCompile(
            "luma-cpu requires a 64-bit host".into(),
        ));
    }
    let plan = crate::fission::plan(module, used, initialize_shared);

    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(ptr));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fbc = FunctionBuilderContext::new();
    let run_time_contig;
    {
        let mut b = FunctionBuilder::new(&mut func, &mut fbc);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let ctx = b.block_params(entry)[0];
        let mut lower = Lower::new(b, module, &plan, ptr, ctx, entry);
        lower.emit_all();
        lower.b.seal_all_blocks();
        lower.b.finalize(isa.frontend_config());
        run_time_contig = lower.run_time_contig;
    }

    // Optimised compilation costs about 2.5x the unoptimised one (35 ms against 10 ms at 10k
    // instructions), and the code it makes is not always faster: see `FAST_COMPILE_INSTS`.
    let limit = if run_time_contig > 0 { CONTIG_COMPILE_INSTS } else { FAST_COMPILE_INSTS };
    let insts = func.dfg.num_insts();
    let optimise = insts <= limit || (insts <= NESTED_COMPILE_INSTS && max_loop_depth(&func) >= NESTED_LOOP_DEPTH);
    let target_isa = if optimise {
        isa
    } else {
        ISA_FAST.as_ref().map_err(Clone::clone)?
    };
    let mut cctx = Context::for_function(func);
    let compiled = cctx
        .compile(&**target_isa, &mut ControlPlane::default())
        .map_err(|e| BackendError::ShaderCompile(format!("{}: {e:?}", module.label)))?;
    if !compiled.buffer.relocs().is_empty() {
        return Err(BackendError::ShaderCompile(format!(
            "{}: generated code needs external relocations (host lacks required CPU features)",
            module.label
        )));
    }
    let bytes = compiled.code_buffer().to_vec();
    let blob = ExecBlob::new(&bytes)?;
    Ok((
        CompiledCpuKernel {
            exec: Arc::new(blob),
            plan,
            cost: CostHint::default(),
        },
        bytes,
    ))
}

struct Lower<'a, 'f> {
    b: FunctionBuilder<'f>,
    module: &'a KernelModule,
    plan: &'a CpuPlan,
    ptr: Type,
    ctx: Value,
    padded: u32,
    packets: u32,
    has_ret_multi: bool,
    pkt: Value,
    pkt_next: Block,
    active_var: Variable,
    broke_var: Variable,
    cont_var: Variable,
    bi: Option<Builtins>,
    frames: Vec<Frame>,
    scopes: Vec<Scope>,
    phase_loops: Vec<PhaseLoop>,
    sigs: HashMap<(u8, bool), SigRef>,
    /// Byte length (i64) of each storage binding pointer produced by `binding_ptr`.
    limits: HashMap<Value, Value>,
    /// Loads of `load_leaf` read a binding nothing writes during the launch (a uniform), so
    /// they may be shared and hoisted.
    ro_loads: bool,
    /// Per value: whether it is computed from the lane ids and uniforms alone (no memory read).
    computed: HashMap<Value, bool>,
    /// How many loads check at run time whether their lanes are consecutive (see `load_elem`).
    run_time_contig: usize,
}

impl<'a, 'f> Lower<'a, 'f> {
    fn new(
        mut b: FunctionBuilder<'f>,
        module: &'a KernelModule,
        plan: &'a CpuPlan,
        ptr: Type,
        ctx: Value,
        entry: Block,
    ) -> Self {
        let padded = plan.invocations.next_multiple_of(4);
        let mut has_ret = false;
        walk_stmts(&module.entry_body, &mut |s| {
            has_ret |= matches!(s, Stmt::Return(_))
        });
        let pkt = b.ins().iconst(types::I32, 0);
        let active_var = b.declare_var(I32X4);
        let broke_var = b.declare_var(types::I32);
        let cont_var = b.declare_var(types::I32);
        let ones = b.ins().iconst(types::I32, -1);
        let ones = b.ins().splat(I32X4, ones);
        b.def_var(active_var, ones);
        b.def_var(broke_var, pkt);
        b.def_var(cont_var, pkt);
        Self {
            b,
            module,
            plan,
            ptr,
            ctx,
            padded,
            packets: plan.invocations.div_ceil(4),
            has_ret_multi: has_ret && plan.phases.len() > 1,
            pkt,
            pkt_next: entry,
            active_var,
            broke_var,
            cont_var,
            bi: None,
            frames: Vec::new(),
            scopes: Vec::new(),
            phase_loops: Vec::new(),
            sigs: HashMap::new(),
            limits: HashMap::new(),
            ro_loads: false,
            computed: HashMap::new(),
            run_time_contig: 0,
        }
    }

    fn structs(&self) -> &'a [StructDecl] {
        &self.module.structs
    }

    fn emit_all(&mut self) {
        let module = self.module;
        let mut let_only = let_only_locals(module.entry_locals.len(), &module.entry_body);
        for (l, only) in let_only.iter_mut().enumerate() {
            *only &= self
                .plan
                .local_scratch_offsets
                .get(l)
                .is_none_or(Option::is_none);
        }
        for &(_, l) in &module.entry_builtins {
            let_only[l.0 as usize] = false;
        }
        let locals = module
            .entry_locals
            .iter()
            .zip(let_only)
            .map(|((_, ty, _), only)| self.make_local(ty, only))
            .collect();
        self.frames.push(Frame {
            locals,
            params: Vec::new(),
            ret: None,
            entry: true,
        });
        self.prologue();
        let plan = self.plan;
        self.phases(&plan.phases);
        self.b.ins().return_(&[]);
    }

}
