//! KIR -> NVVM IR (LLVM 7 dialect text), compiled to PTX by the driver's NVVM library.
//!
//! The emitted module is self-contained apart from `libdevice`, which the compiler links in:
//! math functions are calls to `__nv_*`. Every value is either SSA lanes (scalar or vector) or a
//! byte-addressed temporary (struct / array); places are `i8*` plus byte offsets, which a load or
//! store turns into one typed `getelementptr` of the pointer they came from (see `fb`). Scalar
//! locals that are declared once and never reassigned are SSA values (`ssa_locals`); the others
//! are `alloca [N x i8]` slots, which LLVM promotes to registers. The IR is kept small on purpose:
//! NVVM parses and optimizes it for every kernel the first time it is built, and the instructions
//! nothing uses are removed before it is handed over.
//!
//! Kernel ABI of `luma_main` (the order `launch_kernel` must pass the parameters in):
//! `%LumaGrid* byval align 4` (the grid), `i8*` `luma_indirect` (not `noalias`: a gate folded into a launch rewrites the arguments it is dispatched from) (null for direct
//! dispatches), one parameter per *active* binding in ascending original binding order (see
//! [`CudaArgAbi`]), then one `i32` per entry of [`CudaTranslated::array_lengths`].

mod analysis;
mod conv;
mod expr;
mod fb;
mod kernel;
mod ops;
mod place;
mod stmt;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use luma_core::kir::*;

use fb::{Op, Val};

use self::analysis::Res;

/// How one active binding is passed to `luma_main`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaArgAbi {
    /// A device pointer to the storage buffer.
    DevicePtr,
    /// The uniform bytes passed by value as a kernel parameter of `size` bytes.
    InlineUniform {
        /// Bytes of the parameter.
        size: usize,
    },
    /// A device pointer to the uniform bytes (too large to pass by value).
    UniformPtr,
    /// The 64-bit handle of a texture object (`CUtexObject`).
    Texture,
    /// No parameter: a sampler binding's state is that of the texture object it is bound from.
    Unbound,
}

/// A kernel translated to NVVM IR, with how its bindings are passed.
#[derive(Clone, Debug)]
pub struct CudaTranslated {
    /// NVVM IR text.
    pub source: String,
    /// One entry per active binding, in ascending original binding order.
    pub param_abis: Vec<CudaArgAbi>,
    /// Bindings whose element count is appended, after the binding arguments, as
    /// `i32 %_luma_len{binding}` parameters (ascending). The count is the bound byte range
    /// divided by the binding's element stride.
    pub array_lengths: Vec<u32>,
    /// Whether some loop increment of `source` is marked `add nuw` (see `mark_counted_increments`).
    pub counted: bool,
}

const PARAM_BYTES: usize = 4096;
/// Largest uniform passed by value, whatever else is left of the parameter area.
const MAX_INLINE_UNIFORM: usize = 3584;

const TRIPLE: &str = "target triple = \"nvptx64-nvidia-cuda\"\n";
// `p3:32`: shared-memory pointers are 32-bit, as NVRTC emits them, so shared addressing is 32-bit
// arithmetic with constant offsets folded into the access (no `mul.wide`/`add.s64` per access).
const DATALAYOUT: &str = "target datalayout = \"e-p:64:64:64-p3:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64\"\n";
const TBAA: &str = "!0 = !{!\"luma tbaa\"}
!1 = !{!\"omnipotent char\", !0, i64 0}
!2 = !{!\"int\", !1, i64 0}
!3 = !{!\"float\", !1, i64 0}
!4 = !{!\"double\", !1, i64 0}
!5 = !{!\"short\", !1, i64 0}
!6 = !{!\"bool\", !1, i64 0}
!7 = !{!2, !2, i64 0}
!8 = !{!3, !3, i64 0}
!9 = !{!4, !4, i64 0}
!10 = !{!5, !5, i64 0}
!11 = !{!6, !6, i64 0}
";

/// Everything an expression needs to name: the function's locals and parameters and the
/// context values (grid, bindings, shared, privates, lengths) it was handed.
struct FnCx<'b> {
    local_decls: &'b [(String, KirType, bool)],
    param_decls: &'b [(String, KirType)],
    /// `i8*` of each local's stack slot (empty for the locals that are SSA values).
    local_ptrs: Vec<Op>,
    /// Locals that live in SSA values, not stack slots (see [`ssa_locals`]).
    ssa: Vec<bool>,
    ssa_vals: RefCell<Vec<Option<Val>>>,
    param_vals: Vec<Val>,
    grid: Option<Op>,
    binds: BTreeMap<u32, Op>,
    shared: BTreeMap<u32, Op>,
    privs: BTreeMap<u32, Op>,
    lens: BTreeMap<u32, Op>,
    /// Hidden return pointer and type of a function returning a vector or aggregate.
    ret: Option<(Op, KirType)>,
}

impl<'b> FnCx<'b> {
    fn new(local_decls: &'b [(String, KirType, bool)], param_decls: &'b [(String, KirType)]) -> FnCx<'b> {
        FnCx {
            local_decls,
            param_decls,
            local_ptrs: Vec::new(),
            ssa: vec![false; local_decls.len()],
            ssa_vals: RefCell::new(vec![None; local_decls.len()]),
            param_vals: Vec::new(),
            grid: None,
            binds: BTreeMap::new(),
            shared: BTreeMap::new(),
            privs: BTreeMap::new(),
            lens: BTreeMap::new(),
            ret: None,
        }
    }
}

/// A leaf of an aggregate as [`Em::leaves`] visits it.
#[derive(Clone, Copy)]
enum Leaf {
    Scalar(ScalarTy),
    Vec(ScalarTy, u32),
}

/// Aggregates up to this size are copied and zeroed leaf by leaf, larger ones with
/// `llvm.memcpy`/`llvm.memset`.
const LEAF_COPY_BYTES: u32 = 1024;

/// One step of a place computation, the index already evaluated (an `i32`).
enum Step {
    Field(u32),
    Index(Op),
}

struct Jump {
    brk: String,
    cont: Option<String>,
}

struct Em<'a> {
    m: &'a KernelModule,
    active: Vec<bool>,
    abi: Vec<Option<CudaArgAbi>>,
    res: Vec<Res>,
    init_shared: bool,
    /// Whether indices into workgroup arrays are clamped to the array.
    clamp_shared: bool,
    decls: BTreeSet<String>,
    helpers: BTreeMap<String, String>,
    jumps: Vec<Jump>,
    /// The subgroup operations every lane of the warp reaches (see [`conv`]).
    conv: conv::Convergence,
    /// Loop increments (`i += c` of a counter the loop tests against a bound) that cannot wrap: emitted `add nuw`.
    nuw: BTreeSet<usize>,
    /// Whether counted loop increments may be marked at all (see [`emit_counted`]).
    use_nuw: bool,
}

/// NVVM IR of the epilogue hook `module` (see `luma_core::HookId` for its shape): `define float @luma_epi(acc, row, col, n,
/// scalars..., i64 p0.., )` with no kernel, whose PTX is a `.func` the product's store stage inlines. The helper functions the
/// hook calls are `alwaysinline`, and what libdevice adds is its own; nothing of it is emitted as a separate function.
pub fn emit_hook(module: &KernelModule) -> Result<String, String> {
    let n = module.bindings.len();
    Em {
        m: module,
        active: vec![true; n],
        abi: vec![None; n],
        res: Vec::new(),
        init_shared: false,
        clamp_shared: false,
        decls: BTreeSet::new(),
        helpers: BTreeMap::new(),
        jumps: Vec::new(),
        conv: conv::analyse(module),
        nuw: BTreeSet::new(),
        use_nuw: true,
    }
    .run_hook()
}

/// Translates `module` to NVVM IR. `used` is the reachability mask of bindings
/// (`None` keeps all); inactive bindings get no kernel parameter. Workgroup memory is zeroed
/// (see [`emit_with_workgroup_init`]).
pub fn emit(module: &KernelModule, used: Option<&[bool]>) -> CudaTranslated {
    emit_with_workgroup_init(module, used, true)
}

/// Like [`emit`]; with `initialize == false` no workgroup-memory zeroing loop or barrier is
/// emitted (for trusted generated kernels that write before they read). With `true` every
/// shared variable is cleared byte-wise over its whole size (so half, bool, atomic and
/// aggregate representations, tail padding included, start at zero) and a barrier follows.
/// The kernel ABI is identical either way.
pub fn emit_with_workgroup_init(module: &KernelModule, used: Option<&[bool]>, initialize: bool) -> CudaTranslated {
    emit_with_options(module, used, initialize, initialize)
}

/// Like [`emit_with_workgroup_init`]; `clamp_shared` also clamps every index into a workgroup
/// array to it, WGSL's behaviour for an index out of range. Kernels that went through
/// `kir::opt::with_bounds_checks` need not, and trusted ones do not want to.
pub fn emit_with_options(module: &KernelModule, used: Option<&[bool]>, initialize: bool, clamp_shared: bool) -> CudaTranslated {
    emit_counted(module, used, initialize, clamp_shared, true)
}

/// The source of the plain build of `counted_source` (what [`emit_counted`] with `nuw` false makes of the same kernel): the counted loop
/// increments are the only `add nuw i32` the emitter writes, so the plain build needs no second pass over the kernel.
pub fn without_nuw(counted_source: &str) -> String {
    counted_source.replace("= add nuw i32 ", "= add i32 ")
}

/// Like [`emit_with_options`]; `nuw` false leaves the counted loop increments unmarked (the kernel the optimizer makes of it can be
/// faster than the unrolled one, see `CudaShared::build_best`).
pub fn emit_counted(module: &KernelModule, used: Option<&[bool]>, initialize: bool, clamp_shared: bool, nuw: bool) -> CudaTranslated {
    let n = module.bindings.len();
    let active: Vec<bool> = (0..n).map(|i| used.is_none_or(|u| u.get(i).copied().unwrap_or(false))).collect();
    Em {
        m: module,
        active,
        abi: vec![None; n],
        res: Vec::new(),
        init_shared: initialize,
        clamp_shared,
        decls: BTreeSet::new(),
        helpers: BTreeMap::new(),
        jumps: Vec::new(),
        conv: conv::analyse(module),
        nuw: BTreeSet::new(),
        use_nuw: nuw,
    }
    .run()
}
