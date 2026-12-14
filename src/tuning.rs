//! Kernel parameters per GPU family.
//!
//! Workgroup sizes and tile shapes that suit one GPU can cost another a lot (Apple GPUs, for
//! example, lose occupancy sharply above about 8 KiB of workgroup memory per workgroup). A
//! [`Tuning`] is chosen once per context from the adapter the device was opened on; the kernel
//! generator reads it instead of fixed constants. `LUMA_TUNING=apple`, `LUMA_TUNING=nvidia`,
//! `LUMA_TUNING=cpu` or `LUMA_TUNING=generic` in the environment overrides the choice for new
//! contexts.

/// Environment variable forcing a profile.
const TUNING_ENV: &str = "LUMA_TUNING";
/// `LUMA_SUBGROUPS=off` keeps the built-in kernels off subgroup operations.
const SUBGROUPS_ENV: &str = "LUMA_SUBGROUPS";
/// `LUMA_FUSION_MAX_LIVE=n` overrides [`Tuning::max_live`] (clamped to `8..=4096`).
const MAX_LIVE_ENV: &str = "LUMA_FUSION_MAX_LIVE";
/// `LUMA_FUSION_MAX_INLINED=n` overrides [`Tuning::max_inlined`] (clamped to `16..=16384`).
const MAX_INLINED_ENV: &str = "LUMA_FUSION_MAX_INLINED";
/// `LUMA_STAGING=off` keeps sub-programs read through views out of workgroup memory (see `jit::staging`).
const STAGING_ENV: &str = "LUMA_STAGING";
const W5_TRACE_ENV: &str = "LUMA_W5_TRACE";
/// `LUMA_COARSEN=off|auto|<n>` sets [`Tuning::coarsen`] (see `jit::coarsen`).
const COARSEN_ENV: &str = "LUMA_COARSEN";
/// `LUMA_TRIDIAGONAL=thomas|cyclic|auto` picks the line solver of `solve_tridiagonal` (see [`LineSolver`]).
const LINE_SOLVER_ENV: &str = "LUMA_TRIDIAGONAL";
/// `LUMA_SINGLE_PASS_REDUCE=off|on` overrides [`Tuning::single_pass_reduce`] (`on` only takes
/// effect on the CUDA and CPU backends, whose atomics and fences order memory across workgroups).
const SINGLE_PASS_ENV: &str = "LUMA_SINGLE_PASS_REDUCE";
/// `LUMA_MULTI_REDUCE=off|n` overrides [`Tuning::reduce_multi`] (`off` or `1` keeps every reduction
/// in a kernel of its own; clamped to the most accumulators a kernel has).
const MULTI_REDUCE_ENV: &str = "LUMA_MULTI_REDUCE";
/// `LUMA_MULTI_REDUCE_AFTER=n` overrides [`Tuning::reduce_multi_after`].
const MULTI_REDUCE_AFTER_ENV: &str = "LUMA_MULTI_REDUCE_AFTER";
/// `LUMA_TELEMETRY=off|<n>` sets [`Tuning::telemetry_every`]: one execution of a strategy in `n` is timed on the device (`off` or 0
/// switches the sampling off).
const TELEMETRY_ENV: &str = "LUMA_TELEMETRY";
/// `LUMA_TELEMETRY_MIN=<n>` sets [`Tuning::telemetry_min`].
const TELEMETRY_MIN_ENV: &str = "LUMA_TELEMETRY_MIN";
/// `LUMA_EXPLORE=<m>` sets [`Tuning::explore_every`] (0 or `off`: never).
const EXPLORE_ENV: &str = "LUMA_EXPLORE";
/// `LUMA_TUNE=off|use|rw` sets [`Tuning::tune_cache`].
const TUNE_ENV: &str = "LUMA_TUNE";
/// `LUMA_VARIANT_BUDGET=<n>` sets [`Tuning::variant_budget`].
const VARIANT_BUDGET_ENV: &str = "LUMA_VARIANT_BUDGET";
/// `LUMA_LOOKBACK_SCAN=off|on` overrides [`Tuning::lookback_scan`] (`on` only takes effect on the
/// CUDA and CPU backends, for the same reason as `LUMA_SINGLE_PASS_REDUCE`; floating-point sums
/// keep two passes either way, to stay reproducible).
const LOOKBACK_ENV: &str = "LUMA_LOOKBACK_SCAN";
/// `LUMA_NATIVE_SOLVE=off` runs the line solves of a backend that has native ones (the CPU backend)
/// as compiled shaders, like the GPU backends (see [`Tuning::native_solve`]).
const NATIVE_SOLVE_ENV: &str = "LUMA_NATIVE_SOLVE";

/// `LUMA_NATIVE_GEMM=off` runs the matrix products of a backend that has native ones (the CPU
/// backend) as compiled tile kernels, like the GPU backends (see [`Tuning::native_gemm`]).
const NATIVE_GEMM_ENV: &str = "LUMA_NATIVE_GEMM";

/// `LUMA_VECTOR=off|auto|4` sets [`Tuning::vector`] (see `jit::coarsen`).
const VECTOR_ENV: &str = "LUMA_VECTOR";

/// The value of the environment variable `name` (the one read of the numeric and mode settings below).
fn env(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(name)
}

/// `LUMA_ROWNORM=off|auto|on` sets [`Tuning::rownorm`] (see `jit::rownorm`).
const ROWNORM_ENV: &str = "LUMA_ROWNORM";

/// Whether a chain of reductions along the contiguous axis and the elementwise expression that reads their values (softmax,
/// layer norm, ...) runs as one kernel that keeps every row on the chip (see `jit::rownorm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RowNormMode {
    /// Never: the reductions and the consumer are launches of their own.
    Off,
    /// Where the device model says the one kernel is faster than the launches it replaces.
    Auto,
    /// Wherever the chain fits the kernel, whatever the model says.
    Force,
}

/// Whether a plain elementwise kernel over 4-byte arrays loads and stores 16 bytes at a time (see `jit::coarsen::vector_plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum VectorMode {
    /// Never.
    Off,
    /// For the launches of the kernels that can, from the size at which it was measured to win.
    Auto,
    /// For every launch of a kernel that can, whatever the size.
    Force,
}

/// How many output elements one invocation of a fused elementwise kernel computes (see `jit::coarsen`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Coarsen {
    /// One element per invocation, always.
    Off,
    /// The planner picks 1, 2, 4 or 8 per launch from the size of the array and the cost of the program.
    Auto,
    /// This many (1, 2, 4 or 8) wherever the kernel can run it, whatever the size.
    Fixed(u8),
}

impl Coarsen {
    /// Reads `LUMA_COARSEN`: `off`, `auto` or a count (rounded down to 1, 2, 4 or 8); `default` if unset or not understood.
    fn from_env(default: Coarsen) -> Coarsen {
        match std::env::var(COARSEN_ENV).as_deref().map(str::trim) {
            Ok("off") => Coarsen::Off,
            Ok("auto") => Coarsen::Auto,
            Ok(value) => match value.parse::<u8>() {
                Ok(0) => Coarsen::Off,
                Ok(n) => Coarsen::Fixed(match n {
                    1 => 1,
                    2 | 3 => 2,
                    4..=7 => 4,
                    _ => 8,
                }),
                Err(_) => default,
            },
            Err(_) => default,
        }
    }
}

/// [`Tuning::axis_defer_cells`] of the wgpu backend: above the 131072 cells at which leaving the reductions pending lost 9 % and below the
/// 1048576 at which it won 7 % (an RTX 3090, `ml/train`); where in between they cross is not measured.
const AXIS_DEFER_CELLS: usize = 1 << 19;

/// The algorithm of the tridiagonal and block-tridiagonal line solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LineSolver {
    /// Cyclic reduction for few, long lines when a line fits the workgroup memory budget
    /// ([`Tuning::line_bytes`], spilling the rest to global memory), Thomas otherwise.
    Auto,
    /// One invocation per line, always.
    Thomas,
    /// One workgroup per line whenever the device can run it.
    Cyclic,
}

pub(crate) use luma_core::TuningProfile;
#[cfg(feature = "layout-force")]
use crate::layout_force::LayoutForce;
#[cfg(feature = "cut-force")]
use crate::cut_force::CutForce;
use luma_core::{BackendKind, DeviceInfo, DeviceLimits, Features};

/// Kernel parameters of a context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tuning {
    pub(crate) profile: TuningProfile,
    /// Invocations per workgroup of elementwise kernels (fused and fills).
    pub(crate) elementwise_workgroup: u32,
    /// Output elements per invocation of fused elementwise kernels (`jit::coarsen`); `LUMA_COARSEN` overrides. Automatic on the
    /// NVIDIA profile, where it was measured; off elsewhere.
    pub(crate) coarsen: Coarsen,
    /// Whether eligible plain store kernels run `vec4` accesses (see `jit::coarsen::vector_plan`); `LUMA_VECTOR` overrides.
    pub(crate) vector: VectorMode,
    /// Whether reduce-then-broadcast chains along the contiguous axis run as one row-resident kernel (`jit::rownorm`);
    /// `LUMA_ROWNORM` overrides. Automatic on the GPU backends, off on the CPU backend.
    pub(crate) rownorm: RowNormMode,
    /// Tiled 1D convolution: invocations per workgroup, and outputs per invocation at stride 1.
    pub(crate) conv_workgroup: u32,
    pub(crate) conv_per_thread: u32,
    /// Time-blocked stencils: workgroup memory for the two tile buffers, and the output tile of
    /// 2D and 1D arrays.
    pub(crate) stencil_tile_bytes: u32,
    pub(crate) stencil_tile_2d: (u32, u32),
    pub(crate) stencil_tile_1d: u32,
    /// Elements each reduction invocation loads (and combines pairwise) per block.
    pub(crate) reduce_per_thread: u32,
    /// Most workgroups of a reduction pass; they stride over arrays larger than that many blocks.
    pub(crate) reduce_max_groups: u32,
    /// Most accumulators (reductions of one operand each, ops counted) one kernel computes when several
    /// pending reductions of the same length are forced together (see `jit::multireduce`); below 2 they are
    /// never merged. `LUMA_MULTI_REDUCE` overrides.
    pub(crate) reduce_multi: usize,
    /// How many times a group of pending reductions is recorded one by one (with the kernel all reductions of their shape
    /// share) before the kernel that computes the group together is compiled, in the background; the group is recorded in
    /// it once it is ready, and no launch waits for it. Compiling it costs 0.1 to 1 s on CUDA, which a group recorded a few
    /// times (a solver's final forces) never earns back. 0 records every group in its kernel at once, waiting for its compile.
    /// `LUMA_MULTI_REDUCE_AFTER` overrides; the default is 4 on CUDA and 0 elsewhere.
    pub(crate) reduce_multi_after: u32,
    /// Least weight (f32 operations per cell, see `jit::Node::weight`) of the operand of an `f32` axis reduction for it to be left
    /// pending to be recorded with its siblings (see `Array::defer_axis`). Merged, the reductions share the operands' work and the
    /// pass over the data, but the CPU backend returns the values of several roots as an array and combines them in lockstep, which
    /// costs more per cell than light operands save (a table's NaN-aware column statistics ran 1.5-1.7x slower merged, its
    /// 4-operation description and a layer norm gained less than they lost to the deferral); all-pairs forces, whose three
    /// components share a long chain, run 3x faster. Zero on GPU backends: always deferred.
    pub(crate) axis_defer_weight: u32,
    /// Fewest cells of the operand of an `f32` axis reduction for it to be left pending to be recorded with its siblings (see
    /// `Array::defer_axis`); smaller operands are reduced when the call is made. Recording a reduction late moves its kernel behind
    /// the ones recorded after its operands and, because the group has to wait for its last member, behind the work that follows
    /// it: where kernels are short that costs more than sharing the pass saves (`ml/train/sgd_medium` on an RTX 3090, three bias
    /// gradients of 131072 cells or fewer: 0.606 ms recorded at once, 0.662 ms left pending; at 1048576 cells, `sgd_large`, pending
    /// is 1.405 against 1.306 ms). Zero on the CPU backend, which judges by [`Tuning::axis_defer_weight`], and on CUDA and Metal, where it was not measured.
    pub(crate) axis_defer_cells: usize,
    /// Whether a reduction with more than one workgroup finishes in its first launch: the last
    /// workgroup to write its partial result combines them all (see `builtin::reduce_main`),
    /// instead of a second launch doing it. Needs a memory model that orders the partial results
    /// across workgroups, which WGSL does not give (wgpu, Metal): only the CUDA backend sets it.
    pub(crate) single_pass_reduce: bool,
    /// One execution of a strategy in this many is timed on the device (`jit::structured::telemetry`); 0: never.
    /// `LUMA_TELEMETRY` overrides.
    pub(crate) telemetry_every: u32,
    /// Samples of a strategy and shape class before their median counts as a measured cost. `LUMA_TELEMETRY_MIN` overrides.
    pub(crate) telemetry_min: u32,
    /// One execution in this many runs a rival strategy of the same bit class instead of the chosen one until it has
    /// `telemetry_min` samples; 0: never. `LUMA_EXPLORE` overrides.
    pub(crate) explore_every: u32,
    /// Also explore rivals of other bit classes, shadow only (`LUMA_EXPLORE=<m>,cross`).
    pub(crate) explore_cross: bool,
    /// What the context does with the tuning file (`LUMA_TUNE`).
    pub(crate) tune_cache: crate::jit::structured::explore::TuneCache,
    /// How the overrides of the cost model are checked: each is timed against its incumbent in the site's next launches (the default), taken
    /// as the model decided (a persona measures nothing), or not made (nothing can time them). See `jit::verify`.
    pub(crate) override_check: crate::jit::verify::Check,
    /// Most kernels of non-baseline strategies a family may build per context (the wgpu pipeline cache is dropped whole above
    /// its size cap). `LUMA_VARIANT_BUDGET` overrides.
    pub(crate) variant_budget: u32,
    /// Whether reductions combine within subgroups (the device has `Features::SUBGROUP`).
    pub(crate) subgroups: bool,
    /// Whether every subgroup has exactly 32 invocations (the radix sort ranks keys with ballots
    /// then; implies `subgroups`).
    pub(crate) subgroup32: bool,
    /// Bytes of workgroup memory a kernel may declare (the device's limit).
    pub(crate) workgroup_storage: u32,
    /// Most operations of a lazy expression a shift recomputes at the shifted element instead of evaluating it first.
    pub(crate) max_recomputed: usize,
    /// Most values a fused kernel keeps live at once before it is split in two (register pressure).
    pub(crate) max_live: usize,
    /// Most instructions of a kernel that reads sub-programs through views once they are written
    /// out at every index they are read at (see `jit::inline`); a bigger one is cut by evaluating
    /// one of its sub-programs first.
    pub(crate) max_inlined: usize,
    /// Whether sub-programs read through translation views at several offsets may be computed once
    /// per workgroup tile in workgroup memory (see `jit::staging`); `LUMA_STAGING=off` clears it.
    pub(crate) staging: bool,
    /// `LUMA_FORCE=stage:staged` (`Some(true)`): the staged kernel runs wherever one can be built, whatever its estimate says (see [`Tuning::force`]).
    pub(crate) force_stage: Option<bool>,
    /// `LUMA_W5_TRACE=1` (non-zero): the diagnostic lines `jit::w5trace` prints for `tools/w5replay.py`. Nothing else changes.
    pub(crate) w5_trace: u32,
    /// `LUMA_FORCE=gemm-tile:..|gemm-split:..|gemm-route:..`: the plan alternatives of the backend's own matrix-product kernels (see [`GemmForce`]).
    pub(crate) force_gemm: GemmForce,
    /// `LUMA_FORCE=chol:tiled|blocked|auto` and `chol-tile:16|32|64|auto`: the route and the tile edge of the Cholesky of a matrix bigger than one workgroup.
    pub(crate) force_chol: CholForce,
    /// `LUMA_FORCE=lazy:on|off|read:buffer|fuse|epilogue:long`: the alternatives of K1, the placement of an elementwise chain over a
    /// matrix product (see [`ChainForce`]).
    pub(crate) force_chain: ChainForce,
    /// `LUMA_FORCE` classes of the layout decisions (reduce, scan, scatter, convolution, banded routes; see [`LayoutForce`]).
    /// The forced layout alternatives (feature `layout-force`; without it there is no such code on the decision paths).
    #[cfg(feature = "layout-force")]
    pub(crate) force_layout: LayoutForce,
    /// `LUMA_FORCE` classes of the fusion-cut decisions (feature `cut-force`; see [`CutForce`]).
    #[cfg(feature = "cut-force")]
    pub(crate) force_cut: CutForce,
    /// Whether the device's `fma` is a fused multiply-add (one rounding), so that the library's
    /// `Df32` products take the exact error of a product from it instead of splitting the
    /// factors. Measured when the device opens (see `gpu::fma`) or forced with
    /// `ContextOptions::df_fma`; the constants say `false` and the context fills it in.
    pub(crate) df_fma: bool,
    /// Whether `Df32` additions use the cheaper algorithm whose relative error grows with the
    /// cancellation (set by `Reduced::FAST_MATH`, see `builtin::df_library`).
    pub(crate) df_sloppy_add: bool,
    /// Workgroup memory the rows of one line of a cyclic-reduction tridiagonal solve may take; the
    /// rows beyond it live in global memory (see `cyclic`).
    pub(crate) line_bytes: u32,
    /// Most lines, weighted by `block^2` (lines along the contiguous axis) or `4 * block`
    /// (strided lines), the automatic choice still solves by cyclic reduction: with more lines the
    /// one-invocation-per-line Thomas solve fills the device and is faster (see `cyclic::plan`);
    /// 0 never chooses cyclic reduction on its own.
    pub(crate) line_cyclic_work: u32,
    /// The smallest stride (cells between neighbouring cells of a line) from which the Thomas
    /// solve of lines of blocks of 1 to 5 takes the wider workgroups and the tiled scratch of
    /// `builtin::thomas_plan`: neighbouring lines are then neighbouring cells and a warp's
    /// accesses coalesce. 0 keeps the narrow workgroups and the per-cell scratch.
    pub(crate) line_strided_from: u32,
    /// Which tridiagonal solver runs; `LUMA_TRIDIAGONAL` overrides.
    pub(crate) line_solver: LineSolver,
    /// Whether the backend runs the Thomas line solves as native code (`Backend::native_line_solve`,
    /// `LUMA_NATIVE_SOLVE=off` clears it): the planner then never takes cyclic reduction on its own and
    /// solves blocks of any size by the block Thomas algorithm (see `builtin::thomas_plan`).
    pub(crate) native_solve: bool,
    /// The cores a native matrix product spreads over (`Backend::native_matmul`; 0 if the backend has
    /// none or `LUMA_NATIVE_GEMM=off`): the products are then planned as output tiles for that many
    /// cores and their operands evaluated first (see `matmul::native_plan`).
    pub(crate) native_gemm: u32,
    /// Whether a scan of long contiguous lines is one kernel that reads its input once, with a
    /// decoupled look-back (each workgroup takes a chunk from an atomic counter, publishes the
    /// chunk's aggregate and waits for the prefix of the chunks before it, see
    /// `scan::Pass::ChunkLookback`), instead of chunk totals, a scan of the totals and a seeded
    /// second pass. Only for scans whose result does not depend on how the look-back groups the
    /// chunks before one (integers, `min`, `max`): the floating-point sums keep the two passes,
    /// so that scans are reproducible. Needs forward progress and memory ordering across
    /// workgroups, which WGSL does not give (wgpu, Metal): only the CUDA backend sets it.
    /// `LUMA_LOOKBACK_SCAN` overrides.
    pub(crate) lookback_scan: bool,
    /// Whether a workgroup that has taken a ticket from a counter keeps running, whatever the workgroups that have not started do, and the
    /// atomic words of a buffer are coherent: what a kernel that hands data between workgroups in self-flagging words needs (the tiled Cholesky).
    /// It needs no fence, so it does not ask for the ordering `lookback_scan` does. Set on CUDA and on wgpu hardware devices.
    pub(crate) ticket_wait: bool,
    /// The measured error of the estimates of the two Cholesky routes on this backend (COST-MODEL §3.3, `m_class`): the tiled kernel replaces the
    /// blocked route only when its estimate is below the blocked route's by this many thousandths. `u32::MAX` until measured: never.
    pub(crate) chol_margin_permille: u32,
    /// The measured error of the model's estimates of staged against direct kernels on this backend (COST-MODEL §3.3, `m_K3stage`, revision 4,
    /// pooled over both GPUs): the model overrides the staging rule only where it estimates the other kernel this many thousandths below.
    /// A backend nobody measured keeps the margin of revision 3 (420).
    pub(crate) stage_margin_permille: u32,
    /// The same for the elements an invocation computes (`m_K3coarsen`; it also covers the vector alternatives, whose own class has the smaller m).
    pub(crate) coarsen_margin_permille: u32,
    /// Rows per diagonal at which the fused sum of shifts of a product with a banded matrix costs what the GEMM of the dense matrix does: the
    /// sum is chosen for `width * banded_shift_cost < rows` (see `dense::route`). 60 where the GEMM is fast (the CPU backend, CUDA); 30 on
    /// the wgpu hardware devices, whose shader GEMM is slower on the skinny products of a banded matrix.
    pub(crate) banded_shift_cost: usize,
    /// Multiprocessors (compute units) of the device, 82 (the RTX 3090 the occupancy-derived plan
    /// constants were measured on) when the backend cannot tell. See [`Tuning::scaled`].
    pub(crate) compute_units: u32,
    /// Threads a compute unit keeps resident (`DeviceInfo::threads_per_unit`), 1536 (Ampere) when the backend cannot tell: what a wave
    /// of a launch is made of (`coarsen`, `scan::target_threads`).
    pub(crate) resident_threads_per_unit: u32,
}

/// The alternatives `LUMA_FORCE` names for the Cholesky of matrices bigger than one workgroup: `None` is the planner's own choice.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) struct CholForce {
    /// `Some(true)`: the one-launch tiled kernel (where the device orders memory across workgroups), `Some(false)`: the blocked route.
    pub(crate) tiled: Option<bool>,
    /// The tile edge of the tiled kernel (16, 32 or 64); one that does not fit workgroup memory is not forced.
    pub(crate) tile: Option<u32>,
}

impl CholForce {
    pub(crate) const NONE: CholForce = CholForce { tiled: None, tile: None };
}

/// The alternatives of K1, the placement of an elementwise chain over a matrix product (`LUMA_FORCE=lazy:..|read:..|epilogue:..`); `None` and
/// `false` are the planner's own choice.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) struct ChainForce {
    /// `lazy:on` (`Some(true)`): every product is lazy, so that a chain after it can run in its kernel; `lazy:off`: every product launches at the call.
    pub(crate) lazy: Option<bool>,
    /// `read:buffer` (`Some(true)`): a consumer reads the buffer the chain's product applied the chain into; `read:fuse`: the product runs plain and the
    /// consumer's kernel computes the chain. Wherever the other route exists.
    pub(crate) read_buffer: Option<bool>,
    /// `epilogue:long`: the shader kernels apply a chain of any length the program format holds.
    pub(crate) long_epilogue: bool,
}

impl ChainForce {
    pub(crate) const NONE: ChainForce = ChainForce { lazy: None, read_buffer: None, long_epilogue: false };

    /// The most instructions of an epilogue the shader kernels take: `default`, or every one the program format holds under `epilogue:long`.
    pub(crate) fn epilogue_cap(self, default: usize) -> usize {
        if self.long_epilogue { crate::jit::structured::epilogue::MAX_EPILOGUE_INSTRS } else { default }
    }
}

/// The kernel family of a product on the backend's own tiles (`LUMA_FORCE=gemm-route:..`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum GemmRoute {
    /// Operands whose leading dimensions are multiples of 4, read by 16-byte lanes.
    Aligned,
    /// Any shape, 4-byte lanes.
    Ragged,
    /// 16-byte lanes over copies of the operands that are not aligned.
    Padded,
}

/// The plan alternatives `LUMA_FORCE` names for the backend's own matrix products: `None` is the plan's own choice. A tile that is not
/// in the backend's menu for the product's unit, a split that does not fit the buffer cap and a route that does not fit the product are
/// not forced on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) struct GemmForce {
    /// Output tile `(rows, cols)`.
    pub(crate) tile: Option<(u32, u32)>,
    /// Slices of K (1: none).
    pub(crate) split: Option<u32>,
    pub(crate) route: Option<GemmRoute>,
}

impl GemmForce {
    pub(crate) const NONE: GemmForce = GemmForce { tile: None, split: None, route: None };
}

/// Threads a multiprocessor keeps resident on the RTX 3090 and 3080 Laptop, which the occupancy-derived constants were measured on.
const REFERENCE_RESIDENT_THREADS: u32 = 1536;

/// Multiprocessors of the RTX 3090, on which the plan constants that depend on how many workgroups
/// fill the device (`matmul::SPLIT_GROUPS`, `builtin::thomas_plan`)
/// were measured.
pub(crate) const REFERENCE_COMPUTE_UNITS: u32 = 82;

/// `Tuning.force_layout.<field>` where the feature `layout-force` is on, and `None` (nothing forced, no code) where it is off.
#[cfg(feature = "layout-force")]
macro_rules! forced {
    ($tuning:expr, $field:ident, $ty:ty) => {
        $tuning.force_layout.$field
    };
}
#[cfg(not(feature = "layout-force"))]
macro_rules! forced {
    ($tuning:expr, $field:ident, $ty:ty) => {
        {
            let _ = || $tuning;
            None::<$ty>
        }
    };
}
pub(crate) use forced;

/// `Tuning.force_cut.<field>` where the feature `cut-force` is on, and `None` (nothing forced, no code) where it is off.
#[cfg(feature = "cut-force")]
macro_rules! cut_forced {
    ($tuning:expr, $field:ident, $ty:ty) => {
        $tuning.force_cut.$field
    };
}
#[cfg(not(feature = "cut-force"))]
macro_rules! cut_forced {
    ($tuning:expr, $field:ident, $ty:ty) => {
        {
            let _ = || $tuning;
            None::<$ty>
        }
    };
}
pub(crate) use cut_forced;

fn unknown(class: &str, alternative: &str) -> String {
    #[cfg(feature = "layout-force")]
    let layout = format!(", {}", crate::layout_force::CLASSES);
    #[cfg(not(feature = "layout-force"))]
    let layout = String::new();
    #[cfg(feature = "cut-force")]
    let layout = format!("{layout}, {}", crate::cut_force::CLASSES);
    format!("LUMA_FORCE: unknown alternative `{class}:{alternative}` (stage:staged|direct, lazy:auto|on|off, read:auto|buffer|fuse, epilogue:auto|long, chol:auto|tiled|blocked, chol-tile:auto|16|32|64, coarsen:off|auto|1|2|4|8, vector:off|auto|4, gemm-tile:auto|<rows>x<cols>, gemm-split:auto|<slices>, gemm-route:auto|aligned|ragged|padded, reduce-groups:<n>, reduce-per-thread:<n>, axis-defer:<cells>{layout})")
}

impl Tuning {
    /// Applies the forced alternatives of `LUMA_FORCE` (`class:alternative[,class:alternative...]`) to these parameters, to measure each
    /// alternative of a decision with the same binary. The classes:
    /// - `stage:staged` | `stage:direct`: the staged workgroup-memory kernel of a stencil-like program runs wherever one can be built,
    ///   or never (`LUMA_STAGING=off`);
    /// - `coarsen:off` | `coarsen:auto` | `coarsen:<n>`: the elements per invocation (`LUMA_COARSEN`);
    /// - `vector:off` | `vector:auto` | `vector:4`: the `vec4` kernels (`LUMA_VECTOR`);
    /// - `lazy:on` | `lazy:off`: every matrix product is lazy (a chain after it can run in its kernel) or launches at the call;
    /// - `read:buffer` | `read:fuse`: a consumer of a chain over a product reads the buffer the product applied it into, or the product
    ///   runs plain and the consumer's kernel computes the chain;
    /// - `epilogue:long`: the shader kernels apply a chain of any length the program format holds (not the six of the incumbent);
    /// - `gemm-tile:<rows>x<cols>`, `gemm-split:<slices>` and `gemm-route:aligned|ragged|padded`: the tile, the number of K slices (1: none)
    ///   and the kernel family (aligned, ragged 4-byte lanes, padded copies) of the backend's own matrix products (`auto` for each: the plan).
    ///
    /// An alternative that does not fit a launch is not forced on it (the default selection runs).
    pub(crate) fn force(&mut self, text: &str) -> Result<(), String> {
                for item in text.split(',').map(str::trim).filter(|item| !item.is_empty()) {
            let (class, alternative) = item.split_once(':').ok_or_else(|| format!("LUMA_FORCE: `{item}` is not `class:alternative`"))?;
            match (class.trim(), alternative.trim()) {
                ("stage", "staged") => {
                    self.staging = true;
                    self.force_stage = Some(true);
                }
                ("stage", "direct") => {
                    self.staging = false;
                    self.force_stage = Some(false);
                }
                ("coarsen", "off" | "0") => self.coarsen = Coarsen::Off,
                ("coarsen", "auto") => self.coarsen = Coarsen::Auto,
                ("coarsen", n) if n.parse::<u8>().is_ok_and(|n| matches!(n, 1 | 2 | 4 | 8)) => self.coarsen = Coarsen::Fixed(n.parse().unwrap_or(1)),
                ("vector", "off") => self.vector = VectorMode::Off,
                ("vector", "auto") => self.vector = VectorMode::Auto,
                ("vector", "4") => self.vector = VectorMode::Force,
                ("gemm-tile", "auto") => self.force_gemm.tile = None,
                ("gemm-tile", text) => {
                    let tile = text.split_once('x').and_then(|(rows, cols)| Some((rows.parse::<u32>().ok()?, cols.parse::<u32>().ok()?)));
                    self.force_gemm.tile = Some(tile.filter(|&(rows, cols)| rows > 0 && cols > 0).ok_or_else(|| format!("LUMA_FORCE: `gemm-tile:{text}` is not `auto` or `<rows>x<cols>`"))?);
                }
                ("gemm-split", "auto") => self.force_gemm.split = None,
                ("gemm-split", text) => {
                    self.force_gemm.split = Some(text.parse::<u32>().ok().filter(|&slices| slices > 0).ok_or_else(|| format!("LUMA_FORCE: `gemm-split:{text}` is not `auto` or a number of K slices (1: unsplit)"))?);
                }
                ("gemm-route", "auto") => self.force_gemm.route = None,
                ("gemm-route", "aligned") => self.force_gemm.route = Some(GemmRoute::Aligned),
                ("gemm-route", "ragged") => self.force_gemm.route = Some(GemmRoute::Ragged),
                ("gemm-route", "padded") => self.force_gemm.route = Some(GemmRoute::Padded),
                ("chol", "auto") => self.force_chol.tiled = None,
                ("chol", "tiled") => self.force_chol.tiled = Some(true),
                ("chol", "blocked") => self.force_chol.tiled = Some(false),
                ("chol-tile", "auto") => self.force_chol.tile = None,
                ("chol-tile", text) => {
                    self.force_chol.tile = Some(text.parse::<u32>().ok().filter(|t| [16, 32, 64].contains(t)).ok_or_else(|| format!("LUMA_FORCE: `chol-tile:{text}` is not `auto`, 16, 32 or 64"))?);
                }
                ("lazy", "auto") => self.force_chain.lazy = None,
                ("lazy", "on") => self.force_chain.lazy = Some(true),
                ("lazy", "off") => self.force_chain.lazy = Some(false),
                ("read", "auto") => self.force_chain.read_buffer = None,
                ("read", "buffer") => self.force_chain.read_buffer = Some(true),
                ("read", "fuse") => self.force_chain.read_buffer = Some(false),
                ("epilogue", "auto") => self.force_chain.long_epilogue = false,
                ("epilogue", "long") => self.force_chain.long_epilogue = true,
                ("reduce-groups", n) if n.parse::<u32>().is_ok_and(|n| n > 0) => self.reduce_max_groups = n.parse().unwrap_or(1),
                ("reduce-per-thread", n) if n.parse::<u32>().is_ok_and(|n| n > 0) => self.reduce_per_thread = n.parse().unwrap_or(1),
                ("axis-defer", n) if n.parse::<usize>().is_ok() => {
                    self.axis_defer_cells = n.parse().unwrap_or(0);
                    self.axis_defer_weight = 0;
                }
                #[cfg(feature = "cut-force")]
                ("max-recomputed", nodes) if nodes.parse::<usize>().is_ok() => self.max_recomputed = nodes.parse().unwrap_or(0),
                (class, alternative) => {
                    #[cfg(feature = "layout-force")]
                    if let Some(result) = self.force_layout.apply(class, alternative) {
                        result?;
                        continue;
                    }
                    #[cfg(feature = "cut-force")]
                    if let Some(result) = self.force_cut.apply(class, alternative) {
                        result?;
                        continue;
                    }
                    return Err(unknown(class, alternative));
                }
            }
        }
        Ok(())
    }

    /// [`scaled`](Self::scaled), but never below `reference`: for counts of workgroups that keep a
    /// device busy, where more than enough cost almost nothing (a K-split matmul on an RTX 3080
    /// Laptop was 2.7 % slower with the 599 workgroups of its 48 multiprocessors than with 1024).
    pub(crate) fn scaled_up(&self, reference: u32) -> u32 {
        self.scaled(reference).max(reference)
    }

    /// A count of workgroups or lines tuned on the reference device ([`REFERENCE_COMPUTE_UNITS`]),
    /// for this device: proportional to its multiprocessors, rounded to nearest, at least 1 for a
    /// nonzero count and unchanged at the reference.
    pub(crate) fn scaled(&self, reference: u32) -> u32 {
        let units = u64::from(self.compute_units.max(1));
        let scaled = (u64::from(reference) * units + u64::from(REFERENCE_COMPUTE_UNITS) / 2) / u64::from(REFERENCE_COMPUTE_UNITS);
        if reference == 0 { 0 } else { scaled.clamp(1, u64::from(u32::MAX)) as u32 }
    }

    const APPLE: Tuning = Tuning {
        profile: TuningProfile::Apple,
        elementwise_workgroup: 256,
        coarsen: Coarsen::Auto,
        vector: VectorMode::Auto,
        rownorm: RowNormMode::Auto,
        conv_workgroup: 128,
        conv_per_thread: 32,
        stencil_tile_bytes: 8 * 1024,
        stencil_tile_2d: (32, 16),
        // A wider 1D tile leaves no room in 8 KiB for the halo of a second step.
        stencil_tile_1d: 512,
        reduce_per_thread: 4,
        reduce_max_groups: 1024,
        reduce_multi: 16,
        reduce_multi_after: 0,
        axis_defer_weight: 0,
        axis_defer_cells: 0,
        single_pass_reduce: false,
        telemetry_every: 32,
        telemetry_min: 8,
        explore_every: 0,
        explore_cross: false,
        tune_cache: crate::jit::structured::explore::TuneCache::Off,
        override_check: crate::jit::verify::Check::Measure,
        variant_budget: 48,
        subgroups: false,
        subgroup32: false,
        workgroup_storage: 16384,
        max_recomputed: 24,
        max_live: 64,
        max_inlined: 1024,
        staging: true,
        force_stage: None,
        w5_trace: 0,
        force_gemm: GemmForce::NONE,
        force_chol: CholForce::NONE,
        force_chain: ChainForce::NONE,
        #[cfg(feature = "layout-force")]
        force_layout: LayoutForce::NONE,
        #[cfg(feature = "cut-force")]
        force_cut: CutForce::NONE,
        df_fma: false,
        df_sloppy_add: false,
        line_bytes: 32 * 1024,
        // Cyclic reduction wins on parts along the contiguous axis and on few lines.
        line_cyclic_work: 8192,
        // 32-wide SIMD groups, like NVIDIA warps: see `builtin::thomas_plan`.
        line_strided_from: 16,
        line_solver: LineSolver::Auto,
        native_solve: false,
        native_gemm: 0,
        lookback_scan: false,
        ticket_wait: false,
        chol_margin_permille: u32::MAX,
        stage_margin_permille: 420,
        coarsen_margin_permille: 240,
        banded_shift_cost: 60,
        compute_units: REFERENCE_COMPUTE_UNITS,
        resident_threads_per_unit: REFERENCE_RESIDENT_THREADS,
    };

    const NVIDIA: Tuning = Tuning {
        profile: TuningProfile::Nvidia,
        elementwise_workgroup: 256,
        coarsen: Coarsen::Auto,
        vector: VectorMode::Auto,
        rownorm: RowNormMode::Auto,
        conv_workgroup: 256,
        conv_per_thread: 32,
        stencil_tile_bytes: 32 * 1024,
        stencil_tile_2d: (64, 32),
        stencil_tile_1d: 2048,
        reduce_per_thread: 8,
        reduce_max_groups: 2048,
        reduce_multi: 16,
        reduce_multi_after: 0,
        axis_defer_weight: 0,
        axis_defer_cells: 0,
        single_pass_reduce: false,
        telemetry_every: 32,
        telemetry_min: 8,
        explore_every: 0,
        explore_cross: false,
        tune_cache: crate::jit::structured::explore::TuneCache::Off,
        override_check: crate::jit::verify::Check::Measure,
        variant_budget: 48,
        subgroups: false,
        subgroup32: false,
        workgroup_storage: 16384,
        max_recomputed: 32,
        max_live: 96,
        max_inlined: 1536,
        staging: true,
        force_stage: None,
        w5_trace: 0,
        force_gemm: GemmForce::NONE,
        force_chol: CholForce::NONE,
        force_chain: ChainForce::NONE,
        #[cfg(feature = "layout-force")]
        force_layout: LayoutForce::NONE,
        #[cfg(feature = "cut-force")]
        force_cut: CutForce::NONE,
        df_fma: false,
        df_sloppy_add: false,
        // All of the 48 KiB a workgroup may have: the rows of a line that fit it need no global
        // scratch (see `cyclic::plan`).
        line_bytes: 48 * 1024,
        // RTX 3090, see `cyclic::plan`.
        line_cyclic_work: 8192,
        // RTX 3090, see `builtin::thomas_plan`.
        line_strided_from: 16,
        line_solver: LineSolver::Auto,
        native_solve: false,
        native_gemm: 0,
        lookback_scan: false,
        ticket_wait: false,
        chol_margin_permille: u32::MAX,
        stage_margin_permille: 420,
        coarsen_margin_permille: 240,
        banded_shift_cost: 60,
        compute_units: REFERENCE_COMPUTE_UNITS,
        resident_threads_per_unit: REFERENCE_RESIDENT_THREADS,
    };

    const GENERIC: Tuning = Tuning {
        profile: TuningProfile::Generic,
        elementwise_workgroup: 256,
        coarsen: Coarsen::Off,
        vector: VectorMode::Off,
        rownorm: RowNormMode::Auto,
        conv_workgroup: 256,
        conv_per_thread: 16,
        stencil_tile_bytes: 16 * 1024,
        stencil_tile_2d: (32, 16),
        stencil_tile_1d: 1024,
        reduce_per_thread: 4,
        reduce_max_groups: 1024,
        reduce_multi: 16,
        reduce_multi_after: 0,
        axis_defer_weight: 0,
        axis_defer_cells: 0,
        single_pass_reduce: false,
        telemetry_every: 32,
        telemetry_min: 8,
        explore_every: 0,
        explore_cross: false,
        tune_cache: crate::jit::structured::explore::TuneCache::Off,
        override_check: crate::jit::verify::Check::Measure,
        variant_budget: 48,
        subgroups: false,
        subgroup32: false,
        workgroup_storage: 16384,
        max_recomputed: 24,
        max_live: 96,
        max_inlined: 1024,
        staging: true,
        force_stage: None,
        w5_trace: 0,
        force_gemm: GemmForce::NONE,
        force_chol: CholForce::NONE,
        force_chain: ChainForce::NONE,
        #[cfg(feature = "layout-force")]
        force_layout: LayoutForce::NONE,
        #[cfg(feature = "cut-force")]
        force_cut: CutForce::NONE,
        df_fma: false,
        df_sloppy_add: false,
        line_bytes: 16 * 1024,
        // Not measured on other GPUs (a RADV iGPU was slower, 8.7 vs 3.0 ms for 200 lines of 4096): Thomas unless forced.
        line_cyclic_work: 0,
        line_strided_from: 16,
        line_solver: LineSolver::Auto,
        native_solve: false,
        native_gemm: 0,
        lookback_scan: false,
        ticket_wait: false,
        chol_margin_permille: u32::MAX,
        stage_margin_permille: 420,
        coarsen_margin_permille: 240,
        banded_shift_cost: 60,
        compute_units: REFERENCE_COMPUTE_UNITS,
        resident_threads_per_unit: REFERENCE_RESIDENT_THREADS,
    };

    /// Software rasterizers: the generic parameters with the smaller elementwise workgroups
    /// that measured faster on llvmpipe.
    const CPU: Tuning = Tuning {
        profile: TuningProfile::Cpu,
        elementwise_workgroup: 64,
        coarsen: Coarsen::Off,
        vector: VectorMode::Off,
        rownorm: RowNormMode::Off,
        max_live: 256,
        max_inlined: 1024,
        line_cyclic_work: 0,
        ..Tuning::GENERIC
    };

    /// The parameters for the device `info` describes, unless the environment forces a profile.
    pub(crate) fn for_device(info: &DeviceInfo) -> Tuning {
        let limits = &info.limits;
        let forced = std::env::var(TUNING_ENV).ok();
        let profile = match forced.as_deref().map(str::trim) {
            Some("apple") => TuningProfile::Apple,
            Some("nvidia") => TuningProfile::Nvidia,
            Some("generic") => TuningProfile::Generic,
            Some("cpu") => TuningProfile::Cpu,
            _ => info.profile,
        };
        let tuning = match profile {
            TuningProfile::Apple => Tuning::APPLE,
            TuningProfile::Nvidia => Tuning::NVIDIA,
            TuningProfile::Generic => Tuning::GENERIC,
            TuningProfile::Cpu => Tuning::CPU,
            _ => Tuning::GENERIC,
        };
        let mut tuning = tuning.within(limits);
        if let Some(live) = std::env::var(MAX_LIVE_ENV).ok().and_then(|value| value.trim().parse::<usize>().ok()) {
            tuning.max_live = live.clamp(8, 4096);
        }
        if let Some(inlined) = std::env::var(MAX_INLINED_ENV).ok().and_then(|value| value.trim().parse::<usize>().ok()) {
            tuning.max_inlined = inlined.clamp(16, 16384);
        }
        tuning.subgroups = info.features.contains(Features::SUBGROUP) && std::env::var(SUBGROUPS_ENV).as_deref() != Ok("off");
        tuning.workgroup_storage = limits.max_workgroup_storage_bytes;
        tuning.subgroup32 = tuning.subgroups && info.subgroup_size == Some((32, 32));
        tuning.single_pass_reduce = match std::env::var(SINGLE_PASS_ENV).as_deref().map(str::trim) {
            Ok("off") => false,
            Ok("on") => matches!(info.backend, BackendKind::Cuda | BackendKind::Cpu),
            _ => info.backend == BackendKind::Cuda,
        };
        tuning.ticket_wait = matches!(info.backend, BackendKind::Cuda | BackendKind::Cpu) || (info.backend == BackendKind::Wgpu && !info.cpu);
        if info.backend == BackendKind::Wgpu && !info.cpu {
            tuning.banded_shift_cost = 30;
        }
        // REPLAY-MODEL4.md §7, p90 of the decision-pair error per backend over the 3080L and the 3090: stage cuda 34 %, wgpu 39 %; coarsen cuda 24 %, wgpu 22 %.
        (tuning.stage_margin_permille, tuning.coarsen_margin_permille) = match info.backend {
            BackendKind::Cuda => (340, 240),
            BackendKind::Wgpu if !info.cpu => (390, 220),
            BackendKind::Metal => (380, 240),
            _ => (420, 240),
        };
        tuning.chol_margin_permille = match info.backend {
            BackendKind::Cuda => 240,
            BackendKind::Wgpu if !info.cpu => 320,
            _ => u32::MAX,
        };
        // An armed launch on wgpu costs about 40 us (a timestamp query, and the batch it ends is submitted to read it back): one in 32 was
        // +2% on `classic/pca`, whose 30 norms each are a strategy execution that has no rival to be ranked against. One in 256 is
        // +0.2%, and a cell still fills (`telemetry_min` samples) after about 2000 executions of a strategy.
        if info.backend == BackendKind::Wgpu {
            tuning.telemetry_every = 256;
        } else if info.backend == BackendKind::Metal {
            tuning.telemetry_every = 128;
        }
        tuning.telemetry_every = match std::env::var(TELEMETRY_ENV).as_deref().map(str::trim) {
            Ok("off") => 0,
            Ok(value) => value.parse::<u32>().unwrap_or(tuning.telemetry_every),
            Err(_) => tuning.telemetry_every,
        };
        for (name, slot) in [(TELEMETRY_MIN_ENV, &mut tuning.telemetry_min), (VARIANT_BUDGET_ENV, &mut tuning.variant_budget), (W5_TRACE_ENV, &mut tuning.w5_trace)] {
            match env(name).as_deref().map(str::trim) {
                Ok("off") => *slot = 0,
                Ok(value) => *slot = value.parse::<u32>().unwrap_or(*slot),
                Err(_) => {}
            }
        }
        if let Ok(value) = std::env::var(EXPLORE_ENV) {
            let value = value.trim();
            let (count, cross) = match value.strip_suffix(",cross") {
                Some(count) => (count.trim(), true),
                None => (value, false),
            };
            tuning.explore_every = if count == "off" { 0 } else { count.parse::<u32>().unwrap_or(tuning.explore_every) };
            tuning.explore_cross = cross && tuning.explore_every != 0;
        }
        if let Ok(value) = std::env::var(TUNE_ENV) {
            tuning.tune_cache = crate::jit::structured::explore::TuneCache::parse(value.trim()).unwrap_or(tuning.tune_cache);
        }
        tuning.reduce_multi = match std::env::var(MULTI_REDUCE_ENV).as_deref().map(str::trim) {
            Ok("off") => 1,
            Ok(value) => value.parse::<usize>().map_or(tuning.reduce_multi, |n| n.clamp(1, crate::builtin::MAX_ACCS)),
            Err(_) => tuning.reduce_multi,
        };
        tuning.reduce_multi_after = std::env::var(MULTI_REDUCE_AFTER_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<u32>().ok())
            .unwrap_or(if info.backend == BackendKind::Cuda { 4 } else { 0 });
        if info.backend == BackendKind::Cpu {
            tuning.axis_defer_weight = 12;
        } else if info.backend == BackendKind::Wgpu {
            tuning.axis_defer_cells = AXIS_DEFER_CELLS;
        }
        tuning.lookback_scan = match std::env::var(LOOKBACK_ENV).as_deref().map(str::trim) {
            Ok("off") => false,
            Ok("on") => matches!(info.backend, BackendKind::Cuda | BackendKind::Cpu),
            _ => info.backend == BackendKind::Cuda,
        };
        // Software rasterizers and the CPU backend keep the reference: their "units" are threads,
        // which the plans were never measured against.
        if let Some(units) = info.compute_units.filter(|_| profile != TuningProfile::Cpu) {
            tuning.compute_units = units.max(1);
        }
        if let Some(threads) = info.threads_per_unit.filter(|_| profile != TuningProfile::Cpu) {
            tuning.resident_threads_per_unit = threads.max(1);
        }
        tuning.coarsen = Coarsen::from_env(tuning.coarsen);
        tuning.vector = match std::env::var(VECTOR_ENV).as_deref().map(str::trim) {
            Ok("off") => VectorMode::Off,
            Ok("auto") => VectorMode::Auto,
            Ok("4") => VectorMode::Force,
            _ => tuning.vector,
        };
        tuning.rownorm = match env(ROWNORM_ENV).as_deref().map(str::trim) {
            Ok("off") => RowNormMode::Off,
            Ok("auto") => RowNormMode::Auto,
            Ok("on") => RowNormMode::Force,
            _ => tuning.rownorm,
        };
        tuning.staging = std::env::var(STAGING_ENV).as_deref().map(str::trim) != Ok("off");
        tuning.line_solver = match std::env::var(LINE_SOLVER_ENV).as_deref().map(str::trim) {
            Ok("thomas") => LineSolver::Thomas,
            Ok("cyclic") => LineSolver::Cyclic,
            _ => LineSolver::Auto,
        };
        tuning
    }

    /// Whether the line solves run natively, given whether the backend can: see
    /// [`Tuning::native_solve`].
    pub(crate) fn native_solve_for(supported: bool) -> bool {
        supported && std::env::var(NATIVE_SOLVE_ENV).as_deref().map(str::trim) != Ok("off")
    }

    /// The cores of [`Tuning::native_gemm`], given the cores of the backend's native product (if it has one).
    pub(crate) fn native_gemm_for(cores: Option<u32>) -> u32 {
        cores.filter(|_| std::env::var(NATIVE_GEMM_ENV).as_deref().map(str::trim) != Ok("off")).unwrap_or(0)
    }

    /// The generic parameters, for tests that need a `Tuning` without a device.
    #[cfg(test)]
    pub(crate) fn for_tests() -> Tuning {
        Tuning::GENERIC
    }

    /// Shrinks what the device cannot run.
    fn within(mut self, limits: &DeviceLimits) -> Tuning {
        let invocations = limits.max_workgroup_invocations.min(limits.max_workgroup_size[0]);
        self.elementwise_workgroup = self.elementwise_workgroup.min(invocations);
        self.conv_workgroup = self.conv_workgroup.min(invocations);
        while self.conv_per_thread > 4 && conv_workgroup_bytes(self.conv_workgroup, self.conv_per_thread) > limits.max_workgroup_storage_bytes {
            self.conv_per_thread /= 2;
        }
        self.stencil_tile_bytes = self.stencil_tile_bytes.min(limits.max_workgroup_storage_bytes);
        self.line_bytes = self.line_bytes.min(limits.max_workgroup_storage_bytes);
        // `stencil::layout` always runs at least one step, whatever the budget.
        while self.stencil_tile_1d > 32 && stencil_bytes((self.stencil_tile_1d, 1), (STENCIL_RADIUS, 0)) > self.stencil_tile_bytes {
            self.stencil_tile_1d /= 2;
        }
        let radius = (STENCIL_RADIUS, STENCIL_RADIUS);
        while self.stencil_tile_2d.0.max(self.stencil_tile_2d.1) > 4 && stencil_bytes(self.stencil_tile_2d, radius) > self.stencil_tile_bytes {
            let (x, y) = &mut self.stencil_tile_2d;
            if *x >= *y { *x /= 2 } else { *y /= 2 }
        }
        self
    }

    /// Elements one reduction workgroup consumes at a time.
    pub(crate) fn reduce_block(&self) -> u32 {
        crate::builtin::REDUCE_WORKGROUP * self.reduce_per_thread
    }

    /// Workgroups of a reduction pass over `n` elements.
    pub(crate) fn reduce_groups(&self, n: u32) -> u32 {
        n.div_ceil(self.reduce_block()).min(self.reduce_max_groups)
    }
}

/// Workgroup memory of the tiled convolution at stride 1: the input window (with one skew word
/// per 32) and the weights of a chunk (see `builtin::conv1d_tiled`).
fn conv_workgroup_bytes(workgroup: u32, per_thread: u32) -> u32 {
    let span = workgroup * per_thread + workgroup;
    (span + span / 32 + 1 + workgroup) * 4
}

/// Largest stencil radius (per axis) time-blocked; wider stencils iterate one kernel per step.
pub(crate) const STENCIL_RADIUS: u32 = 4;

/// Workgroup memory of the two buffers of a stencil tile of `tile` outputs with a halo of
/// `halo` cells per side and axis.
pub(crate) fn stencil_bytes(tile: (u32, u32), halo: (u32, u32)) -> u32 {
    (tile.0 + 2 * halo.0) * (tile.1 + 2 * halo.1) * 8
}
#[cfg(test)]
mod tests {
    use super::{conv_workgroup_bytes, stencil_bytes, DeviceLimits, Tuning, REFERENCE_COMPUTE_UNITS, STENCIL_RADIUS};

    #[test]
    fn scaling_is_the_identity_at_the_reference_device() {
        let at = |compute_units| Tuning { compute_units, ..Tuning::NVIDIA };
        for v in [0u32, 1, 8, 512, 1024, 8192, 1 << 20] {
            assert_eq!(at(REFERENCE_COMPUTE_UNITS).scaled(v), v);
        }
        assert_eq!(at(48).scaled(1024), 599);
        assert_eq!(at(48).scaled(8192), 4795);
        assert_eq!(at(1).scaled(1), 1);
        assert_eq!(at(48).scaled_up(1024), 1024);
        assert_eq!(at(164).scaled_up(1024), 2048);
        assert_eq!(at(164).scaled(1024), 2048);
        assert_eq!(at(48).scaled(0), 0);
    }

    #[test]
    fn tunings_fit_the_smallest_webgpu_limits() {
        let limits = DeviceLimits {
            max_buffer_bytes: 256 << 20,
            max_storage_buffers: 8,
            max_uniform_bytes: 16384,
            uniform_align: 256,
            max_dynamic_uniforms: 8,
            max_workgroups_per_dim: 65535,
            max_workgroup_size: [256, 256, 64],
            max_workgroup_invocations: 256,
            max_workgroup_storage_bytes: 16384,
        };
        for tuning in [Tuning::APPLE, Tuning::NVIDIA, Tuning::GENERIC, Tuning::CPU] {
            let t = tuning.within(&limits);
            assert!(conv_workgroup_bytes(t.conv_workgroup, t.conv_per_thread) <= limits.max_workgroup_storage_bytes, "{t:?}");
            assert!(t.stencil_tile_bytes <= limits.max_workgroup_storage_bytes);
            assert!(t.line_bytes <= limits.max_workgroup_storage_bytes);
            assert!(stencil_bytes((t.stencil_tile_1d, 1), (STENCIL_RADIUS, 0)) <= t.stencil_tile_bytes, "{t:?}");
            assert!(stencil_bytes(t.stencil_tile_2d, (STENCIL_RADIUS, STENCIL_RADIUS)) <= t.stencil_tile_bytes, "{t:?}");
            assert!(t.elementwise_workgroup <= limits.max_workgroup_invocations);
        }
    }
}
