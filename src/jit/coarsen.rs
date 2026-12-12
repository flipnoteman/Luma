//! Thread coarsening: a plain store kernel whose invocations each compute several elements.
//!
//! A fused elementwise kernel runs one invocation per output element. With coarsening
//! (`Tuning::coarsen`, `LUMA_COARSEN=off|auto|<n>`) it runs `C` (1, 2, 4 or 8) elements per
//! invocation, spaced by the number of invocations of the launch (the grid-stride layout): element
//! `i`, `i + T`, `i + 2T`, ... with `T = workgroups * workgroup size`, so that the lanes of a warp
//! stay on neighbouring elements and every access coalesces. The launch has `C` times fewer
//! workgroups. The body is written out `C` times with all the loads before the first store
//! (see `kirgen::Build::plain`), which gives the memory system more independent requests per
//! invocation and pays the per-invocation work (the element index, the grid size, the uniform
//! reads) once for `C` elements. Each element runs the same arithmetic as without coarsening, so
//! the results are bit-identical.

use crate::builtin::UnOp;
use crate::context::Context;
use crate::tuning::{Coarsen, VectorMode};

use super::cost::{op_weight, BatchState, CostModel};
use super::{k3, verify};
use super::program::{FusedKey, Tail};
use super::{Edge, ElemTy, OpKind, ShiftKind};

/// The most elements one invocation computes.
pub(crate) const MAX_COARSEN: u8 = 8;

/// Whether the kernel of `key` can run several elements per invocation: the plain store kernel of
/// a program over one buffer per array. The kernels that stage values in workgroup memory, run
/// per segment, write the bits of `bool` arrays (invocations share a word), build runs, or are
/// not a plain store keep one element per invocation.
pub(super) fn coarsenable(key: &FusedKey) -> bool {
    matches!(key.tail, Tail::Store)
        && key.tile.is_none()
        && key.staging.is_none()
        && !key.runs
        && key.spans.is_empty()
        && !key.outputs.is_empty()
        && !key.writes_bits()
        && !key.writes_small()
}

/// Whether the plain store kernel of `key` can load and store `vec4`s: every array it reads is read at the element being computed
/// (no shift, view or gather, so no sub-program), every array is of 4-byte scalars (`f32`, `u32`, `i32`), and it is a plain store.
pub(super) fn vectorizable(key: &FusedKey) -> bool {
    let word = |ty: ElemTy| matches!(ty, ElemTy::F32 | ElemTy::U32 | ElemTy::I32);
    coarsenable(key)
        && key.subs.is_empty()
        && key.guard.is_none()
        && key.input_tys.iter().all(|&ty| word(ty))
        && key.outputs.iter().all(|&at| key.instrs.get(at as usize).is_some_and(|instr| word(instr.op.out_ty())))
        && key.instrs.iter().all(|instr| !matches!(instr.op.kind, OpKind::Shift(_)))
}

/// The elements per invocation of the launch of `key` over `len` elements: `(coarsen, vec)`, `vec` being 4 if the invocations
/// load and store 16 bytes (the elements of an invocation are then `coarsen` groups of 4 adjacent ones, see `kirgen::Build::vector`).
/// `single_buffers`: every array of the launch is one buffer binding from its start.
pub(super) fn plan(ctx: &Context, key: &FusedKey, single_buffers: bool, len: usize) -> (u8, u8) {
    match vector_plan(ctx, key, single_buffers, len) {
        Some(coarsen) => (coarsen, 4),
        None => (plan_scalar(ctx, key, len, single_buffers), 1),
    }
}

/// The groups of 4 elements per invocation of the vector variant of the launch, if it runs one.
fn vector_plan(ctx: &Context, key: &FusedKey, single_buffers: bool, len: usize) -> Option<u8> {
    let tuning = ctx.tuning();
    if tuning.vector == VectorMode::Off || !single_buffers || !len.is_multiple_of(4) || len > (1 << 30) {
        return None;
    }
    let units = f64::from(tuning.compute_units.max(1));
    let waves = len as f64 / (units * f64::from(tuning.resident_threads_per_unit));
    // Auto takes only grids of `VECTOR_WAVES` and short programs: judged before the program is scanned (most launches are outside).
    if tuning.vector != VectorMode::Force && !(waves >= VECTOR_WAVES.0 && waves < VECTOR_WAVES.1 && (2..=VECTOR_AUTO_OPS).contains(&key.instrs.len())) {
        return None;
    }
    // A 16-byte access needs a 16-byte aligned binding (see `Backend::storage_offset_align`).
    if !vectorizable(key) || ctx.hal().storage_offset_align() < 16 {
        return None;
    }
    if tuning.vector == VectorMode::Force {
        let count = match tuning.coarsen {
            Coarsen::Fixed(n) => n.clamp(1, MAX_COARSEN),
            _ => 1,
        };
        return (4 * peak_live(key) * usize::from(count) <= tuning.max_live.max(4 * peak_live(key))).then_some(count);
    }
    // Auto: the launches whose scalar kernel is latency bound rather than bandwidth bound (see `VECTOR_WAVES`), one group per invocation.
    // A pure copy (one instruction) stays scalar: its vector kernel gained 3 to 6 % but its first call took 0.2 ms longer on the wgpu
    // driver of an RTX 3080 Laptop. Only short programs otherwise: the body is emitted four times, and chains of 128 and 512 operations over a million elements ran 6 and
    // 17 % slower (and compiled 30 % later) on an RTX 3090, where a chain of 32 gained 5 %.
    (4 * peak_live(key) <= tuning.max_live).then_some(1)
}

/// Most instructions of the program of a launch that runs the vector variant in `Auto`.
const VECTOR_AUTO_OPS: usize = 48;

/// The launches (in waves of invocations of the scalar kernel, see `Tuning::resident_threads_per_unit`) that run the vector variant in `Auto`.
/// With fewer waves the longer invocation does not hide its prologue (`ew/saxpy` at 4096 elements ran up to 5 % slower);
/// from `BANDWIDTH_WAVES` the scalar kernel already moves the bytes at the pace of the memory (the curves are flat to within 0.5 %).
/// Between, `ew/saxpy` gained 0 to 3.5 % on an RTX 3080 Laptop, cuda and wgpu.
const VECTOR_WAVES: (f64, f64) = (8.0, BANDWIDTH_WAVES);

fn plan_scalar(ctx: &Context, key: &FusedKey, len: usize, single_buffers: bool) -> u8 {
    let tuning = ctx.tuning();
    if tuning.coarsen == Coarsen::Off || len > (1 << 30) {
        return 1;
    }
    match tuning.coarsen {
        Coarsen::Off => 1,
        Coarsen::Fixed(n) => if coarsenable(key) { n.clamp(1, MAX_COARSEN) } else { 1 },
        Coarsen::Auto => {
            // The grid is judged before the program is looked at: a program is scanned only for
            // launches big enough to be coarsened.
            let waves = len as f64 / (f64::from(tuning.compute_units.max(1)) * f64::from(tuning.resident_threads_per_unit));
            if waves < MIN_WAVES || !coarsenable(key) {
                return 1;
            }
            let features = Features::of(key, &ctx.cost_model());
            let incumbent = pick(&features, waves, tuning.max_live);
            // (Arrays over several buffers are launched slab by slab from a schedule that keeps the kernel it was recorded with: an override of the
            // incumbent there would be neither timed nor undone.)
            if single_buffers { decide_coarsen(ctx, key, len, incumbent, features.live) } else { incumbent }
        }
    }
}

/// The kernel for `key`, planned by [`plan`] as the launch asks. The coarsened or vector kernel of a program that the process has run at
/// another count (a launch over a length that the planner settles otherwise: an RTX 3080 Laptop's units make a 4-wave grid of 393 216
/// elements, which its fallback of 82 units made of 3) is a kernel of its own, and building it takes the call that first needs it 0.2 to
/// 1.3 ms (wgpu, from the source it is keyed by) where the kernel that ran the program is built. Such a call runs that kernel and the
/// variant is built on the compile pool (see [`JitState::kernel_ahead`]), taken by the call that finds it built, as every call after it.
/// A program with no kernel built yet runs its plain kernel at its first ask, and the variant's build starts when that call ends.
/// A variant that loads from the structural index (cuda's disk cache: about 50 us) is taken by the call: a pool job's load beside the
/// call's launch cost more than it saved (prolong3d_pc 128x96x32 on the 3080 Laptop's cuda: 108 us, 155 with the job).
/// A count pinned by the tuning (`LUMA_COARSEN=<n>`, `LUMA_VECTOR=force`) is the launch's, whatever it costs.
pub(super) fn kernel(ctx: &Context, key: &mut FusedKey, scalars: &mut Vec<u32>) -> crate::error::Result<std::sync::Arc<crate::kernel::KernelCore>> {
    let jit = ctx.jit();
    let tuning = ctx.tuning();
    if (key.coarsen > 1 || key.vec > 1) && key.staging.is_none() && tuning.coarsen == Coarsen::Auto && tuning.vector != VectorMode::Force && !jit.kernel_built(key) {
        let mut direct = key.clone();
        (direct.coarsen, direct.vec) = (1, 1);
        if !jit.kernel_loadable(ctx, key, scalars) {
            if jit.kernel_known(ctx, &direct, scalars) || jit.builds_ahead_synchronously() {
                if let Some(core) = jit.kernel_ahead(ctx, key, scalars)? {
                    return Ok(core);
                }
            } else {
                // Nothing of the program is built: the call compiles a kernel either way, and the variant's is the bigger one (more source to
                // generate and parse, more code for the driver to take: the first call of `ml/train/adam_large` on wgpu, 0.5 ms with the
                // vector and coarsened updates, base level without them). The call builds the kernel that runs the program as it is, and
                // the variant's build starts on the pool when the call ends (and at the next ask, above, if that comes first); a plan made of
                // this call is not kept.
                jit.want_variant(key, scalars);
                super::plancache::note_building();
            }
            *key = direct;
        }
    }
    jit.kernel(ctx, key, scalars)
}

/// The elements per invocation of a launch whose incumbent rule ([`pick`]) says `incumbent`: the cost model (COST-MODEL §3.1 revision 4)
/// overrides it only where it estimates another count at `1 - coarsen margin` times the incumbent's or less (see [`k3`]). The counts are the
/// ones [`pick`] may take: 1, 2, 4, 8 with the copies' live values within `Tuning::max_live`. A program the model cannot describe (see
/// `JitState::program_work`) keeps the incumbent.
fn decide_coarsen(ctx: &Context, key: &FusedKey, len: usize, incumbent: u8, live: usize) -> u8 {
    let tuning = ctx.tuning();
    let jit = ctx.jit();
    let Some(work) = jit.program_work(ctx, key, incumbent, len) else {
        return incumbent;
    };
    // A site where the model overrode the incumbent before is checked, or has been (see `verify`): the estimates are not made again.
    if let Some(route) = work.route {
        return route;
    }
    if work.kept {
        return incumbent;
    }
    let kernel = |count: u8| work.work(len, u32::from(count), tuning.elementwise_workgroup).kernel(work.ops_inv);
    let held = kernel(incumbent);
    let alternatives = [1u8, 2, 4, 8].into_iter().filter(|&count| count != incumbent && (count == 1 || usize::from(count) * live.max(1) <= tuning.max_live)).map(|count| (count, kernel(count)));
    match k3::challenge(&ctx.params(), BatchState::new(0.0), verify::margin(ctx, verify::Class::Coarsen, k3::coarsen_margin(ctx.tuning())), (incumbent, &held), alternatives) {
        (_, None) => {
            jit.coarsen_kept(key, len, incumbent);
            incumbent
        }
        (count, Some(said)) => jit.coarsen_override(ctx, key, len, incumbent, count, said),
    }
}

/// Fewest waves of invocations a launch has before it is coarsened at all: with less, the invocations
/// that remain do not hide the latency of the longer chain each of them runs (a chain of 256
/// operations over a million elements, 8 waves on an RTX 3090, ran 12 % slower with 4 elements
/// per invocation).
const MIN_WAVES: f64 = 4.0;

/// What of a program decides its coarsening (see [`pick`]).
#[derive(Debug, Default, PartialEq)]
struct Features {
    /// Arithmetic operations on `f64`: the double-precision pipe is a fraction of the single-precision
    /// one and a chain of dependent operations leaves it idle with one element per invocation.
    wide_ops: usize,
    /// Gathers (`take`): the load of the element waits for the load of its index.
    gathers: usize,
    /// Reads through a wrapping view (`tile`, a wrapping pad): the source is read again and again, and
    /// the load waits for the index math (a division and a remainder per axis).
    wraps: usize,
    /// What one element costs in `f32` operations (see `cost::op_weight`): the index math of views
    /// and gathers, the arithmetic and the casts of the main program and of the sub-programs.
    weight: f64,
    /// Most values live at once in the main program.
    live: usize,
}

impl Features {
    fn of(key: &FusedKey, cost: &CostModel) -> Features {
        let mut features = Features { live: peak_live(key), ..Features::default() };
        for instr in key.instrs.iter().chain(key.subs.iter().flatten()) {
            features.weight += op_weight(&instr.op, cost);
            match instr.op.kind {
                OpKind::Unary(op) if op != UnOp::Id && instr.op.ty == ElemTy::F64 => features.wide_ops += 1,
                OpKind::Binary(_) | OpKind::Clamp | OpKind::Powf if instr.op.ty == ElemTy::F64 => features.wide_ops += 1,
                OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }) => features.gathers += 1,
                OpKind::Shift(ShiftKind::View { edge: Edge::Wrap, .. }) => features.wraps += 1,
                OpKind::Shift(ShiftKind::ParamView { spec, .. }) if spec.edge == Edge::Wrap => features.wraps += 1,
                _ => {}
            }
        }
        features
    }
}

/// Most values the main program of `key` keeps live at once, the loaded inputs and the outputs it
/// holds until the end included.
fn peak_live(key: &FusedKey) -> usize {
    let last = super::launch::last_uses(key);
    let mut dying = vec![0usize; key.instrs.len()];
    let (mut now, mut peak) = (0usize, 0usize);
    for k in 0..key.instrs.len() {
        now -= dying[k];
        if last[k] > k {
            now += 1;
            if let Some(slot) = dying.get_mut(last[k]) {
                *slot += 1;
            }
        }
        peak = peak.max(now);
    }
    peak + key.input_tys.len()
}

/// The elements per invocation for a program with `features` over a grid that is big enough (see [`MIN_WAVES`]).
///
/// Measured on an RTX 3090 and an RTX 3080 Laptop (see the changelog): a coarsened kernel gains where
/// the invocations wait: a chain of `f64` operations (the pipe is fed by independent elements, not
/// by one element's chain: 4.2x at 8 elements for 16 operations) and gathers (the loads of several
/// elements are issued together: bilinear resampling 13 % faster). A kernel bound by memory
/// bandwidth runs the same speed, so the planner leaves those alone rather than pay for the longer
/// kernels and the registers of every copy: the most elements it takes keep `copies * live` within
/// the registers `max_live` allows.
fn pick(features: &Features, waves: f64, max_live: usize) -> u8 {
    let wanted: u8 = if features.wide_ops >= WIDE_OPS && waves >= WAITING_WAVES {
        8
    } else if (features.gathers >= GATHERS || features.wraps >= 1) && waves >= WAITING_WAVES {
        4
    } else if features.weight <= LIGHT_WEIGHT && waves < BANDWIDTH_WAVES {
        2
    } else {
        1
    };
    let mut count = wanted;
    while count > 1 && usize::from(count) * features.live.max(1) > max_live {
        count /= 2;
    }
    count
}

/// Most `f32` operations per element (see [`Features::weight`]) of a light kernel, which a launch of
/// fewer than [`BANDWIDTH_WAVES`] waves runs 2 elements per invocation: the grid is too short for
/// the block scheduling and the per-invocation prologue (the grid size, the bounds check, the
/// element's index) to vanish behind the memory traffic, and that is what a second element
/// amortises. From that many waves on the traffic of a light kernel is the bandwidth of the
/// device and the count of elements changes nothing.
const LIGHT_WEIGHT: f64 = 40.0;
const BANDWIDTH_WAVES: f64 = 64.0;
/// Waves from which a kernel that waits on long chains (`f64` arithmetic, gathers) takes the
/// elements that fill them.
const WAITING_WAVES: f64 = 16.0;
/// Operations on `f64` from which a kernel is coarsened.
const WIDE_OPS: usize = 8;
/// Gathers from which a kernel is coarsened.
const GATHERS: usize = 2;

#[cfg(test)]
mod tests {
    use super::{pick, Features};
    use crate::array::Array;
    use crate::context::{Context, ContextOptions};
    use crate::jit::cost::CostModel;
    use crate::ops::{eval_all, select};
    use crate::tuning::{Coarsen, VectorMode};
    use crate::Df32;

    fn context(coarsen: Coarsen) -> Context {
        let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.coarsen = coarsen).unwrap();
        ctx.set_cost_model(CostModel::TEST);
        ctx
    }

    fn values(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                lo + ((state >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
            })
            .collect()
    }

    fn ints(n: usize, seed: u64) -> Vec<i32> {
        values(n, seed, -1000.0, 1000.0).into_iter().map(|v| v as i32).collect()
    }

    /// Runs `program` with every count of elements per invocation and demands the bits of the
    /// results of one per invocation, and that some launch really was coarsened.
    fn same_bits(program: impl Fn(&Context) -> Vec<Vec<u64>>) {
        let one = context(Coarsen::Fixed(1));
        let want = program(&one);
        assert_eq!(one.jit().stats().coarsened, 0);
        for count in [2u8, 4, 8] {
            let ctx = context(Coarsen::Fixed(count));
            let got = program(&ctx);
            assert!(ctx.jit().stats().coarsened > 0, "no launch ran {count} elements per invocation");
            assert_eq!(got, want, "{count} elements per invocation");
        }
        let off = context(Coarsen::Off);
        assert_eq!(program(&off), want);
        assert_eq!(off.jit().stats().coarsened, 0);
    }

    fn f32_bits(array: &Array<f32>) -> Vec<u64> {
        array.to_vec().unwrap().into_iter().map(|v| u64::from(v.to_bits())).collect()
    }

    const LENGTHS: [usize; 12] = [1, 2, 3, 7, 63, 64, 65, 255, 513, 1000, 4097, 70_001];

    #[test]
    fn odd_lengths_match_one_element_per_invocation() {
        for n in LENGTHS {
            same_bits(|ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 1, -2.0, 2.0), n).unwrap();
                let y = Array::from_slice_on(ctx, &values(n, 2, 0.5, 3.0), n).unwrap();
                vec![f32_bits(&((&x * &y + 1.0).sqrt() - (&x * 0.5).exp() / &y))]
            });
        }
    }

    #[test]
    fn views_broadcasts_and_shifts_match() {
        for n in [1usize, 5, 100, 1001, 5000] {
            same_bits(|ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 3, -1.0, 1.0), n).unwrap();
                let shifted = x.shift(1) + x.shift(-2) - &x * 2.0;
                let tail = if n > 3 { (x.slice(0, 1..) - x.slice(0, ..n - 1)).to_vec().unwrap() } else { Vec::new() };
                let (rows, cols) = (n.min(37), 11);
                let col = Array::from_slice_on(ctx, &values(rows, 4, 0.0, 1.0), [rows, 1]).unwrap();
                let row = Array::from_slice_on(ctx, &values(cols, 5, 0.0, 1.0), [1, cols]).unwrap();
                let grid = Array::from_slice_on(ctx, &values(rows * cols, 6, -1.0, 1.0), [rows, cols]).unwrap();
                let broadcast = &col * &row + &grid;
                let moved = grid.shift([1isize, -2]) + grid.transpose().transpose() + grid.flip(1);
                vec![
                    f32_bits(&shifted),
                    tail.into_iter().map(|v| u64::from(v.to_bits())).collect(),
                    f32_bits(&broadcast),
                    f32_bits(&moved),
                ]
            });
        }
    }

    #[test]
    fn several_outputs_match() {
        for n in [1usize, 9, 333, 4096, 9999] {
            same_bits(|ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 7, -1.0, 1.0), n).unwrap();
                let y = Array::from_slice_on(ctx, &values(n, 8, 0.1, 1.0), n).unwrap();
                let common = (&x * &x + &y).sqrt();
                let (a, b, c) = (&common * &x, &common / &y, select(&x.gt(0.0), &common, &(&y - 1.0)));
                eval_all(&[&a, &b, &c]).unwrap();
                vec![f32_bits(&a), f32_bits(&b), f32_bits(&c)]
            });
        }
    }

    #[test]
    fn integers_match() {
        for n in [1usize, 6, 257, 5000] {
            same_bits(|ctx| {
                let a = Array::from_slice_on(ctx, &ints(n, 9), n).unwrap();
                let b = Array::from_slice_on(ctx, &ints(n, 10), n).unwrap();
                let r = (&a * 3 + &b) ^ &a;
                let m = select(&a.gt(&b), &(&a - &b), &(&b * 2));
                let u = Array::from_slice_on(ctx, &ints(n, 11).into_iter().map(|v| v as u32).collect::<Vec<_>>(), n).unwrap();
                let w = (&u * 2654435761u32) ^ (&u + 7u32);
                vec![
                    r.to_vec().unwrap().into_iter().map(|v| v as u32 as u64).collect(),
                    m.to_vec().unwrap().into_iter().map(|v| v as u32 as u64).collect(),
                    w.to_vec().unwrap().into_iter().map(u64::from).collect(),
                ]
            });
        }
    }

    #[test]
    fn double_floats_match() {
        for n in [1usize, 31, 1000, 3001] {
            same_bits(|ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 12, 0.5, 2.0), n).unwrap().to_df32();
                let r = (&x * Df32::from(0.9) + Df32::from(0.2)).sqrt() * &x;
                vec![r.to_vec().unwrap().into_iter().map(|v| v.to_f64().to_bits()).collect()]
            });
        }
    }

    #[test]
    fn an_array_written_in_place_matches() {
        for n in [5usize, 777, 5000] {
            same_bits(|ctx| {
                let mut x = Array::from_slice_on(ctx, &values(n, 13, -1.0, 1.0), n).unwrap();
                let y = Array::from_slice_on(ctx, &values(n, 14, -1.0, 1.0), n).unwrap();
                x += &(&y * 2.0);
                x *= &(&y + 3.0);
                vec![f32_bits(&x)]
            });
        }
    }

    #[test]
    fn the_planner_picks_by_what_the_kernel_waits_for() {
        let features = |wide_ops, gathers, weight, live| Features { wide_ops, gathers, wraps: 0, weight, live };
        assert_eq!(pick(&features(0, 0, 100.0, 4), 200.0, 96), 1, "a heavy kernel with nothing to wait for");
        assert_eq!(pick(&features(0, 0, 8.0, 4), 200.0, 96), 1, "a streaming kernel on a long grid is bandwidth bound");
        assert_eq!(pick(&features(0, 0, 8.0, 4), 8.0, 96), 2, "a light kernel on a short grid");
        assert_eq!(pick(&features(0, 0, 8.0, 100), 8.0, 96), 1, "no registers for it");
        assert_eq!(pick(&features(7, 1, 300.0, 4), 200.0, 96), 1);
        assert_eq!(pick(&features(16, 0, 600.0, 4), 200.0, 96), 8, "a chain of f64 operations");
        assert_eq!(pick(&features(16, 0, 600.0, 4), 8.0, 96), 1, "on a short grid");
        assert_eq!(pick(&features(0, 4, 100.0, 4), 200.0, 96), 4, "gathers");
        assert_eq!(pick(&features(16, 4, 600.0, 4), 200.0, 96), 8);
        let wrapping = Features { wraps: 1, ..features(0, 0, 8.0, 4) };
        assert_eq!(pick(&wrapping, 200.0, 96), 4, "a wrapping view reads the source again and again");
        assert_eq!(pick(&features(16, 0, 600.0, 30), 200.0, 96), 2, "registers for no more copies than 96 values allow");
        assert_eq!(pick(&features(16, 0, 600.0, 100), 200.0, 96), 1);
    }

    /// A tuning that takes a launch of 100 000 elements for many waves.
    fn auto_context() -> Context {
        let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
            tuning.coarsen = Coarsen::Auto;
            // The counts of coarsened launches are pinned here: the vector variant of a light launch is not one of them.
            tuning.vector = VectorMode::Off;
            tuning.compute_units = 1;
        })
        .unwrap();
        ctx.set_cost_model(CostModel::TEST);
        ctx
    }

    #[test]
    fn auto_coarsens_a_chain_of_double_floats_and_not_a_streaming_kernel() {
        let ctx = auto_context();
        let n = 100_000;
        let xs: Vec<f64> = values(n, 20, 0.5, 1.5).into_iter().map(f64::from).collect();
        let x = Array::<f64>::from_slice_on(&ctx, &xs, n).unwrap();
        let before = ctx.jit().stats().coarsened;
        let mut z = x.clone();
        for i in 0..12 {
            z = if i % 2 == 0 { &z * 0.999 } else { &z + 0.01 };
        }
        let got = z.to_vec().unwrap();
        assert_eq!(ctx.jit().stats().coarsened, before + 1);
        // The bits of the same program on a context that coarsens nothing.
        let off = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.coarsen = Coarsen::Off).unwrap();
        let mut z = Array::<f64>::from_slice_on(&off, &xs, n).unwrap();
        for i in 0..12 {
            z = if i % 2 == 0 { &z * 0.999 } else { &z + 0.01 };
        }
        assert_eq!(got, z.to_vec().unwrap());
        let before = ctx.jit().stats().coarsened;
        let y = Array::from_slice_on(&ctx, &values(n, 21, 0.0, 1.0), n).unwrap();
        (&y * 2.0 + 1.0).eval().unwrap();
        assert_eq!(ctx.jit().stats().coarsened, before, "a streaming kernel keeps one element per invocation");
        // A light kernel on a grid of fewer waves than a bandwidth-bound one has takes two.
        let m = 50_000;
        let before = ctx.jit().stats().coarsened;
        let w = Array::from_slice_on(&ctx, &values(m, 22, 0.0, 1.0), m).unwrap();
        let got = (&w * 2.0 + 1.0).to_vec().unwrap();
        assert_eq!(ctx.jit().stats().coarsened, before + 1);
        let off = Array::from_slice_on(&context(Coarsen::Off), &values(m, 22, 0.0, 1.0), m).unwrap();
        assert_eq!(got, (&off * 2.0 + 1.0).to_vec().unwrap());
        // Below the waves a launch needs, nothing is coarsened.
        let small = Array::<f64>::from_slice_on(&ctx, &xs[..1000], 1000).unwrap();
        let before = ctx.jit().stats().coarsened;
        let mut z = small.clone();
        for i in 0..12 {
            z = if i % 2 == 0 { &z * 0.999 } else { &z + 0.01 };
        }
        z.eval().unwrap();
        assert_eq!(ctx.jit().stats().coarsened, before);
    }

    /// A device of the RTX 3090's numbers (COST-MODEL §1, REPLAY.md §2.1 `3090 cuda`), 82 units of 1536 resident threads, auto coarsening.
    fn model_context() -> Context {
        let cost = CostModel::new(787.5, 27_736.0, 30.0, Some(53.0));
        let mut params = luma_core::DeviceParams::from_cost(&cost, 1590.0);
        params.units = Some(82);
        params.l2_bytes = Some(6 << 20);
        params.gather_factor = Some(12.0);
        let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false).device_params(params), |tuning| {
            tuning.coarsen = Coarsen::Auto;
            tuning.vector = VectorMode::Off;
            tuning.compute_units = 82;
            tuning.resident_threads_per_unit = 1536;
        })
        .unwrap();
        // The decisions are read from the launches an `eval` makes: where the device is shared with the other tests of the process (wgpu's is
        // one queue) a busy one postpones the `eval`, and its launch is made after the call that is looked at.
        ctx.set_assume_idle(true);
        ctx
    }

    /// The label of the coarsening the launches of `program` ran with.
    fn coarsening_of(ctx: &Context, program: impl FnOnce()) -> Vec<String> {
        ctx.jit().start_decisions();
        program();
        ctx.jit().stop_decisions().into_iter().filter(|d| d.chosen.starts_with("coarsen")).map(|d| d.chosen.into_owned()).collect()
    }

    #[test]
    fn the_model_moves_a_chain_of_double_floats_off_the_incumbents_one_element_only_where_it_wins_by_the_margin() {
        let ctx = model_context();
        let double_chain = |n: usize| {
            let xs: Vec<f64> = values(n, 20, 0.5, 1.5).into_iter().map(f64::from).collect();
            let x = Array::<f64>::from_slice_on(&ctx, &xs, n).unwrap();
            let mut z = x;
            for i in 0..16 {
                z = if i % 2 == 0 { &z * 0.999 } else { &z + 0.01 };
            }
            z.eval().unwrap();
        };
        // Nothing is known of the invocations of a program until a kernel of it has been built: the first launch is the incumbent's, the
        // kernel it builds is counted, and the next launch is challenged.
        assert_eq!(coarsening_of(&ctx, || double_chain(1 << 20)), ["coarsen 1"]);
        // 2^20 elements are 8.3 waves of the 3090: under the incumbent's 16, so it runs one element per invocation, 3-4 times slower
        // than eight (REPLAY.md §3.5).
        assert_eq!(coarsening_of(&ctx, || double_chain(1 << 20)), ["coarsen 8"]);
        // Under the incumbent's own gate of 4 waves nothing is coarsened, and from 16 waves the incumbent already takes 8.
        assert_eq!(coarsening_of(&ctx, || double_chain(1 << 18)), ["coarsen 1"]);
        assert_eq!(coarsening_of(&ctx, || double_chain(1 << 22)), ["coarsen 8"]);
        // A light f32 kernel keeps the incumbent's two: the model's estimate of the alternatives is inside the margin.
        let light = coarsening_of(&ctx, || {
            let n = 1 << 20;
            let y = Array::from_slice_on(&ctx, &values(n, 21, 0.0, 1.0), n).unwrap();
            (&y * 2.0 + 1.0).eval().unwrap();
        });
        assert_eq!(light, ["coarsen 2"]);
        // Scalars read by the dozen are uniform loads, not per-invocation arithmetic: 48 rounds of four operations on as many constants
        // (`jit/fusion/wide_scalars` ran the same with 1 and 8 elements per invocation) keep the incumbent's one at every launch.
        let wide = coarsening_of(&ctx, || {
            let n = 1 << 20;
            let x = Array::from_slice_on(&ctx, &values(n, 23, 0.0, 1.0), n).unwrap();
            for _ in 0..3 {
                let mut a = x.clone();
                for r in 0..48 {
                    a = (&a * (0.9 + 0.001 * r as f32) + 0.01 * r as f32).abs().minimum(3.0 + r as f32);
                }
                a.eval().unwrap();
            }
        });
        assert!(wide.len() >= 2 && wide.iter().all(|label| label == "coarsen 1"), "{wide:?}");
    }

    #[test]
    fn a_first_call_runs_the_incumbents_kernel_whatever_an_earlier_process_counted() {
        // The model looks at a program once the kernel of the incumbent rule is acquired (K7: the first call of a program is its
        // acquisition), also where an earlier process left the program's per-invocation work in the kernel cache.
        let process = || {
            let ctx = model_context();
            let n = 1 << 20;
            let xs: Vec<f64> = values(n, 25, 0.5, 1.5).into_iter().map(f64::from).collect();
            let chain = || {
                let mut z = Array::<f64>::from_slice_on(&ctx, &xs, n).unwrap();
                for i in 0..16 {
                    z = if i % 2 == 0 { &z * 0.999 } else { &z + 0.01 };
                }
                z.eval().unwrap();
            };
            (coarsening_of(&ctx, chain), coarsening_of(&ctx, chain))
        };
        for run in 0..2 {
            let (first, second) = process();
            assert_eq!((first, second), (vec!["coarsen 1".to_owned()], vec!["coarsen 8".to_owned()]), "process {run}");
        }
    }

    #[test]
    fn only_the_kernel_of_one_element_per_invocation_is_counted() {
        // `ops_inv` is counted from the kernel the incumbent builds where that is the one with one element per invocation: a coarsened
        // kernel writes the program out once per element, and walking it was most of a first call's cost on a backend that generates it.
        let counted = |count: u8| {
            let ctx = context(Coarsen::Fixed(count));
            let n = 4096;
            let xs: Vec<f64> = values(n, 24, 0.5, 1.5).into_iter().map(f64::from).collect();
            let mut z = Array::<f64>::from_slice_on(&ctx, &xs, n).unwrap();
            for i in 0..8 {
                z = if i % 2 == 0 { &z * (0.999 - 0.01 * i as f64) } else { &z + 0.01 * i as f64 };
            }
            z.eval().unwrap();
            let known = crate::gpu::lock(&ctx.jit().k3.programs);
            known.values().filter_map(|known| known.inv).collect::<Vec<_>>()
        };
        let one = counted(1);
        assert_eq!(one.len(), 1, "{one:?}");
        assert!(one[0].wide >= 8.0 && one[0].narrow >= 1.0, "{one:?}");
        for count in [2, 4, 8] {
            assert!(counted(count).is_empty(), "{count} elements per invocation");
        }
    }

    #[test]
    fn the_planner_keeps_one_element_per_invocation_where_it_cannot_do_more() {
        let ctx = context(Coarsen::Fixed(4));
        let x = Array::from_slice_on(&ctx, &values(1000, 15, -1.0, 1.0), 1000).unwrap();
        // A `bool` result is written by words: one invocation per word, never coarsened.
        let before = ctx.jit().stats().coarsened;
        let mask = x.gt(0.0);
        mask.eval().unwrap();
        assert_eq!(ctx.jit().stats().coarsened, before);
        let off = context(Coarsen::Off);
        let y = Array::from_slice_on(&off, &values(1000, 15, -1.0, 1.0), 1000).unwrap();
        (&y + 1.0).eval().unwrap();
        assert_eq!(off.jit().stats().coarsened, 0);
    }

    fn vector_context(mode: VectorMode, coarsen: Coarsen) -> Context {
        let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
            tuning.coarsen = coarsen;
            tuning.vector = mode;
        })
        .unwrap();
        ctx.set_cost_model(CostModel::TEST);
        ctx
    }

    /// Runs `program` on a context without the vector variant and on ones that force it with every count of groups per invocation:
    /// the bits must be those of the scalar kernel. `expect`: whether some launch must have been vectorized.
    fn same_bits_vector(expect: bool, program: impl Fn(&Context) -> Vec<Vec<u64>>) {
        let scalar = vector_context(VectorMode::Off, Coarsen::Fixed(1));
        let want = program(&scalar);
        assert_eq!(scalar.jit().stats().vectorized, 0);
        for count in [1u8, 2, 4] {
            let ctx = vector_context(VectorMode::Force, Coarsen::Fixed(count));
            let got = program(&ctx);
            if expect {
                assert!(ctx.jit().stats().vectorized > 0, "no launch ran the vector variant ({count} groups per invocation)");
            } else {
                assert_eq!(ctx.jit().stats().vectorized, 0, "an ineligible launch ran the vector variant");
            }
            assert_eq!(got, want, "{count} groups of 4 per invocation");
        }
    }

    #[test]
    fn vector_variant_is_bit_identical() {
        for n in [4usize, 8, 64, 68, 256, 1000, 4096, 70_000] {
            same_bits_vector(true, |ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 1, -2.0, 2.0), n).unwrap();
                let y = Array::from_slice_on(ctx, &values(n, 2, 0.5, 3.0), n).unwrap();
                let saxpy = &x * 2.5 + &y;
                let chain = (&x * &y + 1.0).sqrt() - (&x * 0.5).exp() / &y;
                let pick = select(&x.gt(0.0), &x, &(&y - 1.0));
                let a = Array::from_slice_on(ctx, &ints(n, 9), n).unwrap();
                let b = Array::from_slice_on(ctx, &ints(n, 10), n).unwrap();
                let r = (&a * 3 + &b) ^ &a;
                let u = Array::from_slice_on(ctx, &ints(n, 11).into_iter().map(|v| v as u32).collect::<Vec<_>>(), n).unwrap();
                let w = (&u * 2654435761u32) ^ (&u + 7u32);
                vec![
                    f32_bits(&saxpy),
                    f32_bits(&chain),
                    f32_bits(&pick),
                    r.to_vec().unwrap().into_iter().map(|v| v as u32 as u64).collect(),
                    w.to_vec().unwrap().into_iter().map(u64::from).collect(),
                ]
            });
        }
    }

    #[test]
    fn vector_variant_writes_several_outputs_and_in_place() {
        for n in [4usize, 12, 1000, 5000] {
            same_bits_vector(true, |ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 7, -1.0, 1.0), n).unwrap();
                let y = Array::from_slice_on(ctx, &values(n, 8, 0.1, 1.0), n).unwrap();
                let common = (&x * &x + &y).sqrt();
                let (a, b, c) = (&common * &x, &common / &y, select(&x.gt(0.0), &common, &(&y - 1.0)));
                eval_all(&[&a, &b, &c]).unwrap();
                let mut z = Array::from_slice_on(ctx, &values(n, 13, -1.0, 1.0), n).unwrap();
                z += &(&y * 2.0);
                z *= &(&y + 3.0);
                vec![f32_bits(&a), f32_bits(&b), f32_bits(&c), f32_bits(&z)]
            });
        }
    }

    #[test]
    fn vector_falls_back_when_ineligible() {
        // A length that is not a multiple of 4.
        for n in [1usize, 3, 7, 1001] {
            same_bits_vector(false, |ctx| {
                let x = Array::from_slice_on(ctx, &values(n, 1, -2.0, 2.0), n).unwrap();
                vec![f32_bits(&(&x * 2.5 + 1.0))]
            });
        }
        // A shift or a view of an input, a `bool` result, `f64` arrays.
        let n = 1000;
        same_bits_vector(false, |ctx| {
            let x = Array::from_slice_on(ctx, &values(n, 3, -1.0, 1.0), n).unwrap();
            vec![f32_bits(&(x.shift(1) + &x * 2.0))]
        });
        same_bits_vector(false, |ctx| {
            let x = Array::from_slice_on(ctx, &values(n, 3, -1.0, 1.0), n).unwrap();
            vec![x.gt(0.0).to_vec().unwrap().into_iter().map(u64::from).collect()]
        });
        same_bits_vector(false, |ctx| {
            let xs: Vec<f64> = values(n, 4, 0.5, 1.5).into_iter().map(f64::from).collect();
            let x = Array::<f64>::from_slice_on(ctx, &xs, n).unwrap();
            vec![(&x * 0.999 + 0.01).to_vec().unwrap().into_iter().map(f64::to_bits).collect()]
        });
    }

    #[test]
    fn vector_respects_offsets() {
        // Inputs that were evaluated from windows of another array (a copy bound at its own start) and results of earlier vector launches.
        for n in [8usize, 1000, 4096] {
            same_bits_vector(true, |ctx| {
                let big = Array::from_slice_on(ctx, &values(n + 12, 31, -1.0, 1.0), n + 12).unwrap();
                let window = big.slice(0, 4..n + 4).copy();
                window.eval().unwrap();
                let other = (&window * 2.0).copy();
                other.eval().unwrap();
                vec![f32_bits(&(&window + &other * 0.5))]
            });
        }
    }

    #[test]
    fn vector_groups_count_matches_launch() {
        let wg = 256usize;
        for count in [1u8, 2, 4] {
            let per = wg * 4 * usize::from(count);
            for n in [per - 4, per, per + 4, 2 * per - 4, 2 * per, 2 * per + 4, 5 * per + 8] {
                let ctx = vector_context(VectorMode::Force, Coarsen::Fixed(count));
                let off = vector_context(VectorMode::Off, Coarsen::Off);
                let make = |c: &Context| {
                    let x = Array::from_slice_on(c, &values(n, 5, -1.0, 1.0), n).unwrap();
                    f32_bits(&(&x * 3.0 - 1.0))
                };
                assert_eq!(make(&ctx), make(&off), "n {n}, {count} groups");
            }
        }
    }
}
