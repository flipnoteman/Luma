//! The radix sort driver: candidate selection, the count/scan/scatter passes and the single sweep.

use crate::jit;
use crate::array::{Failure, Storage};
use crate::builtin::Builtin;
use crate::context::{Context, RawArg, Scratch};
use crate::error::LumaError;
use crate::gpu_type::ElemLayout;
use crate::jit::Node;
use crate::jit::structured::boundary::{dim, SortAttrs, SortParams, SortPayload, SortStage};
use crate::jit::structured::explore::Elem;
use crate::jit::structured::strategy::{
    admit_one,
    Boundary,
    BoundaryAttrs,
    FamilyTag,
    first_candidate,
    has_caps_for,
    note,
    Params,
    StrategyId,
};
use crate::ops::{fold_workgroups, launch_1d, Outcome};
use crate::scan::{add_operator, Bound, Lines};
use luma_core::Buffer;
use std::panic::Location;
use std::sync::Arc;
use super::{COUNT_TILES, DIGIT_BITS, DIGITS, KeyTransform, PayloadKind, WORKGROUP};
use super::kernels::{HIST_PER_THREAD, RadixKind, RadixPass, sweep_bytes, SWEEP_HEADER};
use super::scatter::use_ballots;

/// What a sort computes.
#[derive(Clone, Copy)]
pub(crate) struct Spec {
    pub(crate) transform: KeyTransform,
    pub(crate) descending: bool,
    /// Low bits of the transformed key that order the keys (1 to 32); higher bits are ignored.
    pub(crate) key_bits: u32,
    /// Whether the sorted keys are wanted (an argsort wants the payload only).
    pub(crate) want_keys: bool,
}

/// The payload that travels with the keys.
#[derive(Clone, Copy)]
pub(crate) enum Payload<'a> {
    None,
    /// The flat index of every key.
    Index,
    /// The words of this storage (as many as keys).
    Buffer(&'a Storage),
}

/// The sorted keys and payload; each is `None` if not asked for.
pub(crate) struct Sorted {
    pub(crate) keys: Option<Arc<Storage>>,
    pub(crate) payload: Option<Arc<Storage>>,
}

/// The keys of a sort.
#[derive(Clone, Copy)]
pub(crate) enum Keys<'a> {
    /// The words of this storage.
    Ready(&'a Storage),
    /// The lazy expression behind this node, `u32`, `i32` or `f32`: the first pass computes the
    /// keys itself instead of reading them from a buffer (twice, by the counting and the
    /// scattering kernel; evaluating them into a buffer first costs a write and a read, more than
    /// recomputing an elementwise expression). Evaluated first if it cannot be fused: see
    /// `jit::radix_pass`.
    Pending(&'a Arc<Node>),
}

impl Keys<'_> {
    fn len(&self) -> usize {
        match self {
            Keys::Ready(storage) => storage.len(),
            Keys::Pending(node) => node.len(),
        }
    }
}

/// The boundary of the selection at the entry of a sort of `len` elements, and the host path's parameters if the registry has it
/// apply (it may still decline: `try_*` answers `None` and the sort goes on to the radix kernels).
pub(super) fn host_candidate(ctx: &Context, op: &'static str, location: &'static Location<'static>, len: usize, errored: bool) -> Option<(Boundary<'static>, Params)> {
    if !has_caps_for(ctx, FamilyTag::Sort, StrategyId::SORT_HOST) {
        return None;
    }
    let boundary = Boundary::new(
        FamilyTag::Sort,
        op,
        location,
        [dim(len), 1, 1, 0],
        BoundaryAttrs::Sort(SortAttrs { stage: SortStage::Entry, payload: SortPayload::None, errored, value4: false, key_bits: 32, len: len as u64 }),
    );
    let params = admit_one(ctx, &boundary, StrategyId::SORT_HOST)?;
    Some((boundary, params))
}

/// Records the stable LSD radix sort of the `u32` words of `keys` (see [`Spec`]), carrying
/// `payload`. `keys` is read as is by the first pass, through `spec.transform`.
pub(crate) fn radix_sort(ctx: &Context, keys: Keys<'_>, payload: Payload<'_>, spec: Spec) -> Outcome<Sorted> {
    let n = keys.len();
    let too_large = || LumaError::DimensionTooLarge { shape: [n, 1, 1, 1] };
    let n32 = u32::try_from(n).map_err(|_| too_large())?;
    let boundary = Boundary::new(
        FamilyTag::Sort,
        "sort",
        Location::caller(),
        [n32, 1, 1, 0],
        BoundaryAttrs::Sort(SortAttrs {
            stage: SortStage::Radix,
            payload: match payload {
                Payload::None => SortPayload::None,
                Payload::Index => SortPayload::Index,
                Payload::Buffer(_) => SortPayload::Buffer,
            },
            errored: false,
            value4: false,
            key_bits: spec.key_bits.clamp(1, 32) as u8,
            len: n as u64,
        }),
    );
    let (chosen, params) = first_candidate(ctx, &boundary).expect("the count/scan/scatter radix sort always fits");
    note(ctx, &boundary, chosen, &params, &[]);
    let explorer = &ctx.jit().explorer;
    let Some(run) = explorer.boundary(ctx, &boundary, chosen, Elem::Words) else { return radix_body(ctx, keys, payload, spec, n32, chosen, params) };
    // Measured selection (W4-U7): the body is timed, and one execution in a few runs a rival after it into outputs of its own. Every
    // strategy of the stage computes the same words (a stable sort), so the comparison is bitwise.
    let sorted = radix_body(ctx, keys, payload, spec, n32, chosen, params);
    let words = |sorted: &Sorted| [sorted.keys.clone(), sorted.payload.clone()].into_iter().flatten().collect::<Vec<_>>();
    explorer.finish_boundary(
        ctx,
        &boundary,
        run,
        chosen,
        sorted.is_ok(),
        || sorted.as_ref().ok().map(words),
        |id, params| radix_body(ctx, keys, payload, spec, n32, id, params).ok().as_ref().map(words),
    );
    sorted
}

/// The body of [`radix_sort`] for the strategy `chosen`.
#[inline(always)]
fn radix_body(ctx: &Context, keys: Keys<'_>, payload: Payload<'_>, spec: Spec, n32: u32, chosen: StrategyId, params: Params) -> Outcome<Sorted> {
    let n = n32 as usize;
    let Params::Sort(params) = params else { unreachable!("a sort strategy runs with sort parameters") };
    if chosen == StrategyId::SORT_RADIX_SWEEP {
        return radix_sweep(ctx, keys, payload, spec, n32, params);
    }
    let ballot = chosen == StrategyId::SORT_RADIX_BALLOTS;
    let tiles = n32.div_ceil(params.tile);
    let passes = params.passes;
    let bytes = n as u64 * 4;
    // The counts of a digit are `cstride` words, a whole number of the `vec4`s a counting
    // workgroup writes; the words past `tiles` stay zero.
    let count_groups = tiles.div_ceil(COUNT_TILES);
    let cstride = count_groups * COUNT_TILES;
    let count_words = u64::from(DIGITS) * u64::from(cstride);
    let count_bytes = count_words * 4;

    // The buffer the first pass reads: unless the keys are fused into it, as soon as the count
    // kernel finds they cannot be.
    let mut key_pin = match keys {
        Keys::Ready(storage) => Some(storage.pin_single()?),
        Keys::Pending(_) => {
            if bytes > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a sort of an array split over several buffers").into());
            }
            None
        }
    };
    let input_pay = match payload {
        Payload::Buffer(storage) => Some(storage.pin_single()?),
        _ => None,
    };
    let first_kind = match payload {
        Payload::None => PayloadKind::None,
        Payload::Index => PayloadKind::Index,
        Payload::Buffer(_) => PayloadKind::Buffer,
    };
    let out_keys = spec.want_keys.then(|| Arc::new(Storage::new(ctx, n, ElemLayout::plain(4))));
    let out_pay = (first_kind != PayloadKind::None).then(|| Arc::new(Storage::new(ctx, n, ElemLayout::plain(4))));
    let out_keys_pin = out_keys.as_ref().map(|storage| storage.pin_single()).transpose()?;
    let out_pay_pin = out_pay.as_ref().map(|storage| storage.pin_single()).transpose()?;

    let operator = add_operator(ctx)?;
    let mut lines = Lines::words(ctx, operator);
    let mut scratch = Scratch::new(ctx);
    let counts = scratch.take(count_bytes)?;
    let scanned = scratch.take(count_bytes)?;
    // The results of the passes before the last alternate between two buffers.
    let mids = passes.saturating_sub(1).min(2) as usize;
    let mid_keys = (0..mids).map(|_| scratch.take(bytes)).collect::<std::result::Result<Vec<Buffer>, LumaError>>()?;
    let mid_pay = if first_kind == PayloadKind::None {
        Vec::new()
    } else {
        (0..mids).map(|_| scratch.take(bytes)).collect::<std::result::Result<Vec<Buffer>, LumaError>>()?
    };
    let params = [n32, tiles, cstride];
    let groups = fold_workgroups(ctx, tiles)?;
    let count_grid = fold_workgroups(ctx, count_groups)?;
    // Whether the first pass computes the keys (set by its count kernel).
    let mut fused = false;

    for pass in 0..passes {
        let (first, last) = (pass == 0, pass + 1 == passes);
        let shift = (pass * DIGIT_BITS) as u8;
        let src_pay = if first { input_pay.as_ref().map(|pin| pin.buffer()) } else { mid_pay.get((pass as usize - 1) % 2) };
        let dst_keys = if last { out_keys_pin.as_ref().map(|pin| pin.buffer()) } else { Some(&mid_keys[pass as usize % 2]) };
        let dst_pay = if last { out_pay_pin.as_ref().map(|pin| pin.buffer()) } else { mid_pay.get(pass as usize % 2) };
        let kind = if first { first_kind } else if first_kind == PayloadKind::None { PayloadKind::None } else { PayloadKind::Buffer };
        // The transform and the direction only matter where keys are read from or written to
        // the user's side.
        let (transform, descending) = if first || last { (spec.transform, spec.descending) } else { (KeyTransform::Identity, false) };
        let count_pass = RadixPass { kind: RadixKind::Count { ballot }, shift, transform, descending };

        let store_keys = dst_keys.is_some();
        let scatter_pass = RadixPass { kind: RadixKind::Scatter { last, store_keys, payload: kind, ballot }, shift, transform, descending };
        let mut writes = Vec::with_capacity(2);
        if let Some(buffer) = dst_keys {
            writes.push(RawArg::write(buffer, bytes));
        }
        if kind != PayloadKind::None {
            writes.push(RawArg::write(dst_pay.expect("a payload sort has payload buffers"), bytes));
        }
        let mut reads = Vec::with_capacity(2);
        if kind == PayloadKind::Buffer {
            reads.push(RawArg::read(src_pay.expect("a payload sort has payload buffers"), bytes));
        }
        reads.push(RawArg::read(&scanned, count_bytes));
        let count_args = [RawArg::write(&counts, count_bytes)];
        if let (true, Keys::Pending(node)) = (first, keys) {
            // One decision for both kernels of the pass: the scatter binds more buffers, so
            // fusing into the count kernel alone could strand the scatter.
            let bindings = writes.len() + reads.len();
            fused = jit::radix_pass(ctx, node, count_pass, params, count_grid, &count_args, &[], bindings)?;
            if !fused {
                key_pin = Some(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?.pin_single()?);
            }
        }
        if !(first && fused) {
            let src_keys = if first { key_pin.as_ref().expect("the first pass has keys").buffer() } else { &mid_keys[(pass as usize - 1) % 2] };
            let count = ctx.builtin(Builtin::Radix { pass: count_pass, first }, "u32")?;
            ctx.launch(&count, count_grid, [n32, 1, 1], &[count_args[0], RawArg::read(src_keys, bytes), RawArg::Uniform(bytemuck::bytes_of(&params))])?;
        }
        lines
            .scan(Bound { buffer: &counts, bytes: count_bytes }, count_words as u32, 1, 1, Bound { buffer: &scanned, bytes: count_bytes })?;

        if let (true, Keys::Pending(node), true) = (first, keys, fused) {
            if jit::radix_pass(ctx, node, scatter_pass, params, groups, &writes, &reads, writes.len() + reads.len())? {
                continue;
            }
            // Evaluated by someone else since the count kernel fused it: the counts stay valid,
            // so the buffer kernel scatters.
            key_pin = Some(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?.pin_single()?);
        }
        let src_keys = if first { key_pin.as_ref().expect("the first pass has keys").buffer() } else { &mid_keys[(pass as usize - 1) % 2] };
        let mut args = writes;
        args.push(RawArg::read(src_keys, bytes));
        args.extend(reads);
        args.push(RawArg::Uniform(bytemuck::bytes_of(&params)));
        let scatter = ctx.builtin(Builtin::Radix { pass: scatter_pass, first }, "u32")?;
        ctx.launch(&scatter, groups, [n32, 1, 1], &args)?;
    }
    drop((lines, scratch));
    Ok(Sorted { keys: out_keys, payload: out_pay })
}

/// Whether a sort runs as the single sweep (see [`radix_sweep`]): the device orders memory
/// across workgroups (the look-back of the scan needs the same), ranks with ballots, and every
/// count fits the 30 bits of a status word.
pub(crate) fn use_sweep(ctx: &Context, n: u32) -> bool {
    let tuning = ctx.tuning();
    tuning.lookback_scan && use_ballots(tuning) && sweep_bytes(16) <= tuning.workgroup_storage && n < 1 << 30
}

/// The sort as CUB's onesweep does it (Adinets and Merrill 2022): one pass over the keys counts
/// the digits of every radix pass ([`RadixKind::Histogram`]), then each pass is one kernel
/// ([`RadixKind::Sweep`]) that ranks its tile of keys, finds where the tile's keys of every
/// digit go from the statuses of the tiles before it (decoupled look-back: a tile publishes its
/// counts, then walks back over the earlier tiles' until one has the inclusive prefix) and
/// scatters. That is `2 + digits` reads or writes of the keys per element less than the three
/// kernels per pass of [`radix_sort`]'s other path (count, scan of the counts, scatter).
///
/// The work buffer holds, in words: the counters of the digits of every pass (written by the
/// histogram, read by the sweeps), the ticket counters of the passes, and the statuses, `tiles *
/// 256` words per pass. It is zeroed by one launch ahead of the kernels.
fn radix_sweep(ctx: &Context, keys: Keys<'_>, payload: Payload<'_>, spec: Spec, n32: u32, params: SortParams) -> Outcome<Sorted> {
    let n = n32 as usize;
    let per_thread = params.per_thread;
    let tiles = n32.div_ceil(params.tile);
    let passes = params.passes;
    let bytes = n as u64 * 4;
    let work_words = u64::from(SWEEP_HEADER) + u64::from(passes) * u64::from(tiles) * u64::from(DIGITS);
    let work_bytes = work_words * 4;
    let hist_groups = n32.div_ceil(WORKGROUP * HIST_PER_THREAD).min(ctx.tuning().compute_units.max(1) * 4).max(1);

    let mut key_pin = match keys {
        Keys::Ready(storage) => Some(storage.pin_single()?),
        Keys::Pending(_) => {
            if bytes > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a sort of an array split over several buffers").into());
            }
            None
        }
    };
    let input_pay = match payload {
        Payload::Buffer(storage) => Some(storage.pin_single()?),
        _ => None,
    };
    let first_kind = match payload {
        Payload::None => PayloadKind::None,
        Payload::Index => PayloadKind::Index,
        Payload::Buffer(_) => PayloadKind::Buffer,
    };
    let out_keys = spec.want_keys.then(|| Arc::new(Storage::new(ctx, n, ElemLayout::plain(4))));
    let out_pay = (first_kind != PayloadKind::None).then(|| Arc::new(Storage::new(ctx, n, ElemLayout::plain(4))));
    let out_keys_pin = out_keys.as_ref().map(|storage| storage.pin_single()).transpose()?;
    let out_pay_pin = out_pay.as_ref().map(|storage| storage.pin_single()).transpose()?;

    let mut scratch = Scratch::new(ctx);
    let work = scratch.take(work_bytes)?;
    let mids = passes.saturating_sub(1).min(2) as usize;
    let mid_keys = (0..mids).map(|_| scratch.take(bytes)).collect::<std::result::Result<Vec<Buffer>, LumaError>>()?;
    let mid_pay = if first_kind == PayloadKind::None {
        Vec::new()
    } else {
        (0..mids).map(|_| scratch.take(bytes)).collect::<std::result::Result<Vec<Buffer>, LumaError>>()?
    };
    let zero = ctx.builtin(Builtin::Fill, "u32")?;
    let zeroed = u32::try_from(work_words).map_err(|_| LumaError::DimensionTooLarge { shape: [n, 1, 1, 1] })?;
    launch_1d(ctx, &zero, zeroed, &[RawArg::write(&work, work_bytes), RawArg::Uniform(bytemuck::bytes_of(&0u32))])?;

    let groups = fold_workgroups(ctx, tiles)?;
    let hist_grid = fold_workgroups(ctx, hist_groups)?;
    let hist_params = [n32, hist_groups, 0];
    let hist_pass = RadixPass { kind: RadixKind::Histogram { digits: passes as u8 }, shift: 0, transform: spec.transform, descending: spec.descending };
    let hist_writes = [RawArg::write(&work, work_bytes)];
    // Whether the first pass computes the keys (decided by the histogram kernel).
    let mut fused = false;
    let worst_bindings = 4;
    if let Keys::Pending(node) = keys {
        fused = jit::radix_pass(ctx, node, hist_pass, hist_params, hist_grid, &hist_writes, &[], worst_bindings)?;
        if !fused {
            key_pin = Some(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?.pin_single()?);
        }
    }
    if !fused {
        let src_keys = key_pin.as_ref().expect("the first pass has keys").buffer();
        let hist = ctx.builtin(Builtin::Radix { pass: hist_pass, first: true }, "u32")?;
        ctx.launch(&hist, hist_grid, [n32, 1, 1], &[hist_writes[0], RawArg::read(src_keys, bytes), RawArg::Uniform(bytemuck::bytes_of(&hist_params))])?;
    }

    for pass in 0..passes {
        let (first, last) = (pass == 0, pass + 1 == passes);
        let shift = (pass * DIGIT_BITS) as u8;
        let src_pay = if first { input_pay.as_ref().map(|pin| pin.buffer()) } else { mid_pay.get((pass as usize - 1) % 2) };
        let dst_keys = if last { out_keys_pin.as_ref().map(|pin| pin.buffer()) } else { Some(&mid_keys[pass as usize % 2]) };
        let dst_pay = if last { out_pay_pin.as_ref().map(|pin| pin.buffer()) } else { mid_pay.get(pass as usize % 2) };
        let kind = if first { first_kind } else if first_kind == PayloadKind::None { PayloadKind::None } else { PayloadKind::Buffer };
        let (transform, descending) = if first || last { (spec.transform, spec.descending) } else { (KeyTransform::Identity, false) };
        let store_keys = dst_keys.is_some();
        let sweep_pass = RadixPass { kind: RadixKind::Sweep { last, store_keys, payload: kind, per_thread: per_thread as u8 }, shift, transform, descending };
        let params = [n32, tiles, SWEEP_HEADER + pass * tiles * DIGITS];
        let mut writes = Vec::with_capacity(3);
        if let Some(buffer) = dst_keys {
            writes.push(RawArg::write(buffer, bytes));
        }
        if kind != PayloadKind::None {
            writes.push(RawArg::write(dst_pay.expect("a payload sort has payload buffers"), bytes));
        }
        writes.push(RawArg::write(&work, work_bytes));
        let mut reads = Vec::with_capacity(1);
        if kind == PayloadKind::Buffer {
            reads.push(RawArg::read(src_pay.expect("a payload sort has payload buffers"), bytes));
        }
        if let (true, Keys::Pending(node), true) = (first, keys, fused) {
            if jit::radix_pass(ctx, node, sweep_pass, params, groups, &writes, &reads, worst_bindings)? {
                continue;
            }
            // Evaluated by someone else since the histogram kernel fused it: the counts stay
            // valid, so the buffer kernel sweeps.
            key_pin = Some(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?.pin_single()?);
        }
        let src_keys = if first { key_pin.as_ref().expect("the first pass has keys").buffer() } else { &mid_keys[(pass as usize - 1) % 2] };
        let mut args = writes;
        args.push(RawArg::read(src_keys, bytes));
        args.extend(reads);
        args.push(RawArg::Uniform(bytemuck::bytes_of(&params)));
        let sweep = ctx.builtin(Builtin::Radix { pass: sweep_pass, first }, "u32")?;
        ctx.launch(&sweep, groups, [n32, 1, 1], &args)?;
    }
    drop(scratch);
    Ok(Sorted { keys: out_keys, payload: out_pay })
}
