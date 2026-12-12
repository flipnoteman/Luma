//! Lineage: what a store kernel computed a segment from, so that a segment pushed off the device
//! can be recomputed at device bandwidth instead of being read back over the transfer link.
//!
//! A segment gets a [`Lineage`] when [`super::launch::run_store`] makes it: the kernel, its
//! scalars and the inputs it read. While the segment is resident the lineage holds its inputs
//! weakly, so it extends no lifetime. When the pager evicts the segment by lineage (see
//! `Context::evict_one`) the inputs become strong, and the next pin runs the kernel again into a
//! new buffer (see `Segment::pin`). The recomputation is bit-identical: it is the same kernel on
//! the same input values.
//!
//! A store makes a lineage and nothing else: one box, with the key the launch is done with, and a note
//! of what each input was (a weak reference, the count of writes announced to its segment, its write
//! generation). The segment does not tell its inputs and no list is touched; the eviction does that
//! when it first considers the segment (see `Segment::lineage_candidate`), which most segments never
//! reach.
//!
//! What keeps the input values the lineage describes (the rules of `gpu::pager`):
//! - every write announcement of a segment ([`Segment::epoch`]) that has a lineage over it counts, and a
//!   lineage whose input counts more than it noted is out of date for good: it is not used to evict,
//!   and dropped when the eviction looks at it;
//! - once the eviction considers a segment, the input segments list it (their *dependents*) and the
//!   notes are checked again: a write to an input then either comes after the listing and finds the
//!   dependent, or comes before it and is seen by the check;
//! - a may-write pin of an input first recomputes the dependents that are evicted by lineage, then
//!   drops the lineage of **every** dependent listed (an evicted one is always listed: it holds its
//!   inputs, and was listed first);
//! - the lineage stores the write generation of each input ([`Readers::generation`]) and is not
//!   used to evict once it changed: a second guard, for a write that did not go through a pin.
//!
//! [`Readers::generation`]: super::readers::Readers::generation
//! [`Segment::epoch`]: crate::gpu::pager::Segment::epoch

use std::sync::{Arc, Weak};

use luma_core::Buffer;

use crate::array::Storage;
use crate::context::{Context, RawArg};
use crate::error::LumaError;
use crate::kernel::KernelCore;
use crate::ops::{fold_workgroups, len_u32};

use super::cost::{kernel_ns, op_weight};
use super::launch::{params, pin_inputs, InPin};
use super::program::{FusedKey, Instr, Span, Tail};
use super::{ElemTy, params::Parameterized, codegen::Tile, staging::Staging};

/// Bytes per nanosecond (12 GB/s) at which a readback or an upload is assumed to move data where the device's transfer lanes were
/// not measured (every backend but CUDA, or a calibration that was off or failed): a conservative constant (PCIe 3.0 x16 reaches
/// 12-13 GB/s pinned, 25 GB/s on 4.0). Where `MemoryModel.transfer` is present, [`transfer_ns`] uses its measured rates.
///
/// K9 replay (wave 5b-7, REPLAY-K9K11): on the wgpu devices the readback and the upload of a segment cost measurably less than these rates
/// say for the megabyte sizes (3080 Laptop, 16 MiB: 1.9 ms against 5.0 ms estimated at 5 and 10 GB/s), and the rule still picks the faster
/// side on every row from 16 KiB to 16 MiB (recomputing is the faster one there on both backends). The constant stays.
pub(crate) const TRANSFER_BYTES_PER_NS: f64 = 12.0;

/// The time to move `bytes` off the device and back: at the measured rates of the transfer lanes where the device has them, else at
/// [`TRANSFER_BYTES_PER_NS`] both ways, and the wait of the readback (`sync_ns`, H5).
fn transfer_ns(ctx: &Context, bytes: u64) -> f64 {
    let moving = match ctx.memory_model().and_then(|memory| memory.transfer) {
        Some(lanes) => bytes as f64 / lanes.d2h_gbs + bytes as f64 / lanes.h2d_gbs,
        None => 2.0 * bytes as f64 / TRANSFER_BYTES_PER_NS,
    };
    moving + ctx.sync_ns()
}

/// Bytes below which no lineage is kept, unless [`pays_below_floor`]: recomputing beats a transfer only when the transfer
/// ([`transfer_ns`]) outweighs a kernel launch, which is at least 2 us on
/// any device the cost model knows, so an output under 12 KiB never pays. Keeping lineage costs
/// host time on every store of a context under a budget, which a launch-bound loop of small
/// arrays would feel.
///
/// K9 replay (wave 5b-7, REPLAY-K9K11; 8 sizes from 1 KiB to 16 MiB, 4 kernel depths, forced `lineage:recompute|transfer`): on CUDA the readback is
/// faster below 16 KiB (1-9 us a segment on both GPUs) and ties at 16 KiB, which is where this floor is. On wgpu recomputing is faster at every size
/// measured, 15-22% on the 3080 Laptop and 46-52% on the 3090 at 1-4 KiB: the readback waits `sync_ns` (22-28 us there, 1.9-2.3 us on CUDA).
const MIN_BYTES: u64 = 16 << 10;

/// The model error of the lineage decision below the floor, nanoseconds: the 90th percentile of |d_est - d_meas| over the 36 clear pairs of
/// 1, 4 and 16 KiB segments (both GPUs, cuda and wgpu), with d the readback and upload minus the recompute of one eviction and d_est with the wait
/// of the readback in it ([`transfer_ns`]).
const BELOW_FLOOR_M_NS: f64 = 18_440.0;

/// Whether a segment under [`MIN_BYTES`] keeps its lineage on this device: the readback's wait outweighs a launch by more than the model's
/// error ([`BELOW_FLOOR_M_NS`]). 20-26 us on the wgpu devices measured, where recomputing wins (above); 0.2 us on CUDA, where the readback wins
/// by 1-9 us and the model, which prices a recompute at a launch without the host work of its pin and allocation, is not told apart from the
/// measurement: the floor stays there.
fn pays_below_floor(ctx: &Context) -> bool {
    ctx.sync_ns() - ctx.launch_ns() > BELOW_FLOOR_M_NS
}

/// What the lineage noted of one input when it was made.
#[derive(Clone)]
struct Read {
    /// The input, held weakly while the segment is resident.
    input: Weak<Storage>,
    /// [`Readers::generation`](super::readers::Readers::generation) of the input at record time.
    generation: u64,
    /// [`Segment::epoch`](crate::gpu::pager::Segment::epoch) of the input's segment at record time.
    epoch: u64,
}

/// The inputs of a store kernel: a few, kept inline, since a lineage is made for every store of a context under a budget and a
/// loop of small launches would pay an allocation per field.
type Reads = smallvec::SmallVec<[Read; 3]>;

/// The key of a plain store, as much of it as is not constant for the kind of store a lineage is made of (one output, no in-place
/// operand, `Tail::Store`), kept without the allocations a [`FusedKey`] holds: a store makes one of these for every output of a context under
/// a budget, and lets it go a long time after the launch, so that what it points to is allocated and freed in bursts. Unfolded into a
/// [`FusedKey`] when the segment is first evicted by lineage.
struct PlainKey {
    shape: u64,
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    input_tys: smallvec::SmallVec<[ElemTy; 12]>,
    scalar_tys: smallvec::SmallVec<[ElemTy; 12]>,
    output: u32,
    runs: bool,
    spans: Vec<Span>,
    tile: Option<Box<Tile>>,
    staging: Option<Box<Staging>>,
    guard: Option<u32>,
    params: Option<Arc<Parameterized>>,
    coarsen: u8,
    vec: u8,
}

impl PlainKey {
    /// Takes the parts of `key`; every field of the key is named, so that one added to it is a compile error here until it is carried.
    fn new(key: FusedKey) -> PlainKey {
        let FusedKey { shape, instrs, input_tys, scalar_tys, outputs, subs, tail, in_place, runs, spans, tile, staging, guard, params, coarsen, vec } = key;
        debug_assert!(matches!(tail, Tail::Store) && in_place.is_empty() && outputs.len() == 1);
        PlainKey {
            shape,
            instrs,
            subs,
            input_tys: smallvec::SmallVec::from_slice(&input_tys),
            scalar_tys: smallvec::SmallVec::from_slice(&scalar_tys),
            output: outputs[0],
            runs,
            spans,
            tile: tile.map(Box::new),
            staging: staging.map(Box::new),
            guard,
            params,
            coarsen,
            vec,
        }
    }

    fn into_key(self) -> FusedKey {
        FusedKey {
            shape: self.shape,
            instrs: self.instrs,
            input_tys: self.input_tys.to_vec(),
            scalar_tys: self.scalar_tys.to_vec(),
            outputs: vec![self.output],
            subs: self.subs,
            tail: Tail::Store,
            in_place: Vec::new(),
            runs: self.runs,
            spans: self.spans,
            tile: self.tile.map(|tile| *tile),
            staging: self.staging.map(|staging| *staging),
            guard: self.guard,
            params: self.params,
            coarsen: self.coarsen,
            vec: self.vec,
        }
    }
}

/// The key of the launch: the store's own until the segment is first evicted by lineage, shared from then on (a recomputation, and
/// every one after it, takes a reference to it).
enum Key {
    Own(PlainKey),
    Shared(Arc<FusedKey>),
    /// While [`Key::share`] moves the key.
    Moved,
}

impl Key {
    /// The instructions and sub-programs the program is made of.
    fn programs(&self) -> (&Arc<Vec<Instr>>, &Arc<Vec<Vec<Instr>>>) {
        match self {
            Key::Own(key) => (&key.instrs, &key.subs),
            Key::Shared(key) => (&key.instrs, &key.subs),
            Key::Moved => unreachable!("the key of a lineage is being shared"),
        }
    }

    fn share(&mut self) -> Arc<FusedKey> {
        let shared = match std::mem::replace(self, Key::Moved) {
            Key::Own(key) => Arc::new(key.into_key()),
            Key::Shared(key) => key,
            Key::Moved => unreachable!("the key of a lineage is being shared"),
        };
        *self = Key::Shared(Arc::clone(&shared));
        shared
    }
}

/// The scalars of a store kernel: a few words, kept inline.
type Scalars = smallvec::SmallVec<[u32; 4]>;

/// How to recompute one segment: the store kernel that made it and what it read.
pub(crate) struct Lineage {
    core: Arc<KernelCore>,
    key: Key,
    scalars: Scalars,
    /// Elements of the output.
    len: usize,
    /// The inputs while the segment is evicted by lineage; empty while it is resident.
    inputs: Box<[Arc<Storage>]>,
    /// The inputs as they were at record time.
    reads: Reads,
    /// Whether the segment is listed as a dependent of every input (done when the eviction first considers it).
    listed: bool,
}

impl std::fmt::Debug for Lineage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lineage").field("len", &self.len).field("inputs", &self.reads.len()).field("held", &!self.inputs.is_empty()).finish_non_exhaustive()
    }
}

/// What the eviction choice needs to know about a lineage, copied out so that no lock is held
/// while the inputs are looked at.
pub(crate) struct Snapshot {
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    len: usize,
    reads: Reads,
    listed: bool,
}

/// What the eviction may do with a segment of a lineage.
pub(crate) enum Verdict {
    /// Recompute it from these inputs, now held.
    Evict(Box<[Arc<Storage>]>),
    /// Not now: an input is not on the device, a write may be going on, or the readback is cheaper.
    Later,
    /// Never: an input was written or is gone, so the lineage no longer describes the data.
    Stale,
}

/// Everything one recomputation needs, copied out of a [`Lineage`] so that it runs without its lock.
pub(crate) struct Recompute {
    core: Arc<KernelCore>,
    key: Arc<FusedKey>,
    scalars: Vec<u32>,
    len: usize,
    inputs: Box<[Arc<Storage>]>,
}

/// The inputs of a recomputation, pinned on the device until it was launched.
pub(crate) struct PinnedInputs(Vec<InPin>);

/// Whether the store that `run_store` is about to finish into `output` from `inputs` can be
/// recomputed later: a plain one-output store of single-segment arrays, outside any recording,
/// on a context that evicts under a budget (without one a segment only moves when the device is
/// full, and the cost of keeping lineage for every kernel is not paid).
pub(super) fn wanted(ctx: &Context, key: &FusedKey, output: &Storage, inputs: &[Arc<Storage>]) -> bool {
    refusal(ctx, key, output, inputs).is_none()
}

/// Why no lineage is kept for the store `key` into `output` from `inputs` (`None`: it is).
pub(super) fn refusal(ctx: &Context, key: &FusedKey, output: &Storage, inputs: &[Arc<Storage>]) -> Option<&'static str> {
    if !ctx.pager().evicts_under_budget() {
        Some("no budget")
    } else if !matches!(key.tail, Tail::Store) {
        Some("not a plain store")
    } else if key.outputs.len() != 1 {
        Some("several outputs")
    } else if !key.in_place.is_empty() {
        Some("in place")
    } else if output.segments() != 1 {
        Some("output in several segments")
    } else if output.byte_len() < MIN_BYTES && !ctx.pager().lineage_forced() && crate::tuning::forced!(ctx.tuning(), lineage_recompute, bool) != Some(true) && !pays_below_floor(ctx) {
        Some("under the size floor")
    } else if inputs.iter().any(|input| input.segments() != 1) {
        Some("input in several segments")
    } else if inputs.iter().any(|input| input.is_window()) {
        Some("window input")
    } else if ctx.recording_here() {
        Some("recording")
    } else if inputs.iter().any(|input| input.only_segment().is_pinned()) {
        // A held pin (a stepper's, a graph's) can write without announcing it.
        Some("input pinned")
    } else {
        None
    }
}

impl Lineage {
    /// The lineage of a launch of `core` (built from `key`) with `scalars` over `inputs`.
    #[inline(never)]
    pub(super) fn new(core: Arc<KernelCore>, key: FusedKey, scalars: Vec<u32>, len: usize, inputs: &[Arc<Storage>]) -> Box<Lineage> {
        Box::new(Lineage {
            core,
            key: Key::Own(PlainKey::new(key)),
            scalars: Scalars::from_slice(&scalars),
            len,
            inputs: Box::new([]),
            reads: inputs.iter().map(|input| Read { input: Arc::downgrade(input), generation: input.readers.generation(), epoch: input.only_segment().lineage_read_epoch() }).collect(),
            listed: false,
        })
    }

    /// What the eviction choice looks at.
    pub(crate) fn snapshot(&self) -> Snapshot {
        let (instrs, subs) = self.key.programs();
        Snapshot { instrs: Arc::clone(instrs), subs: Arc::clone(subs), len: self.len, reads: self.reads.clone(), listed: self.listed }
    }

    /// Notes that the segment is listed as a dependent of every input.
    pub(crate) fn register(&mut self) {
        self.listed = true;
    }

    /// Holds `inputs` strongly (the segment is evicted by lineage); returns their bytes.
    pub(crate) fn hold(&mut self, inputs: Box<[Arc<Storage>]>) -> u64 {
        let bytes = inputs.iter().map(|input| input.byte_len()).sum();
        self.inputs = inputs;
        // A recomputation takes the key again and again.
        self.key.share();
        bytes
    }

    /// Lets go of the strong inputs (the segment is resident again); returns them with their
    /// bytes, for the caller to drop outside its locks.
    pub(crate) fn release(&mut self) -> (u64, Box<[Arc<Storage>]>) {
        let inputs = std::mem::take(&mut self.inputs);
        (inputs.iter().map(|input| input.byte_len()).sum(), inputs)
    }

    /// Bytes of the strong inputs.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.inputs.iter().map(|input| input.byte_len()).sum()
    }

    /// The recomputation, if the inputs are held (the segment is evicted by lineage).
    pub(crate) fn recompute(&self) -> Option<Recompute> {
        if self.inputs.len() != self.reads.len() {
            return None;
        }
        let Key::Shared(key) = &self.key else { return None };
        Some(Recompute {
            core: Arc::clone(&self.core),
            key: Arc::clone(key),
            scalars: self.scalars.to_vec(),
            len: self.len,
            inputs: self.inputs.clone(),
        })
    }
}

impl Snapshot {
    /// Whether the segment is listed as a dependent of its inputs.
    pub(crate) fn registered(&self) -> bool {
        self.listed
    }

    /// Whether `inputs` (the ones the lineage read) are as the lineage noted them: not written since, and no may-write pin held.
    pub(crate) fn unchanged(&self, inputs: &[Arc<Storage>]) -> bool {
        inputs.iter().zip(&self.reads).all(|(input, read)| input.readers.generation() == read.generation && input.only_segment().epoch() == read.epoch && !input.only_segment().write_held())
    }

    /// The inputs, strongly, if evicting a segment of `bytes` bytes by lineage is allowed and
    /// pays: every input is alive, was not written since the lineage was made, and is resident
    /// on the device (so that none is itself recomputed or read back, which also keeps the
    /// recursion of a pin one level deep); and the kernel costs less than reading the segment
    /// back and uploading it again.
    ///
    /// Takes the input segments' state locks one at a time; the caller holds none.
    pub(crate) fn evictable_inputs(&self, ctx: &Context, bytes: u64) -> Verdict {
        let Some(inputs) = self.reads.iter().map(|read| read.input.upgrade()).collect::<Option<Box<[_]>>>() else { return Verdict::Stale };
        if inputs.iter().zip(&self.reads).any(|(input, read)| input.readers.generation() != read.generation || input.only_segment().epoch() != read.epoch) {
            return Verdict::Stale;
        }
        // Open to writes nobody announces (a held may-write pin).
        if inputs.iter().any(|input| input.only_segment().write_held()) || !inputs.iter().all(|input| input.only_segment().on_device()) {
            return Verdict::Later;
        }
        if ctx.pager().lineage_forced() {
            return Verdict::Evict(inputs);
        }
        if let Some(recompute) = crate::tuning::forced!(ctx.tuning(), lineage_recompute, bool) {
            return if recompute { Verdict::Evict(inputs) } else { Verdict::Later };
        }
        let cost = ctx.cost_model();
        let weight: f64 = self.instrs.iter().chain(self.subs.iter().flatten()).map(|instr| op_weight(&instr.op, &cost)).sum();
        let traffic = bytes as f64 + inputs.iter().map(|input| input.byte_len() as f64).sum::<f64>();
        let recompute_ns = kernel_ns(&cost, ctx.launch_ns(), traffic, weight * self.len as f64);
        if recompute_ns < transfer_ns(ctx, bytes) { Verdict::Evict(inputs) } else { Verdict::Later }
    }
}

impl Recompute {
    /// Pins the inputs on the device, bringing back the ones that left it.
    pub(crate) fn pin_inputs(&self) -> Result<PinnedInputs, LumaError> {
        pin_inputs(&self.key, &self.inputs, None, 0, len_u32(self.len)?).map(PinnedInputs)
    }

    /// Launches the kernel into `out`, a buffer of at least `bytes` bytes. The launch is not
    /// counted as an elementwise launch of the program: it is the pager's.
    pub(crate) fn launch(&self, ctx: &Context, out: &Buffer, bytes: u64, inputs: &PinnedInputs) -> Result<(), LumaError> {
        let key = &*self.key;
        let n = len_u32(self.len)?;
        let words = params(key, None, None, 0, 0, None, &self.scalars)?;
        let mut raw: Vec<RawArg<'_>> = Vec::with_capacity(inputs.0.len() + 2);
        raw.push(RawArg::write(out, bytes));
        raw.extend(inputs.0.iter().map(InPin::raw));
        if !words.is_empty() {
            raw.push(RawArg::Uniform(bytemuck::cast_slice(&words)));
        }
        let groups = match (&key.tile, &key.staging) {
            (Some(tile), _) => tile.tiles(),
            (None, Some(staging)) => staging.tiles(),
            (None, None) => n.div_ceil(self.core.workgroup[0] * key.per_invocation()),
        };
        ctx.launch(&self.core, fold_workgroups(ctx, groups)?, [n, 1, 1], &raw)
    }
}
