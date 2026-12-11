//! K3, staging and coarsening, on the cost model (COST-MODEL §3.1 revision 4, §3.3; wave 5a-7, revised in 5b-6).
//!
//! The decisions of [`super::inline::judge`] (stage or not) and [`super::coarsen`] (elements per invocation) are today's rules, which
//! stay as the incumbents. The model runs beside them as a **challenger**: it describes each alternative as a [`Kernel`], estimates the
//! launch with [`BatchState`], and moves the decision off the incumbent only when
//!
//! `est(alternative) < est(incumbent) * (1 - m)`
//!
//! with `m` the class's measured model error on decisions (§3.3). Both margins are the pooled 90th percentile over the replay's
//! decision pairs, both GPUs and both backends (REPLAY.md §3.6, round 3, `kernel_floor_ns` added; recomputed on revision 4 in
//! REPLAY-MODEL4.md): stage cuda 34 %, wgpu 39 %, coarsen cuda 24 %, wgpu 22 % (per backend, `Tuning`). Nothing here is fitted to a row.
//!
//! **The model's inputs cost nothing at a call.** What an invocation does of its own (`ops_inv`, [`InvOps`]) is counted from the Kernel
//! IR of a kernel when the process generates it anyway, and kept (in memory by the key of the program, in the kernel cache by a file per
//! key, written when the context closes) for the decisions that follow and for later processes. Nothing is generated to count: a program
//! no kernel has been built for, in this process or an earlier one, is decided by its incumbent rule (a kernel loaded from the
//! structural index is not generated: its count is read from the file of a process that did). The first call of a program is its
//! acquisition (K7), so a coarsening decision is challenged only once this process has acquired the kernel of the incumbent's choice
//! (built, found built, or loaded: [`Known::acquired`]): a first call does not also switch to a kernel it must still build or load, which
//! on a backend without a structural index (wgpu) was 2.8 ms more on the first call of the `f64` chain. A staging decision made without
//! a count is made again when another kernel has been counted.

pub(super) mod stage;

use luma_core::DeviceParams;

use crate::context::Context;
use crate::gpu::lock;

use std::sync::atomic::Ordering;

use crate::gpu::hash::FxHasher;

use super::cost::{BatchState, Kernel};
use super::inline::{self, Verdict};
use super::invops;
pub(super) use super::invops::InvOps;
use super::program::FusedKey;
use super::verify::{self, Check, Class, Override, Said};
use super::JitState;

// The margins `m_K3coarsen` and `m_K3stage` are per backend, in `Tuning::stage_margin_permille` and `coarsen_margin_permille`: the 90th percentile of
// |(est_A / est_B) / (meas_A / meas_B) - 1| over the decision pairs of the replay (3080L and 3090 pooled), COST-MODEL revision 4, REPLAY-MODEL4.md §7.

/// The stage margin of `tuning` as a fraction.
pub(crate) fn stage_margin(tuning: &crate::tuning::Tuning) -> f64 {
    f64::from(tuning.stage_margin_permille) / 1000.0
}

/// The coarsening margin of `tuning` as a fraction.
pub(crate) fn coarsen_margin(tuning: &crate::tuning::Tuning) -> f64 {
    f64::from(tuning.coarsen_margin_permille) / 1000.0
}

/// What one kernel moves and computes, as the planner describes it: whole-kernel totals (see [`Kernel`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Work {
    /// Output elements.
    pub(crate) elements: f64,
    /// DRAM bytes of the whole kernel (each input once, the outputs).
    pub(crate) bytes: f64,
    /// Of `bytes`: what the kernel reads from its inputs.
    pub(crate) rbytes: f64,
    /// Bytes the kernel's `take`s read, one element per access, and the bytes of those inputs counted once in `bytes`.
    pub(crate) gbytes: f64,
    pub(crate) gin: f64,
    /// Bytes read again through the caches or workgroup memory (the repeated loads of a stencil).
    pub(crate) onchip: f64,
    /// `f32` operation units of the whole kernel, per element and invocation work apart (see [`Work::kernel`]).
    pub(crate) ops: f64,
    pub(crate) groups: f64,
    pub(crate) threads: f64,
    /// Workgroups of equal, long work (staged tiles).
    pub(crate) uniform: bool,
}

impl Work {
    /// The work of one element of a program's plain store kernel.
    pub(crate) fn element(ops: f64, bytes: f64, rbytes: f64, gbytes: f64, gin: f64) -> Work {
        Work { elements: 1.0, bytes, rbytes, gbytes, gin, onchip: 0.0, ops, groups: 1.0, threads: 1.0, uniform: false }
    }

    /// The kernel of this work whose invocations each do `ops_inv` operations of their own.
    pub(crate) fn kernel(&self, ops_inv: f64) -> Kernel {
        Kernel {
            groups: self.groups as u64,
            threads: self.threads as u32,
            invocations: self.groups * self.threads,
            elems: self.elements,
            bytes_dram: self.bytes - self.gin,
            bytes_gather: self.gbytes,
            gather_table: self.gin,
            bytes_onchip: self.onchip,
            ops_elem: if self.elements > 0.0 { self.ops / self.elements } else { 0.0 },
            ops_inv,
            uniform_groups: self.uniform,
            walk: 0.0,
        }
    }
}

/// A plain store program as the coarsening decision sees it: what one element moves and computes, and what one invocation does of its
/// own (`ops_inv`, from the Kernel IR of the program as the code generator builds it).
#[derive(Debug)]
pub(crate) struct ProgramWork {
    /// The work of one element.
    pub(crate) element: Work,
    pub(crate) ops_inv: f64,
    /// The route an override of the incumbent at this site (the program at this length class) has settled on, or is timing now (see
    /// [`super::verify`]): `None` where the model has not overridden the incumbent here.
    pub(crate) route: Option<u8>,
    /// Whether the model has judged this launch (length and incumbent) before and kept the incumbent (see [`JitState::coarsen_kept`]): the
    /// estimates are a function of the program, the length and the device, which a process never changes, so they are not made again.
    pub(crate) kept: bool,
}

impl ProgramWork {
    /// The kernel over `len` elements whose invocations each compute `per_invocation` of them, in workgroups of `workgroup`.
    pub(crate) fn work(&self, len: usize, per_invocation: u32, workgroup: u32) -> Work {
        let n = len as f64;
        let e = &self.element;
        let threads = f64::from(workgroup);
        Work {
            elements: n,
            bytes: e.bytes * n,
            rbytes: e.rbytes * n,
            gbytes: e.gbytes * n,
            gin: e.gin * n,
            onchip: 0.0,
            ops: e.ops * n,
            groups: (n / f64::from(per_invocation.max(1)) / threads).ceil(),
            threads,
            uniform: false,
        }
    }
}

/// The estimated wall nanoseconds of one launch of `kernel` in `batch`: the recurrence of COST-MODEL §3.2 for a batch of one, with no
/// flush or wait charged (a judgement is cached per program and cannot know either; both alternatives would pay them alike).
pub(crate) fn estimate(p: &DeviceParams, batch: BatchState, kernel: &Kernel) -> f64 {
    let mut batch = batch;
    batch.push(p, kernel, 0.0);
    batch.wall(p, false, false)
}

/// `incumbent` unless the cheapest of `alternatives` is estimated below `1 - margin` times the incumbent's `kernel`; in that case the
/// second answer is what the model said of the override (see [`super::verify`]). `None` is an alternative that cannot run.
pub(crate) fn challenge<T: Copy>(p: &DeviceParams, batch: BatchState, margin: f64, incumbent: (T, &Kernel), alternatives: impl IntoIterator<Item = (T, Kernel)>) -> (T, Option<Said>) {
    let (choice, kernel) = incumbent;
    let held = estimate(p, batch, kernel);
    let mut best: Option<(T, f64)> = None;
    for (alt, kernel) in alternatives {
        let t = estimate(p, batch, &kernel);
        if best.is_none_or(|(_, b)| t < b) {
            best = Some((alt, t));
        }
    }
    match best {
        Some((alt, t)) if t < held * (1.0 - margin) => (alt, Some(Said { ratio: t / held, saving_ns: held - t })),
        _ => (choice, None),
    }
}

/// What a context keeps for the cost model of K3, and for the trace of `w5trace`.
#[derive(Debug, Default)]
pub(super) struct State {
    /// What the model knows of each program.
    pub(super) programs: std::sync::Mutex<Programs>,
    /// The kernels whose per-invocation work was counted in this process and is not in the kernel cache yet: the name of the file and its
    /// content. Written when the context closes (see [`JitState::k3_store`]).
    pending: std::sync::Mutex<Vec<(String, [u8; COUNTED_BYTES])>>,
    /// The per-invocation work of the kernels generated in this process, by their keys as built (see [`JitState::know_kernel`]).
    built: std::sync::Mutex<crate::gpu::hash::FxMap<FusedKey, Counted>>,
    /// What every key of the counts is fingerprinted with besides the key.
    env: std::sync::OnceLock<u64>,
    /// How many kernels have been counted: a judgement that lacked a count looks again once this has moved.
    counted: std::sync::atomic::AtomicU64,
    /// How many times the batch has been flushed: a call ends in one, and the model looks at a kernel only in a later call than the one that
    /// acquired it.
    epoch: std::sync::atomic::AtomicU64,
    /// The `LUMA_W5_TRACE` lines this context printed (see `w5trace`).
    pub(super) seen: std::sync::Mutex<std::collections::HashSet<String>>,
}

/// What the process knows of one kernel's per-invocation work and of the program's [`ProgramWork`].
#[derive(Debug, Default)]
pub(super) struct Known {
    /// The kernel's [`InvOps`]; `None` while no kernel of this program has been built or loaded.
    pub(super) inv: Option<InvOps>,
    /// What one element of the program's plain store kernel moves and computes (counted with `inv`; `None` for a staged kernel or a
    /// program that does not lower to one kernel).
    element: Option<Work>,
    /// Whether the kernel cache has been asked for the count (once per program).
    checked: bool,
    /// The elements per invocation (bit `c`) of the kernels of this program that this process has acquired: built, or found built or on
    /// disk (see [`JitState::know_kernel`]).
    acquired: u16,
    /// `State::epoch` when `acquired` last gained a kernel: the model looks at the program from a later call on, so that a first call
    /// (and the kernel cache's file it would read) is the incumbent's alone.
    since: u64,
    /// The sites of this program where the model overrode the incumbent (see [`super::verify::Override`]).
    overrides: Vec<Override>,
    /// The launches `(len, incumbent)` of this program's coarsening that the model judged and left to the incumbent (at most [`MAX_KEPT`]).
    kept: Vec<(usize, u8)>,
}

/// Most sites of one program the model may override: one a length class and decision is the use, and each costs its launches.
const MAX_OVERRIDES: usize = 16;

/// Most launches of one program whose judgement (the incumbent kept) is remembered: the lengths a program is launched with are few; past
/// this the list starts again.
const MAX_KEPT: usize = 16;

/// What the model knows of each program, found by a hash of the key's structure (its shape, tail and staging: a few words, where hashing
/// the whole key was most of a look's cost on a program of hundreds of instructions) and an equality that takes the same `Arc`s of the
/// instructions as equal without comparing them. The key is the program with one element per invocation (see [`JitState::counted_key`]).
#[derive(Debug, Default)]
pub(super) struct Programs {
    slots: crate::gpu::hash::FxMap<u64, Vec<(FusedKey, Known)>>,
    len: usize,
}

impl Programs {
    fn hash(key: &FusedKey) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = FxHasher::default();
        (key.shape, key.tail, key.guard, key.staging.is_some(), key.outputs.len()).hash(&mut hasher);
        hasher.finish()
    }

    fn same(a: &FusedKey, b: &FusedKey) -> bool {
        (std::sync::Arc::ptr_eq(&a.instrs, &b.instrs) || a.instrs == b.instrs)
            && (std::sync::Arc::ptr_eq(&a.subs, &b.subs) || a.subs == b.subs)
            && a.tail == b.tail
            && a.in_place == b.in_place
            && a.runs == b.runs
            && a.input_tys == b.input_tys
            && a.scalar_tys == b.scalar_tys
            && a.outputs == b.outputs
            && a.spans == b.spans
            && a.tile == b.tile
            && a.staging == b.staging
            && a.guard == b.guard
            && a.params == b.params
    }

    pub(super) fn get(&self, key: &FusedKey) -> Option<&Known> {
        self.slots.get(&Self::hash(key))?.iter().find(|(held, _)| Self::same(held, key)).map(|(_, known)| known)
    }

    fn get_mut(&mut self, key: &FusedKey) -> Option<&mut Known> {
        self.slots.get_mut(&Self::hash(key))?.iter_mut().find(|(held, _)| Self::same(held, key)).map(|(_, known)| known)
    }

    /// The entry of `key`, made (with a copy of the key) if there is none.
    fn slot(&mut self, key: &FusedKey) -> &mut Known {
        if self.len >= 4096 {
            self.slots.clear();
            self.len = 0;
        }
        let list = self.slots.entry(Self::hash(key)).or_default();
        let at = match list.iter().position(|(held, _)| Self::same(held, key)) {
            Some(at) => at,
            None => {
                list.push((key.clone(), Known::default()));
                self.len += 1;
                list.len() - 1
            }
        };
        &mut list[at].1
    }

    #[cfg(test)]
    pub(super) fn values(&self) -> impl Iterator<Item = &Known> {
        self.slots.values().flatten().map(|(_, known)| known)
    }
}

/// What is known of a kernel when it is generated: its [`InvOps`] and the work of one element of its program, kept together so that the
/// model's first look at a program is a lookup, with no lowering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Counted {
    pub(super) inv: InvOps,
    pub(super) element: Option<Work>,
}

/// The file of the kernel cache a count is kept in, and its payload: the `f32` and `f64` operations as `f64`, the uniform reads as `u32`,
/// a flag for the element's work and its `ops`, `bytes`, `rbytes`, `gbytes` and `gin` as `f64`.
const COUNTED_MAGIC: [u8; 8] = *b"LUMAK3I2";
pub(super) const COUNTED_BYTES: usize = 20 + 1 + 5 * 8;

/// The tuning a count is a function of: the choices the model makes (how many elements an invocation computes, vector or scalar, whether a
/// stencil stages) are not inputs of the kernel with one element per invocation, so a process that forces one reads the count of another.
fn counted_tuning(mut tuning: crate::tuning::Tuning) -> crate::tuning::Tuning {
    tuning.coarsen = crate::tuning::Coarsen::Auto;
    tuning.vector = crate::tuning::VectorMode::Auto;
    tuning.force_stage = None;
    tuning.w5_trace = 0;
    tuning
}

fn encode(counted: &Counted) -> [u8; COUNTED_BYTES] {
    let mut out = [0u8; COUNTED_BYTES];
    let inv = &counted.inv;
    out[..8].copy_from_slice(&inv.narrow.to_le_bytes());
    out[8..16].copy_from_slice(&inv.wide.to_le_bytes());
    out[16..20].copy_from_slice(&(inv.reads as u32).to_le_bytes());
    if let Some(e) = &counted.element {
        out[20] = 1;
        for (at, value) in [e.ops, e.bytes, e.rbytes, e.gbytes, e.gin].into_iter().enumerate() {
            out[21 + 8 * at..29 + 8 * at].copy_from_slice(&value.to_le_bytes());
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<Counted> {
    let bytes: &[u8; COUNTED_BYTES] = bytes.try_into().ok()?;
    let f = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let (narrow, wide) = (f(0), f(8));
    let reads = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let element = match bytes[20] {
        0 => None,
        1 => Some(Work::element(f(21), f(29), f(37), f(45), f(53))),
        _ => return None,
    };
    let finite = narrow.is_finite() && wide.is_finite() && element.is_none_or(|e| [e.ops, e.bytes, e.rbytes, e.gbytes, e.gin].iter().all(|v| v.is_finite()));
    finite.then_some(Counted { inv: InvOps { narrow, wide, reads }, element })
}

impl JitState {
    /// The per-invocation work of the kernel of `key` (coarsening 1, scalar: the program is counted once, a coarsened kernel pays the same
    /// per invocation), counted when a kernel of that program was built in this process ([`JitState::count_kernel`]) or in an earlier one
    /// (read once from the kernel cache). `None` while neither has happened: the model does not generate a kernel to count (that was
    /// 0.1-0.5 ms in the first call of every program, disk-warm ones included, where the kernel index spares the generation), it waits
    /// for the incumbent's kernel, which is acquired anyway.
    pub(super) fn invocation_ops(&self, ctx: &Context, key: &FusedKey) -> Option<InvOps> {
        debug_assert!(key.coarsen == 1 && key.vec == 1, "a count is of the kernel with one element per invocation");
        if let Some(known) = lock(&self.k3.programs).get(key)
            && (known.inv.is_some() || known.checked)
        {
            return known.inv;
        }
        let loaded = self.counted_stem(ctx, key).and_then(|stem| ctx.hal().disk_cache().load_blob(&stem, COUNTED_MAGIC)).and_then(|bytes| decode(&bytes));
        let mut programs = lock(&self.k3.programs);
        let known = programs.slot(key);
        // (A kernel of the program may have been counted since the lookup.)
        known.checked = true;
        if let (None, Some(loaded)) = (known.inv, loaded) {
            (known.inv, known.element) = (Some(loaded.inv), loaded.element);
        }
        known.inv
    }

    /// [`JitState::invocation_ops`] for a judgement: `None` (the incumbent decides) until a kernel of the program has been acquired in an
    /// earlier call (see [`Known::since`]).
    pub(super) fn look(&self, ctx: &Context, key: &FusedKey) -> Option<InvOps> {
        let epoch = self.k3.epoch.load(Ordering::Acquire);
        let seen = lock(&self.k3.programs).get(key).is_some_and(|known| known.acquired != 0 && known.since < epoch && (known.inv.is_some() || known.checked || known.since + 1 < epoch));
        if seen { self.invocation_ops(ctx, key) } else { None }
    }

    /// The calls (flushes of the batch) the context has made.
    pub(super) fn k3_calls(&self) -> u64 {
        self.k3.epoch.load(Ordering::Acquire)
    }

    /// A call ends (the batch is flushed): what was acquired until now may be looked at (see [`Known::since`]).
    pub(crate) fn k3_call_ended(&self) {
        self.k3.epoch.fetch_add(1, Ordering::Release);
    }

    /// What a judgement that lacked a count is compared with to see whether it may know more: the kernels counted and the calls ended.
    pub(super) fn k3_clock(&self) -> u64 {
        self.k3.counted.load(Ordering::Acquire) + self.k3.epoch.load(Ordering::Acquire)
    }

    /// The key the model knows the kernel of `key` by (one element per invocation), if it is one the model compares: a plain store that
    /// can be coarsened, or a staged one. Taken where the kernel is asked for, before it is parameterized.
    pub(super) fn counted_key(key: &FusedKey) -> Option<FusedKey> {
        if key.vec != 1 || !key.spans.is_empty() || !(key.staging.is_some() || super::coarsen::coarsenable(key)) {
            return None;
        }
        let mut one = key.clone();
        one.coarsen = 1;
        Some(one)
    }

    /// Notes the per-invocation work of `module`, the kernel of `built` just generated (the key after parameterizing), for
    /// [`JitState::know_kernel`].
    ///
    /// Only the kernel with one element per invocation is counted: the walk is paid in the call that generates the kernel, and a coarsened
    /// kernel writes the program out once per element (8 copies: 0.57 ms against 0.05 ms for `f64` chain of 16 operations). The program
    /// whose incumbent is a coarsened kernel is left to its incumbent until a kernel of one element has been generated.
    ///
    /// The work of one element of a plain program is taken with it, from the lowering the generator has (`lowered`) or, for a program that
    /// does not inline, one made here, in the call that generates the kernel: the model's look at the program is then a lookup.
    pub(super) fn count_built(&self, built: &FusedKey, module: &luma_core::kir::KernelModule, lowered: Option<&inline::Lowered>, cost: &crate::jit::cost::CostModel) {
        if built.coarsen != 1 || Self::counted_key(built).is_none() {
            return;
        }
        let element = if built.staging.is_some() {
            None
        } else {
            match lowered {
                Some(inline::Lowered::Plain(inlined)) => Some(stage::direct_work(built, inlined, 1.0, 1)),
                Some(inline::Lowered::Staged(_)) => None,
                None => match inline::inline(built, usize::MAX, cost, inline::INPUT_READ) {
                    Verdict::Fits(inlined) => Some(stage::direct_work(built, &inlined, 1.0, 1)),
                    Verdict::TooBig { .. } => None,
                },
            }
        };
        let mut counted = lock(&self.k3.built);
        if counted.len() >= 4096 {
            counted.clear();
        }
        counted.insert(built.clone(), Counted { inv: invops::invocation_ops(module), element });
    }

    /// The kernel of `built`, with `coarsen` elements per invocation, is acquired for the program `planned` (see
    /// [`JitState::counted_key`]): the model may challenge the choice of that kernel from the next launch (see [`JitState::program_work`]).
    /// If the kernel was generated in this process its count becomes the one the model reads for the program, and is kept for later
    /// processes.
    pub(super) fn know_kernel(&self, ctx: &Context, planned: FusedKey, built: &FusedKey, coarsen: u8) {
        // (What this process generated is taken once: the lookup hashes the whole key, which a launch that finds its kernel built need not.)
        let generated = {
            let mut counted = lock(&self.k3.built);
            if counted.is_empty() { None } else { counted.remove(built) }
        };
        let stem = generated.and_then(|_| self.counted_stem(ctx, &planned));
        let mut map = lock(&self.k3.programs);
        let traced = super::w5trace::enabled(ctx).then(|| planned.clone());
        let known = map.slot(&planned);
        if known.acquired & (1 << coarsen.min(15)) == 0 {
            known.acquired |= 1 << coarsen.min(15);
            known.since = self.k3.epoch.load(Ordering::Acquire);
        }
        if let (Some(counted), None) = (generated, known.inv) {
            (known.inv, known.element) = (Some(counted.inv), counted.element);
            if let Some(stem) = stem {
                lock(&self.k3.pending).push((stem, encode(&counted)));
            }
            self.k3.counted.fetch_add(1, Ordering::Release);
        }
        drop(map);
        if let Some(planned) = traced {
            // (The replay reads the work of every kernel it launches, whether this process generated it or not.)
            if let Some(inv) = self.invocation_ops(ctx, &planned) {
                super::w5trace::built(ctx, &built.label(), inv, ctx.cost_model().f64_factor.unwrap_or(32.0));
            }
        }
    }

    /// Writes the counts this process made to the kernel cache `disk`, where a later process finds them (when the context closes).
    pub(crate) fn k3_store(&self, disk: &luma_core::DiskCache) {
        for (stem, counted) in std::mem::take(&mut *lock(&self.k3.pending)) {
            disk.store_blob_named(&stem, COUNTED_MAGIC, &counted);
        }
    }

    /// The name of the file of the kernel cache the count of `key` is kept in: a hash of the key and of everything the generated kernel is a
    /// function of besides it (see [`JitState::index_stem`]). `None` where the cache is off.
    pub(super) fn counted_stem(&self, ctx: &Context, key: &FusedKey) -> Option<String> {
        use std::hash::{Hash, Hasher};
        let disk = ctx.hal().disk_cache();
        disk.dir()?;
        let env = *self.k3.env.get_or_init(|| {
            let mut hasher = FxHasher::default();
            (env!("LUMA_SRC_REVISION"), luma_core::hal::kidx::SOURCE_REVISION, disk.key()).hash(&mut hasher);
            (counted_tuning(*ctx.tuning()), u32::try_from(ctx.segment_bytes() / 4).unwrap_or(u32::MAX), ctx.info().features, ctx.numerics(), ctx.caps().bits()).hash(&mut hasher);
            hasher.finish()
        });
        let mut hasher = FxHasher::default();
        (env, "invocation ops", key).hash(&mut hasher);
        Some(format!("k3inv-{:016x}", hasher.finish()))
    }

    /// The work of one element of the plain store kernel of `key` and of one of its invocations (see [`ProgramWork`]), for the launch whose
    /// incumbent rule says `incumbent` elements per invocation: a lookup of what was recorded with the count (see
    /// [`JitState::count_built`]). `None` (the incumbent decides) until this process has acquired the kernel of the incumbent (the first call
    /// of a program is its acquisition, K7: a first call does not also switch to a kernel it must still build or load), where the program was
    /// not counted, and where it does not lower to one kernel.
    pub(super) fn program_work(&self, ctx: &Context, key: &FusedKey, incumbent: u8, len: usize) -> Option<ProgramWork> {
        // (One lookup of the key: it is the cost of a look once the count is known.)
        let (counted, route, kept): (Option<(InvOps, Work)>, Option<u8>, bool) = {
            let mut programs = lock(&self.k3.programs);
            let known = programs.get_mut(key)?;
            let epoch = self.k3.epoch.load(Ordering::Acquire);
            if known.acquired & (1 << incumbent.min(15)) == 0 || known.since >= epoch {
                return None;
            }
            // A count that must be read from the kernel cache waits one more call: the first calls after the acquisition read nothing.
            if known.inv.is_none() && !known.checked && known.since + 1 >= epoch {
                return None;
            }
            let class = len.next_power_of_two();
            let route = known.overrides.iter_mut().find(|site| site.is(Class::Coarsen, class, incumbent)).map(|site| site.route(ctx));
            let kept = route.is_none() && known.kept.contains(&(len, incumbent));
            if known.inv.is_some() || known.checked {
                // (Known, or looked up and absent: either way nothing is read.)
                ((known.inv?, known.element?).into(), route, kept)
            } else {
                (None, route, kept)
            }
        };
        let (inv, element) = match counted {
            Some(counted) => counted,
            // (Reads the kernel cache's file once if no kernel of the program was generated here.)
            None => {
                let inv = self.invocation_ops(ctx, key)?;
                (inv, lock(&self.k3.programs).get(key)?.element?)
            }
        };
        Some(ProgramWork { element, ops_inv: inv.ops(ctx.cost_model().f64_factor.unwrap_or(32.0)), route, kept })
    }

    /// The model judged the coarsening of `key` over `len` elements and keeps `incumbent`: the next launch of the same length does not judge again.
    pub(super) fn coarsen_kept(&self, key: &FusedKey, len: usize, incumbent: u8) {
        let mut programs = lock(&self.k3.programs);
        if let Some(known) = programs.get_mut(key) {
            if known.kept.len() >= MAX_KEPT {
                known.kept.clear();
            }
            known.kept.push((len, incumbent));
        }
    }

    /// The model overrides the incumbent `incumbent` of the coarsening of `key` over `len` elements with `challenger`, estimating it at
    /// `said.ratio` times the incumbent's time (see [`super::verify`]): the route the launch runs, the incumbent's where the context does not
    /// check overrides and cannot trust the model, or where the program has as many overrides as it may.
    pub(super) fn coarsen_override(&self, ctx: &Context, key: &FusedKey, len: usize, incumbent: u8, challenger: u8, said: Said) -> u8 {
        if verify::check(ctx) == Check::Never {
            return incumbent;
        }
        let mut programs = lock(&self.k3.programs);
        let Some(known) = programs.get_mut(key) else { return incumbent };
        if known.overrides.len() >= MAX_OVERRIDES {
            return incumbent;
        }
        let mut site = Override::begin(ctx, Class::Coarsen, len.next_power_of_two(), incumbent, challenger, said);
        let route = site.route(ctx);
        known.overrides.push(site);
        route
    }

    /// A launch of the plain store kernel of `key` (coarsened as `key.coarsen` says) over `len` elements is made: `Some` if a site of
    /// this program that is timing its routes has it, with the tag it is timed under if it is one of the timed launches.
    pub(super) fn coarsen_commit(&self, ctx: &Context, key: &FusedKey, len: usize) -> Option<Option<crate::jit::structured::telemetry::SampleTag>> {
        if key.vec != 1 {
            return None;
        }
        let mut programs = lock(&self.k3.programs);
        let class = len.next_power_of_two();
        let site = programs.get_mut(key)?.overrides.iter_mut().find(|site| site.trying() && site.is_len(Class::Coarsen, class) && site.has(key.coarsen))?;
        Some(site.commit(ctx, key.coarsen))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(bytes: f64) -> Kernel {
        Kernel::flat(bytes, 0.0, f64::INFINITY)
    }

    #[test]
    fn the_incumbent_stays_unless_the_alternative_is_estimated_below_the_margin() {
        let p = DeviceParams::TEST;
        let batch = BatchState::new(0.0);
        let held = flat(1e9);
        let held_ns = estimate(&p, batch, &held);
        let alternative = |share: f64| flat(1e9 * share);
        // Alternatives at fractions of the incumbent's bytes (the launch is a rounding error at this size).
        for (share, moves) in [(0.9, false), (0.78, false), (0.3, true), (0.05, true)] {
            let alt = alternative(share);
            let ratio = estimate(&p, batch, &alt) / held_ns;
            let (chosen, said) = challenge(&p, batch, coarsen_margin(&crate::tuning::Tuning::for_tests()), ('i', &held), [('a', alt)]);
            assert_eq!(chosen == 'a', ratio < 1.0 - coarsen_margin(&crate::tuning::Tuning::for_tests()), "{share}: ratio {ratio}");
            assert_eq!(said.map(|said| said.ratio), (chosen == 'a').then_some(ratio), "an override says what the model estimated");
            if let Some(said) = said {
                assert!((said.saving_ns - held_ns * (1.0 - ratio)).abs() < 1e-6, "and what it saves");
            }
            assert_eq!(chosen == 'a', moves, "{share}: ratio {ratio}");
        }
        // The cheapest of several alternatives is the one that moves it, and none is not one.
        let chosen = challenge(&p, batch, stage_margin(&crate::tuning::Tuning::for_tests()), ('i', &held), [('a', alternative(0.2)), ('b', alternative(0.05)), ('c', alternative(0.9))]).0;
        assert_eq!(chosen, 'b');
        assert_eq!(challenge::<char>(&p, batch, stage_margin(&crate::tuning::Tuning::for_tests()), ('i', &held), []).0, 'i');
        // A faster alternative inside the margin is no reason to move.
        assert_eq!(challenge(&p, batch, stage_margin(&crate::tuning::Tuning::for_tests()), ('i', &held), [('a', alternative(0.7))]).0, 'i');
        assert_eq!(challenge(&p, batch, stage_margin(&crate::tuning::Tuning::for_tests()), ('i', &held), [('a', alternative(0.5))]).0, 'a');
    }
}
