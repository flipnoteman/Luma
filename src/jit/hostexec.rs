//! Host strategies as CPU-JIT (W3-HOSTCPU): an auxiliary CPU context inside a GPU context compiles
//! and runs the fused programs the GPU context flattened, over host memory it does not copy.
//!
//! The executor takes a [`Fused`] (flattened by the GPU context: the program is
//! context-independent), compiles its key on the aux context (`jit().kernel`) and runs it over
//! caller-provided host slabs: inputs are imported read-only, outputs writable, through
//! `Backend::import_host`, so nothing is copied for 16-byte aligned regions (`HostBytes` is 64-byte
//! aligned). Over unified memory the inputs are idle device buffers read in place and the result is a shared device buffer. Placement
//! is not decided here: the residency decision of W3-U6 prices a host stage with
//! [`super::placement::host_cost`] and calls [`HostExec::run_store`] / [`HostExec::run_reduce`] when
//! it picks the host. `LUMA_HOST_EXEC=off` closes the aux context (upload-and-run, the A/B baseline).

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use luma_core::hal::HostRegion;
use luma_core::Buffer;

use super::placement::{self, HostEstimate, Rates, Work};
use super::program::{Fused, FusedKey, Tail};
use super::OpKind;
use crate::builtin::{BinOp, UnOp};
use crate::profile::{Decision, DecisionSite};
use std::panic::Location;
use luma_core::hal::HostBytes;
use super::structured::emit::Emit;
use super::structured::strategy::PassMode;
use super::launch;
use crate::array::Storage;
use crate::context::{Context, Scratch};
use crate::error::{LumaError, Result};
use crate::gpu_type::ElemLayout;
use crate::reduce::finish_passes;
use super::structured::probing::{period_log2, MAX_FIRST_WAIT_LOG2};

/// Counters of the host executor (see [`HostExec::stats`]).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostStats {
    /// Regions shown to the CPU backend without a copy.
    pub(crate) imports: u64,
    /// Regions that had to be copied because the backend refused the import (misaligned).
    pub(crate) imports_copied: u64,
    /// Programs run.
    pub(crate) runs: u64,
}

/// The auxiliary CPU context of a GPU context.
#[derive(Debug)]
pub(crate) struct HostExec {
    cpu: Context,
    /// Tests: run on the host whatever the pricing says.
    #[cfg(test)]
    force: std::sync::atomic::AtomicBool,
    /// Tests: the one-off gate of a stage over unified memory applies although the stages are forced (see [`paid_back`]).
    #[cfg(test)]
    gated: AtomicBool,
    imports: AtomicU64,
    copied: AtomicU64,
    runs: AtomicU64,
}

/// Whether `LUMA_HOST_EXEC` allows the host executor (`off` | `0` | `false` | `no` closes it).
fn enabled() -> bool {
    !std::env::var("LUMA_HOST_EXEC").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "no"))
}

impl HostExec {
    /// Opens the CPU context next to `gpu`; `None` for a CPU context, with `LUMA_HOST_EXEC=off`, or when the CPU backend cannot open.
    pub(crate) fn open(gpu: &Context) -> Option<HostExec> {
        // A CPU context has no use for one (its own backend is the CPU's); tests give it one to exercise the machinery without a GPU.
        if (gpu.is_cpu() && !cfg!(test)) || !enabled() {
            return None;
        }
        let cpu = Context::cpu_beside(gpu).ok()?;
        Some(HostExec { cpu, #[cfg(test)] force: std::sync::atomic::AtomicBool::new(false), #[cfg(test)] gated: AtomicBool::new(false), imports: AtomicU64::new(0), copied: AtomicU64::new(0), runs: AtomicU64::new(0) })
    }

    /// The CPU context (its cost model and learned kernel costs price a host stage).
    #[allow(dead_code)] // the interface of W3-U6's residency decision (pricing reads the aux context's cost model)
    pub(crate) fn context(&self) -> &Context {
        &self.cpu
    }

    #[allow(dead_code)] // as `context`
    pub(crate) fn stats(&self) -> HostStats {
        HostStats { imports: self.imports.load(Ordering::Relaxed), imports_copied: self.copied.load(Ordering::Relaxed), runs: self.runs.load(Ordering::Relaxed) }
    }

    /// A buffer over `bytes` bytes at `ptr`: an import when the backend takes it, else (a misaligned region) a copy of `copy`.
    fn import(&self, ptr: *mut u8, bytes: u64, writable: bool, copy: Option<&[u8]>) -> Result<Buffer> {
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(());
        if let Some(buffer) = self.cpu.hal().import_host(HostRegion { ptr, len: bytes, writable, keepalive }) {
            self.imports.fetch_add(1, Ordering::Relaxed);
            return Ok(buffer);
        }
        let Some(copy) = copy else {
            return Err(LumaError::Gpu("a host output region must be 16-byte aligned".into()));
        };
        self.copied.fetch_add(1, Ordering::Relaxed);
        self.cpu.alloc_filled(copy)
    }

    /// A storage on the aux context over the host bytes `data` (`len` elements of `layout`), read-only.
    fn input(&self, data: &[u8], len: usize, layout: ElemLayout) -> Result<Arc<Storage>> {
        if data.len() as u64 != layout.bytes(len) {
            return Err(LumaError::Gpu(format!("a host input holds {} bytes, {} expected", data.len(), layout.bytes(len))));
        }
        let storage = Storage::over_buffers(&self.cpu, len, layout, |offset, bytes| {
            let part = &data[offset as usize..(offset + bytes) as usize];
            self.import(part.as_ptr().cast_mut(), bytes, false, Some(part))
        })?;
        Ok(Arc::new(storage))
    }

    /// A storage on the aux context over the host bytes `data`, which the program writes.
    fn output(&self, data: &mut [u8], len: usize, layout: ElemLayout) -> Result<Storage> {
        if data.len() as u64 != layout.bytes(len) {
            return Err(LumaError::Gpu(format!("a host output holds {} bytes, {} expected", data.len(), layout.bytes(len))));
        }
        let base = data.as_mut_ptr();
        Storage::over_buffers(&self.cpu, len, layout, |offset, bytes| {
            // SAFETY: `offset + bytes` is within `data`, which the caller holds exclusively for the call.
            self.import(unsafe { base.add(offset as usize) }, bytes, true, None)
        })
    }

    /// Runs the store program `fused` (flattened by the GPU context, `len` elements) over `inputs` (the host bytes of
    /// `fused.inputs`, in order, as laid out on the host) and writes its outputs into `outputs`, one slab per output.
    /// Programs the aux context would have to plan around (views read through shifts, staging, in-place) are refused
    /// with an error before anything runs; the caller keeps them on the device.
    pub(super) fn run_store(&self, fused: Fused, len: usize, inputs: &[&[u8]], outputs: &mut [&mut [u8]]) -> Result<()> {
        let Fused { mut key, mut scalars, .. } = fused;
        check_plain(&key, Tail::Store)?;
        if inputs.len() != key.input_tys.len() || outputs.len() != key.outputs.len() {
            return Err(LumaError::Gpu("host run: wrong number of slabs".into()));
        }
        let ins = inputs.iter().zip(&key.input_tys).map(|(data, ty)| self.input(data, len, ty.layout())).collect::<Result<Vec<_>>>()?;
        let outs = outputs
            .iter_mut()
            .zip(&key.outputs)
            .map(|(data, &at)| self.output(data, len, key.instrs[at as usize].op.out_ty().layout()))
            .collect::<Result<Vec<_>>>()?;
        let core = self.cpu.jit().kernel(&self.cpu, &mut key, &mut scalars)?;
        let refs: Vec<&Storage> = outs.iter().collect();
        launch::launch_store(&self.cpu, &core, &key, &refs, &ins, &scalars, None)?;
        self.runs.fetch_add(1, Ordering::Relaxed);
        // The imports are views of memory the caller owns only for this call.
        self.cpu.sync()?;
        drop(refs);
        Ok(())
    }

    /// Runs the reduction program `fused` (its tail is `Tail::Reduce(ops)`) over `inputs` and returns the final
    /// values, `elem` bytes per op. One segment of the aux context only (`Err` otherwise).
    #[allow(dead_code)] // run by W3-U6's host stages; measured not to pay as an automatic placement (see the spec's Measurement); over unified memory only min and max pass `host_exact`, and `host.rs` runs the small ones
    pub(super) fn run_reduce(&self, fused: Fused, len: usize, inputs: &[&[u8]], wgsl: &'static str, elem: u64) -> Result<Vec<u8>> {
        let Tail::Reduce(ops) = fused.key.tail else {
            return Err(LumaError::Gpu("host reduce: not a reduction".into()));
        };
        check_plain(&fused.key, fused.key.tail)?;
        if inputs.len() != fused.key.input_tys.len() {
            return Err(LumaError::Gpu("host run: wrong number of slabs".into()));
        }
        let ins = inputs.iter().zip(&fused.key.input_tys).map(|(data, ty)| self.input(data, len, ty.layout())).collect::<Result<Vec<_>>>()?;
        let host = Fused { inputs: ins, ..fused };
        let mut scratch = Scratch::new(&self.cpu);
        let partials = launch::reduce_fused(&mut Emit::now(&self.cpu), PassMode::Auto, len, host, ops, &mut scratch, None, None).map_err(crate::array::Failure::into_error)?;
        let [(partial, groups)] = <[_; 1]>::try_from(partials).map_err(|_| LumaError::Gpu("host reduction spans segments".into()))?;
        let result = finish_passes(&mut Emit::now(&self.cpu), PassMode::Auto, &mut scratch, ops, wgsl, elem, partial, groups, true, None, None)?;
        let bytes = self.cpu.read::<u8>(&result, elem * ops.as_slice().len() as u64)?;
        self.runs.fetch_add(1, Ordering::Relaxed);
        self.cpu.sync()?;
        Ok(bytes)
    }
}

/// Programs the executor runs as flattened: no views through shifts, staging, tiles, in-place pairs or mapped tails.
fn check_plain(key: &FusedKey, tail: Tail) -> Result<()> {
    let plain = key.subs.is_empty() && key.in_place.is_empty() && key.staging.is_none() && key.tile.is_none() && !key.runs;
    let tail_ok = matches!((&key.tail, &tail), (Tail::Store, Tail::Store) | (Tail::Reduce(_), Tail::Reduce(_)));
    if plain && tail_ok {
        Ok(())
    } else {
        Err(LumaError::Gpu("host executor: the program needs planning the aux context does not do (shifts, staging, in-place)".into()))
    }
}


impl HostExec {
    /// Run every candidate program on the host, whatever it costs (tests).
    #[cfg(test)]
    pub(crate) fn set_force(&self, on: bool) {
        self.force.store(on, Ordering::Relaxed);
    }

    /// Apply the one-off gate of the stages over unified memory although they are forced.
    #[cfg(test)]
    pub(crate) fn set_gated(&self, on: bool) {
        self.gated.store(on, Ordering::Relaxed);
    }
}

/// Whether the program's result is bit-identical wherever it is computed: only ops of the measured exact set (IEEE `+ - *`,
/// `min`/`max`, `abs`, `neg`, rounding to integer, comparisons, `select`, casts, integer and bit operations; `sqrt` is not: the
/// corpus found the CPU's differing by one ulp from CUDA's and wgpu's, and a device's `/` is not required to round correctly either), and no float
/// multiplication feeding a float addition or subtraction (a device may contract the pair into an `fma`, the CPU does not).
pub(crate) fn host_exact(key: &FusedKey) -> bool {
    let (mut mul, mut add) = (false, false);
    for instr in key.instrs.iter() {
        let float = matches!(instr.op.ty, super::ElemTy::F32);
        match instr.op.kind {
            OpKind::Unary(op) => {
                if !matches!(op, UnOp::Neg | UnOp::Abs | UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Round | UnOp::Sign | UnOp::Id) {
                    return false;
                }
            }
            OpKind::Binary(op) => match op {
                BinOp::Mul => mul |= float,
                BinOp::Add | BinOp::Sub => add |= float,
                BinOp::Min | BinOp::Max => {}
                op if op.is_bitwise() => {}
                _ => return false,
            },
            OpKind::Compare(_) | OpKind::Select | OpKind::Cast(_) | OpKind::Classify(_) => {}
            _ => return false,
        }
    }
    // Reductions: only min and max are order-free (a float sum or product depends on the order).
    if let Tail::Reduce(ops) = &key.tail
        && !ops.as_slice().iter().all(|op| matches!(op, crate::builtin::ReduceOp::Min | crate::builtin::ReduceOp::Max))
    {
        return false;
    }
    !(mul && add)
}

/// Measured on the 3090 and the 3080 Laptop (`jit/hostexec`): the CPU backend's reductions run at about 8 GB/s of input, a fourth of
/// its elementwise rate, so reductions are priced at it (W3-HOSTCPU measurement).
pub(crate) const CPU_REDUCE_GBS: f64 = 8.0;

/// Most elements a stage over unified memory runs on the host for: about 1 MiB of floats an array, above which the device's bandwidth
/// and arithmetic beat the CPU's threads.
const UMA_MAX_ELEMS: usize = 262_144;

/// Whether a test forces the host stages whatever the pricing says (see [`HostExec::set_force`]).
#[cfg(test)]
fn forcing(ctx: &Context) -> bool {
    ctx.host_exec().is_some_and(|exec| exec.force.load(Ordering::Relaxed))
}

#[cfg(not(test))]
fn forcing(_: &Context) -> bool {
    false
}

/// [`forcing`] where the context lets the host stage over device buffers go at all.
fn forced(ctx: &Context) -> bool {
    forcing(ctx) && ctx.zero_copy() && !ctx.is_cpu() && !ctx.recording_here() && !ctx.check_finite() && !ctx.is_profiling()
}

/// Whether a GPU context whose memory the host addresses lets the host stage over device buffers run: where `Context::can_run_on_host`
/// holds (the gate of every host route, which the plan cache and the follow path stand aside for), and the decisions may follow the GPU's
/// timing (no device state pinned for a test or a persona). The crate's tests keep to the device unless `LUMA_HOST_FAST=on` or they force.
fn uma_open(ctx: &Context) -> bool {
    ctx.host_paths_measured() && (forced(ctx) || ctx.can_run_on_host()) && ctx.jit().policy.online() && !ctx.gpu_state_pinned()
}

/// Slots of [`HostSites`] (a power of two).
const HOST_SITES: usize = 256;

/// What a context knows of its host stages over unified memory before the aux CPU context exists: how many times each program (by its
/// [`FusedKey::shape`]) was a stage the host would win, whether the aux context is being opened or is open, and what the stages have been
/// seen to be part of (see [`idle_launch_ns`]). Read and written without a lock: a race costs a stage that goes a call early or late,
/// never a wrong result.
#[derive(Debug)]
pub(crate) struct HostSites {
    calls: [AtomicU32; HOST_SITES],
    /// Per program, how many results of its host stages a device command bound (see [`HostSites::note_fed`]).
    fed: [AtomicU8; HOST_SITES],
    /// A thread was started to open the aux context (see [`HostSites::open_in_background`]).
    opening: AtomicBool,
    /// The aux context is open: the stages may use it.
    opened: AtomicBool,
    /// The aux context could not be opened (or `LUMA_HOST_EXEC` closes it): no stage over unified memory goes to the host.
    failed: AtomicBool,
    /// Host stages in a row with none on the device between them.
    streak: AtomicU32,
}

impl Default for HostSites {
    fn default() -> Self {
        HostSites {
            calls: std::array::from_fn(|_| AtomicU32::new(0)),
            fed: std::array::from_fn(|_| AtomicU8::new(0)),
            opening: AtomicBool::new(false),
            opened: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            streak: AtomicU32::new(0),
        }
    }
}

impl HostSites {
    /// The slot of the program (or product site) of `shape`.
    pub(crate) fn slot(shape: u64) -> usize {
        (shape.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
    }

    /// Counts a call of the program in `slot` that the host would win, and returns the calls before it.
    fn note_call(&self, slot: usize) -> u32 {
        self.calls[slot].fetch_add(1, Ordering::Relaxed)
    }

    /// The user read the result of a host stage: the run of host stages with no wait between them ends.
    pub(crate) fn note_read(&self) {
        self.streak.store(0, Ordering::Relaxed);
    }

    /// A device command bound the result of a host stage of the program in `slot`: its results feed kernels.
    pub(crate) fn note_fed(&self, slot: usize) {
        let fed = &self.fed[slot];
        fed.store(fed.load(Ordering::Relaxed).saturating_add(1), Ordering::Relaxed);
    }

    /// Whether the results of the host stages in `slot` fed device work often enough (see [`FED`]) for the device to be a pipeline there.
    pub(crate) fn is_pipeline(&self, slot: usize) -> bool {
        self.fed[slot].load(Ordering::Relaxed) >= FED
    }

    /// Opens the aux CPU context on a thread of its own, once: it takes 7 to 13 ms (worker threads, code generator), which no call waits
    /// for; the stages go on the device until it is open (a call of a program that is called once never starts it, see [`paid_back`]).
    fn open_in_background(&self, ctx: &Context) {
        if self.opening.swap(true, Ordering::Relaxed) {
            return;
        }
        let ctx = ctx.clone();
        let started = std::thread::Builder::new().name("luma-host-open".into()).spawn(move || {
            let sites = &ctx.jit().host_sites;
            match ctx.host_exec() {
                Some(_) => sites.opened.store(true, Ordering::Release),
                None => sites.failed.store(true, Ordering::Relaxed),
            }
        });
        if started.is_err() {
            self.failed.store(true, Ordering::Relaxed);
        }
    }
}

/// Thousands of host instructions of the one-off work of the first host stage of a context, opening the aux CPU context (its worker threads
/// and code generator: 7 to 13 ms on the M5 Pro, where H1 is 126 ns a kinstr), and of the first stage of a program, compiling it there
/// (0.4 to 0.8 ms, on the calling thread). A stage that opens nothing and compiles nothing pays neither.
const OPEN_KINSTR: f64 = 64_000.0;
const COMPILE_KINSTR: f64 = 5_600.0;

/// Whether this call of a program (`shape`) may start its host stage: the one-off work of the first (`open`: the aux CPU context is open,
/// `built`: the program is built on it) is paid back by what the calls gain (`gain_ns`, the model's), as a lazy product's site waits for its
/// first probe: the calls the one-off work needs, rounded up to a power of two and at most seven. What a longer wait would save is that work,
/// and what it would cost is every call a stage that does gain waits. Counts the call.
fn paid_back(ctx: &Context, slot: usize, open: bool, built: bool, gain_ns: f64) -> bool {
    let one_off_ns = ctx.params().host_ns_per_kinstr * (if open { 0.0 } else { OPEN_KINSTR } + if built { 0.0 } else { COMPILE_KINSTR });
    let wait = period_log2(one_off_ns, gain_ns).min(MAX_FIRST_WAIT_LOG2);
    ctx.jit().host_sites.note_call(slot) >= (1u32 << wait) - 1
}

/// Whether a test lets a forced stage go without waiting for the one-off work to be paid back.
#[cfg(test)]
fn gate_bypassed(ctx: &Context) -> bool {
    ctx.host_exec().is_some_and(|exec| exec.force.load(Ordering::Relaxed) && !exec.gated.load(Ordering::Relaxed))
}

#[cfg(not(test))]
fn gate_bypassed(_: &Context) -> bool {
    false
}

/// Host stages in a row (over unified memory, no device stage and no readback of a result between them) after which the next goes on the device: the
/// host spends about 30 us on a stage of 2^17 floats that the device records in 3, and the device's one wait costs about 150 us, so after
/// six stages the host has spent what the wait would have (measured on the M5 Pro).
const HOST_STREAK: u32 = 6;

/// Results of a program's host stages that device commands bound (see [`HostSites::note_fed`]) after which the program is a pipeline: its
/// results feed kernels, so that running it on the device saves no wait (`cfd/poisson/cg2d_iterate` 320x256: a host stage in each iteration
/// of a loop that reads back a dot product was 0.43 to 0.58 ms).
const FED: u8 = 2;

/// What the device charges before its kernel when it is idle: a command buffer to commit and, with probability [`placement::PHI`], the wait for
/// it before the host reads the result, which unified memory does not shorten (measured on the M5 Pro: a map over 2^17 floats is 120 to
/// 175 us to the host, 11 to 15 us pipelined). `None` where the device is a pipeline, which a launch costs `submit_ns` and no wait: behind
/// work in flight, after a run of host stages, or for a program whose results are seen to feed device work. The host does not win there.
fn idle_launch_ns(ctx: &Context, sites: &HostSites, slot: usize) -> Option<f64> {
    if ctx.gpu_busy() || ctx.hal().pending_dispatches() > 0 {
        sites.streak.store(0, Ordering::Relaxed);
        return None;
    }
    if sites.is_pipeline(slot) {
        return None;
    }
    // This stage goes on the device and ends the run.
    if sites.streak.load(Ordering::Relaxed) >= HOST_STREAK {
        sites.streak.store(0, Ordering::Relaxed);
        return None;
    }
    let params = ctx.params();
    Some(ctx.launch_ns() + params.flush_ns + placement::PHI * params.sync_ns)
}

/// Runs the store program `fused` of a node of `len` elements on the aux CPU context if every input is held in host memory
/// (`State::Host`) or, over unified memory, in a device buffer the GPU is not working on, the program is host-exact (or `+host`
/// numerics allow otherwise), there is room for the result and the pricing prefers the host by more than the hysteresis. Over unified
/// memory the result is written straight into a shared device buffer (the next kernel binds it as it is); else it stays in host memory
/// (`State::Host`). Nothing is copied or downloaded. `None` (nothing done) otherwise; the caller then runs the program as usual.
/// Over unified memory a program that would open the CPU context or compile on it waits until what the calls gain pays that back
/// ([`paid_back`]), and until then is priced against the device's own memory: nothing is opened for a program that is called once.
/// The candidates are recorded in a `Schedule` decision.
pub(super) fn try_store(ctx: &Context, fused: &Fused, len: usize, name: &'static str, location: &'static Location<'static>) -> Option<std::result::Result<Storage, crate::array::Failure>> {
    if len == 0 || fused.key.outputs.len() != 1 || check_plain(&fused.key, Tail::Store).is_err() || fused.inputs.is_empty() {
        return None;
    }
    let uma = len <= UMA_MAX_ELEMS && uma_open(ctx);
    let sites = &ctx.jit().host_sites;
    let slot = HostSites::slot(fused.key.shape);
    // Over unified memory a device that is a pipeline (see [`idle_launch_ns`]) takes the stage before anything is read or priced.
    let idle_ns = if uma { idle_launch_ns(ctx, sites, slot) } else { Some(ctx.launch_ns()) };
    if uma && (sites.failed.load(Ordering::Relaxed) || idle_ns.is_none() && !forcing(ctx)) {
        return None;
    }
    let out_ty = fused.key.instrs[fused.key.outputs[0] as usize].op.out_ty();
    let layout = out_ty.layout();
    let out_bytes = layout.bytes(len);
    // A result in one buffer of the context: `Storage::alloc_host` makes a single segment.
    if uma && out_bytes > ctx.segment_bytes() {
        return None;
    }
    let inexact = !host_exact(&fused.key) && !ctx.numerics().host_placement();
    // Over unified memory a program that would not be run on the host anyway does not open the CPU context (a few milliseconds).
    if uma && inexact {
        if ctx.jit().recording_decisions() {
            ctx.jit().note_decision(Decision::new(name, location, DecisionSite::Schedule, "device").candidate("host", crate::profile::Verdict::Rejected("numerics")));
        }
        return None;
    }
    // Inputs: every one a single segment of `len` elements the host reads in place until the run is done.
    let mut reads = Vec::with_capacity(fused.inputs.len());
    let mut in_bytes = 0u64;
    for input in &fused.inputs {
        if input.segments() != 1 || input.len() != len {
            return None;
        }
        let segment = input.segment(0);
        let read = if uma { segment.uma_read()? } else { segment.host_read()? };
        in_bytes += read.as_slice().len() as u64;
        reads.push(read);
    }
    let refused = if !uma && !ctx.pager().host_room(out_bytes) {
        Some("host budget")
    } else if inexact {
        Some("numerics")
    } else {
        None
    };
    // Over unified memory the aux context is opened on a thread of its own once a program is called enough to pay for it; the stages before
    // it is open are priced with the host as fast as the device's memory allows, and go on the device.
    let open = !uma || sites.opened.load(Ordering::Acquire);
    let mut exec = if open { Some(ctx.host_exec()?) } else { None };
    let work = Work { in_bytes: if uma { [0, in_bytes, 0, 0] } else { [0, 0, in_bytes, 0] }, out_bytes, len: len as u64, weight: fused.key.instrs.len() as f64, reduce: false };
    let rates = Rates::of(ctx);
    let dev = ctx.cost_model();
    let touched = (in_bytes + out_bytes) as f64;
    let kernel_ns = (touched / dev.bandwidth_gbs).max(work.weight * len as f64 / dev.f32_ops_per_ns);
    let launch_ns = idle_ns.unwrap_or(ctx.params().submit_ns);
    let force = forcing(ctx);
    let priced = |exec: Option<&HostExec>| {
        let host = match exec {
            Some(exec) => HostEstimate { cpu: exec.cpu.cost_model(), launch_ns: exec.cpu.launch_ns(), learned_ns: None },
            None => HostEstimate { cpu: dev, launch_ns: ctx.params().submit_ns, learned_ns: None },
        };
        let price = placement::price(launch_ns, kernel_ns, &rates, &work, &host, refused);
        let go = refused.is_none() && crate::tuning::forced!(ctx.tuning(), place_host, bool).unwrap_or_else(|| price.host_wins() || force);
        (price, go)
    };
    let (mut price, mut go) = priced(exec);
    if uma && go && !gate_bypassed(ctx) {
        let built = exec.is_some_and(|exec| exec.cpu.jit().kernel_known(&exec.cpu, &fused.key, &fused.scalars));
        if !paid_back(ctx, slot, open, built, price.device_ns - price.host_ns) {
            go = false;
        } else if exec.is_none() {
            sites.open_in_background(ctx);
            go = false;
        }
    } else if uma && go && exec.is_none() {
        // A test that forces the stage and does not wait for what it pays for.
        exec = Some(ctx.host_exec()?);
        sites.opened.store(true, Ordering::Release);
        (price, go) = priced(exec);
    }
    if uma {
        if go {
            sites.streak.fetch_add(1, Ordering::Relaxed);
        } else {
            sites.streak.store(0, Ordering::Relaxed);
        }
    }
    if ctx.jit().recording_decisions() {
        let mut decision = Decision::new(name, location, DecisionSite::Schedule, if go { "host" } else { "device" });
        for (label, verdict) in price.candidates() {
            if (label == "host") != go {
                decision = decision.candidate(label, verdict);
            }
        }
        ctx.jit().note_decision(decision);
    }
    if !go {
        return None;
    }
    let exec = exec?;
    let slices: Vec<&[u8]> = reads.iter().map(crate::gpu::pager::HostRead::as_slice).collect();
    let copy = Fused { key: fused.key.clone(), inputs: Vec::new(), scalars: fused.scalars.clone(), fused_nodes: Vec::new(), instr_nodes: Vec::new(), sub_roots: Vec::new() };
    let storage = if uma {
        let mut ran = Ok(());
        let storage = Storage::alloc_host(ctx, len, layout, |bytes| ran = exec.run_store(copy, len, &slices, &mut [bytes])).ok()?;
        ran.ok()?;
        storage.segment(0).mark_host_made(slot);
        Arc::into_inner(storage)?
    } else {
        let mut out = HostBytes::filled_by(out_bytes as usize, |dst| {
            // The program writes every byte; the slab is handed over as plain bytes.
            // SAFETY: `MaybeUninit<u8>` and `u8` have the same layout, and the kernel overwrites the whole slab before it is read.
            let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len()) };
            exec.run_store(copy, len, &slices, &mut [bytes])
        });
        let out = match out.as_mut() {
            Ok(_) => out.ok()?,
            Err(_) => return None,
        };
        Storage::from_host(ctx, len, layout, out)?
    };
    drop(slices);
    drop(reads);
    fused.mark_fused();
    Some(Ok(storage))
}

/// The host strategy of [`evaluate`] (W3-HOSTCPU), out of line: taken with data in host memory, or over unified memory.
#[cold]
#[inline(never)]
pub(super) fn try_host(node: &Arc<super::Node>, fused: &Fused) -> Option<Result<Storage, crate::array::Failure>> {
    let ctx = node.context();
    // Over unified memory with nothing spilled, the size and policy gates cost no lock.
    if !ctx.pager().any_host_state() && (node.len() > UMA_MAX_ELEMS || !ctx.jit().policy.online()) {
        return None;
    }
    try_store(ctx, fused, node.len(), node.name, node.location)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ElemTy;
    use crate::profile::Verdict;
    use crate::{Array, ContextOptions};

    /// A context with 64 KiB segments and a 1 MiB budget, so arrays of 16384 floats spill to host memory in a row.
    fn spilling(host_budget: Option<u64>) -> Context {
        Context::with_options(ContextOptions::from_env().calibrate(false).chunk_bytes(1 << 16).memory_budget(1 << 20).host_budget(host_budget)).unwrap()
    }

    const LEN: usize = 16_384;

    fn values(salt: usize) -> Vec<f32> {
        (0..LEN).map(|i| (((i * 7 + salt * 131) % 1021) as f32 - 500.0) * 0.5).collect()
    }

    /// `n` arrays; the first ones are in host memory once the budget is exceeded.
    fn arrays(ctx: &Context, n: usize) -> Vec<Array<f32>> {
        (0..n).map(|k| Array::from_slice_on(ctx, &values(k), LEN).unwrap()).collect()
    }

    #[test]
    fn spilled_inputs_run_on_the_host_and_stay_there() {
        let ctx = spilling(None);
        let Some(exec) = ctx.host_exec() else { return };
        exec.set_force(true);
        let a = arrays(&ctx, 40);
        let before = exec.stats();
        // Host-exact: no multiply feeding an add.
        let c = (&a[0] - &a[1]).abs();
        let want: Vec<f32> = values(0).iter().zip(values(1)).map(|(x, y)| (x - y).abs()).collect();
        assert_eq!(c.to_vec().unwrap(), want);
        let after = exec.stats();
        assert_eq!(after.runs, before.runs + 1, "the program ran on the host");
        assert_eq!(after.imports_copied, before.imports_copied, "64-byte aligned inputs are imported, not copied");
        assert!(after.imports > before.imports);
        // The result is in host memory and a later device kernel uploads it correctly.
        let d = &c * 3.0 + 1.0;
        let want: Vec<f32> = want.iter().map(|v| v * 3.0 + 1.0).collect();
        assert_eq!(d.to_vec().unwrap(), want);
    }

    #[test]
    fn host_and_device_results_are_bit_equal_for_a_corpus() {
        let ctx = spilling(None);
        let Some(exec) = ctx.host_exec() else { return };
        let a = arrays(&ctx, 40);
        // The baseline: the same programs with the host executor off for this context (nothing is forced, and the pricing of a unified-memory
        // or CPU context keeps them on the device).
        type Program = Box<dyn Fn(&Array<f32>, &Array<f32>) -> Array<f32>>;
        let programs: Vec<Program> = vec![
            Box::new(|x, y| x - y),
            Box::new(|x, y| (x - y).abs()),
            Box::new(|x, y| x.maximum(y)),
            Box::new(|x, y| x.minimum(y.abs())),
            Box::new(|x, y| x.floor() - y.ceil()),
            Box::new(|x, y| (x - y).round().abs()),
            Box::new(|x, y| crate::ops::select(&x.gt(y), x, y)),
        ];
        let want: Vec<Vec<f32>> = programs.iter().enumerate().map(|(i, f)| f(&a[2 * i], &a[2 * i + 1]).to_vec().unwrap()).collect();
        exec.set_force(true);
        let a = arrays(&ctx, 40);
        let ran = exec.stats().runs;
        for (i, f) in programs.iter().enumerate() {
            let got = f(&a[2 * i], &a[2 * i + 1]).to_vec().unwrap();
            let bad = got.iter().zip(&want[i]).position(|(g, w)| g.to_bits() != w.to_bits());
            assert!(bad.is_none(), "program {i}: first difference at {:?}: host {:?} device {:?}", bad, bad.map(|k| got[k]), bad.map(|k| want[i][k]));
        }
        assert!(exec.stats().runs > ran, "some ran on the host");
    }

    #[test]
    fn programs_that_may_differ_in_the_last_bits_stay_on_the_device_by_default() {
        let ctx = spilling(None);
        let Some(exec) = ctx.host_exec() else { return };
        exec.set_force(true);
        let a = arrays(&ctx, 40);
        let before = exec.stats().runs;
        ctx.jit().start_decisions();
        let c = a[0].sin();
        let want: Vec<f32> = c.to_vec().unwrap();
        assert_eq!(exec.stats().runs, before, "sin is not host-exact");
        let log = ctx.jit().stop_decisions();
        assert!(
            log.iter().any(|d| d.site == DecisionSite::Schedule && d.chosen == "device" && d.candidates.iter().any(|(l, v)| l == "host" && *v == Verdict::Rejected("numerics"))),
            "{log:?}"
        );
        assert_eq!(want.len(), LEN);
    }

    #[test]
    fn a_misaligned_input_is_copied_and_still_computes_right() {
        let ctx = spilling(None);
        let Some(exec) = ctx.host_exec() else { return };
        let bytes: Vec<u8> = bytemuck::cast_slice::<f32, u8>(&values(3)).to_vec();
        let mut shifted = vec![0u8; bytes.len() + 64];
        let at = (0..64).find(|k| (shifted.as_ptr() as usize + k) % 16 == 4).unwrap();
        shifted[at..at + bytes.len()].copy_from_slice(&bytes);
        let before = exec.stats();
        let storage = exec.input(&shifted[at..at + bytes.len()], LEN, ElemTy::F32.layout()).unwrap();
        assert_eq!(exec.stats().imports_copied, before.imports_copied + 1);
        let got: Vec<f32> = exec.context().read_storage(&storage).unwrap();
        assert_eq!(got, values(3));
    }

    #[test]
    fn outputs_over_the_host_budget_stay_on_the_device() {
        let ctx = spilling(Some(1 << 20));
        let Some(exec) = ctx.host_exec() else { return };
        exec.set_force(true);
        let a = arrays(&ctx, 40);
        // The spilled inputs fill the host budget: no room for the result.
        let before = exec.stats().runs;
        ctx.jit().start_decisions();
        let want: Vec<f32> = values(0).iter().zip(values(1)).map(|(x, y)| (x - y).abs()).collect();
        assert_eq!((&a[0] - &a[1]).abs().to_vec().unwrap(), want);
        let log = ctx.jit().stop_decisions();
        if exec.stats().runs == before {
            assert!(log.iter().any(|d| d.candidates.iter().any(|(l, v)| l == "host" && *v == Verdict::Rejected("host budget"))), "{log:?}");
        }
    }

    /// A GPU context whose memory the host addresses (Apple silicon, `LUMA_BACKEND=metal`), with its host executor; `None` elsewhere.
    fn unified() -> Option<Context> {
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).ok()?;
        (ctx.zero_copy() && !ctx.is_cpu() && ctx.host_exec().is_some()).then_some(ctx)
    }

    fn ramp(n: usize, salt: usize) -> Vec<f32> {
        (0..n).map(|i| (((i * 7 + salt * 131) % 1021) as f32 - 500.0) * 0.5).collect()
    }

    #[test]
    fn an_idle_device_buffer_is_read_in_place_and_the_result_feeds_the_device() {
        let Some(ctx) = unified() else { return };
        let exec = ctx.host_exec().unwrap();
        exec.set_force(true);
        // Above what `host.rs` interprets, so that the program reaches the executor whatever `LUMA_HOST_FAST` says.
        let n = 1 << 17;
        let (a, b) = (Array::from_slice_on(&ctx, &ramp(n, 1), n).unwrap(), Array::from_slice_on(&ctx, &ramp(n, 2), n).unwrap());
        let (before, uploaded) = (exec.stats(), ctx.paging_stats().uploaded_bytes);
        let c = (&a - &b).abs();
        c.eval().unwrap();
        let after = exec.stats();
        assert_eq!(after.runs, before.runs + 1, "the program ran on the host");
        assert_eq!(after.imports, before.imports + 3, "two inputs and the result are shown to the CPU backend in place");
        assert_eq!(after.imports_copied, before.imports_copied);
        assert!(c.storage().ok().unwrap().segment(0).on_device(), "the result is a device buffer");
        // Reading it on the host feeds nothing and ends the run of host stages; a kernel that binds the buffer of a result as it is, or an
        // operation of the host that reads it, tells the stage that its result fed one.
        let fed = || -> u32 { ctx.jit().host_sites.fed.iter().map(|fed| u32::from(fed.load(Ordering::Relaxed))).sum() };
        assert_eq!(ctx.jit().host_sites.streak.load(Ordering::Relaxed), 1, "one host stage in a row");
        assert_eq!(c.to_vec().unwrap().len(), n);
        assert_eq!(ctx.jit().host_sites.streak.load(Ordering::Relaxed), 0, "the user's wait for the result ends the run");
        assert_eq!(fed(), 0, "a readback of an idle buffer feeds nothing");
        let e = a.maximum(&b);
        e.eval().unwrap();
        assert_eq!(exec.stats().runs, after.runs + 1);
        let want: Vec<f32> = ramp(n, 1).iter().zip(ramp(n, 2)).map(|(x, y)| x.max(y) * 3.0 + 1.0).collect();
        assert_eq!((&e * 3.0 + 1.0).to_vec().unwrap(), want);
        assert_eq!(exec.stats().runs, after.runs + 1, "the product ran on the device");
        assert_eq!(fed(), 1, "a kernel that binds the result feeds it");
        assert_eq!(ctx.paging_stats().uploaded_bytes, uploaded, "nothing was uploaded");
        let g = a.minimum(&b);
        g.eval().unwrap();
        assert_eq!(g.storage().ok().unwrap().with_host_bytes(|bytes| bytes.len()), Some(4 * n));
        assert_eq!(fed(), 2, "an operation of the host that reads a result feeds it");
    }

    #[test]
    fn a_program_that_would_open_the_cpu_context_waits_for_its_one_off_work_to_be_paid_back() {
        let Some(ctx) = unified() else { return };
        let exec = ctx.host_exec().unwrap();
        exec.set_force(true);
        exec.set_gated(true);
        // Repeated calls of one program would be replayed by the plan cache (which steps aside where `can_run_on_host` holds).
        ctx.jit().set_plan_cache(false);
        let n = 1 << 17;
        let (a, b) = (Array::from_slice_on(&ctx, &ramp(n, 7), n).unwrap(), Array::from_slice_on(&ctx, &ramp(n, 8), n).unwrap());
        let want: Vec<f32> = ramp(n, 7).iter().zip(ramp(n, 8)).map(|(x, y)| (x - y).abs()).collect();
        let sites = &ctx.jit().host_sites;
        let mut started = None;
        for call in 0..8 {
            let runs = exec.stats().runs;
            let c = (&a - &b).abs();
            c.eval().unwrap();
            // The device kernel of the call reads the inputs: the next call finds them idle.
            ctx.sync().unwrap();
            assert_eq!(c.to_vec().unwrap(), want, "call {call}");
            assert_eq!(exec.stats().runs, runs, "call {call}: until the context is open the program runs on the device");
            if sites.opening.load(Ordering::Relaxed) {
                started = Some(call);
                break;
            }
        }
        let started = started.expect("the calls pay for opening the context within seven calls");
        assert!(started >= 1, "the first call opens nothing");
        // The context is opened on a thread of its own; once it is, and the program is built on it, the calls go to the host.
        let waited = std::time::Instant::now();
        while !sites.opened.load(Ordering::Acquire) {
            assert!(waited.elapsed() < std::time::Duration::from_secs(30), "the context opens");
            std::thread::yield_now();
        }
        let runs = exec.stats().runs;
        let c = (&a - &b).abs();
        c.eval().unwrap();
        assert_eq!(exec.stats().runs, runs + 1, "the program ran on the host");
        assert_eq!(c.to_vec().unwrap(), want);
    }

    #[test]
    fn an_input_the_gpu_is_still_computing_keeps_the_program_on_the_device() {
        let Some(ctx) = unified() else { return };
        let exec = ctx.host_exec().unwrap();
        exec.set_force(true);
        let (rows, k) = (512, 4096);
        let a = Array::from_slice_on(&ctx, &ramp(rows * k, 3), [k, rows]).unwrap();
        let b = Array::from_slice_on(&ctx, &ramp(k * rows, 4), [rows, k]).unwrap();
        let m = a.matmul(&b).matmul(&Array::from_slice_on(&ctx, &ramp(rows * rows, 5), [rows, rows]).unwrap());
        let before = exec.stats().runs;
        let c = (&m - 1.0).abs();
        let got = c.to_vec().unwrap();
        assert_eq!(exec.stats().runs, before, "the matrix product is in flight: the elementwise program follows it on the device");
        let want: Vec<f32> = m.to_vec().unwrap().iter().map(|v| (v - 1.0).abs()).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn a_device_write_waits_for_the_host_that_reads_the_buffer() {
        let Some(ctx) = unified() else { return };
        let n = 1 << 16;
        let x = Array::from_slice_on(&ctx, &ramp(n, 6), n).unwrap();
        let segment = Arc::clone(x.storage().ok().unwrap().segment(0));
        let read = segment.uma_read().expect("an idle buffer of unified memory is readable in place");
        assert!(segment.is_pinned() && segment.uma_read().is_some(), "reads share the buffer; no eviction takes it");
        let writer = {
            let segment = Arc::clone(&segment);
            std::thread::spawn(move || drop(segment.pin().ok().unwrap()))
        };
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(!writer.is_finished(), "a write pin does not go ahead while the host reads the buffer");
        drop(read);
        writer.join().unwrap();
        assert!(!segment.is_pinned());
    }
}
