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
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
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
    /// Tests: run on the host whatever the pricing says (never set outside tests and the residency decision's forcing).
    force: std::sync::atomic::AtomicBool,
    /// Stages run on the host over unified memory with none on the device in between (see [`device_launch_ns`]).
    streak: AtomicU32,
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
        Some(HostExec { cpu, force: std::sync::atomic::AtomicBool::new(false), streak: AtomicU32::new(0), imports: AtomicU64::new(0), copied: AtomicU64::new(0), runs: AtomicU64::new(0) })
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

/// Whether a test asked for the host stages: it forced them (see [`HostExec::set_force`]).
#[cfg(test)]
fn forced(ctx: &Context) -> bool {
    ctx.host_exec().is_some_and(|exec| exec.force.load(Ordering::Relaxed)) && ctx.zero_copy() && !ctx.is_cpu() && !ctx.recording_here() && !ctx.check_finite() && !ctx.is_profiling()
}

#[cfg(not(test))]
fn forced(_: &Context) -> bool {
    false
}

/// Whether a GPU context whose memory the host addresses lets the host stage over device buffers run: where `Context::can_run_on_host`
/// holds (the gate of every host route, which the plan cache and the follow path stand aside for), and the decisions may follow the GPU's
/// timing (no device state pinned for a test or a persona). The crate's tests keep to the device unless `LUMA_HOST_FAST=on` or they force.
fn uma_open(ctx: &Context) -> bool {
    (forced(ctx) || ctx.can_run_on_host()) && ctx.jit().policy.online() && !ctx.gpu_state_pinned()
}

/// Host stages in a row (over unified memory, nothing on the device between them) after which the device is priced as a pipeline: the
/// host spends about 30 us on a stage of 2^17 floats that the device records in 3, and the device's one wait costs about 150 us, so after
/// six stages the host has spent what the wait would have (measured on the M5 Pro).
const HOST_STREAK: u32 = 6;

/// What the device charges before its kernel: behind work in flight, or after a run of host stages, one more dispatch (`submit_ns`; the
/// result is waited for with the rest of the queue); idle, a command buffer to commit and, with probability [`placement::PHI`], the wait
/// for it before the host reads the result, which unified memory does not shorten (measured on the M5 Pro: a map over 2^17 floats is
/// 120 to 175 us to the host, 11 to 15 us pipelined).
fn device_launch_ns(ctx: &Context, exec: &HostExec) -> f64 {
    let params = ctx.params();
    if ctx.gpu_busy() || ctx.hal().pending_dispatches() > 0 {
        exec.streak.store(0, Ordering::Relaxed);
        params.submit_ns
    } else if exec.streak.load(Ordering::Relaxed) >= HOST_STREAK {
        params.submit_ns
    } else {
        ctx.launch_ns() + params.flush_ns + placement::PHI * params.sync_ns
    }
}

/// Runs the store program `fused` of a node of `len` elements on the aux CPU context if every input is held in host memory
/// (`State::Host`) or, over unified memory, in a device buffer the GPU is not working on, the program is host-exact (or `+host`
/// numerics allow otherwise), there is room for the result and the pricing prefers the host by more than the hysteresis. Over unified
/// memory the result is written straight into a shared device buffer (the next kernel binds it as it is); else it stays in host memory
/// (`State::Host`). Nothing is copied or downloaded. `None` (nothing done) otherwise; the caller then runs the program as usual.
/// The candidates are recorded in a `Schedule` decision.
pub(super) fn try_store(ctx: &Context, fused: &Fused, len: usize, name: &'static str, location: &'static Location<'static>) -> Option<std::result::Result<Storage, crate::array::Failure>> {
    if len == 0 || fused.key.outputs.len() != 1 || check_plain(&fused.key, Tail::Store).is_err() || fused.inputs.is_empty() {
        return None;
    }
    let uma = len <= UMA_MAX_ELEMS && uma_open(ctx);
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
    let exec = ctx.host_exec()?;
    let work = Work { in_bytes: if uma { [0, in_bytes, 0, 0] } else { [0, 0, in_bytes, 0] }, out_bytes, len: len as u64, weight: fused.key.instrs.len() as f64, reduce: false };
    let rates = Rates::of(ctx);
    let dev = ctx.cost_model();
    let touched = (in_bytes + out_bytes) as f64;
    let kernel_ns = (touched / dev.bandwidth_gbs).max(work.weight * len as f64 / dev.f32_ops_per_ns);
    let launch_ns = if uma { device_launch_ns(ctx, exec) } else { ctx.launch_ns() };
    let price = placement::price(launch_ns, kernel_ns, &rates, &work, &HostEstimate { cpu: exec.cpu.cost_model(), launch_ns: exec.cpu.launch_ns(), learned_ns: None }, refused);
    let go = refused.is_none() && crate::tuning::forced!(ctx.tuning(), place_host, bool).unwrap_or_else(|| price.host_wins() || exec.force.load(Ordering::Relaxed));
    if uma {
        if go {
            exec.streak.fetch_add(1, Ordering::Relaxed);
        } else {
            exec.streak.store(0, Ordering::Relaxed);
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
    let slices: Vec<&[u8]> = reads.iter().map(crate::gpu::pager::HostRead::as_slice).collect();
    let copy = Fused { key: fused.key.clone(), inputs: Vec::new(), scalars: fused.scalars.clone(), fused_nodes: Vec::new(), instr_nodes: Vec::new(), sub_roots: Vec::new() };
    let storage = if uma {
        let mut ran = Ok(());
        let storage = Storage::alloc_host(ctx, len, layout, |bytes| ran = exec.run_store(copy, len, &slices, &mut [bytes])).ok()?;
        ran.ok()?;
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
        // The next kernel binds that buffer as it is.
        exec.set_force(false);
        let want: Vec<f32> = ramp(n, 1).iter().zip(ramp(n, 2)).map(|(x, y)| (x - y).abs() * 3.0 + 1.0).collect();
        assert_eq!((&c * 3.0 + 1.0).to_vec().unwrap(), want);
        assert_eq!(exec.stats().runs, after.runs, "the second program ran on the device");
        assert_eq!(ctx.paging_stats().uploaded_bytes, uploaded, "nothing was uploaded");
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
