use std::time::Duration;

use super::batch::{BATCH_LIMIT, SUBMIT_HOLD};
use super::transfer::{SYNC_SPIN_MIN, WAIT_SAMPLES};
use super::*;
use crate::array::Array;

/// A context with the calibration off and the cost model pinned, so that kernel counts do not
/// depend on the machine.
fn ctx() -> Context {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

#[test]
fn spin_budget_follows_the_recent_waits_up_to_the_cap() {
    let waits = WaitHistory::new();
    assert_eq!(waits.budget(), SYNC_SPIN_MIN);

    // Short waits keep the minimum; one of 1 ms makes the next ones poll for 1.5 ms.
    waits.record(Duration::from_micros(80));
    assert_eq!(waits.budget(), SYNC_SPIN_MIN);
    waits.record(Duration::from_millis(1));
    assert_eq!(waits.budget(), Duration::from_micros(1500));

    // Waits too long to be caught by polling fall back to the minimum.
    waits.record(Duration::from_millis(3));
    assert_eq!(waits.budget(), SYNC_SPIN_MIN);
    waits.record(Duration::from_secs(5));
    assert_eq!(waits.budget(), SYNC_SPIN_MIN);

    // The outlier is forgotten after `WAIT_SAMPLES` more waits.
    for _ in 0..WAIT_SAMPLES {
        waits.record(Duration::from_micros(200));
    }
    assert_eq!(waits.budget(), SYNC_SPIN_MIN);
    for _ in 0..WAIT_SAMPLES {
        waits.record(Duration::from_millis(2));
    }
    assert_eq!(waits.budget(), Duration::from_millis(3));
}

#[test]
fn recycled_buffers_are_reused_per_size_class_and_usage() {
    let ctx = ctx();

    let a = ctx.alloc_buffer(2400, STORAGE_USAGE).unwrap();
    assert_eq!(a.size(), 4096);
    ctx.recycle(a.clone());

    // Same class and usage: the recycled buffer comes back, even for a different byte size.
    let b = ctx.alloc_buffer(4000, STORAGE_USAGE).unwrap();
    assert_eq!(a, b);

    // Different usage or different class: a new buffer.
    ctx.recycle(b.clone());
    assert_ne!(ctx.alloc_buffer(4000, BufferUsage::MAP_READ | BufferUsage::COPY_DST).unwrap(), a);
    assert_ne!(ctx.alloc_buffer(4100, STORAGE_USAGE).unwrap(), a);
    // ... while the recycled one is still waiting in the pool.
    assert_eq!(ctx.alloc_buffer(4000, STORAGE_USAGE).unwrap(), a);

    // Above 4 KiB classes are eighths of an octave: 5000 and 5100 share 5120, 6200 is in 6656.
    let c = ctx.alloc_buffer(5000, STORAGE_USAGE).unwrap();
    assert_eq!(c.size(), 5120);
    ctx.recycle(c.clone());
    assert_eq!(ctx.alloc_buffer(5100, STORAGE_USAGE).unwrap(), c);
    ctx.recycle(c.clone());
    let d = ctx.alloc_buffer(6200, STORAGE_USAGE).unwrap();
    assert_ne!(d, c);
    assert_eq!(d.size(), 6656);
}

#[test]
fn dropping_an_array_returns_its_buffer_to_the_pool() {
    let ctx = ctx();

    let array = Array::<u32>::zeros_on(&ctx, 600).unwrap();
    let storage = array.buffer().unwrap();
    drop(array);

    let reused = Array::<u32>::zeros_on(&ctx, 1000).unwrap();
    assert_eq!(reused.buffer().unwrap(), storage);
}

#[test]
fn dropped_buffer_is_reused_while_its_readers_are_still_pending() {
    let ctx = ctx();

    let a = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0], 3).unwrap();
    let storage = a.buffer().unwrap();
    let doubled = &a * 2.0;
    // Operators are lazy: record the multiplication (without waiting for it) so that it is
    // pending in the batch, reading a's buffer.
    assert!(doubled.ready().is_ok());
    assert!(ctx.pending_dispatches() > 0, "the multiplication must still be pending");
    drop(a);

    // The new array takes over a's buffer, although the multiplication has not run yet. (A
    // zero-copy buffer is only reusable after the next submission.)
    let b = Array::from_slice_on(&ctx, &[10.0f32, 20.0, 30.0], 3).unwrap();
    if !ctx.zero_copy() {
        assert_eq!(b.buffer().unwrap(), storage);
    }
    assert!(ctx.pending_dispatches() > 0);

    assert_eq!(doubled.to_vec().unwrap(), vec![2.0, 4.0, 6.0]);
    assert_eq!(b.to_vec().unwrap(), vec![10.0, 20.0, 30.0]);
}

#[test]
fn flush_submits_the_pending_batch_and_keeps_the_results() {
    let ctx = ctx();
    ctx.flush().unwrap(); // nothing pending
    assert_eq!(ctx.pending_dispatches(), 0);

    let mut x = Array::<f32>::zeros_on(&ctx, 16).unwrap();
    // A view sharing the buffer makes every compound assignment a dispatch of its own.
    let view = x.reshape(16);
    x += 2.0;
    x *= 3.0;
    assert_eq!(ctx.pending_dispatches(), 2);
    ctx.flush().unwrap();
    assert_eq!(ctx.pending_dispatches(), 0);

    x += 1.0; // recorded after the flush, runs after it
    assert_eq!(ctx.pending_dispatches(), 1);
    assert_eq!(view.to_vec().unwrap(), vec![7.0; 16]);
}

/// Steps of a loop that keep the GPU busy long enough for `eval` to hold some back.
fn eval_busy_loop(ctx: &Context, x: &mut Array<f32>, steps: usize) {
    for _ in 0..steps {
        *x = &*x * 1.0 + 1.0;
        x.eval().unwrap();
    }
    assert!(ctx.pending_dispatches() < SUBMIT_HOLD + 1);
}

#[test]
fn flush_hands_over_what_eval_held_back() {
    let ctx = ctx();
    let mut x = Array::<f32>::zeros_on(&ctx, 1 << 22).unwrap();
    eval_busy_loop(&ctx, &mut x, 40);
    ctx.flush().unwrap();
    assert_eq!(ctx.pending_dispatches(), 0);
    assert_eq!(x.to_vec().unwrap()[..4], [40.0; 4]);
}

#[test]
fn a_waiting_call_completes_a_batch_that_eval_held_back() {
    let ctx = ctx();
    let mut x = Array::<f32>::zeros_on(&ctx, 1 << 22).unwrap();
    eval_busy_loop(&ctx, &mut x, 40);
    assert_eq!(x.to_vec().unwrap()[1 << 21], 40.0);
    assert_eq!(ctx.pending_dispatches(), 0);
}

#[test]
fn eval_hands_over_one_array_and_leaves_other_lazy_arrays_lazy() {
    let ctx = ctx();
    let x = Array::<f32>::full_on(&ctx, 16, 1.0).unwrap();
    let wanted = &x + 1.0;
    let unrelated = &x * 3.0;
    wanted.eval().unwrap();
    // Unlike `flush`, `eval` does not evaluate the other array.
    assert!(wanted.pending().is_none());
    assert!(unrelated.pending().is_some());
    ctx.flush().unwrap();
    assert_eq!(ctx.pending_dispatches(), 0);
    assert!(unrelated.pending().is_none());
    assert_eq!(wanted.to_vec().unwrap(), vec![2.0; 16]);
    assert_eq!(unrelated.to_vec().unwrap(), vec![3.0; 16]);
}

#[test]
fn one_pass_per_batch_and_bound_state_survive_interleaved_commands() {
    // Uploads and clears between launches end the pass; the launches after them start a new
    // one and must bind everything again.
    let ctx = ctx();
    let mut x = Array::<f32>::zeros_on(&ctx, 8).unwrap();
    for i in 0..50 {
        x += 1.0;
        let y = Array::from_slice_on(&ctx, &[i as f32; 8], 8).unwrap();
        x += &y;
        let z = Array::<f32>::zeros_on(&ctx, 8).unwrap();
        x += &z;
    }
    let want: f32 = (0..50).map(|i| 1.0 + i as f32).sum();
    assert_eq!(x.to_vec().unwrap(), vec![want; 8]);
}

#[test]
fn batch_is_submitted_at_the_dispatch_limit() {
    let ctx = ctx();
    let mut x = Array::<f32>::zeros_on(&ctx, 8).unwrap();
    // A second array shares the buffer, so every `+=` is a dispatch of its own.
    let _view = x.reshape(8);
    for i in 0..BATCH_LIMIT * 2 + 5 {
        x += 1.0;
        assert!(ctx.pending_dispatches() < BATCH_LIMIT, "after {i} operations");
    }
    assert_eq!(x.to_vec().unwrap(), vec![(BATCH_LIMIT * 2 + 5) as f32; 8]);
    assert_eq!(ctx.pending_dispatches(), 0);
}

#[test]
fn uniform_slots_beyond_the_prefix_copy_reach_the_gpu() {
    // The first slots of a batch are copied by its own command buffer, the rest by a separate
    // one. A launch takes one slot and the grid of the shared size one more; with 256-byte
    // slots `UNIFORM_PREFIX` holds 15 launches.
    let ctx = ctx();
    for launches in [1usize, 15, 16, 17, 40, 100] {
        let mut x = Array::<f32>::zeros_on(&ctx, 8).unwrap();
        let _view = x.reshape(8);
        for i in 1..=launches {
            x += i as f32;
        }
        let want: f32 = (1..=launches).map(|i| i as f32).sum();
        assert_eq!(x.to_vec().unwrap(), vec![want; 8], "{launches} launches");
    }
}

#[test]
fn postponing_stops_under_memory_pressure() {
    use super::batch::postpone;
    assert!(postpone(true, 0, SUBMIT_HOLD, false));
    assert!(!postpone(true, 0, SUBMIT_HOLD, true));
    assert!(!postpone(false, 0, SUBMIT_HOLD, false));
    assert!(!postpone(true, SUBMIT_HOLD, SUBMIT_HOLD, false));
}

#[test]
fn calibration_off_gives_the_profile_fallback() {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    assert_eq!(ctx.cost_model(), CostModel::fallback(ctx.tuning().profile));
}

#[test]
fn calibration_is_measured_once_per_device() {
    let first = Context::with_options(ContextOptions::from_env().calibrate(true)).unwrap();
    let cell = first.device_cost();
    let measured = *cell.get().expect("the context calibrated its device");
    assert_eq!(measured, first.cost_model());
    drop(first);
    let second = Context::with_options(ContextOptions::from_env().calibrate(true)).unwrap();
    // A pooled device keeps its calibration: the second context reads the same cell.
    if Arc::ptr_eq(&cell, &second.device_cost()) {
        assert_eq!(second.cost_model(), measured);
    }
}

impl Context {
    /// Replaces the cost model, with the launch of `DeviceParams::TEST` (a call of 2.9 us), which the tests that pin a model have always had.
    /// The device parameters ([`Context::params`]) stay what the device measured.
    pub(crate) fn set_cost_model(&self, model: CostModel) {
        self.jit().set_cost_override(model, DeviceParams::TEST.launch_ns());
    }

    /// Sets what a launch costs (`DeviceParams::launch_ns`) over the cost model in force.
    pub(crate) fn set_launch_ns(&self, launch_ns: f64) {
        self.jit().set_cost_override(self.cost_model(), launch_ns);
    }
}

#[test]
fn the_cost_model_can_be_overridden_in_tests() {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    let model = CostModel::TEST.with(|m| { m.bandwidth_gbs = 123.0; });
    ctx.set_cost_model(model);
    assert_eq!(ctx.cost_model(), model);
    ctx.set_launch_ns(123_000.0);
    assert_eq!(ctx.launch_ns(), 123_000.0);
    assert_eq!(ctx.cost_model(), model, "the launch is not in the model");
}

/// Every thread that shares a context has a recording of its own: one thread recording neither stops the
/// others from starting theirs nor captures their launches, and a thread's recording cannot be started twice.
#[test]
fn threads_record_side_by_side() {
    let ctx = ctx();
    let threads = 4;
    let barrier = std::sync::Barrier::new(threads);
    // Nothing is asserted before the last barrier: a thread that stopped would leave the others waiting.
    let outcomes: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..threads)
            .map(|t| {
                let (ctx, barrier) = (&ctx, &barrier);
                scope.spawn(move || {
                    let x = Array::from_slice_on(ctx, &vec![1.0f32; 16 + t], 16 + t).unwrap();
                    x.eval().unwrap();
                    let began = ctx.begin_recording(Vec::new());
                    let twice = ctx.begin_recording(Vec::new());
                    // Everyone is recording now.
                    barrier.wait();
                    for _ in 0..t + 1 {
                        let y = &x * 2.0;
                        crate::jit::force(&[&y]).unwrap_or_else(|_| panic!("thread {t} could not launch"));
                    }
                    barrier.wait();
                    let (here, recorded) = (ctx.recording_here(), ctx.recorded());
                    let commands = ctx.end_recording().map(|recording| recording.cmds.len());
                    let (still_here, ended_twice) = (ctx.recording_here(), ctx.end_recording().is_some());
                    // Once it ended, the thread can record again.
                    let again = ctx.begin_recording(Vec::new()) && ctx.end_recording().is_some();
                    (began, twice, here, recorded, commands, still_here, ended_twice, again)
                })
            })
            .collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    for (t, (began, twice, here, recorded, commands, still_here, ended_twice, again)) in outcomes.into_iter().enumerate() {
        assert!(began, "thread {t} could not start a recording");
        assert!(!twice, "a thread has one recording per context");
        assert!(here);
        assert_eq!(recorded, t + 1, "thread {t} captured launches of others or lost its own");
        assert_eq!(commands, Some(t + 1));
        assert!(!still_here && !ended_twice);
        assert!(again);
    }
}

/// A recording that was aborted stays out of the way of a new one until its owner ends it, and only the
/// owner's launches ran in the meantime.
#[test]
fn aborting_a_recording_concerns_only_its_thread() {
    let ctx = ctx();
    let x = Array::from_slice_on(&ctx, &[1.0f32; 8], 8).unwrap();
    x.eval().unwrap();
    assert!(ctx.begin_recording(Vec::new()));
    let y = &x * 3.0;
    crate::jit::force(&[&y]).unwrap_or_else(|_| panic!("launch"));
    assert_eq!(ctx.recorded(), 1);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // Another thread's sync and readback do not abort this thread's recording.
            let z = Array::from_slice_on(&ctx, &[2.0f32; 8], 8).unwrap();
            assert_eq!((&z + 1.0).to_vec().unwrap(), vec![3.0; 8]);
            ctx.sync().unwrap();
        });
    });
    assert!(ctx.recording_here());
    assert_eq!(ctx.recorded(), 1);
    // Its own readback does: the captured launch runs, and the recording is aborted, not ended.
    assert_eq!(y.to_vec().unwrap(), vec![3.0; 8]);
    assert!(!ctx.recording_here());
    assert!(!ctx.begin_recording(Vec::new()), "an aborted recording stays until its owner ends it");
    assert!(ctx.end_recording().is_none());
    assert!(ctx.begin_recording(Vec::new()));
    assert!(ctx.end_recording().is_some());
}

/// A seed copy that fails for a reason that is no transfer's (here: no memory, the error the source's data is lost with) leaves the probe lost, not empty:
/// the abort reports the error, and every later use of the probe fails with it instead of computing on what was never copied.
#[test]
fn a_failed_seed_copy_of_an_aborted_recording_poisons_the_probe() {
    let ctx = ctx();
    let x = Array::from_slice_on(&ctx, &[1.0f32; 8], 8).unwrap();
    x.eval().unwrap();
    let probe = x.fresh_probe().unwrap_or_else(|_| panic!("probe"));
    let (from, to) = (Arc::clone(x.storage().unwrap_or_else(|_| panic!("storage"))), Arc::clone(probe.storage().unwrap_or_else(|_| panic!("storage"))));
    assert!(ctx.begin_recording(vec![(Arc::clone(&from), Arc::clone(&to))]));
    from.poison_segments(&Arc::new(LumaError::OutOfMemory { requested: 32 }));
    let error = ctx.abort_recording_for("test").expect_err("the seed copy reads lost data");
    assert!(matches!(error, LumaError::OutOfMemory { .. }), "{error}");
    for pin in [to.pin_quiet(0), to.pin_read(0)] {
        assert!(matches!(pin.map(|_| ()), Err(LumaError::OutOfMemory { .. })), "a probe the seed never reached is readable");
    }
    assert!(ctx.end_recording().is_none());
}

/// A kernel of luma's own whose module declares a uniform its entry point never reads: the
/// pipeline layout has no binding for it, so the launch binds the arguments the shader uses and
/// skips the rest, whichever of them it is.
#[test]
fn a_launch_binds_exactly_the_bindings_the_shader_reads() {
    let ctx = ctx();
    let build = |source: &str| kernel::build_core(&ctx, &KernelKey::new(source.to_owned(), "main", None), Some("probe"), luma_core::KernelTrust::Trusted).unwrap();
    // The uniform at the end is unread.
    let tail = build(
        "struct Params { s0: u32, }
         @group(1) @binding(0) var<storage, read_write> out0: array<u32>;
         @group(1) @binding(1) var<storage, read> in0: array<u32>;
         @group(1) @binding(2) var<uniform> p: Params;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
             if (gid.x >= luma.size.x) { return; }
             out0[gid.x] = in0[gid.x] + 1u;
         }",
    );
    // The input in the middle is unread.
    let middle = build(
        "struct Params { s0: u32, }
         @group(1) @binding(0) var<storage, read_write> out0: array<u32>;
         @group(1) @binding(1) var<storage, read> in0: array<u32>;
         @group(1) @binding(2) var<uniform> p: Params;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
             if (gid.x >= luma.size.x) { return; }
             out0[gid.x] = p.s0;
         }",
    );
    let input = ctx.alloc_buffer(256, STORAGE_USAGE).unwrap();
    ctx.upload(&input, bytemuck::cast_slice(&[41u32; 64])).unwrap();
    let uniform = 7u32.to_le_bytes();
    let outputs: Vec<Buffer> = (0..4).map(|_| ctx.alloc_buffer(256, STORAGE_USAGE).unwrap()).collect();
    fn args<'a>(out: &'a Buffer, input: &'a Buffer, uniform: &'a [u8]) -> [RawArg<'a>; 3] {
        [RawArg::write(out, 256), RawArg::read(input, 256), RawArg::Uniform(uniform)]
    }

    // Good launches around bad ones, all in one batch: the bad ones are errors of their own, and
    // the work recorded before and after them still runs.
    ctx.launch(&tail, [1, 1, 1], [64, 1, 1], &args(&outputs[0], &input, &uniform)).unwrap();
    let short = [RawArg::write(&outputs[1], 256), RawArg::read(&input, 256)];
    assert!(matches!(ctx.launch(&tail, [1, 1, 1], [64, 1, 1], &short), Err(LumaError::KernelArgCount { expected: 3, actual: 2 })));
    let wrong = [RawArg::write(&outputs[1], 256), RawArg::Uniform(&uniform), RawArg::Uniform(&uniform)];
    assert!(matches!(ctx.launch(&tail, [1, 1, 1], [64, 1, 1], &wrong), Err(LumaError::KernelBinding(_))));
    ctx.launch(&middle, [1, 1, 1], [64, 1, 1], &args(&outputs[2], &input, &uniform)).unwrap();
    ctx.launch(&tail, [1, 1, 1], [64, 1, 1], &args(&outputs[3], &input, &uniform)).unwrap();

    assert_eq!(ctx.read::<u32>(&outputs[0], 256).unwrap(), vec![42; 64]);
    assert_eq!(ctx.read::<u32>(&outputs[2], 256).unwrap(), vec![7; 64]);
    assert_eq!(ctx.read::<u32>(&outputs[3], 256).unwrap(), vec![42; 64]);
}

/// A kernel binds byte ranges of one buffer: it reads one range and writes another of the same
/// buffer, the bind-group cache tells two offsets of a buffer apart, and a misaligned offset is
/// a binding error.
#[test]
fn a_launch_binds_byte_ranges_of_a_buffer() {
    let ctx = ctx();
    let core = kernel::build_core(
        &ctx,
        &KernelKey::new(
            "@group(1) @binding(0) var<storage, read_write> out0: array<u32>;
             @group(1) @binding(1) var<storage, read> in0: array<u32>;
             @compute @workgroup_size(64)
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                 if (gid.x >= luma.size.x) { return; }
                 out0[gid.x] = in0[gid.x] + 1u;
             }"
            .to_owned(),
            "main",
            None,
        ),
        Some("ranges"),
        luma_core::KernelTrust::Trusted,
    )
    .unwrap();
    let align = ctx.hal().storage_offset_align().max(256);
    let words = (align / 4) as usize;
    // [A | B | C | D]: A and C hold data, B and D are written.
    let buffer = ctx.alloc_buffer(4 * align, STORAGE_USAGE).unwrap();
    // wgpu tracks the usage of a whole buffer within a dispatch and rejects one that binds a
    // buffer both for reading and for writing, whatever the ranges: the written ranges go to a
    // second buffer there (same offsets).
    let second = ctx.alloc_buffer(4 * align, STORAGE_USAGE).unwrap();
    let out = if ctx.backend() == BackendKind::Wgpu { &second } else { &buffer };
    let a: Vec<u32> = (0..words as u32).collect();
    let c: Vec<u32> = (0..words as u32).map(|i| i * 10).collect();
    let mut data = vec![0u32; 4 * words];
    data[..words].copy_from_slice(&a);
    data[2 * words..3 * words].copy_from_slice(&c);
    ctx.upload(&buffer, bytemuck::cast_slice(&data)).unwrap();
    // Views of the ranges (`Buffer::at`), made once: a launch binds a view from its offset.
    let read_views: Vec<Buffer> = (0..4).map(|at| buffer.at(at * align)).collect();
    let write_views: Vec<Buffer> = (0..4).map(|at| out.at(at * align)).collect();
    let range = |at: usize| RawArg::read(&read_views[at], align);
    let target = |at: usize| RawArg::write(&write_views[at], align);
    let size = [words as u32, 1, 1];
    let groups = [(words as u32).div_ceil(64), 1, 1];
    ctx.launch(&core, groups, size, &[target(1), range(0)]).unwrap();
    ctx.launch(&core, groups, size, &[target(3), range(2)]).unwrap();
    // The first launch again, so the cached bind group of (buffer, 0..) is hit after (buffer, 2..).
    ctx.launch(&core, groups, size, &[target(1), range(0)]).unwrap();
    let got = ctx.read::<u32>(&buffer, 4 * align).unwrap();
    let written = ctx.read::<u32>(out, 4 * align).unwrap();
    assert_eq!(&got[..words], &a[..], "A is untouched");
    assert_eq!(written[words..2 * words], a.iter().map(|x| x + 1).collect::<Vec<_>>()[..]);
    assert_eq!(&got[2 * words..3 * words], &c[..], "C is untouched");
    assert_eq!(written[3 * words..], c.iter().map(|x| x + 1).collect::<Vec<_>>()[..]);

    let (m, o, w1, w01) = (buffer.at(2 * align + 4), buffer.at(3 * align), buffer.at(align), buffer.at(0));
    let misaligned = [RawArg::write(&m, 4), range(0)];
    let result = ctx.launch(&core, [1, 1, 1], [1, 1, 1], &misaligned);
    assert!(matches!(result, Err(LumaError::KernelBinding(_))), "{result:?}");
    let outside = [RawArg::write(&o, 2 * align), range(0)];
    assert!(matches!(ctx.launch(&core, [1, 1, 1], [1, 1, 1], &outside), Err(LumaError::KernelBinding(_))));
    // Overlapping ranges of one buffer still alias.
    let alias = [RawArg::write(&w01, 2 * align), RawArg::read(&w1, align)];
    assert!(matches!(ctx.launch(&core, [1, 1, 1], [1, 1, 1], &alias), Err(LumaError::KernelArgAlias { .. })));
}

/// The device reports its free memory on CUDA and Metal, and it drops after an allocation.
#[test]
fn memory_now_follows_allocations() {
    let ctx = ctx();
    let Some(before) = ctx.hal().memory_now() else {
        assert!(matches!(ctx.backend(), BackendKind::Wgpu | BackendKind::Cpu));
        assert_eq!(ctx.paging_stats().device_free_bytes, None);
        return;
    };
    assert!(before.free <= before.total);
    // Other processes (and the other tests of this process) may use the device meanwhile: one run in which free memory fell is enough.
    let mut seen = Vec::new();
    for _ in 0..8 {
        // The device's memory pool is the process's: what other tests freed stays in it (and so does the buffer of the last run), and an
        // allocation it serves leaves the device's free memory where it was. Trimmed, the allocation is new memory.
        ctx.trim().unwrap();
        let before = ctx.paging_stats().device_free_bytes.unwrap();
        let held = ctx.alloc_buffer(256 << 20, STORAGE_USAGE).unwrap();
        ctx.upload(&held, &vec![1u8; 256 << 20]).unwrap();
        ctx.sync().unwrap();
        let after = ctx.paging_stats().device_free_bytes.unwrap();
        drop(held);
        if after + (128 << 20) <= before {
            return;
        }
        seen.push((before, after));
    }
    panic!("free memory never dropped by an allocation of 256 MiB: {seen:?}");
}

/// Slots for the live intervals of transient buffers: intervals that overlap, even at one
/// command, never share a slot, and as few slots are used as the greatest number of intervals
/// live at once.
#[test]
fn interval_packing_never_overlaps_and_is_minimal() {
    use super::record::pack_intervals;

    // A chain: each interval touches the next at one command.
    let chain: Vec<(usize, usize)> = (0..8).map(|i| (i, i + 1)).collect();
    let slots = pack_intervals(&chain);
    assert_eq!(slots.iter().max(), Some(&1), "{slots:?}");

    // The first one is live across all the others.
    let mut late = chain.clone();
    late.push((0, 9));
    let slots = pack_intervals(&late);
    let long = slots[8];
    assert!(slots[..8].iter().all(|&slot| slot != long), "{slots:?}");
    assert_eq!(slots.iter().max(), Some(&2), "{slots:?}");

    // Strictly before: ending at a command and starting at it overlap; one command apart do not.
    assert_eq!(pack_intervals(&[(0, 3), (3, 5)]), [0, 1]);
    assert_eq!(pack_intervals(&[(0, 3), (4, 5)]), [0, 0]);
    assert_eq!(pack_intervals(&[(5, 5), (0, 1)]), [0, 0]);
    assert!(pack_intervals(&[]).is_empty());

    // Against brute force on pseudo-random intervals.
    let mut state = 12345u64;
    let mut next = |bound: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % bound) as usize
    };
    for _ in 0..200 {
        let intervals: Vec<(usize, usize)> = (0..1 + next(30))
            .map(|_| {
                let start = next(40);
                (start, start + next(10))
            })
            .collect();
        let slots = pack_intervals(&intervals);
        for (i, a) in intervals.iter().enumerate() {
            for (j, b) in intervals.iter().enumerate().skip(i + 1) {
                if slots[i] == slots[j] {
                    assert!(a.1 < b.0 || b.1 < a.0, "{a:?} and {b:?} share slot {}", slots[i]);
                }
            }
        }
        let live = (0..60).map(|at| intervals.iter().filter(|&&(s, e)| s <= at && at <= e).count()).max().unwrap();
        assert_eq!(slots.iter().max().map_or(0, |last| last + 1), live);
    }
}

/// The scratch of an operation counts as resident while the operation holds it, and the counter
/// of the single-pass reductions (the context keeps it for life) counts once it exists.
#[test]
fn scratch_and_the_reduce_counter_are_counted_while_held() {
    let ctx = ctx();
    let resident = || ctx.pager().resident_bytes();
    let before = resident();
    let mut scratch = Scratch::new(&ctx);
    let buffer = scratch.take(1000).unwrap();
    assert_eq!(resident(), before + buffer.size());
    let other = scratch.take(5000).unwrap();
    assert_eq!(resident(), before + buffer.size() + other.size());
    drop((buffer, other));
    drop(scratch);
    assert_eq!(resident(), before, "given back to the pool, which counts them as pooled");
    assert!(ctx.pooled_bytes() > 0);

    // Only backends with single-pass reductions make the counter (the wgpu one cannot fill a
    // buffer at creation on a discrete device).
    if !ctx.tuning().single_pass_reduce {
        return;
    }
    let counter = ctx.reduce_counter().unwrap().size();
    assert_eq!(resident(), before + counter, "the counter stays for the life of the context");
    ctx.reduce_counter().unwrap();
    assert_eq!(resident(), before + counter, "made once");
}

/// A context is freed with its last handle, whatever ran on it: nothing process-wide may keep one
/// alive. The kernels of the dense linear algebra were once cached in a process-wide table whose
/// kernels hold their context, so a finished context stayed alive, and with it its GPU device,
/// which is then never handed to the next context; the test suite of a machine with many threads
/// ran out of the 63 or 64 devices the NVIDIA driver gives a process.
#[test]
fn a_context_that_ran_linear_algebra_is_freed_with_its_last_handle() {
    let ctx = ctx();
    let weak = Arc::downgrade(&ctx.inner);
    let a = Array::from_slice_on(&ctx, &[4.0f32, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0], [3, 3]).unwrap();
    let l = a.cholesky().to_vec().unwrap();
    assert!((l[0] - 2.0).abs() < 1e-6, "the factor was computed: {l:?}");
    let lu = a.lu();
    lu.lu.to_vec().unwrap();
    drop((a, lu));
    drop(ctx);
    assert!(weak.upgrade().is_none(), "something outlives its context");
}

#[test]
fn the_context_reports_the_numerics_it_was_opened_with() {
    for numerics in [Numerics::strict(), Numerics::default(), Numerics::algebraic(), Numerics::fast()] {
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false).numerics(numerics)).unwrap();
        assert_eq!(ctx.numerics(), numerics);
        assert_eq!(ctx.fast_math(), numerics.fast_math());
    }
}

#[test]
fn caps_match_what_the_device_reports() {
    let ctx = ctx();
    let (caps, info) = (ctx.caps(), ctx.info());
    assert_eq!(caps.contains(Caps::F64), info.features.contains(Features::SHADER_F64));
    assert_eq!(caps.contains(Caps::F16), info.features.contains(Features::SHADER_F16));
    assert_eq!(caps.contains(Caps::SUBGROUP), info.features.contains(Features::SUBGROUP));
    assert_eq!(caps.contains(Caps::TEXTURE), ctx.hal().texture_caps().is_some());
    assert_eq!(caps.contains(Caps::TEXTURE_PROFITABLE), caps.contains(Caps::TEXTURE) && matches!(ctx.tuning().profile, TuningProfile::Nvidia | TuningProfile::Apple));
    assert_eq!(caps.contains(Caps::TF32), !ctx.hal().gemm_tiles(luma_core::GemmUnit::Tf32).is_empty());
    assert_eq!(caps.contains(Caps::UNIFIED_MEMORY), info.zero_copy);
    assert_eq!(caps.contains(Caps::HOST_PATH), !info.cpu && info.zero_copy);
    assert_eq!(caps.contains(Caps::NATIVE_GEMM), ctx.hal().native_matmul().is_some());
    assert_eq!(caps.contains(Caps::NATIVE_LINE_SOLVE), ctx.hal().native_line_solve());
    assert_eq!(caps.contains(Caps::LOOKBACK), ctx.tuning().lookback_scan);
    assert_eq!(caps.contains(Caps::SUBGROUP32), ctx.tuning().subgroup32);
}

#[test]
fn without_tf32_the_default_matmul_is_exact_and_matmul_tf32_falls_back() {
    let options = || ContextOptions::from_env().calibrate(false);
    let plain = Context::with_options(options()).unwrap();
    let forced = Context::with_caps_removed(options(), Caps::TF32).unwrap();
    assert!(!forced.caps().contains(Caps::TF32));
    let n = 256;
    let a: Vec<f32> = (0..n * n).map(|i| ((i * 7 % 101) as f32) * 0.0137 + 0.1).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i * 13 % 89) as f32) * 0.0211 - 0.3).collect();
    let run = |ctx: &Context, tf32: Option<bool>| {
        let (x, y) = (Array::from_slice_on(ctx, &a, [n, n]).unwrap(), Array::from_slice_on(ctx, &b, [n, n]).unwrap());
        match tf32 {
            None => x.matmul(&y),
            Some(true) => x.matmul_tf32(&y),
            Some(false) => x.matmul_f32(&y),
        }
        .to_vec()
        .unwrap()
    };
    let exact = run(&plain, Some(false));
    assert_eq!(run(&forced, None), exact);
    assert_eq!(run(&forced, Some(true)), exact);
}

mod counters {
    use super::*;
    use crate::Counter;

    type A = Array<f32>;

    fn counted() -> Context {
        let ctx = ctx();
        ctx.set_counting(true);
        ctx
    }

    fn run(ctx: &Context, scale: f32) -> Vec<f32> {
        let x = A::from_slice_on(ctx, &(0..256).map(|i| i as f32).collect::<Vec<_>>(), 256).unwrap();
        ((&x * scale).tanh() + 0.5f32).to_vec().unwrap()
    }

    #[test]
    fn nothing_is_counted_by_default() {
        let ctx = ctx();
        assert!(!ctx.counting());
        run(&ctx, 0.01);
        ctx.sync().unwrap();
        let counts = ctx.counts();
        for counter in [Counter::LaunchDirect, Counter::Flush, Counter::Sync, Counter::Readback, Counter::Alloc, Counter::KernelBuilt, Counter::CodegenRun] {
            assert_eq!(counts.get(counter), 0, "{counter:?}");
        }
    }

    #[test]
    fn launches_are_counted() {
        let ctx = counted();
        run(&ctx, 0.02);
        assert!(ctx.counts().get(Counter::LaunchDirect) >= 1);
    }

    #[test]
    fn flushes_are_counted() {
        let ctx = counted();
        ctx.flush().unwrap();
        ctx.flush().unwrap();
        assert_eq!(ctx.counts().get(Counter::Flush), 2);
    }

    #[test]
    fn syncs_are_counted() {
        let ctx = counted();
        ctx.sync().unwrap();
        assert_eq!(ctx.counts().get(Counter::Sync), 1);
        assert_eq!(ctx.counts().get(Counter::Flush), 1, "a sync flushes first");
    }

    #[test]
    fn readbacks_and_their_bytes_are_counted() {
        let ctx = counted();
        let buffer = ctx.lane_buffer(1024).unwrap();
        assert_eq!(ctx.read::<f32>(&buffer, 1024).unwrap().len(), 256);
        let counts = ctx.counts();
        assert_eq!(counts.get(Counter::Readback), 1);
        assert_eq!(counts.get(Counter::ReadbackBytes), 1024);
        ctx.read_spill(&buffer, 512).unwrap();
        assert_eq!((ctx.counts().get(Counter::Readback), ctx.counts().get(Counter::ReadbackBytes)), (2, 1536));
    }

    #[test]
    fn transfers_out_are_counted() {
        let ctx = counted();
        let buffer = ctx.lane_buffer(4096).unwrap();
        let mut stage = ctx.stage_alloc(4096, luma_core::hal::StageDir::FromDevice).unwrap();
        let ticket = ctx.transfer_out(&buffer, &mut stage, 4096, &[]).unwrap();
        ctx.ticket_wait(&ticket).unwrap();
        assert_eq!(ctx.counts().get(Counter::TransferOut), 1);
    }

    #[test]
    fn buffers_made_are_counted_as_allocs() {
        let ctx = counted();
        let before = ctx.counts().get(Counter::Alloc);
        let buffer = ctx.alloc_buffer(1 << 20, BufferUsage::STORAGE).unwrap();
        assert_eq!(ctx.counts().get(Counter::Alloc), before + 1);
        ctx.recycle(buffer);
    }

    #[test]
    fn a_request_the_pool_cannot_answer_is_a_miss_and_a_returned_buffer_a_hit() {
        let ctx = counted();
        let usage = BufferUsage::STORAGE | BufferUsage::COPY_SRC;
        let buffer = ctx.alloc_buffer(3 << 20, usage).unwrap();
        assert_eq!((ctx.counts().get(Counter::PoolMiss), ctx.counts().get(Counter::PoolHit)), (1, 0));
        ctx.recycle(buffer);
        let again = ctx.alloc_buffer(3 << 20, usage).unwrap();
        assert_eq!((ctx.counts().get(Counter::PoolMiss), ctx.counts().get(Counter::PoolHit)), (1, 1));
        ctx.recycle(again);
    }

    /// Counts what a first process does with a structure, so no kernel of it may be on disk (see `run_with_own_cache`).
    #[test]
    fn kernels_built_once_then_found_in_memory_and_the_generator_runs_once() {
        crate::testkit::run_with_own_cache("context::tests::counters::kernels_built_once_child");
    }

    #[test]
    #[ignore = "run by kernels_built_once_then_found_in_memory_and_the_generator_runs_once in a child process with a cache of its own"]
    fn kernels_built_once_child() {
        if crate::testkit::own_cache().is_none() {
            println!("SKIPPED: only the test that starts this one gives it a cache of its own");
            return;
        }
        let ctx = counted();
        // A structure of its own, run with other scalars.
        let go = |s: f32| {
            let x = A::from_slice_on(&ctx, &(0..64).map(|i| i as f32).collect::<Vec<_>>(), 64).unwrap();
            ((&x * s).exp() - (&x + s).sqrt()).to_vec().unwrap()
        };
        go(0.3);
        let first = ctx.counts();
        assert!(first.get(Counter::KernelBuilt) >= 1 && first.get(Counter::CodegenRun) >= 1, "{first:?}");
        go(0.7);
        let second = ctx.counts();
        assert_eq!(second.get(Counter::KernelBuilt), first.get(Counter::KernelBuilt), "the kernel was reused");
        assert_eq!(second.get(Counter::CodegenRun), first.get(Counter::CodegenRun));
        assert!(second.get(Counter::KernelMemoryHit) > first.get(Counter::KernelMemoryHit));
    }

    #[test]
    fn a_backend_kernel_is_loaded_or_compiled_and_blobs_are_looked_up() {
        let ctx = counted();
        run(&ctx, 0.123);
        let counts = ctx.counts();
        assert!(counts.get(Counter::KernelDiskLoaded) + counts.get(Counter::KernelCompiled) >= 1, "{counts:?}");
        if ctx.hal().disk_cache().dir().is_some() && matches!(ctx.backend(), luma_core::BackendKind::Cpu) {
            assert!(counts.get(Counter::DiskBlobHit) + counts.get(Counter::DiskBlobMiss) >= 1, "{counts:?}");
        }
    }
}

mod persona {
    use super::*;
    use crate::Counter;
    use luma_core::hal::Persona;

    type A = Array<f32>;

    fn on(persona: Persona) -> Context {
        crate::testkit::hold_pool_timing();
        let ctx = Context::with_options(ContextOptions::from_env().persona(persona).synchronous_builds(true)).unwrap();
        ctx.set_counting(true);
        ctx
    }

    fn work(ctx: &Context) -> Vec<f32> {
        let x = A::from_slice_on(ctx, &(0..4096).map(|i| i as f32).collect::<Vec<_>>(), 4096).unwrap();
        ((&x * 0.5f32).tanh() + 1.0f32).to_vec().unwrap()
    }

    #[test]
    fn a_persona_plans_as_its_device_and_runs_nothing() {
        let ctx = on(Persona::Rtx3090Cuda);
        assert_eq!(ctx.backend(), luma_core::BackendKind::Cuda);
        assert_eq!(ctx.device_name(), "NVIDIA GeForce RTX 3090");
        assert_eq!(ctx.info().compute_units, Some(82));
        let got = work(&ctx);
        assert!(got.iter().all(|&v| v == 0.0), "a device that executes nothing reads zeros");
        let counts = ctx.counts();
        assert_eq!(counts.get(Counter::LaunchDirect), 1, "{counts:?}");
        assert_eq!(counts.get(Counter::Readback), 1);
        assert_eq!(counts.get(Counter::KernelCompiled), 1, "a kernel the null backend compiles is counted like a device's");
    }

    #[test]
    fn a_persona_prices_with_its_calibration_and_measures_nothing() {
        let ctx = on(Persona::Rtx3080lWgpu);
        assert_eq!(ctx.params().launch_ns(), 2436.0 + 1059.0, "the C1 gap and empty-kernel time of the persona");
        assert_eq!(ctx.memory_model().map(|memory| memory.l2_bytes), Some(Some(8 << 20)));
        assert_eq!(ctx.tuning().telemetry_every, 0);
        assert_eq!(ctx.tuning().explore_every, 0);
        // Nothing was calibrated, so nothing was written for a later process to find.
        assert!(ctx.hal().disk_cache().dir().is_none());
    }

    #[test]
    fn a_host_persona_keeps_the_data_it_was_given() {
        let ctx = on(Persona::Cpu16t);
        assert_eq!(ctx.backend(), luma_core::BackendKind::Cpu);
        let x = A::from_slice_on(&ctx, &[1.0, 2.0, 3.0, 4.0], 4).unwrap();
        assert_eq!(x.to_vec().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        // A result is not computed.
        assert_eq!((&x + 1.0f32).to_vec().unwrap(), [0.0; 4]);
    }

    #[test]
    fn every_persona_opens_and_has_a_name_that_parses() {
        for persona in Persona::ALL {
            assert_eq!(Persona::parse(persona.name()), Some(persona));
            let ctx = on(persona);
            assert_eq!(ctx.backend(), persona.backend());
            work(&ctx);
            assert_eq!(ctx.counts().get(Counter::LaunchDirect), 1, "{}", persona.name());
        }
    }

    #[test]
    fn the_same_persona_counts_the_same_every_time() {
        let counts = || {
            let ctx = on(Persona::Rtx3090Wgpu);
            for _ in 0..3 {
                work(&ctx);
            }
            ctx.counts()
        };
        assert_eq!(counts(), counts());
    }
}

mod force {
    use crate::tuning::{Coarsen, Tuning, VectorMode};

    #[test]
    fn force_sets_the_alternatives_it_names() {
        let mut tuning = Tuning::for_tests();
        tuning.force("stage:direct, coarsen:4,vector:4").unwrap();
        assert!(!tuning.staging);
        assert_eq!(tuning.force_stage, Some(false));
        assert_eq!(tuning.coarsen, Coarsen::Fixed(4));
        assert_eq!(tuning.vector, VectorMode::Force);
        tuning.force("stage:staged,coarsen:off,vector:auto").unwrap();
        assert!(tuning.staging);
        assert_eq!(tuning.force_stage, Some(true));
        assert_eq!(tuning.coarsen, Coarsen::Off);
        assert_eq!(tuning.vector, VectorMode::Auto);
    }

    #[test]
    fn force_names_the_gemm_plan_alternatives() {
        use crate::tuning::{GemmForce, GemmRoute};
        let mut tuning = Tuning::for_tests();
        assert_eq!(tuning.force_gemm, GemmForce::NONE);
        tuning.force("gemm-tile:128x64, gemm-split:8,gemm-route:padded").unwrap();
        assert_eq!(tuning.force_gemm, GemmForce { tile: Some((128, 64)), split: Some(8), route: Some(GemmRoute::Padded) });
        tuning.force("gemm-tile:auto,gemm-split:auto,gemm-route:auto").unwrap();
        assert_eq!(tuning.force_gemm, GemmForce::NONE);
    }

    #[test]
    fn force_names_the_chain_alternatives() {
        use crate::tuning::ChainForce;
        let mut tuning = Tuning::for_tests();
        assert_eq!(tuning.force_chain, ChainForce::NONE);
        tuning.force("lazy:on, read:fuse,epilogue:long").unwrap();
        assert_eq!(tuning.force_chain, ChainForce { lazy: Some(true), read_buffer: Some(false), long_epilogue: true });
        tuning.force("lazy:off,read:buffer").unwrap();
        assert_eq!(tuning.force_chain, ChainForce { lazy: Some(false), read_buffer: Some(true), long_epilogue: true });
        tuning.force("lazy:auto,read:auto,epilogue:auto").unwrap();
        assert_eq!(tuning.force_chain, ChainForce::NONE);
    }

    #[test]
    fn force_rejects_what_it_does_not_know() {
        let mut tuning = Tuning::for_tests();
        for text in ["stage", "stage:maybe", "coarsen:3", "tile:big", "vector:8", "gemm-tile:big", "gemm-tile:0x64", "gemm-split:0", "gemm-route:skinny"] {
            assert!(tuning.force(text).is_err(), "{text}");
        }
    }
}
