//! Tests of [`super`]: the calibration and the probes measured at open.

use super::*;
use crate::counters::Counter;
use crate::jit::cost::DiskLoads;

#[test]
fn only_a_measurement_much_worse_than_the_profile_counts_as_contended() {
    let reference = CostModel::NVIDIA;
    assert!(!contended(&reference, &reference));
    let better = CostModel::new(5000.0, 1e5, 5.0, Some(2.0));
    assert!(!contended(&better, &reference), "a faster device is no sign of contention");
    let slightly_worse = reference.with(|m| { m.bandwidth_gbs = reference.bandwidth_gbs / 3.9; });
    assert!(!contended(&slightly_worse, &reference));
    let worse = |change: fn(&mut CostModel)| {
        let mut model = reference;
        change(&mut model);
        contended(&model, &reference)
    };
    assert!(worse(|m| m.bandwidth_gbs /= 4.5), "a quarter of the bandwidth");
    assert!(worse(|m| m.f32_ops_per_ns /= 4.5), "a quarter of the arithmetic");
    assert!(worse(|m| m.df32_factor *= 4.5), "Df32 4.5 times costlier");
    assert!(worse(|m| m.f64_factor = m.f64_factor.map(|f| f * 4.5)), "f64 4.5 times costlier");
    assert!(!worse(|m| m.f64_factor = None), "a device without f64 has nothing to compare");
    // The spread HangHunt saw between processes sharing one GPU.
    let busy = reference.with(|m| { m.bandwidth_gbs = 139.0; m.f32_ops_per_ns = 1282.0; });
    assert!(contended(&busy, &reference));
}

/// The launch costs the probes read with the device to themselves (1.8 - 6 us on an RTX 3090 and a 3080 Laptop, CUDA and wgpu) are the profile's, and
/// the ones they read beside 8 or 30 other contexts (0.14 - 0.44 ms) are not.
#[test]
fn a_launch_cost_far_above_the_profiles_is_a_busy_device() {
    let reference = DeviceParams::default_submit_ns(luma_core::TuningProfile::Nvidia);
    for quiet in [1_600.0, 1_800.0, 4_300.0, 6_054.0, 11_000.0] {
        assert!(!launch_contended(quiet, reference), "{quiet} ns");
    }
    for busy in [13_354.0, 140_194.0, 199_610.0, 436_352.0] {
        assert!(launch_contended(busy, reference), "{busy} ns");
    }
    assert!(!launch_contended(0.0, reference), "faster than the profile is no sign of contention");
}

#[test]
fn the_memory_calibration_on_the_cpu_gives_sane_factors() {
    let options = crate::ContextOptions::default().backend(luma_core::BackendKind::Cpu).calibrate(false);
    let ctx = Context::with_options(options).unwrap();
    let (_, memory) = calibrate(&ctx).unwrap();
    let memory = memory.expect("the CPU backend measures the memory model");
    assert_eq!(memory.shared_gbs, None);
    let factors = [memory.strided_factor[0], memory.strided_factor[1], memory.strided_factor[2], memory.gather_factor, memory.transpose_factor];
    // Ratios of two timings: a loaded machine (parallel test jobs, builds) can push one below 1, so
    // the test only checks that they are sane, not that strided access is measurably slower.
    for factor in factors {
        assert!(factor.is_finite() && factor >= 0.5, "{memory}");
    }
    assert!(memory.l2_gbs.is_finite() && memory.l2_gbs > 0.0 && memory.latency_ns.is_finite() && memory.latency_ns > 0.0, "{memory}");
}

/// Decision 18 of W3-U6: only CUDA has transfer lanes, so no other backend (wgpu, the CPU) pays the transfer probes at its first
/// calibration, and none stores a `TransferModel`.
#[test]
fn only_cuda_measures_the_transfer_lanes() {
    let options = crate::ContextOptions::from_env().calibrate(false);
    let ctx = Context::with_options(options).unwrap();
    let measured = measure_transfers(&ctx, transfer_lanes(&ctx).unwrap()).unwrap();
    let (_, memory) = calibrate(&ctx).unwrap();
    let stored = memory.and_then(|memory| memory.transfer);
    if ctx.backend() == luma_core::BackendKind::Cuda && !ctx.is_cpu() {
        assert!(measured.is_some() && stored.is_some(), "CUDA measures its lanes");
    } else {
        assert!(measured.is_none(), "{:?} has no transfer lanes to measure", ctx.backend());
        assert!(stored.is_none(), "{:?} stores no transfer model", ctx.backend());
    }
    let cpu = Context::with_options(crate::ContextOptions::default().backend(luma_core::BackendKind::Cpu).calibrate(false)).unwrap();
    assert!(transfer_lanes(&cpu).unwrap().is_none());
}

#[test]
fn calibrating_a_context_with_small_chunks_leaves_it_usable() {
    let options = crate::ContextOptions::default().calibrate(false).chunk_bytes(1024);
    let ctx = Context::with_options(options).unwrap();
    let (cost, _) = calibrate(&ctx).unwrap();
    for number in [cost.bandwidth_gbs, cost.f32_ops_per_ns, cost.df32_factor] {
        assert!(number.is_finite() && number > 0.0, "{cost:?}");
    }
    let xs: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
    let x = crate::Array::from_slice_on(&ctx, &xs, xs.len()).unwrap();
    let y = &x * 2.0 + 1.0;
    let expected: Vec<f32> = xs.iter().map(|v| v * 2.0 + 1.0).collect();
    assert_eq!(y.to_vec().unwrap(), expected);
}

#[test]
fn parameters_adopt_stored_fields_and_ignore_the_rest() {
    use luma_core::hal::params::field;
    let mut p = DeviceParams::TEST;
    p.adopt(&[(field::SUBMIT_NS, 4000.0), (field::FLUSH_NS, -1.0), (900, 5.0), (field::SYNC_NS, f64::NAN), (field::GAP_NS, 700.0), (field::KERNEL_FLOOR_NS, field::TRIED)]);
    assert_eq!(p.submit_ns, 4000.0);
    assert_eq!(p.gap_ns, 700.0);
    assert_eq!(p.flush_ns, 0.0, "a value that is not positive leaves the default");
    assert_eq!(p.kernel_floor_ns, 0.0, "a probe that was tried and gave nothing is no value");
    assert_eq!(p.measured, (1 << field::SUBMIT_NS) | (1 << field::GAP_NS));
}

/// Gives a report that runs alone (`--run-ignored only`) a cache directory of its own.
fn private_cache(name: &str) {
    let dir = std::env::temp_dir().join(format!("luma-cost-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // SAFETY: set before the report opens a context or starts a thread.
    unsafe { std::env::set_var("LUMA_CACHE_DIR", dir) };
}

fn scratch_context() -> Context {
    Context::with_options(crate::ContextOptions::default()).unwrap()
}

/// A context that calibrates and measures nothing at open (so it reads and stores nothing of the calibration file): for the probes.
fn probe_context() -> Context {
    Context::with_options(crate::ContextOptions::default().calibrate(false)).unwrap()
}

/// The tests of what the calibration file holds run in a process of their own (see `testkit::run_with_own_cache`): the file of a process
/// is the one its backend opened first, and the other tests of this binary run as threads of that process, opening calibrated contexts
/// that store fields into it. `child` is the ignored test that has the body.
fn in_own_process(child: &str) {
    crate::testkit::run_with_own_cache(&format!("jit::calibrate::tests::{child}"));
}

/// Whether this is a child that [`in_own_process`] started (by hand it does nothing, for the cache would be the user's).
fn in_child() -> bool {
    let child = crate::testkit::own_cache().is_some();
    if !child {
        println!("SKIPPED: only the test that starts this one gives it a cache of its own");
    }
    child
}

#[test]
fn a_context_with_frozen_params_never_measures() {
    in_own_process("frozen_params_child");
}

#[test]
#[ignore = "run by a_context_with_frozen_params_never_measures in a child process with a cache of its own"]
fn frozen_params_child() {
    if !in_child() {
        return;
    }
    let ctx = Context::with_options(crate::ContextOptions::default().device_params(DeviceParams::TEST)).unwrap();
    assert!(ctx.params_frozen());
    assert_eq!(ctx.params().submit_ns, DeviceParams::TEST.submit_ns);
    let before = ctx.disk_cache().load_fields();
    let mut params = DeviceParams::TEST;
    assert!(!measure_at_open(&ctx, &mut params));
    assert_eq!(ctx.disk_cache().load_fields(), before);
    assert_eq!(params.submit_ns, DeviceParams::TEST.submit_ns);
    let uncalibrated = probe_context();
    let mut params = uncalibrated.params();
    assert!(!measure_at_open(&uncalibrated, &mut params), "no calibration to extend");
}

#[test]
fn an_open_with_missing_fields_measures_them_once_and_no_later_open_does() {
    in_own_process("open_measures_child");
}

#[test]
#[ignore = "run by an_open_with_missing_fields_measures_them_once_and_no_later_open_does in a child process with a cache of its own"]
fn open_measures_child() {
    if !in_child() {
        return;
    }
    use luma_core::hal::params::field;
    // A probe that runs into its deadline stores nothing, so that a later open retries (the contract of `measure_fields`): what this
    // test checks is what the probes store, so their deadlines cannot expire however loaded the machine is.
    UNLIMITED_OPEN_BUDGET.with(|unlimited| unlimited.set(true));
    let ctx = scratch_context();
    // Start from a calibration file with no fields.
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    assert_eq!(ctx.disk_cache().load_fields(), vec![]);
    let open = scratch_context();
    let stored = ctx.disk_cache().load_fields();
    for id in field::MEASURED_AT_OPEN {
        let value = stored.iter().find(|f| f.0 == id).map(|f| f.1);
        assert!(value.is_some_and(|v| v > 0.0 || v == field::TRIED), "field {id}: {stored:?}");
        assert_eq!(open.params().is_measured(id), value.unwrap() > 0.0, "the opening context adopts what it measured: field {id}");
    }
    let next = scratch_context();
    assert!(!measure_at_open(&next, &mut next.params()), "a later open finds nothing missing");
    assert_eq!(ctx.disk_cache().load_fields(), stored);
    assert_eq!(next.params().measured, open.params().measured);
    assert_eq!(next.params().gap_ns, open.params().gap_ns);
}

#[test]
fn a_graph_pays_after_the_replays_its_capture_costs() {
    let p = DeviceParams::TEST;
    assert_eq!((p.paying_replays(1, 1.0), p.paying_replays(64, 1.0)), (Some(8), Some(8)), "the defaults are the 8 replays asked for before capture was priced");
    let mut m = p;
    m.capture_ns = 10_000.0;
    m.capture_launch_ns = 2_000.0;
    m.graph_saved_launch_ns = 500.0;
    m.graph_replay_ns = 1_000.0;
    // 32 launches: 74 us to capture, 15 us saved per replay.
    assert_eq!(m.paying_replays(32, 1.0), Some(5));
    assert_eq!(m.paying_replays(2, 1.0), None, "two launches save less than the replay costs");
    m.submit_ns = 1_000.0;
    assert_eq!(m.warm_launches(32, 1.0), 74, "as many launches one by one as the capture costs");
    // Captures that cost three times what the probes said take three times the replays and the launches.
    assert_eq!((m.paying_replays(32, 3.0), m.warm_launches(32, 3.0)), (Some(15), 222));
    assert!(m.loop_unit_pays(32, 5, 74, 1.0) && !m.loop_unit_pays(32, 5, 74, 3.0), "a loop of five replays captured at the probes' price and does not at three times it");
    assert!(m.loop_unit_pays(32, 15, 222, 3.0));
}

/// K8: a context learns what its captures cost from the ones it made (`cfd/muscl/3d_iterate`: the probes' line said 7 us for a capture
/// of 24, and a graph of four replays that saved 13 us made the call 30 us longer).
#[test]
fn a_context_takes_its_captures_for_what_they_cost() {
    use crate::jit::replay::CaptureSeen;
    let ctx = scratch_context();
    let seen = CaptureSeen::new();
    assert_eq!(seen.scale(&ctx), 1.0, "before any capture the probes' line stands");
    seen.note(&ctx, 3_300.0, 900_000.0);
    assert_eq!(seen.scale(&ctx), 1.0, "the first capture of a context pays what no other does, and counts for nothing");
    seen.note(&ctx, 7_300.0, 24_400.0);
    assert!((seen.scale(&ctx) - 24_400.0 / 7_300.0).abs() < 1e-9);
    seen.note(&ctx, 7_300.0, 60_000.0);
    assert!((seen.scale(&ctx) - 24_400.0 / 7_300.0).abs() < 1e-9, "one slow capture does not raise it: nothing would be captured, and so seen, again");
    seen.note(&ctx, 7_300.0, 14_600.0);
    assert_eq!(seen.scale(&ctx), 2.0, "a cheaper capture lowers it");
    seen.note(&ctx, 7_300.0, 3_000.0);
    assert_eq!(seen.scale(&ctx), 1.0, "captures that cost less than the probes' line leave the line as it is");
    seen.note(&ctx, 0.0, 5_000.0);
    seen.note(&ctx, 7_300.0, f64::NAN);
    assert_eq!(seen.scale(&ctx), 1.0, "no number is no sample");
}

/// K8: the probe of graph capture and replay gives four positive numbers where the device captures graphs, and none where it does not.
/// Prints them (`--nocapture`): the numbers the cadence of capturing reads (PLAN 5b-6).
#[test]
fn the_graph_probe_measures_where_the_device_captures_graphs() {
    let ctx = probe_context();
    match probe::graph(&ctx, Instant::now() + std::time::Duration::from_secs(60)) {
        Ok([capture, per_launch, saved, replay]) => {
            println!("K8 graph probe on {:?}: capture {capture:.0} ns + {per_launch:.0} ns per launch; replay saves {saved:.0} ns per launch less {replay:.0} ns", ctx.backend());
            assert!([capture, per_launch, saved, replay].iter().all(|ns| ns.is_finite() && *ns >= 1.0));
        }
        Err(stop) => {
            assert_eq!(stop, Stop::Cannot, "a minute is time enough");
            assert_ne!(ctx.backend(), luma_core::BackendKind::Cuda, "CUDA captures graphs");
        }
    }
}

#[test]
fn a_measured_field_is_not_overwritten_by_a_later_run() {
    in_own_process("keep_child");
}

#[test]
#[ignore = "run by a_measured_field_is_not_overwritten_by_a_later_run in a child process with a cache of its own"]
fn keep_child() {
    if !in_child() {
        return;
    }
    use luma_core::hal::params::field;
    let ctx = scratch_context();
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    assert!(ctx.disk_cache().store_fields(&[(field::SUBMIT_NS, 700.0), (field::FLUSH_NS, field::TRIED)]));
    assert!(ctx.disk_cache().store_fields(&[(field::SUBMIT_NS, 9000.0), (field::FLUSH_NS, 300.0)]));
    assert_eq!(ctx.disk_cache().load_fields(), vec![(field::SUBMIT_NS, 700.0), (field::FLUSH_NS, 300.0)]);
}

#[test]
fn disk_loads_store_their_median_once_after_the_minimum_count() {
    in_own_process("disk_loads_child");
}

#[test]
#[ignore = "run by disk_loads_store_their_median_once_after_the_minimum_count in a child process with a cache of its own"]
fn disk_loads_child() {
    if !in_child() {
        return;
    }
    use luma_core::hal::params::field;
    let ctx = scratch_context();
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    let loads = DiskLoads::default();
    for i in 0..DiskLoads::SAMPLES - 1 {
        loads.note(&ctx, 1000.0 + i as f64);
    }
    assert_eq!(ctx.disk_cache().load_fields().iter().find(|f| f.0 == field::DISK_LOAD_NS), None, "too few loads");
    loads.note(&ctx, 9_000_000.0);
    let stored = ctx.disk_cache().load_fields().into_iter().find(|f| f.0 == field::DISK_LOAD_NS).map(|f| f.1);
    assert_eq!(stored, Some(1004.0), "the median, not the mean");
    let frozen = Context::with_options(crate::ContextOptions::default().device_params(DeviceParams::TEST)).unwrap();
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    let loads = DiskLoads::default();
    for _ in 0..2 * DiskLoads::SAMPLES {
        loads.note(&frozen, 1000.0);
    }
    assert_eq!(ctx.disk_cache().load_fields(), vec![], "a frozen context measures nothing");
}

#[test]
fn every_probe_stops_at_its_deadline() {
    // The probes alone: nothing is stored.
    let ctx = probe_context();
    ctx.set_counting(true);
    let dram = ctx.params().dram_gbs;
    type Probe<'a> = Box<dyn Fn(Instant) -> Reading + 'a>;
    let probes: [(&str, Probe<'_>); 5] = [
        ("submit", Box::new(|d| probe::submit(&ctx, d))),
        ("flush", Box::new(|d| probe::flush(&ctx, d))),
        ("launch", Box::new(|d| probe::launch(&ctx, d).map(|launch| launch.0))),
        ("gap", Box::new(|d| probe::gap(&ctx, dram, d))),
        ("graph", Box::new(|d| probe::graph(&ctx, d).map(|g| g[0]))),
    ];
    // What a probe did is counted in launches, not timed: a deadline is a point in time the probe checks before each repetition, so a
    // deadline that has passed when the probe starts must stop it before it launches anything, however loaded the machine is.
    let launches = |ctx: &Context| {
        let counts = ctx.counts();
        counts.get(Counter::LaunchDirect) + counts.get(Counter::LaunchIndirect) + counts.get(Counter::LaunchGraph)
    };
    for (name, probe) in &probes {
        let before = launches(&ctx);
        assert_eq!(probe(Instant::now()), Err(Stop::Unsettled), "{name}: a probe with no time left has measured nothing, which is not that it cannot");
        assert_eq!(launches(&ctx), before, "{name}: launched after its deadline");
        // And the deadline is the only thing that stops it early: given an hour, the probe launches.
        let _ = probe(Instant::now() + std::time::Duration::from_secs(3600));
        assert!(launches(&ctx) > before, "{name}: a probe with time left launches");
    }
}

/// The cost of a launch is a floor of its samples: load over most of the repetitions (a median that moves once it covers half of them)
/// does not move it, and a column is the floor of its own samples.
#[test]
fn a_floor_is_the_least_sample_whatever_the_load_over_the_others() {
    // 25 repetitions of the walls of a few launches and a wait: the device is busy during 20 of them (50 to 84 times the time of a quiet one).
    let rows: Vec<[f64; 2]> = (0..25u32).map(|i| if i % 5 == 0 { [3000.0 + f64::from(i), 21_000.0 - f64::from(i)] } else { [3000.0 * (50.0 + f64::from(i)), 21_000.0 * (60.0 + f64::from(i))] }).collect();
    assert_eq!(probe::floors(&rows), [3000.0, 21_000.0 - 20.0]);
    let median = |at: usize| {
        let mut column: Vec<f64> = rows.iter().map(|row| row[at]).collect();
        column.sort_by(f64::total_cmp);
        column[column.len() / 2]
    };
    assert!(median(0) > 50.0 * 3000.0 && median(1) > 50.0 * 21_000.0, "the median of these samples is the load, not the device");
    assert_eq!(probe::floors(&[[7.0]]), [7.0]);
}

/// A probe that ran out of its time measured nothing: it is not stored (not as a probe that cannot be had either), the process does
/// not try again, and a later one does.
#[test]
fn a_probe_that_ran_out_of_time_leaves_its_field_for_a_later_process() {
    in_own_process("unsettled_child");
}

#[test]
#[ignore = "run by a_probe_that_ran_out_of_time_leaves_its_field_for_a_later_process in a child process with a cache of its own"]
fn unsettled_child() {
    if !in_child() {
        return;
    }
    use luma_core::hal::params::field;
    UNLIMITED_OPEN_BUDGET.with(|unlimited| unlimited.set(true));
    let ctx = scratch_context();
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    assert_eq!(ctx.disk_cache().reload_fields(), vec![]);
    UNLIMITED_OPEN_BUDGET.with(|unlimited| unlimited.set(false));
    NO_PROBE_TIME.with(|spent| spent.set(true));
    let starved = scratch_context();
    NO_PROBE_TIME.with(|spent| spent.set(false));
    let stored = ctx.disk_cache().reload_fields();
    // Only a field its device cannot give (a device that cannot time launches, or that compiles in the background) is stored, as tried.
    assert!(stored.iter().all(|f| (f.0 == field::TIMED_LAUNCH_NS || field::COMPILE.contains(&f.0)) && f.1 == field::TRIED), "{stored:?}");
    assert_eq!(starved.params().measured, 0);
    let unsettled = ctx.disk_cache().unsettled();
    assert!(field::MEASURED_AT_OPEN.iter().all(|id| unsettled.contains(id) || stored.iter().any(|f| f.0 == *id)), "{unsettled:?} {stored:?}");
    // This process does not ask again, even with time to spend.
    UNLIMITED_OPEN_BUDGET.with(|unlimited| unlimited.set(true));
    let before = MEASUREMENTS.load(std::sync::atomic::Ordering::Relaxed);
    let again = scratch_context();
    assert_eq!(MEASUREMENTS.load(std::sync::atomic::Ordering::Relaxed), before);
    assert_eq!(again.params().measured, 0);
    assert_eq!(ctx.disk_cache().reload_fields(), stored);
}

/// Contexts that open at once on a device whose fields are missing measure them in turn, one of them in all, and the others take what it
/// stored: probes that run beside one another time their own queueing.
#[test]
fn contexts_that_open_together_measure_once() {
    in_own_process("race_child");
}

#[test]
#[ignore = "run by contexts_that_open_together_measure_once in a child process with a cache of its own"]
fn race_child() {
    if !in_child() {
        return;
    }
    UNLIMITED_OPEN_BUDGET.with(|unlimited| unlimited.set(true));
    let ctx = scratch_context();
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    assert_eq!(ctx.disk_cache().reload_fields(), vec![]);
    let before = MEASUREMENTS.load(std::sync::atomic::Ordering::Relaxed);
    let opened: Vec<DeviceParams> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    UNLIMITED_OPEN_BUDGET.with(|unlimited| unlimited.set(true));
                    scratch_context().params()
                })
            })
            .collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    assert_eq!(MEASUREMENTS.load(std::sync::atomic::Ordering::Relaxed) - before, 1, "one open measured");
    assert!(opened.iter().all(|params| *params == opened[0]), "every open took what was stored");
    assert!(opened[0].measured != 0);
}

/// The one-time cost of the calibration at open, printed (`--run-ignored only --no-capture` on a device): the open that measures the
/// missing fields against the open that finds them.
#[test]
#[ignore = "a device report, not a check"]
fn print_the_open_cost() {
    private_cache("opencost");
    let cold = Instant::now();
    let ctx = scratch_context();
    println!("cold open (calibration and fields): {:?}", cold.elapsed());
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    let first = Instant::now();
    let open = scratch_context();
    println!("open with missing fields: {:?}; fields {:?}", first.elapsed(), open.disk_cache().load_fields());
    for _ in 0..3 {
        let warm = Instant::now();
        let _ = scratch_context();
        println!("warm open: {:?}", warm.elapsed());
    }
}

/// The instructions of one chain of the H1 probe (run under callgrind with `--toggle-collect=*host_work*`, `H1_CHAINS` chains): the
/// count `HOST_PROBE_KINSTR` stands for, per chain, once the code and the node tables are warm.
#[test]
#[ignore = "a callgrind report, not a check"]
fn host_probe_instructions() {
    let ctx = Context::with_options(crate::ContextOptions::from_env().calibrate(false)).unwrap();
    let x = crate::Array::<f32>::from_slice_on(&ctx, &[1.0; 16], 16).unwrap();
    let chains: usize = std::env::var("H1_CHAINS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
    for _ in 0..chains {
        drop(host_work(&x));
    }
}

/// H1: the probe of luma's host speed gives a positive number on every backend. Prints it (`--nocapture`).
#[test]
fn the_host_probe_gives_nanoseconds_per_thousand_instructions() {
    let ctx = probe_context();
    let ns = probe::host(&ctx, Instant::now() + std::time::Duration::from_secs(10)).expect("the probe finishes");
    println!("H1 on {:?}: {ns:.1} ns per thousand instructions (default {})", ctx.backend(), DeviceParams::HOST_NS_PER_KINSTR);
    assert!(ns.is_finite() && ns > 1.0 && ns < 10_000.0);
}

/// What acquiring a kernel costs is the line through the floors of the first call of a small and a large program: the slope over the
/// instructions the process generated, and what is left of the small one for the kernel itself.
#[test]
fn the_cost_of_acquiring_a_kernel_is_the_line_through_two_sizes_of_program() {
    // 40 us the one kernel, 20 us each instruction: 36 instructions took 760 us, 260 took 5240.
    assert_eq!(probe::compile_line([760_000.0, 5_240_000.0, 36.0, 260.0]), [40_000.0, 20_000.0]);
    // A program that was not slower at the larger size is not told from the probe's resolution.
    assert_eq!(probe::compile_line([5_000.0, 4_000.0, 36.0, 260.0])[1], 1.0);
    let params = DeviceParams::TEST;
    assert_eq!(params.acquire_ns(100), None, "nothing measured");
    let mut measured = params;
    measured.adopt(&[(luma_core::hal::params::field::COMPILE_NS, 40_000.0), (luma_core::hal::params::field::COMPILE_INSTR_NS, 20_000.0)]);
    assert_eq!(measured.acquire_ns(100), Some(2_040_000.0));
    let mut half = params;
    half.adopt(&[(luma_core::hal::params::field::COMPILE_NS, 40_000.0), (luma_core::hal::params::field::COMPILE_INSTR_NS, luma_core::hal::params::field::TRIED)]);
    assert_eq!(half.acquire_ns(100), None, "a number is priced only with both");
}
