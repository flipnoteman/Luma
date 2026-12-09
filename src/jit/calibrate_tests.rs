//! Tests of [`super`]: the calibration and the probes measured at open.

use super::*;
use crate::counters::Counter;
use crate::jit::cost::DiskLoads;

#[test]
fn only_a_measurement_much_worse_than_the_profile_counts_as_contended() {
    let reference = CostModel::NVIDIA;
    assert!(!contended(&reference, &reference));
    let better = CostModel::new(1.0, 5000.0, 1e5, 5.0, Some(2.0));
    assert!(!contended(&better, &reference), "a faster device is no sign of contention");
    let slightly_worse = reference.with(|m| { m.launch_us = reference.launch_us * 3.9; m.bandwidth_gbs = reference.bandwidth_gbs / 3.9; });
    assert!(!contended(&slightly_worse, &reference));
    let worse = |change: fn(&mut CostModel)| {
        let mut model = reference;
        change(&mut model);
        contended(&model, &reference)
    };
    assert!(worse(|m| m.launch_us *= 4.5), "launches 4.5 times slower");
    assert!(worse(|m| m.bandwidth_gbs /= 4.5), "a quarter of the bandwidth");
    assert!(worse(|m| m.f32_ops_per_ns /= 4.5), "a quarter of the arithmetic");
    assert!(worse(|m| m.df32_factor *= 4.5), "Df32 4.5 times costlier");
    assert!(worse(|m| m.f64_factor = m.f64_factor.map(|f| f * 4.5)), "f64 4.5 times costlier");
    assert!(!worse(|m| m.f64_factor = None), "a device without f64 has nothing to compare");
    // The spread HangHunt saw between processes sharing one GPU.
    let busy = reference.with(|m| { m.launch_us = 57.9; m.bandwidth_gbs = 139.0; m.f32_ops_per_ns = 1282.0; });
    assert!(contended(&busy, &reference));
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
    for number in [cost.launch_us, cost.bandwidth_gbs, cost.f32_ops_per_ns, cost.df32_factor] {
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
    p.adopt(&[(field::SUBMIT_NS, 4000.0), (field::FLUSH_NS, -1.0), (900, 5.0), (field::SYNC_NS, f64::NAN), (field::GAP_NS, 700.0), (field::MEM_PARALLELISM, field::TRIED)]);
    assert_eq!(p.submit_ns, 4000.0);
    assert_eq!(p.gap_ns, 700.0);
    assert_eq!(p.flush_ns, 0.0, "a value that is not positive leaves the default");
    assert_eq!(p.mem_parallelism, None, "a probe that was tried and gave nothing is no value");
    assert_eq!(p.measured, (1 << field::SUBMIT_NS) | (1 << field::GAP_NS));
}

/// Gives this test a cache directory of its own (the runner starts a process per test, so the variable is the test's): the
/// calibration file it stores into is shared with no other test.
fn private_cache(name: &str) {
    let dir = std::env::temp_dir().join(format!("luma-cost-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // SAFETY: set before the test opens a context or starts a thread.
    unsafe { std::env::set_var("LUMA_CACHE_DIR", dir) };
}

fn scratch_context() -> Context {
    Context::with_options(crate::ContextOptions::default()).unwrap()
}

#[test]
fn a_context_with_frozen_params_never_measures() {
    private_cache("frozen");
    let ctx = Context::with_options(crate::ContextOptions::default().device_params(DeviceParams::TEST)).unwrap();
    assert!(ctx.params_frozen());
    assert_eq!(ctx.params().submit_ns, DeviceParams::TEST.submit_ns);
    let before = ctx.disk_cache().load_fields();
    let mut params = DeviceParams::TEST;
    assert!(!measure_at_open(&ctx, &mut params));
    assert_eq!(ctx.disk_cache().load_fields(), before);
    assert_eq!(params.submit_ns, DeviceParams::TEST.submit_ns);
    let uncalibrated = Context::with_options(crate::ContextOptions::default().calibrate(false)).unwrap();
    let mut params = uncalibrated.params();
    assert!(!measure_at_open(&uncalibrated, &mut params), "no calibration to extend");
}

#[test]
fn an_open_with_missing_fields_measures_them_once_and_no_later_open_does() {
    private_cache("open");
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
    assert_eq!((p.paying_replays(1), p.paying_replays(64)), (Some(8), Some(8)), "the defaults are the 8 replays asked for before capture was priced");
    let mut m = p;
    m.capture_ns = 10_000.0;
    m.capture_launch_ns = 2_000.0;
    m.graph_saved_launch_ns = 500.0;
    m.graph_replay_ns = 1_000.0;
    // 32 launches: 74 us to capture, 15 us saved per replay.
    assert_eq!(m.paying_replays(32), Some(5));
    assert_eq!(m.paying_replays(2), None, "two launches save less than the replay costs");
    m.submit_ns = 1_000.0;
    assert_eq!(m.warm_launches(32), 74, "as many launches one by one as the capture costs");
}

/// K8: the probe of graph capture and replay gives four positive numbers where the device captures graphs, and none where it does not.
/// Prints them (`--nocapture`): the numbers the cadence of capturing reads (PLAN 5b-6).
#[test]
fn the_graph_probe_measures_where_the_device_captures_graphs() {
    private_cache("graphprobe");
    let ctx = scratch_context();
    if let Some([capture, per_launch, saved, replay]) = probe::graph(&ctx, Instant::now() + std::time::Duration::from_secs(60)) {
        println!("K8 graph probe on {:?}: capture {capture:.0} ns + {per_launch:.0} ns per launch; replay saves {saved:.0} ns per launch less {replay:.0} ns", ctx.backend());
        assert!([capture, per_launch, saved, replay].iter().all(|ns| ns.is_finite() && *ns >= 1.0));
    } else {
        assert_ne!(ctx.backend(), luma_core::BackendKind::Cuda, "CUDA captures graphs");
    }
}

#[test]
fn a_measured_field_is_not_overwritten_by_a_later_run() {
    private_cache("keep");
    use luma_core::hal::params::field;
    let ctx = scratch_context();
    ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
    assert!(ctx.disk_cache().store_fields(&[(field::SUBMIT_NS, 700.0), (field::FLUSH_NS, field::TRIED)]));
    assert!(ctx.disk_cache().store_fields(&[(field::SUBMIT_NS, 9000.0), (field::FLUSH_NS, 300.0)]));
    assert_eq!(ctx.disk_cache().load_fields(), vec![(field::SUBMIT_NS, 700.0), (field::FLUSH_NS, 300.0)]);
}

#[test]
fn disk_loads_store_their_median_once_after_the_minimum_count() {
    private_cache("h8");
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
    private_cache("probes");
    // The probes alone: nothing is stored, so this does not share the calibration file with the test above.
    let ctx = scratch_context();
    ctx.set_counting(true);
    let (dram, f32, l2) = (ctx.params().dram_gbs, ctx.params().f32_ops_per_ns, ctx.params().l2_bytes);
    type Probe<'a> = Box<dyn Fn(Instant) -> Option<f64> + 'a>;
    let probes: [(&str, Probe<'_>); 7] = [
        ("submit", Box::new(|d| probe::submit(&ctx, d))),
        ("flush", Box::new(|d| probe::flush(&ctx, d))),
        ("sync", Box::new(|d| probe::sync(&ctx, d))),
        ("gap", Box::new(|d| probe::gap(&ctx, dram, d))),
        ("mem", Box::new(|d| probe::mem_parallelism(&ctx, l2, d))),
        ("alu", Box::new(|d| probe::alu_parallelism(&ctx, f32, dram, d))),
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
        assert_eq!(probe(Instant::now()), None, "{name}: a probe with no time left measures nothing");
        assert_eq!(launches(&ctx), before, "{name}: launched after its deadline");
        // And the deadline is the only thing that stops it early: given an hour, the probe launches.
        probe(Instant::now() + std::time::Duration::from_secs(3600));
        assert!(launches(&ctx) > before, "{name}: a probe with time left launches");
    }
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

/// The curves D7b and D7c are read from, printed (`--run-ignored only --no-capture` on a device): what each kernel does over the sizes
/// of the sweep, and the knees.
#[test]
#[ignore = "a device report, not a check"]
fn print_the_exit_probe_curves() {
    let ctx = scratch_context();
    let p = ctx.params();
    let far = Instant::now() + std::time::Duration::from_secs(120);
    let tiny_floor = {
        let rig = Rig::new(&ctx, kernel_source("", "f32", "in0[i]", "", "x"), "CostLaunch", 1, 1).unwrap();
        let ns = rig.time(&ctx, 0, 0, 64).unwrap();
        rig.release(&ctx);
        ns
    };
    println!("device f32 {:.0} ops/ns, dram {:.0} GB/s, balance {:.1} ops/B, launch floor {:.0} ns", p.f32_ops_per_ns, p.dram_gbs, p.f32_ops_per_ns / p.dram_gbs, tiny_floor);
    let copy_curve = probe::curve(&ctx, kernel_source("", "f32", "in0[i]", "", "x"), "CostCopy", 0, far).unwrap();
    let floor = probe::floor(&ctx, far).unwrap();
    let from = probe::dram_from(p.l2_bytes);
    println!("floor {floor:.0} ns, DRAM sizes from 2^{} (L2 {:?})", from.ilog2(), p.l2_bytes);
    let print = |name: &str, points: &[(u32, f64)], work: f64, unit: &str, from: u32| {
        let best = points.iter().map(|&(n, ns)| work * f64::from(n) / ns).fold(0.0, f64::max);
        println!("{name}: knee net of the floor {:?}, over the whole time {:?}", probe::knee_of(points, work, floor, from), probe::knee_of(points, work, 0.0, 0));
        for &(n, ns) in points {
            let rate = work * f64::from(n) / ns;
            let net = work * f64::from(n) / (ns - floor).max(0.25 * ns);
            println!("  n 2^{:<2} {:>9.2} us {:>9.1} {unit} {:>5.1} % of the best; net of the floor {:>9.1}", n.ilog2(), ns / 1e3, rate, 100.0 * rate / best, net);
        }
    };
    print("copy (D7b)", &copy_curve, 8.0, "GB/s", from);
    let alu = || kernel_source("", "f32", "in0[i]", "x = x * 1.0001 + 0.5;", "x");
    let chosen = probe::alu_steps(p.f32_ops_per_ns, p.dram_gbs);
    for k in [128, chosen, 4 * chosen] {
        let curve = probe::curve(&ctx, alu(), "CostAlu", k, far).unwrap();
        print(&format!("alu k={k}{} (D7c)", if k == chosen { " (chosen)" } else { "" }), &curve, 2.0 * f64::from(k), "ops/ns", 0);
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
    private_cache("hostprobe");
    let ctx = scratch_context();
    let ns = probe::host(&ctx, Instant::now() + std::time::Duration::from_secs(10)).expect("the probe finishes");
    println!("H1 on {:?}: {ns:.1} ns per thousand instructions (default {})", ctx.backend(), DeviceParams::HOST_NS_PER_KINSTR);
    assert!(ns.is_finite() && ns > 1.0 && ns < 10_000.0);
}
