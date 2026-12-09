use super::*;
use crate::context::ContextOptions;
use crate::jit::structured::telemetry::RouteKey;
use luma_core::BackendKind;

const INCUMBENT: u8 = 1;
const CHALLENGER: u8 = 8;
const ESTIMATED: f64 = 0.5;
/// What the model said of the override: half the incumbent's time, which was 2000 ns.
const SAID: Said = Said { ratio: ESTIMATED, saving_ns: 1000.0 };
/// Timed launches of each route a test asks for.
const K: u32 = 4;

fn cpu(check: Check) -> Context {
    let ctx = Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false), |tuning| {
        (tuning.telemetry_every, tuning.telemetry_min, tuning.override_check) = (32, K, check);
    })
    .unwrap();
    ctx.set_counting(true);
    ctx
}

/// A context whose timed launches cost `timed_launch_ns` each (what the probe measures), so that a trial is charged for them.
fn timed_at(timed_launch_ns: f64) -> Context {
    let mut params = luma_core::DeviceParams::TEST;
    params.timed_launch_ns = timed_launch_ns;
    let ctx = Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false).device_params(params), |tuning| {
        (tuning.telemetry_every, tuning.telemetry_min, tuning.override_check) = (32, K, Check::Measure);
    })
    .unwrap();
    ctx.set_counting(true);
    ctx
}

fn site(ctx: &Context) -> Override {
    Override::begin(ctx, Class::Coarsen, 1 << 20, INCUMBENT, CHALLENGER, SAID)
}

/// Makes the launches the site asks for until it asks for none that is timed: the routes in order, and how many launches were timed.
fn launches(ctx: &Context, site: &mut Override, most: usize) -> (Vec<u8>, usize) {
    let (mut routes, mut timed) = (Vec::new(), 0);
    for _ in 0..most {
        let route = site.route(ctx);
        routes.push(route);
        if let Some(tag) = site.commit(ctx, route) {
            timed += 1;
            // (The launch itself is not made: the timing the backend would report is put in by the test.)
            ctx.jit().telemetry.finish_route(ctx, tag, false);
        }
    }
    (routes, timed)
}

fn report(ctx: &Context, site: &Override, challenger: &[f32], incumbent: &[f32]) {
    let telemetry = &ctx.jit().telemetry;
    for &ns in challenger {
        telemetry.push_route(RouteKey { site: site.site, route: 1 }, ns);
    }
    for &ns in incumbent {
        telemetry.push_route(RouteKey { site: site.site, route: 0 }, ns);
    }
}

fn count(ctx: &Context, counter: Counter) -> u64 {
    ctx.counts().get(counter)
}

#[test]
fn the_two_routes_alternate_the_challenger_first_and_the_first_launch_of_each_is_not_timed() {
    let ctx = cpu(Check::Measure);
    let mut site = site(&ctx);
    assert!(ctx.jit().telemetry.trialing());
    let (routes, timed) = launches(&ctx, &mut site, 2 * (K as usize + 1));
    let alternating: Vec<u8> = (0..routes.len()).map(|at| if at % 2 == 0 { CHALLENGER } else { INCUMBENT }).collect();
    assert_eq!(routes, alternating);
    assert_eq!(timed, 2 * K as usize, "every launch but the first of each route");
    assert_eq!(count(&ctx, Counter::OverrideTrial), 2 * u64::from(K));
    // Nothing more is timed while the timings are awaited, and the route is the incumbent's.
    let (routes, timed) = launches(&ctx, &mut site, 5);
    assert_eq!((routes, timed), (vec![INCUMBENT; 5], 0));
    assert_eq!(count(&ctx, Counter::Override), 1);
}

#[test]
fn a_site_runs_the_incumbent_until_its_trial_is_paid_for_by_the_saving_it_could_make() {
    // 2 x 4 timed launches at 40 us each: 320 us, over a saving of 1 us a launch: 320 launches of the incumbent first.
    let ctx = timed_at(40_000.0);
    assert_eq!(wait(&ctx, SAID), 320);
    let mut site = site(&ctx);
    assert!(!ctx.jit().telemetry.trialing(), "nothing is timed while the site waits");
    assert_eq!(count(&ctx, Counter::Override), 1);
    let (routes, timed) = launches(&ctx, &mut site, 320);
    assert_eq!((routes, timed), (vec![INCUMBENT; 320], 0), "the unverified override does not run");
    assert!(!site.trying() && site.unsettled());
    assert_eq!(count(&ctx, Counter::OverrideTrial), 0);
    // The next decision starts the trial: the challenger first, as ever.
    let (routes, timed) = launches(&ctx, &mut site, 2 * (K as usize + 1));
    assert!(ctx.jit().telemetry.trialing());
    assert_eq!(routes[..2], [CHALLENGER, INCUMBENT]);
    assert_eq!(timed, 2 * K as usize, "the first launch of each route is not timed");
}

#[test]
fn the_wait_is_the_trials_cost_over_the_saving_of_a_launch() {
    let said = |saving_ns| Said { ratio: 0.5, saving_ns };
    let ctx = timed_at(40_000.0);
    assert_eq!((wait(&ctx, said(320_000.0)), wait(&ctx, said(1_000.0)), wait(&ctx, said(7_000.0))), (1, 320, 46));
    assert_eq!(wait(&ctx, said(0.0)), u64::MAX, "no saving is never paid back");
    // Timings that were not measured are not charged: the trial starts at once.
    assert_eq!(wait(&timed_at(0.0), said(1_000.0)), 0);
}

#[test]
fn a_challenger_that_is_measured_faster_is_kept() {
    let ctx = cpu(Check::Measure);
    let mut site = site(&ctx);
    launches(&ctx, &mut site, 2 * (K as usize + 1));
    report(&ctx, &site, &[100.0, 101.0, 99.0, 100.0], &[130.0, 131.0, 129.0, 130.0]);
    assert_eq!(site.route(&ctx), CHALLENGER);
    assert!(!ctx.jit().telemetry.trialing(), "a settled site stops asking for timed launches");
    assert_eq!((count(&ctx, Counter::OverrideVerified), count(&ctx, Counter::OverrideReverted)), (1, 0));
    assert_eq!(launches(&ctx, &mut site, 3), (vec![CHALLENGER; 3], 0));
    assert_eq!(margin(&ctx, Class::Coarsen, 0.24), 0.24);
}

#[test]
fn a_challenger_that_loses_reverts_and_the_margin_of_its_class_grows_to_the_error() {
    let ctx = cpu(Check::Measure);
    let mut site = site(&ctx);
    launches(&ctx, &mut site, 2 * (K as usize + 1));
    // The model said 0.5; the challenger measured 1.6 times the incumbent.
    report(&ctx, &site, &[160.0, 161.0, 159.0, 160.0], &[100.0, 101.0, 99.0, 100.0]);
    assert_eq!(site.route(&ctx), INCUMBENT);
    assert_eq!((count(&ctx, Counter::OverrideVerified), count(&ctx, Counter::OverrideReverted)), (0, 1));
    let error = (ESTIMATED / 1.6 - 1.0f64).abs();
    assert!((margin(&ctx, Class::Coarsen, 0.24) - error).abs() < 1e-6, "{}", margin(&ctx, Class::Coarsen, 0.24));
    assert_eq!(margin(&ctx, Class::Stage, 0.42), 0.42, "the other class keeps its own");
    assert_eq!(launches(&ctx, &mut site, 3), (vec![INCUMBENT; 3], 0));
}

#[test]
fn a_challenger_must_be_faster_by_the_margin_of_a_stored_winner() {
    let ctx = cpu(Check::Measure);
    for (challenger, kept) in [(96.0f32, true), (98.0, false), (100.0, false)] {
        let mut site = site(&ctx);
        launches(&ctx, &mut site, 2 * (K as usize + 1));
        report(&ctx, &site, &[challenger; 4], &[100.0; 4]);
        assert_eq!(site.route(&ctx) == CHALLENGER, kept, "{challenger}");
    }
}

#[test]
fn timings_that_disagree_are_taken_again_once_and_then_the_incumbent_stays() {
    let ctx = cpu(Check::Measure);
    let mut site = site(&ctx);
    launches(&ctx, &mut site, 2 * (K as usize + 1));
    // A slow window: one sample of the challenger is five times the rest.
    report(&ctx, &site, &[100.0, 100.0, 100.0, 500.0], &[130.0; 4]);
    // The first time the routes are timed again, the challenger first.
    assert_eq!(site.route(&ctx), CHALLENGER);
    assert!(site.trying());
    let (routes, timed) = launches(&ctx, &mut site, 2 * K as usize);
    assert_eq!(timed, 2 * K as usize, "fresh samples of both routes, the warm-up launches are not made again");
    assert_eq!(routes[..2], [CHALLENGER, INCUMBENT]);
    report(&ctx, &site, &[100.0, 100.0, 100.0, 500.0], &[130.0; 4]);
    assert_eq!(site.route(&ctx), INCUMBENT);
    assert!(!site.trying());
    assert_eq!((count(&ctx, Counter::OverrideVerified), count(&ctx, Counter::OverrideReverted)), (0, 1));
    assert_eq!(margin(&ctx, Class::Coarsen, 0.24), 0.24, "timings that said nothing show no error of the model");
}

#[test]
fn while_a_recording_is_open_the_incumbent_runs_and_a_kept_challenger_retires_what_was_recorded() {
    use crate::jit::plancache::{recording_set, WALKING};
    let ctx = cpu(Check::Measure);
    let (mut recorded, mut untouched) = (site(&ctx), site(&ctx));
    let epoch = ctx.jit().plan_epoch();
    recording_set(WALKING, true);
    // A plan or a tape made now holds what the launch runs: the incumbent, never the challenger nobody timed.
    assert_eq!((recorded.route(&ctx), recorded.commit(&ctx, INCUMBENT).is_none()), (INCUMBENT, true));
    recording_set(WALKING, false);
    for site in [&mut recorded, &mut untouched] {
        launches(&ctx, site, 2 * (K as usize + 2));
        report(&ctx, site, &[100.0; 4], &[130.0; 4]);
        assert_eq!(site.route(&ctx), CHALLENGER);
    }
    // The epoch moved once, for the site whose plans hold the incumbent; the other did not move it again.
    assert_eq!(ctx.jit().plan_epoch(), epoch + 1);
}

#[test]
fn a_site_whose_launches_are_never_timed_settles_on_the_incumbent() {
    let ctx = cpu(Check::Measure);
    let mut site = site(&ctx);
    // The launches never reach `timed` (no commit): as many decisions as a batch holds without a launch or a timing, twice.
    for _ in 0..2 * (BATCH_LIMIT as usize + 2) {
        site.route(&ctx);
    }
    assert!(!site.trying());
    assert_eq!(site.route(&ctx), INCUMBENT);
    assert!(!ctx.jit().telemetry.trialing());
    assert_eq!(count(&ctx, Counter::OverrideReverted), 1);
}

#[test]
fn a_site_that_makes_no_progress_for_as_many_calls_as_a_route_needs_launches_is_given_up() {
    let ctx = cpu(Check::Measure);
    let mut site = site(&ctx);
    let gap = |ctx: &Context| (0..=K + 1).for_each(|_| ctx.jit().k3_call_ended());
    assert!(ctx.jit().telemetry.timing(calls(&ctx)), "launches look for a site that has just begun");
    // The step is replayed from a plan: no launch decides, nothing is timed, and launches stop looking for the site.
    gap(&ctx);
    assert!(!ctx.jit().telemetry.timing(calls(&ctx)));
    // The first decision after such a gap starts the timings again, once (the challenger's first launch); the second gap settles on the incumbent.
    assert_eq!(site.route(&ctx), CHALLENGER);
    assert!(site.trying() && ctx.jit().telemetry.timing(calls(&ctx)));
    gap(&ctx);
    assert_eq!(site.route(&ctx), INCUMBENT);
    assert!(!site.trying());
    assert_eq!(count(&ctx, Counter::OverrideReverted), 1);
}

#[test]
fn a_context_that_trusts_the_model_takes_its_route_at_once_and_one_that_cannot_time_does_not_override() {
    let ctx = cpu(Check::Trust);
    let mut trusted = site(&ctx);
    assert_eq!(trusted.route(&ctx), CHALLENGER);
    assert!(!trusted.trying() && !ctx.jit().telemetry.trialing());
    assert_eq!(count(&ctx, Counter::Override), 1);
    assert_eq!(check(&ctx), Check::Trust);
    assert_eq!(check(&cpu(Check::Never)), Check::Never);
}

#[test]
fn the_conservative_path_and_timing_turned_off_make_no_override() {
    let safe = Context::with_options(ContextOptions { safe: true, ..ContextOptions::default().backend(BackendKind::Cpu).calibrate(false) }).unwrap();
    assert_eq!(check(&safe), Check::Never);
    let untimed = Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false), |tuning| tuning.telemetry_every = 0).unwrap();
    assert_eq!(check(&untimed), Check::Never);
    assert_eq!(check(&cpu(Check::Measure)), Check::Measure);
}

#[test]
fn a_site_that_is_dropped_while_timing_gives_its_place_back() {
    let ctx = cpu(Check::Measure);
    let site = site(&ctx);
    assert!(ctx.jit().telemetry.trialing());
    drop(site);
    assert!(!ctx.jit().telemetry.trialing());
}

/// A launch of a built-in kernel (a fill of 64 words): what a site's launch is, for the backend that times it.
fn launch_fill(ctx: &Context) -> crate::error::Result<()> {
    use crate::builtin::Builtin;
    use crate::context::RawArg;
    let core = ctx.builtin(Builtin::Fill, "u32")?;
    let buffer = ctx.alloc_buffer(256, crate::context::STORAGE_USAGE)?;
    let launched = ctx.launch(&core, [1, 1, 1], [64, 1, 1], &[RawArg::write(&buffer, 256), RawArg::Uniform(bytemuck::bytes_of(&7u32))]);
    ctx.recycle(buffer);
    launched
}

#[test]
fn the_launches_of_a_site_are_timed_by_the_backend_and_the_site_settles_on_what_they_say() {
    let ctx = cpu(Check::Measure);
    let key = crate::jit::kidx_tests::negate(0);
    let len = 1 << 20;
    // The program has been acquired (its kernel is built and a call has ended): the model may look at it.
    let (mut built, mut scalars) = (key.clone(), Vec::new());
    ctx.jit().kernel(&ctx, &mut built, &mut scalars).unwrap();
    ctx.flush().unwrap();
    let first = ctx.jit().coarsen_override(&ctx, &key, len, INCUMBENT, CHALLENGER, SAID);
    assert_eq!(first, CHALLENGER, "the site starts with the challenger");
    assert!(ctx.jit().telemetry.trialing());
    let mut routes = Vec::new();
    for _ in 0..8 * K as usize {
        let route = ctx.jit().program_work(&ctx, &key, INCUMBENT, len).and_then(|work| work.route).expect("the site is known to the program");
        routes.push(route);
        let mut launched = key.clone();
        launched.coarsen = route;
        super::timed(&ctx, &launched, len, || launch_fill(&ctx)).unwrap();
        if !ctx.jit().telemetry.trialing() {
            break;
        }
    }
    assert!(!ctx.jit().telemetry.trialing(), "the site settled: {routes:?}");
    assert_eq!(routes[..4], [CHALLENGER, INCUMBENT, CHALLENGER, INCUMBENT]);
    let (verified, reverted) = (count(&ctx, Counter::OverrideVerified), count(&ctx, Counter::OverrideReverted));
    assert_eq!(verified + reverted, 1);
    assert!(count(&ctx, Counter::OverrideTrial) >= 2 * u64::from(K));
    // What it settled on is what the site runs from now on, without timing anything.
    let settled = ctx.jit().program_work(&ctx, &key, INCUMBENT, len).and_then(|work| work.route).unwrap();
    assert_eq!(settled, if verified == 1 { CHALLENGER } else { INCUMBENT });
    let timed = count(&ctx, Counter::OverrideTrial);
    let mut launched = key.clone();
    launched.coarsen = settled;
    super::timed(&ctx, &launched, len, || launch_fill(&ctx)).unwrap();
    assert_eq!(count(&ctx, Counter::OverrideTrial), timed);
}

mod persona {
    use super::*;
    use crate::Array;
    use luma_core::hal::Persona;

    fn chain(x: &Array<f64>) -> Array<f64> {
        let mut z = x.clone();
        for i in 0..16usize {
            z = match i % 4 {
                0 => &z * (0.999 - 0.0001 * (i % 7) as f64),
                1 => &z + 0.01 * (1 + i % 5) as f64,
                2 => z.abs() * 0.5,
                _ => &z - 0.005 * (1 + i % 3) as f64,
            };
        }
        z
    }

    #[test]
    fn a_persona_takes_the_models_overrides_as_decided_and_counts_them() {
        crate::testkit::hold_pool_timing();
        let ctx = Context::with_options(ContextOptions::from_env().persona(Persona::Rtx3090Cuda).synchronous_builds(true)).unwrap();
        ctx.set_counting(true);
        assert_eq!(ctx.tuning().override_check, Check::Trust);
        let x = Array::<f64>::from_slice_on(&ctx, &vec![1.0; 1 << 20], 1 << 20).unwrap();
        x.eval().unwrap();
        chain(&x).to_vec().unwrap();
        for _ in 0..3 {
            chain(&x).eval().unwrap();
            ctx.sync().unwrap();
        }
        let counts = ctx.counts();
        assert!(counts.get(Counter::Override) >= 1, "the f64 chain is the model's override of the incumbent on this device: {counts:?}");
        assert_eq!((counts.get(Counter::OverrideTrial), counts.get(Counter::OverrideVerified), counts.get(Counter::OverrideReverted)), (0, 0, 0), "{counts:?}");
        assert!(!ctx.jit().telemetry.trialing());
    }
}
