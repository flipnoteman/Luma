use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use luma_core::{BackendError, BackendKind, CompiledKernel, NativeKernel, RawKernel, Verdict};

use super::cache::entries_id;
use super::execute::execute_in;
use super::selection::{ranking, Selection};
use super::{select_in, Skip, StrategyOverride};
use crate::array::Failure;
use crate::caps::Caps;
use crate::context::Context;
use crate::error::LumaError;
use crate::jit::structured::strategy::{table, BitClass, FamilyTag, FitsInputs, NumClass, Output, Params, Residencies, Strategy, StrategyId, Subject, FAMILY_COUNT, MAX_PER_FAMILY};
use crate::jit::structured::telemetry::{CellKey, ShapeClass};
use crate::array::Storage;
use crate::context::ContextOptions;
use crate::gpu_type::ElemLayout;
use crate::jit::structured::emit::Emit;
use crate::jit::structured::strategy::{Boundary, BoundaryAttrs, CostFn, Estimate, FitsFn, Lowered, LowerFn, ReduceParams, SplitClass, Warm, WarmFn};
use crate::kernel::KernelCore;
use crate::profile::DecisionSite;

type Fits = FitsFn;
type Cost = CostFn;
type Lower = LowerFn;

fn cpu() -> Context {
    Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false)).unwrap()
}

fn cpu_with(tune: impl FnOnce(&mut crate::tuning::Tuning)) -> Context {
    Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false), tune).unwrap()
}

#[track_caller]
fn here() -> &'static Location<'static> {
    Location::caller()
}

fn boundary() -> Boundary<'static> {
    Boundary::new(FamilyTag::Reduce, "test", here(), [1 << 16, 1, 1, 1], BoundaryAttrs::None)
}

fn params() -> Params {
    Params::Reduce(ReduceParams { pass: super::super::strategy::PassMode::Auto, groups: 1 })
}

fn fits_always(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    Some(params())
}

fn fits_never(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    None
}

fn no_warm(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: Vec::new() })
}

fn split(_: &Subject<'_>, _: &Params) -> SplitClass {
    SplitClass::Reduce
}

fn lower_done(_: &Subject<'_>, _: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    Ok(Lowered::Done(Output::Storage(Arc::new(Storage::new(emit.ctx(), 1, ElemLayout::plain(4))))))
}

fn lower_declined(_: &Subject<'_>, _: &Params, _: &mut Emit<'_>) -> Result<Lowered, Failure> {
    Ok(Lowered::Declined)
}

#[allow(clippy::too_many_arguments)]
const fn strat(id: u8, name: &'static str, bits: u16, baseline: bool, fits: Fits, cost: Option<Cost>, warm: WarmFn, lower: Lower) -> Strategy {
    Strategy {
        id: StrategyId(FamilyTag::Reduce, id),
        name,
        needs: Caps::empty(),
        numerics: NumClass::Exact,
        bits: BitClass(bits),
        baseline,
        group: 0,
        prologue: false,
        reads: FitsInputs::NONE,
        epilogue: false,
        replayable: false,
        fits,
        cost,
        split,
        warm,
        lower: Some(lower),
    }
}

/// Every key a table's entries make in the selection caches names them uniquely: no two entry slices with different strategies share
/// (first id, length). A new table that reuses a family's numbers, or a stage that starts where another does and is as long, fails here
/// before one table's selection can be answered for another's.
#[test]
fn entries_are_named_uniquely() {
    use std::collections::HashMap;
    use super::super::strategy::{table, extra};
    use crate::jit::structured::strategy::FamilyTag;
    let mut tables: Vec<&'static [Strategy]> = Vec::new();
    for family in 0..FAMILY_COUNT {
        let tag = [FamilyTag::Reduce, FamilyTag::Sort, FamilyTag::Scan, FamilyTag::Scatter, FamilyTag::Search, FamilyTag::Compact, FamilyTag::Merge, FamilyTag::Contraction, FamilyTag::LineSolve, FamilyTag::Factor, FamilyTag::Spectral, FamilyTag::Sample, FamilyTag::Conv, FamilyTag::Window, FamilyTag::Opaque, FamilyTag::Generic][family];
        assert_eq!(tag.index(), family);
        tables.push(table(tag));
        tables.push(extra(tag));
    }
    tables.push(&super::super::contraction::CONTRACTION_HALF);
    // A strategy's number is its place in its family's table (the contraction family numbers across its main table and the tables
    // beside it), and no number repeats within a table.
    for entries in &tables {
        let mut numbers: Vec<_> = entries.iter().map(|entry| entry.id).collect();
        numbers.sort_by_key(|id| (id.0.index(), id.1));
        numbers.dedup();
        assert_eq!(numbers.len(), entries.len());
    }
    for family in (0..FAMILY_COUNT).filter(|&family| family != FamilyTag::Contraction.index()) {
        for (at, entry) in tables[2 * family].iter().enumerate() {
            assert_eq!((entry.id.0.index(), usize::from(entry.id.1)), (family, at), "{}", entry.name);
        }
    }
    // Every run of every table (the whole table, any stage of it, one entry) and its key; equal keys must be equal entries.
    type Run = Vec<(StrategyId, &'static str, usize)>;
    let mut seen: HashMap<(u64, usize), Run> = HashMap::new();
    for entries in &tables {
        for start in 0..entries.len() {
            for end in start + 1..=entries.len() {
                let run = &entries[start..end];
                let key = (entries_id(run), run.len());
                let content: Vec<_> = run.iter().map(|entry| (entry.id, entry.name, entry.fits as usize)).collect();
                match seen.get(&key) {
                    Some(held) => assert_eq!(held, &content, "two different runs of entries share the key {key:?}"),
                    None => {
                        seen.insert(key, content);
                    }
                }
            }
        }
    }
    // The fields of the id are disjoint: the family and number of the first entry read back out of it.
    for entries in &tables {
        for entry in entries.iter() {
            let id = entries_id(std::slice::from_ref(entry));
            assert_eq!((id & 0xff, (id >> 8) & 0xff, id >> 16), (u64::from(entry.id.1), entry.id.0.index() as u64, 1));
        }
    }
}

fn select_of(table: &'static [Strategy], ctx: &Context, forced: Option<StrategyId>) -> Selection {
    let b = boundary();
    select_in(table, ctx, &Subject::Boundary(&b), &Residencies::DEVICE, forced).expect("a strategy fits")
}

fn id(at: u8) -> StrategyId {
    StrategyId(FamilyTag::Reduce, at)
}

// -- the table of the reductions --

#[test]
fn the_reduce_table_is_well_formed() {
    let entries = table(FamilyTag::Reduce);
    assert!(entries.len() <= MAX_PER_FAMILY);
    for (at, strategy) in entries.iter().enumerate() {
        assert_eq!(usize::from(strategy.id.1), at, "{} sits at its id", strategy.name);
        assert_eq!(strategy.id.family(), FamilyTag::Reduce);
        assert!(strategy.baseline && strategy.cost.is_none() && strategy.lower.is_some());
        assert_eq!(StrategyId::parse(FamilyTag::Reduce, strategy.name), Some(strategy.id));
        assert_eq!(strategy.id.name(), strategy.name);
        assert_eq!(entries.iter().filter(|other| other.group == strategy.group).count(), 1, "every Reduce entry is its own group");
    }
    let names: Vec<&str> = entries.iter().map(|strategy| strategy.name).collect();
    assert_eq!(names, ["host", "merged", "axis-merged", "bits", "single-pass", "two-pass", "axis"]);
}

// -- select --

fn cost_panics(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    panic!("cost was called")
}

static ONE_FITS: [Strategy; 2] = [
    strat(0, "a", 1, true, fits_always, Some(cost_panics), no_warm, lower_done),
    strat(1, "b", 1, true, fits_never, Some(cost_panics), no_warm, lower_done),
];

#[test]
fn a_single_fitting_strategy_is_returned_without_calling_cost() {
    let ctx = cpu();
    let selection = select_of(&ONE_FITS, &ctx, None);
    assert_eq!(selection.id, id(0));
    assert_eq!(selection.rest.iter().count(), 0);
}

static NO_COST: [Strategy; 3] = [
    strat(0, "a", 1, true, fits_always, None, no_warm, lower_done),
    strat(1, "b", 2, true, fits_always, None, no_warm, lower_done),
    strat(2, "c", 3, true, fits_always, None, no_warm, lower_done),
];

#[test]
fn candidates_with_no_cost_keep_table_order() {
    let ctx = cpu();
    let selection = select_of(&NO_COST, &ctx, None);
    assert_eq!(ranking(&selection), vec![0, 1, 2]);
    assert_eq!(selection.rest.iter().map(|(rest, _)| rest.1).collect::<Vec<_>>(), vec![1, 2]);
}

#[test]
fn an_override_names_the_one_strategy() {
    let ctx = cpu();
    let selection = select_of(&NO_COST, &ctx, Some(id(1)));
    assert_eq!(selection.id, id(1));
    assert_eq!(selection.rest.iter().count(), 0, "the forced strategy is the only candidate");
    // The text of LUMA_STRATEGY names one strategy of a family.
    let forced = StrategyOverride::parse("reduce:two-pass").unwrap();
    assert_eq!(forced.of(FamilyTag::Reduce), Some(StrategyId::REDUCE_TWO_PASS));
    assert_eq!(StrategyOverride::parse(" reduce : host , ").unwrap().of(FamilyTag::Reduce), Some(StrategyId::REDUCE_HOST));
    assert_eq!(StrategyOverride::parse("").unwrap(), StrategyOverride::default());
}

static FORCED_NO_FIT: [Strategy; 2] = [
    strat(0, "a", 1, true, fits_always, None, no_warm, lower_done),
    strat(1, "b", 1, true, fits_never, None, no_warm, lower_done),
];

#[test]
fn an_override_that_does_not_fit_falls_back_and_is_recorded() {
    let ctx = cpu();
    ctx.record_decisions(true);
    let b = boundary();
    execute_in(&FORCED_NO_FIT, &ctx, &Subject::Boundary(&b), Some(id(1))).ok().expect("the default selection runs");
    let decisions = ctx.take_decisions();
    let [decision] = decisions.as_slice() else { panic!("one decision: {decisions:?}") };
    assert_eq!(decision.site, DecisionSite::ReducePlan);
    assert_eq!(decision.chosen, "a");
    assert_eq!(decision.candidates, vec![("b".into(), Verdict::Rejected("forced strategy does not fit"))]);
}

#[test]
fn an_unknown_override_fails_context_creation() {
    let open = |text: &'static str| Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false).strategy(text));
    for text in ["reduce:nope", "sort:merge", "reduce", "reduce:two-pass,scan:x"] {
        let error = open(text).err().unwrap_or_else(|| panic!("{text:?} opened"));
        assert!(matches!(error, LumaError::InvalidOption(_)), "{text:?}: {error:?}");
    }
    assert!(open("reduce:two-pass").is_ok());
}

static FLAG_C: AtomicBool = AtomicBool::new(false);

fn fits_flag_c(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    FLAG_C.load(Ordering::Relaxed).then(params)
}

fn cost_a(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    Estimate { ns: 300.0, measured: false }
}

fn cost_b(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    Estimate { ns: 100.0, measured: false }
}

fn cost_c(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    Estimate { ns: 200.0, measured: false }
}

static RANKED: [Strategy; 3] = [
    strat(0, "a", 1, true, fits_always, Some(cost_a), no_warm, lower_done),
    strat(1, "b", 1, true, fits_always, Some(cost_b), no_warm, lower_done),
    strat(2, "c", 1, true, fits_flag_c, Some(cost_c), no_warm, lower_done),
];

#[test]
fn a_changed_fit_set_recomputes_the_ranking() {
    let ctx = cpu();
    let first = select_of(&RANKED, &ctx, None);
    assert_eq!(ranking(&first), vec![1, 0], "by ascending cost");
    assert_eq!(first.id, id(1));
    // Another entry fits now: ranked again.
    FLAG_C.store(true, Ordering::Relaxed);
    let third = select_of(&RANKED, &ctx, None);
    assert_eq!(ranking(&third), vec![1, 2, 0]);
}

// -- measured costs --

static FLAG_ONE_MEASURED: AtomicBool = AtomicBool::new(false);

fn cost_100(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    Estimate { ns: 100.0, measured: false }
}

fn cost_150(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    Estimate { ns: 150.0, measured: false }
}

fn cost_200(_: &Subject<'_>, _: &Params, _: &Context, _: &Residencies) -> Estimate {
    Estimate { ns: 200.0, measured: false }
}

static CLASSES: [Strategy; 3] = [
    strat(0, "a", 1, true, fits_always, Some(cost_100), no_warm, lower_done),
    strat(1, "b", 2, true, fits_always, Some(cost_150), no_warm, lower_done),
    strat(2, "c", 1, true, fits_always, Some(cost_200), no_warm, lower_done),
];

fn feed(ctx: &Context, strategy: u8, ns: f64) {
    let b = boundary();
    let cell = CellKey { strategy: id(strategy), shape: ShapeClass::of(Subject::Boundary(&b).dims()), numerics: ctx.numerics() };
    for _ in 0..ctx.tuning().telemetry_min {
        ctx.jit().telemetry.complete(ctx.tuning().telemetry_min, cell, ns);
    }
}

#[test]
fn measured_costs_reorder_only_within_a_bit_class() {
    let _ = &FLAG_ONE_MEASURED;
    let ctx = cpu();
    assert_eq!(ranking(&select_of(&CLASSES, &ctx, None)), vec![0, 1, 2], "static costs");
    // `a` measured slow, `c` fast: both of class 1, so they trade places; `b` (class 2) keeps its place however it measures.
    feed(&ctx, 0, 5000.0);
    assert_eq!(ranking(&select_of(&CLASSES, &ctx, None)), vec![0, 1, 2], "one member of the class measured: static costs for the set");
    feed(&ctx, 2, 50.0);
    assert_eq!(ranking(&select_of(&CLASSES, &ctx, None)), vec![2, 1, 0], "the class is measured: its members reorder in their places");
    feed(&ctx, 1, 1.0);
    assert_eq!(ranking(&select_of(&CLASSES, &ctx, None)), vec![2, 1, 0], "a class of one never moves");
}

// -- background compile and budget --

#[derive(Debug)]
struct Dummy;
impl NativeKernel for Dummy {}

fn compiled(raw: RawKernel) -> Arc<KernelCore> {
    Arc::new(CompiledKernel { id: 0, label: "test".into(), raw, bindings: Vec::new(), declared: 0, used: None, workgroup: [1, 1, 1] })
}

static LATCH: AtomicBool = AtomicBool::new(false);

/// A kernel whose compile waits on [`LATCH`].
fn held() -> &'static Arc<KernelCore> {
    static KERNEL: OnceLock<Arc<KernelCore>> = OnceLock::new();
    KERNEL.get_or_init(|| {
        compiled(RawKernel::spawn(|| {
            for _ in 0..4000 {
                if LATCH.load(Ordering::Acquire) {
                    return Ok(Dummy);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(BackendError::Gpu("the latch was never released".into()))
        }))
    })
}

fn warm_held(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: vec![Arc::clone(held())] })
}

static RAN: AtomicU32 = AtomicU32::new(0);

fn lower_a(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    // The strategy needs its kernel: this is where a launch waits for the compile.
    held().raw.resolve::<Dummy>().map_err(|error| LumaError::Gpu(error.to_string()))?;
    RAN.store(1, Ordering::Relaxed);
    lower_done(subject, params, emit)
}

fn lower_b(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    RAN.store(2, Ordering::Relaxed);
    lower_done(subject, params, emit)
}

static SAME_CLASS: [Strategy; 2] = [
    strat(0, "new", 1, false, fits_always, Some(cost_100), warm_held, lower_a),
    strat(1, "old", 1, true, fits_always, Some(cost_200), no_warm, lower_b),
];

#[test]
fn a_non_baseline_strategy_is_skipped_until_its_kernel_is_ready() {
    let (_timing, ctx) = (crate::testkit::pool_timing(), cpu());
    let first = select_of(&SAME_CLASS, &ctx, None);
    assert_eq!(first.id, id(1), "the compile is held: the baseline of the same class runs");
    assert_eq!(first.skipped[0], Skip::Compiling);
    assert_eq!(first.rest.iter().count(), 0, "a strategy that is compiling is not a fallback");
    // The ranking is not memoised: the call that finds the kernel ready takes the new strategy.
    LATCH.store(true, Ordering::Release);
    let start = std::time::Instant::now();
    while !held().raw.is_ready() {
        assert!(start.elapsed() < Duration::from_secs(20), "the kernel never compiled");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(select_of(&SAME_CLASS, &ctx, None).id, id(0));
}

static LATCH_2: AtomicBool = AtomicBool::new(false);

fn held_2() -> &'static Arc<KernelCore> {
    static KERNEL: OnceLock<Arc<KernelCore>> = OnceLock::new();
    KERNEL.get_or_init(|| {
        compiled(RawKernel::spawn(|| {
            for _ in 0..4000 {
                if LATCH_2.load(Ordering::Acquire) {
                    return Ok(Dummy);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(BackendError::Gpu("the latch was never released".into()))
        }))
    })
}

fn warm_held_2(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: vec![Arc::clone(held_2())] })
}

static RAN_2: AtomicU32 = AtomicU32::new(0);

fn lower_new_2(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    held_2().raw.resolve::<Dummy>().map_err(|error| LumaError::Gpu(error.to_string()))?;
    RAN_2.store(1, Ordering::Relaxed);
    lower_done(subject, params, emit)
}

fn lower_old_2(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    RAN_2.store(2, Ordering::Relaxed);
    lower_done(subject, params, emit)
}

static OTHER_CLASS: [Strategy; 2] = [
    strat(0, "new", 1, false, fits_always, Some(cost_100), warm_held_2, lower_new_2),
    strat(1, "old", 2, true, fits_always, Some(cost_200), no_warm, lower_old_2),
];

#[test]
fn a_skipped_candidate_falls_back_only_to_the_same_bit_class() {
    let (_timing, ctx) = (crate::testkit::pool_timing(), cpu());
    let b = boundary();
    let subject = Subject::Boundary(&b);
    // Cold: the compile is held. The baseline is of another class (other bits), so the call blocks on the compile.
    let release = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(150));
        LATCH_2.store(true, Ordering::Release);
    });
    let selection = select_in(&OTHER_CLASS, &ctx, &subject, &Residencies::DEVICE, None).unwrap();
    assert_eq!(selection.id, id(0), "no candidate of the class can stand in");
    let started = std::time::Instant::now();
    execute_in(&OTHER_CLASS, &ctx, &subject, None).ok().expect("runs");
    release.join().unwrap();
    assert_eq!(RAN_2.load(Ordering::Relaxed), 1, "the new strategy ran, after waiting for its kernel");
    let cold = RAN_2.swap(0, Ordering::Relaxed);
    // Warm: the same strategy, the same answer.
    execute_in(&OTHER_CLASS, &ctx, &subject, None).ok().expect("runs");
    assert_eq!(RAN_2.load(Ordering::Relaxed), cold, "identical cold and warm");
    assert!(started.elapsed() < Duration::from_secs(30));
}

fn ready_kernel(slot: &'static OnceLock<Arc<KernelCore>>) -> Arc<KernelCore> {
    Arc::clone(slot.get_or_init(|| compiled(RawKernel::new(Dummy))))
}

static K1: OnceLock<Arc<KernelCore>> = OnceLock::new();
static K2: OnceLock<Arc<KernelCore>> = OnceLock::new();
static FIT_A1: AtomicBool = AtomicBool::new(false);
static FIT_A2: AtomicBool = AtomicBool::new(false);
static FIT_OLD: AtomicBool = AtomicBool::new(false);

fn fits_a1(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    FIT_A1.load(Ordering::Relaxed).then(params)
}

fn fits_a2(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    FIT_A2.load(Ordering::Relaxed).then(params)
}

fn fits_old(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    FIT_OLD.load(Ordering::Relaxed).then(params)
}

fn warm_k1(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: vec![ready_kernel(&K1)] })
}

fn warm_k2(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: vec![ready_kernel(&K2)] })
}

static BUDGETED: [Strategy; 3] = [
    strat(0, "a1", 1, false, fits_a1, Some(cost_100), warm_k1, lower_done),
    strat(1, "a2", 1, false, fits_a2, Some(cost_100), warm_k2, lower_done),
    strat(2, "old", 1, true, fits_old, Some(cost_200), no_warm, lower_done),
];

#[test]
fn the_variant_budget_refuses_new_kernels_but_not_baseline_ones() {
    let ctx = cpu_with(|tuning| tuning.variant_budget = 1);
    let family = FamilyTag::Reduce;
    FIT_OLD.store(true, Ordering::Relaxed);
    // The first kernel is within the budget.
    FIT_A1.store(true, Ordering::Relaxed);
    assert_eq!(select_of(&BUDGETED, &ctx, None).id, id(0));
    assert_eq!(ctx.jit().variants.built(family), 1);
    // A second kernel is over it: the baseline of the same class runs, which is never refused.
    FIT_A1.store(false, Ordering::Relaxed);
    FIT_A2.store(true, Ordering::Relaxed);
    let over = select_of(&BUDGETED, &ctx, None);
    assert_eq!(over.id, id(2));
    assert_eq!(over.skipped[1], Skip::Budget);
    assert_eq!(ctx.jit().variants.built(family), 1, "a refused kernel is not counted");
    // The first kernel was counted: it is still allowed.
    FIT_A1.store(true, Ordering::Relaxed);
    FIT_A2.store(false, Ordering::Relaxed);
    assert_eq!(select_of(&BUDGETED, &ctx, None).id, id(0));
    // Nothing of the class can stand in: the kernel is built anyway, and counted.
    FIT_A1.store(false, Ordering::Relaxed);
    FIT_A2.store(true, Ordering::Relaxed);
    FIT_OLD.store(false, Ordering::Relaxed);
    assert_eq!(select_of(&BUDGETED, &ctx, None).id, id(1));
    assert_eq!(ctx.jit().variants.built(family), 2);
}

static DECLINES: [Strategy; 3] = [
    strat(0, "a", 1, true, fits_always, None, no_warm, lower_declined),
    strat(1, "b", 2, true, fits_always, None, no_warm, lower_declined),
    strat(2, "c", 3, true, fits_always, None, no_warm, lower_done),
];

#[test]
fn a_declined_strategy_hands_over_to_the_next_candidate_and_is_recorded() {
    let ctx = cpu();
    let b = boundary();
    let subject = Subject::Boundary(&b);
    // Without a listener, and with one: the same walk down the table.
    execute_in(&DECLINES, &ctx, &subject, None).ok().expect("c runs");
    ctx.record_decisions(true);
    execute_in(&DECLINES, &ctx, &subject, None).ok().expect("c runs");
    let decisions = ctx.take_decisions();
    let [decision] = decisions.as_slice() else { panic!("{decisions:?}") };
    assert_eq!(decision.chosen, "c");
    assert_eq!(decision.candidates, vec![("a".into(), Verdict::Rejected("declined")), ("b".into(), Verdict::Rejected("declined"))]);
    // An override that declines hands over to the default selection.
    execute_in(&DECLINES, &ctx, &subject, Some(id(0))).ok().expect("c runs");
}

#[test]
fn boundary_candidates_come_in_table_order_and_honour_the_override() {
    let ctx = cpu();
    let b = boundary();
    let all: Vec<u8> = super::super::strategy::candidates_in(&FORCED_NO_FIT, &ctx, &b).map(|(found, _)| found.1).collect();
    assert_eq!(all, vec![0]);
    let all: Vec<u8> = super::super::strategy::candidates_in(&NO_COST, &ctx, &b).map(|(found, _)| found.1).collect();
    assert_eq!(all, vec![0, 1, 2]);
    let forcing = Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false).strategy("reduce:axis")).unwrap();
    // `axis` is a strategy of the real table that does not fit a boundary: the ordinary candidates come.
    let none: Vec<u8> = super::super::strategy::candidates_in(&NO_COST, &forcing, &b).map(|(found, _)| found.1).collect();
    assert_eq!(none, vec![0, 1, 2]);
}
