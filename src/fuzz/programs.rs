//! Running whole programs: the engine configurations, the known-failure filter, the drivers, and the shrinking of a failure.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use luma_io::{FailingIo, FailPlan, PoolIo};
use proptest::prelude::*;
use proptest::test_runner::{FileFailurePersistence, RngSeed, TestError, TestRunner};

use crate::{
    Array,
    Context,
    ContextOptions,
    CostModel,
};

use super::{ENDED_EARLY, Fail, KNOWN_HITS, Machine, OPENED, SAFE, SKIPPED};
use super::generator::{Config, CostChoice, Program};
use super::oracle_side::created_counts;

/// How many of the contexts this thread opened for programs are still alive. A program's context is gone once the program is: one that
/// stays keeps its device (on wgpu the driver has about 64) until its thread ends.
pub(crate) fn contexts_alive() -> usize {
    OPENED.with(|opened| {
        let mut opened = opened.borrow_mut();
        opened.retain(|weak| weak.upgrade().is_some());
        opened.len()
    })
}

/// The context of a program under its configuration; `None` if the device refuses it.
pub(super) fn engine(config: &Config) -> Option<Context> {
    // File leaves page in small segments through a small budget, so that they are read, dropped and read again.
    let (chunk_bytes, memory_budget) = if config.file_leaves {
        (Some(config.chunk_bytes.unwrap_or(1024)), Some(config.memory_budget.unwrap_or(1 << 14)))
    } else {
        (config.chunk_bytes, config.memory_budget)
    };
    let mut options = ContextOptions::from_env().calibrate(false).numerics(if config.fast_math { crate::Numerics::fast() } else { crate::Numerics::default() });
    options.safe = SAFE.with(std::cell::Cell::get);
    if config.df_split {
        options = options.df_fma(false);
    }
    if let Some(bytes) = chunk_bytes {
        options = options.chunk_bytes(bytes);
    }
    if let Some(bytes) = memory_budget {
        options = options.memory_budget(bytes);
    }
    if let Some(bytes) = config.slab_bytes {
        options = options.slab_bytes(Some(bytes));
    }
    let ctx = Context::with_options(options).ok()?;
    OPENED.with(|opened| opened.borrow_mut().push(ctx.downgrade()));
    if config.memory_budget.is_some() {
        // The arrays are too small for recomputing to beat a transfer: evict by lineage whenever it is allowed.
        ctx.pager().force_lineage();
    }
    let jit = ctx.jit();
    jit.set_max_nodes(config.max_nodes);
    if let Some(n) = config.max_inlined {
        jit.set_max_inlined(n);
    }
    if let Some(n) = config.max_live {
        jit.set_max_live(n);
    }
    if let Some(n) = config.max_inputs {
        jit.set_max_inputs(n);
    }
    ctx.set_assume_busy(config.assume_busy);
    jit.set_speculate(config.speculate);
    jit.set_simplify(config.simplify);
    jit.set_staging(config.staging);
    ctx.set_cost_model(match config.cost {
        CostChoice::Test | CostChoice::SlowLaunch => CostModel::TEST,
        CostChoice::SlowArithmetic => CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }),
    });
    if config.cost == CostChoice::SlowLaunch {
        ctx.set_launch_ns(1e9);
    }
    Some(ctx)
}

/// A failure recorded in `fuzz-findings.md` and as an `#[ignore]`d test in `regressions.rs`. A
/// random program that fails like this is counted, not reported, so that the runs go on to
/// find other failures; nothing in the generator avoids them. A failure is matched by a piece
/// of its message, or (when it is a wrong value) by `shape`, a predicate on the *minimized*
/// failing program.
struct Known {
    id: &'static str,
    message: Option<&'static str>,
    shape: Option<fn(&Program) -> bool>,
}

const KNOWN: &[Known] = &[

];

pub(super) fn note_known(id: &'static str) {
    let mut hits = KNOWN_HITS.lock().unwrap_or_else(|e| e.into_inner());
    match hits.iter_mut().find(|(known, _)| *known == id) {
        Some((_, n)) => *n += 1,
        None => hits.push((id, 1)),
    }
}

/// Which known failures a run lets pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Filter {
    /// None: every failure is reported (the regression tests).
    Off,
    /// Those matched by their message.
    Messages,
    /// Those matched by message or by the shape of the minimized program.
    Shapes,
}

fn execute(machine: &mut Machine, program: &Program, created: &[usize]) -> Result<(), Fail> {
    program
        .stmts
        .iter()
        .enumerate()
        .try_for_each(|(k, stmt)| machine.step(stmt, &format!("statement {k}"), Some(created[k])))
        .and_then(|()| machine.check_all("at the end"))
}

/// Runs `program` on `ctx` and the oracle; `Err` describes the first difference.
pub(super) fn run_on(ctx: Context, program: &Program, filter: Filter) -> Result<(), String> {
    let mut machine = Machine::new(ctx, program.math, program.config.file_leaves);
    let created = created_counts(program);
    let outcome = execute(&mut machine, program, &created);
    match outcome {
        Ok(()) => Ok(()),
        Err(Fail::Limit(what)) => {
            if std::env::var_os("LUMA_FUZZ_VERBOSE").is_some() {
                eprintln!("fuzz: program ended early: {what}");
            }
            ENDED_EARLY.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Err(Fail::Mismatch(what)) => {
            if filter != Filter::Off
                && let Some(known) = KNOWN.iter().find(|k| k.message.is_some_and(|m| what.contains(m)))
            {
                note_known(known.id);
                return Ok(());
            }
            // Minimizing only removes statements: a shape the program does not have, the minimum lacks.
            if filter == Filter::Shapes && KNOWN.iter().any(|k| k.shape.is_some_and(|shape| shape(program))) {
                let minimal = minimize(program.clone(), true);
                if let Some(known) = KNOWN.iter().find(|k| k.shape.is_some_and(|shape| shape(&minimal))) {
                    note_known(known.id);
                    return Ok(());
                }
            }
            Err(what)
        }
    }
}

/// Runs `program` under its own configuration on a fresh context with the given filter.
pub(super) fn run_filtered(program: &Program, filter: Filter) -> Result<(), String> {
    match engine(&program.config) {
        Some(ctx) => run_on(ctx, program, filter),
        None => Ok(()),
    }
}

/// Runs `program` reporting every failure (the regression tests).
pub(crate) fn run(program: &Program) -> Result<(), String> {
    run_filtered(program, Filter::Off)
}

/// [`run`] for the random runs: known failures are counted instead.
pub(super) fn run_random(program: &Program) -> Result<(), String> {
    run_filtered(program, Filter::Shapes)
}

/// `LUMA_FUZZ_CASES`, by default 256 (24 in debug builds, which are slow).
pub(super) fn cases() -> u32 {
    let default = if cfg!(debug_assertions) { 24 } else { 256 };
    std::env::var("LUMA_FUZZ_CASES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(super) fn config(file: &'static str) -> ProptestConfig {
    let seed = std::env::var("LUMA_FUZZ_SEED").ok().and_then(|v| v.trim().parse::<u64>().ok());
    ProptestConfig {
        cases: cases(),
        max_shrink_iters: 2000,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(file))),
        rng_seed: seed.map_or(RngSeed::Random, RngSeed::Fixed),
        ..ProptestConfig::default()
    }
}

/// The part of a failure message that identifies the failure: without the statement number
/// and the numbers in it.
fn failure_class(message: &str) -> String {
    message.split_once(": ").map_or(message, |(_, rest)| rest).chars().filter(|c| !c.is_ascii_digit()).collect()
}

/// The smallest program that fails in the same way, found by dropping statements and
/// resetting configuration switches while the failure stays. `quick` stops after one pass over
/// the statements (for the filter of known failures, which minimizes many programs).
pub(super) fn minimize(program: Program, quick: bool) -> Program {
    let Err(first) = run_filtered(&program, Filter::Messages) else { return program };
    let class = failure_class(&first);
    // A candidate that no longer makes sense may panic: it does not fail "in the same way".
    let fails = |candidate: &Program| {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_filtered(candidate, Filter::Messages)));
        std::panic::set_hook(hook);
        matches!(outcome, Ok(Err(m)) if failure_class(&m) == class)
    };
    let mut best = program;
    loop {
        let mut changed = false;
        for k in (0..best.stmts.len()).rev() {
            if let Some(candidate) = best.without(k, &created_counts(&best))
                && fails(&candidate)
            {
                best = candidate;
                changed = true;
            }
        }
        if quick {
            return best;
        }
        let default = Config::default_engine();
        let resets: [fn(&mut Config, &Config); 15] = [
            |c, d| c.max_nodes = d.max_nodes,
            |c, d| c.max_inlined = d.max_inlined,
            |c, d| c.max_live = d.max_live,
            |c, d| c.max_inputs = d.max_inputs,
            |c, d| c.assume_busy = d.assume_busy,
            |c, d| c.speculate = d.speculate,
            |c, d| c.simplify = d.simplify,
            |c, d| c.fast_math = d.fast_math,
            |c, d| c.df_split = d.df_split,
            |c, d| c.chunk_bytes = d.chunk_bytes,
            |c, d| c.memory_budget = d.memory_budget,
            |c, d| c.slab_bytes = d.slab_bytes,
            |c, d| c.split = d.split,
            |c, d| c.file_leaves = d.file_leaves,
            |c, d| c.cost = d.cost,
        ];
        for reset in resets {
            let mut candidate = best.clone();
            reset(&mut candidate.config, &default);
            if candidate != best && fails(&candidate) {
                best = candidate;
                changed = true;
            }
        }
        if !changed {
            return best;
        }
    }
}

/// Runs `body` on `cases()` random values of `strategy`, then reports how many programs ended
/// early and how many failures were known ones. Panics with the shrunk failure, described by
/// `describe`.
pub(super) fn drive<S: Strategy>(
    file: &'static str,
    strategy: S,
    describe: impl Fn(S::Value) -> String,
    body: impl Fn(S::Value) -> Result<(), String>,
) {
    let mut runner = TestRunner::new(config(file));
    let result = runner.run(&strategy, |value| {
        body(value).map_err(TestCaseError::fail)?;
        // What the thread's next context would let go of first; nothing else may be keeping one.
        // A sweep of another thread may hold a store of this one's for a moment, so a context that is not gone yet is given a little time.
        let mut alive = 1;
        for _ in 0..50 {
            crate::context::release_finished();
            alive = contexts_alive();
            if alive == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        match alive {
            0 => Ok(()),
            n => Err(TestCaseError::fail(format!("{n} context(s) of the case are still alive after it"))),
        }
    });
    eprintln!(
        "fuzz: {} cases, {} programs ended early and {} statements were skipped on documented limits, known failures: {:?}",
        cases(),
        ENDED_EARLY.swap(0, Ordering::Relaxed),
        SKIPPED.swap(0, Ordering::Relaxed),
        std::mem::take(&mut *KNOWN_HITS.lock().unwrap_or_else(|e| e.into_inner()))
    );
    match result {
        Ok(()) => {}
        Err(TestError::Fail(reason, value)) => panic!("{reason}\n\nminimized input:\n{}", describe(value)),
        Err(other) => panic!("{other}"),
    }
}

// -- Injected I/O failures --

/// `program` over file arrays on a split context whose `n`-th read (or write) fails: luma either gives the oracle's values or an error at the
/// statement that needed the failed transfer (a deferred step fails where its outputs are read), and the context keeps working afterwards.
pub(super) fn run_with_failure(program: &Program, plan: FailPlan) -> Result<(), String> {
    let mut config = program.config.clone();
    config.split = true;
    config.file_leaves = true;
    let Some(ctx) = engine(&config) else { return Ok(()) };
    let mut machine = Machine::new(ctx.clone(), program.math, true);
    machine.cx.io = Some(Arc::new(FailingIo::new(PoolIo::new(2), plan)));
    let created = created_counts(program);
    let outcome = execute(&mut machine, program, &created);
    drop(machine);
    // A schedule still open commits at the next trigger, whoever pulls it (its failure is reported there): settle it first, also when the run
    // failed (one left open would commit when the thread ends, where the CPU backend's thread-local state is gone). The failed schedule
    // left nothing behind: a fresh array then computes on the same context.
    let _ = ctx.sync();
    match outcome {
        Ok(()) | Err(Fail::Limit(_)) => {}
        Err(Fail::Mismatch(what)) => return Err(what),
    }
    let n = 3 * 256 + 5;
    let x = Array::<f32>::from_slice_on(&ctx, &vec![1.0; n], n).map_err(|e| format!("after the failure: {e}"))?;
    let y = (&x * 2.0 + 1.0).to_vec().map_err(|e| format!("after the failure: {e}"))?;
    if y != vec![3.0f32; n] {
        return Err("after the failure: a fresh array computes wrong values".into());
    }
    Ok(())
}
