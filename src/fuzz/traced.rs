//! Running programs through `trace`: the traced form, its comparison with the oracle and the concurrent driver.

use std::sync::atomic::Ordering;

use crate::{
    Context,
    Df32,
    LumaError,
};

use super::{
    Arr,
    Cx,
    ENDED_EARLY,
    Env,
    Fail,
    first_difference,
    generator,
    kind_of,
    limit_or_fail,
    Num,
    oracle,
    Ran,
};
use super::generator::{Config, Program, Stmt};
use super::luma_side::luma_stmt;
use super::oracle::{
    ErrKind,
    Ty,
};
use super::oracle_side::{created_counts, host_stmt, HostEnv};
use super::programs::{engine, Filter, run_on};

// -- Traced programs --

/// The element type of the array a top-level statement makes out of nothing (its data is made
/// outside the traced function and passed in), if it is such a statement.
fn leaf_ty(stmt: &Stmt) -> Option<Ty> {
    match stmt {
        Stmt::Input { ty, .. } | Stmt::Full { ty, .. } | Stmt::Range { ty, .. } => Some(*ty),
        Stmt::Linspace { .. } => Some(Ty::F32),
        _ => None,
    }
}

/// `program` with other data: every input has another seed (the structure is the same). The builder bounded every value by the
/// data of the program (`Info`: the range of an integer or mask input, which `not`, `neg` and the casts carry on, and which `cos` and
/// the like are built on only below a bound), so an integer or mask input takes the first other seed whose values stay within the
/// range of the first (a seed that draws the edge value `i32::MIN` would send `cos(not(x))` far past the bound it was built on); the
/// same seed if none of a few does.
fn with_other_data(program: &Program) -> Program {
    let mut other = program.clone();
    for stmt in &mut other.stmts {
        if let Stmt::Input { dims, ty, seed } = stmt {
            let range = |seed: u64| {
                let vals = generator::values(seed, *ty, oracle::len_of(*dims), program.math);
                (vals.iter().copied().fold(f32::INFINITY, f32::min), vals.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            };
            let next = |seed: u64| seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let first = range(*seed);
            let mut candidate = next(*seed);
            if matches!(ty, Ty::U32 | Ty::I32 | Ty::Bool) {
                let fits = |c: u64| {
                    let (lo, hi) = range(c);
                    lo >= first.0 && hi <= first.1
                };
                for _ in 0..64 {
                    if fits(candidate) {
                        break;
                    }
                    candidate = next(candidate);
                }
                if !fits(candidate) {
                    candidate = *seed;
                }
            }
            *seed = candidate;
        }
    }
    other
}

fn any_arrays(arrs: &[Arr]) -> Vec<&dyn crate::AnyArray> {
    arrs.iter().map(|arr| -> &dyn crate::AnyArray { with_arr!(arr, a => a) }).collect()
}

/// Argument `j` of the traced function as the array a leaf statement made, copied: the function
/// may write what it made, which it may not do to an argument.
fn traced_arg(inp: &crate::trace::Inputs<'_>, j: usize, ty: Ty) -> Arr {
    by_ty!(ty, T => T::wrap(inp.get::<T>(j).copy()))
}

fn push_output(outputs: crate::trace::Outputs, arr: &Arr) -> crate::trace::Outputs {
    with_arr!(arr, a => outputs.push(a.clone()))
}

fn arr_of(item: crate::Dyn) -> Result<Arr, LumaError> {
    use crate::ElemKind;
    Ok(match item.elem() {
        ElemKind::F32 => Arr::F(item.take()?),
        ElemKind::U32 => Arr::U(item.take()?),
        ElemKind::I32 => Arr::I(item.take()?),
        ElemKind::Bool => Arr::B(item.take()?),
        ElemKind::Df32 => Arr::D(item.take()?),
        other => panic!("the fuzzer has no arrays of {other}"),
    })
}

/// The oracle's run of every statement: the variables and what each statement gave.
fn host_run(program: &Program) -> (HostEnv, Vec<Result<(), ErrKind>>) {
    let mut env: HostEnv = Vec::new();
    let outcomes = program.stmts.iter().map(|stmt| host_stmt(&mut env, stmt, program.math)).collect();
    (env, outcomes)
}

/// Compares what a statement gave on the oracle with what it gave on luma.
fn agree(host: &Result<(), ErrKind>, luma: &Result<(), LumaError>, at: &str) -> Result<(), Fail> {
    if let Err(e) = luma
        && matches!(kind_of(e), ErrKind::Chunked | ErrKind::Unsupported)
    {
        return Err(Fail::Limit(format!("{at}: {e}")));
    }
    match (host, luma) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(h), Err(l)) if kind_of(l) == *h => Ok(()),
        (Err(h), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed with {l}, the oracle with {h:?}"))),
        (Err(h), Ok(())) => Err(Fail::Mismatch(format!("{at}: luma succeeded where the oracle fails with {h:?}"))),
        (Ok(()), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed where the oracle succeeds: {l}"))),
    }
}

/// Compares the outputs of one call (`live[k]` is the variable output `k` holds) with the oracle's variables.
fn check_outputs(math: bool, live: &[usize], results: crate::trace::Results, host: &HostEnv, call: &str) -> Result<(), Fail> {
    let items = results.into_vec();
    if items.len() != live.len() {
        return Err(Fail::Mismatch(format!("{call}: {} outputs for {} live variables", items.len(), live.len())));
    }
    for (&i, item) in live.iter().zip(items) {
        let arr = arr_of(item).map_err(|e| Fail::Mismatch(format!("{call}: output of variable {i}: {e}")))?;
        let Some(h) = host.get(i).and_then(Option::as_ref) else {
            return Err(Fail::Mismatch(format!("{call}: variable {i} is live on luma only")));
        };
        let describe = format!("{call}: variable {i} ({:?} {:?})", h.ty, h.dims);
        if arr.dims() != h.dims || arr.ty() != h.ty {
            return Err(Fail::Mismatch(format!("{describe}: luma is {:?} {:?}", arr.ty(), arr.dims())));
        }
        let got = arr.read().map_err(|e| limit_or_fail(&e, &format!("{describe}: reading")))?;
        if let Some((k, l, o)) = first_difference(math, h.ty, &got, &h.data()) {
            return Err(Fail::Mismatch(format!("{describe}: element {k} is {l} on luma, {o} on the oracle")));
        }
    }
    if let Some(i) = (0..host.len()).find(|i| host[*i].is_some() && !live.contains(i)) {
        return Err(Fail::Mismatch(format!("{call}: variable {i} is live on the oracle only")));
    }
    Ok(())
}

/// Runs `program` as a traced function: its inputs (and constants) are the arguments, every
/// other statement runs inside the function, every live variable is an output. Called twice, on
/// the data of the program and on other data, and compared with the oracle both times.
fn traced_on(ctx: &Context, program: &Program) -> Result<(), Fail> {
    // Loops are out of scope for a traced function (`iterate_all` records too).
    if program.stmts.iter().any(|stmt| matches!(stmt, Stmt::Loop { .. })) {
        return Err(Fail::Limit("a program with a loop".into()));
    }
    let cx = Cx { ctx: ctx.clone(), math: program.math, files: false, io: None };
    let other = with_other_data(program);
    let (host_a, outcomes) = host_run(program);
    let (host_b, outcomes_b) = host_run(&other);
    if outcomes.iter().zip(&outcomes_b).any(|(a, b)| a != b) {
        return Err(Fail::Limit("the other data makes a statement fail differently".into()));
    }
    // The arguments: what the statements that make arrays out of nothing make, outside the function.
    let arguments = |p: &Program| -> Result<Vec<Arr>, Fail> {
        let mut made: Env = Vec::new();
        for (k, stmt) in p.stmts.iter().enumerate().filter(|(_, stmt)| leaf_ty(stmt).is_some()) {
            let before = made.len();
            let result = luma_stmt(&cx, &mut made, stmt);
            agree(&outcomes[k], &result, &format!("statement {k}"))?;
            debug_assert_eq!(made.len() - before, usize::from(result.is_ok()));
        }
        Ok(made.into_iter().flatten().collect())
    };
    let (args_a, args_b) = (arguments(program)?, arguments(&other)?);

    let ran: std::sync::Arc<std::sync::Mutex<Ran>> = Default::default();
    let record = std::sync::Arc::clone(&ran);
    let stmts = program.stmts.clone();
    let host_outcomes = outcomes.clone();
    let inside = Cx { ctx: ctx.clone(), math: program.math, files: false, io: None };
    let compiled = crate::trace::trace(move |inp| {
        let mut env: Env = Vec::new();
        let (mut next, mut stopped) = (0, None);
        for (k, stmt) in stmts.iter().enumerate() {
            match leaf_ty(stmt) {
                // Made outside; a leaf that fails makes nothing, as on the oracle.
                Some(ty) if host_outcomes[k].is_ok() => {
                    env.push(Some(traced_arg(inp, next, ty)));
                    next += 1;
                }
                Some(_) => {}
                None => {
                    let result = luma_stmt(&inside, &mut env, stmt);
                    if let Err(fail) = agree(&host_outcomes[k], &result, &format!("statement {k}")) {
                        stopped = Some(fail);
                        break;
                    }
                }
            }
        }
        let mut outputs = crate::trace::Outputs::new();
        let mut live = Vec::new();
        for (i, var) in env.iter().enumerate() {
            if let Some(arr) = var {
                outputs = push_output(outputs, arr);
                live.push(i);
            }
        }
        *record.lock().unwrap_or_else(|e| e.into_inner()) = Ran { live, stopped };
        outputs
    });

    let first = match compiled.call(&any_arrays(&args_a)) {
        Ok(results) => results,
        Err(failure) => {
            return match failure.trace_error() {
                // What a traced function may not do: the program ends here.
                Some(_) => Err(Fail::Limit(format!("not traceable: {failure}"))),
                None => Err(limit_or_fail(&failure.into_error(), "the first call")),
            };
        }
    };
    let Ran { live, stopped } = std::mem::take(&mut *ran.lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(fail) = stopped {
        return Err(fail);
    }
    check_outputs(program.math, &live, first, &host_a, "the first call")?;
    // Other data through the same variant: nothing is traced again.
    let second = compiled.call(&any_arrays(&args_b)).map_err(|e| limit_or_fail(&e.into_error(), "the second call"))?;
    check_outputs(program.math, &live, second, &host_b, "the second call")?;
    if compiled.stats().traces != 1 {
        return Err(Fail::Mismatch(format!("the callable traced {} times for one signature", compiled.stats().traces)));
    }
    Ok(())
}

/// `program` without its loops, where no later statement reads a variable a loop creates (the
/// loops that cannot go stay: `traced_on` ends those programs early).
fn without_loops(program: &Program) -> Program {
    let mut program = program.clone();
    for k in (0..program.stmts.len()).rev() {
        if matches!(program.stmts[k], Stmt::Loop { .. })
            && let Some(stripped) = program.without(k, &created_counts(&program))
        {
            program = stripped;
        }
    }
    program
}

/// [`traced_on`] on a context of `program`'s configuration (without the settings that split arrays
/// over several buffers or evict them: a callable takes arrays that fit one buffer, and a trace
/// under memory pressure aborts).
pub(super) fn run_traced(program: &Program) -> Result<(), String> {
    let mut config = program.config.clone();
    config.chunk_bytes = None;
    config.memory_budget = None;
    let Some(ctx) = engine(&config) else { return Ok(()) };
    match traced_on(&ctx, &without_loops(program)) {
        Ok(()) => Ok(()),
        Err(Fail::Limit(what)) => {
            if std::env::var_os("LUMA_FUZZ_VERBOSE").is_some() {
                eprintln!("fuzz: traced program ended early: {what}");
            }
            ENDED_EARLY.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Err(Fail::Mismatch(what)) => Err(what),
    }
}

/// Runs each of `programs` (under the default engine configuration) on its own thread, all on
/// `ctx`, and returns the failure of every one that failed (a panic is a failure).
pub(super) fn run_concurrently(ctx: &Context, programs: &[Program]) -> Vec<(usize, String)> {
    let outcomes: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = programs
            .iter()
            .map(|program| {
                let ctx = ctx.clone();
                scope.spawn(move || {
                    let mut program = program.clone();
                    program.config = Config::default_engine();
                    run_on(ctx, &program, Filter::Messages)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a thread panicked".into()))).collect()
    });
    outcomes.into_iter().enumerate().filter_map(|(k, outcome)| outcome.err().map(|failure| (k, failure))).collect()
}

/// Whether `program` fails when it runs by itself on `ctx` (a panic counts as failing).
pub(super) fn fails_alone(ctx: &Context, program: &Program) -> bool {
    let mut program = program.clone();
    program.config = Config::default_engine();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_on(ctx.clone(), &program, Filter::Off)));
    std::panic::set_hook(hook);
    !matches!(outcome, Ok(Ok(())))
}
