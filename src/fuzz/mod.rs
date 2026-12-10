//! A differential fuzzer: random array programs run on luma, under random engine
//! configurations, and on an eager CPU oracle ([`oracle`]); the results are compared at every
//! `Fetch` statement and for every live variable at the end.
//!
//! * `LUMA_FUZZ_CASES`: number of programs per entry point (default 256).
//! * `LUMA_FUZZ_SEED`: fixed seed of the random number generator (default: random; proptest
//!   prints the seed of a failing run and persists failures in `tests/proptest-regressions/`).
//!
//! A failure prints the shrunk program as a Rust literal; paste it into `regressions.rs`. See
//! [`gen`] for the programs and the value domains, [`oracle`] for the reference semantics.
//!
//! Where luma documents no behaviour, the choices of the generator are:
//! * A slice, flip or transpose (and a reshape of one) is read-only, so `assign`, `+=`, `write`
//!   and `put` only target arrays that are not such views (the invalid statements aim at views
//!   on purpose); `assign` writes a region of the array itself, through `slice_mut`,
//!   `flip_mut` and `transpose_mut`.
//! * Nothing writes an array that a loop body did not create (iterate steps are traced once
//!   and must compute from their arguments), and no traced step uploads data or reads back.
//! * An operation that fails on luma with `Chunked` or `Unsupported` (documented limits of
//!   arrays split over several buffers, of 8-byte element types; a step whose one slab exceeds the memory budget) ends the program early.

mod generator;
mod einsum;
mod oracle;
mod regressions;
mod regressions_schedule;
/// The same programs with the conservative path (`ContextOptions::safe`, what `LUMA_SAFE=1` asks for) on in every context they open.
#[path = "regressions.rs"]
#[allow(clippy::duplicate_mod)]
mod regressions_safe;

use std::sync::Arc;

use luma_io::{FailPlan, Fault, TileIo};
use std::sync::atomic::AtomicUsize;

use proptest::prelude::*;

use crate::ops::{Operand, Rhs};
use crate::{
    Array, Context, Df32, LumaError, ScalarType, Shape,
};
use generator::{Program, Stmt};
use oracle::{Dims, ErrKind, Ty, UnOp};

/// Programs that ended early because luma reported a documented limit.
static ENDED_EARLY: AtomicUsize = AtomicUsize::new(0);

/// Statements skipped because luma refused them for a documented limit.
static SKIPPED: AtomicUsize = AtomicUsize::new(0);

// -- Element types --

/// An element type of the fuzzer, with its conversions.
trait Num: ScalarType {
    const TY: Ty;
    fn from_f32(v: f32) -> Self;
    fn to_f64(self) -> f64;
    fn get(a: &Arr) -> Option<&Array<Self>>;
    fn wrap(a: Array<Self>) -> Arr;
}

impl Num for f32 {
    const TY: Ty = Ty::F32;
    fn from_f32(v: f32) -> f32 {
        v
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn get(a: &Arr) -> Option<&Array<f32>> {
        if let Arr::F(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<f32>) -> Arr {
        Arr::F(a)
    }
}

impl Num for u32 {
    const TY: Ty = Ty::U32;
    fn from_f32(v: f32) -> u32 {
        v as u32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn get(a: &Arr) -> Option<&Array<u32>> {
        if let Arr::U(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<u32>) -> Arr {
        Arr::U(a)
    }
}

impl Num for i32 {
    const TY: Ty = Ty::I32;
    fn from_f32(v: f32) -> i32 {
        v as i32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn get(a: &Arr) -> Option<&Array<i32>> {
        if let Arr::I(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<i32>) -> Arr {
        Arr::I(a)
    }
}

impl Num for bool {
    const TY: Ty = Ty::Bool;
    fn from_f32(v: f32) -> bool {
        v != 0.0
    }
    fn to_f64(self) -> f64 {
        f64::from(u8::from(self))
    }
    fn get(a: &Arr) -> Option<&Array<bool>> {
        if let Arr::B(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<bool>) -> Arr {
        Arr::B(a)
    }
}

impl Num for Df32 {
    const TY: Ty = Ty::Df32;
    fn from_f32(v: f32) -> Df32 {
        Df32::from(v)
    }
    fn to_f64(self) -> f64 {
        Df32::to_f64(self)
    }
    fn get(a: &Arr) -> Option<&Array<Df32>> {
        if let Arr::D(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<Df32>) -> Arr {
        Arr::D(a)
    }
}

/// An array of any of the types.
#[derive(Clone)]
enum Arr {
    F(Array<f32>),
    U(Array<u32>),
    I(Array<i32>),
    B(Array<bool>),
    D(Array<Df32>),
}

/// `$body` with `$a` bound to the array inside an [`Arr`].
macro_rules! with_arr {
    ($arr:expr, $a:ident => $body:expr) => {
        match $arr {
            Arr::F($a) => $body,
            Arr::U($a) => $body,
            Arr::I($a) => $body,
            Arr::B($a) => $body,
            Arr::D($a) => $body,
        }
    };
}

/// `$body` with the type alias `$t` standing for the element type `$ty` names.
macro_rules! by_ty {
    ($ty:expr, $t:ident => $body:expr) => {
        match $ty {
            Ty::F32 => {
                type $t = f32;
                $body
            }
            Ty::U32 => {
                type $t = u32;
                $body
            }
            Ty::I32 => {
                type $t = i32;
                $body
            }
            Ty::Bool => {
                type $t = bool;
                $body
            }
            Ty::Df32 => {
                type $t = Df32;
                $body
            }
        }
    };
}

/// [`by_ty`] for the numeric types: `bool` has no sums, scans or `sum_where` (the generator never
/// asks for them).
macro_rules! by_numeric_ty {
    ($ty:expr, $t:ident => $body:expr) => {
        match $ty {
            Ty::F32 => {
                type $t = f32;
                $body
            }
            Ty::U32 => {
                type $t = u32;
                $body
            }
            Ty::I32 => {
                type $t = i32;
                $body
            }
            Ty::Df32 => {
                type $t = Df32;
                $body
            }
            Ty::Bool => unreachable!("not generated for bool"),
        }
    };
}

mod luma_side;
mod machine;
mod oracle_side;
mod programs;
mod traced;

use self::oracle_side::{created_counts, HostEnv};
pub(crate) use self::programs::{contexts_alive, run};
use self::programs::{
    drive,
    engine,
    Filter,
    minimize,
    note_known,
    run_filtered,
    run_on,
    run_random,
    run_with_failure,
};
use self::traced::{fails_alone, run_concurrently, run_traced};

impl Arr {
    fn ty(&self) -> Ty {
        with_arr!(self, a => {
            let _ = a;
            match self {
                Arr::F(_) => Ty::F32,
                Arr::U(_) => Ty::U32,
                Arr::I(_) => Ty::I32,
                Arr::B(_) => Ty::Bool,
                Arr::D(_) => Ty::Df32,
            }
        })
    }

    fn dims(&self) -> Dims {
        with_arr!(self, a => a.shape().dims())
    }

    fn check(&self) -> Result<(), LumaError> {
        with_arr!(self, a => a.check())
    }

    fn read(&self) -> Result<Vec<f64>, LumaError> {
        with_arr!(self, a => Ok(a.to_vec()?.into_iter().map(Num::to_f64).collect()))
    }
}

/// An operand as the array operations take it.
#[derive(Clone, Copy)]
enum R<'a, T: ScalarType> {
    A(&'a Array<T>),
    V(T),
}

impl<T: ScalarType> crate::ops::operand_sealed::Sealed for R<'_, T> {}

impl<T: ScalarType> Operand<T> for R<'_, T> {
    fn rhs(&self) -> Rhs<'_, T> {
        match self {
            R::A(a) => Rhs::Array(a),
            R::V(v) => Rhs::Scalar(*v),
        }
    }
}

fn kind_of(error: &LumaError) -> ErrKind {
    match error.root() {
        LumaError::ShapeMismatch { .. } => ErrKind::ShapeMismatch,
        LumaError::InvalidShape(_) => ErrKind::InvalidShape,
        LumaError::LengthMismatch { .. } => ErrKind::LengthMismatch,
        LumaError::Chunked(_) => ErrKind::Chunked,
        LumaError::Unsupported(_) => ErrKind::Unsupported,
        // A single step (or stage) whose one slab of every array it binds exceeds the memory budget cannot be cut further (shrinking
        // the slab is not implemented): a documented limit of arrays split over several buffers.
        LumaError::Gpu(message) if message.starts_with("out of memory: the st") && message.contains("and the memory budget is") => ErrKind::Chunked,
        _ => ErrKind::Other,
    }
}

// -- The luma side --

type Env = Vec<Option<Arr>>;

/// What statements run with: the context, and the value domain of the program (it selects the
/// values of inputs).
struct Cx {
    ctx: Context,
    math: bool,
    /// Inputs are file arrays (see `Config::file_leaves`).
    files: bool,
    /// The I/O engine of the file arrays (the injected-failure runs): a failure of luma is then expected, and ends the program.
    io: Option<Arc<dyn TileIo>>,
}

// -- Comparison --

/// The first element where luma and the oracle disagree.
fn first_difference(math: bool, ty: Ty, luma: &[f64], oracle: &[f64]) -> Option<(usize, f64, f64)> {
    luma.iter().zip(oracle).enumerate().find_map(|(k, (&l, &h))| {
        let same = if l.is_nan() || h.is_nan() {
            l.is_nan() && h.is_nan()
        } else if l == h {
            true
        } else if (math && matches!(ty, Ty::F32 | Ty::Df32)) || ty == Ty::Df32 {
            let (rel, abs) = if math { (2e-3, 1e-4) } else { (1e-12, 1e-12) };
            (l - h).abs() <= abs + rel * h.abs()
        } else {
            false
        };
        (!same).then_some((k, l, h))
    })
}

enum Fail {
    Mismatch(String),
    /// Luma reported a documented limit: the program ends here.
    Limit(String),
}

fn limit_or_fail(error: &LumaError, what: &str) -> Fail {
    match kind_of(error) {
        ErrKind::Chunked | ErrKind::Unsupported => Fail::Limit(format!("{what}: {error}")),
        _ => Fail::Mismatch(format!("{what}: luma failed: {error}")),
    }
}

/// `data` as a writable file array (programs write to their inputs): written to a temporary file, which is unlinked as soon as it is open.
fn file_leaf<T: crate::GpuType>(ctx: &Context, data: &[T], shape: Shape, io: Option<Arc<dyn TileIo>>) -> Result<Array<T>, LumaError> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!("luma-fuzz-{}-{}.f", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let repr = T::to_repr(data);
    std::fs::write(&path, bytemuck::cast_slice::<_, u8>(&repr)).map_err(|e| LumaError::Gpu(format!("fuzz file: {e}")))?;
    let mut options = crate::FileOptions::raw().shape(shape).writable();
    if let Some(io) = io {
        options = options.engine(io);
    }
    let array = Array::<T>::open_on(ctx, &path, options);
    let _ = std::fs::remove_file(&path);
    array
}

// -- The machine --

struct Machine {
    cx: Cx,
    luma: Env,
    host: HostEnv,
}

// -- Programs --

thread_local! {
    /// Whether the contexts this thread opens for programs use the conservative path (a test hook: not the process-wide environment).
    static SAFE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The contexts this thread opened for programs that may still be alive (weak, so that they do not keep any).
    static OPENED: std::cell::RefCell<Vec<crate::context::WeakContext>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Programs that failed in a way listed in [`KNOWN`], by finding.
static KNOWN_HITS: std::sync::Mutex<Vec<(&'static str, usize)>> = std::sync::Mutex::new(Vec::new());

/// Random programs under random configurations, one at a time.
#[test]
fn programs() {
    let describe = |program: Program| {
        let minimal = minimize(program, false);
        format!("{}\n{}", run_filtered(&minimal, Filter::Messages).err().unwrap_or_default(), minimal.rust())
    };
    drive("tests/proptest-regressions/fuzz_programs.txt", generator::programs(), describe, |program| run_random(&program));
}

#[test]
fn split_io_failures() {
    let plans = (0u64..40, any::<bool>(), any::<bool>()).prop_map(|(n, write, short)| {
        let fault = if short { Fault::Short { keep: 8 } } else { Fault::Fail(std::io::ErrorKind::Other) };
        if write { FailPlan { read: None, write: Some((n / 4, fault)) } } else { FailPlan { read: Some((n, fault)), write: None } }
    });
    let describe = |(program, plan): (Program, FailPlan)| format!("{}\n{plan:?}\n{}", run_with_failure(&program, plan).err().unwrap_or_default(), program.rust());
    drive("tests/proptest-regressions/fuzz_split_io.txt", (generator::programs(), plans), describe, |(program, plan)| run_with_failure(&program, plan));
}

/// What the traced function leaves behind when it runs: the variables it returns and, if a
/// statement did not do what it did on the oracle, why the rest did not run.
#[derive(Default)]
struct Ran {
    live: Vec<usize>,
    stopped: Option<Fail>,
}

/// Random programs wrapped in `luma::trace`, called twice on different data, against the oracle.
#[test]
fn traced_programs() {
    let describe = |program: Program| format!("{}\n{}", run_traced(&program).err().unwrap_or_default(), program.rust());
    drive("tests/proptest-regressions/fuzz_traced.txt", generator::programs(), describe, |program| run_traced(&program));
}

/// Four programs at once on four threads sharing the default context, each against its own
/// oracle; the engine runs with its defaults. Only what the concurrency changes fails here: a
/// program that fails in the concurrent run is run again by itself on the same context, and if
/// it fails then too it is a failure of `programs` (counted, not reported).
#[test]
fn threads() {
    let set = (generator::programs(), generator::programs(), generator::programs(), generator::programs());
    drive("tests/proptest-regressions/fuzz_threads.txt", set, |set| format!("{set:?}"), |set| {
        let ctx = crate::default_context().map_err(|e| e.to_string())?;
        let programs = [set.0, set.1, set.2, set.3];
        for (k, failure) in run_concurrently(&ctx, &programs) {
            if fails_alone(&ctx, &programs[k]) {
                note_known("fails alone too (reported by fuzz::programs)");
            } else {
                return Err(format!("only when run concurrently: {failure}"));
            }
        }
        Ok(())
    });
}

/// The generator produces every kind of statement, loops of every kind, both domains and
/// invalid statements; and the programs mostly run to the end.
#[test]
fn generator_covers_the_statements() {
    use proptest::strategy::{Strategy, ValueTree};
    use std::collections::BTreeMap;

    fn walk(stmts: &[Stmt], out: &mut BTreeMap<String, usize>) {
        for stmt in stmts {
            let name = format!("{stmt:?}");
            let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_owned();
            *out.entry(name).or_default() += 1;
            if let Stmt::Loop { kind, body, .. } = stmt {
                *out.entry(format!("Loop/{kind:?}")).or_default() += 1;
                walk(body, out);
            }
            match stmt {
                Stmt::Binary { op, .. } | Stmt::Compound { op, .. } if op.bitwise() => *out.entry("Bitwise".to_owned()).or_default() += 1,
                Stmt::Unary { op: UnOp::Not, .. } => *out.entry("Not".to_owned()).or_default() += 1,
                Stmt::Unary { op: UnOp::Trunc | UnOp::Round, .. } => *out.entry("Rounding".to_owned()).or_default() += 1,
                Stmt::Unary { op: UnOp::Log1p | UnOp::Expm1, .. } => *out.entry("Log1p".to_owned()).or_default() += 1,
                _ => {}
            }
            if let Stmt::View { view, .. } = stmt {
                let name = format!("{view:?}");
                let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_owned();
                *out.entry(format!("View/{name}")).or_default() += 1;
            }
        }
    }

    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let strategy = generator::programs();
    let mut counts = BTreeMap::new();
    let (mut stmts, mut math, mut total) = (0, 0, 0);
    for _ in 0..400 {
        let program = strategy.new_tree(&mut runner).unwrap().current();
        walk(&program.stmts, &mut counts);
        stmts += program.stmts.len();
        math += usize::from(program.math);
        total += 1;
    }
    eprintln!("{total} programs, {stmts} statements, {math} math programs\n{counts:#?}");
    for kind in [
        "Input", "Full", "Range", "Linspace", "Unary", "Binary", "Compare", "Select", "View", "Reduce", "SumWhere", "Scan", "AxisReduce",
        "Assign", "Put", "Compound", "Write", "Cache", "EvalVars", "Alias", "Release", "Fetch", "Loop/PerStepEval", "Loop/IterateAll",
        "Loop/IterateUntilAll", "View/Slice", "View/Pad", "View/Flip", "View/Transpose", "View/Permute", "View/ShiftCirc", "View/ShiftFill",
        "View/ShiftClamp", "View/ShiftMirror", "View/Take", "View/Concat", "View/Stack", "Reshape", "Classify", "Bitwise", "Not", "Rounding", "Log1p",
    ] {
        assert!(counts.get(kind).copied().unwrap_or(0) >= 5, "{kind} is rare: {counts:?}");
    }
    assert!(stmts / total >= 15, "programs are short: {} statements on average", stmts / total);
}
