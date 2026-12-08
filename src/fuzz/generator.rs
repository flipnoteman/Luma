//! Random array programs for the fuzzer.
//!
//! A program is a list of statements over numbered variables plus an engine configuration. The
//! strategy draws a *tape* of random words and a deterministic builder turns it into a program
//! that is valid by construction: it tracks the type, shape and a bound on the values of every
//! variable, so no statement fails except the deliberately invalid ones (an error on both
//! sides is expected). Shrinking the tape shrinks the program.
//!
//! Two value domains: in the **exact** domain every value is a dyadic number with at most 22
//! significant bits (the builder tracks the bits), so every `f32` operation is exact on the
//! GPU too (no rounding, fused multiply-add changes nothing) and results compare bit for bit.
//! In the **math** domain inputs are arbitrary floats, `/ sqrt exp ...` are allowed, values stay
//! in `[-1e4, 1e4]` away from the poles, and results compare with a tolerance; comparisons,
//! `floor` and `select` masks need exact operands.
//!
//! The math domain also tracks a bound on how far the engine's values can be from the oracle's
//! (`Info::err`: rounding, the engine's less accurate functions, the order of additions in a
//! reduction) and does not build a value whose bound exceeds what its comparison tolerates. So
//! an ill-conditioned operation (`cos` of a large sum, a division by a small number, `atan2` at
//! the origin) is only generated where the operand's discrepancy cannot be amplified past the
//! tolerance: a failure in this domain is a real difference, not a conditioning artefact.

use luma::PadMode;
use proptest::prelude::*;

use super::oracle::{BinOp, Class, CmpOp, Dims, RedOp, ScanOp, Ty, UnOp};

mod bounds;
mod builder;
mod scope;
mod stmts;

/// An operand: a variable or a constant (a scalar of the statement's element type).
#[derive(Clone, Debug, PartialEq)]
pub enum Opd {
    Var(usize),
    Const(f32),
}

/// The views `View` statements create.
#[derive(Clone, Debug, PartialEq)]
pub enum ViewOp {
    Slice { axis: usize, lo: usize, hi: usize },
    Pad { widths: Vec<(usize, usize)>, mode: PadMode },
    Flip { axis: usize },
    Transpose,
    /// Axis `k` of the result is axis `perm[k]` of the source.
    Permute { perm: [u8; 4] },
    ShiftCirc { offs: Vec<isize> },
    ShiftFill { offs: Vec<isize>, value: f32 },
    ShiftClamp { offs: Vec<isize> },
    ShiftMirror { offs: Vec<isize> },
    Take { idx: usize },
    Concat { axis: usize, others: Vec<usize> },
    /// The array and `others` (of its shape) along a new axis at `axis`.
    Stack { axis: usize, others: Vec<usize> },
}

/// The regions a write goes through (`slice_mut`, `flip_mut`, `transpose_mut`, then the same
/// refinements of the region): they keep every element distinct.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::enum_variant_names)]
pub enum InjView {
    InjSlice { axis: usize, lo: usize, hi: usize },
    InjFlip { axis: usize },
    InjTranspose,
    InjPermute { perm: [u8; 4] },
}

/// How a loop runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKind {
    /// A host loop that evaluates every step.
    PerStepEval,
    /// `iterate_all`.
    IterateAll,
    /// `iterate_until_all` stopping when the first state's maximum exceeds `1e9`.
    IterateUntilAll,
}

/// A statement. Statements that create arrays append one variable each (a loop appends its
/// final states); a statement that fails on both sides creates none.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Input { dims: Dims, ty: Ty, seed: u64 },
    Full { dims: Dims, ty: Ty, value: f32 },
    Range { dims: Dims, axis: usize, ty: Ty },
    Linspace { start: f32, end: f32, n: usize },
    Unary { src: usize, op: UnOp },
    Binary { lhs: Opd, rhs: Opd, op: BinOp },
    Compare { lhs: usize, rhs: Opd, op: CmpOp },
    Select { mask: usize, a: Opd, b: Opd, ty: Ty },
    /// `mask op other` (`other op mask` unless `mask_left`) for `op` one of `Add`, `Sub` and `Mul`:
    /// the NumPy-style promotion of a `bool` array to the type `ty` of `other`.
    Promote { mask: usize, other: Opd, ty: Ty, op: BinOp, mask_left: bool },
    View { src: usize, view: ViewOp },
    Reduce { src: usize, op: RedOp },
    SumWhere { src: usize, mask: usize },
    /// `count` of a mask: the number of true elements, a one-element `u32` array.
    Count { src: usize },
    Scan { src: usize, axis: usize, op: ScanOp },
    AxisReduce { src: usize, axis: usize, op: RedOp },
    /// Writes `rhs` into the region of `target` that `path` selects (the array itself if empty);
    /// `target` is not a view, which is read-only.
    Assign { target: usize, path: Vec<InjView>, rhs: Opd },
    Put { target: usize, idx: Vec<u32>, vals: Opd },
    Compound { target: usize, op: BinOp, rhs: Opd },
    Write { target: usize, seed: u64 },
    Cache { src: usize },
    /// The same data with other dimensions.
    Reshape { src: usize, dims: Dims },
    /// `is_finite`, `is_nan` or `is_inf` of a float array.
    Classify { src: usize, class: Class },
    EvalVars { vars: Vec<usize> },
    Alias { src: usize },
    Release { var: usize },
    Fetch { var: usize },
    /// Runs `body` `steps` times on `states` (variables of one type); `next` are the body's
    /// variables (states and locals count from the first new variable) that become the next
    /// states. Appends the final states.
    Loop { kind: LoopKind, steps: usize, states: Vec<usize>, body: Vec<Stmt>, next: Vec<usize> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostChoice {
    Test,
    SlowLaunch,
    SlowArithmetic,
}

/// The engine configuration a program runs under.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub max_nodes: usize,
    pub max_inlined: Option<usize>,
    pub max_live: Option<usize>,
    pub max_inputs: Option<usize>,
    pub assume_busy: bool,
    pub speculate: bool,
    pub simplify: bool,
    /// Workgroup staging of views (`JitState::set_staging`).
    pub staging: bool,
    pub fast_math: bool,
    /// `Df32` products take Dekker's splitting even where `fma` is fused (`ContextOptions::df_fma`).
    pub df_split: bool,
    pub chunk_bytes: Option<u64>,
    pub memory_budget: Option<u64>,
    /// Bytes of a slab of the schedules of arrays split over several buffers (`ContextOptions::slab_bytes`; slabs below segments,
    /// ghosts and expansions run).
    pub slab_bytes: Option<u64>,
    /// The program streams: small segments with the budget below the data or not (slab-major execution of the streamed arrays).
    pub split: bool,
    /// The `f32`, `u32` and `i32` inputs are written to a temporary file and opened read-only as file arrays (with small segments and budget, see `engine`).
    pub file_leaves: bool,
    pub cost: CostChoice,
}

#[derive(Clone, PartialEq)]
pub struct Program {
    pub config: Config,
    /// Exact or math value domain (see the module docs); selects the comparison tolerance.
    pub math: bool,
    pub stmts: Vec<Stmt>,
}

impl Config {
    /// The configuration of the threaded runs: the engine's defaults.
    pub fn default_engine() -> Config {
        Config {
            max_nodes: 1024,
            max_inlined: None,
            max_live: None,
            max_inputs: None,
            assume_busy: false,
            speculate: true,
            simplify: true,
            staging: true,
            fast_math: false,
            df_split: false,
            chunk_bytes: None,
            memory_budget: None,
            slab_bytes: None,
            split: false,
            file_leaves: false,
            cost: CostChoice::Test,
        }
    }
}

const VEC_FIELDS: [&str; 10] = ["idx", "vars", "states", "body", "next", "path", "widths", "others", "offs", "stmts"];

impl Program {
    /// The program as a Rust literal for `regressions.rs` (one top-level statement per line).
    pub fn rust(&self) -> String {
        let vecs = |s: String| {
            let mut s = s;
            for name in &VEC_FIELDS {
                s = s.replace(&format!("{name}: ["), &format!("{name}: vec!["));
            }
            s
        };
        let stmts: Vec<String> = self.stmts.iter().map(|s| format!("        {},", vecs(format!("{s:?}")))).collect();
        format!(
            "Program {{\n    config: {:?},\n    math: {},\n    stmts: vec![\n{}\n    ],\n}}",
            self.config,
            self.math,
            stmts.join("\n")
        )
    }
}

/// The Rust literal, so that the failing program proptest prints can be pasted into a test.
impl std::fmt::Debug for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.rust())
    }
}

/// `n` values of `ty` from `seed`: integers below 21 for `u32`, small integers and `i32::MIN` for
/// `i32`, 0 or 1 for masks, otherwise values of the domain.
pub fn values(seed: u64, ty: Ty, n: usize, math: bool) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = (s >> 32) as u32;
            match ty {
                Ty::U32 => (r % 21) as f32,
                // Edge values among small ones.
                Ty::I32 => match r % 13 {
                    0 => -2_147_483_648.0,
                    1 => -1.0,
                    2 => 0.0,
                    _ => ((r >> 8) % 41) as f32 - 20.0,
                },
                Ty::Bool => (r & 1) as f32,
                _ if math => 0.5 + (r % 1500) as f32 / 1000.0,
                _ => ((r % 65) as f32 - 32.0) / 8.0,
            }
        })
        .collect()
}

// -- The tape --

struct Tape {
    words: Vec<u32>,
    pos: usize,
}

impl Tape {
    fn next(&mut self) -> u32 {
        let w = self.words.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        w
    }

    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n.max(1)
    }

    /// True with probability `num / den`.
    fn chance(&mut self, num: usize, den: usize) -> bool {
        self.below(den) < num
    }

    pub(super) fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }

    fn done(&self) -> bool {
        self.pos >= self.words.len()
    }
}

// -- Value bounds --

/// What is known about the values of an array: they are multiples of `2^lsb` within `lo..=hi`,
/// `exact` says that every `f32` operation on them is exact (few enough bits), and `err` bounds
/// how far the engine's value can be from the oracle's (math domain only, zero in the exact one).
///
/// The error bound exists because the comparison tolerance (`abs 1e-4 + rel 2e-3`) is only
/// sound for the value itself: an ill-conditioned consumer (`cos` of a sum near a zero of cos,
/// a division by a small number, `atan2` near the origin) amplifies a discrepancy the earlier
/// operations are allowed to have. The discrepancy comes from the engine's functions being less
/// accurate than the oracle's (WGSL allows many ulps for `atan2`, `sin`, `exp`, ...; llvmpipe's
/// `atan2` is off by about 5e-6 at 0.78), from reductions adding in another order than the
/// oracle, and from `f32` rounding. A value whose bound exceeds what its own comparison would
/// accept is not generated (see `finish`), so no consumer ever sees an operand it cannot
/// tolerate.
#[derive(Clone, Copy, Debug)]
struct Info {
    lsb: i32,
    lo: f64,
    hi: f64,
    exact: bool,
    err: f64,
}

// -- Scope --

#[derive(Clone, Debug)]
struct Var {
    ty: Ty,
    dims: Dims,
    cell: usize,
    /// Set for slices, flips and transposes, and aliases and reshapes of them: read-only views,
    /// which every write rejects.
    read_only: bool,
}

#[derive(Clone, Debug, Default)]
struct Scope {
    vars: Vec<Option<Var>>,
    cells: Vec<Info>,
    /// Cells below this index belong to an enclosing scope of a loop body: read only there.
    local_from: usize,
}

enum CellRef {
    Fresh(Info),
    Shared(usize),
}

struct New {
    ty: Ty,
    dims: Dims,
    cell: CellRef,
    read_only: bool,
}

#[derive(Default)]
struct Effect {
    new: Vec<New>,
    set: Vec<(usize, Info)>,
    kill: Vec<usize>,
}

// -- The builder --

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx {
    Top,
    /// The body of a per-step loop (readbacks and evaluations are fine).
    HostLoop,
    /// A traced body (`iterate_all`, `iterate_until_all`): runs once, so no readbacks.
    Traced,
}

struct Builder {
    tape: Tape,
    scope: Scope,
    math: bool,
}

// -- Minimizing --

impl Opd {
    fn remap(&self, f: &dyn Fn(usize) -> Option<usize>) -> Option<Opd> {
        Some(match self {
            Opd::Var(i) => Opd::Var(f(*i)?),
            Opd::Const(c) => Opd::Const(*c),
        })
    }
}

impl Stmt {
    /// Every variable number the statement mentions (a loop's body included).
    pub fn mentions(&self) -> Vec<usize> {
        let seen = std::cell::RefCell::new(Vec::new());
        let _ = self.remap(&|i| {
            seen.borrow_mut().push(i);
            Some(i)
        });
        seen.into_inner()
    }

    /// Whether the statement only creates variables: it writes no array and reads nothing back.
    pub fn creates_only(&self) -> bool {
        !matches!(
            self,
            Stmt::Assign { .. }
                | Stmt::Put { .. }
                | Stmt::Compound { .. }
                | Stmt::Write { .. }
                | Stmt::EvalVars { .. }
                | Stmt::Release { .. }
                | Stmt::Fetch { .. }
                | Stmt::Loop { .. }
        )
    }

    /// The statement with every variable number `i` replaced by `f(i)`; `None` if `f` has none.
    fn remap(&self, f: &dyn Fn(usize) -> Option<usize>) -> Option<Stmt> {
        let all = |v: &[usize]| v.iter().map(|&i| f(i)).collect::<Option<Vec<_>>>();
        Some(match self {
            Stmt::Input { .. } | Stmt::Full { .. } | Stmt::Range { .. } | Stmt::Linspace { .. } => self.clone(),
            Stmt::Unary { src, op } => Stmt::Unary { src: f(*src)?, op: *op },
            Stmt::Binary { lhs, rhs, op } => Stmt::Binary { lhs: lhs.remap(f)?, rhs: rhs.remap(f)?, op: *op },
            Stmt::Compare { lhs, rhs, op } => Stmt::Compare { lhs: f(*lhs)?, rhs: rhs.remap(f)?, op: *op },
            Stmt::Select { mask, a, b, ty } => Stmt::Select { mask: f(*mask)?, a: a.remap(f)?, b: b.remap(f)?, ty: *ty },
            Stmt::Promote { mask, other, ty, op, mask_left } => Stmt::Promote { mask: f(*mask)?, other: other.remap(f)?, ty: *ty, op: *op, mask_left: *mask_left },
            Stmt::View { src, view } => {
                let view = match view {
                    ViewOp::Take { idx } => ViewOp::Take { idx: f(*idx)? },
                    ViewOp::Concat { axis, others } => ViewOp::Concat { axis: *axis, others: all(others)? },
                    ViewOp::Stack { axis, others } => ViewOp::Stack { axis: *axis, others: all(others)? },
                    other => other.clone(),
                };
                Stmt::View { src: f(*src)?, view }
            }
            Stmt::Reduce { src, op } => Stmt::Reduce { src: f(*src)?, op: *op },
            Stmt::SumWhere { src, mask } => Stmt::SumWhere { src: f(*src)?, mask: f(*mask)? },
            Stmt::Count { src } => Stmt::Count { src: f(*src)? },
            Stmt::Scan { src, axis, op } => Stmt::Scan { src: f(*src)?, axis: *axis, op: *op },
            Stmt::AxisReduce { src, axis, op } => Stmt::AxisReduce { src: f(*src)?, axis: *axis, op: *op },
            Stmt::Assign { target, path, rhs } => Stmt::Assign { target: f(*target)?, path: path.clone(), rhs: rhs.remap(f)? },
            Stmt::Put { target, idx, vals } => Stmt::Put { target: f(*target)?, idx: idx.clone(), vals: vals.remap(f)? },
            Stmt::Compound { target, op, rhs } => Stmt::Compound { target: f(*target)?, op: *op, rhs: rhs.remap(f)? },
            Stmt::Write { target, seed } => Stmt::Write { target: f(*target)?, seed: *seed },
            Stmt::Cache { src } => Stmt::Cache { src: f(*src)? },
            Stmt::EvalVars { vars } => Stmt::EvalVars { vars: all(vars)? },
            Stmt::Alias { src } => Stmt::Alias { src: f(*src)? },
            Stmt::Reshape { src, dims } => Stmt::Reshape { src: f(*src)?, dims: *dims },
            Stmt::Classify { src, class } => Stmt::Classify { src: f(*src)?, class: *class },
            Stmt::Release { var } => Stmt::Release { var: f(*var)? },
            Stmt::Fetch { var } => Stmt::Fetch { var: f(*var)? },
            Stmt::Loop { kind, steps, states, body, next } => Stmt::Loop {
                kind: *kind,
                steps: *steps,
                states: all(states)?,
                body: body.iter().map(|s| s.remap(f)).collect::<Option<Vec<_>>>()?,
                next: all(next)?,
            },
        })
    }
}

impl Program {
    /// The program without statement `k`, later variable numbers shifted; `None` if a later
    /// statement reads a variable `k` creates. `created` is how many variables each statement
    /// creates (`created_counts` in the runner).
    pub fn without(&self, k: usize, created: &[usize]) -> Option<Program> {
        let start: usize = created[..k].iter().sum();
        let end = start + created[k];
        let shift = created[k];
        let f = move |i: usize| if i < start { Some(i) } else if i >= end { Some(i - shift) } else { None };
        let mut stmts = Vec::with_capacity(self.stmts.len() - 1);
        for (j, stmt) in self.stmts.iter().enumerate() {
            if j != k {
                stmts.push(if j < k { stmt.clone() } else { stmt.remap(&f)? });
            }
        }
        Some(Program { stmts, ..self.clone() })
    }
}

/// Builds the program a tape stands for.
pub fn build(config: Config, math: bool, words: Vec<u32>) -> Program {
    let mut b = Builder { tape: Tape { words, pos: 0 }, scope: Scope::default(), math };
    let stmts = b.block(48, Ctx::Top);
    let mut config = config;
    config.fast_math &= !math;
    Program { config, math, stmts }
}

// -- The strategy --

fn config_strategy() -> impl Strategy<Value = Config> {
    let limits = (
        prop::sample::select(vec![2usize, 8, 64, 1024]),
        prop::sample::select(vec![Some(16usize), Some(64), None]),
        prop::sample::select(vec![Some(8usize), None]),
        prop::sample::select(vec![Some(4usize), Some(8), None]),
    );
    let flags = (
        prop::bool::weighted(0.3),
        prop::bool::weighted(0.7),
        prop::bool::weighted(0.8),
        prop::bool::weighted(0.3),
        prop::bool::weighted(0.7),
        prop::bool::weighted(0.3),
    );
    let memory = (
        prop::sample::select(vec![None, None, Some(1024u64)]),
        prop::sample::select(vec![None, None, Some(1u64 << 20)]),
        prop::bool::weighted(0.15),
        prop::sample::select(vec![None, None, Some(256u64), Some(1 << 12), Some(1 << 16)]),
        prop::sample::select(vec![CostChoice::Test, CostChoice::SlowLaunch, CostChoice::SlowArithmetic]),
    );
    // Streaming combinations of the split dimension: small segments, with the budget below the data or not.
    let split = (
        prop::bool::weighted(0.4),
        prop::sample::select(vec![(1024u64, None), (1024, Some(1u64 << 14)), (1024, Some(1 << 20)), (4096, None), (4096, Some(1 << 20))]),
    );
    (limits, flags, memory, split).prop_map(|(limits, flags, memory, split)| Config {
        max_nodes: limits.0,
        max_inlined: limits.1,
        max_live: limits.2,
        max_inputs: limits.3,
        assume_busy: flags.0,
        speculate: flags.1,
        simplify: flags.2,
        staging: flags.4,
        fast_math: flags.3,
        df_split: flags.5,
        chunk_bytes: if split.0 { memory.0.or(Some(split.1.0)) } else { memory.0 },
        memory_budget: if split.0 { memory.1.or(split.1.1) } else { memory.1 },
        split: split.0,
        file_leaves: memory.2,
        cost: memory.4,
        slab_bytes: memory.3,
    })
}

/// Programs under random configurations.
pub fn programs() -> impl Strategy<Value = Program> {
    (config_strategy(), any::<bool>(), prop::collection::vec(any::<u32>(), 40..500)).prop_map(|(config, math, tape)| build(config, math, tape))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Applies `stmts` to an empty scope in the math domain: the index of the first one the
    /// builder refuses, if any.
    fn first_refused(stmts: &[Stmt]) -> Option<usize> {
        let mut scope = Scope::default();
        for (i, stmt) in stmts.iter().enumerate() {
            match scope.effect(stmt, true) {
                Some(effect) => scope.commit(effect),
                None => return Some(i),
            }
        }
        None
    }

    /// Finding 17: `cos(sum(atan2(x, x)))` over 54 values. The sum is 13.5 pi, a zero of
    /// `cos`, and the engine's `atan2` is off by 3e-6 per value on llvmpipe, so the sum is off
    /// by 2e-4 and `cos` returns -1.8e-4 against the oracle's 2e-6: a failure of the
    /// comparison's tolerance, not of the engine. The builder refuses the sum (its discrepancy
    /// bound exceeds what the sum's own comparison accepts), so nothing consumes it.
    #[test]
    fn a_sum_of_inaccurate_values_is_not_generated_for_an_ill_conditioned_consumer() {
        let program = [
            Stmt::Input { dims: [9, 6, 1, 1], ty: Ty::F32, seed: 0 },
            Stmt::Binary { lhs: Opd::Var(0), rhs: Opd::Var(0), op: BinOp::Atan2 },
            Stmt::Reduce { src: 1, op: RedOp::Sum },
            Stmt::View { src: 2, view: ViewOp::Transpose },
            Stmt::AxisReduce { src: 3, axis: 0, op: RedOp::Sum },
            Stmt::Unary { src: 4, op: UnOp::Cos },
        ];
        assert_eq!(first_refused(&program), Some(2));
    }

    /// The bound does not forbid what is well conditioned: sums of inputs, `cos` of a small
    /// accurate value, and a division by a value well away from zero.
    #[test]
    fn well_conditioned_math_programs_are_still_generated() {
        let program = [
            Stmt::Input { dims: [300, 1, 1, 1], ty: Ty::F32, seed: 0 },
            Stmt::Reduce { src: 0, op: RedOp::Sum },
            Stmt::Input { dims: [12, 1, 1, 1], ty: Ty::F32, seed: 0 },
            Stmt::Unary { src: 2, op: UnOp::Cos },
            Stmt::Reduce { src: 3, op: RedOp::Sum },
            Stmt::Binary { lhs: Opd::Var(2), rhs: Opd::Var(2), op: BinOp::Div },
        ];
        assert_eq!(first_refused(&program), None);
    }

    /// Operands broadcast along their extents of 1 (`[7, 1]` and `[1, 5]` make `[7, 5]`) in
    /// binary operations, `select` and `+=`; a target never grows to its right-hand side.
    #[test]
    fn extents_of_one_broadcast_per_axis() {
        let program = [
            Stmt::Input { dims: [7, 5, 1, 1], ty: Ty::F32, seed: 0 },
            Stmt::AxisReduce { src: 0, axis: 1, op: RedOp::Max },
            Stmt::AxisReduce { src: 0, axis: 0, op: RedOp::Max },
            Stmt::Binary { lhs: Opd::Var(1), rhs: Opd::Var(2), op: BinOp::Add },
            Stmt::Range { dims: [7, 5, 1, 1], axis: 0, ty: Ty::U32 },
            Stmt::Compare { lhs: 4, rhs: Opd::Const(0.0), op: CmpOp::Gt },
            Stmt::Select { mask: 5, a: Opd::Var(1), b: Opd::Var(2), ty: Ty::F32 },
            Stmt::Compound { target: 0, op: BinOp::Add, rhs: Opd::Var(2) },
        ];
        assert_eq!(first_refused(&program), None);
        let mut grows = program[..3].to_vec();
        grows.push(Stmt::Compound { target: 1, op: BinOp::Add, rhs: Opd::Var(0) });
        assert_eq!(first_refused(&grows), Some(3));
    }

    /// A view is read-only: the array it is a view of is written, through a path.
    #[test]
    fn a_view_is_not_written_but_its_array_is() {
        let mut program = vec![
            Stmt::Input { dims: [7, 5, 1, 1], ty: Ty::F32, seed: 0 },
            Stmt::View { src: 0, view: ViewOp::Slice { axis: 0, lo: 1, hi: 3 } },
            Stmt::Assign { target: 0, path: vec![InjView::InjSlice { axis: 0, lo: 1, hi: 3 }], rhs: Opd::Const(1.0) },
        ];
        assert_eq!(first_refused(&program), None);
        for write in [
            Stmt::Assign { target: 1, path: vec![], rhs: Opd::Const(1.0) },
            Stmt::Put { target: 1, idx: vec![0], vals: Opd::Const(1.0) },
            Stmt::Compound { target: 1, op: BinOp::Add, rhs: Opd::Const(1.0) },
            Stmt::Write { target: 1, seed: 0 },
        ] {
            program.truncate(2);
            program.push(write);
            assert_eq!(first_refused(&program), Some(2));
        }
    }
}
