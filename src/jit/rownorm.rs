//! Row-resident normalisation: a chain of reductions along the contiguous axis whose values the elementwise expression that reads
//! them uses at every cell of the same row (softmax, log-softmax, log-sum-exp, layer norm, RMS norm, and any chain of that shape) as
//! one kernel.
//!
//! Left alone, such a chain is a kernel per reduction and one for the consumer, and each of them reads the row from memory again: the
//! four passes of a softmax move 4 x 4 bytes per cell where the data is only needed once. Here a group of invocations owns one row.
//! Every invocation keeps the cells it reads (`q = lane, lane + G, ...`) in workgroup memory after its first read, computes the
//! reductions one after the other, each combined across the group (subgroup operations, or a tree in workgroup memory where the device
//! has none of 32 lanes), and writes the consumer's values: one read and one write per cell.
//!
//! The expression is not flattened into a `FusedKey`: [`Plan::build`] reads the pending graph of the node being evaluated into a small
//! program of its own (loads, scalars, the elementwise operations of the program, and the values of the reductions), and the kernel's
//! WGSL is generated from it with the same operation text the fused kernels use. A graph that is not of that shape (a view that is not
//! a broadcast of a row, a reduction along another axis, a type other than `f32`, a program that is too long) is left to the launches it
//! always had.
//!
//! The reductions that the kernel computes are recorded as their values' buffers (one value per row, as the reductions' own passes would
//! write), so an array holding one of them reads it as it always did.

mod emit;

use std::fmt::Write as _;
use std::sync::Arc;

use crate::array::{Failure, Storage};
use crate::builtin::{ReduceOp, UnOp};
use crate::context::{Context, RawArg};
use crate::gpu::hash::FxMap;
use crate::gpu_type::ElemLayout;
use crate::profile::{Decision, DecisionSite, Verdict};
use crate::tuning::RowNormMode;

use super::codegen::operation;
use super::comprehension::OpTag;
use super::structured::epilogue::EpiProgram;
use super::structured::{RunState, Structured};
use super::{Args, Edge, ElemTy, Node, Op, OpKind, Ref, ShiftKind, Src, ViewMap};

/// An operand slot that holds nothing.
const NONE: u32 = u32::MAX;

/// What a context remembers of its row-resident kernels.
#[derive(Debug, Default)]
pub(crate) struct State {
    /// Set once an axis reduction was left pending for a row-resident kernel to run with the expression that reads it: until then no
    /// evaluation looks for one.
    seen: std::sync::atomic::AtomicBool,
    /// Kernels launched.
    launches: std::sync::atomic::AtomicU64,
    /// The keys of the kernels the device refused (they are not asked for again).
    refused: std::sync::Mutex<Vec<String>>,
    /// What came of the reductions left pending at a site (the call that made it and the shape of its rows): `true` once a kernel ran the
    /// chain, `false` once the reduction was recorded on its own. A site that did not get its kernel is not left pending again.
    sites: std::sync::Mutex<FxMap<Site, bool>>,
    /// Per site that waits for the acquisition of its kernel (see [`proceeds`] and [`acquisition_pays`]): where it stands, and the sites
    /// whose chain the current call records as launches because of that (and is not declined: see [`declined`]).
    waits: std::sync::Mutex<(FxMap<Site, Entry>, Vec<Site>)>,
    /// The calls the program has made (see [`State::call_ended`]).
    calls: std::sync::atomic::AtomicU64,
}

/// Where a site stands on the acquisition of its kernel, and the call in which it was last asked (a call ends where the batch is flushed or
/// a result is read back, see [`State::call_ended`]: a program that sights a site many times in one call, one per head of an attention,
/// makes one call of them).
#[derive(Clone, Copy, Debug)]
struct Entry {
    wait: Wait,
    call: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    /// `ran` calls, the current one included, ran the chain as launches with nothing left pending; the one after the `until`-th is the first
    /// that may acquire the kernel, so it is the one that analyses (see [`calls_before_analysis`]).
    Unanalysed { ran: u32, until: u32 },
    /// This many calls after the current one run as launches (the analysis has told how many calls the load takes to pay for).
    Waiting(u32),
    /// The calls have paid for the load: this call and the following ones acquire the kernel.
    Ready,
}

/// A reduction left pending, by the line that made it and its rows.
type Site = (&'static str, u32, u32, u32, u32);

fn site(value: &Structured) -> Option<Site> {
    let geom = value.geom()?;
    let at = value.location;
    Some((at.file(), at.line(), at.column(), geom.n, geom.lines))
}

/// Most sites a context remembers.
const MAX_SITES: usize = 1024;

/// `value`, left pending for a kernel (see [`wants_leaf`]), was recorded on its own: no kernel ran its chain.
pub(super) fn declined(ctx: &Context, value: &Structured) {
    if let Some(site) = site(value) {
        // A site that records its chain as launches until its kernel has paid for its acquisition is asked again by its next call.
        {
            let mut waits = crate::gpu::lock(&ctx.jit().rownorm.waits);
            if let Some(at) = waits.1.iter().position(|waiting| *waiting == site) {
                waits.1.swap_remove(at);
                return;
            }
        }
        let mut sites = crate::gpu::lock(&ctx.jit().rownorm.sites);
        if sites.len() < MAX_SITES {
            sites.entry(site).or_insert(false);
        }
    }
}

/// The calls a site makes with the launches before its kernel is acquired: `ceil(H8 / saving)`, one at least.
fn calls_to_pay(load_ns: f64, saving_ns: f64) -> f64 {
    (load_ns / saving_ns).ceil().max(1.0)
}

/// The calls a program makes before the plan cache records and then replays it: the first call records its plan, the second replays it
/// (`plan_record` on call 0, `plan_hit` from call 1 on, in the counters of every chain of this kind). An analysis is a call that leaves
/// its chain pending and then records it as launches, so no plan is kept for it and the call after it records again: measured on the
/// host, a call that replays costs 0.054 ms and the one that records after an analysis 0.105 ms (an attention probe, cuda, analysis on
/// call 1); a first timed call that comes second is the one that pays it. No analysis runs before the plan cache has replayed once.
const WARM_CALLS: u32 = 2;

/// The calls of a site that run as the launches before its chain is analysed, from what the first sighting of the reduction knows: `ceil(H8 /
/// bound)`, `bound` an upper bound of what the kernel can save a call (so that no call that could have acquired it ran without the
/// analysis; the analysis then says how many more to wait for, see [`acquisition_pays`]), and [`WARM_CALLS`] at least. Where nothing says
/// what a load costs (a cold start is exempt from the first-call rule) it is [`WARM_CALLS`]: the chain is analysed and acquires its kernel
/// at once.
///
/// The bound, from [`Plan::estimate`]: the launches cost `(S + 1)` launches and, per stage, the row inputs it reads, and the kernel costs one
/// launch and every row input once (and the result): at most `S` launches and `S * I` passes over the cells (`S` the reductions, `I` the row
/// inputs) are saved. A kernel keeps `4 * n * I` bytes of a row in workgroup memory ([`Config::shared_bytes`]), so `I * 4 * n * rows` is at most
/// the workgroup memory times the rows, and the passes cost at most that many bytes at the device's bandwidth: `S_max * (launch + storage *
/// rows / bandwidth)`, `S_max` being [`MAX_STAGES`].
fn calls_before_analysis(ctx: &Context, lines: u32) -> u32 {
    let Some(load_ns) = ctx.jit().disk_loads.estimate(ctx) else { return WARM_CALLS };
    let bytes = f64::from(ctx.tuning().workgroup_storage) * f64::from(lines);
    let bound = MAX_STAGES as f64 * (ctx.launch_ns() + bytes / ctx.cost_model().bandwidth_gbs);
    (calls_to_pay(load_ns, bound) as u32).max(WARM_CALLS)
}

/// Whether a call that has a reduction `site` left pending for a kernel does so (K7, W5 5a-8). The calls of a site before its analysis
/// ([`calls_before_analysis`], worked out at its first sighting from `lines`, the rows of the reduction) run the chain as the launches it
/// has otherwise, nothing analysed and nothing left pending; so do the calls a kernel needs to pay for its load (see [`acquisition_pays`]).
/// The route of those calls is what it was without a row-resident kernel. Every sighting of a call gets the answer the first of them got.
fn proceeds(ctx: &Context, site: Site, lines: u32) -> bool {
    let call = ctx.jit().rownorm.calls();
    let mut waits = crate::gpu::lock(&ctx.jit().rownorm.waits);
    let Some(entry) = waits.0.get_mut(&site) else {
        if waits.0.len() < MAX_SITES {
            waits.0.insert(site, Entry { wait: Wait::Unanalysed { ran: 1, until: calls_before_analysis(ctx, lines) }, call });
        }
        return false;
    };
    if entry.call != call {
        entry.call = call;
        entry.wait = match entry.wait {
            Wait::Unanalysed { ran, until } => Wait::Unanalysed { ran: ran + 1, until },
            Wait::Waiting(0) | Wait::Ready => Wait::Ready,
            Wait::Waiting(left) => Wait::Waiting(left - 1),
        };
    }
    match entry.wait {
        Wait::Unanalysed { ran, until } => ran > until,
        Wait::Waiting(_) => false,
        Wait::Ready => true,
    }
}

/// Whether the kernel of `plan` is to be acquired by this call (K7, W5 5a-8): a kernel this process has in memory is used at once, as is any
/// kernel before this process has loaded one from the index (nothing says what a load costs, and a cold start is exempt from the first-call
/// rule). Another waits for its acquisition to be paid for: the site runs the chain as launches, as it did, until it has made
/// `ceil(H8 / saving)` calls, `saving` being the model's estimate of the launches less the kernel's and H8 what a load from the index
/// costs (see [`DiskLoads::estimate`]; the calls before the analysis were the first of them). The call that decides to wait has left the
/// chain pending already: it is no plan to keep, and the other chains of the call that were left pending for the same site take the
/// same route.
fn acquisition_pays(ctx: &Context, plan: &Plan, config: Config, estimate: &Estimate) -> bool {
    let jit = ctx.jit();
    let key = plan.key(config);
    let sites: Vec<Site> = plan.stages.iter().filter_map(|stage| site(&stage.structured)).collect();
    if jit.scan_resident(&key) || sites.is_empty() {
        return true;
    }
    let Some(load_ns) = jit.disk_loads.estimate(ctx) else { return true };
    let mut waits = crate::gpu::lock(&jit.rownorm.waits);
    let wait_of = |waits: &(FxMap<Site, Entry>, Vec<Site>), site: &Site| waits.0.get(site).map(|entry| entry.wait);
    if sites.iter().any(|site| wait_of(&waits, site) == Some(Wait::Ready)) {
        return true;
    }
    if sites.iter().all(|site| matches!(wait_of(&waits, site), Some(Wait::Waiting(_)))) {
        // Another chain of this call has been analysed already: the sites wait.
        waits.1.extend(sites);
        drop(waits);
        super::plancache::note_building();
        return false;
    }
    let calls = calls_to_pay(load_ns, estimate.launches_ns - estimate.resident_ns);
    let ran = sites.iter().filter_map(|site| if let Some(Wait::Unanalysed { ran, .. }) = wait_of(&waits, site) { Some(ran) } else { None }).max().unwrap_or(1);
    // The calls before this one paid for the load.
    if calls < f64::from(ran) {
        return true;
    }
    // This call is one of the launches: the load is paid for after `calls` of them.
    let left = (calls - f64::from(ran)) as u32;
    for site in &sites {
        match waits.0.get_mut(site) {
            Some(entry) => entry.wait = Wait::Waiting(left),
            None => {
                waits.0.insert(*site, Entry { wait: Wait::Waiting(left), call: jit.rownorm.calls() });
            }
        }
    }
    waits.1.extend(sites);
    drop(waits);
    super::plancache::note_building();
    false
}

impl State {
    fn seen(&self) -> bool {
        self.seen.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn note_seen(&self) {
        self.seen.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// A call ends: the batch was flushed or a result was read back. A program sights a site as often as it likes in a call (one per head of an
    /// attention); the calls it makes are what a site waits for.
    pub(crate) fn call_ended(&self) {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn calls(&self) -> u64 {
        self.calls.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn launched(&self) {
        self.launches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Row-resident kernels launched.
    #[cfg(test)]
    pub(crate) fn launches(&self) -> u64 {
        self.launches.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Most reductions of one chain.
const MAX_STAGES: usize = 4;

/// Most instructions of one program (each is evaluated once per cell by every stage that needs it).
const MAX_INSTRS: usize = 192;

/// The margin of the choice (COST-MODEL §3.3), per backend: the kernel is chosen only if its estimate is below the launches' times
/// `1 - margin`. It is the 90th percentile over the measured pairs (kernel against launches, the `examples/rownorm` sweeps of
/// `tools/rownorm-rounds.sh`, 3 rounds each, RTX 3090 and RTX 3080 Laptop, calibrated with the steady wgpu probes) of
/// `|(est_new / est_old) / (measured_new / measured_old) - 1|`; a pair whose measured ratio varies from round to round by more than its
/// distance from 1 is noise and is left out, nothing else is.
/// Provenance: `tools/rownorm-margin.py` over jobs 1-20261208-132017-15259 (3090) and 1-20261208-132018-20016 (3080L): cuda 104 pairs
/// (101 after the noise rule) m = 0.404, wgpu 64 pairs (61) m = 0.480.
const fn model_margin(backend: luma_core::BackendKind) -> f64 {
    match backend {
        luma_core::BackendKind::Cuda => 0.404,
        _ => 0.480,
    }
}

/// Instructions a lane issues per iteration of a loop over the cells beyond those of the expression (the bound, the index, the
/// address, the shared-memory access), per warp prologue (row, bounds, base) and per step of a subgroup reduction (a shuffle and its
/// combine): counted in the code the generator writes.
const LOOP_INSTRUCTIONS: f64 = 8.0;
const PROLOGUE_INSTRUCTIONS: f64 = 60.0;
const SHUFFLE_INSTRUCTIONS: f64 = 4.0;

/// Invocations a multiprocessor holds at once (the occupancy limit of the NVIDIA parts the model is measured on; D7a of the cost model).
const RESIDENT_THREADS: u32 = 1536;

/// Workgroup size of the kernel: invocations of the groups that share it.
const WORKGROUP: u32 = 256;

/// Cells one invocation reads per row, at most: the group of a row is as small as that allows (a group is a power of two of lanes,
/// at least a subgroup of 32).
const CELLS_PER_LANE: u32 = 8;

/// The lanes of a subgroup the kernel assumes (devices with subgroups of another size run the tree in workgroup memory).
const SUBGROUP: u32 = 32;

/// What an instruction of the program is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    /// The cell of row input `k` (a buffer of every cell of the array) at the invocation's cell.
    Row(u16),
    /// Element `q` of the vector `k` of one value per column (a bias, a scale).
    Col(u16),
    /// Element `row` of the vector `k` of one value per row.
    PerRow(u16),
    /// Cell `at` of the row (the first, say) of row input `k`: one value per row.
    RowAt(u16, u32),
    /// Uniform scalar `k` (an `f32`).
    Scalar(u16),
    /// The combined value of reduction `k` (before its epilogue).
    Red(u8),
    /// An elementwise operation of `f32` values (a comparison gives a `bool`).
    Op(Op),
}

struct Instr {
    kind: Kind,
    args: [u32; 3],
    /// Whether the value depends on the cell (not only on the row).
    varying: bool,
}

/// One reduction of the chain.
struct Stage {
    op: ReduceOp,
    /// The instruction whose values are combined.
    operand: u32,
    /// The instruction holding the combined value.
    raw: u32,
    /// The instruction holding what readers see (the combined value with the epilogue applied).
    value: u32,
    structured: Arc<Structured>,
}

/// Which cells an expression of the program is read at.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Domain {
    /// Every cell of the array.
    Full,
    /// One value per row.
    Row,
    /// One value per column.
    Col,
}

/// The program of a chain over rows of `n` cells and `rows` rows.
pub(crate) struct Plan {
    n: u32,
    rows: u32,
    instrs: Vec<Instr>,
    stages: Vec<Stage>,
    /// The instruction of the stored values.
    out: u32,
    row_inputs: Vec<Arc<Storage>>,
    col_inputs: Vec<Arc<Storage>>,
    row_vectors: Vec<Arc<Storage>>,
    /// The words of the uniform scalars.
    scalars: Vec<u32>,
    /// The pending nodes the kernel computes (marked as fused once it launches).
    nodes: Vec<Arc<Node>>,
}

/// How a view of an array reads it.
enum Reads {
    /// At the cell itself.
    Cell,
    /// A vector of one value per column.
    Column,
    /// A vector of one value per row.
    Row,
    /// The cell `at` of every row of an array of the cells (a slice of one cell along the row, repeated along it).
    RowAt(u32),
}

/// How `map` reads its source when it is the array of `n` cells per row and `rows` rows, `None` if it is not one of the three the kernel
/// computes.
fn classify(map: &ViewMap, n: u32, rows: u32) -> Option<Reads> {
    if map.out[0] != n || map.out[1..].iter().map(|&d| u64::from(d)).product::<u64>() != u64::from(rows) {
        return None;
    }
    let along = |k: usize| {
        let axis = map.axes[k];
        axis.start == 0 && usize::from(axis.from) == k && axis.step == 1 && map.src[k] == map.out[k]
    };
    let broadcast = |k: usize| map.src[k] == 1 && map.axes[k].step == 0 && map.axes[k].start == 0;
    let rest = |f: &dyn Fn(usize) -> bool| (1..4).all(|k| map.out[k] == 1 || f(k));
    let fixed = map.axes[0].step == 0 && map.axes[0].start >= 0 && (map.axes[0].start as u32) < map.src[0] && map.src[0] > 1;
    match (along(0), broadcast(0)) {
        (true, _) if rest(&along) => Some(Reads::Cell),
        (true, _) if rest(&broadcast) && map.src[1..].iter().all(|&d| d == 1) => Some(Reads::Column),
        (_, true) if rest(&along) && map.src[0] == 1 => Some(Reads::Row),
        _ if fixed && rest(&along) && (1..4).all(|k| map.src[k] == map.out[k]) => Some(Reads::RowAt(map.axes[0].start as u32)),
        _ => None,
    }
}

/// The values the reduction `ops` of an axis reduction gives for a program of rows: its only op, if the kernel runs it.
fn stage_op(ops: crate::builtin::ReduceList) -> Option<ReduceOp> {
    match ops.as_slice() {
        [op @ (ReduceOp::Sum | ReduceOp::SumSquares | ReduceOp::Min | ReduceOp::Max)] => Some(*op),
        _ => None,
    }
}

struct Builder {
    plan: Plan,
    memo: FxMap<(u64, Domain), u32>,
    reductions: Vec<(Arc<Structured>, u32)>,
    shared: FxMap<(Kind, [u32; 3]), u32>,
}

type Built<T> = Option<T>;

impl Builder {
    fn new(n: u32, rows: u32) -> Self {
        let plan = Plan {
            n,
            rows,
            instrs: Vec::new(),
            stages: Vec::new(),
            out: NONE,
            row_inputs: Vec::new(),
            col_inputs: Vec::new(),
            row_vectors: Vec::new(),
            scalars: Vec::new(),
            nodes: Vec::new(),
        };
        Builder { plan, memo: FxMap::default(), reductions: Vec::new(), shared: FxMap::default() }
    }
}

impl Builder {
    fn push(&mut self, kind: Kind, args: [u32; 3]) -> Built<u32> {
        if !matches!(kind, Kind::Scalar(_))
            && let Some(&known) = self.shared.get(&(kind, args))
        {
            return Some(known);
        }
        if self.plan.instrs.len() >= MAX_INSTRS {
            return None;
        }
        let varying = match kind {
            Kind::Row(_) | Kind::Col(_) => true,
            Kind::PerRow(_) | Kind::RowAt(..) | Kind::Scalar(_) | Kind::Red(_) => false,
            Kind::Op(_) => args.iter().any(|&arg| arg != NONE && self.plan.instrs[arg as usize].varying),
        };
        let at = self.plan.instrs.len() as u32;
        self.plan.instrs.push(Instr { kind, args, varying });
        if !matches!(kind, Kind::Scalar(_)) {
            self.shared.insert((kind, args), at);
        }
        Some(at)
    }

    /// The index of `storage`, an array of the cells `domain` stands for, among the buffers the kernel reads in that domain.
    fn buffer(&mut self, storage: &Arc<Storage>, domain: Domain, want: ElemTy) -> Built<u16> {
        let expected = self.extent(domain);
        if want != ElemTy::F32 || storage.len() != expected || storage.segments() != 1 || storage.layout() != ElemLayout::plain(4) {
            return None;
        }
        let list = match domain {
            Domain::Full => &mut self.plan.row_inputs,
            Domain::Row => &mut self.plan.row_vectors,
            Domain::Col => &mut self.plan.col_inputs,
        };
        let k = match list.iter().position(|known| Arc::ptr_eq(known, storage)) {
            Some(k) => k,
            None => {
                list.push(Arc::clone(storage));
                list.len() - 1
            }
        };
        u16::try_from(k).ok()
    }

    /// The load of `storage` as an array of the cells `domain` stands for.
    fn load(&mut self, storage: &Arc<Storage>, domain: Domain, want: ElemTy) -> Built<u32> {
        let k = self.buffer(storage, domain, want)?;
        self.push(
            match domain {
                Domain::Full => Kind::Row(k),
                Domain::Row => Kind::PerRow(k),
                Domain::Col => Kind::Col(k),
            },
            [NONE; 3],
        )
    }

    fn scalar(&mut self, bits: u32) -> Built<u32> {
        let slot = u16::try_from(self.plan.scalars.len()).ok()?;
        self.plan.scalars.push(bits);
        self.push(Kind::Scalar(slot), [NONE; 3])
    }

    fn operand(&mut self, src: &Src, domain: Domain, want: ElemTy) -> Built<u32> {
        match src {
            Src::Scalar(scalar) if scalar.ty == ElemTy::F32 && want == ElemTy::F32 => self.scalar(scalar.bits as u32),
            Src::Scalar(_) => None,
            Src::Buffer(storage) => self.load(storage, domain, want),
            Src::Node(node) => self.node(node, None, domain, want),
        }
    }

    /// The instruction computing `node` over `domain`; `args` are its operands if the caller holds them (the node being evaluated has
    /// taken its own).
    fn node(&mut self, node: &Arc<Node>, args: Option<Args>, domain: Domain, want: ElemTy) -> Built<u32> {
        let key = (node.id(), domain);
        if let Some(&known) = self.memo.get(&key) {
            return Some(known);
        }
        if node.op().out_ty() != want {
            return None;
        }
        let at = if let Some(storage) = node.evaluated() {
            self.load(storage, domain, want)?
        } else if let Some(value) = node.deferred() {
            self.reduction(value, domain)?
        } else {
            if node.epilogue().is_some() || node.looped().is_some() || node.failure().is_some() || node.len() != self.extent(domain) {
                return None;
            }
            let args = match args {
                Some(args) => args,
                None => node.operands()?,
            };
            self.plan.nodes.push(Arc::clone(node));
            self.operation(node, &args, domain)?
        };
        self.memo.insert(key, at);
        Some(at)
    }

    fn extent(&self, domain: Domain) -> usize {
        match domain {
            Domain::Full => self.plan.n as usize * self.plan.rows as usize,
            Domain::Row => self.plan.rows as usize,
            Domain::Col => self.plan.n as usize,
        }
    }

    fn operation(&mut self, node: &Node, args: &Args, domain: Domain) -> Built<u32> {
        let op = *node.op();
        match op.kind {
            OpKind::Unary(UnOp::Id) => self.operand(&args[0], domain, op.ty),
            OpKind::Unary(_) | OpKind::Binary(_) | OpKind::Compare(_) | OpKind::Powf | OpKind::Clamp | OpKind::Select => {
                if op.ty != ElemTy::F32 || !matches!(op.out_ty(), ElemTy::F32 | ElemTy::Bool) {
                    return None;
                }
                let mut slots = [NONE; 3];
                for (i, slot) in slots.iter_mut().enumerate().take(op.kind.arity()) {
                    *slot = self.operand(&args[i], domain, op.operand_ty(i))?;
                }
                self.push(Kind::Op(op), slots)
            }
            OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) if domain == Domain::Full && op.ty == ElemTy::F32 => {
                let source = match classify(&map, self.plan.n, self.plan.rows)? {
                    Reads::Cell => Domain::Full,
                    Reads::Column => Domain::Col,
                    Reads::Row => Domain::Row,
                    Reads::RowAt(at) => {
                        let storage = match &args[0] {
                            Src::Buffer(storage) => storage,
                            Src::Node(node) => node.evaluated()?,
                            Src::Scalar(_) => return None,
                        };
                        let k = self.buffer(storage, Domain::Full, ElemTy::F32)?;
                        return self.push(Kind::RowAt(k, at), [NONE; 3]);
                    }
                };
                self.operand(&args[0], source, ElemTy::F32)
            }
            _ => None,
        }
    }

    /// The value of the reduction `value`, which a program of rows reads once per row.
    fn reduction(&mut self, value: &Arc<Structured>, domain: Domain) -> Built<u32> {
        if domain != Domain::Row {
            return None;
        }
        if let Some(&(_, at)) = self.reductions.iter().find(|(known, _)| Arc::ptr_eq(known, value)) {
            return Some(self.plan.stages[at as usize].value);
        }
        let comp = value.comp();
        let OpTag::ReduceAxis(ops) = &comp.meta.tag else { return None };
        let geom = comp.meta.geom?;
        let RunState::Reduce { operand, wgsl: "f32", epi, .. } = &comp.run else { return None };
        if comp.meta.ty != ElemTy::F32
            || geom.stride != 1
            || geom.n != self.plan.n
            || geom.lines != self.plan.rows
            || !value.is_unforced()
            || value.forcing.load(std::sync::atomic::Ordering::Relaxed)
            || value.failure().is_some()
            || self.plan.stages.len() >= MAX_STAGES
        {
            return None;
        }
        let op = stage_op(*ops)?;
        let epi = match epi {
            Some(epi) if !epi.inputs.is_empty() || epi.outputs.len() != 1 => return None,
            other => other.as_deref(),
        };
        let operand = self.node(operand, None, Domain::Full, ElemTy::F32)?;
        if !self.plan.instrs[operand as usize].varying {
            return None;
        }
        let stage = u8::try_from(self.plan.stages.len()).ok()?;
        let raw = self.push(Kind::Red(stage), [NONE; 3])?;
        let value_at = match epi {
            Some(epi) => self.epilogue(epi, raw)?,
            None => raw,
        };
        self.reductions.push((Arc::clone(value), u32::from(stage)));
        self.plan.stages.push(Stage { op, operand, raw, value: value_at, structured: Arc::clone(value) });
        Some(value_at)
    }

    /// The program of an epilogue (scalar operations on the combined value `acc`).
    fn epilogue(&mut self, epi: &EpiProgram, acc: u32) -> Built<u32> {
        let mut mapped: Vec<u32> = Vec::with_capacity(epi.instrs.len());
        for instr in epi.instrs.iter() {
            let op = instr.op;
            if !matches!(op.kind, OpKind::Unary(_) | OpKind::Binary(_) | OpKind::Compare(_) | OpKind::Powf | OpKind::Clamp | OpKind::Select) || op.ty != ElemTy::F32 || !matches!(op.out_ty(), ElemTy::F32 | ElemTy::Bool) {
                return None;
            }
            let mut slots = [NONE; 3];
            for (i, slot) in slots.iter_mut().enumerate().take(op.kind.arity()) {
                *slot = match instr.args[i] {
                    Ref::Acc => acc,
                    Ref::Tmp(t) => *mapped.get(t as usize)?,
                    Ref::Scalar(k) => {
                        let scalar = epi.scalars.get(k as usize)?;
                        if scalar.ty != ElemTy::F32 {
                            return None;
                        }
                        self.scalar(scalar.bits as u32)?
                    }
                    _ => return None,
                };
            }
            mapped.push(self.push(Kind::Op(op), slots)?);
        }
        mapped.get(*epi.outputs.first()? as usize).copied()
    }
}

/// What a plan needs to be run on a device: the shape of the groups and where the rows are kept.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Config {
    /// Invocations per workgroup.
    workgroup: u32,
    /// Invocations that share a row (a power of two, at least a subgroup, at most the workgroup).
    group: u32,
    /// Cells reserved per row in workgroup memory (a multiple of `group`, at least the row).
    cap: u32,
    /// Whether a group of 32 invocations is a subgroup the reductions combine in (`subgroupAdd`).
    warp: bool,
}

impl Config {
    fn rows_per_group(self) -> u32 {
        self.workgroup / self.group
    }

    /// Bytes of workgroup memory of one workgroup for `inputs` row inputs and `stages` reductions.
    fn shared_bytes(self, inputs: usize, stages: usize) -> u64 {
        u64::from(self.rows_per_group()) * u64::from(self.cap) * 4 * inputs as u64 + self.scratch(stages) * 4
    }

    /// Words of workgroup memory the combine of `stages` reductions across the group needs.
    fn scratch(self, stages: usize) -> u64 {
        let per_stage = if self.warp {
            if self.group > SUBGROUP { u64::from(self.rows_per_group() * (self.group / SUBGROUP)) } else { 0 }
        } else {
            u64::from(self.workgroup)
        };
        per_stage * stages as u64
    }
}

/// The first axis reduction below the node with operands `args` that was left pending for a kernel (see [`wants_leaf`]; the node being
/// evaluated has taken its own). A reduction that was not is recorded with the launches of the site, so an evaluation without one has no
/// chain to analyse.
fn first_reduction(node: &Node, args: &Args) -> Option<Arc<Structured>> {
    for arg in args.iter().take(node.op().kind.arity()) {
        if let Src::Node(operand) = arg {
            let leaves = super::unresolved_leaves(operand)?;
            if let Some(value) = leaves.iter().find_map(|leaf| leaf.deferred().filter(|value| value.is_axis() && value.rownorm_wanted.load(std::sync::atomic::Ordering::Relaxed))) {
                return Some(Arc::clone(value));
            }
        }
    }
    None
}

impl Plan {
    /// Reads the graph of `node` (a pending node, `args` its operands): `None` unless it is a chain this module runs.
    pub(crate) fn build(node: &Arc<Node>, args: &Args) -> Option<Plan> {
        let first = first_reduction(node, args)?;
        let geom = first.geom()?;
        if geom.stride != 1 || geom.n < 2 || u64::from(geom.n) * u64::from(geom.lines) != node.len() as u64 {
            return None;
        }
        let mut builder = Builder::new(geom.n, geom.lines);
        let out = builder.node(node, Some(args.clone()), Domain::Full, ElemTy::F32)?;
        let mut plan = builder.plan;
        if plan.stages.is_empty() || !plan.instrs[out as usize].varying || plan.row_inputs.is_empty() {
            return None;
        }
        plan.out = out;
        Some(plan)
    }

    fn total(&self) -> u64 {
        u64::from(self.n) * u64::from(self.rows)
    }

    /// The shape of the groups for this plan on this device, `None` if the device cannot run it.
    pub(crate) fn config(&self, ctx: &Context) -> Option<Config> {
        let info = ctx.info();
        let limits = &info.limits;
        let workgroup = WORKGROUP.min(limits.max_workgroup_invocations).min(limits.max_workgroup_size[0]);
        let workgroup = if workgroup.is_power_of_two() { workgroup } else { 1 << workgroup.ilog2().min(31) };
        if workgroup < SUBGROUP {
            return None;
        }
        let buffers = 1 + self.stages.len() + self.row_inputs.len() + self.col_inputs.len() + self.row_vectors.len();
        if buffers > limits.max_storage_buffers as usize {
            return None;
        }
        let tuning = ctx.tuning();
        let group = self.n.div_ceil(CELLS_PER_LANE).next_power_of_two().clamp(SUBGROUP, workgroup);
        let cap = self.n.next_multiple_of(group.max(128));
        let warp = tuning.subgroup32;
        let config = Config { workgroup, group, cap, warp };
        // Every cell of a row is kept in workgroup memory (4 bytes per cell and input): a row that does not fit keeps its launches.
        if config.shared_bytes(self.row_inputs.len(), self.stages.len()) > u64::from(tuning.workgroup_storage) {
            return None;
        }
        Some(config)
    }
}

/// The estimated nanoseconds of the one kernel and of the launches it replaces, for the device model of `ctx`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Estimate {
    pub(crate) resident_ns: f64,
    pub(crate) launches_ns: f64,
}

impl Plan {
    /// Distinct row inputs the instructions `needed` read.
    fn inputs_of(&self, needed: &[bool]) -> usize {
        let mut seen = vec![false; self.row_inputs.len()];
        for (k, instr) in self.instrs.iter().enumerate() {
            if needed[k]
                && let Kind::Row(b) | Kind::RowAt(b, _) = instr.kind
            {
                seen[usize::from(b)] = true;
            }
        }
        seen.iter().filter(|&&s| s).count()
    }

    /// The instructions `root` needs, itself included.
    fn needed(&self, root: u32) -> Vec<bool> {
        let mut keep = vec![false; self.instrs.len()];
        let mut work = vec![root];
        while let Some(k) = work.pop() {
            if std::mem::replace(&mut keep[k as usize], true) {
                continue;
            }
            work.extend(self.instrs[k as usize].args.iter().copied().filter(|&arg| arg != NONE));
        }
        keep
    }

    /// The estimates of the two routes (see [`Estimate`]).
    ///
    /// The launches are priced as the fused kernels they are: a launch and the bytes of the inputs each reads and of the result the
    /// last one writes, at the device's bandwidth. The kernel moves each input once and writes the result once. It uses the share of
    /// the bandwidth that the bytes it keeps in flight cover (see [`Plan::memory_efficiency`]), and cannot run faster than the device
    /// issues the instructions it executes (every lane of a group runs the instructions of a loop even where the row has fewer cells
    /// than lanes).
    pub(crate) fn estimate(&self, ctx: &Context, config: Config) -> Estimate {
        let cost = ctx.cost_model();
        let launch = ctx.launch_ns();
        let cell_bytes = self.total() as f64 * 4.0;
        let mut launches_ns = 0.0;
        for stage in &self.stages {
            launches_ns += launch + self.inputs_of(&self.needed(stage.operand)) as f64 * cell_bytes / cost.bandwidth_gbs;
        }
        launches_ns += launch + (self.inputs_of(&self.needed(self.out)) as f64 + 1.0) * cell_bytes / cost.bandwidth_gbs;
        let inputs = self.row_inputs.len() as f64;
        let bytes = (inputs + 1.0) * cell_bytes;
        let memory_ns = bytes / (cost.bandwidth_gbs * self.memory_efficiency(ctx, config));
        let resident_ns = launch + memory_ns.max(self.issue_ns(&cost, config));
        Estimate { resident_ns, launches_ns }
    }

    /// Rows being processed at once: the groups the device holds at a time, or fewer where there are fewer rows.
    fn rows_in_flight(&self, ctx: &Context, config: Config) -> f64 {
        let tuning = ctx.tuning();
        let resident_workgroups = (RESIDENT_THREADS / config.workgroup).max(1) * tuning.compute_units.max(1);
        let groups = self.rows.div_ceil(config.rows_per_group());
        f64::from(groups.min(resident_workgroups) * config.rows_per_group()).min(f64::from(self.rows))
    }

    /// The share of the device's memory bandwidth the kernel's loads can use: the bytes it keeps in flight over the bytes the
    /// device needs in flight (the bandwidth times the latency of a load), one at most. Every invocation of the rows being processed
    /// has one load in flight.
    fn memory_efficiency(&self, ctx: &Context, config: Config) -> f64 {
        let Some(memory) = ctx.memory_model() else { return 1.0 };
        let cost = ctx.cost_model();
        let threads = self.rows_in_flight(ctx, config) / f64::from(config.rows_per_group()) * f64::from(config.workgroup);
        let in_flight = threads * 4.0 * self.row_inputs.len() as f64;
        (in_flight / (cost.bandwidth_gbs * memory.latency_ns)).min(1.0)
    }

    /// Nanoseconds the device needs to issue the instructions of the kernel: per row and warp of its group, the prologue, the loops (a
    /// loop runs `ceil(n / group)` times in every lane of a group, whatever the length of the row: a lane without a cell still issues
    /// its instructions) and the combines across the lanes. The counts are those of the code the generator writes (see
    /// [`LOOP_INSTRUCTIONS`], [`PROLOGUE_INSTRUCTIONS`], [`SHUFFLE_INSTRUCTIONS`]). The device issues `f32_ops_per_ns / 2` instructions
    /// per lane and nanosecond: the calibrated rate counts the two operations of a fused multiply-add (`2 * k * n / t` in the
    /// calibration), and an instruction here is one.
    fn issue_ns(&self, cost: &crate::CostModel, config: Config) -> f64 {
        let iterations = f64::from(self.n.div_ceil(config.group));
        let warps = f64::from(config.group / SUBGROUP);
        let combine = if config.warp { SHUFFLE_INSTRUCTIONS * f64::from(SUBGROUP.ilog2()) + 2.0 } else { 3.0 * f64::from(config.group.ilog2()) + 2.0 };
        let mut per_warp = PROLOGUE_INSTRUCTIONS;
        for stage in &self.stages {
            per_warp += iterations * (self.count(&self.needed(stage.operand)) + LOOP_INSTRUCTIONS) + combine;
        }
        per_warp += iterations * (self.count(&self.needed(self.out)) + LOOP_INSTRUCTIONS);
        let warp_instructions = f64::from(self.rows) * warps * per_warp;
        warp_instructions / (cost.f32_ops_per_ns / 2.0 / f64::from(SUBGROUP))
    }

    /// The instructions of `needed` that the cell-dependent loops execute.
    fn count(&self, needed: &[bool]) -> f64 {
        self.instrs.iter().zip(needed).filter(|(instr, keep)| **keep && instr.varying).count() as f64
    }
}

// ---- the kernel ----

/// The buffers a launch reads, by the kind of array they are (see [`Kind`]).
pub(super) struct Buffers<'a> {
    pub(super) rows: &'a [Arc<Storage>],
    pub(super) columns: &'a [Arc<Storage>],
    pub(super) vectors: &'a [Arc<Storage>],
}

/// One launch of a plan's kernel, without the buffers and scalars it runs over: what a replay of the plan cache holds to run the
/// kernel again over the buffers of another evaluation of the same structure.
#[derive(Clone, Debug)]
pub(super) struct Launch {
    core: Arc<crate::kernel::KernelCore>,
    config: Config,
    n: u32,
    rows: u32,
    stages: usize,
}

impl Launch {
    /// Runs the kernel over `buffers` with the uniform `scalars`: the stored values and the buffer of each reduction's values.
    pub(super) fn run(&self, ctx: &Context, buffers: Buffers<'_>, scalars: &[u32]) -> Result<(Storage, Vec<Arc<Storage>>), Failure> {
        let total = u64::from(self.n) * u64::from(self.rows);
        let out = Storage::new(ctx, total as usize, ElemLayout::plain(4));
        let reds: Vec<Arc<Storage>> = (0..self.stages).map(|_| Arc::new(Storage::new(ctx, self.rows as usize, ElemLayout::plain(4)))).collect();
        let out_pin = out.pin(0)?;
        let red_pins = reds.iter().map(|red| red.pin(0)).collect::<Result<Vec<_>, _>>()?;
        let in_pins = buffers.rows.iter().map(|input| input.pin_single_read().map(|pin| (pin, input.byte_len()))).collect::<Result<Vec<_>, _>>()?;
        let col_pins = buffers.columns.iter().map(|input| input.pin_single_read().map(|pin| (pin, input.byte_len()))).collect::<Result<Vec<_>, _>>()?;
        let vec_pins = buffers.vectors.iter().map(|input| input.pin_single_read().map(|pin| (pin, input.byte_len()))).collect::<Result<Vec<_>, _>>()?;
        let mut words = Vec::with_capacity(2 + scalars.len());
        words.extend([self.n, self.rows]);
        words.extend_from_slice(scalars);
        let mut raw: Vec<RawArg<'_>> = Vec::with_capacity(2 + red_pins.len() + in_pins.len() + col_pins.len() + vec_pins.len());
        raw.push(RawArg::write(out_pin.buffer(), out.byte_len()));
        raw.extend(red_pins.iter().zip(&reds).map(|(pin, red)| RawArg::write(pin.buffer(), red.byte_len())));
        raw.extend(in_pins.iter().chain(&col_pins).chain(&vec_pins).map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes)));
        raw.push(RawArg::Uniform(bytemuck::cast_slice(&words)));
        let groups = self.rows.div_ceil(self.config.rows_per_group());
        let workgroups = crate::ops::fold_workgroups(ctx, groups)?;
        ctx.launch(&self.core, workgroups, [groups, 1, 1], &raw)?;
        ctx.jit().rownorm.launched();
        Ok((out, reds))
    }
}

/// Evaluates `node` as one row-resident kernel where it is a chain of reductions along the rows and an expression of their values, and
/// the device model says that is faster than the launches it has otherwise. `None`: nothing was launched.
pub(crate) fn try_evaluate(node: &Arc<Node>, args: &Args) -> Option<Result<Storage, Failure>> {
    let ctx = node.context();
    let mode = ctx.tuning().rownorm;
    if mode == RowNormMode::Off || !ctx.jit().policy.online() || ctx.recording_here() {
        return None;
    }
    if node.op().out_ty() != ElemTy::F32 || !ctx.jit().rownorm.seen() {
        return None;
    }
    let plan = Plan::build(node, args)?;
    let config = plan.config(ctx)?;
    let estimate = plan.estimate(ctx, config);
    let take = mode == RowNormMode::Force || estimate.resident_ns < estimate.launches_ns * (1.0 - model_margin(ctx.backend()));
    if ctx.jit().recording_decisions() {
        let (chosen, rival, own, other) = if take { ("row-resident", "launches", estimate.resident_ns, estimate.launches_ns) } else { ("launches", "row-resident", estimate.launches_ns, estimate.resident_ns) };
        let mut decision = Decision::new(node.name, node.location(), DecisionSite::ReducePlan, chosen).candidate(rival, Verdict::Estimate { ns: other });
        decision.estimate_ns = Some(own);
        ctx.jit().note_decision(decision);
    }
    if !take || (mode != RowNormMode::Force && !acquisition_pays(ctx, &plan, config, &estimate)) {
        return None;
    }
    let core = plan.kernel(ctx, config)?;
    let taken: Vec<Site> = plan.stages.iter().filter_map(|stage| site(&stage.structured)).collect();
    let result = plan.run(ctx, &core, config);
    if result.is_ok() {
        let mut sites = crate::gpu::lock(&ctx.jit().rownorm.sites);
        for site in taken {
            if sites.len() < MAX_SITES {
                sites.insert(site, true);
            }
        }
    }
    if result.is_ok() && ctx.jit().recording_decisions() {
        ctx.jit().claim_launches(node.name, node.location(), None);
    }
    Some(result)
}

/// Whether the program of rows can compute the expression `value` reduces (nothing else does a chain over the value: a reduction whose
/// operand the kernel cannot run is forced as it always was).
fn operand_runs(value: &Structured, n: u32, rows: u32) -> bool {
    let mut builder = Builder::new(n, rows);
    builder.node(value.operand(), None, Domain::Full, ElemTy::F32).is_some_and(|at| builder.plan.instrs[at as usize].varying)
}

/// [`operand_runs`] for the reduction of `site`; a site whose operand the kernel cannot run is not left pending again (the verdict is
/// the site's, as [`declined`]'s is, and costs no analysis of the operand after the first).
fn operand_runs_at(ctx: &Context, value: &Structured, site: Option<Site>, n: u32, rows: u32) -> bool {
    if operand_runs(value, n, rows) {
        return true;
    }
    if let Some(site) = site {
        let mut sites = crate::gpu::lock(&ctx.jit().rownorm.sites);
        if sites.len() < MAX_SITES {
            sites.insert(site, false);
        }
    }
    false
}

/// Whether a view that repeats the value of the unrecorded axis reduction `value` along the rows (`map`) leaves it pending, so that the
/// expression reading the view can run with it as one kernel (see [`try_evaluate`]).
pub(crate) fn wants_leaf(ctx: &Context, value: &Structured, map: &ViewMap) -> bool {
    let tuning = ctx.tuning();
    if tuning.rownorm == RowNormMode::Off || !ctx.jit().policy.online() || !value.is_axis() {
        return false;
    }
    let Some(geom) = value.geom() else { return false };
    let wanted = geom.stride == 1
        && geom.n >= 2
        && value.ty() == ElemTy::F32
        && value.failure().is_none()
        && matches!(classify(map, geom.n, geom.lines), Some(Reads::Row))
        && site(value).is_some_and(|site| crate::gpu::lock(&ctx.jit().rownorm.sites).get(&site) != Some(&false) && (tuning.rownorm == RowNormMode::Force || proceeds(ctx, site, geom.lines)))
        && operand_runs_at(ctx, value, site(value), geom.n, geom.lines);
    if wanted {
        ctx.jit().rownorm.note_seen();
        value.rownorm_wanted.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    wanted
}

#[cfg(test)]
mod plan_cache_tests;
#[cfg(test)]
mod tests;
