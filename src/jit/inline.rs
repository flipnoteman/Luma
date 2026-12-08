//! Lowering of a program that reads sub-programs through views and gathers into code that
//! computes every (expression, index) pair once.
//!
//! A [`FusedKey`] keeps the expression behind a view as a sub-program `sub{k}(i)` that is called
//! at the index of every read. Expressions read through nested views are then recomputed once
//! per path that reaches them: a flux read at two faces by a residual that two slices read
//! computes its operations four times. [`inline`] instead unfolds the sub-programs into one list
//! of instructions in which every instruction has a *context*, the index it is computed at, and
//! two instructions that are equal (same operation, operands, context) are one. Contexts are
//! canonical: a slice of a slice is one view, so the same cell reached on different paths is the
//! same context and its expression is computed once.
//!
//! The lowering is a pure function of the structure of the key (no nodes, no buffers), so it runs
//! only when a kernel is built or judged (see `JitState::judgement`). [`judge`] weighs the
//! lowered program against storing a sub-program that is read at several indices with the
//! device's [`CostModel`]: the estimated time of one kernel that recomputes it at every read
//! against two kernels, the first writing it once, the second reading it back. The instruction
//! cap only bounds the size of the generated code.
//!
//! Where several cells of a workgroup read the same expression through translation views (see
//! `jit::staging`), the lowered program has a third form: the expression is computed once per
//! cell of the workgroup's region into workgroup memory, and the reads of it stay in the
//! lowered programs as `Shift` instructions of `Ref::Sub` operands that the generated code
//! turns into workgroup loads ([`lower_staged`]). [`judge`] weighs that against the other two.

use std::sync::Arc;

use luma_core::DeviceParams;

use crate::gpu::hash::FxMap;
use crate::profile::SplitReason;
use crate::tuning::Tuning;

use super::cost::{kernel_ns_on, op_weight, BatchState, CostModel};
use super::k3::{self, Work};
use super::program::{shape_of, FusedKey, Instr, Ref, Tail};
use super::staging::{self, Staging};
use super::{Edge, Gen, Op, OpKind, ShiftKind, ViewMap};

/// How the index of a context derives from its parent's: the read index of one `Shift`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Ctx {
    pub(crate) parent: u32,
    pub(crate) kind: ShiftKind,
    /// Operands 1 and 2 of the shift, lowered (`Linear`: amount and total scalars; `Take`: the
    /// index value, read at the parent context; unused otherwise).
    pub(crate) args: [Ref; 2],
}

/// One instruction of the lowered program; instruction `n` defines `t{n}`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Flat {
    pub(crate) op: Op,
    /// `Ref::Tmp(n)` is lowered instruction `n`; `Ref::Input(k)` is input `k` read at the index
    /// of context `at` (operand 0 of a `Shift`: at the index of context `child`). `Ref::Sub(s)`
    /// is operand 0 of the reads of a sub-program that is staged in workgroup memory only.
    pub(crate) args: [Ref; 3],
    /// The context whose index this instruction is computed at (0: the element itself).
    pub(crate) at: u32,
    /// `Shift` instructions only: the context operand 0 is read at.
    pub(crate) child: u32,
}

/// Where an instruction of a lowered program is computed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Region {
    /// For every cell.
    Top,
    /// Only where the mask of the branching `Select` (the lowered instruction) holds.
    Taken(u32),
    /// Only where the mask of the branching `Select` does not hold.
    Skipped(u32),
}

/// A key written out at every index its sub-programs are read at.
#[derive(Clone, Debug)]
pub(crate) struct Inlined {
    /// `ctxs[0]` is a placeholder for the element itself.
    pub(crate) ctxs: Vec<Ctx>,
    pub(crate) instrs: Vec<Flat>,
    /// For every instruction of the main program `key.instrs`, the lowered instruction holding its value.
    pub(crate) main: Vec<u32>,
    /// Per lowered instruction, where it is computed (see [`branches`]).
    pub(crate) region: Vec<Region>,
    /// Per lowered instruction, whether it is a `Select` computed as `if`/`else`: operand 1 only
    /// where the mask holds, operand 2 only where it does not.
    pub(crate) branch: Vec<bool>,
    /// Per lowered instruction, for a `Select` computed as `if`/`else`, the last select of its
    /// group: the selects of one mask in one enclosing region (the fields of a record assigned
    /// over a region) are one `if` that assigns all their results, at the position of that last
    /// one, so that what their branches share is computed once and inside it (see [`branches`]).
    /// The instructions only the branches of the group use are in `Region::Taken(anchor)` and
    /// `Region::Skipped(anchor)`. Every other instruction, and a lone branch, holds its own index.
    pub(crate) group: Vec<u32>,
    /// The operations of the lowered program in f32-operation units (see [`op_weight`]) per
    /// element, those of a branch weighted by the share of elements that compute it.
    pub(crate) ops: f64,
    /// Per lowered instruction that reads a staged sub-program (see [`Staging`]), the offset
    /// of the cell it reads from the cell of its program (the starts of the translation views
    /// on the way, and of the read itself), which the source bakes in. Empty when the offsets
    /// are still in the views (the key is not [parameterized](super::params::apply_staging)).
    pub(crate) staged_reads: Vec<Option<[i32; 2]>>,
}

/// Lowered programs are equal when the code generated from them is: `ops` only weighs them.
impl PartialEq for Inlined {
    fn eq(&self, other: &Self) -> bool {
        self.ctxs == other.ctxs
            && self.instrs == other.instrs
            && self.main == other.main
            && self.region == other.region
            && self.branch == other.branch
            && self.group == other.group
            && self.staged_reads == other.staged_reads
    }
}

impl Eq for Inlined {}

impl std::hash::Hash for Inlined {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.ctxs.hash(state);
        self.instrs.hash(state);
        self.main.hash(state);
        self.region.hash(state);
        self.branch.hash(state);
        self.group.hash(state);
        self.staged_reads.hash(state);
    }
}

/// Staged sub-programs of one level over the same region, lowered together: they run in one loop
/// and an instruction that several of them compute (the wave speeds the four fields of a flux
/// share) is one instruction.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct StagedGroup {
    /// Indices into [`Staging::subs`] of the sub-programs of the group.
    pub(crate) members: Vec<usize>,
    /// Per member, the lowered instruction holding its value.
    pub(crate) values: Vec<u32>,
    pub(crate) body: Inlined,
}

/// A key lowered for a workgroup-staged kernel: the main program and the staged sub-programs
/// in groups (in the order of [`Staging::subs`]), each lowered at its own cell.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct StagedPrograms {
    pub(crate) main: Inlined,
    pub(crate) groups: Vec<StagedGroup>,
}

impl StagedPrograms {
    /// The main program and the bodies of the groups.
    pub(crate) fn bodies(&self) -> impl Iterator<Item = &Inlined> {
        std::iter::once(&self.main).chain(self.groups.iter().map(|group| &group.body))
    }
}

impl Inlined {
    /// How far the cell of context `c` is from the cell of the program: the starts of the
    /// translation views on the way (what `staging` lets a staged read be through).
    pub(crate) fn translation(&self, mut c: u32) -> [i32; 2] {
        let mut offset = [0, 0];
        while c != 0 {
            let Some(ctx) = self.ctxs.get(c as usize) else {
                break;
            };
            if let ShiftKind::View { map, .. } = ctx.kind {
                offset[0] += map.axes[0].start;
                offset[1] += map.axes[1].start;
            }
            c = ctx.parent;
        }
        offset
    }

    /// The [`Inlined::staged_reads`] of this program under `staging`, from its views.
    pub(crate) fn staged_offsets(&self, staging: &Staging) -> Vec<Option<[i32; 2]>> {
        self.instrs
            .iter()
            .map(|flat| match (flat.op.kind, flat.args[0]) {
                (OpKind::Shift(ShiftKind::View { map, .. }), Ref::Sub(s))
                    if staging.find(s).is_some() =>
                {
                    let base = self.translation(flat.at);
                    Some([map.axes[0].start + base[0], map.axes[1].start + base[1]])
                }
                _ => None,
            })
            .collect()
    }
}

/// How a kernel's source is generated from its key.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Lowered {
    /// Sub-programs written out at every index they are read at.
    Plain(Inlined),
    /// Some sub-programs staged in workgroup memory (the key's `staging`).
    Staged(StagedPrograms),
}

/// What [`inline`] found.
#[derive(Debug)]
pub(crate) enum Verdict {
    Fits(Inlined),
    /// The lowered program has more instructions than allowed; evaluating sub-program `sub` first
    /// (reading its buffer instead of recomputing it) is what saves the most.
    TooBig { sub: u32, instructions: usize },
}

struct Lowering<'a> {
    subs: &'a [Vec<Instr>],
    /// Per sub-program, whether it is staged in workgroup memory: its reads are not unfolded.
    staged: &'a [bool],
    cap: usize,
    ctxs: Vec<Ctx>,
    context_ids: FxMap<(u32, ShiftKind, [Ref; 2]), u32>,
    instrs: Vec<Flat>,
    numbered: FxMap<(Op, [Ref; 3], u32, u32), u32>,
    /// The instruction holding the value of sub-program `s` at context `c`.
    instances: FxMap<(u32, u32), u32>,
    /// Per sub-program, at how many contexts it was lowered.
    count: Vec<u32>,
    /// Set once more than `cap` instructions exist: nothing is lowered any further.
    over: bool,
}

impl<'a> Lowering<'a> {
    fn new(subs: &'a [Vec<Instr>], staged: &'a [bool], cap: usize) -> Lowering<'a> {
        let placeholder = Ctx { parent: 0, kind: ShiftKind::Dims { dims: [1; 4], shifts: [0; 4] }, args: [Ref::Unused; 2] };
        Lowering {
            subs,
            staged,
            cap,
            ctxs: vec![placeholder],
            context_ids: FxMap::default(),
            instrs: Vec::new(),
            numbered: FxMap::default(),
            instances: FxMap::default(),
            count: vec![0; subs.len()],
            over: false,
        }
    }

    /// The lowered program once `main` (the values of the program's instructions) is known and
    /// `roots` (lowered instructions the code after it reads) are chosen. A read of a staged
    /// sub-program counts as 2 operations: an index and a workgroup load.
    fn finish(self, main: Vec<u32>, roots: Vec<u32>, cost: &CostModel) -> Inlined {
        let staged_reads = self.staged.iter().any(|&staged| staged);
        let found = branches(&self.instrs, &self.ctxs, &roots, cost, staged_reads);
        Inlined {
            ctxs: self.ctxs,
            instrs: self.instrs,
            main,
            region: found.region,
            branch: found.branch,
            group: found.group,
            ops: found.ops,
            staged_reads: Vec::new(),
        }
    }
}

/// The weight of a lowered instruction in f32-operation units; with `staged_reads`, a read of a
/// sub-program (staged in workgroup memory) is an index and a workgroup load.
fn flat_weight(flat: &Flat, cost: &CostModel, staged_reads: bool) -> f64 {
    if staged_reads && matches!(flat.args[0], Ref::Sub(_)) { 2.0 } else { op_weight(&flat.op, cost) }
}

/// What the least a branch must save, in f32-operation units per element that reaches the `Select`
/// (the branch itself costs about that much to every one of them), for it to be computed as
/// `if`/`else`.
const BRANCH_GAIN: f64 = 8.0;

/// What not reading an input saves, in the same units: a read from memory costs far more than an
/// arithmetic operation in a kernel that is bound by memory, which the weights of arithmetic do
/// not show.
const INPUT_READ: f64 = 24.0;

/// The result of [`branches`].
struct Branches {
    region: Vec<Region>,
    branch: Vec<bool>,
    group: Vec<u32>,
    ops: f64,
}

/// The share of the elements that reach a `Select` whose mask is not shown to cover any
/// particular part of the destination: nothing in the program says how much it is, so a half.
const UNKNOWN_SHARE: f64 = 0.5;

/// The share of the elements of a program that a `Select` takes its operand 1 at, as far as its
/// operand shows: the part of the destination a clamped view of a smaller array covers (a region
/// assigned into an array: the right-hand side read at the coordinates of the whole array).
/// `None` when the operand shows nothing: a scalar (a constant assigned to a region), or no view
/// between the select and the operand.
///
/// The view is the first one between the select's own context and the operand. An operand
/// computed from a pending expression sits in it (`at`); an evaluated buffer is read through it
/// by a shift, which sits in the select's context and reads at the view (`child`).
fn taken_share(flats: &[Flat], ctxs: &[Ctx], select: &Flat) -> Option<f64> {
    let cells = |dims: [u32; 4]| dims.iter().map(|&d| f64::from(d)).product::<f64>();
    let Ref::Tmp(value) = select.args[1] else { return None };
    let taken = flats.get(value as usize)?;
    let mut ancestors = vec![select.at];
    while let Some(&last) = ancestors.last()
        && last != 0
    {
        ancestors.push(ctxs.get(last as usize)?.parent);
    }
    let mut at = if matches!(taken.op.kind, OpKind::Shift(_)) && ancestors.contains(&taken.at) { taken.child } else { taken.at };
    let ctx = loop {
        if ancestors.contains(&at) {
            return None;
        }
        let ctx = ctxs.get(at as usize)?;
        if ancestors.contains(&ctx.parent) {
            break ctx;
        }
        at = ctx.parent;
    };
    let ShiftKind::View { map, .. } = ctx.kind else { return None };
    Some(if cells(map.out) == 0.0 { 1.0 } else { (cells(map.src) / cells(map.out)).clamp(1.0 / 4096.0, 1.0) })
}

/// Finds the selects of a lowered program that are better computed as `if`/`else` than as a
/// `select` of two values computed for every element, and what runs where.
///
/// A select qualifies if its mask depends on the coordinates only (generated ranges and the
/// scalars they are compared with: the elements that take a branch are neighbours, so a
/// warp mostly takes one) and the instructions only one of its branches reads (and that no
/// branch outside it, no context, no stored value reads) are worth at least [`BRANCH_GAIN`]
/// operations per element that reaches the select (the join of many parts is a chain of nested
/// selects: each is judged by the elements that get to it, not by all of them). Those
/// instructions are computed inside the branch. The weighted operation count of the program counts
/// them by the share of elements that take it.
///
/// Selects of one mask in one enclosing region are one group (see [`Inlined::group`]): the
/// fields of a record assigned over a region all select between their right-hand side and
/// their old value by the same mask, and what the right-hand sides share is computed only where
/// the mask holds, once. The group is one branch: the instructions only its selects' branches
/// use are in its two regions and the gain is that of all of them together. A select is
/// left out of a group when another instruction reads its result before the group's last select
/// (the `if` assigns every result at the last one's position, so the branches could not read
/// it), or when its region is another than that of the others.
fn branches(flats: &[Flat], ctxs: &[Ctx], roots: &[u32], cost: &CostModel, staged_reads: bool) -> Branches {
    let n = flats.len();
    if !flats.iter().any(|flat| matches!(flat.op.kind, OpKind::Select)) {
        let ops = flats.iter().map(|flat| flat_weight(flat, cost, staged_reads)).sum();
        return Branches { region: vec![Region::Top; n], branch: vec![false; n], group: (0..n as u32).collect(), ops };
    }
    // Values that depend on the coordinates and scalars only.
    let mut coordinates = vec![false; n];
    for (at, flat) in flats.iter().enumerate() {
        coordinates[at] = match flat.op.kind {
            OpKind::Generate(Gen::Index | Gen::RangePow2 | Gen::RangeConst { .. } | Gen::ParamRange { .. }) => true,
            OpKind::Unary(_) | OpKind::Binary(_) | OpKind::Compare(_) | OpKind::Classify(_) | OpKind::Cast(_) | OpKind::Clamp | OpKind::Select | OpKind::Call { .. } => {
                flat.args.iter().take(flat.op.kind.arity()).all(|arg| match *arg {
                    Ref::Tmp(t) => coordinates.get(t as usize).copied().unwrap_or(false),
                    Ref::Scalar(_) | Ref::Unused => true,
                    _ => false,
                })
            }
            _ => false,
        };
    }
    let mut branch: Vec<bool> = flats
        .iter()
        .map(|flat| {
            matches!(flat.op.kind, OpKind::Select)
                && matches!(flat.args[0], Ref::Tmp(mask) if coordinates.get(mask as usize).copied().unwrap_or(false))
                && (matches!(flat.args[1], Ref::Tmp(_) | Ref::Input(_)) || matches!(flat.args[2], Ref::Tmp(_) | Ref::Input(_)))
        })
        .collect();
    if !branch.iter().any(|&b| b) {
        let ops = flats.iter().map(|flat| flat_weight(flat, cost, staged_reads)).sum();
        return Branches { region: vec![Region::Top; n], branch, group: (0..n as u32).collect(), ops };
    }
    let weight: Vec<f64> = flats.iter().map(|flat| flat_weight(flat, cost, staged_reads)).collect();
    let mut users: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n];
    let mut pinned = vec![false; n];
    // Results a context reads: its index is declared where it is first used, which for a result
    // that is assigned at the end of a group may be before it.
    let mut read_by_context = vec![false; n];
    for (at, flat) in flats.iter().enumerate() {
        for (slot, arg) in flat.args.iter().enumerate() {
            if let Ref::Tmp(t) = *arg
                && let Some(list) = users.get_mut(t as usize)
            {
                list.push((at as u32, slot));
            }
        }
    }
    for ctx in ctxs {
        for arg in ctx.args {
            if let Ref::Tmp(t) = arg
                && let (Some(flag), Some(read)) = (pinned.get_mut(t as usize), read_by_context.get_mut(t as usize))
            {
                *flag = true;
                *read = true;
            }
        }
    }
    for &root in roots {
        if let Some(flag) = pinned.get_mut(root as usize) {
            *flag = true;
        }
    }
    // The share each select takes its operand 1 at: that of its mask, so what any select of the
    // mask shows (a record's fields over one region: some assign a scalar, some an array) is
    // used for all of them.
    let mask_of = |flat: &Flat| (flat.args[0], flat.at);
    let shown: Vec<Option<f64>> = flats.iter().map(|flat| if matches!(flat.op.kind, OpKind::Select) { taken_share(flats, ctxs, flat) } else { None }).collect();
    let mut shown_by_mask: FxMap<(Ref, u32), f64> = FxMap::default();
    for (flat, &found) in flats.iter().zip(&shown) {
        if let Some(found) = found {
            shown_by_mask.entry(mask_of(flat)).or_insert(found);
        }
    }
    let share: Vec<f64> = flats
        .iter()
        .zip(&shown)
        .map(|(flat, &found)| {
            if matches!(flat.op.kind, OpKind::Select) { found.or_else(|| shown_by_mask.get(&mask_of(flat)).copied()).unwrap_or(UNKNOWN_SHARE) } else { 1.0 }
        })
        .collect();
    // The groups: the branching selects of one mask at one context, each led by (`group` holds)
    // its last select; the ones another instruction reads before then stay alone.
    let mut group: Vec<u32> = (0..n as u32).collect();
    let mut by_mask: FxMap<(Ref, u32), Vec<usize>> = FxMap::default();
    for (s, flat) in flats.iter().enumerate() {
        if branch[s] && !read_by_context[s] {
            by_mask.entry(mask_of(flat)).or_default().push(s);
        }
    }
    for members in by_mask.values() {
        let Some(&anchor) = members.last() else { continue };
        for &m in members {
            group[m] = anchor as u32;
        }
    }
    let mut region = vec![Region::Top; n];
    let mut chance = vec![1.0f64; n];
    let mut saved = vec![0.0f64; n];
    loop {
        // The region of every instruction: the innermost one that holds all its uses.
        region.fill(Region::Top);
        let parent = |region: &[Region], r: Region| match r {
            Region::Top => Region::Top,
            Region::Taken(s) | Region::Skipped(s) => region[s as usize],
        };
        let depth = |region: &[Region], mut r: Region| {
            let mut d = 0;
            while r != Region::Top {
                r = parent(region, r);
                d += 1;
            }
            d
        };
        for x in (0..n).rev() {
            if pinned[x] || users[x].is_empty() {
                continue;
            }
            let mut joint: Option<Region> = None;
            for &(user, slot) in &users[x] {
                let u = user as usize;
                let used_in = match (branch[u], slot) {
                    (true, 1) => Region::Taken(group[u]),
                    (true, 2) => Region::Skipped(group[u]),
                    _ => region[u],
                };
                joint = Some(match joint {
                    None => used_in,
                    Some(mut a) => {
                        let mut b = used_in;
                        let (mut da, mut db) = (depth(&region, a), depth(&region, b));
                        while a != b {
                            if da >= db {
                                a = parent(&region, a);
                                da -= 1;
                            } else {
                                b = parent(&region, b);
                                db -= 1;
                            }
                        }
                        a
                    }
                });
            }
            region[x] = joint.unwrap_or(Region::Top);
        }
        // The selects of a group are one `if` in one enclosing region: those whose results are
        // used in another leave it (each set that shares a region stays a group), and the
        // regions are found again.
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n];
        for s in 0..n {
            if branch[s] {
                lists[group[s] as usize].push(s as u32);
            }
        }
        // The `if` of a group assigns the results of its selects at its last one. A select
        // leaves it when another instruction that is not after that reads its result: only a
        // read in the arm of another select, whose region the select is in, comes after (the
        // arm is assigned once the region is computed).
        let mut split = false;
        for members in lists.iter().filter(|members| members.len() > 1) {
            let anchor = members.last().map_or(0, |&last| last as usize);
            for &m in members.iter().take(members.len() - 1) {
                let m = m as usize;
                let read_after = users[m].iter().all(|&(user, slot)| {
                    let u = user as usize;
                    u > anchor
                        || (branch[u]
                            && match slot {
                                1 => region[m] == Region::Taken(group[u]),
                                2 => region[m] == Region::Skipped(group[u]),
                                _ => false,
                            })
                });
                if !read_after {
                    group[m] = m as u32;
                    split = true;
                }
            }
        }
        if split {
            continue;
        }
        for members in lists.iter().filter(|members| members.len() > 1) {
            let mut parts: Vec<(Region, Vec<u32>)> = Vec::new();
            for &m in members {
                match parts.iter_mut().find(|(r, _)| *r == region[m as usize]) {
                    Some((_, part)) => part.push(m),
                    None => parts.push((region[m as usize], vec![m])),
                }
            }
            if parts.len() > 1 {
                split = true;
                for (_, part) in &parts {
                    let anchor = part.last().copied().unwrap_or(0);
                    for &m in part {
                        group[m as usize] = anchor;
                    }
                }
            }
        }
        if split {
            continue;
        }
        // The share of the elements that compute each region.
        let region_chance = |chance: &[f64], r: Region| match r {
            Region::Top => 1.0,
            Region::Taken(s) => chance[s as usize] * share[s as usize],
            Region::Skipped(s) => chance[s as usize] * (1.0 - share[s as usize]),
        };
        // Selects come after their branches: an enclosing select has the higher index.
        for x in (0..n).rev() {
            chance[x] = region_chance(&chance, region[x]);
        }
        // What each branch saves: the work of the instructions it computes, run by every
        // element that reaches the select instead of the share that takes the branch.
        saved.fill(0.0);
        for x in 0..n {
            let mut r = region[x];
            while r != Region::Top {
                let (s, here) = match r {
                    Region::Taken(s) => (s as usize, share[s as usize]),
                    Region::Skipped(s) => (s as usize, 1.0 - share[s as usize]),
                    Region::Top => break,
                };
                if here > 0.0 {
                    saved[s] += weight[x] * chance[x] * (1.0 - here) / here;
                }
                r = parent(&region, r);
            }
        }
        // An operand that is an input is read inside its branch: the elements that do not take it
        // do not read it (a triangle of a matrix reads half of it).
        for (m, flat) in flats.iter().enumerate() {
            if !branch[m] {
                continue;
            }
            let at = group[m] as usize;
            for (slot, here) in [(1, share[m]), (2, 1.0 - share[m])] {
                if matches!(flat.args[slot], Ref::Input(_)) {
                    saved[at] += INPUT_READ * chance[m] * (1.0 - here);
                }
            }
        }
        let mut dropped = false;
        for (anchor, members) in lists.iter().enumerate() {
            if !members.is_empty() && saved[anchor] < BRANCH_GAIN * chance[anchor] {
                for &m in members {
                    branch[m as usize] = false;
                    group[m as usize] = m;
                }
                dropped = true;
            }
        }
        if !dropped {
            let ops = (0..n).map(|x| weight[x] * chance[x]).sum();
            return Branches { region, branch, group, ops };
        }
    }
}

impl Lowering<'_> {
    /// Appends `flat`, or finds the equal instruction that exists already.
    fn push(&mut self, flat: Flat) -> u32 {
        let key = (flat.op, flat.args, flat.at, flat.child);
        if let Some(&found) = self.numbered.get(&key) {
            return found;
        }
        let at = u32::try_from(self.instrs.len()).unwrap_or(u32::MAX);
        self.instrs.push(flat);
        self.numbered.insert(key, at);
        self.over |= self.instrs.len() > self.cap;
        at
    }

    /// The context of a shift of kind `kind` (operands `args`) read at context `parent`. A view
    /// read in a context that is a view without edge handling is one view of both, with the edge
    /// handling of the later one: the context's coordinates are inside its source, so the later
    /// view sees the same unclipped coordinates either way. Reads of one element through
    /// different paths are then one context. A shift by nothing is its parent.
    fn context(&mut self, mut parent: u32, mut kind: ShiftKind, args: [Ref; 2]) -> u32 {
        match kind {
            ShiftKind::View { mut map, edge } => {
                while parent != 0
                    && let Some(&Ctx { parent: grand, kind: ShiftKind::View { map: outer, edge: Edge::None }, .. }) = self.ctxs.get(parent as usize)
                    && outer.src == map.out
                {
                    let composed = map.then(&outer);
                    if !composed.fits() {
                        break;
                    }
                    (map, parent) = (composed, grand);
                }
                if edge == Edge::None && map == ViewMap::identity(map.src) {
                    return parent;
                }
                kind = ShiftKind::View { map, edge };
            }
            ShiftKind::Dims { shifts: [0, 0, 0, 0], .. } => return parent,
            _ => {}
        }
        let key = (parent, kind, args);
        if let Some(&found) = self.context_ids.get(&key) {
            return found;
        }
        let id = u32::try_from(self.ctxs.len()).unwrap_or(u32::MAX);
        self.ctxs.push(Ctx { parent, kind, args });
        self.context_ids.insert(key, id);
        id
    }

    /// The value of sub-program `s` at context `ctx`, lowered once per pair.
    fn instance(&mut self, s: u32, ctx: u32) -> u32 {
        if let Some(&found) = self.instances.get(&(s, ctx)) {
            return found;
        }
        let subs = self.subs;
        let Some(program) = subs.get(s as usize) else { return 0 };
        if let Some(count) = self.count.get_mut(s as usize) {
            *count += 1;
        }
        let value = self.lower(program, ctx).last().copied().unwrap_or(0);
        self.instances.insert((s, ctx), value);
        value
    }

    /// Lowers `program` computed at context `ctx`: for every local `t{k}`, the lowered
    /// instruction holding its value.
    fn lower(&mut self, program: &[Instr], ctx: u32) -> Vec<u32> {
        let mut local: Vec<u32> = Vec::with_capacity(program.len());
        for instr in program {
            if self.over {
                local.push(0);
                continue;
            }
            let rewrite = |reference: Ref, local: &[u32]| match reference {
                Ref::Tmp(j) => Ref::Tmp(local.get(j as usize).copied().unwrap_or(0)),
                other => other,
            };
            let args = instr.args.map(|reference| rewrite(reference, &local));
            let value = match instr.op.kind {
                OpKind::Shift(kind) => {
                    let [source, b, c] = [instr.args[0], args[1], args[2]];
                    if let Ref::Sub(s) = source
                        && self.staged.get(s as usize).copied().unwrap_or(false)
                    {
                        // Read from workgroup memory at the cell the context stands for (a
                        // translation of the cell of the program, see `staging`): equal reads
                        // are one instruction.
                        let flat = Flat { op: instr.op, args: [source, b, Ref::Unused], at: ctx, child: 0 };
                        let value = self.push(flat);
                        local.push(value);
                        continue;
                    }
                    let context_args = match kind {
                        ShiftKind::Linear => [b, c],
                        ShiftKind::Take { .. } | ShiftKind::ParamTake { .. } => [b, Ref::Unused],
                        ShiftKind::View { .. } | ShiftKind::ParamView { .. } | ShiftKind::Dims { .. } | ShiftKind::ParamDims { .. } => [Ref::Unused; 2],
                    };
                    let child = self.context(ctx, kind, context_args);
                    match source {
                        Ref::Sub(s) => {
                            let value = self.instance(s, child);
                            if matches!(kind, ShiftKind::View { edge: Edge::Fill, .. }) {
                                self.push(Flat { op: instr.op, args: [Ref::Tmp(value), b, Ref::Unused], at: ctx, child })
                            } else {
                                value
                            }
                        }
                        other => self.push(Flat { op: instr.op, args: [rewrite(other, &local), b, c], at: ctx, child }),
                    }
                }
                _ => self.push(Flat { op: instr.op, args, at: ctx, child: 0 }),
            };
            local.push(value);
        }
        local
    }
}

/// The lowered instructions the code around the main program of `key` reads: what it stores,
/// scatters or reduces. `main` holds the lowered instruction of every program instruction.
fn key_roots(key: &FusedKey, main: &[u32]) -> Vec<u32> {
    let value = |at: u32| main.get(at as usize).copied();
    match key.tail {
        Tail::Store
        | Tail::StoreMapped(_)
        | Tail::ParamStoreMapped { .. }
        | Tail::Stack { .. }
        | Tail::ParamStack { .. }
        | Tail::Matmul { .. }
        | Tail::Radix(_)
        | Tail::Solve(_) => key.outputs.iter().filter_map(|&at| value(at)).collect(),
        Tail::Scatter { .. } | Tail::ParamScatter { .. } | Tail::ScatterAdd { .. } => key
            .outputs
            .iter()
            .take(2)
            .filter_map(|&at| value(at))
            .collect(),
        Tail::Reduce(ops) => {
            if key.outputs.len() > 1 || ops.roots().is_some() {
                key.outputs.iter().filter_map(|&at| value(at)).collect()
            } else {
                main.last().copied().into_iter().collect()
            }
        }
        Tail::AxisReduce(pass) => {
            if pass.ops.roots().is_some() {
                key.outputs.iter().filter_map(|&at| value(at)).collect()
            } else {
                main.last().copied().into_iter().collect()
            }
        }
    }
}

/// Lowers `key` (main program at context 0), giving up once more than `cap` instructions exist.
pub(crate) fn inline(key: &FusedKey, cap: usize, cost: &CostModel) -> Verdict {
    let mut lowering = Lowering::new(&key.subs, &[], cap);
    let main = lowering.lower(&key.instrs, 0);
    if lowering.over {
        // Saves the most: the sub-program whose extra instances cost the most instructions;
        // without any, the longest.
        let sub = (0..key.subs.len())
            .max_by_key(|&s| {
                let length = key.subs[s].len() as u64;
                (u64::from(lowering.count[s].saturating_sub(1)) * length, length)
            })
            .unwrap_or(0);
        return Verdict::TooBig { sub: u32::try_from(sub).unwrap_or(u32::MAX), instructions: lowering.instrs.len() };
    }
    let roots = key_roots(key, &main);
    Verdict::Fits(lowering.finish(main, roots, cost))
}

/// Lowers `program` at its own cell (context 0), with the sub-programs `staged` left as reads
/// from workgroup memory. `roots` picks the lowered instructions the code after it reads from the
/// lowered instruction of each of the program's. `None` if more than `cap` instructions result.
fn lower_program(
    subs: &[Vec<Instr>],
    program: &[Instr],
    staged: &[bool],
    cap: usize,
    cost: &CostModel,
    roots: impl FnOnce(&[u32]) -> Vec<u32>,
) -> Option<Inlined> {
    let mut lowering = Lowering::new(subs, staged, cap);
    let main = lowering.lower(program, 0);
    if lowering.over {
        return None;
    }
    let roots = roots(&main);
    Some(lowering.finish(main, roots, cost))
}

/// Lowers the sub-programs of `members` (entries of `staging`) together at their own cell, with the
/// reads of staged sub-programs left for workgroup memory. `None` past `cap` instructions.
fn lower_group(key: &FusedKey, staging: &Staging, staged: &[bool], members: &[usize], cap: usize, cost: &CostModel) -> Option<StagedGroup> {
    let mut lowering = Lowering::new(&key.subs, staged, cap);
    let mut values = Vec::with_capacity(members.len());
    for &member in members {
        let program = key.subs.get(staging.subs.get(member)?.sub as usize)?;
        values.push(lowering.lower(program, 0).last().copied().unwrap_or(0));
    }
    if lowering.over {
        return None;
    }
    let body = lowering.finish(Vec::new(), values.clone(), cost);
    Some(StagedGroup { members: members.to_vec(), values, body })
}

/// Lowers the main program of `key` and every sub-program `staging` stages, each at its own
/// cell, with the reads of staged sub-programs left for workgroup memory. The sub-programs of
/// one level over the same region are lowered together (see [`StagedGroup`]), apart if together
/// they have more than `cap` instructions. `None` if any program has more than `cap`.
pub(crate) fn lower_staged(key: &FusedKey, staging: &Staging, cap: usize, cost: &CostModel) -> Option<StagedPrograms> {
    let mut staged = vec![false; key.subs.len()];
    for entry in &staging.subs {
        *staged.get_mut(entry.sub as usize)? = true;
    }
    let main = lower_program(&key.subs, &key.instrs, &staged, cap, cost, |main| key_roots(key, main))?;
    let mut groups = Vec::new();
    for level in staging.levels.windows(2) {
        let mut by_region: Vec<Vec<usize>> = Vec::new();
        for member in level[0] as usize..level[1] as usize {
            let own = staging.subs.get(member)?;
            match by_region.iter_mut().find(|found| staging.subs.get(found[0]).is_some_and(|first| (first.dims, first.lo, first.hi) == (own.dims, own.lo, own.hi))) {
                Some(found) => found.push(member),
                None => by_region.push(vec![member]),
            }
        }
        for members in by_region {
            match lower_group(key, staging, &staged, &members, cap, cost) {
                Some(group) => groups.push(group),
                None => {
                    for &member in &members {
                        groups.push(lower_group(key, staging, &staged, &[member], cap, cost)?);
                    }
                }
            }
        }
    }
    Some(StagedPrograms { main, groups })
}

/// What [`judge`] decided.
#[derive(Debug)]
pub(crate) enum Judgement {
    /// Run the program as one kernel: lowered by [`inline`], or by [`lower_staged`] if `staging`
    /// is set (it becomes the `staging` of the key).
    Run { staging: Option<Staging> },
    /// Evaluate the sub-programs `subs` first, together (the kernel then reads their buffers),
    /// and flatten again.
    Materialise { subs: Vec<u32>, reason: SplitReason },
}

/// The estimated times [`judge`] compared, in nanoseconds.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))] // only tests read them (as the text of the judgement)
pub(crate) struct Estimates {
    /// Whether the cost model had what it needed to challenge the staging choice, or has nothing to challenge: false only where a
    /// program with a staged kernel was judged without the per-invocation work of one of its two kernels (see [`StageDevice`]).
    pub(crate) modelled: bool,
    /// One kernel running the lowered program (infinite if it exceeds the cap).
    pub(crate) inline_ns: f64,
    /// The best way of evaluating one sub-program first, with its two kernels' time.
    pub(crate) best_sub: Option<(u32, f64)>,
    /// One kernel staging the sub-programs read at several offsets in workgroup memory.
    pub(crate) staged_ns: Option<f64>,
}

/// Bytes per element of the distinct inputs among the operands `refs` read.
fn input_bytes(key: &FusedKey, refs: impl Iterator<Item = Ref>) -> f64 {
    let mut seen = vec![false; key.input_tys.len()];
    let mut bytes = 0.0;
    for reference in refs {
        if let Ref::Input(k) = reference
            && let Some(slot) = seen.get_mut(k as usize)
            && !*slot
        {
            *slot = true;
            bytes += key.input_tys[k as usize].traffic();
        }
    }
    bytes
}

/// Bytes per element the program writes: every output of a store, the value of a scatter,
/// nothing for a reduction (its partial sums are negligible).
fn output_bytes(key: &FusedKey) -> f64 {
    let bytes = |index: &u32| {
        key.instrs
            .get(*index as usize)
            .map_or(0.0, |instr| instr.op.out_ty().traffic())
    };
    match key.tail {
        Tail::Store
        | Tail::StoreMapped(_)
        | Tail::ParamStoreMapped { .. }
        | Tail::Stack { .. }
        | Tail::ParamStack { .. } => key.outputs.iter().map(bytes).sum(),
        Tail::Scatter { .. } | Tail::ParamScatter { .. } | Tail::ScatterAdd { .. } => {
            key.outputs.first().map_or(0.0, bytes)
        }
        Tail::Reduce(_)
        | Tail::Matmul { .. }
        | Tail::AxisReduce(_)
        | Tail::Radix(_)
        | Tail::Solve(_) => 0.0,
    }
}

/// The number of elements of sub-program `s`, from the first shift that reads it (`len`, the
/// elements of the kernel, for a flat circular shift).
fn sub_len(key: &FusedKey, s: u32, len: usize) -> f64 {
    for instr in key.instrs.iter().chain(key.subs.iter().flatten()) {
        if let OpKind::Shift(kind) = instr.op.kind
            && instr.args[0] == Ref::Sub(s)
        {
            return match kind {
                ShiftKind::View { map, .. } => map.src.iter().map(|&d| f64::from(d)).product(),
                ShiftKind::Take { len } => f64::from(len),
                ShiftKind::ParamView { .. } | ShiftKind::ParamTake { .. } | ShiftKind::ParamDims { .. } => len as f64,
                ShiftKind::Dims { dims, .. } => dims.iter().map(|&d| f64::from(d)).product(),
                ShiftKind::Linear => len as f64,
            };
        }
    }
    len as f64
}

/// The workgroup staging of `key` and its lowered programs, if it has one within `cap`
/// instructions per program.
fn stage(key: &FusedKey, cap: usize, cost: &CostModel, tuning: &Tuning) -> Option<(Staging, StagedPrograms)> {
    let found = staging::candidates(key)?;
    // A staged value is a register value, one word of workgroup memory for a `bool` too.
    let bytes = |s: u32| key.subs.get(s as usize).and_then(|program| program.last()).map_or(4, |instr| instr.op.out_ty().stride());
    let staging = staging::plan(&found, tuning, bytes)?;
    let programs = lower_staged(key, &staging, cap, cost)?;
    Some((staging, programs))
}

/// The bytes the `take`s of `bodies` read from `elements` cells (one element per access: random reads), and the bytes of the inputs they
/// read, counted once each.
fn gather_bytes<'a>(key: &FusedKey, bodies: impl Iterator<Item = &'a Inlined>, elements: f64) -> (f64, f64) {
    let mut accesses = 0.0;
    let mut inputs: Vec<u32> = Vec::new();
    for body in bodies {
        for flat in &body.instrs {
            if let (OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }), Ref::Input(k)) = (flat.op.kind, flat.args[0]) {
                accesses += key.input_tys.get(k as usize).map_or(0.0, |ty| ty.traffic());
                if !inputs.contains(&k) {
                    inputs.push(k);
                }
            }
        }
    }
    (elements * accesses, elements * inputs.iter().map(|&k| key.input_tys.get(k as usize).map_or(0.0, |ty| ty.traffic())).sum::<f64>())
}

/// What one kernel running `programs` as `staging` lays them out over `elements` output cells moves and computes: the main program at
/// every cell, a staged sub-program at every cell of its region rounded up to whole rounds of the workgroup (and a store and a load of
/// the value, counted as 4 operations).
fn staged_work(key: &FusedKey, staging: &Staging, programs: &StagedPrograms, elements: f64) -> Work {
    let all = programs.bodies();
    let reads = all.flat_map(|lowered| lowered.instrs.iter().flat_map(|flat| flat.args).chain(lowered.ctxs.iter().flat_map(|ctx| ctx.args)));
    let read_bytes = elements * input_bytes(key, reads);
    let io_bytes = read_bytes + elements * output_bytes(key);
    let (gbytes, gin) = gather_bytes(key, programs.bodies(), elements);
    // The workgroup computes the region in rounds of one cell per invocation, and a round costs
    // the same however few invocations have a cell left in it: a region of 272 cells over 256
    // invocations is two rounds, not 1.06. Every workgroup of the launch does the whole of it.
    let per_tile: f64 = programs
        .groups
        .iter()
        .filter_map(|group| {
            let cells = staging.subs.get(*group.members.first()?)?.cells();
            let workgroup = f64::from(super::stencil::WORKGROUP);
            let computed = (f64::from(cells) / workgroup).ceil() * workgroup;
            Some(computed * (group.body.ops + 4.0 * group.members.len() as f64))
        })
        .sum();
    let staged_ops = f64::from(staging.tiles()) * per_tile;
    Work { elements, bytes: io_bytes, rbytes: read_bytes, gbytes, gin, onchip: 0.0, ops: programs.main.ops * elements + staged_ops, groups: f64::from(staging.tiles()), threads: f64::from(super::stencil::WORKGROUP), uniform: true }
}

/// The estimated time of the kernel [`staged_work`] describes.
fn staged_time(key: &FusedKey, staging: &Staging, programs: &StagedPrograms, elements: f64, cost: &CostModel) -> f64 {
    let work = staged_work(key, staging, programs, elements);
    kernel_ns_on(cost, work.bytes, work.ops, work.groups * work.threads)
}

/// The kernel of the program written out in full over `elements` cells, in workgroups of `threads`, one cell per invocation.
pub(super) fn direct_work(key: &FusedKey, inlined: &Inlined, elements: f64, threads: u32) -> Work {
    let reads = inlined.instrs.iter().flat_map(|flat| flat.args).chain(inlined.ctxs.iter().flat_map(|ctx| ctx.args));
    let read_bytes = elements * input_bytes(key, reads);
    let (gbytes, gin) = gather_bytes(key, std::iter::once(inlined), elements);
    let threads = f64::from(threads);
    Work { elements, bytes: read_bytes + elements * output_bytes(key), rbytes: read_bytes, gbytes, gin, onchip: 0.0, ops: inlined.ops * elements, groups: (elements / threads).ceil(), threads, uniform: false }
}

/// The works of the direct and the staged kernel of `plans`, with the repeated loads of each in `onchip` (whatever the `MIN_WAVES`
/// gate of [`Plans::of`] said).
fn plan_works(key: &FusedKey, len: usize, plans: &Plans, workgroup: u32) -> (Option<Work>, Option<Work>) {
    let elements = len as f64;
    let mut direct = plans.inlined.as_ref().ok().map(|inlined| direct_work(key, inlined, elements, workgroup));
    let mut staged = plans.staged.as_ref().map(|(staging, programs)| staged_work(key, staging, programs, elements));
    if let (Ok(inlined), Some(both)) = (&plans.inlined, &plans.staged) {
        let (on_direct, on_staged) = repeated_load_bytes(key, inlined, both, elements);
        if let Some(work) = direct.as_mut() {
            work.onchip = on_direct;
        }
        if let Some(work) = staged.as_mut() {
            work.onchip = on_staged;
        }
    }
    (direct, staged)
}

/// How many times the L2 bandwidth the caches serve the repeated input loads of a stencil at (see [`Plans::stages`]): the neighbour
/// reads of a workgroup mostly hit its L1, which moves 128 bytes per clock and multiprocessor, about 8-12 times the measured L2
/// bandwidth on the RTX 3080 Laptop and the RTX 3090. Charged at the L2 bandwidth itself, staging was chosen where it ran slower
/// (`cfd/heat/2d_replay` 700x512 +30-60 %, `cfd/poisson/jacobi2d` +24-40 %, the 156x122 grids up to 2.6x).
const L1_PER_L2: f64 = 8.0;

/// Workgroups per multiprocessor a staged launch needs for the repeated loads it saves to count in the staging choice: with fewer, a
/// multiprocessor runs about one workgroup at a time, whose barrier after the tile loads waits for the loads' latency with nothing
/// else to run, and the direct kernel's neighbour reads (L1 hits behind a load already in flight) cost no more than the first ones.
/// RTX 3090, `cfd/muscl/2d_iterate` 156x122 (80 tiles on 82 multiprocessors): staged 132 us against 110 us direct.
const MIN_WAVES: u32 = 2;

/// How much cheaper a staged kernel must be estimated than the one it replaces to be chosen.
const STAGE_MARGIN: f64 = 0.9;

/// How much cheaper evaluating a sub-program first must be estimated than the kernel it replaces.
/// Stricter than [`STAGE_MARGIN`]: the program is flattened again on the host, which the estimate
/// leaves out, and the operation counts err most on long programs bound by memory latency (the
/// MUSCL step at 2048² ran slower with a sub-program its estimate put at 11% cheaper).
const MATERIALISE_MARGIN: f64 = 0.75;

/// How [`judge`] weighs the ways of running a program: the instruction cap, the device's model,
/// the tuning of workgroup staging and whether staging is allowed at all.
#[derive(Clone, Copy)]
struct Env<'a> {
    cap: usize,
    cost: &'a CostModel,
    tuning: &'a Tuning,
    staging_on: bool,
    /// The device's L2 bandwidth (GB/s, from the memory model), which the repeated input loads of a stencil go through; `None`
    /// without a measured memory model (see [`Plans::stages`]).
    l2_gbs: Option<f64>,
    /// The device's multiprocessors (workgroup slots are not known): below [`MIN_WAVES`] workgroups per multiprocessor the staged kernel's
    /// tile loads are not hidden by other workgroups' work and the repeated loads of the direct kernel are not what limits it (see
    /// [`Plans::of`]).
    compute_units: Option<u32>,
}

/// The per-invocation work of the kernel of a key, where known (see [`super::JitState::invocation_ops`]).
pub(crate) type InvocationOps<'a> = dyn Fn(&FusedKey) -> Option<k3::InvOps> + 'a;

/// What the staging choice knows of the device besides the cost model: the L2 bandwidth (GB/s, from the memory model), the
/// multiprocessors (`None` where unknown), and the device parameters of the model that challenges the choice (`None`: the incumbent
/// decides alone, see [`decide_stage`]), and what is known of the work each invocation of a kernel does of its own (see
/// [`k3::InvOps`]): `None` for a kernel nothing has been built or loaded for (the model then cannot tell it from the incumbent).
#[derive(Clone, Copy, Default)]
pub(crate) struct StageDevice<'a> {
    pub(crate) l2_gbs: Option<f64>,
    pub(crate) compute_units: Option<u32>,
    pub(crate) params: Option<DeviceParams>,
    pub(crate) invocation_ops: Option<&'a InvocationOps<'a>>,
}

/// The ways of running a key as one kernel and what they cost over `elements` elements.
struct Plans {
    /// The program written out at every index its sub-programs are read at; past the
    /// cap, the sub-program that saves the most instructions when evaluated first.
    inlined: Result<Inlined, (u32, usize)>,
    /// One kernel running the lowered program (infinite if it exceeds the cap).
    inline_ns: f64,
    /// The workgroup staging of the sub-programs read through views and the programs it runs.
    staged: Option<(Staging, StagedPrograms)>,
    /// One kernel staging them, with its time.
    staged_ns: Option<f64>,
    /// Bytes the one kernel without staging loads from inputs beyond the first read of each (see [`repeated_load_bytes`]), and the
    /// same of the staged kernel: what workgroup staging saves that `inline_ns` and `staged_ns` leave out.
    repeated: (f64, f64),
    /// What the program that does not fit costs (see [`Plans::run_ns`]).
    unfit_ns: f64,
    /// `LUMA_FORCE=stage:staged`: the staged kernel runs whenever it exists.
    forced_stage: bool,
}

/// Bytes per element `program` loads from inputs: one load per input and context it is read at (a stencil reads an input at every
/// neighbour it combines; the bandwidth term counts each input once, as the first of them).
fn load_bytes(key: &FusedKey, program: &Inlined) -> f64 {
    let mut loads: Vec<(u32, u32)> = Vec::new();
    for flat in &program.instrs {
        for (slot, arg) in flat.args.iter().enumerate() {
            if let Ref::Input(k) = *arg {
                let at = if slot == 0 && matches!(flat.op.kind, OpKind::Shift(_)) { flat.child } else { flat.at };
                if !loads.contains(&(k, at)) {
                    loads.push((k, at));
                }
            }
        }
    }
    loads.iter().map(|&(k, _)| key.input_tys.get(k as usize).map_or(0.0, |ty| ty.traffic())).sum()
}

/// The input bytes, over `elements` output cells, that the one kernel `inlined` and the staged kernel of `staged` load beyond the
/// first read of each input per cell: the neighbour reads of a stencil, which hit the caches (the staged kernel reads a sub-program's
/// inputs once per cell of its region and the staged values from workgroup memory).
fn repeated_load_bytes(key: &FusedKey, inlined: &Inlined, staged: &(Staging, StagedPrograms), elements: f64) -> (f64, f64) {
    let first = |program: &Inlined| input_bytes(key, program.instrs.iter().flat_map(|flat| flat.args));
    let direct = elements * (load_bytes(key, inlined) - first(inlined)).max(0.0);
    let (staging, programs) = staged;
    let workgroup = f64::from(super::stencil::WORKGROUP);
    let groups: f64 = programs
        .groups
        .iter()
        .filter_map(|group| {
            let cells = staging.subs.get(*group.members.first()?)?.cells();
            let computed = (f64::from(cells) / workgroup).ceil() * workgroup;
            Some(f64::from(staging.tiles()) * computed * load_bytes(key, &group.body))
        })
        .sum();
    let main = elements * load_bytes(key, &programs.main);
    let firsts = elements * input_bytes(key, programs.bodies().flat_map(|program| program.instrs.iter().flat_map(|flat| flat.args)));
    (direct, (main + groups - firsts).max(0.0))
}

/// What a program that does not fit one kernel costs on top of its estimate: more than any
/// program that does.
const UNFIT_NS: f64 = 1e15;

/// Whether evaluating sub-programs first (two kernels, estimated `t`) is worth it over the
/// program as one kernel (estimated `run`): [`MATERIALISE_MARGIN`] times cheaper, or cheaper
/// at all if the program does not fit.
fn pays(t: f64, run: f64) -> bool {
    if run >= UNFIT_NS { t < run } else { t < MATERIALISE_MARGIN * run }
}

/// The estimated time of `key` over `len` elements if it were written out in full: its
/// operations and those of every sub-program it reads, counted once per distinct read (see
/// [`recomputation`]), without the sharing of equal instructions the lowering finds, and the
/// bytes of every input it reads.
fn written_out_ns(key: &FusedKey, len: usize, cost: &CostModel) -> f64 {
    let (_, alone) = recomputation(key, cost);
    let mut reads: Vec<(u32, ShiftKind)> = Vec::new();
    let mut ops = 0.0;
    for instr in key.instrs.iter() {
        ops += op_weight(&instr.op, cost);
        if let (OpKind::Shift(kind), Ref::Sub(j)) = (instr.op.kind, instr.args[0])
            && !reads.contains(&(j, kind))
        {
            reads.push((j, kind));
            ops += alone.get(j as usize).copied().unwrap_or(0.0);
        }
    }
    let bytes = input_bytes(key, key.instrs.iter().chain(key.subs.iter().flatten()).flat_map(|instr| instr.args)) + output_bytes(key);
    kernel_ns_on(cost, len as f64 * bytes, ops * len as f64, len as f64)
}

impl Plans {
    /// Finds the plans of `key` over `len` elements.
    fn of(key: &FusedKey, len: usize, env: Env) -> Plans {
        let elements = len as f64;
        let staged = if env.staging_on { stage(key, env.cap, env.cost, env.tuning) } else { None };
        let staged_ns = staged.as_ref().map(|(staging, programs)| staged_time(key, staging, programs, elements, env.cost));
        match inline(key, env.cap, env.cost) {
            Verdict::Fits(inlined) => {
                let reads = inlined.instrs.iter().flat_map(|flat| flat.args).chain(inlined.ctxs.iter().flat_map(|ctx| ctx.args));
                let io_bytes = elements * (input_bytes(key, reads) + output_bytes(key));
                let inline_ns = kernel_ns_on(env.cost, io_bytes, inlined.ops * elements, elements);
                let repeated = match (&staged, env.l2_gbs) {
                    (Some(staged), Some(_)) if env.compute_units.is_none_or(|units| staged.0.tiles() >= MIN_WAVES * units) => repeated_load_bytes(key, &inlined, staged, elements),
                    _ => (0.0, 0.0),
                };
                Plans { inlined: Ok(inlined), inline_ns, staged, staged_ns, repeated, unfit_ns: 0.0, forced_stage: env.tuning.force_stage == Some(true) }
            }
            Verdict::TooBig { sub, instructions } => Plans { inlined: Err((sub, instructions)), inline_ns: f64::INFINITY, staged, staged_ns, repeated: (0.0, 0.0), unfit_ns: UNFIT_NS + written_out_ns(key, len, env.cost), forced_stage: env.tuning.force_stage == Some(true) },
        }
    }

    /// Whether the program runs as one kernel: written out within the cap, or staged.
    fn fits(&self) -> bool {
        self.inlined.is_ok() || self.staged.is_some()
    }

    /// Whether the program runs staged: it must be estimated [`STAGE_MARGIN`] times cheaper than
    /// one kernel without staging, unless that does not fit.
    ///
    /// Both times also pay for their repeated input loads at [`L1_PER_L2`] times the device's L2 bandwidth, where it was measured: the bandwidth term
    /// sees each input once, so a direct stencil that is memory-bound in the model looked no slower than its staged kernel, though
    /// the staged kernel saves the neighbour reads (`cfd/muscl/2d_iterate` 700x512: 14 % faster staged on the RTX 3080 Laptop, which
    /// the model chose only where the measured f32 rate happened to make the direct kernel compute-bound).
    fn stages(&self, l2_gbs: Option<f64>) -> bool {
        if self.forced_stage {
            return self.staged_ns.is_some();
        }
        let repeated = |bytes: f64| l2_gbs.filter(|&gbs| gbs > 0.0).map_or(0.0, |gbs| bytes / (L1_PER_L2 * gbs));
        match self.staged_ns {
            Some(t) => t + repeated(self.repeated.1) < STAGE_MARGIN * (self.inline_ns + repeated(self.repeated.0)),
            None => false,
        }
    }

    /// The estimated time of the program as one kernel, the way it will run. A program that
    /// does not fit costs [`UNFIT_NS`] more than any that does, and among those that do not
    /// the estimate of what writing it out would cost orders them: the search then finds the
    /// sub-programs to evaluate first even where no single one makes the rest fit.
    /// The time leaves out the repeated loads [`Plans::stages`] weighs: it orders the ways of cutting a program, which stay as they
    /// were measured to pay.
    fn run_ns(&self) -> f64 {
        match self.staged_ns {
            Some(t) if self.stages(None) => t,
            _ if self.inlined.is_ok() => self.inline_ns,
            _ => self.unfit_ns,
        }
    }
}

/// The sub-programs `main` reaches (those it reads through shifts, and those they read),
/// renumbered in their order, and for each the number it had in `subs`; the reads of the
/// sub-programs of `replaced` (pairs of sub-program and input) become reads of that input.
fn reachable(main: &[Instr], subs: &[Vec<Instr>], replaced: &[(u32, u32)]) -> (Vec<Instr>, Vec<Vec<Instr>>, Vec<u32>) {
    let kept = |reference: Ref| match reference {
        Ref::Sub(j) if !replaced.iter().any(|&(sub, _)| sub == j) => Some(j as usize),
        _ => None,
    };
    let mut used = vec![false; subs.len()];
    for instr in main {
        if let Some(slot) = kept(instr.args[0]).and_then(|j| used.get_mut(j)) {
            *slot = true;
        }
    }
    for (s, program) in subs.iter().enumerate().rev() {
        if used[s] {
            for instr in program {
                if let Some(slot) = kept(instr.args[0]).and_then(|j| used.get_mut(j)) {
                    *slot = true;
                }
            }
        }
    }
    let mut renumbered = vec![0u32; subs.len()];
    let mut originals = Vec::new();
    for (s, &used) in used.iter().enumerate() {
        if used {
            renumbered[s] = u32::try_from(originals.len()).unwrap_or(u32::MAX);
            originals.push(u32::try_from(s).unwrap_or(u32::MAX));
        }
    }
    let rewrite = |program: &[Instr]| -> Vec<Instr> {
        program
            .iter()
            .map(|instr| {
                let mut instr = instr.clone();
                if let Ref::Sub(j) = instr.args[0] {
                    instr.args[0] = match replaced.iter().find(|&&(sub, _)| sub == j) {
                        Some(&(_, input)) => Ref::Input(input),
                        None => Ref::Sub(renumbered.get(j as usize).copied().unwrap_or(0)),
                    };
                }
                instr
            })
            .collect()
    };
    let main = rewrite(main);
    let subs = subs.iter().zip(&used).filter(|&(_, &used)| used).map(|(program, _)| rewrite(program)).collect();
    (main, subs, originals)
}

/// `key` with the program replaced by `main` over `subs` (see [`reachable`]) and the tail,
/// outputs and inputs given.
fn rebuilt(key: &FusedKey, main: Vec<Instr>, subs: Vec<Vec<Instr>>, outputs: Vec<u32>, tail: Tail, input_tys: Vec<super::ElemTy>) -> FusedKey {
    FusedKey {
        shape: shape_of(&main, &subs),
        instrs: Arc::new(main),
        input_tys,
        scalar_tys: key.scalar_tys.clone(),
        outputs,
        subs: Arc::new(subs),
        tail,
        in_place: Vec::new(),
        runs: false,
        spans: Vec::new(),
        tile: None,
        staging: None,
        guard: key.guard,
        params: None,
        coarsen: 1,
        vec: 1,
    }
}

/// The sub-programs `group` of `key` as one program storing all their values (equal
/// instructions among them are one).
fn group_key(key: &FusedKey, group: &[u32]) -> Option<FusedKey> {
    let mut main: Vec<Instr> = Vec::new();
    let mut outputs = Vec::new();
    for &s in group {
        let base = u32::try_from(main.len()).ok()?;
        for instr in key.subs.get(s as usize)? {
            let mut instr = instr.clone();
            for arg in &mut instr.args {
                if let Ref::Tmp(t) = arg {
                    *t += base;
                }
            }
            main.push(instr);
        }
        outputs.push(u32::try_from(main.len().checked_sub(1)?).ok()?);
    }
    let (main, subs, _) = reachable(&main, &key.subs, &[]);
    Some(rebuilt(key, main, subs, outputs, Tail::Store, key.input_tys.clone()))
}

/// `key` once the sub-programs `group` are evaluated: its reads of them are reads of buffers.
/// Also the number each of its sub-programs has in `key`.
fn rest_key(key: &FusedKey, group: &[u32]) -> Option<(FusedKey, Vec<u32>)> {
    let first = u32::try_from(key.input_tys.len()).ok()?;
    let mut input_tys = key.input_tys.clone();
    let mut replaced = Vec::with_capacity(group.len());
    for (k, &s) in group.iter().enumerate() {
        input_tys.push(key.subs.get(s as usize)?.last()?.op.out_ty());
        replaced.push((s, first + u32::try_from(k).ok()?));
    }
    let (main, subs, originals) = reachable(&key.instrs, &key.subs, &replaced);
    Some((rebuilt(key, main, subs, key.outputs.clone(), key.tail, input_tys), originals))
}

/// What the sub-programs of `key` cost when written out, by a count that ignores that equal
/// instructions are one: per sub-program, the number of times the main program reaches it, and
/// the operations (see [`op_weight`]) of its program with every sub-program it reads written out.
fn recomputation(key: &FusedKey, cost: &CostModel) -> (Vec<f64>, Vec<f64>) {
    let n = key.subs.len();
    let reads = |program: &[Instr]| -> Vec<(u32, ShiftKind)> {
        let mut found: Vec<(u32, ShiftKind)> = Vec::new();
        for instr in program {
            if let (OpKind::Shift(kind), Ref::Sub(j)) = (instr.op.kind, instr.args[0])
                && !found.contains(&(j, kind))
            {
                found.push((j, kind));
            }
        }
        found
    };
    let weight = |program: &[Instr]| program.iter().map(|instr| op_weight(&instr.op, cost)).sum::<f64>();
    let mut alone = vec![0.0f64; n];
    for s in 0..n {
        let own = &key.subs[s];
        alone[s] = weight(own) + reads(own).iter().map(|&(j, _)| alone.get(j as usize).copied().unwrap_or(0.0)).sum::<f64>();
    }
    let mut times = vec![0.0f64; n];
    for (j, _) in reads(&key.instrs) {
        if let Some(t) = times.get_mut(j as usize) {
            *t += 1.0;
        }
    }
    for s in (0..n).rev() {
        let t = times[s];
        for (j, _) in reads(&key.subs[s]) {
            if let Some(slot) = times.get_mut(j as usize) {
                *slot += t;
            }
        }
    }
    (times, alone)
}

/// The `limit` sub-programs worth costing as the one to evaluate first: those the main program
/// reaches more than once, the ones whose recomputation (see [`recomputation`]) wastes the most
/// first.
fn worth_evaluating(key: &FusedKey, cost: &CostModel, limit: usize) -> Vec<u32> {
    let (times, alone) = recomputation(key, cost);
    let mut found: Vec<(u32, f64)> = (0..key.subs.len()).filter(|&s| times[s] >= 2.0).map(|s| (s as u32, (times[s] - 1.0) * alone[s])).collect();
    found.sort_by(|a, b| b.1.total_cmp(&a.1));
    found.truncate(limit);
    found.into_iter().map(|(s, _)| s).collect()
}

/// How many sub-programs are costed as the one to evaluate first at every level of the search.
const CANDIDATES: usize = 6;

/// By what factor at most the cost of writing out two sub-programs that are evaluated together
/// differ (the fields of one state differ little; another stage of a time step by orders of
/// magnitude).
const SIBLING: f64 = 8.0;

/// How many sub-programs are evaluated together at most.
const GROUP: usize = 8;

/// How many levels deep the search goes: evaluating a sub-program first is itself a program
/// that is judged the same way.
const SEARCH_DEPTH: u32 = 4;

/// The search of [`judge`]: what to evaluate first, and what the program costs once it is.
struct Search<'a> {
    env: Env<'a>,
    /// The best time found (and the levels it was searched with) per program structure and length.
    memo: FxMap<(u64, usize, usize), (u32, f64)>,
}

impl Search<'_> {
    /// The sub-programs to evaluate together with `seed` (over `len` elements): the ones of
    /// the same length that cost about as much to write out and most waste recomputation,
    /// until what is left of the program fits one kernel. Sub-programs that read the same
    /// expression (the fields of a state) cost next to nothing to evaluate together and each
    /// leaves the program too big otherwise; those of another stage do not belong to them.
    fn group(&self, key: &FusedKey, seed: u32, len: usize) -> Vec<u32> {
        let wide = sub_len(key, seed, len);
        let (_, alone) = recomputation(key, self.env.cost);
        let like = |s: u32| alone.get(s as usize).zip(alone.get(seed as usize)).is_some_and(|(&a, &b)| a >= b / SIBLING && a <= b * SIBLING);
        let mut group = vec![seed];
        let Some((mut rest, mut originals)) = rest_key(key, &group) else { return group };
        while group.len() < GROUP {
            let Some(next) = worth_evaluating(&rest, self.env.cost, usize::MAX).into_iter().find(|&j| sub_len(&rest, j, len) == wide && like(originals[j as usize])) else { break };
            group.push(originals[next as usize]);
            let Some((smaller, kept)) = rest_key(&rest, &[next]) else { break };
            originals = kept.iter().map(|&k| originals[k as usize]).collect();
            rest = smaller;
        }
        group
    }

    /// The best group of sub-programs of `key` to evaluate first (over `len` elements, `plans`
    /// being how it runs as one kernel), with the estimated time of both kernels, each run as
    /// it will be; `None` if no sub-program is worth it or the search is out of levels.
    fn evaluate_first(&mut self, key: &FusedKey, len: usize, plans: &Plans, left: u32) -> Option<(Vec<u32>, f64)> {
        let run = plans.run_ns();
        // Two launches alone cost more than the margin allows.
        if left == 0 || 2.0 * self.env.cost.launch_us * 1e3 >= MATERIALISE_MARGIN * run {
            return None;
        }
        let mut best: Option<(Vec<u32>, f64)> = None;
        let mut tried: Vec<Vec<u32>> = Vec::new();
        // The one that wastes the most of each length: the padded state, the fluxes of each
        // direction and the like are different groups, and the first of them alone would crowd
        // the others out.
        let mut lengths: Vec<f64> = Vec::new();
        let seeds = worth_evaluating(key, self.env.cost, usize::MAX).into_iter().filter(|&s| {
            let of = sub_len(key, s, len);
            let new = !lengths.contains(&of);
            if new {
                lengths.push(of);
            }
            new
        });
        for seed in seeds.take(CANDIDATES).collect::<Vec<_>>() {
            let mut group = self.group(key, seed, len);
            group.sort_unstable();
            if tried.contains(&group) {
                continue;
            }
            let (Some(own), Some((rest, _))) = (group_key(key, &group), rest_key(key, &group)) else { continue };
            let len_s = sub_len(key, group[0], len) as usize;
            // What is left may evaluate one more group first (the fluxes of the other direction),
            // which is as far as that is searched.
            let t_rest = if left == SEARCH_DEPTH { self.best(&rest, len, 1) } else { Plans::of(&rest, len, self.env).run_ns() };
            let t = self.best(&own, len_s, left - 1) + t_rest;
            if t.is_finite() && best.as_ref().is_none_or(|&(_, t_best)| t < t_best) {
                best = Some((group.clone(), t));
            }
            tried.push(group);
        }
        best
    }

    /// The estimated time of `key` over `len` elements run the way [`judge`] would choose.
    fn best(&mut self, key: &FusedKey, len: usize, left: u32) -> f64 {
        let slot = (key.shape, len, key.input_tys.len());
        if let Some(&(searched, t)) = self.memo.get(&slot)
            && searched >= left
        {
            return t;
        }
        let plans = Plans::of(key, len, self.env);
        let run = plans.run_ns();
        let t = match self.evaluate_first(key, len, &plans, left) {
            Some((_, t)) if pays(t, run) => t,
            _ => run,
        };
        self.memo.insert(slot, (left, t));
        t
    }
}

/// Decides how to run `key` (which [`inlines`](FusedKey::inlines)) over `len` elements: as one
/// kernel that computes every sub-program at each index it is read at, as one kernel that
/// stages the sub-programs read through translations in workgroup memory (if `staging_on`), or
/// with some sub-programs evaluated first (see the module documentation). What to evaluate
/// first is searched for: of the sub-programs the program reads at the most indices, the group
/// that makes both kernels cost least, each judged the same way (the sub-programs of a
/// sub-program are evaluated first where that pays). Staging must be estimated below
/// [`STAGE_MARGIN`] times the time of one kernel, and evaluating sub-programs first below
/// [`MATERIALISE_MARGIN`] times the time of the choice before it. Lowered programs over `cap`
/// instructions are always cut, unless staging makes them fit.
///
/// `l2_gbs` is the device's L2 bandwidth (GB/s, from its memory model, `None` without one): the staging choice also weighs the
/// repeated input loads a staged kernel saves (see [`Plans::stages`]).
pub(crate) fn judge(key: &FusedKey, len: usize, cap: usize, cost: &CostModel, device: StageDevice<'_>, tuning: &Tuning, staging_on: bool) -> (Judgement, Estimates) {
    let env = Env { cap, cost, tuning, staging_on, l2_gbs: device.l2_gbs, compute_units: device.compute_units };
    let plans = Plans::of(key, len, env);
    let run = plans.run_ns();
    let mut search = Search { env, memo: FxMap::default() };
    let first = search.evaluate_first(key, len, &plans, SEARCH_DEPTH);
    let mut estimates = Estimates { modelled: true, inline_ns: plans.inline_ns, best_sub: first.as_ref().map(|(group, t)| (group[0], *t)), staged_ns: plans.staged_ns };
    let instructions = plans.inlined.as_ref().err().map_or(cap.saturating_add(1), |&(_, instructions)| instructions);
    let over_cap = SplitReason::Inlined { instructions, limit: cap };
    match first {
        Some((subs, t)) if pays(t, run) => {
            let reason = if plans.fits() {
                let (times, _) = recomputation(key, cost);
                SplitReason::Materialised { instances: times[subs[0] as usize] as usize }
            } else {
                over_cap
            };
            (Judgement::Materialise { subs, reason }, estimates)
        }
        _ if plans.fits() => {
            let (stages, modelled) = decide_stage(&device, key, len, env, &plans, BatchState::new(0.0));
            estimates.modelled = modelled;
            let staging = if stages { plans.staged.map(|(staging, _)| staging) } else { None };
            (Judgement::Run { staging }, estimates)
        }
        _ => (Judgement::Materialise { subs: vec![plans.inlined.err().map_or(0, |(sub, _)| sub)], reason: over_cap }, estimates),
    }
}

/// Whether the kernel of `plans` runs staged: today's rule ([`Plans::stages`]) is the incumbent, and the cost model (COST-MODEL §3.1
/// revision 3) overrides it only where it estimates the other kernel below `1 - M_STAGE` times the incumbent's (see [`k3`]). The incumbent
/// decides where either kernel does not exist, a staging is forced, or the device lacks a parameter the staged kernel's terms read: D3
/// `shared_gbs` (without it the repeated loads would be charged at DRAM's rate) and D6 `units` (without it the phase-serial share of a
/// barrier kernel cannot be told; REPLAY.md §5.1 found the model wrong on the 700x512 stencils without it). It also decides where the
/// per-invocation work of either kernel is not known: no kernel is generated to count it (see [`k3::InvOps`]), so the model waits for
/// one that has been built or loaded; the second answer is whether it had everything it needs (or nothing to challenge).
fn decide_stage(device: &StageDevice<'_>, key: &FusedKey, len: usize, env: Env, plans: &Plans, batch: BatchState) -> (bool, bool) {
    let incumbent = plans.stages(env.l2_gbs);
    let (Some(params), false, Ok(_), Some((staging, _))) = (device.params.as_ref(), plans.forced_stage, &plans.inlined, &plans.staged) else {
        return (incumbent, true);
    };
    if params.shared_gbs.is_none() || params.units.is_none() {
        return (incumbent, true);
    }
    let workgroup = env.tuning.elementwise_workgroup;
    let (Some(direct), Some(staged)) = plan_works(key, len, plans, workgroup) else {
        return (incumbent, true);
    };
    let Some(invocation_ops) = device.invocation_ops else {
        return (incumbent, true);
    };
    let f64_factor = env.cost.f64_factor.unwrap_or(32.0);
    let mut staged_key = key.clone();
    staged_key.staging = Some(staging.clone());
    let (Some(direct_inv), Some(staged_inv)) = (invocation_ops(key), invocation_ops(&staged_key)) else {
        return (incumbent, false);
    };
    let kernels = [direct.kernel(direct_inv.ops(f64_factor)), staged.kernel(staged_inv.ops(f64_factor))];
    (k3::challenge(params, batch, k3::M_STAGE, (incumbent, &kernels[usize::from(incumbent)]), [(!incumbent, kernels[usize::from(!incumbent)])]), true)
}

/// `LUMA_W5_TRACE`: the work of the kernel a store launch of `key` over `len` cells runs (see `w5trace`): the staged kernel of
/// `key.staging`, else the program written out, with the invocations of its coarsening.
pub(super) fn launch_work(ctx: &crate::context::Context, key: &FusedKey, len: usize) -> Option<Work> {
    let cost = ctx.cost_model();
    let tuning = ctx.tuning();
    let env = Env { cap: ctx.jit().max_inlined(tuning), cost: &cost, tuning, staging_on: true, l2_gbs: ctx.memory_model().map(|memory| memory.l2_gbs), compute_units: ctx.units() };
    let plans = Plans::of(key, len, env);
    let (direct, staged) = plan_works(key, len, &plans, tuning.elementwise_workgroup);
    if key.staging.is_some() {
        return staged;
    }
    let mut work = direct?;
    work.groups = (len as f64 / f64::from(key.per_invocation()) / work.threads).ceil();
    Some(work)
}

/// Checks the structure the code generator relies on in a lowered program of `key`'s kernel
/// with `inputs` inputs: contexts descend from lower ones, temporaries refer backwards, contexts
/// exist, and sub-program reads appear only as shifts of staged lowerings.
#[cfg(any(debug_assertions, test))]
pub(super) fn validate_inlined(inlined: &Inlined, inputs: usize, staged: bool) -> Result<(), String> {
    for (id, ctx) in inlined.ctxs.iter().enumerate().skip(1) {
        if ctx.parent as usize >= id {
            return Err(format!("context {id} has parent {}", ctx.parent));
        }
    }
    let n = inlined.instrs.len();
    for (at, flat) in inlined.instrs.iter().enumerate() {
        let here = format!("lowered instruction {at} ({:?})", flat.op.kind);
        if flat.at as usize >= inlined.ctxs.len() || flat.child as usize >= inlined.ctxs.len() {
            return Err(format!("{here}: context {} / {} of {}", flat.at, flat.child, inlined.ctxs.len()));
        }
        for (slot, &arg) in flat.args.iter().enumerate() {
            match arg {
                Ref::Tmp(t) if t as usize >= at => return Err(format!("{here}: operand {slot} reads t{t}, not an earlier instruction")),
                Ref::Input(k) if k as usize >= inputs => return Err(format!("{here}: operand {slot} reads input {k} of {inputs}")),
                Ref::Sub(_) if !(staged && slot == 0 && matches!(flat.op.kind, OpKind::Shift(_))) => {
                    return Err(format!("{here}: operand {slot} is a sub-program"));
                }
                _ => {}
            }
        }
    }
    for ctx in inlined.ctxs.iter().skip(1) {
        for arg in ctx.args {
            if let Ref::Tmp(t) = arg
                && t as usize >= n
            {
                return Err(format!("a context reads t{t} of {n}"));
            }
        }
    }
    if let Some(&at) = inlined.main.iter().find(|&&at| at as usize >= n) {
        return Err(format!("main entry {at} of {n} lowered instructions"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`super::judge`] without a measured L2 bandwidth.
    fn judge(key: &FusedKey, len: usize, cap: usize, cost: &CostModel, tuning: &Tuning, staging_on: bool) -> (Judgement, Estimates) {
        super::judge(key, len, cap, cost, StageDevice::default(), tuning, staging_on)
    }
    use crate::builtin::{BinOp, CmpOp, UnOp};
    use crate::jit::program::Tail;
    use crate::jit::{ElemTy, Gen};

    fn instr(kind: OpKind, args: [Ref; 3]) -> Instr {
        Instr { op: Op::new(kind, ElemTy::F32), args }
    }

    fn key(instrs: Vec<Instr>, subs: Vec<Vec<Instr>>) -> FusedKey {
        let outputs = vec![instrs.len() as u32 - 1];
        FusedKey {
            shape: crate::jit::program::shape_of(&instrs, &subs),
            instrs: std::sync::Arc::new(instrs),
            input_tys: vec![ElemTy::F32],
            scalar_tys: vec![ElemTy::F32, ElemTy::F32],
            outputs,
            subs: std::sync::Arc::new(subs),
            tail: Tail::Store,
            in_place: Vec::new(),
            runs: false,
            spans: Vec::new(),
            tile: None,
            staging: None,
            guard: None,
            params: None,
            coarsen: 1,
            vec: 1,
        }
    }

    /// The slice `start..start + out` of a 1-D array of `n` elements.
    fn slice(n: u32, start: i32, out: u32) -> ShiftKind {
        let mut map = ViewMap::identity([n, 1, 1, 1]);
        map.out[0] = out;
        map.axes[0].start = start;
        ShiftKind::View { map, edge: Edge::None }
    }

    fn shift(kind: ShiftKind, sub: u32) -> Instr {
        instr(OpKind::Shift(kind), [Ref::Sub(sub), Ref::Unused, Ref::Unused])
    }

    /// `e = sqrt(x * s0 + s1)`: three instructions.
    fn expression() -> Vec<Instr> {
        vec![
            instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(0), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Scalar(1), Ref::Unused]),
            instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(1), Ref::Unused, Ref::Unused]),
        ]
    }

    fn fits(verdict: Verdict) -> Inlined {
        match verdict {
            Verdict::Fits(inlined) => inlined,
            Verdict::TooBig { sub, instructions } => panic!("too big: sub {sub}, {instructions} instructions"),
        }
    }

    #[test]
    fn lowered_programs_pass_validation_and_broken_ones_do_not() {
        let main = vec![shift(slice(9, 1, 8), 0), shift(slice(9, 0, 8), 0), instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused])];
        let k = key(main, vec![expression()]);
        assert_eq!(crate::jit::program::validate(&k, 1, 2), Ok(()));
        let mut inlined = fits(inline(&k, 1000, &CostModel::TEST));
        assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
        assert!(validate_inlined(&inlined, 0, false).unwrap_err().contains("input 0"));
        inlined.ctxs[1].parent = 1;
        assert!(validate_inlined(&inlined, 1, false).unwrap_err().contains("parent"));
    }

    #[test]
    fn one_level_of_views_computes_the_expression_once_per_index() {
        // `e.slice(1..) - e.slice(..n - 1)` with n = 9.
        let main = vec![
            shift(slice(9, 1, 8), 0),
            shift(slice(9, 0, 8), 0),
            instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        ];
        let inlined = fits(inline(&key(main, vec![expression()]), 1000, &CostModel::TEST));
        // Two indices of `e` (three instructions each) and the difference; the shifts are aliases.
        assert_eq!(inlined.instrs.len(), 7);
        assert_eq!(inlined.ctxs.len(), 3);
        assert_eq!(inlined.main, vec![2, 5, 6]);
        let last = &inlined.instrs[6];
        assert_eq!((last.at, last.args[0], last.args[1]), (0, Ref::Tmp(2), Ref::Tmp(5)));
    }

    #[test]
    fn slices_of_slices_reach_the_same_index_as_one_context() {
        // f = e.slice(1..) - e.slice(..n - 1); g = f.slice(1..) * f.slice(..n - 2) + f.slice(1..).
        let f = vec![
            shift(slice(9, 1, 8), 0),
            shift(slice(9, 0, 8), 0),
            instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        ];
        let g = vec![
            shift(slice(8, 1, 7), 1),
            shift(slice(8, 0, 7), 1),
            instr(OpKind::Binary(BinOp::Mul), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(2), Ref::Tmp(0), Ref::Unused]),
        ];
        let inlined = fits(inline(&key(g, vec![expression(), f]), 1000, &CostModel::TEST));
        // `e` at the starts 0, 1 and 2 (1 is reached twice): 3 x 3; `f` at two indices; `*` and `+`.
        assert_eq!(inlined.instrs.len(), 13);
        // Contexts: the two slices of `f`, and the three composed slices of `e`.
        assert_eq!(inlined.ctxs.len(), 1 + 2 + 3);
        let starts: Vec<i32> = inlined
            .ctxs
            .iter()
            .skip(1)
            .filter_map(|ctx| match ctx.kind {
                ShiftKind::View { map, .. } if map.src[0] == 9 => Some(map.axes[0].start),
                _ => None,
            })
            .collect();
        assert_eq!(starts, vec![2, 1, 0]);
    }

    #[test]
    fn a_view_of_everything_is_the_element_itself() {
        let identity = ShiftKind::View { map: ViewMap::identity([9, 1, 1, 1]), edge: Edge::None };
        let main = vec![shift(identity, 0), instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Input(0), Ref::Unused])];
        let inlined = fits(inline(&key(main, vec![expression()]), 1000, &CostModel::TEST));
        assert_eq!(inlined.ctxs.len(), 1);
        assert!(inlined.instrs.iter().all(|flat| flat.at == 0));
    }

    #[test]
    fn a_fill_view_keeps_its_select_and_never_merges_with_a_plain_one() {
        let mut map = ViewMap::identity([9, 1, 1, 1]);
        map.axes[0].start = -1;
        let main = vec![
            instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Fill }), [Ref::Sub(0), Ref::Scalar(0), Ref::Unused]),
            shift(ShiftKind::View { map, edge: Edge::Clamp }, 0),
        ];
        let inlined = fits(inline(&key(main, vec![expression()]), 1000, &CostModel::TEST));
        // The fill is one instruction on top of the expression at its context; clamp is an alias
        // of the expression at another context.
        assert_eq!(inlined.instrs.len(), 3 + 1 + 3);
        assert_eq!(inlined.ctxs.len(), 3);
    }

    #[test]
    fn equal_instructions_of_different_sub_programs_are_one() {
        // Two sub-programs that both contain `e` (the same instructions): read at one index.
        let a = vec![expression()[0].clone(), expression()[1].clone(), instr(OpKind::Unary(UnOp::Abs), [Ref::Tmp(1), Ref::Unused, Ref::Unused])];
        let b = vec![expression()[0].clone(), expression()[1].clone(), instr(OpKind::Unary(UnOp::Neg), [Ref::Tmp(1), Ref::Unused, Ref::Unused])];
        let main = vec![
            shift(slice(9, 1, 8), 0),
            shift(slice(9, 1, 8), 1),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        ];
        let inlined = fits(inline(&key(main, vec![a, b]), 1000, &CostModel::TEST));
        // Mul, Add shared; Abs, Neg; the sum.
        assert_eq!(inlined.instrs.len(), 5);
    }

    #[test]
    fn too_big_names_the_sub_program_with_the_most_repeated_instructions() {
        // `short` is read at 2 indices, `long` at 4: evaluating `long` saves the most.
        let long = expression();
        let short = vec![expression()[0].clone()];
        let main = vec![
            shift(slice(9, 1, 8), 0),
            shift(slice(9, 0, 8), 0),
            shift(slice(9, 2, 7), 1),
            shift(slice(9, 0, 7), 1),
            shift(slice(9, 3, 6), 0),
            shift(slice(9, 4, 5), 0),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        ];
        let verdict = inline(&key(main.clone(), vec![long, short]), 8, &CostModel::TEST);
        assert!(matches!(verdict, Verdict::TooBig { sub: 0, .. }), "{verdict:?}");
        // Within the cap it fits.
        let again = inline(&key(main, vec![expression(), vec![expression()[0].clone()]]), 100, &CostModel::TEST);
        assert!(matches!(again, Verdict::Fits(_)));
    }

    /// `e.slice(1..) - e.slice(..n - 1)` over a long array.
    fn difference_key() -> FusedKey {
        let main = vec![
            shift(slice(1 << 20, 1, (1 << 20) - 1), 0),
            shift(slice(1 << 20, 0, (1 << 20) - 1), 0),
            instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        ];
        key(main, vec![expression()])
    }

    /// [`difference_key`] of an expression of 20 operations.
    fn long_difference_key() -> FusedKey {
        let mut long = expression();
        for k in 2..19 {
            long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(k), Ref::Unused, Ref::Unused]));
        }
        FusedKey { subs: std::sync::Arc::new(vec![long]), ..difference_key() }
    }

    #[test]
    fn costly_launches_keep_the_recomputation_and_costly_arithmetic_stores_the_expression() {
        let key = long_difference_key();
        let len = 1 << 20;
        let tuning = Tuning::for_tests();
        let (cheap_launch, _) = judge(&key, len, 1000, &CostModel::TEST.with(|m| { m.launch_us = 1e6; }), &tuning, true);
        assert!(matches!(cheap_launch, Judgement::Run { .. }), "{cheap_launch:?}");
        let (cheap_memory, estimates) = judge(&key, len, 1000, &CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }), &tuning, false);
        let Judgement::Materialise { subs, reason: SplitReason::Materialised { instances: 2 } } = &cheap_memory else { panic!("{cheap_memory:?} {estimates:?}") };
        assert_eq!(subs, &[0], "{cheap_memory:?}");
        assert!(estimates.best_sub.is_some_and(|(_, t)| t < estimates.inline_ns), "{estimates:?}");
        // A short expression costs less to recompute than its two reads through views.
        let (short, estimates) = judge(&difference_key(), len, 1000, &CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }), &tuning, false);
        assert!(matches!(short, Judgement::Run { staging: None }), "{short:?} {estimates:?}");
    }

    #[test]
    fn a_program_over_the_cap_is_cut_whatever_the_model_says() {
        let slow = CostModel::TEST.with(|m| { m.launch_us = 1e6; });
        let (judgement, estimates) = judge(&difference_key(), 1 << 20, 4, &slow, &Tuning::for_tests(), false);
        assert!(matches!(judgement, Judgement::Materialise { reason: SplitReason::Inlined { limit: 4, .. }, .. }), "{judgement:?}");
        assert!(estimates.inline_ns.is_infinite());
    }

    #[test]
    fn a_program_over_the_cap_is_staged_when_staging_makes_it_fit() {
        let slow = CostModel::TEST.with(|m| { m.launch_us = 1e6; });
        let (judgement, estimates) = judge(&difference_key(), 1 << 20, 4, &slow, &Tuning::for_tests(), true);
        assert!(matches!(judgement, Judgement::Run { staging: Some(_) }), "{judgement:?} {estimates:?}");
        assert!(estimates.staged_ns.is_some() && estimates.inline_ns.is_infinite(), "{estimates:?}");
        let (judgement, _) = judge(&difference_key(), 1 << 20, 2, &slow, &Tuning::for_tests(), true);
        assert!(matches!(judgement, Judgement::Materialise { reason: SplitReason::Inlined { limit: 2, .. }, .. }), "{judgement:?}");
    }

    #[test]
    fn the_neighbour_reads_a_staged_kernel_saves_count_where_the_l2_bandwidth_is_known() {
        // Memory-bound in the bandwidth term (arithmetic is free): the staged kernel and the direct one look alike.
        let fast = CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e6; });
        let tuning = Tuning::for_tests();
        let (without, estimates) = super::judge(&difference_key(), 1 << 20, 1000, &fast, StageDevice::default(), &tuning, true);
        assert!(matches!(without, Judgement::Run { staging: None }), "{without:?} {estimates:?}");
        // The direct kernel reads the input at both neighbours; the staged one once per cell.
        let (with, estimates) = super::judge(&difference_key(), 1 << 20, 1000, &fast, StageDevice { l2_gbs: Some(1.0), compute_units: None, ..StageDevice::default() }, &tuning, true);
        assert!(matches!(with, Judgement::Run { staging: Some(_) }), "{with:?} {estimates:?}");
        // A fast L2 makes the repeated loads negligible again.
        let (fast_l2, estimates) = super::judge(&difference_key(), 1 << 20, 1000, &fast, StageDevice { l2_gbs: Some(1e12), compute_units: None, ..StageDevice::default() }, &tuning, true);
        assert!(matches!(fast_l2, Judgement::Run { staging: None }), "{fast_l2:?} {estimates:?}");
    }

    #[test]
    fn the_model_challenges_the_staging_choice_only_with_the_work_of_both_kernels() {
        use crate::jit::k3::InvOps;
        let mut params = DeviceParams::TEST;
        (params.shared_gbs, params.units) = (Some(8000.0), Some(80));
        let tuning = Tuning::for_tests();
        let cost = CostModel::TEST;
        let key = difference_key();
        let len = 1 << 22;
        let judged = |invocation_ops: &dyn Fn(&FusedKey) -> Option<InvOps>| {
            let device = StageDevice { l2_gbs: Some(4000.0), compute_units: Some(80), params: Some(params), invocation_ops: Some(invocation_ops) };
            let (judgement, estimates) = super::judge(&key, len, 1000, &cost, device, &tuning, true);
            (matches!(judgement, Judgement::Run { staging: Some(_) }), estimates.modelled)
        };
        let work = |narrow: f64| Some(InvOps { narrow, ..InvOps::default() });
        // Both kernels counted and alike: the incumbent decides, and the model had everything.
        let (alike, modelled) = judged(&|_| work(3.0));
        assert!(modelled);
        // A kernel whose count is not known (nothing generates it): the incumbent decides, and the judgement is to be made again.
        let (unknown, modelled) = judged(&|key| if key.staging.is_some() { None } else { work(3.0) });
        assert!(!modelled);
        assert_eq!(unknown, alike, "without the staged kernel's count the incumbent decides as it does with equal counts");
        let (unknown, modelled) = judged(&|key| if key.staging.is_some() { work(3.0) } else { None });
        assert!(!modelled && unknown == alike);
        // The direct kernel doing a thousand times the work per invocation of the staged one moves the choice to staging, whatever the incumbent.
        let (staged, modelled) = judged(&|key| if key.staging.is_some() { work(3.0) } else { work(3.0e6) });
        assert!(modelled && staged, "{alike}");
        // And the reverse never stages.
        let (direct, modelled) = judged(&|key| if key.staging.is_some() { work(3.0e6) } else { work(3.0) });
        assert!(modelled && !direct);
    }

    /// `select(coordinate >= s0, e read through a clamped view of a 4-cell array, input)` over 64
    /// cells, `e` being `expression()` followed by `extra` square roots (or the mask read from
    /// the input, which makes it depend on data).
    fn region_key(extra: u32, data_mask: bool) -> FusedKey {
        let mut long = expression();
        for k in 0..extra {
            long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(2 + k), Ref::Unused, Ref::Unused]));
        }
        let mut map = ViewMap::identity([4, 1, 1, 1]);
        map.out[0] = 64;
        let (first, mask) = if data_mask {
            (Instr { op: Op::new(OpKind::Binary(BinOp::Add), ElemTy::U32), args: [Ref::Input(1), Ref::Input(1), Ref::Unused] }, Ref::Tmp(0))
        } else {
            (Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] }, Ref::Tmp(0))
        };
        let main = vec![
            first,
            Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [mask, Ref::Scalar(0), Ref::Unused] },
            instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Clamp }), [Ref::Sub(0), Ref::Unused, Ref::Unused]),
            instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(2), Ref::Input(0)]),
        ];
        let mut key = key(main, vec![long]);
        key.input_tys = vec![ElemTy::F32, ElemTy::U32];
        key
    }

    #[test]
    fn a_select_on_coordinates_computes_the_operand_only_where_it_is_taken() {
        let cost = CostModel::TEST;
        let inlined = fits(inline(&region_key(20, false), 1000, &cost));
        // The expression (3 + 20 instructions, no other reader) is computed where the mask holds.
        let select = inlined.instrs.len() - 1;
        assert_eq!(select, 25);
        assert!(inlined.branch[select], "{:?}", inlined.region);
        assert!(inlined.region[2..25].iter().all(|&region| region == Region::Taken(select as u32)), "{:?}", inlined.region);
        assert!([0, 1, select].iter().all(|&n| inlined.region[n] == Region::Top), "{:?}", inlined.region);
        // 4 of the 64 cells take it: the operations are the program's four plus 1/16 of the expression's.
        let all: f64 = inlined.instrs.iter().map(|flat| op_weight(&flat.op, &cost)).sum();
        let expression: f64 = inlined.instrs.iter().zip(&inlined.region).filter(|&(_, &region)| region != Region::Top).map(|(flat, _)| op_weight(&flat.op, &cost)).sum();
        assert!((inlined.ops - (all - expression + expression / 16.0)).abs() < 1e-9, "{} of {all}, expression {expression}", inlined.ops);
        assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
    }

    #[test]
    fn a_cheap_branch_or_a_mask_that_reads_data_stays_a_select() {
        let cost = CostModel::TEST;
        let cheap = fits(inline(&region_key(0, false), 1000, &cost));
        assert!(cheap.branch.iter().all(|&branch| !branch), "{:?}", cheap.region);
        assert!(cheap.region.iter().all(|&region| region == Region::Top));
        let data = fits(inline(&region_key(20, true), 1000, &cost));
        assert!(data.branch.iter().all(|&branch| !branch));
    }

    /// The fields of a record assigned over half of a 64-cell array: per field a select by one
    /// mask between that field's operation on `e` (the expression and `extra` square roots, read
    /// through a clamped view of a 32-cell array: a region assigned) and the field's old value.
    /// `read_first`: another instruction reads the first field's result before the others are
    /// selected.
    fn record_key(fields: usize, extra: u32, read_first: bool) -> FusedKey {
        let mut long = expression();
        for k in 0..extra {
            long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(2 + k), Ref::Unused, Ref::Unused]));
        }
        let mut map = ViewMap::identity([32, 1, 1, 1]);
        map.out[0] = 64;
        let mut main = vec![
            Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] },
            Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused] },
            instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Clamp }), [Ref::Sub(0), Ref::Unused, Ref::Unused]),
        ];
        let mut outputs = Vec::new();
        for (k, op) in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Max].into_iter().cycle().take(fields).enumerate() {
            main.push(instr(OpKind::Binary(op), [Ref::Tmp(2), Ref::Scalar(1), Ref::Unused]));
            let arm = main.len() as u32 - 1;
            main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(arm), Ref::Input(0)]));
            let select = main.len() as u32 - 1;
            outputs.push(select);
            if read_first && k == 0 {
                main.push(instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(select), Ref::Scalar(1), Ref::Unused]));
                outputs.push(main.len() as u32 - 1);
            }
        }
        let mut key = key(main, vec![long]);
        key.outputs = outputs;
        key
    }

    fn selects(inlined: &Inlined) -> Vec<usize> {
        (0..inlined.instrs.len()).filter(|&n| matches!(inlined.instrs[n].op.kind, OpKind::Select)).collect()
    }

    #[test]
    fn the_fields_of_a_record_assigned_over_a_region_share_one_branch_and_the_work_of_their_arms() {
        let cost = CostModel::TEST;
        for fields in [2usize, 5] {
            let inlined = fits(inline(&record_key(fields, 20, false), 1000, &cost));
            let selects = selects(&inlined);
            assert_eq!(selects.len(), fields);
            let anchor = selects[fields - 1] as u32;
            for &s in &selects {
                assert!(inlined.branch[s], "{fields} fields: select {s}: {:?}", inlined.region);
                assert_eq!(inlined.group[s], anchor, "{fields} fields: select {s}");
                assert_eq!(inlined.region[s], Region::Top);
            }
            // The shared expression (23 instructions) and every field's operation are computed
            // only where the mask holds, once: they are all in the region of the one group.
            let inside = |n: usize| !selects.contains(&n) && n >= 2;
            let count = (0..inlined.instrs.len()).filter(|&n| inside(n)).count();
            assert_eq!(count, 23 + fields);
            assert!((0..inlined.instrs.len()).filter(|&n| inside(n)).all(|n| inlined.region[n] == Region::Taken(anchor)), "{fields} fields: {:?}", inlined.region);
            // Half the cells take it: the operations are the others' plus half of those inside.
            let weight = |n: usize| op_weight(&inlined.instrs[n].op, &cost);
            let all: f64 = (0..inlined.instrs.len()).map(weight).sum();
            let taken: f64 = (0..inlined.instrs.len()).filter(|&n| inside(n)).map(weight).sum();
            assert!((inlined.ops - (all - taken / 2.0)).abs() < 1e-9, "{} of {all}, inside {taken}", inlined.ops);
            assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
        }
    }

    #[test]
    fn a_select_whose_result_is_read_before_the_last_of_its_mask_is_not_grouped() {
        let inlined = fits(inline(&record_key(3, 20, true), 1000, &CostModel::TEST));
        let selects = selects(&inlined);
        assert_eq!(selects.len(), 3);
        // The first one's result is read before the others are selected: the `if` of the others
        // assigns theirs afterwards, so it is not one of them.
        assert_eq!(inlined.group[selects[0]], selects[0] as u32, "{:?}", inlined.group);
        assert_ne!(inlined.group[selects[0]], inlined.group[selects[2]], "{:?}", inlined.group);
        assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
    }

    /// Two region assigns over a record one after the other, as a boundary condition does: field
    /// `k` is `select(m2, arm2_k, select(m1, arm1_k, old_k))`, the arms read two expressions each
    /// of the fields share. The program is written field by field, as the lowering meets it: field
    /// 0's two selects, then field 1's, ...
    fn chained_record_key(fields: usize) -> FusedKey {
        let chain = |extra: u32, scale: bool| {
            let mut long = expression();
            if scale {
                long[0] = instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(1), Ref::Unused]);
            }
            for k in 0..extra {
                long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(2 + k), Ref::Unused, Ref::Unused]));
            }
            long
        };
        let view = |src: u32| {
            let mut map = ViewMap::identity([src, 1, 1, 1]);
            map.out[0] = 64;
            ShiftKind::View { map, edge: Edge::Clamp }
        };
        let mut main = vec![
            Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] },
            Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused] },
            Instr { op: Op::new(OpKind::Compare(CmpOp::Lt), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(1), Ref::Unused] },
            instr(OpKind::Shift(view(32)), [Ref::Sub(0), Ref::Unused, Ref::Unused]),
            instr(OpKind::Shift(view(16)), [Ref::Sub(1), Ref::Unused, Ref::Unused]),
        ];
        let mut outputs = Vec::new();
        for (k, op) in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Max].into_iter().cycle().take(fields).enumerate() {
            // Scalar 1 for the first fields, a scalar of its own beyond the cycle of operations.
            let scalar = Ref::Scalar(if k < 5 { 1 } else { 2 + k as u32 });
            main.push(instr(OpKind::Binary(op), [Ref::Tmp(3), scalar, Ref::Unused]));
            main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(main.len() as u32 - 1), Ref::Input(0)]));
            let inner = main.len() as u32 - 1;
            main.push(instr(OpKind::Binary(op), [Ref::Tmp(4), scalar, Ref::Unused]));
            main.push(instr(OpKind::Select, [Ref::Tmp(2), Ref::Tmp(main.len() as u32 - 1), Ref::Tmp(inner)]));
            outputs.push(main.len() as u32 - 1);
        }
        let mut key = key(main, vec![chain(20, false), chain(20, true)]);
        key.outputs = outputs;
        key
    }

    #[test]
    fn the_fields_of_a_record_assigned_over_two_regions_in_a_row_are_two_groups_one_in_the_other() {
        for fields in [2usize, 5] {
            let inlined = fits(inline(&chained_record_key(fields), 1000, &CostModel::TEST));
            let selects = selects(&inlined);
            assert_eq!(selects.len(), 2 * fields);
            // The outer select of every field (the last of its mask): the stored values.
            let (inner, outer): (Vec<usize>, Vec<usize>) = (0..fields).map(|k| (selects[2 * k], selects[2 * k + 1])).unzip();
            let (inner_anchor, outer_anchor) = (inner[fields - 1] as u32, outer[fields - 1] as u32);
            for k in 0..fields {
                assert!(inlined.branch[inner[k]] && inlined.branch[outer[k]], "{fields} fields, field {k}: {:?}", inlined.region);
                assert_eq!((inlined.group[inner[k]], inlined.group[outer[k]]), (inner_anchor, outer_anchor), "{fields} fields, field {k}: {:?}", inlined.group);
                assert_eq!(inlined.region[outer[k]], Region::Top);
                assert_eq!(inlined.region[inner[k]], Region::Skipped(outer_anchor), "{fields} fields, field {k}");
            }
            // The first expression and the arms using it are computed where the inner mask holds and
            // the outer does not, the second expression where the outer mask holds.
            let first = inlined.instrs.iter().position(|flat| matches!(flat.op.kind, OpKind::Unary(UnOp::Sqrt))).expect("a sqrt");
            assert_eq!(inlined.region[first], Region::Taken(inner_anchor), "{:?}", inlined.region);
            let last = inlined.instrs.iter().rposition(|flat| matches!(flat.op.kind, OpKind::Unary(UnOp::Sqrt))).expect("a sqrt");
            assert_eq!(inlined.region[last], Region::Taken(outer_anchor), "{:?}", inlined.region);
            assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
        }
    }

    /// `branches` runs its region loop again after every group it splits or drops: a record of
    /// hundreds of fields assigned over two regions (3000 selects) must stay far from quadratic.
    #[test]
    fn the_branches_of_a_program_with_thousands_of_selects_are_found_in_a_moment() {
        let key = chained_record_key(1500);
        let started = std::time::Instant::now();
        let inlined = fits(inline(&key, 1_000_000, &CostModel::TEST));
        let took = started.elapsed();
        assert_eq!(selects(&inlined).len(), 3000);
        let grouped = (0..inlined.instrs.len()).filter(|&n| inlined.branch[n] && inlined.group[n] != n as u32).count();
        assert!(grouped >= 2900, "{grouped} of 3000 selects are in a group of others");
        assert!(took < std::time::Duration::from_secs(5), "{took:?} for {} instructions", inlined.instrs.len());
    }

    /// `select(mask, value, old)` over 64 cells where the value is a thin region of 4 cells (an
    /// evaluated array read through a clamped view) or a scalar, and `old` is a long chain of
    /// square roots of the input: nearly every cell takes the old value.
    /// `with_sibling`: a second select by the same mask takes the thin view, and the first (the one
    /// of the group that is last) a scalar.
    fn thin_region_key(with_sibling: bool) -> FusedKey {
        let mut map = ViewMap::identity([4, 1, 1, 1]);
        map.out[0] = 64;
        let mut main = vec![
            Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] },
            Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused] },
            instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Clamp }), [Ref::Input(1), Ref::Unused, Ref::Unused]),
            instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(0), Ref::Unused]),
        ];
        for _ in 0..20 {
            main.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(main.len() as u32 - 1), Ref::Unused, Ref::Unused]));
        }
        let old = main.len() as u32 - 1;
        let mut outputs = Vec::new();
        if with_sibling {
            main.push(instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(old), Ref::Scalar(1), Ref::Unused]));
            let plus = main.len() as u32 - 1;
            main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(2), Ref::Tmp(plus)]));
            outputs.push(main.len() as u32 - 1);
            main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Scalar(1), Ref::Tmp(old)]));
        } else {
            main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(2), Ref::Tmp(old)]));
        }
        outputs.push(main.len() as u32 - 1);
        let mut key = key(main, Vec::new());
        key.input_tys = vec![ElemTy::F32, ElemTy::F32];
        key.outputs = outputs;
        key
    }

    /// The operations of `inlined` if 4 of 64 cells take every `Taken` region: those of the
    /// others' at the share of the cells that compute them.
    fn thin_ops(inlined: &Inlined, cost: &CostModel) -> f64 {
        let chance = |region| match region {
            Region::Top => 1.0,
            Region::Taken(_) => 1.0 / 16.0,
            Region::Skipped(_) => 15.0 / 16.0,
        };
        (0..inlined.instrs.len()).map(|n| op_weight(&inlined.instrs[n].op, cost) * chance(inlined.region[n])).sum()
    }

    #[test]
    fn a_thin_region_read_from_an_evaluated_array_counts_the_old_expression_at_nearly_every_cell() {
        // 60 of the 64 cells take the old value: its 81 operations count at 15/16, the thin
        // view's read at 1/16 (an evaluated array's view used to show no share, so that both
        // counted at a half).
        let cost = CostModel::TEST;
        let inlined = fits(inline(&thin_region_key(false), 1000, &cost));
        assert!(inlined.branch[inlined.instrs.len() - 1], "{:?}", inlined.region);
        assert!((inlined.ops - thin_ops(&inlined, &cost)).abs() < 1e-9, "{} against {}", inlined.ops, thin_ops(&inlined, &cost));
    }

    #[test]
    fn a_scalar_assigned_over_a_region_takes_the_share_another_field_of_the_mask_shows() {
        // The scalar's select is the last of its mask and shows nothing; the other field's thin view does.
        let cost = CostModel::TEST;
        let inlined = fits(inline(&thin_region_key(true), 1000, &cost));
        let selects = selects(&inlined);
        assert_eq!(selects.len(), 2);
        assert!(selects.iter().all(|&s| inlined.branch[s] && inlined.group[s] == selects[1] as u32), "{:?}", inlined.region);
        assert!((inlined.ops - thin_ops(&inlined, &cost)).abs() < 1e-9, "{} against {}", inlined.ops, thin_ops(&inlined, &cost));
    }

    #[test]
    fn staged_sub_programs_over_one_region_share_their_instructions() {
        use crate::jit::staging::StagedSub;
        // Two sub-programs over the same region that share their first two instructions (like the
        // fields of a flux), the main program reads each at two offsets.
        let first = expression();
        let second = vec![first[0].clone(), first[1].clone(), instr(OpKind::Unary(UnOp::Abs), [Ref::Tmp(1), Ref::Unused, Ref::Unused])];
        let main = vec![
            shift(slice(9, 1, 8), 0),
            shift(slice(9, 0, 8), 0),
            shift(slice(9, 1, 8), 1),
            shift(slice(9, 0, 8), 1),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(2), Ref::Tmp(3), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Mul), [Ref::Tmp(4), Ref::Tmp(5), Ref::Unused]),
        ];
        let key = key(main, vec![first, second]);
        let region = |sub| StagedSub {
            sub,
            dims: [9, 1],
            lo: [0, 0],
            hi: [16, 0],
        };
        let staging = Staging {
            dims: [8, 1],
            slots: None,
            tile: [16, 1],
            subs: vec![region(0), region(1)],
            levels: vec![0, 2],
        };
        let programs = lower_staged(&key, &staging, 1000, &CostModel::TEST).expect("lowers");
        assert_eq!(programs.groups.len(), 1);
        let group = &programs.groups[0];
        assert_eq!(group.members, vec![0, 1]);
        // Mul, Add, Sqrt, Abs: the first two are one instruction.
        assert_eq!(group.body.instrs.len(), 4);
        assert_eq!(group.values, vec![2, 3]);
        assert_eq!(validate_inlined(&group.body, 1, true), Ok(()));
    }

    /// `s0 = e(x)`, `s1 = sqrt(s0[..8])`, an unused `s2`, and a main program reading `s1` at two offsets.
    fn chain_key() -> FusedKey {
        let reads_s0 = vec![shift(slice(9, 0, 8), 0), instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(0), Ref::Unused, Ref::Unused])];
        let main = vec![
            shift(slice(8, 1, 7), 1),
            shift(slice(8, 0, 7), 1),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        ];
        key(main, vec![expression(), reads_s0, expression()])
    }

    #[test]
    fn what_is_left_of_a_program_reads_the_evaluated_sub_program_from_a_buffer() {
        let key = chain_key();
        // `s1` evaluated: its reads are reads of a new input, and nothing else is reached.
        let (rest, originals) = rest_key(&key, &[1]).expect("s1 has a value");
        assert!(rest.subs.is_empty() && originals.is_empty(), "{rest:?}");
        assert_eq!(rest.input_tys.len(), 2);
        assert!(rest.instrs.iter().take(2).all(|instr| instr.args[0] == Ref::Input(1)), "{rest:?}");
        // `s0` evaluated: `s1` is left, reading it; the unused `s2` is gone and `s1` is renumbered.
        let (rest, originals) = rest_key(&key, &[0]).expect("s0 has a value");
        assert_eq!(originals, vec![1]);
        assert_eq!(rest.subs.len(), 1);
        assert_eq!(rest.subs[0][0].args[0], Ref::Input(1));
        assert_eq!(rest.instrs[0].args[0], Ref::Sub(0));
    }

    #[test]
    fn sub_programs_evaluated_together_are_one_program_storing_each() {
        let key = chain_key();
        let together = group_key(&key, &[0, 1]).expect("both have values");
        // `s0`'s three instructions, then `s1`'s two (after them), each stored; `s1` reads `s0`.
        assert_eq!(together.instrs.len(), 5);
        assert_eq!(together.outputs, vec![2, 4]);
        assert_eq!(together.subs.len(), 1);
        assert!(matches!(together.instrs[3].args[0], Ref::Sub(0)));
        let alone = group_key(&key, &[1]).expect("s1 has a value");
        assert_eq!((alone.instrs.len(), alone.subs.len(), alone.outputs.clone()), (2, 1, vec![1]));
    }

    #[test]
    fn siblings_that_leave_too_much_alone_are_evaluated_together() {
        // Two expressions read at two offsets each; over a cap of 10 instructions, evaluating one
        // leaves 11, both leave 7.
        let first = expression();
        let second = vec![
            instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(1), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused]),
            instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(1), Ref::Unused, Ref::Unused]),
        ];
        let main = vec![
            shift(slice(9, 1, 8), 0),
            shift(slice(9, 0, 8), 0),
            shift(slice(9, 1, 8), 1),
            shift(slice(9, 0, 8), 1),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(2), Ref::Tmp(3), Ref::Unused]),
            instr(OpKind::Binary(BinOp::Mul), [Ref::Tmp(4), Ref::Tmp(5), Ref::Unused]),
        ];
        let key = key(main, vec![first, second]);
        let (judgement, estimates) = judge(&key, 1 << 20, 10, &CostModel::TEST, &Tuning::for_tests(), false);
        let Judgement::Materialise { subs, reason: SplitReason::Inlined { limit: 10, .. } } = &judgement else { panic!("{judgement:?} {estimates:?}") };
        assert_eq!(subs, &[0, 1], "{estimates:?}");
        // With room for the whole program nothing is cut.
        let (judgement, estimates) = judge(&key, 1 << 20, 100, &CostModel::TEST, &Tuning::for_tests(), false);
        assert!(matches!(judgement, Judgement::Run { staging: None }), "{judgement:?} {estimates:?}");
    }
}

