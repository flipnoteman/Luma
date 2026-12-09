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
use super::k3;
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
    pub(crate) overrode: Option<super::verify::Said>, // where the model overrode the incumbent's staging: what it said (ratio, saving), see verify
}

/// Bytes per element of the distinct inputs among the operands `refs` read.
pub(super) fn input_bytes(key: &FusedKey, refs: impl Iterator<Item = Ref>) -> f64 {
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
pub(super) fn output_bytes(key: &FusedKey) -> f64 {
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

/// The estimated time of the kernel [`staged_work`] describes.
fn staged_time(key: &FusedKey, staging: &Staging, programs: &StagedPrograms, elements: f64, cost: &CostModel, launch_ns: f64) -> f64 {
    let work = k3::stage::staged_work(key, staging, programs, elements);
    kernel_ns_on(cost, launch_ns, work.bytes, work.ops, work.groups * work.threads)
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
pub(super) struct Env<'a> {
    pub(super) cap: usize,
    pub(super) cost: &'a CostModel,
    pub(super) launch_ns: f64, // `DeviceParams::launch_ns`
    pub(super) tuning: &'a Tuning,
    pub(super) staging_on: bool,
    /// The device's L2 bandwidth (GB/s, from the memory model), which the repeated input loads of a stencil go through; `None`
    /// without a measured memory model (see [`Plans::stages`]).
    pub(super) l2_gbs: Option<f64>,
    /// The device's multiprocessors (workgroup slots are not known): below [`MIN_WAVES`] workgroups per multiprocessor the staged kernel's tile
    /// loads are not hidden by other workgroups' work and the direct kernel's repeated loads are not what limits it (see [`Plans::of`]).
    pub(super) compute_units: Option<u32>,
}

/// The per-invocation work of the kernel of a key, where known (see [`super::JitState::invocation_ops`]).
pub(crate) type InvocationOps<'a> = dyn Fn(&FusedKey) -> Option<k3::InvOps> + 'a;

/// What the staging choice knows of the device besides the cost model: the L2 bandwidth (GB/s, from the memory model), the multiprocessors
/// (`None` where unknown), the parameters of the model that challenges the choice (`None`: the incumbent decides alone, see [`decide_stage`]),
/// and the work each invocation of a kernel does of its own (see [`k3::InvOps`]): `None` for a kernel nothing was built or loaded for.
#[derive(Clone, Copy, Default)]
pub(crate) struct StageDevice<'a> {
    pub(crate) l2_gbs: Option<f64>,
    pub(crate) compute_units: Option<u32>,
    pub(crate) params: Option<DeviceParams>,
    pub(crate) invocation_ops: Option<&'a InvocationOps<'a>>,
    pub(crate) margin: f64, // what the model overrides the incumbent with: see `crate::jit::verify::margin`
}

/// The ways of running a key as one kernel and what they cost over `elements` elements.
pub(super) struct Plans {
    /// The program written out at every index its sub-programs are read at; past the
    /// cap, the sub-program that saves the most instructions when evaluated first.
    pub(super) inlined: Result<Inlined, (u32, usize)>,
    /// One kernel running the lowered program (infinite if it exceeds the cap).
    inline_ns: f64,
    /// The workgroup staging of the sub-programs read through views and the programs it runs.
    pub(super) staged: Option<(Staging, StagedPrograms)>,
    /// One kernel staging them, with its time.
    staged_ns: Option<f64>,
    /// Bytes the one kernel without staging loads from inputs beyond the first read of each (see [`repeated_load_bytes`]), and the
    /// same of the staged kernel: what workgroup staging saves that `inline_ns` and `staged_ns` leave out.
    repeated: (f64, f64),
    /// What the program that does not fit costs (see [`Plans::run_ns`]).
    unfit_ns: f64,
    /// `LUMA_FORCE=stage:staged`: the staged kernel runs whenever it exists.
    pub(super) forced_stage: bool,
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
pub(super) fn repeated_load_bytes(key: &FusedKey, inlined: &Inlined, staged: &(Staging, StagedPrograms), elements: f64) -> (f64, f64) {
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
fn written_out_ns(key: &FusedKey, len: usize, cost: &CostModel, launch_ns: f64) -> f64 {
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
    kernel_ns_on(cost, launch_ns, len as f64 * bytes, ops * len as f64, len as f64)
}

impl Plans {
    /// Finds the plans of `key` over `len` elements.
    pub(super) fn of(key: &FusedKey, len: usize, env: Env) -> Plans {
        let elements = len as f64;
        let staged = if env.staging_on { stage(key, env.cap, env.cost, env.tuning) } else { None };
        let staged_ns = staged.as_ref().map(|(staging, programs)| staged_time(key, staging, programs, elements, env.cost, env.launch_ns));
        match inline(key, env.cap, env.cost) {
            Verdict::Fits(inlined) => {
                let reads = inlined.instrs.iter().flat_map(|flat| flat.args).chain(inlined.ctxs.iter().flat_map(|ctx| ctx.args));
                let io_bytes = elements * (input_bytes(key, reads) + output_bytes(key));
                let inline_ns = kernel_ns_on(env.cost, env.launch_ns, io_bytes, inlined.ops * elements, elements);
                let repeated = match (&staged, env.l2_gbs) {
                    (Some(staged), Some(_)) if env.compute_units.is_none_or(|units| staged.0.tiles() >= MIN_WAVES * units) => repeated_load_bytes(key, &inlined, staged, elements),
                    _ => (0.0, 0.0),
                };
                Plans { inlined: Ok(inlined), inline_ns, staged, staged_ns, repeated, unfit_ns: 0.0, forced_stage: env.tuning.force_stage == Some(true) }
            }
            Verdict::TooBig { sub, instructions } => Plans { inlined: Err((sub, instructions)), inline_ns: f64::INFINITY, staged, staged_ns, repeated: (0.0, 0.0), unfit_ns: UNFIT_NS + written_out_ns(key, len, env.cost, env.launch_ns), forced_stage: env.tuning.force_stage == Some(true) },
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
    pub(super) fn stages(&self, l2_gbs: Option<f64>) -> bool {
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
        if left == 0 || 2.0 * self.env.launch_ns >= MATERIALISE_MARGIN * run {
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn judge(key: &FusedKey, len: usize, cap: usize, cost: &CostModel, launch_ns: f64, device: StageDevice<'_>, tuning: &Tuning, staging_on: bool) -> (Judgement, Estimates) {
    let env = Env { cap, cost, launch_ns, tuning, staging_on, l2_gbs: device.l2_gbs, compute_units: device.compute_units };
    let plans = Plans::of(key, len, env);
    let run = plans.run_ns();
    let mut search = Search { env, memo: FxMap::default() };
    let first = search.evaluate_first(key, len, &plans, SEARCH_DEPTH);
    let mut estimates = Estimates { modelled: true, inline_ns: plans.inline_ns, best_sub: first.as_ref().map(|(group, t)| (group[0], *t)), staged_ns: plans.staged_ns, overrode: None };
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
            let decided = k3::stage::decide_stage(&device, key, len, env, &plans, BatchState::new(0.0));
            (estimates.modelled, estimates.overrode) = (decided.modelled, decided.said);
            let staging = if decided.stages { plans.staged.map(|(staging, _)| staging) } else { None };
            (Judgement::Run { staging }, estimates)
        }
        _ => (Judgement::Materialise { subs: vec![plans.inlined.err().map_or(0, |(sub, _)| sub)], reason: over_cap }, estimates),
    }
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
#[path = "inline_tests.rs"]
pub(super) mod tests;
