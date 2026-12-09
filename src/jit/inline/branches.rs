//! Which selects of a lowered program run as `if`/`else` (see [`branches`]), and what an instruction of a lowered program weighs.

use crate::tuning::Tuning;

use super::{Ctx, Flat, Region};
use crate::jit::cost::{op_weight, CostModel};
use crate::jit::program::Ref;
use crate::gpu::hash::FxMap;
use crate::jit::{Gen, OpKind, ShiftKind};

/// The weight of a lowered instruction in f32-operation units; with `staged_reads`, a read of a
/// sub-program (staged in workgroup memory) is an index and a workgroup load.
pub(super) fn flat_weight(flat: &Flat, cost: &CostModel, staged_reads: bool) -> f64 {
    if staged_reads && matches!(flat.args[0], Ref::Sub(_)) { 2.0 } else { op_weight(&flat.op, cost) }
}

/// What the least a branch must save, in f32-operation units per element that reaches the `Select`
/// (the branch itself costs about that much to every one of them), for it to be computed as
/// `if`/`else`.
const BRANCH_GAIN: f64 = 8.0;

/// What not reading an input saves, in the same units: a read from memory costs far more than an
/// arithmetic operation in a kernel that is bound by memory, which the weights of arithmetic do
/// not show.
pub(in crate::jit) const INPUT_READ: f64 = 24.0;

/// [`INPUT_READ`], or what `LUMA_FORCE=input-read:<units>` says (replay builds only).
pub(crate) fn input_read(tuning: &Tuning) -> f64 {
    crate::tuning::cut_forced!(tuning, input_read, u32).map_or(INPUT_READ, f64::from)
}

/// The result of [`branches`].
pub(super) struct Branches {
    pub(super) region: Vec<Region>,
    pub(super) branch: Vec<bool>,
    pub(super) group: Vec<u32>,
    pub(super) ops: f64,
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
pub(super) fn branches(flats: &[Flat], ctxs: &[Ctx], roots: &[u32], cost: &CostModel, staged_reads: bool, input_read: f64) -> Branches {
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
                    saved[at] += input_read * chance[m] * (1.0 - here);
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
