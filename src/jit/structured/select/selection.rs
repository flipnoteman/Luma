//! The selection of a strategy from a table: steps 1-6 of the module documentation (`stage`: override, filter, rank; `select_in`: the gate).


use crate::counters::Counter;
use crate::jit::structured::strategy::{BitClass, Params, Residencies, Strategy, StrategyId, Subject, MAX_PER_FAMILY};
use crate::jit::structured::telemetry::{CellKey, ShapeClass};
use crate::context::Context;

use super::{admit, gate, Skip};
use super::cache::{probe, KIND_RANKED};
use super::fits::sampled;
#[cfg(test)]
use crate::jit::structured::strategy::table;
use super::product::{product_key, staged_probe, staged_store};
use super::warn_forced;

/// A short list of candidates that stays on the stack.
#[derive(Clone, Copy)]
pub(crate) struct Rest {
    items: [Option<(StrategyId, Params)>; MAX_PER_FAMILY],
    len: u8,
}

impl Rest {
    const fn new() -> Rest {
        Rest { items: [None; MAX_PER_FAMILY], len: 0 }
    }

    pub(super) fn push(&mut self, item: (StrategyId, Params)) {
        self.items[usize::from(self.len)] = Some(item);
        self.len += 1;
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (StrategyId, Params)> + '_ {
        self.items[..usize::from(self.len)].iter().flatten().copied()
    }
}

/// What `select` decided, with what the Decision needs.
#[derive(Clone, Copy)]
pub(crate) struct Selection {
    pub(crate) id: StrategyId,
    pub(crate) params: Params,
    /// The other candidates in rank order, for `Lowered::Declined`.
    pub(crate) rest: Rest,
    /// Why each table entry was left out, by table index.
    pub(super) skipped: [Skip; MAX_PER_FAMILY],
    /// The ranking of the entries that fit, by table index (tests).
    #[cfg(test)]
    order: [u8; MAX_PER_FAMILY],
    #[cfg(test)]
    fitted: u8,
}

/// The strategy of the table of `subject`'s family that runs it, with the candidates after it.
#[cfg(test)]
pub(crate) fn select(ctx: &Context, subject: &Subject<'_>, res: &Residencies) -> Option<Selection> {
    select_in(table(subject.family()), ctx, subject, res, ctx.strategy_override(subject.family()))
}

/// What steps 1-5 of [`select_in`] decide.
#[derive(Clone, Copy)]
pub(super) struct Staged {
    pub(super) skipped: [Skip; MAX_PER_FAMILY],
    params: [Option<Params>; MAX_PER_FAMILY],
    fitted: usize,
    order: [u8; MAX_PER_FAMILY],
}

/// Steps 1-5 of [`select_in`]: the override, the entries that fit, their order.
pub(super) fn stage(entries: &'static [Strategy], ctx: &Context, subject: &Subject<'_>, res: &Residencies, forced: Option<StrategyId>) -> Option<Staged> {
    let count = entries.len();
    debug_assert!(count <= MAX_PER_FAMILY, "a family's table has at most {MAX_PER_FAMILY} entries");
    let mut skipped = [Skip::None; MAX_PER_FAMILY];
    let mut params: [Option<Params>; MAX_PER_FAMILY] = [None; MAX_PER_FAMILY];
    let mut fit_mask = 0u32;
    let mut fitted = 0usize;
    let mut forced_at = None;

    // 1. The override: the one candidate where it fits.
    if let Some(id) = forced
        && let Some(at) = entries.iter().position(|strategy| strategy.id == id)
    {
        match admit(&entries[at], subject, ctx, res) {
            Ok(found) => {
                params[at] = Some(found);
                fit_mask = 1 << at;
                fitted = 1;
                skipped = [Skip::NotForced; MAX_PER_FAMILY];
                skipped[at] = Skip::None;
            }
            Err(_) => {
                warn_forced(id);
                skipped[at] = Skip::ForcedNoFit;
                forced_at = Some(at);
            }
        }
    }
    // 2. Filter.
    if fitted == 0 {
        for (at, strategy) in entries.iter().enumerate() {
            if forced_at == Some(at) {
                continue;
            }
            match admit(strategy, subject, ctx, res) {
                Ok(found) => {
                    params[at] = Some(found);
                    fit_mask |= 1 << at;
                    fitted += 1;
                }
                Err(why) => skipped[at] = why,
            }
        }
    }
    if fitted == 0 {
        return None;
    }

    // 3-5. One candidate, else the ranking.
    let mut order = [0u8; MAX_PER_FAMILY];
    let measured = ctx.jit().explorer.measuring();
    if measured {
        // The tuning file's cells seed telemetry before the first ranking of the family.
        ctx.jit().explorer.ensure_loaded(ctx, subject.family());
    }
    if fitted == 1 {
        order[0] = fit_mask.trailing_zeros() as u8;
    } else {
        rank(entries, ctx, subject, res, &params, fit_mask, &mut order);
        if measured && forced.is_none() {
            ctx.jit().explorer.reorder(ctx, subject, entries, fitted, &mut order);
        }
    }
    Some(Staged { skipped, params, fitted, order })
}

/// [`select`] over `entries`, with `forced` as the override (tests give their own table).
pub(crate) fn select_in(entries: &'static [Strategy], ctx: &Context, subject: &Subject<'_>, res: &Residencies, forced: Option<StrategyId>) -> Option<Selection> {
    // A product of stored operands asks what it asked before: the entries that fit, their parameters and their order (steps 1-5)
    // are a function of the key of `product_key`, so they are looked up. The gate of step 6 is live.
    let key = if forced.is_none() { product_key(entries, ctx, subject, res, KIND_RANKED) } else { None };
    // (Debug builds compare 1 hit in 16 with the full `fits`, below.)
    if let Some(key) = key.as_ref().filter(|_| !cfg!(debug_assertions) || !sampled()) {
        // A hit whose first entry is a baseline (step 6 passes it as it is) makes the selection where it is kept: nothing is copied out.
        if let Some(selection) = probe(key).and_then(|slot| {
            let held = slot.ranked.borrow();
            let staged = held.as_ref()?;
            let at = usize::from(staged.order[0]);
            entries[at].baseline.then(|| assemble(entries, staged, at, &staged.skipped))
        }) {
            ctx.jit().counters.bump(Counter::SelcacheHit);
            return Some(selection);
        }
    }
    let staged = match key.as_ref().and_then(staged_probe) {
        Some(staged) => {
            ctx.jit().counters.bump(Counter::SelcacheHit);
            // A hit gets here in debug builds when it was sampled above, or when its first entry is gated.
            #[cfg(debug_assertions)]
            {
                let live = stage(entries, ctx, subject, res, forced).expect("a staged selection that fitted fits");
                assert!(
                    live.order == staged.order && live.params == staged.params,
                    "a staged selection differs from the live one at {}",
                    subject.site().0
                );
            }
            staged
        }
        None => {
            let live = stage(entries, ctx, subject, res, forced)?;
            if let Some(key) = key.filter(|_| !ctx.jit().explorer.measuring()) {
                staged_store(&key, &live);
            }
            live
        }
    };
    let Staged { mut skipped, params, fitted, order } = staged;

    // 6. The first candidate may not be one a call can wait for (see the module documentation).
    let mut at = usize::from(order[0]);
    let top = &entries[at];
    if !top.baseline {
        let found = params[at].expect("fits");
        let (why, ids) = gate(top, subject, &found, ctx);
        if why != Skip::None {
            let stand_in = order[1..fitted].iter().map(|&c| usize::from(c)).find(|&other| {
                let strategy = &entries[other];
                strategy.bits == top.bits && (strategy.baseline || gate(strategy, subject, &params[other].expect("fits"), ctx).0 == Skip::None)
            });
            match stand_in {
                Some(other) => {
                    skipped[at] = why;
                    at = other;
                }
                // Nothing of its class can stand in: the call blocks on the compile (and a refused kernel is built and counted).
                None if why == Skip::Budget => ctx.jit().variants.count(top.id.family(), &ids),
                None => {}
            }
        }
    }
    Some(assemble(entries, &staged, at, &skipped))
}

/// The selection of entry `at` of what steps 1-5 decided (`staged`), the others in rank order behind it.
#[inline(always)]
pub(super) fn assemble(entries: &'static [Strategy], staged: &Staged, at: usize, skipped: &[Skip; MAX_PER_FAMILY]) -> Selection {
    let mut rest = Rest::new();
    for &other in &staged.order[..staged.fitted] {
        let other = usize::from(other);
        if other != at && skipped[other] == Skip::None {
            rest.push((entries[other].id, staged.params[other].expect("fits")));
        }
    }
    Selection {
        id: entries[at].id,
        params: staged.params[at].expect("fits"),
        rest,
        skipped: *skipped,
        #[cfg(test)]
        order: staged.order,
        #[cfg(test)]
        fitted: staged.fitted as u8,
    }
}

/// Ranks the entries of `fit_mask` into `order`: blocks of one `group` by cost, groups in table order.
pub(super) fn rank(entries: &[Strategy], ctx: &Context, subject: &Subject<'_>, res: &Residencies, params: &[Option<Params>; MAX_PER_FAMILY], fit_mask: u32, order: &mut [u8; MAX_PER_FAMILY]) {
    // The fitting entries in table order, on the stack: a product ranks at every call (products are not staged unless their operands
    // are stored), so this part runs per matmul.
    let mut fit_at = [0usize; MAX_PER_FAMILY];
    let mut fit_len = 0;
    for at in 0..entries.len() {
        if fit_mask >> at & 1 == 1 {
            fit_at[fit_len] = at;
            fit_len += 1;
        }
    }
    let fitting = &fit_at[..fit_len];
    // Nothing to learn from costs unless some block of at least two entries has them all: table order.
    let costed = fitting.chunk_by(|&a, &b| entries[a].group == entries[b].group).any(|block| block.len() > 1 && block.iter().all(|&at| entries[at].cost.is_some()));
    if !costed {
        for (slot, &at) in fitting.iter().enumerate() {
            order[slot] = at as u8;
        }
        return;
    }
    let telemetry = &ctx.jit().telemetry;
    let min = ctx.tuning().telemetry_min;
    let numerics = ctx.numerics();
    let shape = ShapeClass::of(subject.dims());
    let mut slot = 0;
    let mut start = 0;
    while start < fitting.len() {
        let group = entries[fitting[start]].group;
        let end = start + fitting[start..].iter().take_while(|&&at| entries[at].group == group).count();
        let block = &fitting[start..end];
        let mut ranked: Vec<usize> = block.to_vec();
        if block.len() > 1 && block.iter().all(|&at| entries[at].cost.is_some()) {
            let statics: Vec<f64> = block.iter().map(|&at| (entries[at].cost.expect("checked"))(subject, &params[at].expect("fits"), ctx, res).ns).collect();
            let mut by_cost: Vec<usize> = (0..block.len()).collect();
            by_cost.sort_by(|&a, &b| statics[a].total_cmp(&statics[b]));
            ranked = by_cost.iter().map(|&i| block[i]).collect();
            // Measured costs reorder the members of one bit class among the places the class holds.
            let classes: Vec<BitClass> = {
                let mut classes: Vec<BitClass> = Vec::new();
                for &at in &ranked {
                    if !classes.contains(&entries[at].bits) {
                        classes.push(entries[at].bits);
                    }
                }
                classes
            };
            for class in classes {
                let places: Vec<usize> = (0..ranked.len()).filter(|&p| entries[ranked[p]].bits == class).collect();
                let members: Vec<(usize, f64)> = places
                    .iter()
                    .filter_map(|&p| {
                        let at = ranked[p];
                        telemetry.measured(&CellKey { strategy: entries[at].id, shape, numerics }, min).map(|ns| (at, ns))
                    })
                    .collect();
                if members.len() == places.len() && members.len() > 1 {
                    let mut sorted = members;
                    sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
                    for (&place, (at, _)) in places.iter().zip(sorted) {
                        ranked[place] = at;
                    }
                }
            }
        }
        for at in ranked {
            order[slot] = at as u8;
            slot += 1;
        }
        start = end;
    }
}

/// Entries of the table that fit `subject` and the order they rank in (tests).
#[cfg(test)]
pub(crate) fn ranking(selection: &Selection) -> Vec<usize> {
    selection.order[..usize::from(selection.fitted)].iter().map(|&at| usize::from(at)).collect()
}
