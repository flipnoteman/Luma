//! The variant gate: kernels of non-baseline strategies built per family against `Tuning::variant_budget`, and the check that a strategy may run now.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use crate::jit::structured::strategy::{FamilyTag, Params, Strategy, StrategyId, Subject, FAMILY_COUNT};
use crate::context::Context;
use crate::gpu::hash::FxMap;
use crate::gpu::lock;

use super::Skip;

/// The kernels non-baseline strategies built, per family, against `Tuning::variant_budget`.
#[derive(Default, Debug)]
pub(crate) struct Variants {
    per_family: [AtomicU32; FAMILY_COUNT],
    seen: Mutex<FxMap<(FamilyTag, u64), ()>>,
    /// Strategies whose kernel failed to compile: not taken again in this context.
    failed: Mutex<FxMap<StrategyId, ()>>,
}

impl Variants {
    /// Counts the kernels `ids` of `family` that were not seen; `false` (counting nothing) if that would pass `budget`.
    pub(super) fn admit(&self, family: FamilyTag, ids: &[u64], budget: u32) -> bool {
        let mut seen = lock(&self.seen);
        let new = ids.iter().filter(|&&id| !seen.contains_key(&(family, id))).count() as u32;
        if new == 0 {
            return true;
        }
        if self.per_family[family.index()].load(Ordering::Relaxed) + new > budget {
            return false;
        }
        for &id in ids {
            seen.insert((family, id), ());
        }
        self.per_family[family.index()].fetch_add(new, Ordering::Relaxed);
        true
    }

    /// Counts the kernels whatever the budget says (a strategy that was taken anyway because nothing of its bit class could stand in).
    pub(super) fn count(&self, family: FamilyTag, ids: &[u64]) {
        let mut seen = lock(&self.seen);
        for &id in ids {
            if seen.insert((family, id), ()).is_none() {
                self.per_family[family.index()].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Kernels counted for `family`.
    #[cfg(test)]
    pub(crate) fn built(&self, family: FamilyTag) -> u32 {
        self.per_family[family.index()].load(Ordering::Relaxed)
    }

    pub(crate) fn mark_failed(&self, id: StrategyId) {
        lock(&self.failed).insert(id, ());
    }

    pub(super) fn has_failed(&self, id: StrategyId) -> bool {
        let failed = lock(&self.failed);
        !failed.is_empty() && failed.contains_key(&id)
    }
}

/// Whether the non-baseline `strategy` may not be taken now: its kernels are still compiling, or the family is over its budget.
/// The kernel ids come with it so the caller can count them when it takes the strategy anyway.
pub(crate) fn gate(strategy: &Strategy, subject: &Subject<'_>, params: &Params, ctx: &Context) -> (Skip, Vec<u64>) {
    let jit = ctx.jit();
    if jit.variants.has_failed(strategy.id) {
        return (Skip::Declined, Vec::new());
    }
    let Ok(warm) = (strategy.warm)(subject, params, ctx) else { return (Skip::Declined, Vec::new()) };
    if warm.failed() {
        jit.variants.mark_failed(strategy.id);
        return (Skip::Declined, Vec::new());
    }
    let ids: Vec<u64> = warm.kernels.iter().map(|core| core.raw.id()).collect();
    if !jit.variants.admit(strategy.id.family(), &ids, ctx.tuning().variant_budget) {
        return (Skip::Budget, ids);
    }
    if !warm.ready() {
        return (Skip::Compiling, ids);
    }
    (Skip::None, ids)
}
