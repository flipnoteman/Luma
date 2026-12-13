//! The search of [`super::judge`] for the sub-programs to evaluate first.

use super::*;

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
pub(super) const SEARCH_DEPTH: u32 = 4;

/// The search of [`judge`]: what to evaluate first, and what the program costs once it is.
pub(super) struct Search<'a> {
    pub(super) env: Env<'a>,
    /// The best time found (and the levels it was searched with) per program structure and length.
    pub(super) memo: FxMap<(u64, usize, usize), (u32, f64)>,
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
    pub(super) fn evaluate_first(&mut self, key: &FusedKey, len: usize, plans: &Plans, left: u32) -> Option<(Vec<u32>, f64)> {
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
