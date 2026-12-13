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

/// The best time found (and the levels it was searched with) per program structure and length.
pub(crate) type Memo = FxMap<(u64, usize, usize), (u32, f64)>;

/// Thousands of host instructions that the search spends per instruction of the programs it lowers (every [`Plans::of`] it makes costs
/// the length of the lowered program it finds): callgrind over `cfd/bc/ghost2d` on the RTX 3090 wgpu persona (`luma-bench --persona
/// rtx3090-wgpu --suite cfd --only cfd/bc/ghost2d$ --iters 1`), 80.9 M instructions in [`Search::evaluate_first`] for 16.8 k lowered
/// instructions. In wall time, over the 193 searches of the suites' programs that fit one kernel (the personas of the RTX 3090 wgpu and
/// the RTX 3080 Laptop cuda), a lowered instruction costs 0.38 us on the desktop that measured it (4.8 kinstr: an H1 of 80 ns), and that one cost predicts a search's time with a median
/// error of 20 %.
pub(crate) const LOWERED_KINSTR: f64 = 4.8;

/// What the search of [`judge`] may spend (see [`Searching::Within`]).
pub(crate) struct Meter {
    /// How many times the program has been run since it was judged first. The search can save at most [`Search::gain_ns`] of each, and
    /// takes no more host time than that.
    pub(crate) calls: u64,
    /// Host nanoseconds of lowering one instruction (`LOWERED_KINSTR` times H1).
    pub(crate) unit_ns: f64,
    /// What the searches before this one finished (they stay valid: the search is a function of the program, the length and the device).
    pub(crate) memo: Memo,
    /// Set by [`judge`]: the search ran out of what the calls pay for (or was one level at the first call), and the program is not searched yet.
    pub(crate) cut: bool,
    /// The group a search of one level found at the first call, which the judgement keeps for as long as the whole search is cut (see [`judge`]).
    pub(crate) provisional: Option<(Vec<u32>, f64)>,
    /// Set by [`judge`] where it cut the search: the fewest calls whose saving pays for one lowering of the program, below which a try can do
    /// nothing (`u64::MAX`: the calls save nothing).
    pub(crate) affordable_at: u64,
    /// The ways of running the program as one kernel that the try before this one lowered, kept while the search is cut: they are a function of
    /// the program, the length and the device, like [`Meter::memo`], and lowering the whole program again is most of what a try costs a program
    /// whose search finds nothing that pays.
    pub(crate) plans: Option<Plans>,
}

impl Meter {
    /// The call number the search is tried again at, after a try at call `calls` that was cut: as the calls double, but not before they can
    /// pay for what a try needs to begin (a try that cannot lower the program once finds what the one before it did, and makes the plan or tape
    /// that holds the program be made again for nothing).
    pub(crate) fn next_try(&self, calls: u64) -> u64 {
        let mut due = calls.saturating_mul(2);
        while due < self.affordable_at && due < u64::MAX {
            due = due.saturating_mul(2);
        }
        due
    }
}

/// How much of the search [`judge`] does.
pub(crate) enum Searching<'a> {
    /// All of it (what the unit tests of the estimates judge with).
    #[cfg(test)]
    Whole,
    /// What the calls of the program so far pay for. A program that does not fit one kernel is cut where the search says, whatever that
    /// costs: by one level at its first call, and by what the calls pay for of the whole search from then on.
    Within(&'a mut Meter),
    /// None of it, where the program fits one kernel: the judgement of a program whose search found nothing that pays (or is put off) is
    /// that of a program that is not searched.
    Never,
}

/// The search of [`judge`]: what to evaluate first, and what the program costs once it is.
pub(super) struct Search<'a> {
    env: Env<'a>,
    memo: Memo,
    /// Instructions the search may still lower; `None`: as many as it takes.
    budget: Option<u64>,
    /// The search stopped because of `budget`: what it found is not the best of the whole search.
    cut: bool,
}

impl Plans {
    /// The instructions of the lowered program (where it did not fit, those the lowering found before it stopped): the work of lowering it.
    pub(super) fn lowered(&self) -> u64 {
        match &self.inlined {
            Ok(inlined) => inlined.instrs.len() as u64,
            Err((_, instructions)) => *instructions as u64,
        }
    }
}

impl Plans {
    /// What the program costs written out in full (see [`written_out_ns`]), where it does not fit one kernel: the most the pieces it is cut into
    /// can take of it.
    pub(super) fn written_out_ns(&self) -> f64 {
        (self.unfit_ns - UNFIT_NS).max(0.0)
    }
}

impl<'a> Search<'a> {
    /// A search of `env`'s device that may lower `budget` instructions (`None`: any number), knowing what `memo` holds.
    pub(super) fn new(env: Env<'a>, memo: Memo, budget: Option<u64>) -> Self {
        Search { env, memo, budget, cut: false }
    }

    /// The most that evaluating sub-programs first can save a run of a program that runs in `run` ns: all but the launches of the two
    /// kernels (each costs [`Env::launch_ns`] besides its device time). What the search costs is paid back by no more than this a call.
    pub(super) fn gain_ns(run: f64, launch_ns: f64) -> f64 {
        (run - 2.0 * launch_ns).max(0.0)
    }

    /// Whether the search was cut short, and what it found (see [`Meter::memo`]).
    pub(super) fn into_parts(self) -> (bool, Memo) {
        (self.cut, self.memo)
    }

    /// [`Plans::of`], charged to the budget.
    fn lower(&mut self, key: &FusedKey, len: usize) -> Plans {
        let plans = Plans::of(key, len, self.env);
        if let Some(left) = &mut self.budget {
            *left = left.saturating_sub(plans.lowered());
        }
        plans
    }

    /// Whether lowering `step` more instructions is within the budget; if not, the search is cut.
    fn affords(&mut self, step: u64) -> bool {
        let within = self.budget.is_none_or(|left| left >= step);
        self.cut |= !within;
        within
    }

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
        // Lowering what is left of the program once a group is evaluated costs at most what lowering the program did.
        let step = plans.lowered();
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
            if !self.affords(step) {
                return None;
            }
            let len_s = sub_len(key, group[0], len) as usize;
            // What is left may evaluate one more group first (the fluxes of the other direction),
            // which is as far as that is searched.
            let t_rest = if left == SEARCH_DEPTH { self.best(&rest, len, 1) } else { self.lower(&rest, len).run_ns() };
            let t = self.best(&own, len_s, left - 1) + t_rest;
            // A part of the search that was cut is the time of the program as one kernel: not what the search finds.
            if self.cut {
                return None;
            }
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
        let plans = self.lower(key, len);
        let run = plans.run_ns();
        let t = match self.evaluate_first(key, len, &plans, left) {
            Some((_, t)) if pays(t, run) => t,
            _ => run,
        };
        if !self.cut {
            self.memo.insert(slot, (left, t));
        }
        t
    }
}
