//! K10: the overrides of the cost model are provisional (PLAN §5d item 7, COST-MODEL §3.3).
//!
//! A challenger (K3 now; K1, K5 and K6 when they land) moves a decision off its incumbent rule only where the model estimates the other
//! route below `1 - m` of the incumbent's. `m` is the 90th percentile of the model's error on the replay's decisions: it bounds the error
//! on the rows that were measured, not on a user's program. So an override is checked where it is made: the record of the site (the
//! program at a length class, in the structure that already holds what the model knows of it: see [`super::k3::Known`] and
//! [`super::judgement`]) times both routes in the site's next launches, keeps the measured winner, and goes back to its incumbent when
//! that wins.
//!
//! **Timing.** The launches of the two routes alternate (the challenger first), so the call that makes them still returns a valid
//! result and each launch pays the route it runs. A launch of a site that is being checked is timed as the measured selection times a
//! strategy (`structured::telemetry`): the backend stamps it on the device (`Backend::time_next_launch`) and the timing is collected by
//! the drains that already follow a launch, a flush and a sync, so the launch path adds no synchronisation. The first launch of each
//! route is not timed (the kernel is cold: telemetry skips its first executions alike), then [`trials`] of each route are, the
//! `telemetry_min` samples measured selection needs. The rule that decides is the one that keeps a stored winner of the tuning file
//! ([`KEEP_MARGIN`], samples that agree, a second round once if they do not): the challenger stays only if its median is at most
//! [`KEEP_MARGIN`] times the incumbent's.
//!
//! **Amortised.** A trial costs what its timed launches cost (`2 * trials` launches, each [`luma_core::DeviceParams::timed_launch_ns`] over a plain one:
//! 40 us on wgpu, which doubled the first call of a chain of 32 operations that overrode inside it). Verification is steady-state work,
//! so a site starts its trial only after it has made as many launches as the trial costs in the launches' estimated saving,
//! `ceil(trial_ns / saving_ns)`: until then the site runs the incumbent, an override never runs unverified, and a program that does not
//! launch that often never pays for a check (the rent-or-buy rule: the trial costs at most what the saving it could have made did).
//!
//! **Plans, tapes and traces.** The plan cache and trace following record a step as the launches `run_store` was asked for, and a replay asks
//! it again, so the route is decided at every launch of a replayed step and a step that is recorded is timed like any other. A loop traced
//! by `iterate_all` is different: its launches are recorded, not run, and replayed `steps` times from the recording, so a decision made
//! while tracing is the route of every replay. The launch of a site that is being checked is then recorded with a [`Mark`], and the replays
//! of the recording time it as the launches of the route it was recorded with (one route a traced call; the call after it traces the other
//! one, as the routes alternate), and no graph of the replays is captured while a site is being checked. A recording that nothing replays
//! with timings (a compiled callable, a graph) runs the incumbent.
//!
//! **Bounded cost.** A site runs at most `2 * (trials + 1)` launches in each of two rounds before it settles; the route it runs while it
//! waits for timings is the incumbent, and it settles on the incumbent when no progress is made in as many decisions as a batch holds or
//! in as many calls as a route needs launches (the launches of a site that do not reach [`timed`], a step a plan replays, never measure
//! anything). Launches look for a site that is timing only while one has made progress in the last [`patience`] calls. A wrong override therefore survives at
//! most that many launches, paid only where the model disagrees with its incumbent.
//!
//! **What it feeds.** Every verdict is counted ([`Counter::Override`], [`Counter::OverrideVerified`], [`Counter::OverrideReverted`]) and
//! traced with the model's ratio and the measured one (`w5trace`), the pairs the replay's `m` is made of. A reverted override also raises
//! this context's margin of its class to the error it showed ([`margin`]), so the model does not repeat a mistake of that size on another
//! site.
//!
//! **When nothing can be timed.** A context that cannot time launches (or turned the timing off) keeps the incumbent: an override that cannot
//! be checked is not made. A persona measures nothing and takes the model's decision, as the snapshots of the planner show it ([`Check`]).

use crate::caps::Caps;
use crate::context::batch::BATCH_LIMIT;
use crate::context::Context;
use crate::counters::Counter;
use crate::jit::program::FusedKey;
use crate::jit::structured::explore::KEEP_MARGIN;
use crate::jit::structured::telemetry::{RouteKey, SampleTag};
use crate::jit::JitState;

/// The decision classes whose overrides are checked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// K3: elements per invocation of a plain store kernel (the routes are the counts).
    Coarsen,
    /// K3: whether a stencil stages (the routes are 0 for the direct kernel and 1 for the staged one).
    Stage,
}

/// How many classes there are.
pub(crate) const CLASSES: usize = 2;

impl Class {
    fn index(self) -> usize {
        self as usize
    }

    fn name(self) -> &'static str {
        match self {
            Class::Coarsen => "coarsen",
            Class::Stage => "stage",
        }
    }
}

/// What a context does with an override of the model (`Tuning::override_check`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub(crate) enum Check {
    /// The site times both routes in its next launches and keeps the winner.
    #[default]
    Measure,
    /// The model's decision stands: a persona runs nothing, and its snapshot is what the planner decides.
    Trust,
    /// No override is made.
    Never,
}

/// How `ctx` checks the model's overrides: [`Check::Measure`] needs launches that can be timed (and the timing not turned off).
pub(crate) fn check(ctx: &Context) -> Check {
    match ctx.tuning().override_check {
        Check::Measure if ctx.tuning().telemetry_every == 0 || !ctx.caps().contains(Caps::TELEMETRY) => Check::Never,
        check => check,
    }
}

/// The margin the model overrides `class` with in `ctx`: the class's measured one (COST-MODEL §3.3), or the error of the worst override
/// of the class this context had to revert, if that is more.
pub(crate) fn margin(ctx: &Context, class: Class, measured: f64) -> f64 {
    measured.max(ctx.jit().telemetry.worst_error(class.index()))
}

/// Timed launches of each route a site needs: the samples measured selection needs of a strategy.
fn trials(ctx: &Context) -> u8 {
    ctx.tuning().telemetry_min.clamp(1, 15) as u8
}

/// The calls (flushes of the batch) the context has made.
fn calls(ctx: &Context) -> u64 {
    ctx.jit().k3_calls()
}

/// Launches a site makes with the incumbent before its trial starts: `ceil(trial_ns / saving_ns)`, the launches in which the saving `said`
/// pays what the trial costs, which is its `2 * trials` timed launches at [`luma_core::DeviceParams::timed_launch_ns`] each. A device whose timings
/// are not measured is not charged for them (0: the trial starts at once).
fn wait(ctx: &Context, said: Said) -> u64 {
    let trial_ns = 2.0 * f64::from(trials(ctx)) * ctx.params().timed_launch_ns;
    if trial_ns <= 0.0 {
        return 0;
    }
    // (A saving that is no number, or none, is never paid back: the wait is as long as can be counted.)
    if said.saving_ns.is_nan() {
        return u64::MAX;
    }
    (trial_ns / said.saving_ns.abs()).ceil() as u64
}

/// Calls a site may go without a launch or a timing before it is given up: as many as a route needs launches. A program that runs the
/// kernel less often than that (or from a plan that does not decide again) is not one a few timed launches can check.
fn patience(ctx: &Context) -> u64 {
    u64::from(trials(ctx)) + 1
}

/// Whether a launch of this thread can be timed on the device now: not captured into a recording (it would not run), not profiled (the
/// profile runs launches one by one and times them itself).
fn timeable(ctx: &Context) -> bool {
    ctx.caps().contains(Caps::TELEMETRY) && !ctx.recording_here() && !ctx.is_profiling()
}

/// Whether a launch of this thread can be measured now: [`timeable`], or recorded into a traced loop whose replays time it.
fn measurable(ctx: &Context) -> bool {
    timeable(ctx) || (ctx.caps().contains(Caps::TELEMETRY) && !ctx.is_profiling() && ctx.recording_marked())
}

/// The record of one site where the model overrode its incumbent.
#[derive(Debug)]
pub(crate) struct Override {
    class: Class,
    /// The length class (a power of two) the site was decided at.
    len_class: usize,
    incumbent: u8,
    challenger: u8,
    /// What the model said: its estimate of the challenger over its estimate of the incumbent (below `1 - m`).
    est_ratio: f64,
    /// The id the site's timings are kept under.
    site: u32,
    state: State,
    /// By route, how many replays of launches recorded with a mark have asked to be timed (the first of a route is not): the marks of the
    /// recordings of one route share it, so that a route gets `trials` timed replays however its recordings are replayed.
    issued: [std::sync::Arc<std::sync::atomic::AtomicU32>; 2],
    /// The count of sites that are timing their routes (see `Telemetry::begin_trial`), held while this one is.
    trying: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
}

impl Drop for Override {
    fn drop(&mut self) {
        self.give_back();
    }
}

/// What the model said where it overrode an incumbent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Said {
    /// Its estimate of the challenger over its estimate of the incumbent (below `1 - m`).
    pub(crate) ratio: f64,
    /// What it estimated one launch of the challenger saves over one of the incumbent, nanoseconds.
    pub(crate) saving_ns: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// Running the incumbent until the site has made as many launches as its trial costs (see [`Override::begin`]): the launches left.
    Waiting(u64),
    /// Timing the routes.
    Trying(Trial),
    /// The challenger is faster: it is the site's route.
    Kept,
    /// The incumbent is as fast or faster (or the timings said nothing twice): it is the site's route.
    Reverted,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Trial {
    /// Launches of each route (0 the incumbent's, 1 the challenger's), over both rounds: the first of each is not timed.
    launched: [u8; 2],
    /// Timed launches of each route.
    requested: [u8; 2],
    /// 0, then 1 once timings that disagreed were thrown away.
    round: u8,
    /// Decisions since the launches or the timings last moved.
    idle: u16,
    /// What has moved at the last decision: the routes launched, the timings asked for and the timings in.
    progress: u32,
    /// The call (`JitState::k3_calls`) at which something last moved.
    since: u64,
}

impl Override {
    /// Records that the model overrode `incumbent` with `challenger` at the site of `class` over `len_class` elements, as `said`. Counted;
    /// under [`Check::Measure`] the site runs the incumbent for [`wait`] launches and then starts timing its routes.
    pub(crate) fn begin(ctx: &Context, class: Class, len_class: usize, incumbent: u8, challenger: u8, said: Said) -> Override {
        ctx.count(Counter::Override);
        let state = if check(ctx) == Check::Measure { State::Waiting(wait(ctx, said)) } else { State::Kept };
        if let State::Waiting(wait) = state {
            super::w5trace::override_begun(ctx, class.name(), len_class, (incumbent, challenger), said, wait);
        }
        let mut site = Override { class, len_class, incumbent, challenger, est_ratio: said.ratio, site: 0, state, issued: Default::default(), trying: None };
        if site.state == State::Waiting(0) {
            site.start(ctx);
        }
        site
    }

    /// The site has made the launches its trial is worth: it starts timing its routes.
    fn start(&mut self, ctx: &Context) {
        let telemetry = &ctx.jit().telemetry;
        let now = calls(ctx);
        telemetry.keep_timing(now + trials(ctx) as u64 + 1);
        let trial = Trial { launched: [0; 2], requested: [0; 2], round: 0, idle: 0, progress: 0, since: now };
        (self.state, self.site, self.trying) = (State::Trying(trial), telemetry.site(), Some(telemetry.begin_trial()));
    }

    fn give_back(&mut self) {
        if let Some(trying) = self.trying.take() {
            trying.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether this is the site of `class` over `len_class` elements whose incumbent is `incumbent`.
    pub(crate) fn is(&self, class: Class, len_class: usize, incumbent: u8) -> bool {
        self.class == class && self.len_class == len_class && self.incumbent == incumbent
    }

    /// Whether this is a site of `class` over `len_class` elements, whatever its incumbent.
    pub(crate) fn is_len(&self, class: Class, len_class: usize) -> bool {
        self.class == class && self.len_class == len_class
    }

    /// Whether `route` is one of the site's two.
    pub(crate) fn has(&self, route: u8) -> bool {
        route == self.incumbent || route == self.challenger
    }

    /// The route a launch at the site runs now: the challenger's or the incumbent's once the site has settled, else the one the next timed
    /// launch is of (the routes alternate, the challenger first), and the incumbent while the timings are awaited.
    pub(crate) fn route(&mut self, ctx: &Context) -> u8 {
        if let State::Waiting(left) = self.state {
            if left > 0 {
                self.state = State::Waiting(left - 1);
                return self.incumbent;
            }
            self.start(ctx);
        }
        self.look(ctx);
        match self.state {
            State::Waiting(_) => unreachable!("a site that waited has started"),
            State::Kept => self.challenger,
            State::Reverted => self.incumbent,
            // (A launch that cannot be measured runs the incumbent: it would learn nothing.)
            State::Trying(trial) => {
                let k = trials(ctx);
                let trial = self.refreshed(ctx, trial);
                let wants = |which: usize| trial.launched[which] == 0 || trial.requested[which] < k;
                if wants(1) && trial.launched[1] <= trial.launched[0] && measurable(ctx) { self.challenger } else { self.incumbent }
            }
        }
    }

    /// `trial` with the timed replays that launches recorded with a mark have asked for since counted as requested.
    fn refreshed(&self, ctx: &Context, mut trial: Trial) -> Trial {
        let k = trials(ctx);
        for (requested, issued) in trial.requested.iter_mut().zip(&self.issued) {
            let timed = issued.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(1).min(u32::from(k)) as u8;
            *requested = (*requested).max(timed);
        }
        trial
    }

    /// A launch that runs `route` is made at the site: the tag it is to be timed under, if it is one of the timed launches. A launch that is
    /// recorded into a traced loop is marked instead, so that the replays of the recording time it (`tag` is `None`).
    pub(crate) fn commit(&mut self, ctx: &Context, route: u8) -> Option<SampleTag> {
        let State::Trying(trial) = self.state else { return None };
        let mut trial = self.refreshed(ctx, trial);
        let which = usize::from(route == self.challenger);
        trial.launched[which] = trial.launched[which].saturating_add(1);
        let mut tag = None;
        let key = RouteKey { site: self.site, route: which as u8 };
        if ctx.recording_here() {
            if trial.requested[which] < trials(ctx) && measurable(ctx) {
                ctx.mark_next_launch(Mark::new(key, u32::from(trials(ctx)), std::sync::Arc::clone(&self.issued[which])));
            }
        } else if trial.launched[which] > 1 && trial.requested[which] < trials(ctx) && timeable(ctx) {
            tag = ctx.jit().telemetry.begin_route(ctx, key);
            if tag.is_some() {
                trial.requested[which] += 1;
                ctx.count(Counter::OverrideTrial);
            }
        }
        self.state = State::Trying(trial);
        ctx.jit().telemetry.keep_timing(calls(ctx) + patience(ctx));
        tag
    }

    /// Settles the site if its timings are in (or it has waited for them as long as a batch holds).
    fn look(&mut self, ctx: &Context) {
        let State::Trying(trial) = self.state else { return };
        let mut trial = self.refreshed(ctx, trial);
        let k = trials(ctx);
        let telemetry = &ctx.jit().telemetry;
        let (incumbent, challenger) = (RouteKey { site: self.site, route: 0 }, RouteKey { site: self.site, route: 1 });
        if trial.requested == [k, k] {
            // The timings the backend has finished (never waits).
            telemetry.drain_pending(ctx);
        }
        let (i, c) = (telemetry.route_samples(incumbent), telemetry.route_samples(challenger));
        if i >= u32::from(k) && c >= u32::from(k) {
            return match (telemetry.route_steady(challenger, u32::from(k)), telemetry.route_steady(incumbent, u32::from(k))) {
                (Some(c), Some(i)) => self.settle(ctx, c <= i * KEEP_MARGIN, Some(c / i)),
                _ => self.unsteady(ctx, trial),
            };
        }
        let progress = trial.launched.iter().filter(|&&n| n > 0).count() as u32 + u32::from(trial.requested[0]) + u32::from(trial.requested[1]) + i + c;
        let now = calls(ctx);
        if progress != trial.progress {
            (trial.progress, trial.idle, trial.since) = (progress, 0, now);
            telemetry.keep_timing(now + patience(ctx));
        } else {
            trial.idle += 1;
            if u32::from(trial.idle) > BATCH_LIMIT || now.saturating_sub(trial.since) > patience(ctx) {
                return self.unsteady(ctx, trial);
            }
        }
        self.state = State::Trying(trial);
    }

    /// Timings that disagree (a slow window of the device, a contended run) or that never came decide nothing: the routes are timed again
    /// with fresh samples, once; the second time the incumbent stays.
    fn unsteady(&mut self, ctx: &Context, trial: Trial) {
        ctx.jit().telemetry.route_forget(self.site);
        if trial.round == 0 {
            let now = calls(ctx);
            ctx.jit().telemetry.keep_timing(now + patience(ctx));
            for issued in &self.issued {
                issued.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            self.state = State::Trying(Trial { requested: [0; 2], round: 1, idle: 0, progress: 0, since: now, ..trial });
        } else {
            self.settle(ctx, false, None);
        }
    }

    /// Ends the check: `kept` is whether the challenger stays, `measured` the challenger's median over the incumbent's, if there was one.
    fn settle(&mut self, ctx: &Context, kept: bool, measured: Option<f64>) {
        let telemetry = &ctx.jit().telemetry;
        self.give_back();
        telemetry.route_forget(self.site);
        self.state = if kept { State::Kept } else { State::Reverted };
        ctx.count(if kept { Counter::OverrideVerified } else { Counter::OverrideReverted });
        if let (false, Some(ratio)) = (kept, measured) {
            telemetry.observe_error(self.class.index(), (self.est_ratio / ratio - 1.0).abs());
        }
        super::w5trace::overridden(ctx, self.class.name(), self.len_class, (self.incumbent, self.challenger), self.est_ratio, measured, kept);
    }

    /// The id the site's timings are kept under (tests).
    #[cfg(test)]
    pub(crate) fn site_id(&self) -> u32 {
        self.site
    }

    /// Whether the site is timing its routes now.
    pub(crate) fn trying(&self) -> bool {
        matches!(self.state, State::Trying(_))
    }

    /// Whether the site has not settled: it waits for its trial or is in it.
    pub(crate) fn unsettled(&self) -> bool {
        matches!(self.state, State::Waiting(_) | State::Trying(_))
    }
}

/// A launch recorded into a traced loop for a site that is being checked: the replays of the recording time it as launches of `route`, up
/// to `timed` for the route in all (the first replay of the route is not timed: the kernel is cold).
#[derive(Debug)]
pub(crate) struct Mark {
    route: RouteKey,
    timed: u32,
    issued: std::sync::Arc<std::sync::atomic::AtomicU32>,
}

impl Mark {
    fn new(route: RouteKey, timed: u32, issued: std::sync::Arc<std::sync::atomic::AtomicU32>) -> Mark {
        Mark { route, timed, issued }
    }

    /// The tag the next replay of the launch is timed under, if it is one of the timed ones and the site is still being checked.
    pub(crate) fn tag(&self, ctx: &Context) -> Option<SampleTag> {
        if !ctx.jit().telemetry.trialing() || !timeable(ctx) {
            return None;
        }
        let replay = self.issued.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if replay == 0 || replay > self.timed {
            return None;
        }
        let tag = ctx.jit().telemetry.begin_route(ctx, self.route)?;
        ctx.count(Counter::OverrideTrial);
        Some(tag)
    }
}

/// Runs `launch`, a launch of the store kernel of `key` over `len` elements, timing it as a sample of its route if a site that is being
/// checked has it among its timed launches. One relaxed load more than the launch otherwise.
#[inline(always)]
pub(super) fn timed<T, E>(ctx: &Context, key: &FusedKey, len: usize, launch: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    if !ctx.jit().telemetry.timing(calls(ctx)) {
        return launch();
    }
    timed_trial(ctx, key, len, launch)
}

#[cold]
#[inline(never)]
fn timed_trial<T, E>(ctx: &Context, key: &FusedKey, len: usize, launch: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    let jit: &JitState = ctx.jit();
    let tag = jit.stage_commit(ctx, key, len).or_else(|| jit.coarsen_commit(ctx, key, len)).flatten();
    let launched = launch();
    if let Some(tag) = tag {
        jit.telemetry.finish_route(ctx, tag, launched.is_ok());
    }
    // (A launch that was not captured leaves its mark for the next one: it is dropped.)
    ctx.forget_mark();
    launched
}

#[cfg(test)]
mod tests;
