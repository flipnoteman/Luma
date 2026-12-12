//! Per-call-site laziness of library ops (W2-LAZY §5): whether a call of `matmul` (and, later, of the other families) starts its
//! launch at the call or when the value is used.
//!
//! A library op launches at its call unless its call site has *absorbed* an epilogue before (W3-U4, R4): a
//! GPU-bound product whose result is used late must start on the GPU while the host keeps recording, and one whose launch moves
//! with its consumer anyway gains nothing from starting early. A call is lazy where the table below says so.
//!
//! Whether a consumer will come cannot be known at the call, so a site probes: it makes one call lazy and sees what runs in its
//! kernel. How often it probes, how many lone forces it takes before it stops being lazy and how far it backs off after fruitless
//! probes are the break-evens of what a probe costs against what a site that absorbs gains (wave 5b-2, [`super::probing`]); they are
//! derived per site from the device parameters when a probe starts, and kept in [`Economy`].
//!
//! The table is one word per slot, read and written without a lock: a race only costs a wrong answer (a launch a little early or
//! late), never a wrong result.

use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::numerics::Numerics;

/// Whether the numerics let a rule of tier 2 rewrite a product or a reduction that is not forced yet.
#[inline(always)]
pub(crate) fn wants_unforced(numerics: &Numerics) -> bool {
    numerics.reassociate || numerics.reformulate
}

/// What a call does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Laziness {
    /// Launch at the call.
    Eager,
    /// Make a value that launches when it is used.
    Lazy,
}

/// Where a call's slot is, for [`Sites::note_forced_alone`], and whether the call is the probe of its site or the first it makes (see
/// [`Sites::set_economy`]). [`SiteSlot::NONE`] for a call that has none (a recording, numerics that want the product unforced, an `explain`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SiteSlot(u16);

impl SiteSlot {
    pub(crate) const NONE: SiteSlot = SiteSlot(u16::MAX);
    /// The first call of an `explain` at a site that was not called: it has no slot (nothing is counted) and decides as the first call of
    /// the site does outside (see [`probing::note`](super::probing::note)).
    pub(crate) const EXPLAINED_FIRST: SiteSlot = SiteSlot(Self::FIRST | Self::UNCOUNTED);
    /// Set on the slot of a call that probes.
    const PROBE: u16 = 0x4000;
    /// Set on the slot of the first call of a site.
    const FIRST: u16 = 0x2000;
    /// Set on a slot that is none of the table's.
    const UNCOUNTED: u16 = 0x1000;
    const INDEX: u16 = (SLOTS - 1) as u16;

    /// The slot's position in the table (out of it for a call that has none).
    const fn index(self) -> usize {
        if self.0 & Self::UNCOUNTED != 0 {
            usize::MAX
        } else {
            (self.0 & Self::INDEX) as usize
        }
    }

    /// Whether this call probes: the economy's first probe and then one every period (see [`Sites::decide_site`]).
    pub(crate) const fn is_probe(self) -> bool {
        self.0 != Self::NONE.0 && self.0 & Self::PROBE != 0
    }

    /// Whether this is the first call of its site (or of an `explain` of a site that was not called): the call that tells the site what its
    /// products are (see [`Sites::set_economy`]).
    pub(crate) const fn is_first(self) -> bool {
        self.0 != Self::NONE.0 && self.0 & Self::FIRST != 0
    }
}

/// Slots of the table; a power of two.
const SLOTS: usize = 1024;

/// The constants of probing at one site, in the units the table counts in (see [`super::probing`] for what they derive from).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Economy {
    /// The site probes at its call number `(1 << first_log2) - 1` (counted from 0: its first call when `first_log2` is 0) and every
    /// `1 << period_log2` calls after it (a power of two so that the test is a mask).
    pub(crate) period_log2: u8,
    /// The log2 of the calls (plus one) the site waits for its first probe: the one-off host work of the lazy route (the form of the product
    /// lowered, its kernels looked up, code the eager call does not run) against what a call of the site gains (see [`super::probing`]).
    /// The calls it waits for launch at the call.
    pub(crate) first_log2: u8,
    /// A lazy site that was forced with nothing absorbed this many times in a row goes back to eager.
    pub(crate) alone_limit: u8,
    /// From its fourth probe on, a probe that finds nothing to attach to doubles the number of probe periods the site waits for the
    /// next one, this many times (a probe forces a lazy product alone, and the buffer it takes late at the force shifts the pool order
    /// of a loop of products: on wgpu every launch after it binds other buffers than the iteration before, a bind group each).
    pub(crate) max_backoff: u8,
}

impl Economy {
    /// Longest period the table counts: its calls are 16 bits.
    pub(crate) const MAX_PERIOD_LOG2: u8 = 15;
    /// Most doublings the table keeps: the periods waited are 3 bits of the word.
    pub(crate) const MAX_BACKOFF: u8 = 6;
    /// A site that never measured its probe (its first probe was never forced): it probes at every call, commits to nothing and
    /// backs off from nothing.
    const UNSET: Economy = Economy { period_log2: 0, first_log2: 0, alone_limit: 1, max_backoff: 0 };
    const SET: u32 = 1 << 31;
    /// The constants the sites had before they were derived (wave 5b-2): a probe every 256 calls, sixteen lone forces in a row, three
    /// doublings. What a site keeps where the model does not price its probe (see [`Sites::note_planned`]).
    pub(crate) const INCUMBENT: Economy = Economy { period_log2: 8, first_log2: 0, alone_limit: 16, max_backoff: 3 };

    /// The word: the mask of the period's calls (`period - 1`) in the low half, so that the call that tests it reads no more than a
    /// load and a mask; an unset economy is mask 0, a probe at every call.
    const fn pack(self) -> u32 {
        Self::SET | ((1u32 << self.period_log2) - 1) | (self.alone_limit as u32) << 16 | (self.max_backoff as u32 & 0x7) << 24 | (self.first_log2 as u32 & 0xf) << 27
    }

    const fn unpack(word: u32) -> Economy {
        if word & Self::SET == 0 {
            return Self::UNSET;
        }
        Economy { period_log2: (word & 0xffff).count_ones() as u8, first_log2: ((word >> 27) & 0xf) as u8, alone_limit: (word >> 16) as u8, max_backoff: ((word >> 24) & 0x7) as u8 }
    }

    /// The most `idle` counts: three probes that found nothing, then one per doubling (see [`State::IDLE`]).
    const fn idle_cap(self) -> u8 {
        self.max_backoff + 2
    }

    /// The calls a site makes before its first probe.
    const fn wait(self) -> u32 {
        (1u32 << self.first_log2) - 1
    }
}

/// What `decide_site` is told about the probe period: tests give a fixed one, and the table reads each site's own [`Economy`].
pub(crate) const DERIVED: u32 = u32::MAX;

/// One site's state, packed in a word: `tag:u16 | idle:u8 | waited:u8 | absorbed:u8 | alone:u8 | calls:u16` (low bits
/// last). `idle` counts the probes that found nothing (up to [`Economy::idle_cap`]) and `waited` the probe periods passed since the last.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct State(u64);

impl State {
    const fn fresh(tag: u32) -> State {
        State(((tag & 0xffff) as u64) << 48)
    }

    const fn tag(self) -> u32 {
        (self.0 >> 48) as u32
    }

    const fn byte(self, at: u32) -> u8 {
        (self.0 >> at) as u8
    }

    const fn with(self, at: u32, value: u8) -> State {
        State(self.0 & !(0xff << at) | (value as u64) << at)
    }

    const ALONE: u32 = 16;
    const ABSORBED: u32 = 24;
    const WAITED: u32 = 32;
    const IDLE: u32 = 40;
    /// In the byte of `IDLE` (whose count stays far below it): the last probe has told the site nothing yet (no force, no absorption).
    const PENDING: u8 = 0x80;
    /// In the byte of `WAITED` (whose count stays far below it): a chain over a product of the site has run in the product's kernel.
    const RAN_IN_KERNEL: u8 = 0x80;

    const fn calls(self) -> u16 {
        self.0 as u16
    }

    const fn with_calls(self, calls: u16) -> State {
        State(self.0 & !0xffff | calls as u64)
    }

    /// The probes in a row that found nothing (up to [`Economy::idle_cap`]).
    const fn idle(self) -> u8 {
        self.byte(Self::IDLE) & !Self::PENDING
    }

    /// Whether the last probe has told the site nothing: a product that a fused reduce or a rule consumed is never forced as a
    /// product, so it reports neither an absorption nor a lone force. The next probe counts it as one that found nothing.
    const fn pending(self) -> bool {
        self.byte(Self::IDLE) & Self::PENDING != 0
    }

    /// `IDLE` set to `idle`, with nothing pending.
    const fn with_idle(self, idle: u8) -> State {
        self.with(Self::IDLE, idle)
    }

    /// The lone forces so far.
    const fn alone(self) -> u8 {
        self.byte(Self::ALONE)
    }

    /// The probe periods waited since the last probe.
    const fn waited(self) -> u8 {
        self.byte(Self::WAITED) & !Self::RAN_IN_KERNEL
    }

    /// Whether a chain over a product of the site has run in the product's kernel (see [`Sites::note_chain_ran_plain`]).
    const fn ran_in_kernel(self) -> bool {
        self.byte(Self::WAITED) & Self::RAN_IN_KERNEL != 0
    }

    /// `WAITED` set to `waited`, the flag kept.
    const fn with_waited(self, waited: u8) -> State {
        self.with(Self::WAITED, waited | (self.byte(Self::WAITED) & Self::RAN_IN_KERNEL))
    }

    /// Whether the site fused an epilogue before: a lazy value has something to attach to there.
    const fn attached(self) -> bool {
        self.byte(Self::ABSORBED) > 0
    }
}

/// A call site hashed: its slot and the tag that tells two sites of one slot apart.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SiteKey {
    slot: u16,
    tag: u32,
}

impl SiteKey {
    /// The key of a call site: the slot from the high bits of the mixed [`site_id`](crate::gpu::hash::site_id) (a hash of where the call is
    /// in the source, so that the slots of the sites do not move with the layout of the binary) and the tag from its low bits.
    #[inline]
    pub(crate) fn of(location: &'static Location<'static>) -> SiteKey {
        let at = crate::gpu::hash::site_id(location);
        SiteKey { slot: (at.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as u16, tag: (at & 0xffff) as u32 }
    }
}

/// The per-site table of one context.
pub(crate) struct Sites {
    slots: [AtomicU64; SLOTS],
    /// Each slot's [`Economy`], packed: written by the probe that starts a lazy stretch, read by every call and force of the site. A
    /// slot of another site reads the economy of the one before it until its first probe writes its own.
    economies: [AtomicU32; SLOTS],
    /// Per slot, the tag (plus one) of the site that asked for the kernel that applies an epilogue (see `Sites::first_epilogue_ask`): two
    /// sites of one slot each ask once, as each has its own state in the table.
    asked: [AtomicU32; SLOTS],
    /// The host time, in ns, spent creating buffers the pool had none idle for (see [`Sites::time_alloc`]).
    alloc_ns: AtomicU64,
    /// `Context::explain` is running: every call that asks is lazy.
    explaining: AtomicBool,
    /// `LUMA_SAFE`: every call launches at the call (but while `explain` runs).
    policy: crate::context::Policy,
    /// What tests force: see [`Sites::force`].
    #[cfg(test)]
    forced: std::sync::atomic::AtomicU8,
    /// The probe period of tests: see [`Sites::set_probe_every`].
    #[cfg(test)]
    probe_every: AtomicU32,
}

impl std::fmt::Debug for Sites {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sites").field("slots", &SLOTS).finish_non_exhaustive()
    }
}

impl Default for Sites {
    fn default() -> Self {
        Sites::new(crate::context::Policy::resolve(false))
    }
}

impl Sites {
    pub(crate) fn new(policy: crate::context::Policy) -> Self {
        Sites {
            policy,
            slots: std::array::from_fn(|_| AtomicU64::new(0)),
            economies: std::array::from_fn(|_| AtomicU32::new(0)),
            asked: std::array::from_fn(|_| AtomicU32::new(0)),
            alloc_ns: AtomicU64::new(0),
            explaining: AtomicBool::new(false),
            #[cfg(test)]
            forced: std::sync::atomic::AtomicU8::new(0),
            #[cfg(test)]
            probe_every: AtomicU32::new(DERIVED),
        }
    }
}

impl Sites {
    /// Starts or ends an `explain` (see `Sites::decide`).
    pub(crate) fn set_explaining(&self, on: bool) {
        self.explaining.store(on, Ordering::Relaxed);
    }

    /// Whether a lazy call without a slot is the site's decision taken for it by `explain` (see [`Sites::decide`]), and so is subject to the cost veto of
    /// a site's lazy product, and not a call that numerics force lazy.
    pub(crate) fn explains_as_site(&self, numerics: &Numerics) -> bool {
        self.explaining.load(Ordering::Relaxed) && !wants_unforced(numerics)
    }

    /// Whether the call at `location` launches now or when its value is used, and the slot to tell [`Sites::note_forced_alone`] about.
    ///
    /// A recording is always eager: a launch made for a loop body is part of the loop, and a lazy one would be recorded wherever it is
    /// first used. Otherwise a call is lazy where the slot absorbed or partnered, and for the probe of every probe-period-th call
    /// (counted before it is incremented, so the first call of a site probes).
    ///
    /// Under numerics that let a rule reassociate or reformulate, a product (and a reduction) is lazy whatever the site says, so that
    /// the rules of tier 2 (sum of a product, chain order) find the producers unforced (W3-R4R5).
    #[inline]
    pub(crate) fn decide(&self, location: &'static Location<'static>, recording: bool, numerics: &Numerics) -> (Laziness, SiteSlot) {
        if recording {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        #[cfg(test)]
        if self.forced.load(Ordering::Relaxed) == 2 {
            return (Laziness::Lazy, SiteSlot::NONE);
        }
        // The numerics of tier 2 want every product unforced, whatever the site says.
        let explaining = self.explaining.load(Ordering::Relaxed);
        if !self.policy.online() {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        if wants_unforced(numerics) {
            return (Laziness::Lazy, SiteSlot::NONE);
        }
        // `Context::explain` observes: a call gets the decision it would get outside it (the site's, state untouched, and the cost veto of
        // `lazy::lazy_costs_more_than_it_saves`), so that what runs, and the rounding of what it computes, is what ran without it. A product that
        // runs eager is no form for the rules of tier 2 to see, as outside `explain`.
        if explaining {
            #[cfg(test)]
            let probe_every = self.probe_every.load(Ordering::Relaxed);
            #[cfg(not(test))]
            let probe_every = DERIVED;
            #[cfg(test)]
            if self.forced.load(Ordering::Relaxed) == 1 {
                return (Laziness::Eager, SiteSlot::NONE);
            }
            let site = SiteKey::of(location);
            return if !self.peek_site(site, probe_every) { (Laziness::Eager, SiteSlot::NONE) } else { (Laziness::Lazy, if self.is_new(site) { SiteSlot::EXPLAINED_FIRST } else { SiteSlot::NONE }) };
        }
        #[cfg(test)]
        if self.forced.load(Ordering::Relaxed) == 1 {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        #[cfg(test)]
        let probe_every = self.probe_every.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let probe_every = DERIVED;
        self.decide_site(SiteKey::of(location), probe_every)
    }

    /// Makes every call of tests lazy (`Some(Laziness::Lazy)`) or eager (`Some(Laziness::Eager)`) whatever its site says (a recording
    /// stays eager, and numerics that want the product unforced keep it lazy), or reads the sites again (`None`).
    #[cfg(test)]
    pub(crate) fn force(&self, laziness: Option<Laziness>) {
        let code = match laziness {
            None => 0,
            Some(Laziness::Eager) => 1,
            Some(Laziness::Lazy) => 2,
        };
        self.forced.store(code, Ordering::Relaxed);
    }

    /// `ctx` with [`Sites::force`] set to `laziness`.
    #[cfg(test)]
    pub(crate) fn forced(ctx: crate::context::Context, laziness: Laziness) -> crate::context::Context {
        ctx.jit().sites.force(Some(laziness));
        ctx
    }

    /// `ctx` on a device whose kernels are slow enough that a product of any size saves more by staying lazy than the lazy route costs the
    /// host (see `lazy_costs_more_than_it_saves`: a product of a few elements on a GPU, whose launch is the whole of its cost, launches at
    /// the call, which is what the tests of the site's own decision are not about).
    #[cfg(test)]
    pub(crate) fn where_lazy_pays(ctx: crate::context::Context) -> crate::context::Context {
        ctx.set_cost_model(ctx.cost_model().with(|model| model.bandwidth_gbs = 1e-3));
        ctx
    }

    /// Sets the probe period of tests (0: never, [`DERIVED`]: each site's own).
    #[cfg(test)]
    pub(crate) fn set_probe_every(&self, every: u32) {
        self.probe_every.store(every, Ordering::Relaxed);
    }

    /// The [`Economy`] of `slot`.
    #[inline]
    fn economy(&self, slot: SiteSlot) -> Economy {
        self.economies.get(slot.index()).map_or(Economy::UNSET, |word| Economy::unpack(word.load(Ordering::Relaxed)))
    }

    /// The first call of a site, or a call that probes, measured what a probe costs and what the site gains: from now on the site waits for
    /// its first probe, probes, stops being lazy and backs off by `economy` (a probe keeps the wait the first call measured). Any other slot:
    /// nothing happens (a lazy call that is no probe changes nothing).
    pub(crate) fn set_economy(&self, slot: SiteSlot, economy: Economy) {
        if (slot.is_probe() || slot.is_first())
            && let Some(word) = self.economies.get(slot.index())
        {
            let first_log2 = if slot.is_first() { economy.first_log2 } else { Economy::unpack(word.load(Ordering::Relaxed)).first_log2 };
            word.store(Economy { first_log2, ..economy }.pack(), Ordering::Relaxed);
        }
    }

    /// Whether the first call of a site waits as its economy says (tests that fix the probe period have none wait).
    pub(crate) fn waits_for_first(&self) -> bool {
        #[cfg(test)]
        return self.probe_every.load(Ordering::Relaxed) == DERIVED;
        #[cfg(not(test))]
        true
    }

    /// The first call of the site of `slot` was made at the call, not as the probe it was decided to be: the economy it measured says to wait.
    /// What the probe would have left to find out (a lazy value forced, or not) is not asked of it.
    pub(crate) fn note_deferred(&self, slot: SiteSlot) {
        let Some(cell) = self.slots.get(slot.index()) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        cell.store(state.with_idle(state.idle()).0, Ordering::Relaxed);
    }

    /// The first probe of a site found the one-off work of the lazy route priced higher than the site assumed at its first call (the backend
    /// has timed a compile since): the site waits for `1 << wait_log2` calls, less one, before it probes, and this call, the first probe of
    /// its economy, launches at the call (`true`). A site that has probed has built the kernels of its lazy route, and the eager route's
    /// are what a site that waited has built: only the call the economy's wait ends with is asked.
    pub(crate) fn defer_probe(&self, slot: SiteSlot, wait_log2: u8) -> bool {
        let (Some(cell), Some(word)) = (self.slots.get(slot.index()), self.economies.get(slot.index())) else { return false };
        // This call was counted when it was decided: its number is the count before it.
        let call = u32::from(State(cell.load(Ordering::Relaxed)).calls()).saturating_sub(1);
        let economy = Economy::unpack(word.load(Ordering::Relaxed));
        if call != economy.wait() || call >= (1u32 << wait_log2) - 1 {
            return false;
        }
        word.store(Economy { first_log2: wait_log2, ..economy }.pack(), Ordering::Relaxed);
        self.note_deferred(slot);
        true
    }

    /// [`Sites::decide`] for the slot `key` names; `probe_every` is a fixed period (a power of two, 0 for never) or [`DERIVED`].
    pub(crate) fn decide_site(&self, key: SiteKey, probe_every: u32) -> (Laziness, SiteSlot) {
        let (state, lazy, probe) = self.step_site(key, probe_every);
        self.slots[usize::from(key.slot)].store(state.with_calls(state.calls().wrapping_add(1)).0, Ordering::Relaxed);
        let first = if state.calls() == 0 { SiteSlot::FIRST } else { 0 };
        (if lazy { Laziness::Lazy } else { Laziness::Eager }, SiteSlot(key.slot | if probe { SiteSlot::PROBE } else { 0 } | first))
    }

    /// Whether no call of the site was counted yet.
    fn is_new(&self, key: SiteKey) -> bool {
        let seen = State(self.slots[usize::from(key.slot)].load(Ordering::Relaxed));
        seen.tag() != key.tag || seen.calls() == 0
    }

    /// Whether the next call of the site would be lazy, as [`Sites::decide_site`] decides it, with nothing changed (what `explain` asks).
    fn peek_site(&self, key: SiteKey, probe_every: u32) -> bool {
        self.step_site(key, probe_every).1
    }

    /// The state of the site after the decision of its next call (before the call is counted), whether the call is lazy and whether it probes.
    fn step_site(&self, key: SiteKey, probe_every: u32) -> (State, bool, bool) {
        let index = usize::from(key.slot);
        let cell = &self.slots[index];
        let seen = State(cell.load(Ordering::Relaxed));
        // A slot of another site is reset: collisions cost speed, not correctness.
        let state = if seen.tag() == key.tag { seen } else { State::fresh(key.tag) };
        let economy_word = self.economies[index].load(Ordering::Relaxed);
        let (probing, mask, wait) = if probe_every == DERIVED { (true, economy_word & 0xffff, Economy::unpack(economy_word).wait()) } else { (probe_every != 0, probe_every.wrapping_sub(1), 0) };
        let calls = u32::from(state.calls());
        let period = probing && calls >= wait && (calls - wait) & mask == 0;
        // The last probe told the site nothing: it found nothing, as far as the site can know.
        let state = if period && state.pending() { state.with_idle(state.idle().saturating_add(1).min(Economy::unpack(economy_word).idle_cap())) } else { state };
        // A site whose first three probes found nothing waits for every second, fourth, eighth period (see [`Economy::max_backoff`]): an
        // early probe may find the kernel of an epilogue still compiling.
        let waited = state.waited();
        let probe = period && u16::from(waited) + 1 >= 1 << state.idle().saturating_sub(2);
        let state = if period { state.with_waited(if probe { 0 } else { waited + 1 }) } else { state };
        let state = if probe { state.with(State::IDLE, state.byte(State::IDLE) | State::PENDING) } else { state };
        let lazy = state.attached() || probe;
        (state, lazy, probe)
    }

    /// Whether this is the first time the site of `slot` asks for the kernel of its epilogue (a site without a slot always asks). The site
    /// is the one whose state the slot holds (its call was counted when it was decided): a site that shares its slot with another is not
    /// taken to have asked because that one did, which let the kernel's build depend on where the binary placed the two call sites.
    pub(crate) fn first_epilogue_ask(&self, slot: SiteSlot) -> bool {
        let (Some(asked), Some(state)) = (self.asked.get(slot.index()), self.slots.get(slot.index())) else { return true };
        let site = State(state.load(Ordering::Relaxed)).tag() + 1;
        asked.swap(site, Ordering::Relaxed) != site
    }

    /// Runs `create`, the creation of a buffer the pool had none idle for, and adds the host time it took to [`Sites::alloc_ns`].
    pub(crate) fn time_alloc<T>(&self, create: impl FnOnce() -> T) -> T {
        let started = std::time::Instant::now();
        let made = create();
        self.alloc_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        made
    }

    /// The host time, in ns, that creating buffers has taken so far: what a lone force that grew the pool paid for it is the difference of
    /// two readings (a new buffer of 1 MiB took 0.34 ms on wgpu, an RTX 3080 Laptop).
    pub(crate) fn alloc_ns(&self) -> u64 {
        self.alloc_ns.load(Ordering::Relaxed)
    }

    /// A lazy value of `slot` was forced with nothing absorbed into it: at [`Economy::alone_limit`] of them the site goes back to eager.
    /// `ticks` is what the force cost, in lone forces of the model (`super::probing::lone_force_ticks`: one where it cost no more than
    /// the model's, more where it grew the pool).
    pub(crate) fn note_forced_alone(&self, slot: SiteSlot, ticks: u8) {
        self.note_lone(slot, self.economy(slot).alone_limit, ticks);
    }

    /// A lazy value of `slot` was planned by a rule of tier 2 (a diagonal of a product, a chain in another order) instead of being run:
    /// what that gains or costs is the rule's own, over the product it replaces, which the probe's economy does not price (a rule may
    /// cost more than the product on a device: `rules/diag_product` 1024^2 on wgpu, 0.37 ms run, 1.2 ms planned). The site keeps the
    /// incumbent's [`Economy::INCUMBENT`] until the rules are on the model.
    pub(crate) fn note_planned(&self, slot: SiteSlot) {
        if let Some(word) = self.economies.get(slot.index()) {
            word.store(Economy::INCUMBENT.pack(), Ordering::Relaxed);
        }
        self.note_lone(slot, Economy::INCUMBENT.alone_limit, 1);
    }

    fn note_lone(&self, slot: SiteSlot, limit: u8, ticks: u8) {
        let Some(cell) = self.slots.get(slot.index()) else { return };
        let mut economy = self.economy(slot);
        let state = State(cell.load(Ordering::Relaxed));
        let alone = state.alone().saturating_add(ticks);
        let limit_reached = alone >= limit;
        // A force that cost more than the model's lone force (`ticks` of them) is a probe that cost more than the economy priced: the site
        // backs off by the doublings of what it cost over the host work it is made of (`Economy::max_backoff`, with the measured cost where
        // the model had its own), and a site that gave up waits all of them at once: its probes were not cheap, so that waiting them out
        // in three cheap ones, as the model's would be, is not paid for.
        let priced = ticks > 1 && self.economies.get(slot.index()).is_some_and(|word| word.load(Ordering::Relaxed) & Economy::SET != 0);
        if priced {
            let measured = (1u32 << economy.max_backoff) + u32::from(ticks) - 1;
            economy.max_backoff = (measured.next_power_of_two().ilog2() as u8).clamp(economy.max_backoff, Economy::MAX_BACKOFF);
            self.economies[slot.index()].store(economy.pack(), Ordering::Relaxed);
        }
        // A probe that found nothing to attach to makes the next one wait longer (`Economy::max_backoff`), and so does a lazy stretch
        // that ends this way (it found nothing either): the probes that start the next one back off as well.
        let idle = if priced && limit_reached {
            economy.idle_cap()
        } else if state.attached() && !limit_reached {
            state.idle()
        } else {
            state.idle().saturating_add(1).min(economy.idle_cap())
        };
        let state = state.with_idle(idle);
        let next = if limit_reached { state.with(State::ALONE, 0).with(State::ABSORBED, 0) } else { state.with(State::ALONE, alone) };
        cell.store(next.0, Ordering::Relaxed);
    }

    /// A lazy value of `slot` had an epilogue absorbed into it (W3-U4): the site stays lazy.
    pub(crate) fn note_absorbed(&self, slot: SiteSlot) {
        self.bump(slot, State::ABSORBED);
        let Some(cell) = self.slots.get(slot.index()) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        cell.store(state.with(State::WAITED, state.byte(State::WAITED) | State::RAN_IN_KERNEL).0, Ordering::Relaxed);
    }

    /// A chain over a lazy product of `slot` was found to run plain for good: a later step reads a reduction of the chain itself
    /// (`s - s.max_axis(0)`), so the chain is read before it could run in the product's kernel. A site none of whose chains has run in a
    /// kernel yet returns to eager at once: its laziness was only the chance [`Sites::note_chain`] gave the first chain, and waiting for
    /// the lone forces cost the first calls of such a program for nothing, on any device: the host work of the lazy route and the buffers
    /// each lone force takes late (cuda `attention/single` T128 first_ms 0.072 ms against 0.5.2's 0.046, RTX 3090; wgpu `attention/heads`
    /// H8 T512 1.04 against 1.65 ms, RTX 3080 Laptop: two new 1 MiB buffers at 0.34 ms each). A site that has run a chain in a kernel is
    /// left as it is: its product's lone force is counted where it is recorded.
    pub(crate) fn note_chain_ran_plain(&self, slot: SiteSlot) {
        let Some(cell) = self.slots.get(slot.index()) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        if state.ran_in_kernel() {
            return;
        }
        let economy = self.economy(slot);
        let idle = state.idle().saturating_add(1).min(economy.idle_cap());
        cell.store(state.with(State::ALONE, 0).with(State::ABSORBED, 0).with(State::IDLE, idle).0, Ordering::Relaxed);
        // Nothing of the site's chains can run in the product's kernel (a later step reads a reduction of the chain itself): no probe
        // can find a consumer that gains, so none is made until the call counter wraps (the table counts 16 bits) and the site is
        // measured again.
        if let Some(word) = self.economies.get(slot.index()) {
            word.store(Economy { period_log2: Economy::MAX_PERIOD_LOG2, ..economy }.pack(), Ordering::Relaxed);
        }
    }

    /// A chain of elementwise steps was made over a lazy value of `slot` (deferred absorption, W4): a site that has not found waiting
    /// idle yet is lazy, so that the chain may run in the product's kernel, but nothing is learned. Whether it does is noted when the
    /// product is forced ([`Sites::note_absorbed`] where it did, [`Sites::note_forced_alone`] where it ran plain), so a site whose
    /// chains keep running plain returns to eager after [`Economy::alone_limit`] forces, as any lazy site that gains nothing; from then on
    /// (`idle`) its probes are single calls again, until one finds a chain that runs in a kernel.
    pub(crate) fn note_chain(&self, slot: SiteSlot) {
        let Some(cell) = self.slots.get(slot.index()) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        if state.byte(State::ABSORBED) == 0 && state.idle() == 0 {
            cell.store(state.with(State::ABSORBED, 1).0, Ordering::Relaxed);
        }
    }

    fn bump(&self, slot: SiteSlot, at: u32) {
        let Some(cell) = self.slots.get(slot.index()) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        // The slot may belong to another site by now: a wrong answer costs speed, never correctness.
        cell.store(state.with(at, state.byte(at).saturating_add(1)).with(State::ALONE, 0).with(State::IDLE, 0).0, Ordering::Relaxed);
    }

    /// Marks the slot of `key` as one that absorbed `absorbed` epilogues (what W3-U4 and R4 write).
    #[cfg(test)]
    pub(crate) fn set_attached(&self, key: SiteKey, absorbed: u8) {
        let cell = &self.slots[usize::from(key.slot)];
        let seen = State(cell.load(Ordering::Relaxed));
        let state = if seen.tag() == key.tag { seen } else { State::fresh(key.tag) };
        cell.store(state.with(State::ABSORBED, absorbed).0, Ordering::Relaxed);
    }

    /// Whether the slot of `key` has an economy: a call told it (tests).
    #[cfg(test)]
    pub(crate) fn has_economy(&self, key: SiteKey) -> bool {
        self.economies[usize::from(key.slot)].load(Ordering::Relaxed) & Economy::SET != 0
    }

    /// Gives the slot of `key` the economy `economy` (tests).
    #[cfg(test)]
    pub(crate) fn set_economy_of(&self, key: SiteKey, economy: Economy) {
        self.economies[usize::from(key.slot)].store(economy.pack(), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn here() -> &'static Location<'static> {
        Location::caller()
    }

    fn sites_without_probes() -> Sites {
        let sites = Sites::default();
        sites.set_probe_every(0);
        sites
    }

    const KEY: SiteKey = SiteKey { slot: 7, tag: 0xABCD };

    const FIXED: Economy = Economy::INCUMBENT;

    /// A table whose site `KEY` has the economy `FIXED`.
    fn keyed() -> Sites {
        let sites = Sites::default();
        sites.set_economy_of(KEY, FIXED);
        sites
    }

    #[test]
    fn an_economy_survives_its_packing_and_an_unset_one_probes_at_every_call() {
        for economy in [Economy { period_log2: 0, first_log2: 0, alone_limit: 1, max_backoff: 0 }, FIXED, Economy { period_log2: Economy::MAX_PERIOD_LOG2, first_log2: 3, alone_limit: 255, max_backoff: Economy::MAX_BACKOFF }] {
            assert_eq!(Economy::unpack(economy.pack()), economy);
        }
        let sites = Sites::default();
        assert_eq!(lazy_calls_of(&sites, 5), [1, 2, 3, 4, 5]);
    }

    fn lazy_calls_of(sites: &Sites, calls: usize) -> Vec<usize> {
        (1..=calls).filter(|_| sites.decide_site(KEY, DERIVED).0 == Laziness::Lazy).collect()
    }

    #[test]
    fn explain_takes_the_decision_a_call_would_get_and_leaves_the_site_as_it_was() {
        let sites = Sites::default();
        sites.set_probe_every(256);
        let numerics = Numerics::default();
        let site = here();
        // Calls inside an `explain` decide as the call outside it would (the first of a site probes, then it is eager), and are not counted:
        // the site's own calls go on as if the explained ones had not been made.
        sites.set_explaining(true);
        let explained: Vec<Laziness> = (0..3).map(|_| sites.decide(site, false, &numerics).0).collect();
        assert_eq!(explained, [Laziness::Lazy; 3], "the first call of a site probes, however often it is asked inside explain");
        assert_eq!(sites.decide(site, false, &numerics).1, SiteSlot::EXPLAINED_FIRST, "and is told so, with no slot to count in");
        sites.set_explaining(false);
        assert_eq!(sites.decide(site, false, &numerics).0, Laziness::Lazy, "the first call outside is still the site's first");
        assert_eq!(sites.decide(site, false, &numerics).0, Laziness::Eager);
        sites.set_explaining(true);
        assert_eq!(sites.decide(site, false, &numerics).0, Laziness::Eager, "and a site that is eager outside is eager inside");
        assert_eq!(sites.decide(site, false, &numerics).1, SiteSlot::NONE, "no slot is handed out: nothing is counted");
    }

    #[test]
    fn an_unseen_site_is_eager() {
        let (laziness, slot) = sites_without_probes().decide(here(), false, &Numerics::default());
        assert_eq!(laziness, Laziness::Eager);
        assert_ne!(slot, SiteSlot::NONE);
    }

    #[test]
    fn a_site_with_absorption_is_lazy() {
        let sites = keyed();
        for absorbed in [1, 3] {
            sites.set_attached(KEY, absorbed);
            assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy, "absorbed {absorbed}");
        }
        sites.set_attached(KEY, 0);
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn a_lazy_site_forced_alone_sixteen_times_returns_to_eager() {
        let sites = keyed();
        sites.set_attached(KEY, 1);
        for round in 0..FIXED.alone_limit {
            let (laziness, slot) = sites.decide_site(KEY, 0);
            assert_eq!(laziness, Laziness::Lazy, "call {round}");
            sites.note_forced_alone(slot, 1);
        }
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
        // Reset for good: nothing is left to absorb again until a writer says so.
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn a_site_whose_products_rules_plan_keeps_the_incumbent_limit_whatever_its_economy() {
        let sites = keyed();
        sites.set_economy_of(KEY, Economy { period_log2: 8, first_log2: 0, alone_limit: 255, max_backoff: 3 });
        sites.set_attached(KEY, 1);
        for round in 0..Economy::INCUMBENT.alone_limit {
            let (laziness, slot) = sites.decide_site(KEY, 0);
            assert_eq!(laziness, Laziness::Lazy, "call {round}");
            sites.note_planned(slot);
        }
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
        assert_eq!(sites.economy(SiteSlot(KEY.slot)), Economy::INCUMBENT, "and probes at the incumbent's period");
    }

    #[test]
    fn a_lone_force_that_cost_more_ticks_brings_the_site_back_to_eager_sooner() {
        let sites = keyed();
        sites.set_attached(KEY, 1);
        let (laziness, slot) = sites.decide_site(KEY, 0);
        assert_eq!(laziness, Laziness::Lazy);
        sites.note_forced_alone(slot, FIXED.alone_limit);
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager, "one force that cost the whole limit");
    }

    #[test]
    fn a_lone_force_that_cost_far_more_than_the_model_makes_the_site_wait_the_backoff_of_what_it_cost() {
        let sites = keyed();
        sites.set_economy_of(KEY, Economy { period_log2: 0, first_log2: 0, alone_limit: 14, max_backoff: 3 });
        sites.set_attached(KEY, 1);
        let (laziness, slot) = sites.decide_site(KEY, DERIVED);
        assert_eq!(laziness, Laziness::Lazy);
        // 800 times the host work of a lone force (0.34 ms against 0.4 us): ten doublings, at most the table's.
        sites.note_forced_alone(slot, 255);
        assert_eq!(sites.economy(SiteSlot(KEY.slot)).max_backoff, Economy::MAX_BACKOFF);
        // The site waits `1 << max_backoff` calls for its next probe, where a site that backs off by the model's economy probes at its next.
        let lazy_calls = (0..63).filter(|_| sites.decide_site(KEY, DERIVED).0 == Laziness::Lazy).count();
        assert_eq!(lazy_calls, 0, "a site whose probes cost the pool a buffer is eager until its backoff has waited");
    }

    #[test]
    fn a_site_forced_alone_fewer_times_stays_lazy() {
        let sites = keyed();
        sites.set_attached(KEY, 1);
        for _ in 0..FIXED.alone_limit - 1 {
            let (_, slot) = sites.decide_site(KEY, 0);
            sites.note_forced_alone(slot, 1);
        }
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy);
    }

    #[test]
    fn a_safe_context_keeps_every_decision_conservative() {
        use crate::{BackendKind, Context, ContextOptions, Explore, TuneCache};
        let location = std::panic::Location::caller();
        let sites = Sites::new(crate::context::Policy::resolve(true));
        sites.set_attached(SiteKey::of(location), 1);
        assert_eq!(sites.decide(location, false, &Numerics::default()).0, Laziness::Eager, "a site that absorbs still launches at the call");
        let mut options = ContextOptions::default().backend(BackendKind::Cpu).calibrate(false).explore(Explore { every: 4, cross: true }).tune_cache(TuneCache::ReadWrite);
        options.safe = true;
        let ctx = Context::with_options(options).unwrap();
        assert!(!ctx.jit().follow_on_for_test());
        assert_eq!(ctx.jit().plan_cache_state_for_test(), 0);
        ctx.set_plan_cache(true);
        assert_eq!(ctx.jit().plan_cache_state_for_test(), 0, "the cache stays off");
        assert_eq!(ctx.tuning().explore_every, 0);
        assert!(!ctx.tuning().explore_cross);
        assert_eq!(ctx.tuning().tune_cache, TuneCache::Off);
    }

    #[test]
    fn a_colliding_location_resets_the_slot() {
        let sites = keyed();
        sites.set_attached(KEY, 1);
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy);
        // Another site of the same slot starts from nothing ...
        let other = SiteKey { slot: KEY.slot, tag: KEY.tag ^ 1 };
        assert_eq!(sites.decide_site(other, 0).0, Laziness::Eager);
        // ... and the first one has lost what it learned.
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn a_site_reads_its_slot() {
        let sites = sites_without_probes();
        let location = here();
        assert_eq!(sites.decide(location, false, &Numerics::default()).0, Laziness::Eager);
        sites.set_attached(SiteKey::of(location), 1);
        assert_eq!(sites.decide(location, false, &Numerics::default()).0, Laziness::Lazy);
    }

    #[test]
    fn numerics_that_reassociate_or_reformulate_make_a_product_lazy_but_a_recording() {
        let sites = sites_without_probes();
        let location = here();
        for numerics in [Numerics::algebraic(), Numerics::fast()] {
            assert_eq!(sites.decide(location, false, &numerics).0, Laziness::Lazy);
            assert_eq!(sites.decide(location, true, &numerics).0, Laziness::Eager);
        }
        for numerics in [Numerics::default(), Numerics::strict()] {
            assert_eq!(sites.decide(location, false, &numerics).0, Laziness::Eager);
        }
    }

    #[test]
    fn a_recording_is_always_eager() {
        let sites = keyed();
        let location = here();
        sites.set_attached(SiteKey::of(location), 1);
        assert_eq!(sites.decide(location, true, &Numerics::algebraic()).0, Laziness::Eager);
    }

    /// The calls (counted from 1) of `calls` that are lazy at a fresh site with probes every `probe_every`.
    fn lazy_calls(probe_every: u32, calls: usize) -> Vec<usize> {
        let sites = keyed();
        (1..=calls).filter(|_| sites.decide_site(KEY, probe_every).0 == Laziness::Lazy).collect()
    }

    #[test]
    fn the_probe_fires_on_the_first_call_and_every_n_calls() {
        assert_eq!(lazy_calls(16, 40), [1, 17, 33]);
        assert_eq!(lazy_calls(0, 40), Vec::<usize>::new());
        assert_eq!(lazy_calls(1, 3), [1, 2, 3], "a site that is never told what its probes found backs off from the fourth");
    }

    #[test]
    fn a_site_waits_the_calls_its_economy_says_for_its_first_probe() {
        let sites = Sites::default();
        sites.set_economy_of(KEY, Economy { period_log2: 2, first_log2: 3, alone_limit: 16, max_backoff: 3 });
        // The wait is seven calls: the first probe is the eighth call, and then one every fourth, until three of them found nothing.
        let lazy = (1..=20).filter(|_| sites.decide_site(KEY, DERIVED).0 == Laziness::Lazy).collect::<Vec<_>>();
        assert_eq!(lazy, [8, 12, 16]);
    }

    #[test]
    fn the_first_call_of_a_site_tells_it_its_economy_and_a_probe_keeps_the_wait() {
        let sites = Sites::default();
        let (laziness, first) = sites.decide_site(KEY, DERIVED);
        assert_eq!((laziness, first.is_first(), first.is_probe()), (Laziness::Lazy, true, true), "a site that is not measured probes at its first call");
        sites.set_economy(first, Economy { period_log2: 0, first_log2: 2, alone_limit: 4, max_backoff: 1 });
        assert!(sites.has_economy(KEY));
        // The call launched at the call: what the probe would have found out is not asked of it.
        sites.note_deferred(first);
        assert!(!State(sites.slots[usize::from(KEY.slot)].load(Ordering::Relaxed)).pending());
        let rest: Vec<(bool, bool)> = (0..5).map(|_| { let (laziness, slot) = sites.decide_site(KEY, DERIVED); (laziness == Laziness::Lazy, slot.is_first()) }).collect();
        assert_eq!(rest, [(false, false), (false, false), (true, false), (true, false), (true, false)], "the second and third calls wait, the fourth probes");
        let probe = SiteSlot(KEY.slot | SiteSlot::PROBE);
        sites.set_economy(probe, Economy { period_log2: 3, first_log2: 0, alone_limit: 9, max_backoff: 2 });
        let kept = sites.economy(probe);
        assert_eq!((kept.period_log2, kept.first_log2, kept.alone_limit), (3, 2, 9), "a probe measures the rest and keeps the first call's wait");
    }

    #[test]
    fn the_first_probe_that_finds_the_one_off_work_priced_higher_goes_on_waiting_and_a_site_that_probed_is_not_asked() {
        let sites = Sites::default();
        let (_, first) = sites.decide_site(KEY, DERIVED);
        sites.set_economy(first, Economy { period_log2: 1, first_log2: 1, alone_limit: 4, max_backoff: 1 });
        sites.note_deferred(first);
        // The second call is the first probe of the economy it has (a wait of one call): a compile measured since says to wait 15 calls.
        let (laziness, probe) = sites.decide_site(KEY, DERIVED);
        assert_eq!((laziness, probe.is_probe()), (Laziness::Lazy, true));
        assert!(sites.defer_probe(probe, 4), "this call launches at the call");
        // Calls 2 to 14 (counted from 0) wait; the sixteenth is the first probe again, and it is not deferred.
        let after: Vec<(Laziness, SiteSlot)> = (0..20).map(|_| sites.decide_site(KEY, DERIVED)).collect();
        let lazy: Vec<usize> = after.iter().enumerate().filter(|(_, (laziness, _))| *laziness == Laziness::Lazy).map(|(at, _)| at + 2).collect();
        assert_eq!(lazy.first(), Some(&15), "{lazy:?}");
        let (_, at_wait) = after[13];
        assert!(at_wait.is_probe() && !sites.defer_probe(at_wait, 4), "the call the wait ends with is not deferred");
        // A site that probed at its first call has built its lazy route: a later probe is not asked, whatever the compile cost.
        let sites = Sites::default();
        let (_, first) = sites.decide_site(KEY, DERIVED);
        sites.set_economy(first, Economy { period_log2: 0, first_log2: 0, alone_limit: 4, max_backoff: 1 });
        let (_, second) = sites.decide_site(KEY, DERIVED);
        assert!(second.is_probe() && !sites.defer_probe(second, 4));
    }

    #[test]
    fn two_sites_of_one_slot_each_ask_for_the_kernel_of_their_epilogue_once() {
        let sites = Sites::default();
        let (a, b) = (SiteKey { slot: 5, tag: 1 }, SiteKey { slot: 5, tag: 2 });
        let (_, slot) = sites.decide_site(a, DERIVED);
        assert!(sites.first_epilogue_ask(slot) && !sites.first_epilogue_ask(slot), "a site asks once");
        // The other site takes the slot over: it has not asked, whichever site did before it.
        let (_, slot) = sites.decide_site(b, DERIVED);
        assert!(sites.first_epilogue_ask(slot), "a site is not taken to have asked because another of its slot did");
    }

    #[test]
    fn a_call_without_a_slot_has_no_place_in_the_table() {
        let sites = Sites::default();
        for slot in [SiteSlot::NONE, SiteSlot::EXPLAINED_FIRST] {
            assert!(sites.first_epilogue_ask(slot) && sites.first_epilogue_ask(slot), "a call without a slot always asks");
            sites.set_economy(slot, Economy { period_log2: 3, first_log2: 3, alone_limit: 3, max_backoff: 3 });
            sites.note_forced_alone(slot, 1);
            sites.note_absorbed(slot);
        }
        let touched = (0..SLOTS).any(|slot| sites.slots[slot].load(Ordering::Relaxed) != 0 || sites.economies[slot].load(Ordering::Relaxed) != 0);
        assert!(!touched, "no slot of the table was written");
    }

    #[test]
    fn the_call_counter_is_sixteen_bits_wide() {
        assert_eq!(lazy_calls(256, 600), [1, 257, 513]);
        let sites = Sites::default();
        let lazy = (1..=70_000u32).filter(|_| sites.decide_site(KEY, 1 << 15).0 == Laziness::Lazy).collect::<Vec<_>>();
        assert_eq!(lazy, [1, 32_769, 65_537]);
    }

    #[test]
    fn a_probe_that_found_nothing_three_times_makes_the_next_ones_wait_longer_up_to_eight_periods() {
        let sites = keyed();
        let mut lazy = Vec::new();
        for call in 1..=130 {
            let (laziness, slot) = sites.decide_site(KEY, 4);
            if laziness == Laziness::Lazy {
                lazy.push(call);
                sites.note_forced_alone(slot, 1);
            }
        }
        assert_eq!(lazy, [1, 5, 9, 17, 33, 65, 97, 129]);
    }

    #[test]
    fn a_probe_that_reports_nothing_counts_as_one_that_found_nothing() {
        // A product that a fused reduce or a rule consumes is never forced as a product (`rules/diag_product`): no note comes back.
        let sites = keyed();
        let lazy: Vec<usize> = (1..=130).filter(|_| sites.decide_site(KEY, 4).0 == Laziness::Lazy).collect();
        assert_eq!(lazy, [1, 5, 9, 17, 33, 65, 97, 129]);
    }

    #[test]
    fn a_site_whose_chains_cannot_run_in_the_kernel_is_not_probed_again() {
        let sites = keyed();
        sites.set_economy_of(KEY, Economy { period_log2: 0, first_log2: 0, alone_limit: 16, max_backoff: 3 });
        let (laziness, slot) = sites.decide_site(KEY, DERIVED);
        assert_eq!(laziness, Laziness::Lazy);
        sites.note_chain(slot);
        sites.note_chain_ran_plain(slot);
        for call in 1..100 {
            assert_eq!(sites.decide_site(KEY, DERIVED).0, Laziness::Eager, "call {call}: a period of one call would probe it again");
        }
    }

    #[test]
    fn a_site_whose_first_chain_ran_plain_is_eager_at_once() {
        let sites = keyed();
        // The first call probes and a chain is made over its product, which runs plain.
        let (laziness, slot) = sites.decide_site(KEY, 256);
        assert_eq!(laziness, Laziness::Lazy);
        sites.note_chain(slot);
        sites.note_chain_ran_plain(slot);
        assert_eq!(sites.decide_site(KEY, 256).0, Laziness::Eager, "no chain of the site ran in a kernel");
        // A later chain is not given the chance again before the next probe.
        sites.note_chain(slot);
        assert_eq!(sites.decide_site(KEY, 256).0, Laziness::Eager);
    }

    #[test]
    fn a_site_whose_chain_ran_in_the_kernel_waits_for_the_lone_forces() {
        let sites = keyed();
        let (_, slot) = sites.decide_site(KEY, 256);
        sites.note_chain(slot);
        sites.note_absorbed(slot);
        for call in 0..FIXED.alone_limit {
            assert_eq!(sites.decide_site(KEY, 256).0, Laziness::Lazy, "call {call}");
            sites.note_chain_ran_plain(slot);
            sites.note_forced_alone(slot, 1);
        }
        assert_eq!(sites.decide_site(KEY, 256).0, Laziness::Eager);
    }

    #[test]
    fn a_site_that_attached_probes_again_at_once() {
        let sites = keyed();
        for _ in 0..3 {
            let (_, slot) = sites.decide_site(KEY, 4);
            sites.note_forced_alone(slot, 1);
        }
        sites.note_absorbed(SiteSlot(KEY.slot));
        sites.set_attached(KEY, 0);
        // The state it had is kept by `set_attached`, so the site is as it was but for the absorption: a bump clears the wait.
        sites.note_absorbed(SiteSlot(KEY.slot));
        assert_eq!(sites.decide_site(KEY, 4).0, Laziness::Lazy);
    }

    #[test]
    fn locations_of_different_lines_have_different_keys() {
        let (a, b) = (SiteKey::of(here()), SiteKey::of(here()));
        assert_ne!(a, b);
        let again = |location: &'static Location<'static>| SiteKey::of(location);
        let location = here();
        assert_eq!(again(location), again(location));
    }
}
