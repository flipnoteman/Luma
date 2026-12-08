//! Per-call-site laziness of library ops (W2-LAZY §5): whether a call of `matmul` (and, later, of the other families) starts its
//! launch at the call or when the value is used.
//!
//! A library op launches at its call unless its call site has *absorbed* an epilogue before (W3-U4, R4): a
//! GPU-bound product whose result is used late must start on the GPU while the host keeps recording, and one whose launch moves
//! with its consumer anyway gains nothing from starting early. A call is lazy where the table below says so.
//!
//! The table is one word per slot, read and written without a lock: a race only costs a wrong answer (a launch a little early or
//! late), never a wrong result.

use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

/// Where a call's slot is, for [`Sites::note_forced_alone`]. [`SiteSlot::NONE`] for a call that has none (a recording, numerics that want the product unforced, an `explain`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SiteSlot(u16);

impl SiteSlot {
    pub(crate) const NONE: SiteSlot = SiteSlot(u16::MAX);
}

/// Slots of the table; a power of two.
const SLOTS: usize = 1024;
/// A lazy site that was forced with nothing absorbed this many times goes back to eager.
const ALONE_LIMIT: u8 = 16;
/// A lazy site probes (makes one call lazy) at its first call and every this many calls after it: a power of two, at most 256
/// (`calls` is a byte).
const PROBE_EVERY: u32 = 256;

/// From its fourth probe on, a probe that finds nothing to attach to doubles the number of probe periods the site waits for the next one, `MAX_BACKOFF` times
/// (a probe forces a lazy product alone, and the buffer it takes late at the force shifts the pool order of a loop of products: on
/// wgpu every launch after it binds other buffers than the iteration before, a bind group each).
const MAX_BACKOFF: u8 = 3;

/// One site's state, packed in a word: `tag:u16 | idle:u8 | waited:u8 | absorbed:u8 | alone:u8 | calls:u8` (low byte
/// last). `idle` counts the probes that found nothing (up to [`MAX_BACKOFF`]) and `waited` the probe periods passed since the last.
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

    const CALLS: u32 = 0;
    const ALONE: u32 = 8;
    const ABSORBED: u32 = 16;
    const WAITED: u32 = 24;
    const IDLE: u32 = 32;
    /// In the byte of `WAITED` (whose count stays far below it): a chain over a product of the site has run in the product's kernel.
    const RAN_IN_KERNEL: u8 = 0x80;

    const fn calls(self) -> u8 {
        self.byte(Self::CALLS)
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
    /// The key of a call site: its `Location` (a static, so its address names the site), the slot from the high bits of the mixed address
    /// and the tag from the address itself (distinct statics of one binary differ in it).
    #[inline]
    pub(crate) fn of(location: &'static Location<'static>) -> SiteKey {
        SiteKey::mixed(std::ptr::from_ref(location) as usize as u64 >> 3)
    }

    /// The key of a product's call: its site, or, where `unseen` (the call came through a function pointer, which reports the location of
    /// the library function, not of the line that called it, and all such calls share it), the site and the extents of the operands, so
    /// that products of different shapes made through one pointer keep states of their own.
    #[inline]
    pub(crate) fn of_product(location: &'static Location<'static>, unseen: bool, shapes: [[usize; 4]; 2]) -> SiteKey {
        if !unseen {
            return SiteKey::of(location);
        }
        let mut at = std::ptr::from_ref(location) as usize as u64 >> 3;
        for extent in shapes.iter().flatten() {
            at = (at.rotate_left(7) ^ *extent as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        SiteKey::mixed(at)
    }

    #[inline]
    fn mixed(at: u64) -> SiteKey {
        SiteKey { slot: (at.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as u16, tag: (at & 0xffff) as u32 }
    }
}

/// The per-site table of one context.
pub(crate) struct Sites {
    slots: [AtomicU64; SLOTS],
    /// One bit per slot: the kernel that applies an epilogue was asked for at this site (see `Sites::first_epilogue_ask`).
    asked: [AtomicU64; SLOTS / 64],
    /// `Context::explain` is running: every call that asks is lazy.
    explaining: AtomicBool,
    /// `LUMA_SAFE`: every call launches at the call (but while `explain` runs).
    safe: bool,
    /// What tests force: see [`Sites::force`].
    #[cfg(test)]
    forced: std::sync::atomic::AtomicU8,
    /// The probe period of tests: see [`Sites::set_probe_every`].
    #[cfg(test)]
    probe_every: std::sync::atomic::AtomicU32,
}

impl std::fmt::Debug for Sites {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sites").field("slots", &SLOTS).finish_non_exhaustive()
    }
}

impl Default for Sites {
    fn default() -> Self {
        Sites::new(false)
    }
}

impl Sites {
    pub(crate) fn new(safe: bool) -> Self {
        Sites { safe, slots: std::array::from_fn(|_| AtomicU64::new(0)), asked: std::array::from_fn(|_| AtomicU64::new(0)), explaining: AtomicBool::new(false),
            #[cfg(test)]
            forced: std::sync::atomic::AtomicU8::new(0),
            #[cfg(test)]
            probe_every: std::sync::atomic::AtomicU32::new(PROBE_EVERY) }
    }
}

impl Sites {
    /// Starts or ends an `explain` (see `Sites::decide`).
    pub(crate) fn set_explaining(&self, on: bool) {
        self.explaining.store(on, Ordering::Relaxed);
    }

    /// Whether the call at `location` launches now or when its value is used, and the slot to tell [`Sites::note_forced_alone`] about.
    ///
    /// A recording is always eager: a launch made for a loop body is part of the loop, and a lazy one would be recorded wherever it is
    /// first used. Otherwise a call is lazy where the slot absorbed or partnered, and for the probe of every [`PROBE_EVERY`]-th call
    /// (counted before it is incremented, so the first call of a site probes).
    ///
    /// Under numerics that let a rule reassociate or reformulate, a product (and a reduction) is lazy whatever the site says, so that
    /// the rules of tier 2 (sum of a product, chain order) find the producers unforced (W3-R4R5).
    #[inline]
    pub(crate) fn decide(&self, key: SiteKey, recording: bool, numerics: &Numerics) -> (Laziness, SiteSlot) {
        if recording {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        #[cfg(test)]
        if self.forced.load(Ordering::Relaxed) == 2 {
            return (Laziness::Lazy, SiteSlot::NONE);
        }
        // The numerics of tier 2 want every product unforced, whatever the site says.
        // While `Context::explain` runs, products stay unforced so that the rules of tier 2 see them (a recording-only effect).
        let explaining = self.explaining.load(Ordering::Relaxed);
        if self.safe && !explaining {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        if wants_unforced(numerics) || explaining {
            return (Laziness::Lazy, SiteSlot::NONE);
        }
        #[cfg(test)]
        if self.forced.load(Ordering::Relaxed) == 1 {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        #[cfg(test)]
        let probe_every = self.probe_every.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let probe_every = PROBE_EVERY;
        self.decide_site(key, probe_every)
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

    /// Sets the probe period of tests (0: never).
    #[cfg(test)]
    pub(crate) fn set_probe_every(&self, every: u32) {
        self.probe_every.store(every, Ordering::Relaxed);
    }

    /// [`Sites::decide`] for the slot `key` names.
    pub(crate) fn decide_site(&self, key: SiteKey, probe_every: u32) -> (Laziness, SiteSlot) {
        let cell = &self.slots[usize::from(key.slot)];
        let seen = State(cell.load(Ordering::Relaxed));
        // A slot of another site is reset: collisions cost speed, not correctness.
        let state = if seen.tag() == key.tag { seen } else { State::fresh(key.tag) };
        let period = probe_every != 0 && u32::from(state.calls()) & (probe_every - 1) == 0;
        // A site whose first three probes found nothing waits for every second, fourth, eighth period (see `MAX_BACKOFF`): an early
        // probe may find the kernel of an epilogue still compiling.
        let waited = state.waited();
        let probe = period && u16::from(waited) + 1 >= 1 << state.byte(State::IDLE).saturating_sub(2);
        let state = if period { state.with_waited(if probe { 0 } else { waited + 1 }) } else { state };
        let lazy = state.attached() || probe;
        cell.store(state.with(State::CALLS, state.calls().wrapping_add(1)).0, Ordering::Relaxed);
        (if lazy { Laziness::Lazy } else { Laziness::Eager }, SiteSlot(key.slot))
    }

    /// Whether this is the first time the site of `slot` asks for the kernel of its epilogue (a site without a slot always asks).
    pub(crate) fn first_epilogue_ask(&self, slot: SiteSlot) -> bool {
        let Some(word) = self.asked.get(usize::from(slot.0) / 64) else { return true };
        let bit = 1u64 << (slot.0 % 64);
        word.fetch_or(bit, Ordering::Relaxed) & bit == 0
    }

    /// A lazy value of `slot` was forced with nothing absorbed into it: at [`ALONE_LIMIT`] of them the site goes back to eager.
    pub(crate) fn note_forced_alone(&self, slot: SiteSlot) {
        let Some(cell) = self.slots.get(usize::from(slot.0)) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        let alone = state.alone().saturating_add(1);
        // A probe that found nothing to attach to makes the next one wait longer (`MAX_BACKOFF`).
        let state = if state.attached() { state } else { state.with(State::IDLE, state.byte(State::IDLE).saturating_add(1).min(MAX_BACKOFF + 2)) };
        // A lazy stretch that ends this way found nothing either: the probes that start the next one back off as well.
        let next = if alone >= ALONE_LIMIT {
            let idle = state.byte(State::IDLE).saturating_add(1).min(MAX_BACKOFF + 2);
            state.with(State::ALONE, 0).with(State::ABSORBED, 0).with(State::IDLE, idle)
        } else {
            state.with(State::ALONE, alone)
        };
        cell.store(next.0, Ordering::Relaxed);
    }

    /// A lazy value of `slot` had an epilogue absorbed into it (W3-U4): the site stays lazy.
    pub(crate) fn note_absorbed(&self, slot: SiteSlot) {
        self.bump(slot, State::ABSORBED);
        let Some(cell) = self.slots.get(usize::from(slot.0)) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        cell.store(state.with(State::WAITED, state.byte(State::WAITED) | State::RAN_IN_KERNEL).0, Ordering::Relaxed);
    }

    /// A chain over a lazy product of `slot` was found to run plain for good: a later step reads a reduction of the chain itself
    /// (`s - s.max_axis(0)`), so the chain is read before it could run in the product's kernel. Where a launch reaches the device when it
    /// is recorded (`launches_on_record`), a site none of whose chains has run in a kernel yet returns to eager at once: its laziness was
    /// only the chance [`Sites::note_chain`] gave the first chain. Waiting for the `ALONE_LIMIT` lone forces cost the first calls of such
    /// a program host time for nothing (cuda `attention/single` T128 first_ms 0.072 ms against 0.5.2's 0.046, RTX 3090). A site that has
    /// run a chain in a kernel is left as it is: its product's lone force is counted where it is recorded.
    pub(crate) fn note_chain_ran_plain(&self, slot: SiteSlot) {
        let Some(cell) = self.slots.get(usize::from(slot.0)) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        if state.ran_in_kernel() {
            return;
        }
        let idle = state.byte(State::IDLE).saturating_add(1).min(MAX_BACKOFF + 2);
        cell.store(state.with(State::ALONE, 0).with(State::ABSORBED, 0).with(State::IDLE, idle).0, Ordering::Relaxed);
    }

    /// A chain of elementwise steps was made over a lazy value of `slot` (deferred absorption, W4): a site that has not found waiting
    /// idle yet is lazy, so that the chain may run in the product's kernel, but nothing is learned. Whether it does is noted when the
    /// product is forced ([`Sites::note_absorbed`] where it did, [`Sites::note_forced_alone`] where it ran plain), so a site whose
    /// chains keep running plain returns to eager after [`ALONE_LIMIT`] forces, as any lazy site that gains nothing; from then on
    /// (`idle`) its probes are single calls again, until one finds a chain that runs in a kernel.
    pub(crate) fn note_chain(&self, slot: SiteSlot) {
        let Some(cell) = self.slots.get(usize::from(slot.0)) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        if state.byte(State::ABSORBED) == 0 && state.byte(State::IDLE) == 0 {
            cell.store(state.with(State::ABSORBED, 1).0, Ordering::Relaxed);
        }
    }

    fn bump(&self, slot: SiteSlot, at: u32) {
        let Some(cell) = self.slots.get(usize::from(slot.0)) else { return };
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

    #[test]
    fn an_unseen_site_is_eager() {
        let (laziness, slot) = sites_without_probes().decide(SiteKey::of(here()), false, &Numerics::default());
        assert_eq!(laziness, Laziness::Eager);
        assert_ne!(slot, SiteSlot::NONE);
    }

    #[test]
    fn a_site_with_absorption_is_lazy() {
        let sites = Sites::default();
        for absorbed in [1, 3] {
            sites.set_attached(KEY, absorbed);
            assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy, "absorbed {absorbed}");
        }
        sites.set_attached(KEY, 0);
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn a_lazy_site_forced_alone_sixteen_times_returns_to_eager() {
        let sites = Sites::default();
        sites.set_attached(KEY, 1);
        for round in 0..ALONE_LIMIT {
            let (laziness, slot) = sites.decide_site(KEY, 0);
            assert_eq!(laziness, Laziness::Lazy, "call {round}");
            sites.note_forced_alone(slot);
        }
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
        // Reset for good: nothing is left to absorb again until a writer says so.
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn a_site_forced_alone_fewer_times_stays_lazy() {
        let sites = Sites::default();
        sites.set_attached(KEY, 1);
        for _ in 0..ALONE_LIMIT - 1 {
            let (_, slot) = sites.decide_site(KEY, 0);
            sites.note_forced_alone(slot);
        }
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy);
    }

    #[test]
    fn a_safe_context_keeps_every_decision_conservative() {
        use crate::{BackendKind, Context, ContextOptions, Explore, TuneCache};
        let location = std::panic::Location::caller();
        let sites = Sites::new(true);
        sites.set_attached(SiteKey::of(location), 1);
        assert_eq!(sites.decide(SiteKey::of(location), false, &Numerics::default()).0, Laziness::Eager, "a site that absorbs still launches at the call");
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
        let sites = Sites::default();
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
        assert_eq!(sites.decide(SiteKey::of(location), false, &Numerics::default()).0, Laziness::Eager);
        sites.set_attached(SiteKey::of(location), 1);
        assert_eq!(sites.decide(SiteKey::of(location), false, &Numerics::default()).0, Laziness::Lazy);
    }

    #[test]
    fn numerics_that_reassociate_or_reformulate_make_a_product_lazy_but_a_recording() {
        let sites = sites_without_probes();
        let location = here();
        for numerics in [Numerics::algebraic(), Numerics::fast()] {
            assert_eq!(sites.decide(SiteKey::of(location), false, &numerics).0, Laziness::Lazy);
            assert_eq!(sites.decide(SiteKey::of(location), true, &numerics).0, Laziness::Eager);
        }
        for numerics in [Numerics::default(), Numerics::strict()] {
            assert_eq!(sites.decide(SiteKey::of(location), false, &numerics).0, Laziness::Eager);
        }
    }

    #[test]
    fn a_recording_is_always_eager() {
        let sites = Sites::default();
        let location = here();
        sites.set_attached(SiteKey::of(location), 1);
        assert_eq!(sites.decide(SiteKey::of(location), true, &Numerics::algebraic()).0, Laziness::Eager);
    }

    /// The calls (counted from 1) of `calls` that are lazy at a fresh site with probes every `probe_every`.
    fn lazy_calls(probe_every: u32, calls: usize) -> Vec<usize> {
        let sites = Sites::default();
        (1..=calls).filter(|_| sites.decide_site(KEY, probe_every).0 == Laziness::Lazy).collect()
    }

    #[test]
    fn the_probe_fires_on_the_first_call_and_every_n_calls() {
        assert_eq!(lazy_calls(16, 40), [1, 17, 33]);
        assert_eq!(lazy_calls(0, 40), Vec::<usize>::new());
        assert_eq!(lazy_calls(1, 40).len(), 40);
    }

    #[test]
    fn the_call_counter_wraps_at_the_probe_period_of_256() {
        assert_eq!(lazy_calls(256, 600), [1, 257, 513]);
    }

    #[test]
    fn a_probe_that_found_nothing_three_times_makes_the_next_ones_wait_longer_up_to_eight_periods() {
        let sites = Sites::default();
        let mut lazy = Vec::new();
        for call in 1..=130 {
            let (laziness, slot) = sites.decide_site(KEY, 4);
            if laziness == Laziness::Lazy {
                lazy.push(call);
                sites.note_forced_alone(slot);
            }
        }
        assert_eq!(lazy, [1, 5, 9, 17, 33, 65, 97, 129]);
    }

    #[test]
    fn a_site_whose_first_chain_ran_plain_is_eager_at_once() {
        let sites = Sites::default();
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
        let sites = Sites::default();
        let (_, slot) = sites.decide_site(KEY, 256);
        sites.note_chain(slot);
        sites.note_absorbed(slot);
        for call in 0..ALONE_LIMIT {
            assert_eq!(sites.decide_site(KEY, 256).0, Laziness::Lazy, "call {call}");
            sites.note_chain_ran_plain(slot);
            sites.note_forced_alone(slot);
        }
        assert_eq!(sites.decide_site(KEY, 256).0, Laziness::Eager);
    }

    #[test]
    fn a_site_that_attached_probes_again_at_once() {
        let sites = Sites::default();
        for _ in 0..3 {
            let (_, slot) = sites.decide_site(KEY, 4);
            sites.note_forced_alone(slot);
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
