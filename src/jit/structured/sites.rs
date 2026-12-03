//! Per-call-site laziness of library ops (W2-LAZY §5): whether a call of `matmul` (and, later, of the other families) starts its
//! launch at the call or when the value is used.
//!
//! A library op launches at its call unless its call site has *absorbed* an epilogue or taken a *partner* before (W3-U4, R4): a
//! GPU-bound product whose result is used late must start on the GPU while the host keeps recording, and one whose launch moves
//! with its consumer anyway gains nothing from starting early. Nothing in wave 2 absorbs or partners, so the default mode
//! ([`LazyMode::Never`]) sends every call down the eager path; `LUMA_LAZY=always` makes every call lazy (the whole test suite runs
//! both ways), and `LUMA_LAZY=site` reads the table below.
//!
//! The table is one word per slot, read and written without a lock: a race only costs a wrong answer (a launch a little early or
//! late), never a wrong result.

use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::numerics::Numerics;
use crate::tuning::Tuning;

/// `LUMA_LAZY`: when a library op launches. Removed before 0.6.0 with the other switches (`Site` is then hard-wired).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum LazyMode {
    /// Every call launches at the call (the wave-2 default).
    Never,
    /// A call is lazy where its site absorbed or partnered before, and for the probes of `Tuning::lazy_probe_every`.
    Site,
    /// Every call is lazy: the dev switch the suites run under.
    Always,
}

impl LazyMode {
    /// The mode `LUMA_LAZY` names.
    pub(crate) fn parse(text: &str) -> Option<LazyMode> {
        match text.trim() {
            "never" => Some(LazyMode::Never),
            "site" => Some(LazyMode::Site),
            "always" => Some(LazyMode::Always),
            _ => None,
        }
    }
}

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

/// Where a call's slot is, for [`Sites::note_forced_alone`]. [`SiteSlot::NONE`] for a call that has none (every mode but `Site`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SiteSlot(u16);

impl SiteSlot {
    pub(crate) const NONE: SiteSlot = SiteSlot(u16::MAX);
}

/// Slots of the table; a power of two.
const SLOTS: usize = 1024;
/// A lazy site that was forced with nothing absorbed this many times goes back to eager.
const ALONE_LIMIT: u8 = 16;
/// The most calls between two probes (`calls` is a byte).
pub(crate) const MAX_PROBE_EVERY: u32 = 256;

/// From its fourth probe on, a probe that finds nothing to attach to doubles the number of probe periods the site waits for the next one, `MAX_BACKOFF` times
/// (a probe forces a lazy product alone, and the buffer it takes late at the force shifts the pool order of a loop of products: on
/// wgpu every launch after it binds other buffers than the iteration before, a bind group each).
const MAX_BACKOFF: u8 = 3;

/// One site's state, packed in a word: `tag:u16 | idle:u8 | waited:u8 | absorbed:u8 | partnered:u8 | alone:u8 | calls:u8` (low byte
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
    const PARTNERED: u32 = 16;
    const ABSORBED: u32 = 24;
    const WAITED: u32 = 32;
    const IDLE: u32 = 40;

    const fn calls(self) -> u8 {
        self.byte(Self::CALLS)
    }

    /// The lone forces so far.
    const fn alone(self) -> u8 {
        self.byte(Self::ALONE)
    }

    /// Whether the site fused an epilogue or took a partner before: a lazy value has something to attach to there.
    const fn attached(self) -> bool {
        self.byte(Self::PARTNERED) as u16 + self.byte(Self::ABSORBED) as u16 > 0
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
        let at = (std::ptr::from_ref(location) as usize as u64) >> 3;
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
}

impl std::fmt::Debug for Sites {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sites").field("slots", &SLOTS).finish_non_exhaustive()
    }
}

impl Default for Sites {
    fn default() -> Self {
        Sites { slots: std::array::from_fn(|_| AtomicU64::new(0)), asked: std::array::from_fn(|_| AtomicU64::new(0)), explaining: AtomicBool::new(false) }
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
    /// first used. `Never` is eager and `Always` lazy whatever the
    /// slot says; `Site` is lazy where the slot absorbed or partnered, and for the probe of every `tuning.lazy_probe_every`-th call
    /// (counted before it is incremented, so the first call of a site probes).
    ///
    /// Under numerics that let a rule reassociate or reformulate, a product (and a reduction) is lazy whatever the mode says, so that
    /// the rules of tier 2 (sum of a product, chain order) find the producers unforced (W3-R4R5). A mode that is `Never` and numerics
    /// that allow neither stay on the eager path; the cost is a later GPU start in loops under `algebraic()`/`fast()`.
    #[inline]
    pub(crate) fn decide(&self, location: &'static Location<'static>, tuning: &Tuning, recording: bool, numerics: &Numerics) -> (Laziness, SiteSlot) {
        if recording {
            return (Laziness::Eager, SiteSlot::NONE);
        }
        // The numerics of tier 2 want every product unforced, whatever the mode and the site say.
        // While `Context::explain` runs, products stay unforced so that the rules of tier 2 see them (a recording-only effect).
        if wants_unforced(numerics) || tuning.lazy == LazyMode::Always || self.explaining.load(Ordering::Relaxed) {
            return (Laziness::Lazy, SiteSlot::NONE);
        }
        match tuning.lazy {
            LazyMode::Never => (Laziness::Eager, SiteSlot::NONE),
            _ => self.decide_site(SiteKey::of(location), tuning.lazy_probe_every),
        }
    }

    /// [`Sites::decide`] of `Site` mode for the slot `key` names.
    pub(crate) fn decide_site(&self, key: SiteKey, probe_every: u32) -> (Laziness, SiteSlot) {
        let cell = &self.slots[usize::from(key.slot)];
        let seen = State(cell.load(Ordering::Relaxed));
        // A slot of another site is reset: collisions cost speed, not correctness.
        let state = if seen.tag() == key.tag { seen } else { State::fresh(key.tag) };
        let period = probe_every != 0 && u32::from(state.calls()) & (probe_every - 1) == 0;
        // A site whose first three probes found nothing waits for every second, fourth, eighth period (see `MAX_BACKOFF`): an early
        // probe may find the kernel of an epilogue still compiling.
        let waited = state.byte(State::WAITED);
        let probe = period && u16::from(waited) + 1 >= 1 << state.byte(State::IDLE).saturating_sub(2);
        let state = if period { state.with(State::WAITED, if probe { 0 } else { waited + 1 }) } else { state };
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
            state.with(State::ALONE, 0).with(State::ABSORBED, 0).with(State::PARTNERED, 0).with(State::IDLE, idle)
        } else {
            state.with(State::ALONE, alone)
        };
        cell.store(next.0, Ordering::Relaxed);
    }

    /// A lazy value of `slot` had an epilogue absorbed into it (W3-U4): the site stays lazy.
    pub(crate) fn note_absorbed(&self, slot: SiteSlot) {
        self.bump(slot, State::ABSORBED);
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

    /// A lazy value of `slot` took part in a partner group (W3-U4): the site stays lazy.
    #[allow(dead_code, reason = "the partner selection of W3-U4 part A2 calls it")]
    pub(crate) fn note_partnered(&self, slot: SiteSlot) {
        self.bump(slot, State::PARTNERED);
    }

    fn bump(&self, slot: SiteSlot, at: u32) {
        let Some(cell) = self.slots.get(usize::from(slot.0)) else { return };
        let state = State(cell.load(Ordering::Relaxed));
        // The slot may belong to another site by now: a wrong answer costs speed, never correctness.
        cell.store(state.with(at, state.byte(at).saturating_add(1)).with(State::ALONE, 0).with(State::IDLE, 0).0, Ordering::Relaxed);
    }

    /// Marks the slot of `key` as one that absorbed `absorbed` epilogues and took `partnered` partners (what W3-U4 and R4 write).
    #[cfg(test)]
    pub(crate) fn set_attached(&self, key: SiteKey, absorbed: u8, partnered: u8) {
        let cell = &self.slots[usize::from(key.slot)];
        let seen = State(cell.load(Ordering::Relaxed));
        let state = if seen.tag() == key.tag { seen } else { State::fresh(key.tag) };
        cell.store(state.with(State::ABSORBED, absorbed).with(State::PARTNERED, partnered).0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn here() -> &'static Location<'static> {
        Location::caller()
    }

    fn tuned(mode: LazyMode, probe_every: u32) -> Tuning {
        Tuning { lazy: mode, lazy_probe_every: probe_every, ..Tuning::for_tests() }
    }

    const KEY: SiteKey = SiteKey { slot: 7, tag: 0xABCD };

    #[test]
    fn an_unseen_site_is_eager() {
        let sites = Sites::default();
        let (laziness, slot) = sites.decide(here(), &tuned(LazyMode::Site, 0), false, &Numerics::default());
        assert_eq!(laziness, Laziness::Eager);
        assert_ne!(slot, SiteSlot::NONE);
    }

    #[test]
    fn a_site_with_a_partner_or_absorption_is_lazy() {
        let sites = Sites::default();
        let site = tuned(LazyMode::Site, 0);
        for (absorbed, partnered) in [(1, 0), (0, 1), (3, 2)] {
            sites.set_attached(KEY, absorbed, partnered);
            assert_eq!(sites.decide_site(KEY, site.lazy_probe_every).0, Laziness::Lazy, "absorbed {absorbed}, partnered {partnered}");
        }
        sites.set_attached(KEY, 0, 0);
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn a_lazy_site_forced_alone_sixteen_times_returns_to_eager() {
        let sites = Sites::default();
        sites.set_attached(KEY, 1, 0);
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
        sites.set_attached(KEY, 1, 0);
        for _ in 0..ALONE_LIMIT - 1 {
            let (_, slot) = sites.decide_site(KEY, 0);
            sites.note_forced_alone(slot);
        }
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy);
    }

    #[test]
    fn a_colliding_location_resets_the_slot() {
        let sites = Sites::default();
        sites.set_attached(KEY, 1, 1);
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Lazy);
        // Another site of the same slot starts from nothing ...
        let other = SiteKey { slot: KEY.slot, tag: KEY.tag ^ 1 };
        assert_eq!(sites.decide_site(other, 0).0, Laziness::Eager);
        // ... and the first one has lost what it learned.
        assert_eq!(sites.decide_site(KEY, 0).0, Laziness::Eager);
    }

    #[test]
    fn never_and_always_override_the_slot() {
        let sites = Sites::default();
        let location = here();
        sites.set_attached(SiteKey::of(location), 1, 1);
        assert_eq!(sites.decide(location, &tuned(LazyMode::Never, 1), false, &Numerics::default()).0, Laziness::Eager);
        let fresh = Sites::default();
        assert_eq!(fresh.decide(location, &tuned(LazyMode::Always, 0), false, &Numerics::default()).0, Laziness::Lazy);
        // `Site` reads the slot.
        assert_eq!(sites.decide(location, &tuned(LazyMode::Site, 0), false, &Numerics::default()).0, Laziness::Lazy);
    }

    #[test]
    fn numerics_that_reassociate_or_reformulate_make_a_product_lazy_in_every_mode_but_a_recording() {
        let sites = Sites::default();
        let location = here();
        for numerics in [Numerics::algebraic(), Numerics::fast()] {
            assert_eq!(sites.decide(location, &tuned(LazyMode::Never, 0), false, &numerics).0, Laziness::Lazy);
            assert_eq!(sites.decide(location, &tuned(LazyMode::Never, 0), true, &numerics).0, Laziness::Eager);
        }
        for numerics in [Numerics::default(), Numerics::strict()] {
            assert_eq!(sites.decide(location, &tuned(LazyMode::Never, 0), false, &numerics).0, Laziness::Eager);
        }
    }

    #[test]
    fn a_recording_is_always_eager() {
        let sites = Sites::default();
        let location = here();
        sites.set_attached(SiteKey::of(location), 1, 1);
        for mode in [LazyMode::Never, LazyMode::Site, LazyMode::Always] {
            assert_eq!(sites.decide(location, &tuned(mode, 1), true, &Numerics::algebraic()).0, Laziness::Eager, "{mode:?}");
        }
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
    fn a_site_that_attached_probes_again_at_once() {
        let sites = Sites::default();
        for _ in 0..3 {
            let (_, slot) = sites.decide_site(KEY, 4);
            sites.note_forced_alone(slot);
        }
        sites.note_absorbed(SiteSlot(KEY.slot));
        sites.set_attached(KEY, 0, 0);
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
