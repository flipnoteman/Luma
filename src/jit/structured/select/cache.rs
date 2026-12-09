//! The selection cache.
//!
//! One per-thread cache answers every selection: a call whose inputs to `fits` are the ones of an earlier call reuses that call's
//! answer, whether the answer is the first strategy of the entries that fits, with its parameters (a boundary op, a product of a plain
//! table), or the entries that fit with their parameters and their order (a product of a ranked table). The key is a [`SelectKey`]:
//! the context's generation and params epoch, the table (the first entry asked about and how many), the extents, the attributes, and,
//! for a product, its residency, what the `fits` read of its operands, the telemetry epoch (of a ranking) and the kind of the answer. Everything a
//! `fits` reads is one of
//!
//! * the subject: its shape and attributes (in the key); a contraction also reads the state of its operands (`FitsInputs::OPERANDS`),
//!   which the key of a product holds (`product_key`);
//! * what is fixed when the context opens (capabilities, limits, tuning, numerics, budgets, `LUMA_STRATEGY`, the environment, the device
//!   parameters): not in the key, but every key names the context it was made on (the generation and the params epoch), so a context
//!   that forced another strategy or adopted other parameters never shares an answer;
//! * this thread's recording (`Context::can_run_on_host`, `recording_open`): while any thread has a recording open on the context its
//!   selections do not use the cache (`SelState::gate`), so an answer from before a recording opened is never used inside it;
//! * whether the device is profiling (`can_run_on_host`): bumps the generation (`enable_profiling`, `finish_profiling`), as does
//!   `set_assume_busy` and a recording beginning or ending;
//! * the life of other values (`FitsInputs::LIVE`: the reductions' partners): the family is not cached.
//!
//! Each strategy's `reads` says which of these its `fits` has; the union over the family's table is what `cacheable` and the tests
//! check. The cache is a per-thread table of 64 slots, direct mapped, overwritten on collision: no lock, and the context's gate,
//! generation and params epoch are the only shared reads. A miss runs the full `fits`; a table that ranks by cost or gates variants
//! ranks on a miss through `select_in`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

use crate::gpu::lock;
use crate::jit::structured::strategy::{FamilyTag, FitsInputs, Params, PassMode, ReduceParams, Strategy, StrategyId, FAMILY_COUNT};

use super::selection::Staged;


/// `LUMA_SELCACHE`: `on` (default), `off`, or `verify`, which runs the full `fits` on every hit and panics on a different answer
/// (debug builds do that on 1 hit in 16 under `on`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CacheMode {
    Off,
    On,
    Verify,
}

impl CacheMode {
    /// The mode `LUMA_SELCACHE` names (`None`: unset), read by `Policy`.
    pub(crate) fn parse(text: Option<&str>) -> CacheMode {
        match text {
            Some("off") => CacheMode::Off,
            Some("verify") => CacheMode::Verify,
            Some("on") | None => CacheMode::On,
            Some(other) => {
                log::warn!("luma: LUMA_SELCACHE={other:?} is not off, on or verify; on");
                CacheMode::On
            }
        }
    }
}

/// Generations are told apart across contexts: each starts in a range of its own (the low 32 bits count its bumps).
// global: ranges are handed out across every context of the process, so no one context can own the counter.
pub(super) static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1 << 32);

/// The epochs of device parameters, one per adoption (`SelState::adopt_params`).
// global: an epoch must differ between adoptions of every context, since the per-thread table is shared by the contexts of a thread.
pub(super) static NEXT_PARAMS: AtomicU64 = AtomicU64::new(1);

/// Set in [`SelState::gate`] when the mode is not plain `on`: every lookup takes the slow path, which does what the mode says.
pub(super) const GATE_MODE: u32 = 1 << 31;

/// What a context keeps of the selection cache.
#[derive(Debug)]
pub(crate) struct SelState {
    /// The generation that a global input of `fits` changing bumps (see the module comment).
    pub(super) generation: AtomicU64,
    /// The epoch of the device parameters (`Context::params`): fixed when the context opens (a process never changes its parameters
    /// afterwards), told apart from every other adoption by the cache's key.
    pub(super) params: AtomicU64,
    /// 0 where a lookup may use the cache: the mode is `on` and no thread has a recording open on the context. Else the number of
    /// recordings open, with [`GATE_MODE`] where the mode is `off` or `verify`.
    pub(super) gate: AtomicU32,
    pub(super) mode: CacheMode,
    /// Hits so far, for the sampled verification of debug builds.
    hits: AtomicU32,
    /// The forced strategies that were warned about, once each.
    warned: Mutex<Vec<StrategyId>>,
}

impl SelState {
    pub(crate) fn new(mode: CacheMode) -> SelState {
        SelState {
            generation: AtomicU64::new(NEXT_GENERATION.fetch_add(1 << 32, Ordering::Relaxed)),
            params: AtomicU64::new(0),
            gate: AtomicU32::new(if mode == CacheMode::On { 0 } else { GATE_MODE }),
            mode,
            hits: AtomicU32::new(0),
            warned: Mutex::new(Vec::new()),
        }
    }

    /// Warns once per context and strategy that a forced strategy did not fit.
    pub(super) fn warn_forced(&self, id: StrategyId) {
        let mut warned = lock(&self.warned);
        if !warned.contains(&id) {
            warned.push(id);
            log::warn!("luma: LUMA_STRATEGY forces {}:{}, which does not fit this operation; the default selection runs", id.family().name(), id.name());
        }
    }

    /// Whether this hit runs the full `fits` too (debug builds: 1 hit in 16).
    #[cold]
    #[inline(never)]
    pub(super) fn sampled(&self) -> bool {
        self.hits.fetch_add(1, Ordering::Relaxed).wrapping_add(1).is_multiple_of(16)
    }

    /// The context adopted its device parameters (`Context::params`): nothing selected under others is answered again.
    pub(crate) fn adopt_params(&self) {
        self.params.store(NEXT_PARAMS.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
    }

    /// An input of `fits` that the key does not hold changed: everything cached so far is stale.
    pub(crate) fn bump(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// A thread began a recording on the context.
    pub(crate) fn recording_opened(&self) {
        self.gate.fetch_add(1, Ordering::Relaxed);
        self.bump();
    }

    /// An execution that times its launches began (`Telemetry::arm`): like an open recording it sends `Context::launch` down the
    /// slow path, and the selections go live meanwhile (the cached answers stay valid).
    pub(crate) fn armed(&self) {
        self.gate.fetch_add(1, Ordering::Relaxed);
    }

    /// The execution that [`SelState::armed`] noted ended.
    pub(crate) fn disarmed(&self) {
        self.gate.fetch_sub(1, Ordering::Relaxed);
    }

    /// A thread's recording on the context ended.
    pub(crate) fn recording_closed(&self) {
        self.gate.fetch_sub(1, Ordering::Relaxed);
        self.bump();
    }

    /// Whether any thread has a recording open on the context: false means no thread has an entry in the recordings table for it.
    #[inline(always)]
    pub(crate) fn recordings_open(&self) -> bool {
        self.gate.load(Ordering::Relaxed) & !GATE_MODE != 0
    }

    /// How this context was told to cache (tests).
    #[cfg(test)]
    pub(crate) fn mode(&self) -> CacheMode {
        self.mode
    }
}

/// What each family's `fits` read, over its whole table.
pub(super) static READS: [FitsInputs; FAMILY_COUNT] = [
    FitsInputs::union(&crate::reduce::REDUCE_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::sort::SORT_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::scan::SCAN_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::scatter::SCATTER_STRATEGIES),
    FitsInputs::NONE,
    FitsInputs::NONE,
    FitsInputs::NONE,
    FitsInputs::union(&crate::jit::structured::contraction::CONTRACTION_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::line_solve::LINE_SOLVE_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::factor::FACTOR_STRATEGIES),
    FitsInputs::NONE,
    FitsInputs::NONE,
    FitsInputs::union(&crate::jit::structured::families::conv::CONV_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::window::WINDOW_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::opaque::OPAQUE_STRATEGIES),
    FitsInputs::union(&crate::jit::structured::families::generic::GENERIC_STRATEGIES),
];

/// Whether `family`'s selections are cached: its table is a priority chain whose `fits` are all keyed (none reads
/// [`FitsInputs::LIVE`]) and a lookup costs less than the live walk. Measured with `tools/hosttime` (CPU, `luma_self`, per call):
/// every boundary family gains from the cache (`cumsum_small` 5433 to 5330, `medfilt_small` 5492 to 5246); a product's live walk is
/// short on the CPU (one `fits` of the native product) and the cache cost more than it saved (`launchcost/matmul32` +0.84%), so
/// a product's first fit is not looked up here but by `product_key` (whose key holds what its `fits` read of its operands). Reductions
/// read `LIVE`.
pub(super) static CACHED: [bool; FAMILY_COUNT] = [false, true, true, true, false, false, false, false, true, true, false, false, true, true, true, false];

#[inline(always)]
pub(crate) fn cacheable(family: FamilyTag) -> bool {
    CACHED[family.index()] && !READS[family.index()].contains(FitsInputs::LIVE)
}

pub(super) const SLOTS: usize = 64;

/// A strategy's place in its table and its parameters: what the entries that fit a key first answered (kind [`KIND_FIRST`], and
/// every boundary).
pub(super) const KIND_FIRST: u64 = 1;
/// The entries that fit a product, their parameters and their order (steps 1-5 of [`select_in`]).
pub(super) const KIND_RANKED: u64 = 2;

/// One slot of the per-thread table: the key (the generation and the params epoch of the context, and the words of [`Words`]) and
/// what it answered.
pub(super) struct Slot {
    /// The context and its generation; 0 for an empty slot (no generation is 0).
    pub(super) generation: Cell<u64>,
    pub(super) params: Cell<u64>,
    pub(super) stage: Cell<u64>,
    pub(super) d01: Cell<u64>,
    pub(super) d23: Cell<u64>,
    pub(super) k0: Cell<u64>,
    pub(super) k1: Cell<u64>,
    pub(super) k2: Cell<u64>,
    pub(super) k3: Cell<u64>,
    /// The first entry that fits (a boundary, or a product of kind [`KIND_FIRST`]): its place in the table, with its parameters.
    pub(super) at: Cell<u8>,
    pub(super) answer: Cell<Params>,
    /// The ranking of a product of kind [`KIND_RANKED`].
    pub(super) ranked: RefCell<Option<Staged>>,
}

impl Slot {
    pub(super) const fn empty() -> Slot {
        Slot {
            generation: Cell::new(0),
            params: Cell::new(0),
            stage: Cell::new(0),
            d01: Cell::new(0),
            d23: Cell::new(0),
            k0: Cell::new(0),
            k1: Cell::new(0),
            k2: Cell::new(0),
            k3: Cell::new(0),
            at: Cell::new(0),
            answer: Cell::new(Params::Reduce(ReduceParams { pass: PassMode::Auto, groups: 0 })),
            ranked: RefCell::new(None),
        }
    }
}

// global: the table is read on every selection and a hit is a few dozen instructions, so it is a per-thread table that no lock guards.
// Owned by the context it would take a lock per lookup (a try-lock per slot measured +1.3% `luma_self` on `launchcost/matmul32`, +1.5% on
// `boundary/medfilt_small`), and reading it through `LocalKey::with` closures instead of `slots()` leaves the call out of line (+0.7%, +1.1%).
thread_local! {
    pub(super) static CACHE: [Slot; SLOTS] = const { [const { Slot::empty() }; SLOTS] };
    /// Whether the last [`first_fit`] of this thread was answered from the cache (tests).
    #[cfg(test)]
    pub(super) static LAST_HIT: Cell<bool> = const { Cell::new(false) };
}

/// What a lookup is keyed on besides the context, in seven words.
#[derive(Clone, Copy)]
pub(super) struct Words {
    /// The first entry asked about (see [`entries_id`]: a stage of a family's table, which also says the family) and how many (above bit 48).
    pub(super) stage: u64,
    /// The shape: a contraction's fourth extent, which is 1, holds the precision asked for and the state of its operands.
    pub(super) d01: u64,
    pub(super) d23: u64,
    /// A boundary: its attributes (`BoundaryAttrs::pack`). A product: the hash of its attributes, the residency and what the `fits`
    /// read of its operands, the epoch of the telemetry and the kind of the answer.
    pub(super) k: [u64; 4],
    /// What the slot hashes besides the table and the extents: nothing for a boundary, the hash of the attributes for a product.
    pub(super) mix: u64,
}

/// What names the entries asked about in a key: the family and the number of the first one, in disjoint fields (the number in bits 0..8,
/// the family in 8..16, bit 16 set when there is a first entry). With the length (which the caller puts above bit 48) it names the
/// entries uniquely: every slice a key is made of is a run of a family's table (the whole table, a stage, a single entry) or a table
/// of the contraction family's own (`CONTRACTION_HALF`), a strategy's number is its place in its table, and a run of a table is
/// named by where it starts and how long it is (`entries_are_named_uniquely` checks it over every run of every table). It is not an
/// address: the slot a key hashes to (and so which keys evict one another, which the event counters show) must not move with the
/// layout of the binary.
#[inline(always)]
pub(super) fn entries_id(entries: &[Strategy]) -> u64 {
    debug_assert!(entries.len() < 1 << 16);
    match entries.first() {
        Some(first) => u64::from(first.id.1) | u64::from(first.id.0 as u8) << 8 | 1 << 16,
        None => 0,
    }
}

impl Words {
    #[inline(always)]
    pub(super) fn new(entries: &[Strategy], dims: [u32; 4], k: [u64; 4]) -> Words {
        Words { stage: entries_id(entries) | (entries.len() as u64) << 48, d01: u64::from(dims[0]) | u64::from(dims[1]) << 32, d23: u64::from(dims[2]) | u64::from(dims[3]) << 32, k, mix: 0 }
    }

    /// The words of a product: its attributes tell two products of the same extents apart in the table, too.
    #[inline(always)]
    pub(super) fn product(entries: &[Strategy], dims: [u32; 4], k: [u64; 4]) -> Words {
        Words { mix: k[0], ..Words::new(entries, dims, k) }
    }

    #[inline(always)]
    pub(super) fn slot(&self) -> usize {
        ((self.stage ^ self.d01 ^ self.d23.rotate_left(32) ^ self.mix).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
    }
}

/// What every selection of the cache is keyed on: the context (its generation, which a global input of `fits` changing bumps), the
/// epoch of its device parameters (`Context::params`), and the words of the subject.
#[derive(Clone, Copy)]
pub(super) struct SelectKey {
    pub(super) generation: u64,
    pub(super) params: u64,
    pub(super) words: Words,
}

impl SelState {
    /// The key of `words` on this context now.
    #[inline(always)]
    pub(super) fn key(&self, words: Words) -> SelectKey {
        SelectKey { generation: self.generation.load(Ordering::Acquire), params: self.params.load(Ordering::Relaxed), words }
    }
}

/// This thread's slots, without going through a closure that the compiler would leave out of line.
#[inline(always)]
pub(super) fn slots() -> &'static [Slot; SLOTS] {
    // SAFETY: `CACHE` is const-initialised and has no destructor (its slots hold `Copy` data), so its storage lives as long as the
    // thread and is never torn down before it ends. The reference stays on the calling thread (`Slot` holds `Cell`s, so it is not
    // `Sync`), and every access to a slot is a `Cell::get` or `set` of one word or a short `RefCell` borrow that calls nothing:
    // reentrancy cannot alias.
    CACHE.with(|slots| unsafe { &*std::ptr::from_ref(slots) })
}

/// The slot of the key, if it holds that key's answer.
#[inline(always)]
pub(super) fn probe(key: &SelectKey) -> Option<&'static Slot> {
    let words = &key.words;
    let slot = &slots()[words.slot()];
    let differs = (slot.generation.get() ^ key.generation)
        | (slot.params.get() ^ key.params)
        | (slot.stage.get() ^ words.stage)
        | (slot.d01.get() ^ words.d01)
        | (slot.d23.get() ^ words.d23)
        | (slot.k0.get() ^ words.k[0])
        | (slot.k1.get() ^ words.k[1])
        | (slot.k2.get() ^ words.k[2])
        | (slot.k3.get() ^ words.k[3]);
    (differs == 0).then_some(slot)
}

/// The slot of the key, now its own: the caller sets the answer.
#[inline(never)]
pub(super) fn claim(key: &SelectKey) -> &'static Slot {
    let words = &key.words;
    let slot = &slots()[words.slot()];
    slot.generation.set(key.generation);
    slot.params.set(key.params);
    slot.stage.set(words.stage);
    slot.d01.set(words.d01);
    slot.d23.set(words.d23);
    slot.k0.set(words.k[0]);
    slot.k1.set(words.k[1]);
    slot.k2.set(words.k[2]);
    slot.k3.set(words.k[3]);
    slot
}

/// Keeps `found` (a strategy of `entries` and its parameters) as the first fit of `key`.
pub(super) fn store_first(key: &SelectKey, entries: &[Strategy], found: (StrategyId, Params)) {
    if let Some(at) = entries.iter().position(|strategy| strategy.id == found.0) {
        let slot = claim(key);
        slot.at.set(at as u8);
        slot.answer.set(found.1);
    }
}

/// Whether the last selection of this thread came from the cache (tests).
#[cfg(test)]
pub(crate) fn last_was_hit() -> bool {
    LAST_HIT.with(Cell::get)
}
