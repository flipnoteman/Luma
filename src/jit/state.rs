//! The per-context state of the lazy graph.

use super::*;


/// The compiled kernels of one loop program, with the state layout each one was built for.
pub(super) type LoopKernels = Vec<(Vec<Option<usize>>, Arc<KernelCore>)>;

/// The instructions of a program and of its sub-programs, as shared by equal programs.
pub(super) type Structure = (Arc<Vec<Instr>>, Arc<Vec<Vec<Instr>>>);
/// The key of an axis-reduction kernel: its pass, element type and workgroup size.
pub(super) type ReduceKey = (crate::scan::AxisPass, &'static str, u32);

/// Makes a kernel again from its description, given the marker of the kernel (see [`JitState::indexed_native`]).
pub(super) type NativeAgain<'a> = dyn Fn(&luma_core::hal::kidx::IndexedKernel) -> Option<luma_core::RawKernel> + 'a;

/// Where a kernel stands (see [`JitState::acquire`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Acquire {
    /// Built by this process.
    InMemory,
    /// Built by an earlier process, whose structural index marker is in the kernel cache.
    OnDisk,
    /// Neither, or a backend that keeps no binaries by name.
    Unknown,
}

/// The key of a scan operator's kernel: [`Operator::id`] (its source names the element type), the pass and the workgroup size.
pub(crate) type OperatorScan = (u64, crate::scan::Pass, u32);

/// Per-context state of the fusion machinery.

#[derive(Debug)]
pub(crate) struct JitState {
    /// Generated kernels by the structure of their program.
    pub(super) kernels: BuildCache<program::FusedKey, Arc<KernelCore>>,
    /// Pre-parameterized keys mapped straight to their compiled kernel and appended uniform words,
    /// so repeating a step skips lowering and rewriting `key` on every launch.
    pub(super) fast_kernels: Mutex<FxMap<u64, Vec<FastKernel>>>,
    /// What the cost model knows of this context's kernels, and the trace's printed lines (see [`k3::State`]); one allocation, so that the fields the
    /// launch path reads keep their places.
    pub(super) k3: Box<k3::State>,
    /// Kernels being built on the compile pool for a call that runs another route meanwhile (see [`JitState::kernel_ahead`]), by
    /// the fast hash of their key.
    pub(super) ahead: Mutex<FxMap<u64, Ahead>>,
    /// The variant kernels (coarsened or vector) of programs whose plain kernel the call that asked for them built instead: their build
    /// starts when that call ends (see [`JitState::want_variant`]).
    pub(super) variants_wanted: Mutex<Vec<(program::FusedKey, Vec<u32>)>>,
    /// Whether [`JitState::variants_wanted`] holds anything: read at every flush, which must not take the lock for nothing.
    pub(super) variants_pending: std::sync::atomic::AtomicBool,
    /// `ContextOptions::synchronous_builds`: a kernel asked for ahead is built (and waited for) at the first ask.
    pub(super) synchronous_builds: std::sync::atomic::AtomicBool,
    /// A persona's context measures no host time: loop tuning and speculation use fixed numbers (see `ContextOptions::persona`).
    pub(crate) timers_pinned: std::sync::atomic::AtomicBool,
    /// The plans of the lazy joins that are written part by part when evaluated on their own (see [`stack::defer_concat`]).
    pub(crate) concats: Mutex<Vec<stack::ConcatPlan>>,
    /// Plans in [`JitState::concats`] at which the dead ones are dropped next (so the scan is amortised: [`stack::defer_concat`]).
    pub(crate) concats_prune_at: AtomicUsize,
    /// Per call site of `concat`, whether its joins are evaluated on their own (see [`stack::ConcatSites`]).
    pub(crate) concat_sites: stack::ConcatSites,
    /// What the host stages over unified memory know before the auxiliary CPU context exists (see [`hostexec::HostSites`]).
    pub(crate) host_sites: hostexec::HostSites,
    /// Kernels of store programs with transposed operands (see [`transpose::plan_fused`]).
    pub(super) fused: transpose::FusedCache,
    /// Time-blocked stencil kernels (see [`stencil`]) by their source.
    pub(super) stencils: BuildCache<String, Arc<KernelCore>>,
    /// The kernels of `scan` (see [`JitState::scan_kernel`]) by what their source is made of, so
    /// that a call does not generate and hash the source of a kernel it has run before.
    pub(super) scans: BuildCache<String, Arc<KernelCore>>,
    /// The kernels of the scans of an operator (see [`JitState::operator_scan_kernel`]),
    /// by the operator's id, the pass and the workgroup size: a lookup hashes those, not the operator's source.
    pub(super) operator_scans: Mutex<FxMap<OperatorScan, Arc<KernelCore>>>,
    /// The kernels of the axis reductions of `scan` by pass, element type and workgroup size (what their WGSL is a function of), so
    /// that a repeated call neither generates the source nor hashes it (see [`JitState::reduce_kernel`]).
    pub(super) reduce_kernels: Mutex<FxMap<ReduceKey, Arc<KernelCore>>>,
    /// Kernels built as Kernel IR that are not keyed by a program of fused instructions
    /// (register loops, stencils; see [`JitState::module_kernel`]).
    pub(super) modules: BuildCache<String, Arc<KernelCore>>,
    /// Register-loop kernels (see [`launch::run_loop_fused`]) by program and state layout, so
    /// that a loop run again does not generate and hash its source again.
    pub(super) loops: Mutex<FxMap<program::FusedKey, LoopKernels>>,
    /// What each call site of a library op has learned about being lazy (see [`structured::sites`]).
    pub(crate) sites: structured::sites::Sites,
    /// The conservative path (`LUMA_SAFE`, see `context::Policy`): no implicit trace following, the plan cache stays off, sites stay eager.
    pub(crate) policy: crate::context::Policy,
    /// The structured values made and not yet recorded (see [`multireduce`]), oldest first.
    pub(super) structured: Mutex<Vec<std::sync::Weak<structured::Structured>>>,
    /// What the strategy of a product at a call site does with an epilogue, by the shapes of its operands (see `lazy::epilogue_traits`).
    pub(super) epilogue_memo: Mutex<std::collections::HashMap<structured::lazy::EpilogueKey, structured::lazy::EpilogueTraits>>,
    /// How many times each structure of merged reductions was recorded (see `Tuning::reduce_multi_after`), by `fast_key_hash`.
    pub(super) merged_seen: Mutex<FxMap<u64, u32>>,
    /// Whether axis reductions are reduced when the call is made (see [`multireduce::LoopTune`]), and how many merged axis kernels ran.
    pub(super) axis_plain: Mutex<FxMap<u64, std::time::Instant>>,
    pub(super) axis_plain_sites: AtomicU32,
    /// The groups of axis reductions whose merged kernels were asked for ahead (see `Array::defer_axis`).
    pub(super) axis_prefetched: Mutex<std::collections::HashSet<u64>>,
    /// The kinds of groups recorded merged whose markers are not written yet.
    pub(super) axis_marks: Mutex<Vec<u64>>,
    /// The kernels this process built whose structural index markers are not written yet (see [`JitState::acquire`]): the file name of the marker
    /// and the kernel. Written when the context closes, like the markers of merged groups, once the kernel's binary exists.
    pub(super) kidx_pending: Mutex<Vec<(String, Arc<KernelCore>)>>,
    /// What every key of this context is fingerprinted with besides the key (see [`JitState::index_stem`]).
    pub(super) kidx_env: OnceLock<u64>,
    /// The timed loads from the index, for H8 (see [`cost::DiskLoads`]).
    pub(super) disk_loads: cost::DiskLoads,
    /// The programs (with the staging layout of their kernel) this process compiled a kernel for (see [`JitState::kernel_compiled`]).
    pub(super) compiled: Mutex<crate::gpu::hash::FxSet<u64>>,
    /// The instructions of the lowered programs of the kernels this process generated (H9, see [`JitState::instructions_generated`]).
    pub(super) generated_instrs: AtomicU64,
    /// What the graphs this context captured cost over what the calibration said (see [`replay::CaptureSeen`]).
    pub(crate) capture_seen: replay::CaptureSeen,
    /// Whether a kernel loaded from the structural index is checked against a fresh build (see [`JitState::verify_indexed`]).
    pub(super) kidx_verify: AtomicBool,
    /// What the first axis reduction made since the last `eval_all` reads (see [`JitState::note_axis_site`]).
    pub(super) axis_first_read: Mutex<multireduce::FirstRead>,
    pub(super) axis_merged: AtomicU32,
    /// The sites of the axis reductions made since the last `eval_all` (see [`JitState::loop_tune`]).
    pub(super) axis_iteration: Mutex<Vec<(u64, u64)>>,
    pub(super) axis_loop: AtomicU64,
    /// Whether an axis reduction was ever noted on this context (see [`JitState::loop_tune`]).
    pub(super) axis_seen: AtomicBool,
    /// What was measured of each loop, by the place it calls `eval_all` at and the axis reductions it makes.
    pub(super) loop_tunes: Mutex<FxMap<u64, multireduce::LoopTune>>,
    /// What the rewrite engine decided when the context opened, and the programs its normaliser remembers (see [`rules`]).
    pub(crate) rules: rules::RulesState,
    /// The contraction orders `einsum` searched under `numerics.reassociate`, by spec, shapes and numerics.
    pub(crate) einsum_paths: crate::einsum::PathMemo,
    /// What the selection cache of the strategy registry needs of the context (see [`structured::select`]).
    pub(crate) selcache: structured::select::SelState,
    /// Sampled launch timings of strategies (see [`structured::telemetry`]).
    pub(crate) telemetry: structured::telemetry::Telemetry,
    /// Verified exploration and the tuning file (W4-U7).
    pub(crate) explorer: structured::explore::Explorer,
    /// Kernels of non-baseline strategies built so far, against the variant budget.
    pub(crate) variants: structured::select::Variants,
    /// Nodes `eval` asked for that are not computed yet; dropped ones are skipped.
    pub(super) requested: Mutex<RequestList>,
    pub(super) max_nodes: AtomicUsize,
    pub(super) inputs_limit: AtomicUsize,
    #[cfg(test)]
    pub(super) device_inputs: usize,
    /// Overrides [`Tuning::max_live`] when not 0 (tests).
    pub(super) max_live: AtomicUsize,
    /// Overrides [`Tuning::max_inlined`] when not 0 (tests).
    pub(super) max_inlined: AtomicUsize,
    /// Replaces the context's cost model and the cost of a launch when set (tests).
    #[cfg(test)]
    pub(super) cost_override: Mutex<Option<(cost::CostModel, f64)>>,
    /// Whether workgroup staging may be chosen (tests switch it off to compare).
    #[cfg(test)]
    pub(super) staging: AtomicBool,
    /// The staging of the last kernel looked up (tests).
    #[cfg(test)]
    pub(super) last_staging: Mutex<Option<staging::Staging>>,
    /// What judging a program (see [`inline::judge`]) found, by the structure of the program.
    pub(super) judgements: Mutex<FxMap<u64, Vec<judgement::JudgementEntry>>>,
    /// Launches a site made while its staged kernel was not built, and asks of a product site that found its fused kernel not built (see
    /// `k7`), by the hash of its key or of the site.
    pub(super) site_launches: Mutex<FxMap<u64, u32>>,
    /// The estimates of the last judgement made, as text (tests).
    #[cfg(test)]
    pub(super) last_judgement: Mutex<Option<String>>,
    /// The programs seen so far by their shape hash, to make equal ones share their
    /// instructions (see [`JitState::intern`]).
    structures: Mutex<FxMap<u64, Vec<Structure>>>,
    /// The programs built from graphs seen so far, to build them again from graphs of the same
    /// shape without walking them (see [`program::Recipe`]).
    pub(super) recipes: Mutex<program::RecipeTable>,
    /// How many programs were built from a recipe (tests).
    #[cfg(test)]
    pub(super) recipe_hits: AtomicU64,
    /// Counts the writes into buffers, so that [`ConsTable`] never outlives a change of contents.
    pub(super) write_epoch: AtomicU64,
    /// The id the next node had when an evaluation last looked at whether to drop the dead entries of the cons table (see [`JitState::cons_release`]).
    pub(super) release_id: AtomicU64,
    /// The planner's decisions made while profiling or after `record_decisions`, if on.
    pub(super) decisions: Mutex<Option<Vec<Decision>>>,
    /// Instructions of the program of the last kernel looked up (tests).
    #[cfg(test)]
    pub(super) last_program_len: AtomicUsize,
    /// Selects computed as `if`/`else` in the last kernel built (tests).
    #[cfg(test)]
    pub(super) last_branches: AtomicUsize,
    /// Whether [`simplify`] runs (tests switch it off to compare against the unsimplified result).
    #[cfg(test)]
    pub(super) simplify: AtomicBool,
    /// Instructions of the last lowered program a kernel was built from (tests).
    #[cfg(test)]
    pub(super) last_inlined_len: AtomicUsize,
    /// Most element-instructions per launch of a register loop; 0: sized by the cost model (see
    /// `launch::steps_per_launch`). Only tests set it.
    pub(super) loop_work: AtomicU64,
    pub(super) stats: Stats,
    /// Event counters (off by default, see [`crate::counters`]).
    pub(crate) counters: Arc<crate::counters::Counters>,
    /// Tells this state from the ones of other contexts (the `eval` history of a thread is kept by the thread, see [`looped`]).
    pub(super) id: u64,
    /// Only held here: the per-thread lists of this context ([`Slots`]) see by it when the
    /// context is gone.
    pub(super) alive: Arc<()>,
    /// Follows reduction readbacks to find loops that can be speculated (see [`speculate`]).
    pub(super) speculation: Mutex<speculate::Tracker>,
    /// The programs of register loops that ran before, by call site (see [`rerun`]).
    pub(super) reruns: Mutex<rerun::Cache>,
    /// The plans of the evaluations `eval` made (see [`plancache`]).
    pub(super) plans: Mutex<plancache::Table>,
    /// Whether evaluations use [`JitState::plans`] (`LUMA_PLAN_CACHE=off` switches it off): `PLAN_CACHE_ON`, plus `EXPLAINING` while
    /// `Context::explain` runs, which makes `plancache::usable` (which tests `== PLAN_CACHE_ON`, `TRACING` aside) refuse at no cost of its own.
    pub(super) plan_cache: AtomicU8,
    /// Changes whenever a setting that decides how graphs are planned does: part of every key of
    /// [`JitState::plans`].
    pub(super) plan_epoch: AtomicU64,
    pub(super) plan_stats: plancache::Stats,
    /// The recorded launches of factorisation calls by key (see `dense::graph`).
    pub(crate) factor_plans: crate::dense::graph::FactorPlans,
    /// What this context knows of trace following (see [`follow`]).
    pub(super) follow: follow::Shared,
    /// Evaluations the plan cache still sits out (see [`plancache`]).
    pub(super) plan_skip: AtomicU32,
    /// Whether [`JitState::decisions`] is recording (kept apart so that looking is a load).
    pub(super) decisions_on: AtomicBool,
    /// Nodes of this context that are alive and pending (see [`Node::settled`]): the plan cache
    /// replays only if the graph it walked is all of them.
    pub(super) pending_nodes: std::sync::atomic::AtomicI64,
    /// Whether the context ever made the leaf of a structured value: the plan cache then cannot bound the nodes a graph holds by what
    /// its roots stand above (a value's operands are not below its leaf).
    pub(super) deferred_seen: AtomicBool,
    pub(crate) rownorm: rownorm::State,
}

/// Counters of the fusion machinery, read by tests.
#[derive(Debug, Default)]
pub(super) struct Stats {
    /// Kernels generated and compiled, or loaded by the structural index.
    pub(super) built: AtomicU64,
    /// Kernel lookups answered from the cache.
    pub(super) hits: AtomicU64,
    /// Elementwise kernels launched.
    pub(super) elementwise_launches: AtomicU64,
    /// Fused first passes of reductions launched.
    pub(super) reduce_launches: AtomicU64,
    /// Passes of reductions after the first (over partial results, or over a buffer).
    pub(super) reduce_passes: AtomicU64,
    /// Register loops run from a rerun instead of a flattened trace (see [`rerun`]).
    pub(super) replays: AtomicU64,
    /// Of those, the ones whose launches had started before the step ran.
    pub(super) speculated: AtomicU64,
    /// Of the elementwise launches, the tiled transposes (see [`transpose`]).
    pub(super) transposes: AtomicU64,
    /// Of the elementwise launches, the ones that ran several elements per invocation (see [`coarsen`]).
    pub(super) coarsened: AtomicU64,
    /// Of the elementwise launches, the ones that ran the vector variant (see [`coarsen::vectorizable`]).
    pub(super) vectorized: AtomicU64,
}

impl JitState {
    pub(crate) fn new(limits: &luma_core::DeviceLimits, numerics: &crate::numerics::Numerics, policy: crate::context::Policy) -> Self {
        let max_nodes = std::env::var(MAX_NODES_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_NODES)
            .clamp(1, MAX_NODES_LIMIT);
        // One storage binding is the output, plus luma's grid uniform and Params uniform (counted
        // against the same per-stage buffer table on Metal).
        let device_inputs = (limits.max_storage_buffers as usize)
            .saturating_sub(3)
            .clamp(1, MAX_INPUTS);
        let max_inputs = std::env::var(MAX_INPUTS_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map_or(device_inputs, |limit| limit.clamp(1, device_inputs));
        let counters: Arc<crate::counters::Counters> = Arc::default();
        JitState {
            kernels: BuildCache::default(),
            fast_kernels: Mutex::new(FxMap::default()),
            k3: Box::default(),
            ahead: Mutex::new(FxMap::default()),
            variants_wanted: Mutex::new(Vec::new()),
            variants_pending: std::sync::atomic::AtomicBool::new(false),
            synchronous_builds: std::sync::atomic::AtomicBool::new(false),
            timers_pinned: std::sync::atomic::AtomicBool::new(false),
            concats: Mutex::new(Vec::new()),
            concats_prune_at: AtomicUsize::new(stack::CONCATS_PRUNE_MIN),
            concat_sites: stack::ConcatSites::default(),
            host_sites: hostexec::HostSites::default(),
            fused: transpose::FusedCache::default(),
            stencils: BuildCache::default(),
            scans: BuildCache::default(),
            operator_scans: Mutex::new(FxMap::default()),
            reduce_kernels: Mutex::new(FxMap::default()),
            modules: BuildCache::default(),
            loops: Mutex::new(FxMap::default()),
            sites: structured::sites::Sites::new(policy),
            policy,
            structured: Mutex::new(Vec::new()),
            epilogue_memo: Mutex::new(std::collections::HashMap::new()),
            merged_seen: Mutex::new(FxMap::default()),
            axis_plain: Mutex::new(FxMap::default()),
            axis_plain_sites: AtomicU32::new(0),
            axis_prefetched: Mutex::new(std::collections::HashSet::new()),
            axis_marks: Mutex::new(Vec::new()),
            kidx_pending: Mutex::new(Vec::new()),
            kidx_env: OnceLock::new(),
            disk_loads: cost::DiskLoads::default(),
            compiled: Mutex::new(crate::gpu::hash::FxSet::default()),
            generated_instrs: AtomicU64::new(0),
            capture_seen: replay::CaptureSeen::new(),
            kidx_verify: AtomicBool::new(policy.verify_index()),
            axis_first_read: Mutex::new(multireduce::FirstRead::default()),
            axis_merged: AtomicU32::new(0),
            axis_iteration: Mutex::new(Vec::new()),
            axis_loop: AtomicU64::new(0),
            axis_seen: AtomicBool::new(false),
            loop_tunes: Mutex::new(FxMap::default()),
            einsum_paths: Mutex::new(FxMap::default()),
            rules: rules::RulesState::new(numerics),
            selcache: structured::select::SelState::new(policy.selcache()),
            telemetry: structured::telemetry::Telemetry::default(),
            explorer: structured::explore::Explorer::default(),
            variants: structured::select::Variants::default(),
            requested: Mutex::new(RequestList::default()),
            max_nodes: AtomicUsize::new(max_nodes),
            inputs_limit: AtomicUsize::new(max_inputs),
            #[cfg(test)]
            device_inputs,
            max_live: AtomicUsize::new(0),
            max_inlined: AtomicUsize::new(0),
            #[cfg(test)]
            cost_override: Mutex::new(None),
            #[cfg(test)]
            staging: AtomicBool::new(true),
            #[cfg(test)]
            last_staging: Mutex::new(None),
            judgements: Mutex::new(FxMap::default()),
            site_launches: Mutex::new(FxMap::default()),
            #[cfg(test)]
            last_judgement: Mutex::new(None),
            structures: Mutex::new(FxMap::default()),
            recipes: Mutex::new(program::RecipeTable::default()),
            #[cfg(test)]
            recipe_hits: AtomicU64::new(0),
            write_epoch: AtomicU64::new(0),
            release_id: AtomicU64::new(0),
            decisions: Mutex::new(env_records_decisions().then(Vec::new)),
            #[cfg(test)]
            last_program_len: AtomicUsize::new(0),
            #[cfg(test)]
            last_branches: AtomicUsize::new(0),
            #[cfg(test)]
            simplify: AtomicBool::new(true),
            #[cfg(test)]
            last_inlined_len: AtomicUsize::new(0),
            loop_work: AtomicU64::new(0),
            stats: Stats::default(),
            counters: Arc::clone(&counters),
            id: NEXT_JIT_ID.fetch_add(1, Ordering::Relaxed),
            alive: Arc::new(()),
            speculation: Mutex::new(speculate::Tracker::new(
                !std::env::var(SPECULATE_ENV).is_ok_and(|value| value.trim().eq_ignore_ascii_case("off")),
            )),
            reruns: Mutex::new(rerun::Cache::default()),
            plans: Mutex::new(plancache::Table::default()),
            plan_cache: AtomicU8::new(plancache::state(policy.online(), std::env::var(plancache::ENV).ok().as_deref())),
            plan_epoch: AtomicU64::new(0),
            plan_stats: plancache::Stats::default(),
            factor_plans: crate::dense::graph::FactorPlans::default(),
            follow: follow::Shared::new(counters),
            plan_skip: AtomicU32::new(0),
            decisions_on: AtomicBool::new(env_records_decisions()),
            pending_nodes: std::sync::atomic::AtomicI64::new(0),
            deferred_seen: AtomicBool::new(false),
            rownorm: rownorm::State::default(),
        }
    }

    pub(crate) fn max_nodes(&self) -> usize {
        self.max_nodes.load(Ordering::Relaxed)
    }

    /// Most values a fused kernel keeps live at once (see [`launch`]).
    pub(crate) fn max_live(&self, tuning: &crate::tuning::Tuning) -> usize {
        match self.max_live.load(Ordering::Relaxed) {
            0 => tuning.max_live,
            forced => forced,
        }
    }

    /// Most instructions of a lowered program (see [`inline`]).
    pub(crate) fn max_inlined(&self, tuning: &crate::tuning::Tuning) -> usize {
        match self.max_inlined.load(Ordering::Relaxed) {
            0 => tuning.max_inlined,
            forced => forced,
        }
    }

    /// Returns the buffers of precomputed speculation to the pool.
    pub(crate) fn drop_speculated(&self) {
        // A readback holds the lock while it computes (and may evict, which lands here): skip then.
        if let Ok(mut tracker) = self.speculation.try_lock() {
            tracker.clear_cache();
        }
    }

    /// Makes the instructions of `key` the ones every equal program shares, so that comparing
    /// keys from here on is a comparison of addresses.
    pub(crate) fn intern(&self, key: &mut program::FusedKey) {
        let mut structures = lock(&self.structures);
        if structures.len() >= 4096 {
            structures.clear();
        }
        let entries = structures.entry(key.shape).or_default();
        let same = |known: &(Arc<Vec<Instr>>, Arc<Vec<Vec<Instr>>>)| {
            (Arc::ptr_eq(&known.0, &key.instrs) || known.0 == key.instrs) && (Arc::ptr_eq(&known.1, &key.subs) || known.1 == key.subs)
        };
        match entries.iter().find(|known| same(known)) {
            Some((instrs, subs)) => {
                key.instrs = Arc::clone(instrs);
                key.subs = Arc::clone(subs);
            }
            None => entries.push((Arc::clone(&key.instrs), Arc::clone(&key.subs))),
        }
    }

    /// Counts a reduction pass other than the fused first one (see [`Stats`]).
    pub(crate) fn note_reduce_pass(&self) {
        self.stats.reduce_passes.fetch_add(1, Ordering::Relaxed);
    }

    /// Records that a buffer's contents are about to change (or did): operations written before
    /// are not the same values as identical ones written after.
    pub(crate) fn note_write(&self) {
        if self.follow_on() {
            follow::note_write(self);
        }
        self.write_epoch.fetch_add(1, Ordering::Relaxed);
    }

}
