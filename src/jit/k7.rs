//! K7 for staging (W5 5a-8; PLAN §5b decisions 7-9, COST-MODEL §3.3): whether a launch that has the direct kernel built takes the staged
//! kernel from the structural index now.

use super::*;

/// A staged kernel taken at a launch of its site (see [`JitState::staged_beats_direct`]): the launch's number and the two costs it weighed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StagedLoad {
    pub(crate) launch: u32,
    pub(crate) load_ns: f64,
    pub(crate) saves_ns: f64,
}

/// What a launch of a site does about its staged kernel while the direct one runs (see [`JitState::staged_beats_direct`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum K7Step {
    /// Neither: the incumbent route (the pool builds the staged kernel, the call runs the direct one meanwhile).
    Incumbent,
    /// Run the direct kernel and leave the staged one alone: loading it does not pay yet, and the pool is not started so that it does not
    /// load it beside the calls (it would then have started at the first launch and the count could never decide).
    Defer,
    /// Load the staged kernel on the calling thread now.
    Load,
}

/// The step of the `launch`th launch of a site: the load (`load_ns`, once) is paid back by `saves_ns` per launch from the
/// `ceil(load_ns / saves_ns)`th, if the kernel is on disk (`acquire`, asked only then); a kernel the pool started is left to it.
fn staged_k7_step(load_ns: f64, saves_ns: f64, launch: u32, pool_started: bool, acquire: impl FnOnce() -> Acquire) -> K7Step {
    if saves_ns <= 0.0 || pool_started || acquire() != Acquire::OnDisk {
        K7Step::Incumbent
    } else if f64::from(launch) >= (load_ns / saves_ns).ceil() {
        K7Step::Load
    } else {
        K7Step::Defer
    }
}

impl JitState {
    /// Counts one more launch of the site `hash` (this process's, while its kernel was not built) and returns the count.
    fn count_site(&self, hash: u64) -> u32 {
        let mut sites = lock(&self.site_launches);
        if sites.len() >= 4096 {
            sites.clear();
        }
        let count = sites.entry(hash).or_insert(0);
        *count = count.saturating_add(1);
        *count
    }

    /// Counts one more ask of the product `dims` (`[m, n, k]`) at `site` that found its fused kernel not built (see
    /// `contraction::built_or_evaluated`) and returns the count: this process's asks of that product, this one included. A site that
    /// asks for one product again and again has a kernel that is never the one before it (a loop-carried chain); one that makes the
    /// products of layers of other shapes asks once for each.
    pub(crate) fn count_site_ask(&self, site: &'static Location<'static>, dims: [u32; 3]) -> u32 {
        use std::hash::{Hash, Hasher};
        let mut hasher = FxHasher::default();
        ("product ask", site.file(), site.line(), site.column(), dims).hash(&mut hasher);
        self.count_site(hasher.finish())
    }

    /// Whether a call that has a built kernel for the program without staging (`direct`, in memory: acquiring it costs nothing) loads the
    /// staged kernel of `key` on the calling thread instead of leaving it to the pool (PLAN §5b decision 7-9; COST-MODEL §3.3, constants
    /// as functions of measured costs). Loading it through the structural index costs H8 (`DeviceParams::disk_load_ns`) once and staging
    /// saves `staging_saves_ns` per launch, so it pays from the `n`th launch of the site (this process's count of its launches while the
    /// staged kernel was not built), `n = ceil(H8 / saves)`: the site's own history is the evidence that it repeats. Unmeasured H8, no saving,
    /// a kernel not on disk, or one the pool has started (its remaining time is unknown: not loaded twice) keep the incumbent route. Before the
    /// `n`th launch the direct kernel runs and the pool is not started ([`K7Step::Defer`]): the incumbent starts it at the first launch.
    pub(crate) fn staged_beats_direct(&self, ctx: &Context, key: &program::FusedKey, scalars: &[u32], len: usize) -> (K7Step, StagedLoad) {
        let none = StagedLoad { launch: 0, load_ns: 0.0, saves_ns: 0.0 };
        let Some(load_ns) = self.disk_loads.estimate(ctx) else { return (K7Step::Incumbent, none) };
        let hash = fast_key_hash(key);
        let pool_started = lock(&self.ahead).contains_key(&hash);
        let Some(saves_ns) = self.staging_saves_ns(ctx, key, len) else { return (K7Step::Incumbent, none) };
        let launch = self.count_site(hash);
        let acquire = || {
            let (mut planned, mut planned_scalars) = (key.clone(), scalars.to_vec());
            self.parameterize_any(ctx, &mut planned, &mut planned_scalars);
            self.acquire(ctx, &planned)
        };
        (staged_k7_step(load_ns, saves_ns, launch, pool_started, acquire), StagedLoad { launch, load_ns, saves_ns })
    }

    /// The kernel a launch of `key` takes while the one of `direct`, the same program without staging, is built and its own is not (W5
    /// 5a-8, see [`JitState::staged_beats_direct`]): the staged kernel, loaded from the structural index now, or the direct one while the
    /// load does not pay yet; the incumbent route otherwise ([`JitState::kernel_ahead`]: the staged kernel built on the pool meanwhile, `None` while it is).
    pub(crate) fn staged_route(&self, ctx: &Context, key: &mut program::FusedKey, direct: &program::FusedKey, scalars: &mut Vec<u32>, len: usize, origin: (&'static str, &'static Location<'static>)) -> Result<Option<Arc<KernelCore>>> {
        let (step, load) = self.staged_beats_direct(ctx, key, scalars, len);
        match step {
            K7Step::Load => {
                log::debug!("luma: staged kernel loaded at launch {} of its site (H8 {:.0} ns, saving {:.0} ns per launch)", load.launch, load.load_ns, load.saves_ns);
                if self.recording_decisions() {
                    let label = format!("staged loaded at launch {} (H8 {:.0} ns, saving {:.0} ns per launch)", load.launch, load.load_ns, load.saves_ns);
                    self.note_decision(Decision::new(origin.0, origin.1, DecisionSite::Staging, label));
                }
                self.kernel(ctx, key, scalars).map(Some)
            }
            K7Step::Defer => {
                key.clone_from(direct);
                self.kernel(ctx, key, scalars).map(Some)
            }
            K7Step::Incumbent => self.kernel_ahead(ctx, key, scalars),
        }
    }

    /// Whether the kernel of `key` (as [`JitState::kernel`] is asked for it: planned, not yet parameterized) is built and ready to launch.
    /// Nothing is built or started.
    pub(crate) fn kernel_built(&self, key: &program::FusedKey) -> bool {
        let fast_hash = fast_key_hash(key);
        lock(&self.fast_kernels).get(&fast_hash).is_some_and(|list| list.iter().any(|entry| entry.matches(key) && entry.core.raw.is_ready()))
    }

    /// Whether the kernel of `key` (as [`JitState::kernel`] is asked for it) is in this process or loads from the structural index: a call
    /// takes it for the cost of a load (about 50 us on cuda) where one that is neither is compiled. Nothing is built or started.
    pub(crate) fn kernel_loadable(&self, ctx: &Context, key: &program::FusedKey, scalars: &[u32]) -> bool {
        let (mut planned, mut planned_scalars) = (key.clone(), scalars.to_vec());
        self.parameterize_any(ctx, &mut planned, &mut planned_scalars);
        self.acquire(ctx, &planned) != Acquire::Unknown
    }

    /// Whether a kernel that runs `key` is built and ready to launch: [`JitState::kernel_built`], or a kernel that only differs from the
    /// one `key` asks for in what parameterizing moves to the uniform (see [`JitState::kernel_gated`]). Nothing is built or started.
    pub(crate) fn kernel_known(&self, ctx: &Context, key: &program::FusedKey, scalars: &[u32]) -> bool {
        if self.kernel_built(key) {
            return true;
        }
        let (mut built_key, mut built_scalars) = (key.clone(), scalars.to_vec());
        self.parameterize_any(ctx, &mut built_key, &mut built_scalars);
        self.kernels.get(&built_key).is_some_and(|core| core.raw.is_ready() && !core.raw.failed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_staged_kernel_is_loaded_from_the_launch_that_pays_for_it_and_only_where_it_can_be() {
        use super::{K7Step::{Defer, Incumbent, Load}, staged_k7_step};
        let step = |load, saves, launch, pool, acquire| staged_k7_step(load, saves, launch, pool, || acquire);
        // 21.4 us to load, 5.7 us saved per launch: ceil(3.75) = the 4th launch, not before (the direct kernel runs meanwhile).
        for launch in 1..=3 {
            assert_eq!(step(21_400.0, 5_700.0, launch, false, Acquire::OnDisk), Defer, "launch {launch}");
        }
        assert_eq!(step(21_400.0, 5_700.0, 4, false, Acquire::OnDisk), Load);
        assert_eq!(step(21_400.0, 5_700.0, 9, false, Acquire::OnDisk), Load);
        // An exact multiple: paid back at the launch that has saved as much as the load cost.
        assert_eq!((step(20.0, 5.0, 3, false, Acquire::OnDisk), step(20.0, 5.0, 4, false, Acquire::OnDisk)), (Defer, Load));
        assert_eq!(step(100.0, 100.0, 1, false, Acquire::OnDisk), Load);
        // The incumbent: no saving, a kernel the pool started, one not on disk or already built here.
        assert_eq!(step(1.0, 0.0, 99, false, Acquire::OnDisk), Incumbent);
        assert_eq!(step(1.0, -5.0, 99, false, Acquire::OnDisk), Incumbent);
        assert_eq!(step(1.0, 1.0, 99, true, Acquire::OnDisk), Incumbent);
        assert_eq!(step(1.0, 1.0, 99, false, Acquire::Unknown), Incumbent);
        assert_eq!(step(1.0, 1.0, 99, false, Acquire::InMemory), Incumbent);
    }
}
