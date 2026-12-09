//! The structural index of kernels in the JIT (see [`luma_core::hal::kidx`]): the name of a kernel's marker, where a kernel stands, loading a
//! kernel by its marker and writing the markers of the kernels a context built.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::*;

impl JitState {
    /// The cache of kernel binaries the structural index of this context's backend lives in, and the file name of the marker of the kernel
    /// `material` names in it. The name is two independent hashes of everything the kernel's source is a function of: `material` (the
    /// program's key with its lowering, or the key or source of a library kernel, with a tag for the kind), the tuning, the segment length,
    /// the device's features and the numerics of the context, the device and driver (the key of the cache), and the sources of the code
    /// that generates kernels (a build whose generators differ names its markers differently). `None` where the backend keeps no binaries
    /// by name or the cache is off.
    pub(super) fn index_stem(&self, ctx: &Context, material: &(impl std::hash::Hash + ?Sized)) -> Option<(Arc<luma_core::DiskCache>, String)> {
        use std::hash::{Hash, Hasher};
        let index = ctx.hal().kernel_index().filter(|disk| disk.dir().is_some())?;
        let env = *self.kidx_env.get_or_init(|| {
            let mut hasher = FxHasher::default();
            (env!("LUMA_SRC_REVISION"), luma_core::hal::kidx::SOURCE_REVISION, index.key()).hash(&mut hasher);
            (ctx.tuning(), u32::try_from(ctx.segment_bytes() / 4).unwrap_or(u32::MAX), ctx.info().features, ctx.numerics(), ctx.caps().bits()).hash(&mut hasher);
            // The settings of the environment: the generators of library kernels read some of them (panel widths, tile sizes) that no key
            // names, which no process notices that runs with one setting throughout. Those that name the cache or the report are no part of it.
            let mut settings: Vec<(String, String)> = std::env::vars_os()
                .filter_map(|(name, value)| Some((name.into_string().ok()?, value.to_string_lossy().into_owned())))
                .filter(|(name, _)| name.starts_with("LUMA_") && !matches!(name.as_str(), "LUMA_CACHE_DIR" | "LUMA_CACHE" | "LUMA_TELEMETRY" | "LUMA_KIDX_VERIFY"))
                .collect();
            settings.sort();
            settings.hash(&mut hasher);
            hasher.finish()
        });
        let mut first = FxHasher::default();
        (env, material).hash(&mut first);
        // The second hash starts from another state, so that two keys that collide in one do not in both.
        let mut second = FxHasher::default();
        (0x9e37_79b9_7f4a_7c15_u64, material, env.rotate_left(31)).hash(&mut second);
        Some((Arc::clone(index), luma_core::hal::kidx::stem([first.finish(), second.finish()])))
    }

    /// Whether this process has the scan kernel `key` in memory (built or loaded earlier).
    pub(crate) fn scan_resident(&self, key: &str) -> bool {
        self.scans.get(&key.to_owned()).is_some()
    }

    /// Where the kernel of `key` (as [`JitState::build_kernel`] gets it: parameterized) stands: built in this process, built by an earlier
    /// one with its binary in the kernel cache (its marker is there), or neither. A memory lookup and a stat; nothing is built, loaded or
    /// waited for. A backend that keeps no binaries by name (wgpu: its pipeline cache is one blob of the driver's) answers `InMemory`
    /// or `Unknown`.
    #[cfg_attr(not(test), allow(dead_code, reason = "the staging decision (W5 5a-8) asks it; the build path reads the marker itself"))]
    pub(crate) fn acquire(&self, ctx: &Context, key: &program::FusedKey) -> Acquire {
        if self.kernels.get(key).is_some() {
            return Acquire::InMemory;
        }
        self.acquire_indexed(ctx, &("fused", key))
    }

    /// [`JitState::acquire`] of a kernel that this process has not built.
    #[cfg_attr(not(test), allow(dead_code, reason = "see `JitState::acquire`"))]
    pub(super) fn acquire_indexed(&self, ctx: &Context, material: &(impl std::hash::Hash + ?Sized)) -> Acquire {
        Self::acquire_marked(self.index_stem(ctx, material).as_ref().map(|(index, stem)| (&**index, stem.as_str())))
    }

    /// [`JitState::acquire`] of a kernel not built in this process, whose marker would be `stem` in `index` (`None`: no index).
    pub(super) fn acquire_marked(index: Option<(&luma_core::DiskCache, &str)>) -> Acquire {
        match index {
            Some((index, stem)) if index.has_blob(stem) => Acquire::OnDisk,
            _ => Acquire::Unknown,
        }
    }

    /// The kernel `material` names, loaded from the kernel cache by the name its marker gives where an earlier process left it (no source
    /// generated, nothing parsed), else made by `build`, which then gets a marker when the context closes (see [`JitState::index_take`]).
    /// A marker that cannot be used (a stale one: its binary is gone or does not load) is deleted, and `build` runs.
    pub(crate) fn indexed(&self, ctx: &Context, material: &(impl std::hash::Hash + ?Sized), label: &str, build: impl FnOnce() -> Result<Arc<KernelCore>>) -> Result<Arc<KernelCore>> {
        self.indexed_native(ctx, material, label, None, build)
    }

    /// [`JitState::indexed`] for a kernel the backend may make from a description (`native`: the kernel it describes, given the marker's
    /// record of which bindings the shader uses; `None` where the backend does not): a marker of such a kernel (see
    /// [`luma_core::hal::kidx::NATIVE_RECORD`]) is answered by `native` instead of by the backend's index.
    pub(crate) fn indexed_native(
        &self,
        ctx: &Context,
        material: &(impl std::hash::Hash + ?Sized),
        label: &str,
        native: Option<&NativeAgain<'_>>,
        build: impl FnOnce() -> Result<Arc<KernelCore>>,
    ) -> Result<Arc<KernelCore>> {
        let stem = self.index_stem(ctx, material);
        if let Some((index, stem)) = &stem {
            let start = std::time::Instant::now();
            let mut timed = false;
            // No stat first: the marker of a kernel no process made is the common miss.
            let found = index.find_blob(stem, luma_core::hal::kidx::KERNEL_INDEX_MAGIC);
            if found != luma_core::hal::cache::Blob::Absent {
                let loaded = found.found().and_then(|bytes| luma_core::hal::kidx::IndexedKernel::decode(&bytes)).and_then(|marker| {
                    let raw = if marker.backend == luma_core::hal::kidx::NATIVE_RECORD { native?(&marker)? } else { timed = true; ctx.hal().load_indexed(&marker.backend)? };
                    Some(Arc::new(marker.into_kernel(Arc::from(label), raw)))
                });
                match loaded {
                    Some(core) => {
                        // H8 is the load of a binary through the index; a kernel made again from its spec is another cost.
                        if timed {
                            self.disk_loads.note(ctx, start.elapsed().as_secs_f64() * 1e9);
                        }
                        if self.kidx_verify.load(Ordering::Relaxed) {
                            self.verify_indexed(ctx, stem, label, &core, build)?;
                        }
                        log::debug!("luma: loaded {label} from the structural index");
                        return Ok(core);
                    }
                    None => index.remove_blob(stem),
                }
            }
        }
        let core = build()?;
        if let Some((_, stem)) = stem {
            lock(&self.kidx_pending).push((stem, Arc::clone(&core)));
        }
        Ok(core)
    }

    /// Sets whether a load from the index is verified (see [`JitState::verify_indexed`]).
    #[cfg(test)]
    pub(crate) fn set_kidx_verify(&self, on: bool) {
        self.kidx_verify.store(on, Ordering::Relaxed);
    }

    /// `LUMA_KIDX_VERIFY`: the kernel `loaded` from the marker `stem` is built again by `build` (the generators run, the binary it makes is the
    /// one the cache keeps) and what the backend and the host record of the new kernel must be what the marker holds. They are not when
    /// a source that generates kernels is not in the revision the marker's name has (see `build.rs`): the marker would hand out a binary
    /// of other code, which no key tells. Panics then, naming the kernel.
    pub(super) fn verify_indexed(&self, ctx: &Context, stem: &str, label: &str, loaded: &KernelCore, build: impl FnOnce() -> Result<Arc<KernelCore>>) -> Result<()> {
        let fresh = build()?;
        // A kernel that failed to compile is the launch's to report; an index record is made of a kernel that compiled.
        if fresh.raw.resolve_any().is_err() {
            return Ok(());
        }
        let backend = ctx.hal();
        let (Some(was), Some(now)) = (backend.index_record(&loaded.raw), backend.index_record(&fresh.raw)) else { return Ok(()) };
        let (was, now) = (luma_core::hal::kidx::IndexedKernel::encode(loaded, &was), luma_core::hal::kidx::IndexedKernel::encode(&fresh, &now));
        if was != now {
            // What differs, field by field (the backend's record names the binary: its text shows which two kernels these are).
            let fields = |bytes: &[u8]| luma_core::hal::kidx::IndexedKernel::decode(bytes);
            let differs = match (fields(&was), fields(&now)) {
                (Some(was), Some(now)) => {
                    let mut out = String::new();
                    let mut note = |name: &str, same: bool, was: String, now: String| {
                        if !same {
                            out += &format!("\n  {name}: marker {was}, fresh {now}");
                        }
                    };
                    note("bindings", was.bindings == now.bindings, format!("{:?}", was.bindings), format!("{:?}", now.bindings));
                    note("declared", was.declared == now.declared, format!("{}", was.declared), format!("{}", now.declared));
                    note("used", was.used == now.used, format!("{:?}", was.used), format!("{:?}", now.used));
                    note("workgroup", was.workgroup == now.workgroup, format!("{:?}", was.workgroup), format!("{:?}", now.workgroup));
                    note("backend record", was.backend == now.backend, String::from_utf8_lossy(&was.backend).into_owned(), String::from_utf8_lossy(&now.backend).into_owned());
                    out
                }
                _ => String::from(" (a payload that does not decode)"),
            };
            panic!(
                "LUMA_KIDX_VERIFY: the structural index holds a stale kernel `{label}` (marker {stem}): generating it again gives another kernel than the marker names. A source that generates kernels is missing from the revision (`build.rs` of luma or luma-core), the key of the kernel leaves out something its source depends on, or the generator is not deterministic.{differs}"
            );
        }
        Ok(())
    }

    /// The kernels this process built that the structural index does not know yet (see `Inner::drop`): the file name of each marker, its content
    /// and the backend's record of the kernel (see [`luma_core::Backend::index_store`]). The per-invocation work this process counted is
    /// written to the kernel cache here too (see [`JitState::k3_store`]).
    pub(crate) fn index_take(&self, backend: &dyn luma_core::Backend) -> Vec<(String, Vec<u8>, Vec<u8>)> {
        self.k3_store(backend.disk_cache());
        let pending = std::mem::take(&mut *lock(&self.kidx_pending));
        pending
            .into_iter()
            .filter_map(|(stem, core)| {
                let record = backend.index_record(&core.raw)?;
                Some((stem, luma_core::hal::kidx::IndexedKernel::encode(&core, &record), record))
            })
            .collect()
    }
}
