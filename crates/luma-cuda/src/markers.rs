//! The markers of the structural index that wait for a binary (see `CudaBackend::index_store`), and the builds that own them.
//!
//! A marker names a kernel's binary, so it is written once the cache keeps that binary: the compile of a cubin, here or on
//! `jit::run_later`'s worker, ends after the context that built the kernel may have closed. The marker waits in [`Markers`] for the build
//! of the binary ([`BinaryBuild`]) to keep it; a build that ends without one (it failed, was cut off, or its job was dropped unrun) takes
//! the markers that wait for it along. Nothing is parked for a binary that no build makes, so nothing waits for ever.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use luma_core::DiskCache;

#[derive(Default)]
struct State {
    /// The binaries (by stem) a build has begun for, with the number of builds of each: the [`BinaryBuild`]s alive.
    building: Vec<(String, usize)>,
    /// The markers whose binaries are not kept yet: the stem of the binary, the marker's file name and its content. Only a binary that
    /// is being built has one.
    parked: Vec<(String, String, Vec<u8>)>,
}

/// The builds of binaries in progress of one cache and the markers that wait for them.
#[derive(Default)]
pub(crate) struct Markers {
    state: Mutex<State>,
}

/// A build of the binary of `stem` that is under way. It owns the marker that waits for the binary: [`BinaryBuild::stored`] writes it when
/// the build keeps the binary, and dropping the build without that drops it.
pub(crate) struct BinaryBuild {
    markers: Arc<Markers>,
    stem: String,
}

impl Markers {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Begins the build of the binary `stem`.
    pub(crate) fn begin(self: &Arc<Self>, stem: &str) -> BinaryBuild {
        let mut state = self.lock();
        match state.building.iter_mut().find(|(building, _)| building == stem) {
            Some((_, count)) => *count += 1,
            None => state.building.push((stem.to_owned(), 1)),
        }
        BinaryBuild { markers: Arc::clone(self), stem: stem.to_owned() }
    }

    /// Parks the marker `marker` (with `payload`) for the binary `binary` if a build of it is under way; `Err` gives the payload back otherwise.
    fn park(&self, binary: &str, marker: &str, payload: Vec<u8>) -> Result<(), Vec<u8>> {
        let mut state = self.lock();
        if !state.building.iter().any(|(building, _)| building == binary) {
            return Err(payload);
        }
        state.parked.retain(|(parked, ..)| parked != binary);
        state.parked.push((binary.to_owned(), marker.to_owned(), payload));
        Ok(())
    }

    /// The marker `marker` (with `payload`) of a kernel whose binary is `binary`: written now if `disk` keeps the binary, else parked for the
    /// build that makes it, or dropped if none does (a later process makes the kernel). `has_binary` asks whether the cache keeps it; the
    /// marker is parked first, so that a build that keeps the binary in between finds it.
    pub(crate) fn offer(&self, disk: &DiskCache, binary: &str, marker: &str, payload: Vec<u8>, has_binary: impl FnOnce() -> bool) {
        let parked = self.park(binary, marker, payload);
        if has_binary() {
            match parked {
                Ok(()) => self.release(disk, binary),
                Err(payload) => {
                    disk.store_blob(marker, luma_core::hal::kidx::KERNEL_INDEX_MAGIC, &payload);
                }
            }
        }
    }

    /// Writes the marker parked for the binary `stem`, now that `disk` keeps the binary.
    fn release(&self, disk: &DiskCache, stem: &str) {
        let mut state = self.lock();
        if let Some(at) = state.parked.iter().position(|(binary, ..)| binary == stem) {
            let (_, marker, payload) = state.parked.swap_remove(at);
            drop(state);
            disk.store_blob(&marker, luma_core::hal::kidx::KERNEL_INDEX_MAGIC, &payload);
        }
    }

    /// Whether a marker waits for the binary `stem`.
    #[cfg(test)]
    pub(crate) fn waiting(&self, stem: &str) -> bool {
        self.lock().parked.iter().any(|(binary, ..)| binary == stem)
    }

    /// Whether a build of the binary `stem` is under way.
    #[cfg(test)]
    pub(crate) fn building(&self, stem: &str) -> bool {
        self.lock().building.iter().any(|(binary, _)| binary == stem)
    }
}

impl BinaryBuild {
    /// The build kept its binary in `disk`: writes the marker that waits for it.
    pub(crate) fn stored(self, disk: &DiskCache) {
        self.markers.release(disk, &self.stem);
    }
}

impl Drop for BinaryBuild {
    fn drop(&mut self) {
        let mut state = self.markers.lock();
        let Some(at) = state.building.iter().position(|(building, _)| *building == self.stem) else { return };
        state.building[at].1 -= 1;
        if state.building[at].1 == 0 {
            state.building.swap_remove(at);
            let stem = &self.stem;
            state.parked.retain(|(binary, ..)| binary != stem);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_cache(name: &str) -> (std::path::PathBuf, Arc<DiskCache>) {
        let dir = std::env::temp_dir().join(format!("luma-cuda-markers-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let disk = DiskCache::open(Some(dir.clone()), "test".into());
        (dir, disk)
    }

    #[test]
    fn a_marker_waits_only_for_a_binary_a_build_makes() {
        let (dir, disk) = scratch_cache("owned");
        let markers = Arc::new(Markers::default());
        let magic = luma_core::hal::kidx::KERNEL_INDEX_MAGIC;
        // No build: nothing is parked, the payload comes back.
        assert_eq!(markers.park("cubin-owned-0", "kidx-owned-0", b"p".to_vec()), Err(b"p".to_vec()));
        // A build that keeps its binary writes the marker.
        let build = markers.begin("cubin-owned-1");
        assert_eq!(markers.park("cubin-owned-1", "kidx-owned-1", b"one".to_vec()), Ok(()));
        assert!(markers.waiting("cubin-owned-1") && !disk.has_blob("kidx-owned-1"));
        build.stored(&disk);
        assert!(!markers.waiting("cubin-owned-1") && !markers.building("cubin-owned-1"));
        assert_eq!(disk.load_blob("kidx-owned-1", magic).as_deref(), Some(&b"one"[..]));
        // A build that ends without one (it failed, was cut off, or its job was dropped unrun) takes the marker with it.
        let build = markers.begin("cubin-owned-2");
        assert_eq!(markers.park("cubin-owned-2", "kidx-owned-2", b"two".to_vec()), Ok(()));
        drop(build);
        assert!(!markers.waiting("cubin-owned-2") && !markers.building("cubin-owned-2"));
        assert!(!disk.has_blob("kidx-owned-2"));
        assert_eq!(markers.park("cubin-owned-2", "kidx-owned-2", b"two".to_vec()), Err(b"two".to_vec()), "and later ones are not kept either");
        // Two builds of one binary: the marker stays until the last of them ends.
        let (first, second) = (markers.begin("cubin-owned-3"), markers.begin("cubin-owned-3"));
        assert_eq!(markers.park("cubin-owned-3", "kidx-owned-3", b"three".to_vec()), Ok(()));
        drop(first);
        assert!(markers.waiting("cubin-owned-3"));
        second.stored(&disk);
        assert!(disk.has_blob("kidx-owned-3") && !markers.building("cubin-owned-3"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
