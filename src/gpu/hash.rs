use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// A fast, non-cryptographic hasher (the multiply-rotate scheme of rustc's `FxHasher`) for the
/// context's caches, whose keys are small integers, buffer handles and kernel sources. The
/// default `SipHash` costs several times as much per lookup, which adds up on the launch path.
#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher(u64);

const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            // The same word as the byte-by-byte fold below makes of eight bytes.
            self.add(u64::from_le_bytes(*chunk));
        }
        if !rest.is_empty() {
            let word = rest
                .iter()
                .rev()
                .fold(0u64, |word, &byte| (word << 8) | u64::from(byte));
            self.add(word);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    /// The multiplication leaves the best-mixed bits at the top; hash tables index with the low
    /// ones, and handles are aligned, so rotate them down.
    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

pub(crate) type FxBuild = BuildHasherDefault<FxHasher>;

pub(crate) type FxMap<K, V> = HashMap<K, V, FxBuild>;
pub(crate) type FxSet<K> = HashSet<K, FxBuild>;

/// The id of a value by its content: a hash that depends on nothing else the process holds. The registries of handles that kernel keys
/// name (gates, epilogues, functions, contraction forms) hand these out, so that the same content has the same handle in every process: the
/// name of a marker of the structural index (`jit::kidx`) is a hash of keys that hold handles, and a handle that stood for another content
/// in an earlier process would name its kernel.
pub(crate) fn content_id<T: std::hash::Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// The number of the call site `location`: a hash of the file, line and column the call is at. It names the site by where it is in the
/// source, not by where the linker put its `Location`: a table that takes its slots from it (`Sites`, `ConcatSites`) puts the same sites in
/// the same slots in every build and every process, so which sites share a slot (and what a shared slot does to their decisions) moves with
/// the source only. The address of the static did not: any change to the binary, or a run with address randomisation, moved it, and a
/// workload whose sites collided in one build ran differently from one whose sites did not.
#[inline]
pub(crate) fn site_id(location: &'static std::panic::Location<'static>) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(location.file().as_bytes());
    hasher.write_u32(location.line());
    hasher.write_u32(location.column());
    hasher.finish()
}
