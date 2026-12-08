//! Tests of the kernel cache key.

use luma_core::DiskCache;
use luma_core::hal::cache;

use super::compile::{cache_stem, code_revision};

/// A blob cached by one revision of the generated code is not found by another.
#[test]
fn a_blob_of_another_code_revision_is_not_used() {
    let dir = std::env::temp_dir().join(format!("luma-cpu-revision-test-{}", std::process::id()));
    let disk = DiskCache::open(Some(dir.clone()), "test".into());
    let old = cache_stem("kernel", None, false, 1);
    let new = cache_stem("kernel", None, false, 2);
    assert_ne!(old, new);
    assert!(disk.store_blob(&old, cache::CPU_MAGIC, b"machine code"));
    assert_eq!(disk.load_blob(&old, cache::CPU_MAGIC).as_deref(), Some(&b"machine code"[..]));
    assert!(disk.load_blob(&new, cache::CPU_MAGIC).is_none());
    // The same kernel under the same revision is the same file; a different kernel is not.
    assert_eq!(old, cache_stem("kernel", None, false, 1));
    assert_ne!(old, cache_stem("other", None, false, 1));
    // The revision of this build is stable within the process and depends on the sources.
    assert_eq!(code_revision(), code_revision());
    assert_ne!(cache::source_revision(&["a"]), cache::source_revision(&["b"]));
    let _ = std::fs::remove_dir_all(dir);
}
