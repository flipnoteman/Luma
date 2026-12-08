//! Hashes the sources that determine the kernels this crate generates into `LUMA_SRC_REVISION`: part of the key of the structural kernel
//! index (`hal::kidx`), whose markers name a kernel by the program it was generated from, so a build whose generators differ never reads
//! another's marker.
//!
//! The revision covers every source of the crate but the tests and fuzzers, and the modules that are host-only bookkeeping (listed below);
//! of the files it covers it reads the normalised text (see `build/srcrev.rs`: comments, whitespace, lint attributes and `#[cfg(test)]`
//! items are not part of it). An edit of anything else neither changes the revision nor runs this script. A module that generates or
//! shapes kernels must never be listed as host-only: a stale kernel would be loaded from the index. `LUMA_KIDX_VERIFY` (on in the unit
//! tests) regenerates each kernel an index load returns and fails if it differs, which is what finds a module that was left out wrongly.

use std::path::{Path, PathBuf};

#[path = "build/srcrev.rs"]
mod srcrev;

/// Modules that decide nothing about the source of a kernel: diagnostics, the file and paging layers, the plan cache's bookkeeping,
/// error and counter names. They are never read by a generator.
const HOST_ONLY: &[&str] = &[
    "src/counters.rs",
    "src/error.rs",
    "src/explain.rs",
    "src/file.rs",
    "src/gpu/pager.rs",
    "src/gpu/pager/writeback.rs",
    "src/gpu/pool.rs",
    "src/host.rs",
    "src/jit/plancache.rs",
    "src/jit/structured/telemetry.rs",
    "src/profile.rs",
    "src/trace.rs",
];

/// Whether `path` (relative to the crate, `/`-separated) is a source that only tests or fuzzers read.
fn is_test_source(path: &str) -> bool {
    let (dirs, name) = path.rsplit_once('/').unwrap_or(("", path));
    let stem = name.trim_end_matches(".rs");
    dirs.split('/').any(|dir| dir == "fuzz" || dir == "tests")
        || stem == "tests"
        || stem.ends_with("_tests")
        || stem.starts_with("tests_")
        // Declared `#[cfg(test)]` in `jit/rules/mod.rs`.
        || matches!(path, "src/jit/rules/table.rs" | "src/jit/rules/harness.rs")
}

fn main() {
    let mut files: Vec<PathBuf> = Vec::new();
    srcrev::walk(Path::new("src"), &mut files);
    files.retain(|file| {
        let path = file.to_string_lossy().replace('\\', "/");
        !is_test_source(&path) && !HOST_ONLY.contains(&path.as_str())
    });
    files.sort();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/srcrev.rs");
    for file in &files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    println!("cargo:rustc-env=LUMA_SRC_REVISION={:016x}", srcrev::revision(&files));
}
