//! Hashes the sources that determine the kernels this crate generates into `LUMA_SRC_REVISION`: part of the key of the structural kernel
//! index (`hal::kidx`), whose markers name a kernel by the program it was generated from, so a build whose generators differ never reads
//! another's marker.
//!
//! The revision covers every source of the crate but the tests and fuzzers, and the modules that are host-only bookkeeping (`build/scope.rs`);
//! of the files it covers it reads the normalised text (see `build/srcrev.rs`: comments, whitespace, lint attributes and `#[cfg(test)]`
//! items are not part of it). An edit of anything else neither changes the revision nor runs this script. A module that generates or
//! shapes kernels must never be listed as host-only (`src/scope_tests.rs` fails if a source outside the scope holds kernel source): a stale kernel would be loaded from the index. `LUMA_KIDX_VERIFY` (on in the unit
//! tests) regenerates each kernel an index load returns and fails if it differs, which is what finds a module that was left out wrongly.

use std::path::{Path, PathBuf};

#[path = "build/scope.rs"]
mod scope;
#[path = "build/srcrev.rs"]
mod srcrev;

fn main() {
    let mut files: Vec<PathBuf> = Vec::new();
    srcrev::walk(Path::new("src"), &mut files);
    files.retain(|file| scope::in_scope(&file.to_string_lossy().replace('\\', "/")));
    files.sort();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/srcrev.rs");
    println!("cargo:rerun-if-changed=build/scope.rs");
    for file in &files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    println!("cargo:rustc-env=LUMA_SRC_REVISION={:016x}", srcrev::revision(&files));
}
