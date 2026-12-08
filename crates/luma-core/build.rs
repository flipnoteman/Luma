//! Hashes the sources that determine the kernels this crate generates (the Kernel IR, its builder, WGSL front end and optimiser, and the
//! backend interface) into `LUMA_CORE_SRC_REVISION`: part of the key of the structural kernel index (`hal::kidx`), whose markers name a
//! kernel by the program it was generated from, so a build whose generators differ never reads another's marker.
//!
//! Normalised text only (see `src/srcrev.rs`), and not the modules of `hal` that read or copy memory, keep caches, calibrate or stand in for
//! a device. An edit of those neither changes the revision nor runs this script. `LUMA_KIDX_VERIFY` (on in the unit tests of `luma`)
//! regenerates each kernel an index load returns and fails if it differs, which is what finds a module that was left out wrongly.

use std::path::{Path, PathBuf};

#[path = "src/srcrev.rs"]
mod srcrev;

/// Modules of `src/hal` that decide nothing about the source of a kernel.
const HOST_ONLY: &[&str] = &[
    "src/hal/cache.rs",
    "src/hal/copy.rs",
    "src/hal/deferred.rs",
    "src/hal/hostbytes.rs",
    "src/hal/null.rs",
    "src/hal/params.rs",
    "src/hal/persona.rs",
    "src/hal/texture.rs",
    "src/hal/topology.rs",
    "src/hal/transfer.rs",
    "src/hal/verify.rs",
    "src/srcrev.rs",
];

fn main() {
    let mut files: Vec<PathBuf> = Vec::new();
    srcrev::walk(Path::new("src"), &mut files);
    files.retain(|file| !HOST_ONLY.contains(&file.to_string_lossy().replace('\\', "/").as_str()));
    files.sort();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/srcrev.rs");
    for file in &files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    println!("cargo:rustc-env=LUMA_CORE_SRC_REVISION={:016x}", srcrev::revision(&files));
}
