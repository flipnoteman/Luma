//! Hashes the sources that determine the kernels this crate generates (the Kernel IR, its builder, WGSL front end and optimiser, and the
//! backend interface) into `LUMA_CORE_SRC_REVISION`: part of the key of the structural kernel index (`hal::kidx`), whose markers name a
//! kernel by the program it was generated from, so a build whose generators differ never reads another's marker.
//!
//! Normalised text only (see `src/srcrev.rs`), and not the modules of `hal` that read or copy memory, keep caches, calibrate or stand in for
//! a device. An edit of those neither changes the revision nor runs this script. `LUMA_KIDX_VERIFY` (on in the unit tests of `luma`)
//! regenerates each kernel an index load returns and fails if it differs, which is what finds a module that was left out wrongly.

use std::path::{Path, PathBuf};

#[path = "build/scope.rs"]
mod scope;
#[path = "src/srcrev.rs"]
mod srcrev;

fn main() {
    let mut files: Vec<PathBuf> = Vec::new();
    srcrev::walk(Path::new("src"), &mut files);
    files.retain(|file| scope::in_scope(&file.to_string_lossy().replace('\\', "/")));
    files.sort();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/srcrev.rs");
    println!("cargo:rerun-if-changed=build/scope.rs");
    for file in &files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    println!("cargo:rustc-env=LUMA_CORE_SRC_REVISION={:016x}", srcrev::revision(&files));
}
