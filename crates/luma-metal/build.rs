//! Hashes the sources that emit and compile kernels into `CODE_REVISION` and the matrix-product generators into `GEMM_REVISION`, as
//! normalised text (see `build/srcrev.rs`). They name the disk cache of kernels, so a build whose emitter differs never reads another's.

use std::path::{Path, PathBuf};

#[path = "build/scope.rs"]
mod scope;
#[path = "build/srcrev.rs"]
mod srcrev;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/srcrev.rs");
    println!("cargo:rerun-if-changed=build/scope.rs");
    let mut all: Vec<PathBuf> = Vec::new();
    srcrev::walk(Path::new("src"), &mut all);
    let mut out = String::new();
    for (name, modules) in [("CODE_REVISION", scope::CODE), ("GEMM_REVISION", scope::GEMM)] {
        let files: Vec<PathBuf> = all.iter().filter(|file| scope::in_modules(modules, &file.to_string_lossy().replace('\\', "/"))).cloned().collect();
        for file in &files {
            println!("cargo:rerun-if-changed={}", file.display());
        }
        out += &format!("const {name}: u64 = {};\n", srcrev::revision(&files));
    }
    let dir = std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR");
    std::fs::write(PathBuf::from(dir).join("revisions.rs"), out).expect("OUT_DIR is writable");
}
