//! Hashes the sources that emit and compile kernels into `CODE_REVISION` (the NVVM IR emitter, the NVVM options, the PTX post-processing
//! and the JIT options) and `GEMM_REVISION` (the tensor-core product generators), as normalised text (see `build/srcrev.rs`): comments,
//! whitespace, lint attributes and `#[cfg(test)]` items are not part of them. They name the disk cache of kernels, so a build whose emitter
//! differs never reads another's binaries or structural index.

use std::path::PathBuf;

#[path = "build/srcrev.rs"]
mod srcrev;

const CODE: &[&str] = &[
    "src/codegen/mod.rs",
    "src/codegen/ops.rs",
    "src/codegen/fb.rs",
    "src/codegen/conv.rs",
    "src/nvvm.rs",
    "src/ptxjit.rs",
    "src/ptx.rs",
    "src/jit.rs",
    "src/backend.rs",
];

const GEMM: &[&str] = &["src/tensor.rs", "src/tensor16.rs", "src/sgemm.rs", "src/gemm_copy.rs"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/srcrev.rs");
    let mut out = String::new();
    for (name, files) in [("CODE_REVISION", CODE), ("GEMM_REVISION", GEMM)] {
        let files: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();
        for file in &files {
            println!("cargo:rerun-if-changed={}", file.display());
        }
        out += &format!("const {name}: u64 = {};\n", srcrev::revision(&files));
    }
    let dir = std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR");
    std::fs::write(PathBuf::from(dir).join("revisions.rs"), out).expect("OUT_DIR is writable");
}
