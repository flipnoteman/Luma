//! Which sources of `luma-cuda` the revisions cover (see `build.rs`): the code generators (`CODE_REVISION`: the NVVM IR emitter, the NVVM
//! options, the PTX post-processing and the JIT options) and the tensor-core product generators (`GEMM_REVISION`). A module is a file and,
//! if it was split, its directory (`src/backend.rs`, `src/backend/`), so a split leaves each part where the module was.
//! `src/scope_tests.rs` checks that no source outside them holds code that emits kernels.

pub const CODE: &[&str] = &["src/codegen", "src/nvvm", "src/ptxjit", "src/ptx", "src/jit", "src/backend"];

pub const GEMM: &[&str] = &["src/tensor", "src/tensor16", "src/sgemm", "src/gemm_copy"];

/// What marks a source that emits kernels: NVVM IR or PTX text.
#[cfg(test)]
pub const MARKERS: &[&str] = &["nvvm.annotations", "define void", ".visible .entry", "target triple", "target datalayout"];

/// Whether the path `path` (from the crate root, `/`-separated) is `module`'s file or in its directory.
pub fn is_in(module: &str, path: &str) -> bool {
    path.strip_prefix(module).is_some_and(|rest| rest == ".rs" || rest.starts_with('/'))
}

/// Whether one of `modules` holds the source `path`.
pub fn in_modules(modules: &[&str], path: &str) -> bool {
    modules.iter().any(|module| is_in(module, path))
}

/// Whether a revision covers the source `path`.
#[cfg(test)]
pub fn in_scope(path: &str) -> bool {
    in_modules(CODE, path) || in_modules(GEMM, path) || path == "src/scope_tests.rs"
}
