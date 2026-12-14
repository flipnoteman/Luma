//! Which sources of `luma-metal` the revisions cover (see `build.rs`): the MSL emitter and the runtime that compiles it
//! (`CODE_REVISION`), and the matrix-product generators (`GEMM_REVISION`). A module is a file and, if it was split, its directory.

pub const CODE: &[&str] = &["src/codegen", "src/backend"];

pub const GEMM: &[&str] = &["src/gemm"];

/// Whether the path `path` (from the crate root, `/`-separated) is `module`'s file or in its directory.
pub fn is_in(module: &str, path: &str) -> bool {
    path.strip_prefix(module).is_some_and(|rest| rest == ".rs" || rest.starts_with('/'))
}

/// Whether one of `modules` holds the source `path`.
pub fn in_modules(modules: &[&str], path: &str) -> bool {
    modules.iter().any(|module| is_in(module, path))
}
