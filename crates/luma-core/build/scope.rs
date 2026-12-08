//! Which sources of `luma-core` a revision covers (`LUMA_CORE_SRC_REVISION`, see `build.rs`): every source but the host-only modules of
//! `hal`. A module is a file and, if it was split, its directory (`src/hal/cache.rs`, `src/hal/cache/`), so a split leaves each part where
//! the module was. `src/scope_tests.rs` checks that no source outside the scope holds code that generates kernels.

/// Modules of `src/hal` that decide nothing about the source of a kernel (memory, caches, calibration, stand-in devices), and this
/// crate's own revision tooling.
pub const HOST_ONLY: &[&str] = &[
    "src/hal/cache",
    "src/hal/copy",
    "src/hal/deferred",
    "src/hal/hostbytes",
    "src/hal/null",
    "src/hal/params",
    "src/hal/persona",
    "src/hal/texture",
    "src/hal/topology",
    "src/hal/transfer",
    "src/hal/verify",
    "src/scope_tests",
    "src/srcrev",
];

/// What marks a source that generates kernels: WGSL text, or the Kernel IR a builder makes.
#[cfg(test)]
pub const MARKERS: &[&str] = &["@compute", "@workgroup_size", "KernelModule {", "entry_body:", "KernelBuilder"];

/// Whether the path `path` (from the crate root, `/`-separated) is `module`'s file or in its directory.
pub fn is_in(module: &str, path: &str) -> bool {
    path.strip_prefix(module).is_some_and(|rest| rest == ".rs" || rest.starts_with('/'))
}

/// Whether a revision covers the source `path`.
pub fn in_scope(path: &str) -> bool {
    !HOST_ONLY.iter().any(|module| is_in(module, path))
}
