//! Which sources of `luma` a revision covers (`LUMA_SRC_REVISION`, see `build.rs`): every source of `src` but the tests and fuzzers, and the
//! host-only modules. A module is a file and, if it was split, its directory (`src/file.rs`, `src/file/`), so a split leaves each part where
//! the module was. `src/scope_tests.rs` checks that no source outside the scope holds code that generates kernels.

/// Modules that decide nothing about the source of a kernel: diagnostics, the file and paging layers, the plan cache's bookkeeping,
/// error and counter names. A generator never reads them.
pub const HOST_ONLY: &[&str] = &[
    "src/counters",
    "src/error",
    "src/explain",
    "src/file",
    "src/gpu/pager",
    "src/gpu/pool",
    "src/host",
    "src/jit/plancache",
    "src/jit/structured/telemetry",
    "src/profile",
    "src/trace",
];

/// What marks a source that generates kernels: WGSL text, or the Kernel IR a builder makes.
#[cfg(test)]
pub const MARKERS: &[&str] = &["@compute", "@workgroup_size", "KernelModule {", "entry_body", "build_module(", "build_core("];

/// Whether the path `path` (from the crate root, `/`-separated) is `module`'s file or in its directory.
pub fn is_in(module: &str, path: &str) -> bool {
    path.strip_prefix(module).is_some_and(|rest| rest == ".rs" || rest.starts_with('/'))
}

/// Whether `path` is a source that only tests or fuzzers read.
pub fn is_test_source(path: &str) -> bool {
    let (dirs, name) = path.rsplit_once('/').unwrap_or(("", path));
    let stem = name.trim_end_matches(".rs");
    dirs.split('/').any(|dir| dir == "fuzz" || dir == "tests")
        || stem == "tests"
        || stem.ends_with("_tests")
        || stem.starts_with("tests_")
        // Declared `#[cfg(test)]` in `jit/rules/mod.rs`.
        || is_in("src/jit/rules/table", path)
        || is_in("src/jit/rules/harness", path)
}

/// Whether a revision covers the source `path`.
pub fn in_scope(path: &str) -> bool {
    !is_test_source(path) && !HOST_ONLY.iter().any(|module| is_in(module, path))
}
