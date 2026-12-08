//! The cases a run on the plan-only null backend (`--persona`) leaves out, each with its reason.
//!
//! The null backend reads zeros. A case whose control flow only decides when a loop ends runs with a fixed outcome (the readback is
//! still made, as on a device), which changes how many steps it takes and nothing about the launches of a step. A case that reads
//! a count from the device and builds the next shape from it would plan something else with a zero in that place, so it is
//! excluded: the run does not execute it, and the counters file lists it with the reason. Wall-clock A/B runs cover them.
//!
//! A case left out also changes what the cases after it start from (plans, follow tapes and kernels it would have left), which is why a real
//! run compared with a persona's applies the same exclusions (`--skip-null-excluded`).
//!
//! A name is the full name of a case or group (`suite/group/case`); it also excludes everything below it. A name ending in `*` is a prefix.

/// `(name, reason)`.
pub const EXCLUDED: &[(&str, &str)] = &[
    ("sparse/bfs/frontier", "the edge count and the next frontier are read back per level and set the shapes of the next level"),
    ("sparse/convert/csr_prune", "filter: the kept count is read back and sizes the result"),
    ("datasci/factorize", "factorize and unique: the distinct count is read back and sizes the result"),
    ("datasci/group/multikey_sum_mean", "factorize: the distinct count is read back and sizes the group table"),
    ("datasci/filter", "filter and nonzero: the kept count is read back and sizes the result"),
    ("datasci/small/filter_10k", "filter: the kept count is read back and sizes the result"),
    ("datasci/pipeline", "the pipelines filter and factorize: output sizes come from the device"),
    ("compute/boundary/filter_small", "filter: the kept count is read back and sizes the result"),
    ("compute/boundary/merge_small", "set_union: the merged length is read back and sizes the result"),
    ("compute/visionops/corners", "harris and susan: the number of corners is read back and sizes the result"),
    ("compute/visionops/descriptors", "orb and sift: the number of keypoints is read back and sizes the descriptors"),
    ("jit/trace/chunked_compiled", "a compiled until-loop that reads the history of its residual maxima back (zeros here): the run takes a different plan than the real one"),
    ("jit/threads/shared4", "four threads share one context: which of them records, follows or allocates first is the scheduler's, and the counters follow it"),
    ("compute/visionops/corners_*", "the corner detectors read their count back and size the result"),
    ("compute/visionops/fast_*", "fast: the number of corners is read back and sizes the result"),
    ("sparse/matrix/add_dense", "a sparse matrix built from device data: its entry count (zero here) picks the strategy"),
    ("sparse/matrix/csr_to_dense", "a sparse matrix built from device data: its entry count (zero here) picks the strategy"),
    ("sparse/matrix/dense_to_csr", "the entry count of the result is read back and sizes it"),
    ("sparse/matrix/mul_dense", "a sparse matrix built from device data: its entry count (zero here) picks the strategy"),
    ("sparse/matrix/scale", "a sparse matrix built from device data: its entry count (zero here) picks the strategy"),
    ("sparse/matrix/powerlaw_*", "a sparse matrix built from device data: its row lengths (zero here) pick the strategy"),
    ("sparse/bfs/dense_sync", "the number of fresh nodes is read back per level and ends the loop at once"),
    ("compute/boundary/spmv_small", "the strategy follows the entry count of a matrix built from device data"),
    ("compute/dense/solve_refined*", "the decision log carries the residual the refinement reached, a value read from the device"),
    ("compute/visionops/fast", "fast: the number of corners is read back and sizes the result"),
];

/// Why `full` (a case or group name) is excluded, if it is.
pub fn excluded(full: &str) -> Option<&'static str> {
    EXCLUDED
        .iter()
        .find(|(name, _)| match name.strip_suffix('*') {
            Some(prefix) => full.starts_with(prefix),
            None => full == *name || full.strip_prefix(name).is_some_and(|rest| rest.starts_with('/')),
        })
        .map(|(_, why)| *why)
}

static APPLIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Applies the exclusions to a run on a real device too (`--skip-null-excluded`), so that its decision log can be compared with a persona's
/// case by case: what a case leaves behind (plans, follow tapes, kernels) is part of what the next one starts from.
pub fn apply_everywhere() {
    APPLIES.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether exclusions are applied on a real device's run.
pub fn applies_everywhere() -> bool {
    APPLIES.load(std::sync::atomic::Ordering::Relaxed)
}
