//! What tests of a binary that runs them as threads of one process share, and how a test gets what it needs of its own.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// A context opened with `synchronous_builds` runs the compile pool's jobs on the calling thread as long as it lives, which a test that
/// holds a pool job back (a kernel that compiles until the test lets it) cannot have: the contexts of the first kind and the tests of the
/// second never run at once.
// global: the compile pool is the process's, and so is its inline mode, so the tests that depend on either exclude one another.
pub(crate) static POOL_TIMING: Mutex<()> = Mutex::new(());

/// Takes [`POOL_TIMING`].
pub(crate) fn pool_timing() -> MutexGuard<'static, ()> {
    POOL_TIMING.lock().unwrap_or_else(PoisonError::into_inner)
}

std::thread_local! {
    // global: held by the thread of a test with a persona context until the thread ends (after its contexts), whatever the number it opens.
    static PERSONA_TIMING: std::cell::RefCell<Option<MutexGuard<'static, ()>>> = const { std::cell::RefCell::new(None) };
}

/// For a test that opens contexts with `synchronous_builds`: [`POOL_TIMING`] is taken until the calling thread ends.
pub(crate) fn hold_pool_timing() {
    PERSONA_TIMING.with(|held| {
        let mut held = held.borrow_mut();
        if held.is_none() {
            *held = Some(pool_timing());
        }
    });
}

/// Runs the ignored test `test` (a path `--exact` takes) in a process of its own whose kernel cache is an empty directory of its own.
/// The cache of a process is the directory its backend found when it opened (a CUDA backend is opened once per process, and the tests of
/// a binary run as threads), so a test that needs no kernel on disk, or counts what a first process does, is a child's body: see
/// [`own_cache`].
pub(crate) fn run_with_own_cache(test: &str) {
    let dir = std::env::temp_dir().join(format!("luma-own-cache-{}-{}", std::process::id(), test.rsplit("::").next().unwrap_or(test)));
    let _ = std::fs::remove_dir_all(&dir);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("LUMA_OWN_CACHE", "1")
        .env("LUMA_CACHE_DIR", &dir)
        .env_remove("LUMA_CACHE")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

/// The empty cache directory [`run_with_own_cache`] gave this process, `None` when the test was started by hand.
pub(crate) fn own_cache() -> Option<std::path::PathBuf> {
    std::env::var_os("LUMA_OWN_CACHE")?;
    let dir = std::path::PathBuf::from(std::env::var_os("LUMA_CACHE_DIR").expect("the parent names the cache"));
    assert!(!dir.exists(), "the cache starts empty");
    Some(dir)
}

/// For a test that compares the bits of two runs of one program on one context (a plan replayed against the plan cache off): no
/// row-resident kernels. A site runs its chain as launches for its first calls and as the kernel after them (see `jit::rownorm`), and the
/// kernel sums a row in another order, so two runs that are two calls of the same site would differ in the last bits for that and not for
/// what the test checks. The kernels have tests of their own (`jit::rownorm`).
pub(crate) fn without_row_kernels(tuning: &mut crate::tuning::Tuning) {
    tuning.rownorm = crate::tuning::RowNormMode::Off;
}

/// What a thread does before it opens a GPU context, for a test that opens only the contexts of the environment: a CPU context's open
/// leaves the schedules the thread has open (see `Context::open`), so the thread lets go of them itself.
pub(crate) fn release_before_open() {
    if crate::context::ContextOptions::from_env().opens_cpu() {
        crate::context::release_finished();
    }
}
