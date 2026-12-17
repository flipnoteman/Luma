//! The structural kernel index (`JitState::acquire`): where a kernel stands, and that a stale marker falls back to generating the kernel.

use std::sync::Arc;

use super::program::{FusedKey, Instr, Ref, Tail, shape_of};
use super::{Acquire, ElemTy, JitState, Op, OpKind};
use crate::builtin::{Builtin, UnOp};
use crate::matmul::MatmulTile;
use crate::kernel::KernelKey;
use crate::context::{Context, ContextOptions};
use crate::counters::Counter;
use crate::jit::cost::CostModel;
use luma_core::DiskCache;
use luma_core::hal::kidx::{IndexedKernel, KERNEL_INDEX_MAGIC};

#[path = "handles_tests.rs"]
mod handles_tests;

fn ctx() -> Context {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

/// The program `-x` over one `f32` input; `salt` (a sub-program that nothing reads) tells programs apart.
pub(super) fn negate(salt: usize) -> FusedKey {
    let instrs = vec![Instr { op: Op::new(OpKind::Unary(UnOp::Neg), ElemTy::F32), args: [Ref::Input(0), Ref::Unused, Ref::Unused] }];
    let subs = vec![vec![Instr { op: Op::new(OpKind::Unary(UnOp::Neg), ElemTy::F32), args: [Ref::Input(0), Ref::Unused, Ref::Unused] }]; salt];
    FusedKey {
        shape: shape_of(&instrs, &subs),
        instrs: Arc::new(instrs),
        input_tys: vec![ElemTy::F32],
        scalar_tys: Vec::new(),
        outputs: vec![0],
        subs: Arc::new(subs),
        tail: Tail::Store,
        in_place: Vec::new(),
        runs: false,
        spans: Vec::new(),
        tile: None,
        staging: None,
        guard: None,
        params: None,
        coarsen: 1,
        vec: 1,
    }
}

const KEYED_SOURCE: &str = "@group(1) @binding(0) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) g: vec3<u32>) { y[g.x] = 2.0; }";
const CACHED_SOURCE: &str = "@group(1) @binding(0) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) { y[g.x] = 3.0; }";
const USER_SOURCE: &str = "@group(1) @binding(0) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { y[g.x] = 4.0; }";

const SCAN_SOURCE: &str = "@group(1) @binding(0) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) g: vec3<u32>) { y[g.x] = 1.0; }";

/// Waits for the marker `stem`: written when the binary it names is kept, by a worker thread.
fn wait_for_marker(index: &DiskCache, stem: &str) {
    let started = std::time::Instant::now();
    while !index.has_blob(stem) {
        assert!(started.elapsed() < std::time::Duration::from_secs(60), "the marker of a kernel that was built is never written");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// The cache files a backend's record of a kernel names: its binary, and the module a CUDA binary is linked from.
fn binary_of(record: &[u8]) -> (String, String) {
    // Metal's record holds the stem of the MSL (`msl-` and 16 hex digits) as its last text.
    if let Some(at) = record.windows(4).rposition(|window| window == b"msl-") {
        let stem = String::from_utf8_lossy(&record[at..(at + 20).min(record.len())]).into_owned();
        return (stem.clone(), stem);
    }
    // The CUDA record: the revision of the code generator (8 bytes), the length of the binary's stem and the stem.
    let len = u32::from_le_bytes(record[8..12].try_into().unwrap()) as usize;
    let binary = std::str::from_utf8(&record[12..12 + len]).unwrap().to_owned();
    let module = format!("cumod-{}", binary.trim_start_matches("cubin-"));
    (binary, module)
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("luma-kidx-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn a_kernel_stands_in_memory_on_disk_or_nowhere() {
    let ctx = ctx();
    let jit = ctx.jit();
    let mut key = negate(0);
    let mut scalars = Vec::new();
    // No index on a backend that keeps no binaries by name; an index with no marker is no better.
    assert_eq!(jit.acquire(&ctx, &key), if ctx.hal().kernel_index().is_some_and(|disk| disk.dir().is_some() && disk.has_blob(&jit.index_stem(&ctx, &("fused", &key)).unwrap().1)) { Acquire::OnDisk } else { Acquire::Unknown });
    let dir = scratch("acquire");
    let disk = DiskCache::open(Some(dir.clone()), "test".into());
    assert_eq!(JitState::acquire_marked(Some((&disk, "kidx-1"))), Acquire::Unknown);
    assert_eq!(JitState::acquire_marked(None), Acquire::Unknown);
    assert!(disk.store_blob("kidx-1", KERNEL_INDEX_MAGIC, b"payload"));
    assert_eq!(JitState::acquire_marked(Some((&disk, "kidx-1"))), Acquire::OnDisk);
    assert_eq!(JitState::acquire_marked(Some((&disk, "kidx-2"))), Acquire::Unknown, "a marker is per key");
    let _ = std::fs::remove_dir_all(&dir);
    // Built here: in memory, whatever is on disk (the key after `kernel` is the parameterized one the kernel is cached by).
    jit.kernel(&ctx, &mut key, &mut scalars).unwrap();
    assert_eq!(jit.acquire(&ctx, &key), Acquire::InMemory);
    assert_eq!(jit.acquire(&ctx, &negate(1)), if jit.index_stem(&ctx, &("fused", &negate(1))).is_some_and(|(disk, stem)| disk.has_blob(&stem)) { Acquire::OnDisk } else { Acquire::Unknown }, "another program is not built");
}

#[test]
fn the_stem_of_a_marker_is_a_function_of_the_key_alone() {
    let ctx = ctx();
    let Some((_, first)) = ctx.jit().index_stem(&ctx, &("fused", &negate(0))) else {
        println!("SKIPPED: the backend keeps no kernel binaries by name");
        return;
    };
    assert_eq!(ctx.jit().index_stem(&ctx, &("fused", &negate(0))).unwrap().1, first);
    assert_ne!(ctx.jit().index_stem(&ctx, &("fused", &negate(1))).unwrap().1, first);
    let mut tiled = negate(0);
    tiled.coarsen = 2;
    assert_ne!(ctx.jit().index_stem(&ctx, &("fused", &tiled)).unwrap().1, first, "every field of the key is part of it");
}

/// The kernel cache is the process's (see `testkit::run_with_own_cache`): the body runs in a child with a cache of its own.
#[test]
fn a_second_process_loads_a_kernel_it_does_not_generate_and_a_stale_marker_falls_back_to_generating_it() {
    if ctx().hal().kernel_index().is_none() {
        println!("SKIPPED: the backend keeps no kernel binaries by name");
        return;
    }
    crate::testkit::run_with_own_cache("jit::kidx_tests::a_second_process_child");
}

/// The body of `a_second_process_loads_a_kernel_it_does_not_generate_and_a_stale_marker_falls_back_to_generating_it`.
#[test]
#[ignore = "run by a_second_process_loads_a_kernel_it_does_not_generate in a child process with a cache of its own"]
fn a_second_process_child() {
    let Some(dir) = crate::testkit::own_cache() else {
        println!("SKIPPED: only the test that starts this one gives it a cache of its own");
        return;
    };
    let open = || {
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
        ctx.set_cost_model(CostModel::TEST);
        ctx.set_counting(true);
        // The counts below are of a process that loads, without the build `LUMA_KIDX_VERIFY` would make of each kernel.
        ctx.jit().set_kidx_verify(false);
        ctx
    };
    let run = |ctx: &Context| {
        let (mut key, mut scalars) = (negate(0), Vec::new());
        let before = ctx.counts();
        let core = ctx.jit().kernel(ctx, &mut key, &mut scalars).unwrap();
        // A kernel that is still compiling when the context closes gets no marker.
        core.raw.resolve_any().unwrap();
        // And a library kernel, keyed by a string (its source is not generated when it is loaded).
        let scan = ctx.jit().scan_kernel(ctx, "kidx-test-scan".into(), "KidxScan", || SCAN_SOURCE.to_owned()).unwrap();
        scan.raw.resolve_any().unwrap();
        // The other ways a kernel is acquired: a built-in of the context (Kernel IR and WGSL), a keyed and a cached library kernel, a
        // kernel of the caller's. None of them is lowered by a process that finds its marker.
        ctx.builtin(Builtin::Fill, "u32").unwrap().raw.resolve_any().unwrap();
        ctx.builtin(Builtin::Conv1dTiled(1, 2), "f32").unwrap().raw.resolve_any().unwrap();
        ctx.keyed_kernel("kidx-test-keyed", "KidxKeyed", || KEYED_SOURCE.to_owned()).unwrap().core().raw.resolve_any().unwrap();
        ctx.cached_kernel("kidx-test-cached", 3, "main", || CACHED_SOURCE.to_owned()).unwrap().core().raw.resolve_any().unwrap();
        ctx.kernel(USER_SOURCE).build().unwrap().core().raw.resolve_any().unwrap();
        let after = ctx.counts();
        let delta = |counter| after.get(counter) - before.get(counter);
        (core, key, delta(Counter::CodegenRun), delta(Counter::KernelDiskLoaded), delta(Counter::KernelLowered))
    };
    // The kernels `run` acquires besides the fused one and the scan kernel.
    const LIBRARY: u64 = 5;
    // A matrix product the backend makes from its spec (CUDA, compute capability 8 and up): the marker holds what the host learned, and the
    // product is made from the spec again with no shader parsed. How many kernels the product lowered, `None` where the backend has none.
    // On the exact `f32` units where the backend has no TF32 ones (Metal).
    let exact = ctx().hal().gemm_tiles(luma_core::GemmUnit::Tf32).is_empty();
    let product = Builtin::Matmul { tile: MatmulTile::Gemm { rows: 64, cols: 64, lhs_t: false, rhs_t: false, exact }, aligned: true, split: false };
    let run_product = |ctx: &Context| {
        let before = ctx.counts();
        ctx.builtin(product, "f32").ok()?.raw.resolve_any().ok()?;
        Some(ctx.counts().get(Counter::KernelLowered) - before.get(Counter::KernelLowered))
    };

    let first = open();
    // The backend keeps its kernels in a directory of its own below the cache's.
    assert!(first.hal().kernel_index().and_then(|disk| disk.dir()).is_some_and(|kernels| kernels.starts_with(&dir)), "the test's cache is on");
    let (core, key, generated, loaded, lowered) = run(&first);
    assert_eq!((generated, loaded), (1, 0), "the first process generates the kernel (the library kernel is built from its key: no codegen run counted)");
    assert_eq!(lowered, 2 + LIBRARY, "and lowers every kernel it acquires");
    let has_product = run_product(&first);
    assert!(matches!(has_product, None | Some(1)), "the first process lowers the product: {has_product:?}");
    let product_marker = first.jit().index_stem(&first, &("builtin", product, "f32")).unwrap().1;
    let (index, stem) = first.jit().index_stem(&first, &("fused", &key)).unwrap();
    // The names of the markers of every kernel `run` acquires: the fused one first, then the scan kernel and the library kernels.
    let stems_of = |ctx: &Context, key: &FusedKey| {
        let jit = ctx.jit();
        vec![
            jit.index_stem(ctx, &("fused", key)).unwrap().1,
            jit.index_stem(ctx, &("scan", &String::from("kidx-test-scan"))).unwrap().1,
            jit.index_stem(ctx, &("builtin", Builtin::Fill, "u32")).unwrap().1,
            jit.index_stem(ctx, &("builtin", Builtin::Conv1dTiled(1, 2), "f32")).unwrap().1,
            jit.index_stem(ctx, &("keyed", "kidx-test-keyed", false)).unwrap().1,
            jit.index_stem(ctx, &("module", "kidx-test-cached", 3usize, "main")).unwrap().1,
            jit.index_stem(ctx, &("kernel", &KernelKey::new(USER_SOURCE.to_owned(), "main", None))).unwrap().1,
        ]
    };
    let markers = stems_of(&first, &key);
    // A marker is written once the binary it names is kept (a worker stores it when the builds are quiet, or at exit).
    assert!(!index.has_blob(&stem), "nothing is written before the context closes");
    drop(first);
    let wait_for_all = || {
        for marker in &markers {
            wait_for_marker(&index, marker);
        }
    };
    wait_for_all();
    // The marker of a product names no binary, so it is written when the context closes.
    assert_eq!(index.has_blob(&product_marker), has_product.is_some(), "a product made from its spec is marked");

    let second = open();
    assert_eq!(second.jit().acquire(&second, &key), Acquire::OnDisk);
    let (_, _, generated, loaded, lowered) = run(&second);
    assert_eq!((generated, loaded, lowered), (0, 2 + LIBRARY, 0), "the second process generates and lowers nothing and loads every kernel from disk");
    let (loaded_before, compiled_before) = (second.counts().get(Counter::KernelDiskLoaded), second.counts().get(Counter::KernelCompiled));
    assert_eq!(run_product(&second), has_product.map(|_| 0), "and makes the product from its spec without parsing its shader");
    let product_loaded = second.counts().get(Counter::KernelDiskLoaded) - loaded_before;
    let product_compiled = second.counts().get(Counter::KernelCompiled) - compiled_before;
    if ctx().info().backend == luma_core::BackendKind::Metal {
        // Metal keeps the pipeline of a product in its binary archive as soon as it is made.
        assert_eq!((product_loaded, product_compiled), (u64::from(has_product.is_some()), 0), "from the binary the cache keeps");
    } else if has_product.is_some() {
        // CUDA's cubin of a product is made by its background worker once the builds have been quiet (and at process exit), not when the
        // first context closes: a second context of the same process loads that binary if the worker has made it, else compiles the PTX again.
        assert_eq!(product_loaded + product_compiled, 1, "from the binary the cache keeps if it has one, else from its PTX");
    } else {
        assert_eq!((product_loaded, product_compiled), (0, 0), "a backend without a product acquires nothing");
    }
    drop(second);
    assert!(index.has_blob(&stem), "a kernel that was loaded keeps its marker");

    // A marker that says nothing usable is deleted, and the kernel is generated again (and marked again).
    assert!(index.store_blob(&stem, KERNEL_INDEX_MAGIC, b"not a marker"));
    if has_product.is_some() {
        assert!(index.store_blob(&product_marker, KERNEL_INDEX_MAGIC, b"not a marker"));
    }
    let third = open();
    assert_eq!(run_product(&third), has_product, "a damaged marker of a product: its shader is parsed again");
    let (_, _, generated, loaded, lowered) = run(&third);
    assert_eq!((generated, loaded, lowered), (1, 2 + LIBRARY, 1), "a damaged marker is not trusted: the kernel is generated (its cubin is still loaded), the other kernels load by their markers");
    assert!(!index.has_blob(&stem), "and is deleted");
    drop(third);
    wait_for_marker(&index, &stem);

    // A marker whose record of the binary is not the backend's: the same.
    assert!(index.store_blob(&stem, KERNEL_INDEX_MAGIC, &IndexedKernel::encode(&core, b"a record no backend wrote")));
    let fourth = open();
    let (_, _, generated, loaded, lowered) = run(&fourth);
    assert_eq!((generated, loaded, lowered), (1, 2 + LIBRARY, 1), "a record the backend cannot load is stale");
    drop(fourth);

    // A library kernel whose marker is good but whose binary is gone (the cache was pruned): only that kernel is lowered again, from its key.
    for (what, marker) in [("keyed", &markers[4]), ("built-in", &markers[3]), ("user", &markers[6])] {
        let record = IndexedKernel::decode(&index.load_blob(marker, KERNEL_INDEX_MAGIC).expect("the marker is there")).expect("a marker").backend;
        let (binary, companion) = binary_of(&record);
        assert!(index.has_blob(&binary) || index.has_blob(&companion), "the {what} kernel's binary is kept");
        index.remove_blob(&binary);
        index.remove_blob(&companion);
        let ctx = open();
        let (_, _, _, loaded, lowered) = run(&ctx);
        // Metal's pipeline is in its binary archive when only the MSL it is made from is gone: it is loaded again, not compiled.
        let relinked = if ctx.info().backend == luma_core::BackendKind::Metal { 2 + LIBRARY } else { 1 + LIBRARY };
        assert_eq!((loaded, lowered), (relinked, 1), "the {what} kernel whose binary is gone is lowered again, the others load");
        drop(ctx);
        wait_for_all();
    }
    let fifth = open();
    let (_, _, generated, loaded, lowered) = run(&fifth);
    assert_eq!((generated, loaded, lowered), (0, 2 + LIBRARY, 0), "the rewritten markers work");
    assert_eq!(run_product(&fifth), has_product.map(|_| 0), "the product's too");
    drop(fifth);

    // A setting of the environment (the generators of library kernels read some: panel widths, tile sizes) is part of the markers' names: a
    // process that runs with another setting generates and lowers everything again, and one that runs with the first finds its markers.
    // SAFETY: as above.
    unsafe { std::env::set_var("LUMA_KIDX_TEST_SETTING", "1") };
    let sixth = open();
    assert!(stems_of(&sixth, &key).iter().zip(&markers).all(|(setting, plain)| setting != plain), "every marker is named with the setting");
    let (_, _, generated, loaded, lowered) = run(&sixth);
    assert_eq!((generated, lowered), (1, 2 + LIBRARY), "another setting: nothing is loaded by a marker");
    assert_eq!(loaded, 2 + LIBRARY, "(the binaries are the same, and are loaded)");
    assert_eq!(run_product(&sixth), has_product, "the product's marker is named with the setting too");
    let setting_markers = stems_of(&sixth, &key);
    drop(sixth);
    for marker in &setting_markers {
        wait_for_marker(&index, marker);
    }
    let seventh = open();
    assert_eq!(run(&seventh).4, 0, "the same setting finds its markers");
    assert_eq!(run_product(&seventh), has_product.map(|_| 0));
    drop(seventh);
    // SAFETY: as above.
    unsafe { std::env::remove_var("LUMA_KIDX_TEST_SETTING") };
    let eighth = open();
    assert_eq!(run(&eighth).4, 0, "and the first setting still does");
    drop(eighth);

    // `LUMA_KIDX_VERIFY`: every kernel a good marker gives is the one generating it again makes.
    let verified = open();
    verified.jit().set_kidx_verify(true);
    run(&verified);
    run_product(&verified);
    drop(verified);
    // A marker that names the binary of another kernel loads (the binary is there), and the build of the kernel shows that it is not the
    // kernel: what a source of the generators that the revision leaves out would make of a marker.
    let other = index.load_blob(&markers[1], KERNEL_INDEX_MAGIC).expect("the scan kernel's marker is there");
    assert!(index.store_blob(&stem, KERNEL_INDEX_MAGIC, &other));
    let stale = open();
    stale.jit().set_kidx_verify(true);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&stale)));
    let payload = caught.expect_err("a stale marker is found out");
    let message = payload.downcast_ref::<String>().cloned().or_else(|| payload.downcast_ref::<&str>().map(|text| (*text).to_owned())).unwrap_or_default();
    assert!(message.contains("LUMA_KIDX_VERIFY") && message.contains(&stem), "the failure names the marker: {message}");
}

/// Counts what a first process finds in the kernel cache, which another test of the process that builds the same program fills (see
/// `testkit::run_with_own_cache`): the body runs in a child with a cache of its own.
#[test]
fn the_per_invocation_work_of_a_kernel_is_known_when_it_is_built_and_to_the_next_process() {
    crate::testkit::run_with_own_cache("jit::kidx_tests::the_per_invocation_work_child");
}

#[test]
#[ignore = "run by the_per_invocation_work_of_a_kernel_is_known_when_it_is_built_and_to_the_next_process in a child process with a cache of its own"]
fn the_per_invocation_work_child() {
    if crate::testkit::own_cache().is_none() {
        println!("SKIPPED: only the test that starts this one gives it a cache of its own");
        return;
    }
    let open = || Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    let first = open();
    let key = negate(0);
    let Some(stem) = first.jit().counted_stem(&first, &key) else {
        println!("SKIPPED: the disk cache is off");
        return;
    };
    first.hal().disk_cache().remove_blob(&stem);
    // Nothing is known of a program no kernel was built for, and nothing is generated to tell.
    assert_eq!(first.jit().invocation_ops(&first, &key), None);
    let before = first.counts().get(Counter::CodegenRun);
    assert_eq!(first.jit().invocation_ops(&first, &key), None);
    assert_eq!(first.counts().get(Counter::CodegenRun), before, "asking generates nothing");
    let (mut built, mut scalars) = (key.clone(), Vec::new());
    first.jit().kernel(&first, &mut built, &mut scalars).unwrap();
    let counted = first.jit().invocation_ops(&first, &key).expect("the kernel the program was built as is counted");
    assert!(counted.narrow > 0.0 && counted.wide == 0.0, "the element index is per-invocation work, an f32 program has no f64 work: {counted:?}");
    assert!(first.jit().program_work(&first, &key, 1, 1 << 20).is_none(), "the call that acquired the kernel is the incumbent's alone");
    first.flush().unwrap();
    let element = first.jit().program_work(&first, &key, 1, 1 << 20).expect("the work of an element is recorded with the count").element;
    assert!(element.ops > 0.0 && element.bytes > 0.0, "{element:?}");
    drop(first);
    // A later process reads it before it has acquired the kernel.
    let second = open();
    assert_eq!(second.jit().invocation_ops(&second, &key), Some(counted));
    let (mut loaded, mut scalars) = (key.clone(), Vec::new());
    second.jit().kernel(&second, &mut loaded, &mut scalars).unwrap();
    second.flush().unwrap();
    assert_eq!(second.jit().program_work(&second, &key, 1, 1 << 20).map(|work| work.element), Some(element), "the next process reads the work of an element, it does not lower");
    second.hal().disk_cache().remove_blob(&stem);
}
