//! The structural kernel index (`JitState::acquire`): where a kernel stands, and that a stale marker falls back to generating the kernel.

use std::sync::Arc;

use super::program::{FusedKey, Instr, Ref, Tail, shape_of};
use super::{Acquire, ElemTy, JitState, Op, OpKind};
use crate::builtin::UnOp;
use crate::context::{Context, ContextOptions};
use crate::counters::Counter;
use crate::jit::cost::CostModel;
use luma_core::DiskCache;
use luma_core::hal::kidx::{IndexedKernel, KERNEL_INDEX_MAGIC};

fn ctx() -> Context {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

/// The program `-x` over one `f32` input; `salt` (a sub-program that nothing reads) tells programs apart.
fn negate(salt: usize) -> FusedKey {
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

const SCAN_SOURCE: &str = "@group(1) @binding(0) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) g: vec3<u32>) { y[g.x] = 1.0; }";

/// Waits for the marker `stem`: written when the binary it names is kept, by a worker thread.
fn wait_for_marker(index: &DiskCache, stem: &str) {
    let started = std::time::Instant::now();
    while !index.has_blob(stem) {
        assert!(started.elapsed() < std::time::Duration::from_secs(60), "the marker of a kernel that was built is never written");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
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

#[test]
fn a_second_process_loads_a_kernel_it_does_not_generate_and_a_stale_marker_falls_back_to_generating_it() {
    if ctx().hal().kernel_index().is_none() {
        println!("SKIPPED: the backend keeps no kernel binaries by name");
        return;
    }
    let dir = scratch("stale");
    // SAFETY: the contexts of this test are opened one after the other, and no other test of this binary needs a cache of its own.
    unsafe { std::env::set_var("LUMA_CACHE_DIR", &dir) };
    let open = || {
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
        ctx.set_cost_model(CostModel::TEST);
        ctx.set_counting(true);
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
        let after = ctx.counts();
        (core, key, after.get(Counter::CodegenRun) - before.get(Counter::CodegenRun), after.get(Counter::KernelDiskLoaded) - before.get(Counter::KernelDiskLoaded))
    };

    let first = open();
    assert!(first.hal().kernel_index().is_some_and(|disk| disk.dir().is_some()), "the test's cache is on");
    let (core, key, generated, loaded) = run(&first);
    assert_eq!((generated, loaded), (1, 0), "the first process generates the kernel (the library kernel is built from its key: no codegen run counted)");
    let (index, stem) = first.jit().index_stem(&first, &("fused", &key)).unwrap();
    let scan_stem = first.jit().index_stem(&first, &("scan", &String::from("kidx-test-scan"))).unwrap().1;
    // A marker is written once the binary it names is kept (a worker stores it when the builds are quiet, or at exit).
    assert!(!index.has_blob(&stem), "nothing is written before the context closes");
    drop(first);
    wait_for_marker(&index, &stem);
    wait_for_marker(&index, &scan_stem);

    let second = open();
    assert_eq!(second.jit().acquire(&second, &key), Acquire::OnDisk);
    let (_, _, generated, loaded) = run(&second);
    assert_eq!((generated, loaded), (0, 2), "the second process generates nothing and loads both from disk");
    drop(second);
    assert!(index.has_blob(&stem), "a kernel that was loaded keeps its marker");

    // A marker that says nothing usable is deleted, and the kernel is generated again (and marked again).
    assert!(index.store_blob(&stem, KERNEL_INDEX_MAGIC, b"not a marker"));
    let third = open();
    let (_, _, generated, loaded) = run(&third);
    assert_eq!((generated, loaded), (1, 2), "a damaged marker is not trusted: the kernel is generated (its cubin is still loaded), the other kernel loads by its marker");
    assert!(!index.has_blob(&stem), "and is deleted");
    drop(third);
    wait_for_marker(&index, &stem);

    // A marker whose record of the binary is not the backend's: the same.
    assert!(index.store_blob(&stem, KERNEL_INDEX_MAGIC, &IndexedKernel::encode(&core, b"a record no backend wrote")));
    let fourth = open();
    let (_, _, generated, loaded) = run(&fourth);
    assert_eq!((generated, loaded), (1, 2), "a record the backend cannot load is stale");
    drop(fourth);
    let fifth = open();
    let (_, _, generated, loaded) = run(&fifth);
    assert_eq!((generated, loaded), (0, 2), "the rewritten marker works");
    drop(fifth);
    let _ = std::fs::remove_dir_all(&dir);
}
