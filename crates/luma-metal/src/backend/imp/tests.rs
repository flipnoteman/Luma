//! Tests of the Metal runtime.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use luma_core::{Backend, Buffer, BufferUsage, CompiledKernel, Dispatch, KernelTrust, RawArg, RawKernel};
use luma_core::hal::size_class;

use super::*;

#[test]
fn size_classes_use_eighth_octaves_and_clamp() {
    assert_eq!(size_class(1, 1 << 20), Some(MIN_BUFFER_SIZE));
    assert_eq!(size_class(17, 1 << 20), Some(32));
    assert_eq!(size_class(5000, 1 << 20), Some(5120));
    assert_eq!(size_class(1 << 20, 1 << 20), Some(1 << 20));
    assert_eq!(size_class((1 << 20) + 1, 1 << 20), None);
    assert_eq!(size_class(600, 1000), Some(1000 & !3));
}

#[test]
fn completions_advance_only_over_a_contiguous_prefix() {
    let done = Done::default();
    let reached = |seq: u64| done.contiguous.load(Ordering::Acquire) >= seq;
    done.complete(2, None);
    assert!(!reached(1));
    done.complete(1, None);
    assert!(reached(2));
    assert!(!reached(3));
    done.complete(3, Some("boom".into()));
    assert!(reached(3));
    assert_eq!(lock(&done.error).as_deref(), Some("boom"));
}

/// A one-store kernel and a buffer for it, through the backend API.
#[cfg(target_os = "macos")]
fn store_kernel(backend: &dyn Backend) -> (CompiledKernel, Buffer) {
    use luma_core::kir::{BuiltinVar, KirType, ModuleBuilder};
    use luma_core::{BindingInfo, BindingKind};
    let mut mb = ModuleBuilder::new("launch_timing_metal_test", "main", [4, 1, 1]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    let mut b = mb.entry_builder();
    let gid = b.builtin(BuiltinVar::GlobalInvocationId);
    let i = b.field(gid, 0, KirType::U32);
    b.store(out, i, i + b.lit_u32(1));
    b.finish();
    let m = mb.finish();
    let raw = backend.compile_kernel(&m, None, "launch_timing_metal_test", KernelTrust::Trusted).unwrap();
    let bindings = vec![BindingInfo { name: "out".into(), kind: BindingKind::StorageReadWrite, element_stride: Some(4), min_size: None }];
    let kernel = CompiledKernel::new("launch_timing_metal_test".into(), raw, bindings, 1, None, [4, 1, 1]);
    let buffer = backend.create_buffer(16, BufferUsage::STORAGE, false).unwrap();
    (kernel, buffer)
}

#[cfg(target_os = "macos")]
fn launch(backend: &dyn Backend, kernel: &CompiledKernel, buffer: &Buffer) {
    backend.record_launch(kernel, Dispatch::Direct([1, 1, 1]), [4, 1, 1], &[RawArg::write(buffer, 16)]).unwrap();
}

#[cfg(target_os = "macos")]
#[test]
fn an_armed_launch_reports_a_time() {
    let Ok(backend) = open() else {
        println!("SKIPPED: no Metal device");
        return;
    };
    assert!(backend.can_time_launches());
    let (kernel, buffer) = store_kernel(&*backend);
    backend.time_next_launch(7);
    launch(&*backend, &kernel, &buffer);
    backend.sync(Duration::from_secs(5)).unwrap();
    let mut out = Vec::new();
    let start = Instant::now();
    while out.is_empty() && start.elapsed() < Duration::from_secs(5) {
        backend.drain_launch_times(&mut out);
        std::thread::yield_now();
    }
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, 7);
    assert!(out[0].1 > Duration::ZERO);
}

#[cfg(target_os = "macos")]
#[test]
fn a_flushed_arm_is_dropped() {
    let Ok(backend) = open() else {
        println!("SKIPPED: no Metal device");
        return;
    };
    let (kernel, buffer) = store_kernel(&*backend);
    backend.time_next_launch(9);
    backend.flush_batch().unwrap();
    launch(&*backend, &kernel, &buffer);
    backend.sync(Duration::from_secs(5)).unwrap();
    let mut out = Vec::new();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty());
}

/// A kernel that stores `index + add` to `out`.
#[cfg(target_os = "macos")]
fn add_module(add: u32) -> luma_core::kir::KernelModule {
    use luma_core::kir::{BuiltinVar, KirType, ModuleBuilder};
    let mut mb = ModuleBuilder::new("archive_test", "main", [4, 1, 1]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    let mut b = mb.entry_builder();
    let gid = b.builtin(BuiltinVar::GlobalInvocationId);
    let i = b.field(gid, 0, KirType::U32);
    b.store(out, i, i + b.lit_u32(add));
    b.finish();
    mb.finish()
}

#[cfg(target_os = "macos")]
#[test]
fn a_second_device_loads_the_kernel_of_a_record_from_the_archive_and_runs_it() {
    use luma_core::{BindingInfo, BindingKind};
    let (Ok(first), Ok(second)) = (open_shared(), open_shared()) else {
        println!("SKIPPED: no Metal device");
        return;
    };
    if first.kernels.dir().is_none() {
        println!("SKIPPED: no cache directory");
        return;
    }
    // A constant no earlier run compiled, so the first device compiles it.
    let add = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos() | 1;
    first.disk.set_counting(true);
    let made = first.compile_msl_module(&add_module(add), None, "archive_test", KernelTrust::Trusted).unwrap();
    let record = made.index.clone().expect("a trusted kernel is indexed");
    assert_eq!(first.kernels.counts().kernels_compiled, 1);
    lock(&first.archive).flush(first.kernels.dir());

    second.disk.set_counting(true);
    let loaded = second.load_msl_record(&record).expect("the record names stored MSL");
    assert_eq!(loaded.index.as_deref(), Some(&record[..]));
    assert_eq!(second.kernels.counts().kernels_loaded, 1, "the pipeline comes from the archive");
    assert_eq!(second.kernels.counts().kernels_compiled, 0);

    let Ok(backend) = open() else { return };
    let bindings = vec![BindingInfo { name: "out".into(), kind: BindingKind::StorageReadWrite, element_stride: Some(4), min_size: None }];
    let kernel = CompiledKernel::new("archive_test".into(), RawKernel::new(loaded), bindings, 1, None, [4, 1, 1]);
    let buffer = backend.create_buffer(16, BufferUsage::STORAGE, false).unwrap();
    launch(&*backend, &kernel, &buffer);
    backend.sync(Duration::from_secs(5)).unwrap();
    let mut out = [std::mem::MaybeUninit::<u8>::uninit(); 16];
    backend.read_into(&buffer, &mut out, false, Duration::from_secs(5)).unwrap();
    // SAFETY: `read_into` filled all 16 bytes.
    let bytes = unsafe { std::mem::transmute::<[std::mem::MaybeUninit<u8>; 16], [u8; 16]>(out) };
    let words: Vec<u32> = bytes.chunks(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    assert_eq!(words, [add, add + 1, add + 2, add + 3]);
}

#[cfg(target_os = "macos")]
#[test]
fn a_corrupt_archive_is_replaced_not_fatal() {
    let Ok(shared) = open_shared() else {
        println!("SKIPPED: no Metal device");
        return;
    };
    let dir = std::env::temp_dir().join(format!("luma-archive-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("pipelines.metallib");
    std::fs::write(&file, b"not a metal archive").unwrap();
    let mut archive = archive::MetalArchive::default();
    assert!(archive.handle(&shared.device, Some(&dir)).is_some(), "an empty archive takes its place");
    assert!(!file.exists(), "the unloadable file is gone");
    std::fs::remove_dir_all(&dir).unwrap();
}
