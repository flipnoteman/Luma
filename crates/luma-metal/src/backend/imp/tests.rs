//! Tests of the Metal runtime.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use luma_core::{Backend, Buffer, BufferUsage, CompiledKernel, Dispatch, KernelTrust, RawArg};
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

#[test]
fn apple_silicon_reports_cores_and_cache() {
    let Ok(backend) = open() else {
        return;
    };
    if backend.info().profile != luma_core::TuningProfile::Apple {
        return;
    }
    assert!(backend.info().compute_units.is_some_and(|n| n > 0));
    assert_eq!(backend.info().threads_per_unit, Some(1024));
    assert!(backend.l2_cache_bytes().is_some());
}
