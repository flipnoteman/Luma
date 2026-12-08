//! Tests of the CPU backend.

use std::time::Duration;

use luma_core::{Backend, Buffer, CompiledKernel};
use luma_core::hal::size_class;

use crate::codegen::CompiledCpuKernel;

use super::*;

#[test]
fn size_classes_use_eighth_octaves_and_clamp() {
    assert_eq!(size_class(1, 1 << 20), Some(16));
    assert_eq!(size_class(17, 1 << 20), Some(32));
    assert_eq!(size_class(5000, 1 << 20), Some(5120));
    assert_eq!(size_class((1 << 20) + 1, 1 << 20), None);
    assert_eq!(size_class(600, 1000), Some(1000 & !3));
}

#[test]
fn disk_cache_persists_and_reloads_compiled_blob() {
    use luma_core::kir::{BuiltinVar, KirType, ModuleBuilder};
    let mut mb = ModuleBuilder::new("disk_cache_cpu_test", "main", [4, 1, 1]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    let mut b = mb.entry_builder();
    let gid = b.builtin(BuiltinVar::GlobalInvocationId);
    let i = b.field(gid, 0, KirType::U32);
    b.store(out, i, i + b.lit_u32(7));
    b.finish();
    let m = mb.finish();

    let backend = open().unwrap();
    let k1 = backend
        .compile_kernel(&m, None, "disk_cache_cpu_test", luma_core::KernelTrust::Trusted)
        .unwrap();
    let k2 = backend
        .compile_kernel(&m, None, "disk_cache_cpu_test", luma_core::KernelTrust::Trusted)
        .unwrap();
    let c1 = k1.downcast_ref::<CompiledCpuKernel>().unwrap();
    let c2 = k2.downcast_ref::<CompiledCpuKernel>().unwrap();
    assert_eq!(c1.exec.bytes(), c2.exec.bytes());
}

/// A one-store kernel, compiled and launched through the backend API.
fn store_kernel(backend: &dyn Backend) -> (CompiledKernel, Buffer) {
    use luma_core::kir::{BuiltinVar, KirType, ModuleBuilder};
    use luma_core::{BindingInfo, BindingKind, BufferUsage};
    let mut mb = ModuleBuilder::new("launch_timing_cpu_test", "main", [4, 1, 1]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    let mut b = mb.entry_builder();
    let gid = b.builtin(BuiltinVar::GlobalInvocationId);
    let i = b.field(gid, 0, KirType::U32);
    b.store(out, i, i + b.lit_u32(1));
    b.finish();
    let m = mb.finish();
    let raw = backend
        .compile_kernel(&m, None, "launch_timing_cpu_test", luma_core::KernelTrust::Trusted)
        .unwrap();
    let bindings = vec![BindingInfo {
        name: "out".into(),
        kind: BindingKind::StorageReadWrite,
        element_stride: Some(4),
        min_size: None,
    }];
    let kernel = CompiledKernel::new("launch_timing_cpu_test".into(), raw, bindings, 1, None, [4, 1, 1]);
    let buffer = backend.create_buffer(16, BufferUsage::STORAGE, false).unwrap();
    (kernel, buffer)
}

fn launch(backend: &dyn Backend, kernel: &CompiledKernel, buffer: &Buffer) {
    backend
        .record_launch(kernel, luma_core::Dispatch::Direct([1, 1, 1]), [4, 1, 1], &[luma_core::RawArg::write(buffer, 16)])
        .unwrap();
}

#[test]
fn an_armed_launch_reports_a_time() {
    let backend = open().unwrap();
    assert!(backend.can_time_launches());
    let (kernel, buffer) = store_kernel(&*backend);
    launch(&*backend, &kernel, &buffer);
    let mut out = Vec::new();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty(), "an unarmed launch reports nothing");
    backend.time_next_launch(7);
    launch(&*backend, &kernel, &buffer);
    backend.drain_launch_times(&mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, 7);
    assert!(out[0].1 > Duration::ZERO);
    // The arm was consumed by the one launch.
    launch(&*backend, &kernel, &buffer);
    out.clear();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty());
}

#[test]
fn a_flushed_arm_is_dropped() {
    let backend = open().unwrap();
    let (kernel, buffer) = store_kernel(&*backend);
    backend.time_next_launch(9);
    backend.flush_batch().unwrap();
    launch(&*backend, &kernel, &buffer);
    let mut out = Vec::new();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty());
}
