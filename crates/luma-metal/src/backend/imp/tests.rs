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

/// Fetches of an 8 x 1 texture, 8 invocations each storing a load and a gather of the texel at its
/// index; `extra` more storage buffers push the kernel past the direct slots to the argument buffer.
/// Runs the launch directly or through a captured graph, and returns the results.
#[cfg(target_os = "macos")]
fn textured_fetches(backend: &dyn Backend, extra: u32, graph: bool) -> Vec<f32> {
    use luma_core::kir::{BindingDecl, BuiltinVar, Expr, KirType, ModuleBuilder, ScalarTy, TextureOp};
    use luma_core::{BindingInfo, BindingKind, GraphLaunch, TextureDesc, TextureFilter, TextureFormat};
    let vec4 = KirType::vec(ScalarTy::F32, 4);
    let mut mb = ModuleBuilder::new("texture_metal_test", "main", [1, 1, 1]);
    let out = mb.add_storage_read_write("out", vec4.clone());
    let spare: Vec<u32> = (0..extra).map(|k| mb.add_storage_read_write(&format!("spare{k}"), KirType::U32)).collect();
    let tex = extra + 1;
    let mut b = mb.entry_builder();
    let gid = b.builtin(BuiltinVar::GlobalInvocationId);
    let i = b.field(gid, 0, KirType::U32);
    for &s in &spare {
        b.store(s, i, i);
    }
    let x = b.convert(i, KirType::I32);
    let at = b.compose(KirType::vec(ScalarTy::I32, 2), &[x, b.lit_i32(0)]);
    let load = b.val(Expr::Texture { op: TextureOp::Load, binding: tex, coords: b.expr(at).boxed() }, vec4.clone());
    let two = b.lit_u32(2);
    let slot = b.mul(i, two);
    b.store(out, slot, load);
    let fx = b.div(b.convert(i + b.lit_u32(1), KirType::F32), b.lit_f32(8.0));
    let corner = b.compose(KirType::vec(ScalarTy::F32, 2), &[fx, b.lit_f32(1.0)]);
    let gather = b.val(Expr::Texture { op: TextureOp::Gather(0), binding: tex, coords: b.expr(corner).boxed() }, vec4);
    let next = b.add(slot, b.lit_u32(1));
    b.store(out, next, gather);
    b.finish();
    let mut m = mb.finish();
    let image = |name: &str, kind| BindingDecl { name: name.into(), kind, elem_ty: KirType::U32, is_unsized_array: false, element_stride: None, min_size: None };
    m.bindings.push(image("tex", BindingKind::Texture2d));
    m.bindings.push(image("smp", BindingKind::Sampler));
    let raw = backend.compile_kernel(&m, None, "texture_metal_test", KernelTrust::Trusted).unwrap();
    let mut bindings = vec![BindingInfo { name: "out".into(), kind: BindingKind::StorageReadWrite, element_stride: Some(16), min_size: None }];
    bindings.extend((0..extra).map(|k| BindingInfo { name: format!("spare{k}"), kind: BindingKind::StorageReadWrite, element_stride: Some(4), min_size: None }));
    bindings.push(BindingInfo { name: "tex".into(), kind: BindingKind::Texture2d, element_stride: None, min_size: None });
    bindings.push(BindingInfo { name: "smp".into(), kind: BindingKind::Sampler, element_stride: None, min_size: None });
    let kernel = CompiledKernel::new("texture_metal_test".into(), raw, bindings, 3 + extra as usize, None, [1, 1, 1]);

    let texels: Vec<f32> = (0..8).map(|k| k as f32 * 1.5 + 0.25).collect();
    let source = backend.alloc_filled(bytemuck::cast_slice(&texels), 1 << 20).unwrap();
    let desc = TextureDesc { width: 8, height: 1, format: TextureFormat::R32Float, filter: TextureFilter::Nearest };
    let texture = backend.create_texture(&source, 0, 32, &desc).unwrap();
    let output = backend.create_buffer(8 * 2 * 16, BufferUsage::STORAGE, false).unwrap();
    let spares: Vec<Buffer> = (0..extra).map(|_| backend.create_buffer(32, BufferUsage::STORAGE, false).unwrap()).collect();
    let mut args = vec![RawArg::write(&output, 256)];
    args.extend(spares.iter().map(|s| RawArg::write(s, 32)));
    args.push(RawArg::read(&texture, texture.size()));
    args.push(RawArg::read(&texture, texture.size()));
    if graph {
        let launch = GraphLaunch { kernel: &kernel, dispatch: Dispatch::Direct([8, 1, 1]), size: [8, 1, 1], args: &args };
        let captured = backend.capture_graph(&[launch]).expect("the graph captures");
        backend.record_graph(&*captured, 1).unwrap();
    } else {
        backend.record_launch(&kernel, Dispatch::Direct([8, 1, 1]), [8, 1, 1], &args).unwrap();
    }
    // The recorded launch reads the buffer behind the texture, which the host must not write now.
    assert!(backend.host_ptr(&source, 32).is_none());
    let mut bytes = vec![std::mem::MaybeUninit::<u8>::uninit(); 256];
    backend.read_into(&output, &mut bytes, false, Duration::from_secs(5)).unwrap();
    // SAFETY: `read_into` initialized all 256 bytes.
    let bytes = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), 256) };
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect()
}

#[cfg(target_os = "macos")]
#[test]
fn textures_are_fetched_through_every_launch_path() {
    let Ok(backend) = open() else {
        println!("SKIPPED: no Metal device");
        return;
    };
    if backend.texture_caps().is_none() {
        println!("SKIPPED: no textures");
        return;
    }
    let texel = |k: usize| k.min(7) as f32 * 1.5 + 0.25;
    let mut want = Vec::new();
    for i in 0..8 {
        want.extend([texel(i), 0.0, 0.0, 1.0]);
        want.extend([texel(i), texel(i + 1), texel(i + 1), texel(i)]);
    }
    for (extra, graph) in [(0, false), (0, true), (31, false), (31, true)] {
        assert_eq!(textured_fetches(&*backend, extra, graph), want, "{extra} spare buffers, graph: {graph}");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn texture_pitches_and_sizes_are_checked() {
    let Ok(backend) = open() else {
        println!("SKIPPED: no Metal device");
        return;
    };
    let Some(caps) = backend.texture_caps() else {
        println!("SKIPPED: no textures");
        return;
    };
    let source = backend.create_buffer(u64::from(caps.pitch_align) * 4, BufferUsage::STORAGE, false).unwrap();
    let desc = luma_core::TextureDesc { width: 4, height: 1, format: luma_core::TextureFormat::R32Float, filter: luma_core::TextureFilter::Linear };
    let texture = backend.create_texture(&source, 0, u64::from(caps.pitch_align), &desc).unwrap();
    assert!(texture.usage().contains(BufferUsage::TEXTURE));
    // A pitch the texture units cannot step is refused instead of read wrongly.
    assert!(backend.create_texture(&source, 0, u64::from(caps.pitch_align) + 4, &desc).is_err());
    // A texture no larger than its buffer.
    let wide = luma_core::TextureDesc { width: 64, ..desc };
    assert!(backend.create_texture(&source, 0, u64::from(caps.pitch_align) * 16, &wide).is_err());
}
