//! Throughput of the Metal matrix products (`--ignored --nocapture`): TFLOP/s of every tile of every unit on square products.
//!
//! `LUMA_BACKEND=metal cargo test --release -p luma-hal-metal --test gemm_throughput -- --ignored --nocapture`

#![cfg(target_vendor = "apple")]

use std::time::{Duration, Instant};

use luma_core::{Backend, BindingInfo, BindingKind, BufferUsage, CompiledKernel, Dispatch, GemmLanes, GemmOut, GemmSpec, GemmUnit, RawArg};

fn compiled(backend: &dyn Backend, spec: &GemmSpec) -> CompiledKernel {
    let raw = backend.compile_gemm(spec, None).expect("a kernel");
    while !raw.is_ready() {
        std::thread::sleep(Duration::from_millis(1));
    }
    let binding = |name: &str, kind| BindingInfo { name: name.into(), kind, element_stride: None, min_size: None };
    let bindings = vec![
        binding("c", BindingKind::StorageReadWrite),
        binding("a", BindingKind::StorageRead),
        binding("b", BindingKind::StorageRead),
        BindingInfo { min_size: Some(32), ..binding("u", BindingKind::Uniform) },
    ];
    CompiledKernel::new("gemm".into(), raw, bindings, 4, None, [1, 1, 1])
}

#[test]
#[ignore = "a benchmark"]
fn teraflops_of_every_tile() {
    let Ok(backend) = luma_metal::open() else { return };
    let backend = &*backend;
    for size in [1024usize, 2048, 4096] {
        for (unit, elem_bytes, out) in [(GemmUnit::Fma, 4usize, GemmOut::F32), (GemmUnit::F16, 2, GemmOut::F32), (GemmUnit::Bf16, 2, GemmOut::F32), (GemmUnit::F16Operands, 4, GemmOut::F32)] {
            for &(rows, cols) in backend.gemm_tiles(unit) {
                let spec = GemmSpec::new(rows, cols, false, false, unit).with_lanes(GemmLanes::Vec4).with_out(out);
                let kernel = compiled(backend, &spec);
                let data: Vec<u8> = (0..size * size * elem_bytes).map(|i| (i % 7) as u8 + 0x30).collect();
                let a = backend.alloc_filled(&data, u64::MAX).unwrap();
                let b = backend.alloc_filled(&data, u64::MAX).unwrap();
                let c = backend.create_buffer((size * size * 4) as u64, BufferUsage::STORAGE | BufferUsage::COPY_SRC, false).unwrap();
                let words: Vec<u8> = [size, size, size, size, size, size, 0, 0].iter().flat_map(|&w| (w as u32).to_le_bytes()).collect();
                let grid = [(size / cols as usize) as u32, (size / rows as usize) as u32, 1];
                let launch = |times: usize| {
                    let start = Instant::now();
                    for _ in 0..times {
                        let args = [RawArg::write(&c, c.size()), RawArg::read(&a, a.size()), RawArg::read(&b, b.size()), RawArg::Uniform(&words)];
                        backend.record_launch(&kernel, Dispatch::Direct(grid), [grid[0] * cols, grid[1] * rows, 1], &args).unwrap();
                    }
                    backend.sync(Duration::ZERO).unwrap();
                    start.elapsed()
                };
                launch(2);
                let times = if size >= 4096 { 5 } else { 20 };
                let elapsed = launch(times).as_secs_f64() / times as f64;
                println!("{size}^3 {unit:?} {rows}x{cols}: {:.2} TFLOP/s ({:.2} ms)", 2.0 * (size as f64).powi(3) / elapsed / 1e12, elapsed * 1e3);
            }
        }
    }
}
