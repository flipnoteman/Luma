# Introduction

Luma is an array library for Rust that runs on the GPU. You write ordinary arithmetic on `Array`s;
Luma records it, fuses chains of elementwise operations into a single kernel, and runs the result
on whatever hardware you have (CUDA on NVIDIA GPUs, Metal on Apple GPUs, or Vulkan and DX12 through
[wgpu](https://wgpu.rs)). If no GPU opens it falls back to a native SIMD CPU backend. Arrays hold `f32`,
`f64` (where the device has it), double-float `Df32`, two-byte `f16` / `bf16`, integers, booleans and
complex numbers, and matrix products use the GPU's matrix units (tensor cores, cooperative matrices)
where the [numerics policy](precision.md) allows them. [`explain`](explain.md) shows how a computation
was laid out on the hardware and what it cost.

It is meant for numerical code where the interesting part is the maths: stencils, finite-volume
solvers, Monte Carlo, bit-sliced cryptography, small machine-learning kernels, the matrix
products, group-bys, sorts and statistics of data-analysis tools, and the signal, image and linear-algebra
routines that ArrayFire users expect (FFTs, sparse and dense linear algebra, filters, feature detection,
interpolation). You do not write
shaders, manage buffers or schedule submissions. When you need something Luma does not have, a
[custom WGSL kernel](custom-kernels.md) runs in the same batch as the built-in operations.

This guide explains how to use the library and why it behaves as it does. The
[API reference](https://docs.rs/luma) lists every method; the guide shows how they fit together.

## Install

You need a recent stable Rust toolchain and, for a GPU, an NVIDIA driver (the native CUDA backend needs
no CUDA toolkit), a Metal device, or a Vulkan, Metal or DX12 driver for the wgpu backend. Add Luma
to a project:

```toml
[dependencies]
luma = "0.6"
```

With the default settings Luma opens the first backend that has a device, in the order CUDA, Metal,
wgpu; `LUMA_BACKEND=cuda|metal|wgpu|cpu` (or `Context::cuda()`, `Context::metal()`, `Context::wgpu()`,
`Context::cpu()`) picks one. Without a GPU it runs on its native `cpu` backend (nothing to
install). That backend is picked automatically when no GPU opens, and `LUMA_DEVICE=cpu` forces it.
See the [FAQ](faq.md#choosing-a-device).

## A first program

```rust
use luma::*;

fn main() -> Result<()> {
    // Arrays live on the GPU. The first one opens the default device.
    let x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], 4)?;
    let y = Array::from_slice(&[10.0f32, 20.0, 30.0, 40.0], 4)?;

    // Operators and math methods are recorded, not run.
    let z = (&x * 2.0 + &y).sqrt();

    // The host asks for a result: the batch is compiled, run, and read back.
    let z = z.to_vec()?;
    assert_eq!(z[2], 6.0);

    // Reductions are lazy one-element arrays; `item` reads the value.
    assert_eq!((&x * &y).sum().item()?, 300.0);
    Ok(())
}
```

Three things to notice:

- `&x * 2.0 + &y` does not compute anything. It builds an expression. The multiply, the add and
  the square root become one kernel when something needs the values
  ([Lazy evaluation and fusion](lazy.md)).
- Operators take references (`&x`) so the array stays usable; scalars (`2.0`) are broadcast.
- Errors do not panic. A failing operation returns a poisoned array, and the error comes out as
  `Err` at the next call that reads or evaluates it (`to_vec`, `item`, `eval`), with the source
  location of the operation that failed.

## Where to go next

- [Arrays](arrays.md): creation, element types, casts, elementwise math, shapes, broadcasting, reading back.
- [Lazy evaluation and fusion](lazy.md): when kernels run, `eval`, `flush`, `sync`, `cache`.
- [Matrices, statistics and grouping](data.md): `matmul`, axis statistics, scatter-add, histograms, sort, group-by, quantiles.
- [Sparse matrices](sparse.md): `Sparse` in CSR, CSC and COO, conversions, sparse-dense products, elementwise operations.
- [Fourier transforms](fft.md) and [complex numbers](complex.md): `C32` arrays, FFTs of any length over any axes, FFT convolution.
- [Dense linear algebra](linear-algebra.md): Cholesky, LU, QR, SVD, symmetric eigenproblem, solves and least squares, on matrices and batches.
- [Contractions and matrix structure](algebra.md): `einsum`, traces, banded matrices.
- [Precision](precision.md) and [Half-precision floats](half.md): the `Numerics` policy, TF32 and matrix units, `f16` / `bf16` arrays.
- [Interpolation, image transforms and filters](signal.md), [Images and filters](images.md) and [Features, matching and image analysis](vision.md): warps, convolution, rank filters, colour spaces, corner and blob detectors, descriptors, matching.
- [Incremental accumulation](accumulators.md): statistics of data that arrives in batches, kept as mergeable states on the device.
- [Loops](loops.md), [Custom kernels](custom-kernels.md), the [Performance guide](performance.md) and [Explaining a computation](explain.md): time stepping, your own WGSL and custom operations, and how to see what Luma did.
- [Memory](memory.md) and [File-backed arrays](files.md): arrays larger than the device's memory, budgets, arrays whose data is a file.
- [Worked examples](examples.md): heat equation, Euler solver, ML-KEM, CPA.
- [Environment variables](environment.md) and the [FAQ](faq.md) when something does not behave; [Migration](migration.md) when you upgrade; [Benchmarks](benchmarks.md) for measured numbers against other libraries.

The source repository, with the runnable programs referred to throughout the guide, is at
[github.com/flipnoteman/Luma](https://github.com/flipnoteman/Luma). Every code block in this guide
is compiled and run by `cargo test --doc`, so what you read here works with the version of Luma
the page belongs to (see the version selector in the menu bar).
