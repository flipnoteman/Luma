# xcompare: luma against CuPy, JAX and Burn on NVIDIA GeForce RTX 3080 Laptop GPU

* date: 2026-12-06 15:47:00 CST   commit: `f952ac53` (matmul_*, bmm, mlp_step, einsum_attn rows) / `daffd744` (other rows; the later commits only add memory-safety guards and the GEMM tile-plan fixes)   luma 0.6.0   cases: `cases.toml`   rounds: 3
* GPU: NVIDIA GeForce RTX 3080 Laptop GPU, driver 615.78.08; CUDA ?; at start: SM clock 1785 MHz (max 2100 MHz), memory clock 6001 MHz, load 0 %, 53 C, memory used 994 MiB
* luma: backend Cuda, cpu False, luma 0.6.0
* Burn (CUDA): backend cuda, burn 0.22.1, cubecl 0.11.4
* Burn (wgpu): backend wgpu, burn 0.22.1, cubecl 0.11.4
* CuPy: cupy 14.2.0, numpy 2.5.5, cuda_runtime 13020, cuda_driver 13040
* JAX: jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, device cuda:0

Times are the median over the rounds of each round's median, in ms, results left on the device, every repetition ending in a full device synchronisation. `exact` = exact f32 (no TF32); `tf32` = TF32 matrix products where the framework has them. The two variants are never mixed. Ratio = framework time / luma time (above 1: luma faster).

| case | precision | luma | Burn (CUDA) | Burn (wgpu) | CuPy | JAX | Burn (CUDA) / luma | Burn (wgpu) / luma | CuPy / luma | JAX / luma |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `saxpy_4m` | exact | 0.1483 | 0.1749 | 0.2163 | 0.2492 | 0.1858 | 1.18 | 1.46 | 1.68 | 1.25 |
| `saxpy_64m` | exact | 2.275 | 2.273 | 2.579 | 3.768 | 2.831 | 1.00 | 1.13 | 1.66 | 1.24 |
| `ewchain_4m` | exact | 0.1521 | 0.1979 | 0.2355 | 1.842 | 0.1917 | 1.30 | 1.55 | 12.11 | 1.26 |
| `ewchain_64m` | exact | 2.276 | 2.392 | 2.610 | 28.36 | 2.612 | 1.05 | 1.15 | 12.46 | 1.15 |
| `sum_4096` | exact | 0.1902 | 0.2171 | 0.3594 | 0.1926 | 0.2329 | 1.14 | 1.89 | 1.01 | 1.22 |
| `softmax_4096` | exact | 0.7510 | 1.199 | 1.473 | 1.505 | 0.4976 | 1.60 | 1.96 | 2.00 | 0.66 |
| `layernorm_4096` | exact | 0.7563 | 1.017 | 1.328 | 1.516 | 0.4841 | 1.34 | 1.76 | 2.00 | 0.64 |
| `matmul_1024` | exact | 0.2841 | FAILED agreement | 0.8624 | 0.2966 | 0.4941 | - | 3.04 | 1.04 | 1.74 |
| `matmul_1024` | tf32 | 0.1816 | 0.3686 | 0.9086 | 0.1794 | 0.1945 | 2.03 | 5.00 | 0.99 | 1.07 |
| `matmul_4096` | exact | 13.79 | FAILED agreement | 23.51 | 16.89 | 11.92 | - | 1.70 | 1.22 | 0.86 |
| `matmul_4096` | tf32 | 8.380 | 12.19 | 23.45 | 7.752 | 8.166 | 1.45 | 2.80 | 0.93 | 0.97 |
| `matmul_1001` | exact | 0.2953 | FAILED agreement | 0.5596 | 0.2837 | 0.5691 | - | 1.89 | 0.96 | 1.93 |
| `matmul_1001` | tf32 | 0.2297 | 0.5898 | 0.5736 | 0.1983 | 0.2250 | 2.57 | 2.50 | 0.86 | 0.98 |
| `bmm_4096x32` | exact | 0.1485 | FAILED agreement | 0.5412 | 0.5989 | 0.1883 | - | 3.64 | 4.03 | 1.27 |
| `bmm_4096x32` | tf32 | 0.1483 | 0.1826 | 0.5399 | 0.5926 | 0.1870 | 1.23 | 3.64 | 4.00 | 1.26 |
| `mlp_step` | exact | 0.2545 | FAILED agreement | 1.857 | 0.5647 | 0.5016 | - | 7.29 | 2.22 | 1.97 |
| `mlp_step` | tf32 | 0.2031 | 0.6845 | 1.734 | 0.5601 | 0.4696 | 3.37 | 8.54 | 2.76 | 2.31 |
| `einsum_attn` | exact | 0.3688 | FAILED agreement | 1.045 | 0.4220 | 0.4420 | - | 2.83 | 1.14 | 1.20 |
| `einsum_attn` | tf32 | 0.2501 | 0.4089 | 1.065 | 0.4217 | 0.2983 | 1.63 | 4.26 | 1.69 | 1.19 |
| `sort_10m` | exact | 1.227 | 569.4 | 585.8 | 1.347 | 2.594 | 463.90 | 477.27 | 1.10 | 2.11 |
| `cumsum_10m` | exact | 0.3549 | 49799.1 | 46808.4 | 0.4642 | 0.5041 | 140312.67 | 131886.31 | 1.31 | 1.42 |
| `fft_4m` | exact | 0.5345 | skipped | skipped | 0.5943 | 0.6922 | - | - | 1.11 | 1.29 |
| `fft2_4096` | exact | 2.116 | skipped | skipped | 2.616 | 3.085 | - | - | 1.24 | 1.46 |
| `conv2d_5x5_4096` | exact | 0.4284 | 2.743 | 3.797 | 1.305 | 1.679 | 6.40 | 8.86 | 3.05 | 3.92 |
| `heat_2048` | exact | 37.28 | 1510.0 | 1515.2 | 1305.7 | 196.0 | 40.50 | 40.64 | 35.02 | 5.26 |
| `cholesky_solve_2048` | exact | 2.116 | skipped | skipped | 3.581 | 2.180 | - | - | 1.69 | 1.03 |

## Summary (framework / luma)

| framework | rows compared | geomean | luma wins (>1.03) | ties | luma losses (<0.97) |
|---|---:|---:|---:|---:|---:|
| Burn (CUDA) | 17 | 5.46 | 16 | 1 | 0 |
| Burn (wgpu) | 23 | 6.17 | 23 | 0 | 0 |
| CuPy | 26 | 2.04 | 21 | 2 | 3 |
| JAX | 26 | 1.38 | 21 | 2 | 3 |

Losses of luma: JAX `layernorm_4096` (exact) 0.64; JAX `softmax_4096` (exact) 0.66; CuPy `matmul_1001` (tf32) 0.86; JAX `matmul_4096` (exact) 0.86; CuPy `matmul_4096` (tf32) 0.93; CuPy `matmul_1001` (exact) 0.96

## First call (compile and warm-up included), ms

The first call of the case in a fresh process; for JAX it contains the `jit` compile, for luma the kernel build.

| case | precision | luma | Burn (CUDA) | Burn (wgpu) | CuPy | JAX |
|---|---|---:|---:|---:|---:|---:|
| `saxpy_4m` | exact | 0.8198 | 20.89 | 12.98 | 16.72 | 25.72 |
| `saxpy_64m` | exact | 2.732 | 47.06 | 119.7 | 3.964 | 22.87 |
| `ewchain_4m` | exact | 0.7563 | 47.47 | 11.12 | 2.850 | 58.46 |
| `ewchain_64m` | exact | 2.737 | 47.33 | 106.8 | 28.55 | 60.94 |
| `sum_4096` | exact | 1.190 | 1901.5 | 2147.7 | 11.43 | 74.93 |
| `softmax_4096` | exact | 2.467 | 62.33 | 21.91 | 2.154 | 94.11 |
| `layernorm_4096` | exact | 2.264 | 580.2 | 623.0 | 1.995 | 65.62 |
| `matmul_1024` | exact | 1.371 | - | 2548.3 | 29.75 | 3693.5 |
| `matmul_1024` | tf32 | 1.217 | 3476.8 | 3136.4 | 27.78 | 960.2 |
| `matmul_4096` | exact | 10.97 | - | 4330.3 | 11.73 | 5531.8 |
| `matmul_4096` | tf32 | 7.864 | 2631.2 | 4334.5 | 6.949 | 2160.7 |
| `matmul_1001` | exact | 1.501 | - | 1740.5 | 0.3790 | 3576.1 |
| `matmul_1001` | tf32 | 1.828 | 122.8 | 1758.0 | 0.3447 | 832.5 |
| `bmm_4096x32` | exact | 1.489 | - | 1595.2 | 1.059 | 261.5 |
| `bmm_4096x32` | tf32 | 1.603 | 1289.8 | 1682.8 | 1.903 | 158.3 |
| `mlp_step` | exact | 16.21 | - | 11175.1 | 38.49 | 13702.9 |
| `mlp_step` | tf32 | 16.74 | 18037.3 | 11355.2 | 32.14 | 4615.2 |
| `einsum_attn` | exact | 0.5742 | - | 2271.5 | 1.013 | 1271.6 |
| `einsum_attn` | tf32 | 0.4938 | 601.8 | 2287.9 | 0.9885 | 537.0 |
| `sort_10m` | exact | 47.76 | 570.1 | 575.2 | 31.05 | 42.76 |
| `cumsum_10m` | exact | 2.596 | 49664.7 | 46791.7 | 29.64 | 64.67 |
| `fft_4m` | exact | 25.77 | - | - | 21.44 | 27.48 |
| `fft2_4096` | exact | 25.52 | - | - | 3.195 | 22.99 |
| `conv2d_5x5_4096` | exact | 2.238 | 1727.0 | 2793.6 | 2.664 | 1639.2 |
| `heat_2048` | exact | 42.50 | 1663.7 | 1697.1 | 1307.2 | 246.8 |
| `cholesky_solve_2048` | exact | 24.29 | - | - | 58.65 | 126.0 |

## Not compared

* Burn (CUDA) `bmm_4096x32` (exact): FAILED agreement, out: normwise error 0.000262 > tol 0.0001
* Burn (CUDA) `cholesky_solve_2048` (exact): skipped, no Cholesky / triangular solve in the Burn build used (burn-linalg not enabled)
* Burn (CUDA) `einsum_attn` (exact): FAILED agreement, out: normwise error 0.000251 > tol 0.0001
* Burn (CUDA) `fft2_4096` (exact): skipped, no FFT in the Burn build used (burn-signal not enabled)
* Burn (CUDA) `fft_4m` (exact): skipped, no FFT in the Burn build used (burn-signal not enabled)
* Burn (CUDA) `matmul_1001` (exact): FAILED agreement, out: normwise error 0.000254 > tol 0.0001
* Burn (CUDA) `matmul_1024` (exact): FAILED agreement, out: normwise error 0.000258 > tol 0.0001
* Burn (CUDA) `matmul_4096` (exact): FAILED agreement, out: normwise error 0.000259 > tol 0.0001
* Burn (CUDA) `mlp_step` (exact): FAILED agreement, w1: normwise error 0.00134 > tol 0.0001
* Burn (wgpu) `cholesky_solve_2048` (exact): skipped, no Cholesky / triangular solve in the Burn build used (burn-linalg not enabled)
* Burn (wgpu) `fft2_4096` (exact): skipped, no FFT in the Burn build used (burn-signal not enabled)
* Burn (wgpu) `fft_4m` (exact): skipped, no FFT in the Burn build used (burn-signal not enabled)

## Notes of the runners

* Burn (CUDA): Burn matmul: no precision switch; f32 products may run as TF32 (autotuned), see agreement
* Burn (CUDA): burn::tensor::module::conv2d (zero padding)
* Burn (CUDA): Tensor::einsum (left to right, batched matmul); no precision switch
* Burn (CUDA): 16 elementwise ops; Burn fusion backend fuses them
* Burn (CUDA): host loop; periodic roll built from narrow + cat (Burn has no roll)
* Burn (CUDA): composed: mean_dim, centred variance, divide
* Burn (CUDA): manual gradients (no autodiff); matmul as for the matmul rows
* Burn (CUDA): Burn fusion backend fuses elementwise ops
* Burn (CUDA): burn::tensor::activation::softmax
* Burn (CUDA): sum_dim(1)
* Burn (wgpu): Burn matmul: no precision switch; f32 products may run as TF32 (autotuned), see agreement
* Burn (wgpu): burn::tensor::module::conv2d (zero padding)
* Burn (wgpu): Tensor::einsum (left to right, batched matmul); no precision switch
* Burn (wgpu): 16 elementwise ops; Burn fusion backend fuses them
* Burn (wgpu): host loop; periodic roll built from narrow + cat (Burn has no roll)
* Burn (wgpu): composed: mean_dim, centred variance, divide
* Burn (wgpu): manual gradients (no autodiff); matmul as for the matmul rows
* Burn (wgpu): Burn fusion backend fuses elementwise ops
* Burn (wgpu): burn::tensor::activation::softmax
* Burn (wgpu): sum_dim(1)
* CuPy: CUPY_TF32=0
* CuPy: CUPY_TF32=1
* CuPy: cupy.linalg.cholesky + two cupyx triangular solves
* CuPy: cupyx.scipy.ndimage.correlate (direct, zero border)
* CuPy: cupy.einsum; CUPY_TF32=0
* CuPy: cupy.einsum; CUPY_TF32=1
* CuPy: unfused: one kernel per operation (16 kernels), no cupy.fuse
* CuPy: cupy.fft.fft2 of a real f32 array (cuFFT)
* CuPy: cupy.fft.fft of a real f32 signal (cuFFT)
* CuPy: python loop of cupy.roll and elementwise kernels, every step a set of kernel launches
* CuPy: unfused, composed of cupy reductions and elementwise kernels
* CuPy: cupy ops, one kernel per operation; CUPY_TF32=0
* CuPy: cupy ops, one kernel per operation; CUPY_TF32=1
* CuPy: unfused: one kernel per operation
* JAX: jit: compile in first_ms; jax_default_matmul_precision=highest
* JAX: jit: compile in first_ms; jax_default_matmul_precision=default
* JAX: jit: compile in first_ms; jnp.linalg.cholesky + jax.scipy.linalg.cho_solve
* JAX: jit: compile in first_ms; jax.scipy.signal.correlate2d (lax.conv)
* JAX: jit: compile in first_ms
* JAX: jit: compile in first_ms; XLA fuses the elementwise operations
* JAX: jit: compile in first_ms; jax.lax.fori_loop inside the jit
* JAX: jit: compile in first_ms; XLA fuses the elementwise operations; jax_default_matmul_precision=highest
* JAX: jit: compile in first_ms; XLA fuses the elementwise operations; jax_default_matmul_precision=default
* luma: luma::matmul_batched is always f32: both variants run the same kernel
* luma: Array::solve_spd (Cholesky + two triangular solves)
* luma: Array::conv2 (direct, zero border)
* luma: luma::einsum, strict numerics
* luma: luma::einsum, default numerics
* luma: 16 elementwise ops, lazily fused by luma
* luma: Array<f32>::fft_axes(&[0, 1]) (full 2-D spectrum)
* luma: Array<f32>::fft (full spectrum)
* luma: Array::iterate: the step is recorded once and replayed on the device
* luma: composed: mean_axis, centred variance, divide
* luma: luma::matmul_f32
* luma: luma::matmul (TF32 where eligible)
* luma: luma::matmul (TF32 where eligible; the 10-class products stay f32)
* luma: one fused kernel
* luma: composed: max_axis, exp, sum_axis, divide (no fused softmax call)
* luma: sum_axis(0)
