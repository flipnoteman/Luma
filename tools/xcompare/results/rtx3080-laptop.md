# xcompare: luma against CuPy, JAX and Burn on NVIDIA GeForce RTX 3080 Laptop GPU

* date: 2026-12-03 21:49:02 CST   commit: `4768922e`   luma 0.5.2   cases: `cases.toml`   rounds: 3
* GPU: NVIDIA GeForce RTX 3080 Laptop GPU, driver 615.78.08; CUDA ?; at start: SM clock 1455 MHz (max 2100 MHz), memory clock 6001 MHz, load 0 %, 52 C, memory used 994 MiB
* luma: backend Cuda, cpu False, luma 0.5.2
* Burn (CUDA): backend cuda, burn 0.22.1, cubecl 0.11.4
* Burn (wgpu): backend wgpu, burn 0.22.1, cubecl 0.11.4
* CuPy: cupy 14.2.0, numpy 2.5.5, cuda_runtime 13020, cuda_driver 13040
* JAX: jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, device cuda:0

Times are the median over the rounds of each round's median, in ms, results left on the device, every repetition ending in a full device synchronisation. `exact` = exact f32 (no TF32); `tf32` = TF32 matrix products where the framework has them. The two variants are never mixed. Ratio = framework time / luma time (above 1: luma faster).

| case | precision | luma | Burn (CUDA) | Burn (wgpu) | CuPy | JAX | Burn (CUDA) / luma | Burn (wgpu) / luma | CuPy / luma | JAX / luma |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `saxpy_4m` | exact | 0.1482 | 0.1720 | 0.2150 | 0.2499 | 0.1878 | 1.16 | 1.45 | 1.69 | 1.27 |
| `saxpy_64m` | exact | 2.275 | 2.336 | 2.608 | 3.768 | 2.651 | 1.03 | 1.15 | 1.66 | 1.17 |
| `ewchain_4m` | exact | 0.1522 | 0.1919 | 0.2391 | 1.841 | 0.1887 | 1.26 | 1.57 | 12.10 | 1.24 |
| `ewchain_64m` | exact | 2.277 | 2.315 | 2.670 | 28.36 | 2.634 | 1.02 | 1.17 | 12.46 | 1.16 |
| `sum_4096` | exact | 0.1904 | 0.2158 | 0.2863 | 0.1932 | 0.2257 | 1.13 | 1.50 | 1.01 | 1.19 |
| `softmax_4096` | exact | 0.7520 | 1.216 | 1.488 | 1.506 | 0.4922 | 1.62 | 1.98 | 2.00 | 0.65 |
| `layernorm_4096` | exact | 0.7570 | 1.034 | 1.337 | 1.518 | 0.4932 | 1.37 | 1.77 | 2.00 | 0.65 |
| `matmul_1024` | exact | 0.3009 | FAILED agreement | 0.5485 | 0.2928 | 0.3446 | - | 1.82 | 0.97 | 1.15 |
| `matmul_1024` | tf32 | 0.1989 | 0.2237 | 0.5344 | 0.1857 | 0.2027 | 1.12 | 2.69 | 0.93 | 1.02 |
| `matmul_4096` | exact | 15.19 | FAILED agreement | 23.08 | 16.87 | 13.14 | - | 1.52 | 1.11 | 0.86 |
| `matmul_4096` | tf32 | 9.231 | 14.07 | 22.99 | 7.987 | 8.720 | 1.52 | 2.49 | 0.87 | 0.94 |
| `matmul_1001` | exact | 0.3175 | FAILED agreement | 0.7127 | 0.2816 | 0.3158 | - | 2.24 | 0.89 | 0.99 |
| `matmul_1001` | tf32 | 0.2699 | 0.5806 | 0.6782 | 0.2030 | 0.2207 | 2.15 | 2.51 | 0.75 | 0.82 |
| `bmm_4096x32` | exact | 0.1473 | FAILED agreement | 0.5300 | 0.6048 | 0.1836 | - | 3.60 | 4.10 | 1.25 |
| `bmm_4096x32` | tf32 | 0.1475 | 0.1783 | 0.5468 | 0.6152 | 0.1883 | 1.21 | 3.71 | 4.17 | 1.28 |
| `mlp_step` | exact | 0.2633 | FAILED agreement | 1.597 | 0.5899 | 0.2445 | - | 6.07 | 2.24 | 0.93 |
| `mlp_step` | tf32 | 0.2058 | 0.5224 | 1.488 | 0.5796 | 0.1902 | 2.54 | 7.23 | 2.82 | 0.92 |
| `einsum_attn` | exact | 22.16 | FAILED agreement | 0.7754 | 0.4272 | 0.4341 | - | 0.03 | 0.02 | 0.02 |
| `einsum_attn` | tf32 | 22.15 | 0.4084 | 0.7794 | 0.4346 | 0.2978 | 0.02 | 0.04 | 0.02 | 0.01 |
| `sort_10m` | exact | 1.272 | 627.2 | 656.0 | 1.345 | 2.564 | 493.16 | 515.81 | 1.06 | 2.02 |
| `cumsum_10m` | exact | 0.3552 | 49700.6 | 46675.5 | 0.4648 | 0.4935 | 139933.08 | 131415.88 | 1.31 | 1.39 |
| `fft_4m` | exact | 0.5332 | skipped | skipped | 0.5954 | 0.6761 | - | - | 1.12 | 1.27 |
| `fft2_4096` | exact | 2.862 | skipped | skipped | 2.617 | 2.965 | - | - | 0.91 | 1.04 |
| `conv2d_5x5_4096` | exact | 0.4318 | 2.753 | 3.854 | 1.290 | 1.653 | 6.38 | 8.92 | 2.99 | 3.83 |
| `heat_2048` | exact | 38.10 | 1511.1 | 1516.6 | 1306.2 | 195.9 | 39.66 | 39.80 | 34.28 | 5.14 |
| `cholesky_solve_2048` | exact | 2.149 | skipped | skipped | 3.586 | 2.184 | - | - | 1.67 | 1.02 |

## Summary (framework / luma)

| framework | rows compared | geomean | luma wins (>1.03) | ties | luma losses (<0.97) |
|---|---:|---:|---:|---:|---:|
| Burn (CUDA) | 17 | 3.95 | 14 | 2 | 1 |
| Burn (wgpu) | 23 | 3.85 | 21 | 0 | 2 |
| CuPy | 26 | 1.42 | 17 | 2 | 7 |
| JAX | 26 | 0.86 | 14 | 3 | 9 |

Losses of luma: JAX `einsum_attn` (tf32) 0.01; Burn (CUDA) `einsum_attn` (tf32) 0.02; CuPy `einsum_attn` (exact) 0.02; JAX `einsum_attn` (exact) 0.02; CuPy `einsum_attn` (tf32) 0.02; Burn (wgpu) `einsum_attn` (exact) 0.03; Burn (wgpu) `einsum_attn` (tf32) 0.04; JAX `layernorm_4096` (exact) 0.65; JAX `softmax_4096` (exact) 0.65; CuPy `matmul_1001` (tf32) 0.75; JAX `matmul_1001` (tf32) 0.82; JAX `matmul_4096` (exact) 0.86; CuPy `matmul_4096` (tf32) 0.87; CuPy `matmul_1001` (exact) 0.89; CuPy `fft2_4096` (exact) 0.91; JAX `mlp_step` (tf32) 0.92; JAX `mlp_step` (exact) 0.93; CuPy `matmul_1024` (tf32) 0.93; JAX `matmul_4096` (tf32) 0.94

## First call (compile and warm-up included), ms

The first call of the case in a fresh process; for JAX it contains the `jit` compile, for luma the kernel build.

| case | precision | luma | Burn (CUDA) | Burn (wgpu) | CuPy | JAX |
|---|---|---:|---:|---:|---:|---:|
| `saxpy_4m` | exact | 0.8070 | 20.57 | 13.01 | 17.55 | 25.76 |
| `saxpy_64m` | exact | 2.968 | 47.33 | 117.0 | 3.965 | 23.08 |
| `ewchain_4m` | exact | 0.7480 | 45.01 | 10.98 | 2.902 | 58.78 |
| `ewchain_64m` | exact | 2.670 | 46.66 | 106.7 | 28.56 | 61.16 |
| `sum_4096` | exact | 1.126 | 1912.2 | 2031.8 | 12.14 | 76.41 |
| `softmax_4096` | exact | 2.390 | 63.30 | 22.91 | 2.138 | 96.57 |
| `layernorm_4096` | exact | 2.191 | 580.6 | 626.8 | 1.978 | 66.52 |
| `matmul_1024` | exact | 1.083 | - | 1235.9 | 29.19 | 3737.9 |
| `matmul_1024` | tf32 | 1.181 | 3553.9 | 2646.7 | 27.66 | 947.6 |
| `matmul_4096` | exact | 10.90 | - | 3721.9 | 12.00 | 5675.4 |
| `matmul_4096` | tf32 | 8.292 | 2547.9 | 4311.1 | 6.976 | 2164.6 |
| `matmul_1001` | exact | 2.546 | - | 2263.4 | 0.3841 | 3870.1 |
| `matmul_1001` | tf32 | 1.989 | 121.9 | 2236.3 | 0.3505 | 838.1 |
| `bmm_4096x32` | exact | 1.459 | - | 1697.0 | 1.024 | 266.3 |
| `bmm_4096x32` | tf32 | 1.614 | 1271.4 | 1645.4 | 1.859 | 159.6 |
| `mlp_step` | exact | 16.81 | - | 11926.8 | 8.925 | 14527.2 |
| `mlp_step` | tf32 | 19.34 | 17963.2 | 11251.3 | 32.38 | 4788.8 |
| `einsum_attn` | exact | 25.77 | - | 1632.2 | 0.9569 | 1263.2 |
| `einsum_attn` | tf32 | 25.87 | 603.8 | 2193.3 | 0.9754 | 552.0 |
| `sort_10m` | exact | 50.91 | 643.1 | 626.4 | 34.59 | 43.07 |
| `cumsum_10m` | exact | 2.244 | 49538.2 | 46897.9 | 13.86 | 62.92 |
| `fft_4m` | exact | 25.53 | - | - | 21.26 | 28.81 |
| `fft2_4096` | exact | 28.32 | - | - | 3.153 | 22.63 |
| `conv2d_5x5_4096` | exact | 2.189 | 1780.3 | 2888.1 | 2.724 | 1638.1 |
| `heat_2048` | exact | 41.84 | 1665.1 | 1708.0 | 1307.7 | 249.4 |
| `cholesky_solve_2048` | exact | 25.53 | - | - | 60.85 | 119.3 |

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
