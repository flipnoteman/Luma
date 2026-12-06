# xcompare: luma (wgpu) against Burn (wgpu) on NVIDIA GeForce RTX 3080 Laptop GPU

* date: 2026-12-06 11:47:01 CST   commit: `daffd744` (not rerun at `8e0d57d2`: the later commits add memory-safety guards and the GEMM short-K tile fix)   luma 0.6.0   cases: `cases.toml`   rounds: 3
* GPU: NVIDIA GeForce RTX 3080 Laptop GPU, driver 615.78.08; CUDA ?; at start: SM clock 1785 MHz (max 2100 MHz), memory clock 5501 MHz, load 1 %, 53 C, memory used 994 MiB
* luma: backend Wgpu, cpu False, luma 0.6.0
* Burn (wgpu): backend wgpu, burn 0.22.1, cubecl 0.11.4

Times are the median over the rounds of each round's median, in ms, results left on the device, every repetition ending in a full device synchronisation. `exact` = exact f32 (no TF32); `tf32` = TF32 matrix products where the framework has them. The two variants are never mixed. Ratio = framework time / luma time (above 1: luma faster).

| case | precision | luma | Burn (wgpu) | Burn (wgpu) / luma |
|---|---|---:|---:|---:|
| `saxpy_4m` | exact | 0.1771 | 0.2152 | 1.22 |
| `saxpy_64m` | exact | 2.305 | 2.602 | 1.13 |
| `ewchain_4m` | exact | 0.1820 | 0.2400 | 1.32 |
| `ewchain_64m` | exact | 2.314 | 2.713 | 1.17 |
| `sum_4096` | exact | 0.2299 | 0.6014 | 2.62 |
| `softmax_4096` | exact | 0.8689 | 1.517 | 1.75 |
| `layernorm_4096` | exact | 0.8721 | 1.330 | 1.53 |
| `matmul_1024` | exact | 0.3564 | 0.5380 | 1.51 |
| `matmul_1024` | tf32 | 0.3430 | 0.9357 | 2.73 |
| `matmul_4096` | exact | 16.88 | 23.35 | 1.38 |
| `matmul_4096` | tf32 | 16.46 | 23.27 | 1.41 |
| `matmul_1001` | exact | 0.3968 | 2.538 | 6.40 |
| `matmul_1001` | tf32 | 0.3632 | 2.270 | 6.25 |
| `bmm_4096x32` | exact | 0.1819 | 0.5530 | 3.04 |
| `bmm_4096x32` | tf32 | 0.1738 | 0.6594 | 3.79 |
| `mlp_step` | exact | 0.5712 | 1.821 | 3.19 |
| `mlp_step` | tf32 | 0.5775 | 2.022 | 3.50 |
| `einsum_attn` | exact | 0.5469 | 0.7865 | 1.44 |
| `einsum_attn` | tf32 | 0.5297 | 0.9892 | 1.87 |
| `sort_10m` | exact | 1.682 | 616.1 | 366.33 |
| `cumsum_10m` | exact | 0.3872 | 46529.1 | 120161.65 |
| `fft_4m` | exact | 0.6011 | skipped | - |
| `fft2_4096` | exact | 2.152 | skipped | - |
| `conv2d_5x5_4096` | exact | 0.5017 | 3.974 | 7.92 |
| `heat_2048` | exact | 39.76 | 1524.8 | 38.35 |
| `cholesky_solve_2048` | exact | 7.603 | skipped | - |

## Summary (framework / luma)

| framework | rows compared | geomean | luma wins (>1.03) | ties | luma losses (<0.97) |
|---|---:|---:|---:|---:|---:|
| Burn (wgpu) | 23 | 5.13 | 23 | 0 | 0 |

## First call (compile and warm-up included), ms

The first call of the case in a fresh process; for JAX it contains the `jit` compile, for luma the kernel build.

| case | precision | luma | Burn (wgpu) |
|---|---|---:|---:|
| `saxpy_4m` | exact | 6.601 | 14.07 |
| `saxpy_64m` | exact | 7.662 | 116.9 |
| `ewchain_4m` | exact | 1.732 | 11.55 |
| `ewchain_64m` | exact | 3.523 | 106.2 |
| `sum_4096` | exact | 3.736 | 2375.6 |
| `softmax_4096` | exact | 7.905 | 21.88 |
| `layernorm_4096` | exact | 5.631 | 627.6 |
| `matmul_1024` | exact | 3.016 | 1561.4 |
| `matmul_1024` | tf32 | 7.597 | 2983.5 |
| `matmul_4096` | exact | 14.05 | 3696.3 |
| `matmul_4096` | tf32 | 13.94 | 4339.7 |
| `matmul_1001` | exact | 4.025 | 2168.4 |
| `matmul_1001` | tf32 | 4.079 | 2188.8 |
| `bmm_4096x32` | exact | 2.345 | 1854.5 |
| `bmm_4096x32` | tf32 | 3.371 | 2022.1 |
| `mlp_step` | exact | 37.51 | 11904.1 |
| `mlp_step` | tf32 | 39.35 | 11406.0 |
| `einsum_attn` | exact | 4.449 | 1754.2 |
| `einsum_attn` | tf32 | 4.436 | 2208.6 |
| `sort_10m` | exact | 45.84 | 621.4 |
| `cumsum_10m` | exact | 4.536 | 46897.5 |
| `fft_4m` | exact | 25.87 | - |
| `fft2_4096` | exact | 32.15 | - |
| `conv2d_5x5_4096` | exact | 4.417 | 2877.4 |
| `heat_2048` | exact | 42.67 | 1724.8 |
| `cholesky_solve_2048` | exact | 52.19 | - |

## Not compared

* Burn (wgpu) `cholesky_solve_2048` (exact): skipped, no Cholesky / triangular solve in the Burn build used (burn-linalg not enabled)
* Burn (wgpu) `fft2_4096` (exact): skipped, no FFT in the Burn build used (burn-signal not enabled)
* Burn (wgpu) `fft_4m` (exact): skipped, no FFT in the Burn build used (burn-signal not enabled)

## Notes of the runners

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
