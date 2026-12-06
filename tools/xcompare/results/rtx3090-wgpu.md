# xcompare: luma (wgpu) against Burn (wgpu) on NVIDIA GeForce RTX 3090

* date: 2026-12-06 08:02:49 PST   commit: `daffd744` (not rerun at `8e0d57d2`: the later commits add memory-safety guards and the GEMM short-K tile fix)   luma 0.6.0   cases: `cases.toml`   rounds: 3
* GPU: NVIDIA GeForce RTX 3090, driver 620.70.06; CUDA ?; at start: SM clock 1950 MHz (max 2100 MHz), memory clock 9751 MHz, load 1 %, 40.62 C, memory used 2593 MiB
* luma: backend Wgpu, cpu False, luma 0.6.0
* Burn (wgpu): backend wgpu, burn 0.22.1, cubecl 0.11.4

Times are the median over the rounds of each round's median, in ms, results left on the device, every repetition ending in a full device synchronisation. `exact` = exact f32 (no TF32); `tf32` = TF32 matrix products where the framework has them. The two variants are never mixed. Ratio = framework time / luma time (above 1: luma faster).

| case | precision | luma | Burn (wgpu) | Burn (wgpu) / luma |
|---|---|---:|---:|---:|
| `saxpy_4m` | exact | 0.0852 | 0.1092 | 1.28 |
| `saxpy_64m` | exact | 0.9496 | 0.9859 | 1.04 |
| `ewchain_4m` | exact | 0.0877 | 0.1225 | 1.40 |
| `ewchain_64m` | exact | 0.9509 | 1.002 | 1.05 |
| `sum_4096` | exact | 0.1080 | 0.1527 | 1.41 |
| `softmax_4096` | exact | 0.3728 | 0.5870 | 1.57 |
| `layernorm_4096` | exact | 0.3866 | 0.5190 | 1.34 |
| `matmul_1024` | exact | 0.1967 | 0.3368 | 1.71 |
| `matmul_1024` | tf32 | 0.1818 | 0.3635 | 2.00 |
| `matmul_4096` | exact | 7.323 | 12.20 | 1.67 |
| `matmul_4096` | tf32 | 7.319 | 12.04 | 1.64 |
| `matmul_1001` | exact | 0.2068 | 0.3322 | 1.61 |
| `matmul_1001` | tf32 | 0.1997 | 0.3307 | 1.66 |
| `bmm_4096x32` | exact | 0.0975 | 0.2720 | 2.79 |
| `bmm_4096x32` | tf32 | 0.0827 | 0.2830 | 3.42 |
| `mlp_step` | exact | 0.4519 | 1.064 | 2.36 |
| `mlp_step` | tf32 | 0.4349 | 1.068 | 2.46 |
| `einsum_attn` | exact | 0.2525 | 0.3550 | 1.41 |
| `einsum_attn` | tf32 | 0.2526 | 0.3611 | 1.43 |
| `sort_10m` | exact | 0.7783 | 419.0 | 538.37 |
| `cumsum_10m` | exact | 0.1790 | 22211.2 | 124093.68 |
| `fft_4m` | exact | 0.2578 | skipped | - |
| `fft2_4096` | exact | 0.8916 | skipped | - |
| `conv2d_5x5_4096` | exact | 0.2241 | 1.840 | 8.21 |
| `heat_2048` | exact | 18.70 | 655.1 | 35.04 |
| `cholesky_solve_2048` | exact | 6.210 | skipped | - |

## Summary (framework / luma)

| framework | rows compared | geomean | luma wins (>1.03) | ties | luma losses (<0.97) |
|---|---:|---:|---:|---:|---:|
| Burn (wgpu) | 23 | 4.27 | 23 | 0 | 0 |

## First call (compile and warm-up included), ms

The first call of the case in a fresh process; for JAX it contains the `jit` compile, for luma the kernel build.

| case | precision | luma | Burn (wgpu) |
|---|---|---:|---:|
| `saxpy_4m` | exact | 1.156 | 12.74 |
| `saxpy_64m` | exact | 4.586 | 96.14 |
| `ewchain_4m` | exact | 0.8563 | 9.088 |
| `ewchain_64m` | exact | 1.539 | 87.19 |
| `sum_4096` | exact | 0.9298 | 2259.9 |
| `softmax_4096` | exact | 3.206 | 18.18 |
| `layernorm_4096` | exact | 2.207 | 707.6 |
| `matmul_1024` | exact | 1.484 | 882.6 |
| `matmul_1024` | tf32 | 2.198 | 2457.2 |
| `matmul_4096` | exact | 7.444 | 1700.2 |
| `matmul_4096` | tf32 | 7.402 | 2366.3 |
| `matmul_1001` | exact | 2.233 | 356.2 |
| `matmul_1001` | tf32 | 2.287 | 355.7 |
| `bmm_4096x32` | exact | 1.100 | 732.7 |
| `bmm_4096x32` | tf32 | 1.956 | 969.8 |
| `mlp_step` | exact | 17.89 | 5033.9 |
| `mlp_step` | tf32 | 17.24 | 4758.6 |
| `einsum_attn` | exact | 2.183 | 266.5 |
| `einsum_attn` | tf32 | 2.138 | 907.0 |
| `sort_10m` | exact | 25.34 | 430.6 |
| `cumsum_10m` | exact | 1.811 | 22398.0 |
| `fft_4m` | exact | 17.22 | - |
| `fft2_4096` | exact | 20.87 | - |
| `conv2d_5x5_4096` | exact | 2.514 | 1405.9 |
| `heat_2048` | exact | 20.89 | 767.8 |
| `cholesky_solve_2048` | exact | 32.06 | - |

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
