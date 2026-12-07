# luma v0.6.0 (`f952ac53` (matmul rows) / `daffd744` (other rows; later commits only add memory-safety guards and the GEMM tile fixes)) vs ArrayFire 3.10.1: RTX 3080 Laptop

Release refresh (W4-RELEASE 4.1), same method as results/v0.5.2/. Driver/GPU: NVIDIA GeForce RTX 3080 Laptop GPU, driver 615.78.08 (CUDA 13.4 driver API), max SM clock 2100 MHz. Steady state through gpuq in five jobs split by group at the integ commit `daffd744` (cpu-offload; jobs 1-20261206-071531-14661, -13778, -782, -7489, 1-20261206-071532-15531; groups `ew small reduce matmul bmm fft sort scan hist gather stencil filter data bykey sets mlp`, `image compact math sparse accum`, `linalg`, `signal`, `vision`); the `matmul` group rows are replaced by a rerun at `f952ac53` (job 1-20261206-155613-232), which adds the two GEMM tile-plan fixes (8e0d57d2, f952ac53) (the commits between `daffd744` and `f952ac53` otherwise add memory-safety guards to non-GEMM kernels and keep `tools/` out of the crate). Cold job 1-20261206-071532-23587 at `daffd744`. Fresh LUMA_CACHE_DIR per job. ArrayFire 3.10.1 through the Rust arrayfire 3.8.0 bindings; TF32 rows matched with afcu_cublasSetMathMode. The f16 rows compare different accumulation (ArrayFire's f16 gemm accumulates in f16): see their notes. Running the groups in separate jobs makes ArrayFire faster in `signal` and `linalg` than in the single-process 0.5.2 run, so those geomeans are lower without any change in luma. Measured 2026-12-06. Cold first calls of the new GEMM kernels are an accepted known cost (release notes).

Summary (tools/afcompare/summary.py, rows below 0.97 of their ratio in results/v0.5.2/ at the end):


| group | rows | geomean AF/luma | wins | ties | losses |
|---|---:|---:|---:|---:|---:|
| ew | 4 | 1.11 | 2 | 2 | 0 |
| small | 2 | 2.08 | 1 | 0 | 1 |
| reduce | 65 | 2.24 | 52 | 7 | 6 |
| matmul | 25 | 0.91 | 9 | 4 | 12 |
| bmm | 2 | 2.79 | 2 | 0 | 0 |
| fft | 24 | 1.65 | 24 | 0 | 0 |
| sort | 5 | 1.75 | 5 | 0 | 0 |
| scan | 3 | 1.22 | 2 | 1 | 0 |
| hist | 1 | 1.02 | 0 | 1 | 0 |
| gather | 3 | 2.35 | 2 | 1 | 0 |
| stencil | 3 | 2.06 | 3 | 0 | 0 |
| filter | 3 | 2.25 | 2 | 1 | 0 |
| data | 17 | 1.31 | 8 | 6 | 3 |
| bykey | 8 | 1.28 | 7 | 1 | 0 |
| sets | 5 | 1.15 | 4 | 1 | 0 |
| mlp | 2 | 1.05 | 1 | 1 | 0 |
| image | 61 | 1.92 | 54 | 7 | 0 |
| compact | 7 | 2.34 | 4 | 2 | 1 |
| math | 25 | 1.00 | 1 | 23 | 1 |
| sparse | 19 | 1.94 | 18 | 1 | 0 |
| accum | 5 | 1.02 | 1 | 0 | 4 |
| linalg | 51 | 9.26 | 27 | 4 | 20 |
| linalg_svd | 30 | 3.17 | 21 | 0 | 9 |
| signal_approx | 23 | 1.03 | 9 | 14 | 0 |
| signal_image | 19 | 1.74 | 16 | 3 | 0 |
| signal_fir | 13 | 2.46 | 13 | 0 | 0 |
| signal_iir | 6 | 750.75 | 6 | 0 | 0 |
| vision-fast | 6 | 1.45 | 6 | 0 | 0 |
| vision-homography | 4 | 8.81 | 4 | 0 | 0 |
| vision corners | 20 | 7.26 | 20 | 0 | 0 |
| vision/matching | 41 | 10.01 | 41 | 0 | 0 |
| vision-edges | 14 | 5.72 | 14 | 0 | 0 |
| vision/regions | 37 | 7.62 | 37 | 0 | 0 |
| vision descriptors | 8 | 3.67 | 8 | 0 | 0 |
| all | 561 | 2.96 | 424 | 80 | 57 |

Losses (AF/luma < 0.97):
- 2b launch overhead: 64 tiny ops, eval each op [4096]: 0.82
- 3 reduce sum [1M]: 0.94
- 3 reduce max [1M]: 0.94
- 3 reduce sum [100M]: 0.97
- 3 reduce max [100M]: 0.97
- 3 reduce prod [1M]: 0.93
- 3 reduce prod [100M]: 0.97
- 4 matmul f32 [square 1024] [1024 x 1024 x 1024]: 0.93
- 4 matmul f32 [square 8192] [8192 x 8192 x 8192]: 0.95
- 4 matmul f32 [dense] [256 x 1024 x 1024]: 0.81
- 4 matmul TF32 [dense] [256 x 1024 x 1024]: 0.83
- 4 matmul f32 [attention P.V] [2048 x 2048 x 64]: 0.71
- 4 matmul f32 [odd 1001] [1001 x 1001 x 1001]: 0.88
- 4 matmul TF32 [odd 1001] [1001 x 1001 x 1001]: 0.86
- 4 matmul f32 [odd 4097] [4097 x 4097 x 4097]: 0.93
- 4 matmul TF32 [odd 4097] [4097 x 4097 x 4097]: 0.87
- 4 matmul f16 [square 1024] [1024 x 1024 x 1024]: 0.51
- 4 matmul f16 [square 4096] [4096 x 4096 x 4096]: 0.43
- 4 matmul f16 [odd 1001] [1001 x 1001 x 1001]: 0.55
- 21 diag extract (k = 100) [[8192,8192] -> 8092]: 0.89
- 21b diag extract (k = 0) [[8192,8192] -> 8192]: 0.87
- 21c diag extract (batch of 16) [[1024,1024,16] -> [1024,1,16]]: 0.90
- 16 upload s16 (host to device) [1024 x 32768 (32M elements)]: 0.80
- 7 math fused chain asinh(erf(x)) * 2 + sigmoid(x) [16M]: 0.93
- A2 accumulate feature covariance matrix [32 batches of 1024 x 512 (512 x 512 matrix)]: 0.77
- A2b accumulate feature covariance matrix (4096 features) [32 batches of 256 x 4096 (4096 x 4096 matrix)]: 0.83
- A3 accumulate histogram [32 batches of 1M f32 in [0,1), 64 bins]: 0.75
- A4 accumulate top-k with indices [32 batches of 1M f32, k = 100]: 0.67
- cholprobe f32 [256x256]: 0.68
- cholprobe f32 [512x512]: 0.57
- cholesky f32 [256x256]: 0.68
- cholesky f32 [1024x1024]: 0.54
- solve SPD f32 [256x256, 1 rhs]: 0.76
- solve SPD f32 [1024x1024, 1 rhs]: 0.65
- lu f32 [256x256 near identity]: 0.85
- lu f32 [1024x1024 random]: 0.88
- lu f32 [1024x1024 near identity]: 0.89
- lu f32 [4096x4096 random]: 0.95
- lu f32 [4096x4096 near identity]: 0.89
- solve general f32 [256x256, 1 rhs]: 0.91
- solve general f32 [1024x1024, 1 rhs]: 0.93
- solve general f32 [4096x4096, 1 rhs]: 0.91
- inverse f32 [256x256]: 0.83
- det f32 [256x256]: 0.85
- inverse f32 [1024x1024]: 0.90
- det f32 [1024x1024]: 0.89
- det f32 [4096x4096]: 0.89
- qr f32 [4096x4096]: 0.81
- rank f32 [64x64, rank 32]: 0.37
- rank_tol(4e-3) f32 [64x64, rank 32]: 0.37
- rank f32 [128x128, rank 64]: 0.27
- rank f32 [256x256, rank 128]: 0.11
- rank_tol(4e-3) f32 [256x256, rank 128]: 0.61
- rank f32 [1024x1024, rank 512]: 0.07
- rank_tol(4e-3) f32 [1024x1024, rank 512]: 0.54
- rank f32 [4096x4096, rank 2048]: 0.02
- rank_tol(4e-3) f32 [4096x4096, rank 2048]: 0.68

Rows below 0.97 of their previous ratio:
- 1 ew chain, 8 fused ops [1M]: 1.21 -> 1.15
- 1 ew chain, 32 fused ops [16M]: 1.39 -> 1.30
- 4 matmul f32 [square 1024] [1024 x 1024 x 1024]: 0.98 -> 0.93
- 4 matmul f32 [attention Q.K^T] [2048 x 64 x 2048]: 1.08 -> 1.04


### NVIDIA GeForce RTX 3080 Laptop GPU - luma vs ArrayFire

Steady-state per-call time, median of the timed repetitions of an interleaved (ABBA) run; ratio = AF / luma (> 1: luma faster).

| case | size | luma ms | ArrayFire ms | ratio (AF/luma) | results agree? | note |
|---|---|---:|---:|---:|---|---|
| 1 ew chain, 8 fused ops | 1M | 0.0331 | 0.0381 | 1.15 | yes (max Δ 6.7e-7) | luma: 1 launches, 0.027 ms GPU |
| 1 ew chain, 8 fused ops | 16M | 0.3680 | 0.3723 | 1.01 | yes (max Δ 6.7e-7) | luma: 1 launches, 0.361 ms GPU |
| 1 ew chain, 8 fused ops | 64M | 1.474 | 1.475 | 1.00 | yes (max Δ 6.7e-7) | luma: 1 launches, 1.432 ms GPU |
| 1 ew chain, 32 fused ops | 16M | 0.3688 | 0.4797 | 1.30 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.356 ms GPU |
| 2 launch overhead: 64 tiny ops, one eval | 4096 | 0.0236 | 0.1248 | 5.30 | yes (max Δ 2.4e-7) | chain built and evaluated every call; includes host-side graph building; luma: 1 launches, 0.003 ms GPU |
| 2b launch overhead: 64 tiny ops, eval each op | 4096 | 0.2631 | 0.2157 | 0.82 | yes (max Δ 2.4e-7) | extra: one eval per op on both sides; AF launches each, luma postpones and fuses evals while the GPU is busy (documented Array::eval behaviour); luma: 40 launches, 0.141 ms GPU |
| 3 reduce sum | 1M | 0.0215 | 0.0202 | 0.94 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.9e-3; AF vs f64 ref max Δ 4.9e-3 | device-side 1-element result, no host copy; luma: 1 launches, 0.016 ms GPU |
| 3 reduce max | 1M | 0.0217 | 0.0203 | 0.94 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.017 ms GPU |
| 3 reduce sum | 100M | 1.125 | 1.088 | 0.97 | yes (max Δ 4.0e0); luma vs f64 ref max Δ 2.0e0; AF vs f64 ref max Δ 2.0e0 | device-side 1-element result, no host copy; luma: 1 launches, 1.082 ms GPU |
| 3 reduce max | 100M | 1.126 | 1.089 | 0.97 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 1.083 ms GPU |
| 3 reduce sum along axis 0 (contiguous lines) | 4096 x 4096 | 0.1908 | 0.1879 | 0.98 | yes (max Δ 4.9e-4); luma vs f64 ref max Δ 3.0e-4 | luma: 1 launches, 0.190 ms GPU |
| 3 reduce sum along axis 1 (strided) | 4096 x 4096 | 0.1958 | 0.2018 | 1.03 | yes (max Δ 7.3e-4); luma vs f64 ref max Δ 5.2e-4 | luma: 2 launches, 0.197 ms GPU |
| 3 mean + var (describe-like) | 1M x 32 (per feature) | 0.3849 | 1.800 | 4.68 | yes (max Δ 1.8e-7); yes (max Δ 9.7e-8) | population variance; both results evaluated together; luma: 5 launches, 0.726 ms GPU |
| 3 reduce prod | 1M | 0.0217 | 0.0203 | 0.93 | yes (max Δ 1.8e-7); luma vs f64 ref max Δ 1.2e-8; AF vs f64 ref max Δ 1.7e-7 | device-side 1-element result; luma: 1 launches, 0.017 ms GPU |
| 3 reduce mean | 1M | 0.0218 | 0.0260 | 1.20 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 1.7e-8 | device-side 1-element result; luma: 1 launches, 0.018 ms GPU |
| 3 reduce weighted mean | 1M | 0.0390 | 0.0396 | 1.01 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 2.1e-8 | device-side 1-element result; luma: 2 launches, 0.033 ms GPU |
| 3 reduce var (population) | 1M | 0.0297 | 0.0588 | 1.98 | yes (max Δ 1.5e-8); luma vs f64 ref max Δ 1.3e-8 | device-side 1-element result; luma: 2 launches, 0.023 ms GPU |
| 3 reduce stdev (population) | 1M | 0.0296 | 0.0971 | 3.28 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.8e-9 | device-side 1-element result; luma: 2 launches, 0.023 ms GPU |
| 3 reduce var (sample) | 1M | 0.0301 | 0.0589 | 1.96 | yes (max Δ 1.5e-8); luma vs f64 ref max Δ 1.1e-8 | device-side 1-element result; luma: 2 launches, 0.024 ms GPU |
| 3 reduce stdev (sample) | 1M | 0.0297 | 0.0971 | 3.27 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 9.4e-9 | device-side 1-element result; luma: 2 launches, 0.024 ms GPU |
| 3 reduce meanvar | 1M | 0.0305 | 0.0591 | 1.94 | yes (max Δ 0.0e0); yes (max Δ 1.5e-8) | population variance; both results evaluated together; luma: 2 launches, 0.024 ms GPU |
| 3 reduce weighted meanvar (population) | 1M | 0.0566 | 0.0875 | 1.55 | yes (max Δ 6.0e-8); yes (max Δ 5.1e-5) | both results evaluated together; luma: 2 launches, 0.038 ms GPU |
| 3 reduce weighted meanvar (sample) | 1M | 0.0568 | 0.0875 | 1.54 | yes (max Δ 6.0e-8); yes (max Δ 5.1e-5) | both results evaluated together; luma: 2 launches, 0.038 ms GPU |
| 3 reduce cov (sample) | 1M | 0.0536 | 0.1149 | 2.14 | yes (max Δ 2.4e-9); luma vs f64 ref max Δ 2.4e-9 | device-side 1-element result; of independent data (value near 0); luma: 2 launches, 0.038 ms GPU |
| 3 reduce corrcoef | 1M | 0.0682 | 0.2043 | 3.00 | yes (max Δ 6.0e-8); luma vs f64 ref max Δ 9.4e-8 | result read back to the host on both sides; luma: 2 launches, 0.040 ms GPU |
| 3 reduce prod | 100M | 1.125 | 1.087 | 0.97 | yes (max Δ 4.3e-18); luma vs f64 ref max Δ 7.9e-18; AF vs f64 ref max Δ 3.5e-18 | device-side 1-element result; luma: 1 launches, 1.082 ms GPU |
| 3 reduce mean | 100M | 1.127 | 1.136 | 1.01 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 3.3e-8 | device-side 1-element result; luma: 1 launches, 1.086 ms GPU |
| 3 reduce weighted mean | 100M | 2.169 | 2.211 | 1.02 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 1.6e-8 | device-side 1-element result; luma: 2 launches, 2.159 ms GPU |
| 3 reduce var (population) | 100M | 1.098 | 4.452 | 4.05 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 1.2e-9 | device-side 1-element result; luma: 2 launches, 1.090 ms GPU |
| 3 reduce stdev (population) | 100M | 1.096 | 7.363 | 6.72 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 1.9e-8 | device-side 1-element result; luma: 2 launches, 1.089 ms GPU |
| 3 reduce var (sample) | 100M | 1.097 | 4.449 | 4.05 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 2.0e-9 | device-side 1-element result; luma: 2 launches, 1.089 ms GPU |
| 3 reduce stdev (sample) | 100M | 1.096 | 7.344 | 6.70 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 2.1e-8 | device-side 1-element result; luma: 2 launches, 1.088 ms GPU |
| 3 reduce meanvar | 100M | 1.100 | 4.451 | 4.05 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | population variance; both results evaluated together; luma: 2 launches, 1.089 ms GPU |
| 3 reduce weighted meanvar (population) | 100M | 2.197 | 6.607 | 3.01 | yes (max Δ 3.0e-8); yes (max Δ 2.1e-6) | both results evaluated together; luma: 2 launches, 2.160 ms GPU |
| 3 reduce weighted meanvar (sample) | 100M | 2.200 | 6.608 | 3.00 | yes (max Δ 3.0e-8); yes (max Δ 2.1e-6) | both results evaluated together; luma: 2 launches, 2.160 ms GPU |
| 3 reduce cov (sample) | 100M | 2.182 | 6.694 | 3.07 | yes (max Δ 6.9e-9); luma vs f64 ref max Δ 6.8e-9 | device-side 1-element result; of independent data (value near 0); luma: 2 launches, 2.158 ms GPU |
| 3 reduce corrcoef | 100M | 2.190 | 13.25 | 6.05 | yes (max Δ 3.0e-7); luma vs f64 ref max Δ 8.8e-8 | result read back to the host on both sides; luma: 2 launches, 2.166 ms GPU |
| 3 reduce prod along axis 0 (contiguous lines) | 4096 x 4096 | 0.1906 | 0.1877 | 0.98 | yes (max Δ 2.0e-3); luma vs f64 ref max Δ 1.6e-8 | luma: 1 launches, 0.193 ms GPU |
| 3 reduce mean along axis 0 (contiguous lines) | 4096 x 4096 | 0.1918 | 0.1986 | 1.04 | yes (max Δ 2.4e-7) | luma: 2 launches, 0.190 ms GPU |
| 3 reduce weighted mean along axis 0 (contiguous lines) | 4096 x 4096 | 0.3792 | 0.3795 | 1.00 | yes (max Δ 3.6e-7); luma vs f64 ref max Δ 1.0e-7 | luma: 3 launches, 0.556 ms GPU |
| 3 reduce var (population) along axis 0 (contiguous lines) | 4096 x 4096 | 0.1987 | 0.7588 | 3.82 | yes (max Δ 2.3e-9); luma vs f64 ref max Δ 8.2e-10 | luma: 2 launches, 0.194 ms GPU |
| 3 reduce stdev (population) along axis 0 (contiguous lines) | 4096 x 4096 | 0.1985 | 1.133 | 5.70 | yes (max Δ 2.2e-8) | luma: 2 launches, 0.194 ms GPU |
| 3 reduce var (sample) along axis 0 (contiguous lines) | 4096 x 4096 | 0.1991 | 0.7602 | 3.82 | yes (max Δ 2.3e-9); luma vs f64 ref max Δ 1.1e-9 | luma: 2 launches, 0.194 ms GPU |
| 3 reduce stdev (sample) along axis 0 (contiguous lines) | 4096 x 4096 | 0.1985 | 1.132 | 5.70 | yes (max Δ 2.2e-8) | luma: 2 launches, 0.193 ms GPU |
| 3 reduce meanvar along axis 0 (contiguous lines) | 4096 x 4096 | 0.1998 | 0.7574 | 3.79 | yes (max Δ 1.2e-7); yes (max Δ 2.3e-9) | population variance; both results evaluated together; luma: 2 launches, 0.194 ms GPU |
| 3 reduce prod along axis 1 (strided) | 4096 x 4096 | 0.1957 | 0.2017 | 1.03 | yes (max Δ 4.9e-4); luma vs f64 ref max Δ 1.6e-11 | luma: 2 launches, 0.199 ms GPU |
| 3 reduce mean along axis 1 (strided) | 4096 x 4096 | 0.1974 | 0.2106 | 1.07 | yes (max Δ 3.6e-7) | luma: 3 launches, 0.197 ms GPU |
| 3 reduce weighted mean along axis 1 (strided) | 4096 x 4096 | 0.3914 | 0.3969 | 1.01 | yes (max Δ 4.8e-7); luma vs f64 ref max Δ 2.1e-7 | luma: 5 launches, 0.574 ms GPU |
| 3 reduce var (population) along axis 1 (strided) | 4096 x 4096 | 0.2036 | 0.7875 | 3.87 | yes (max Δ 6.3e-9); luma vs f64 ref max Δ 1.0e-9 | luma: 3 launches, 0.201 ms GPU |
| 3 reduce stdev (population) along axis 1 (strided) | 4096 x 4096 | 0.2034 | 1.166 | 5.74 | yes (max Δ 5.6e-8) | luma: 3 launches, 0.199 ms GPU |
| 3 reduce var (sample) along axis 1 (strided) | 4096 x 4096 | 0.2045 | 0.7888 | 3.86 | yes (max Δ 6.3e-9); luma vs f64 ref max Δ 1.3e-9 | luma: 3 launches, 0.202 ms GPU |
| 3 reduce stdev (sample) along axis 1 (strided) | 4096 x 4096 | 0.2043 | 1.167 | 5.71 | yes (max Δ 5.6e-8) | luma: 3 launches, 0.200 ms GPU |
| 3 reduce meanvar along axis 1 (strided) | 4096 x 4096 | 0.2048 | 0.7884 | 3.85 | yes (max Δ 1.2e-7); yes (max Δ 6.3e-9) | population variance; both results evaluated together; luma: 3 launches, 0.200 ms GPU |
| 3 reduce count along dim 0 (contiguous lines) | 4096 x 4096 bool | 0.0513 | 0.0608 | 1.18 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; both give u32; luma: 1 launches, 0.047 ms GPU |
| 3 reduce allTrue along dim 0 (contiguous lines) | 4096 x 4096 bool | 0.0563 | 0.0620 | 1.10 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 2 launches, 0.053 ms GPU |
| 3 reduce anyTrue along dim 0 (contiguous lines) | 4096 x 4096 bool | 0.0559 | 0.0639 | 1.14 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 2 launches, 0.053 ms GPU |
| 3 reduce count of (x > c) along dim 0 (contiguous lines) | 4096 x 4096 f32 | 0.1917 | 0.2972 | 1.55 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | the comparison is fused into luma's reduction; ArrayFire evaluates it first; luma: 1 launches, 0.186 ms GPU |
| 3 reduce count along dim 1 (strided) | 4096 x 4096 bool | 0.0421 | 0.1084 | 2.58 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; both give u32; luma: 2 launches, 0.040 ms GPU |
| 3 reduce allTrue along dim 1 (strided) | 4096 x 4096 bool | 0.0445 | 0.1063 | 2.39 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 3 launches, 0.042 ms GPU |
| 3 reduce anyTrue along dim 1 (strided) | 4096 x 4096 bool | 0.0447 | 0.1088 | 2.43 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 3 launches, 0.045 ms GPU |
| 3 reduce count of (x > c) along dim 1 (strided) | 4096 x 4096 f32 | 0.1960 | 0.3495 | 1.78 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | the comparison is fused into luma's reduction; ArrayFire evaluates it first; luma: 2 launches, 0.191 ms GPU |
| 3 reduce count (whole array) | 16M bool | 0.0160 | 0.0600 | 3.76 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 2 launches, 0.015 ms GPU |
| 3 reduce allTrue (whole array) | 16M bool | 0.0159 | 0.0598 | 3.75 | luma false / AF false | evaluated bool input; luma: 2 launches, 0.014 ms GPU |
| 3 reduce anyTrue (whole array) | 16M bool | 0.0162 | 0.0609 | 3.75 | luma true / AF true | evaluated bool input; luma: 2 launches, 0.014 ms GPU |
| 3 reduce norm L1 | 100M | 1.095 | 3.321 | 3.03 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 2.0e0 | result read back to the host on both sides; luma: 1 launches, 1.084 ms GPU |
| 3 reduce norm L2 | 100M | 1.094 | 3.324 | 3.04 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 8.4e-5 | result read back to the host on both sides; luma: 1 launches, 1.084 ms GPU |
| 3 reduce norm Linf | 100M | 1.105 | 3.323 | 3.01 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 0.0e0 | result read back to the host on both sides; luma: 2 launches, 1.088 ms GPU |
| 3 reduce norm Lp (p = 3) | 100M | 1.167 | 3.323 | 2.85 | yes (max Δ 1.2e-4); luma vs f64 ref max Δ 1.3e-4 | result read back to the host on both sides; luma: 2 launches, 1.155 ms GPU |
| 3 reduce norm matrix 1-norm | 4096 x 4096 | 0.2121 | 0.5768 | 2.72 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.6e-5 | result read back to the host on both sides; luma: 5 launches, 0.212 ms GPU |
| 3 reduce norm matrix inf-norm | 4096 x 4096 | 0.2170 | 0.5904 | 2.72 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 8.6e-5 | result read back to the host on both sides; luma: 6 launches, 0.220 ms GPU |
| 3 reduce norm Frobenius | 4096 x 4096 | 0.1987 | 0.5777 | 2.91 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 1.1e-4 | result read back to the host on both sides; luma: 1 launches, 0.189 ms GPU |
| 4 matmul f32 [square 1024] | 1024 x 1024 x 1024 | 0.2999 | 0.2803 | 0.93 | yes (max Δ 6.9e-5); luma within 5e-4 of f64 on 24 samples; AF within 5e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.278 ms GPU; 7.2 TFLOP/s luma, 7.7 AF |
| 4 matmul TF32 [square 1024] | 1024 x 1024 x 1024 | 0.1773 | 0.1851 | 1.04 | yes (max Δ 1.6e-2); luma within 3e-2 of f64 on 24 samples; AF within 3e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.174 ms GPU; 12.1 TFLOP/s luma, 11.6 AF |
| 4 matmul f32 [square 4096] | 4096 x 4096 x 4096 | 14.57 | 15.86 | 1.09 | yes (max Δ 4.3e-4); luma within 1e-3 of f64 on 24 samples; AF within 1e-3 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 13.933 ms GPU; 9.4 TFLOP/s luma, 8.7 AF |
| 4 matmul TF32 [square 4096] | 4096 x 4096 x 4096 | 8.379 | 8.247 | 0.98 | yes (max Δ 3.1e-2); luma within 6e-2 of f64 on 24 samples; AF within 6e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 8.337 ms GPU; 16.4 TFLOP/s luma, 16.7 AF |
| 4 matmul f32 [square 8192] | 8192 x 8192 x 8192 | 103.5 | 98.71 | 0.95 | yes (max Δ 0.0e0); luma within 2e-3 of f64 on 24 samples; AF within 2e-3 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 101.725 ms GPU; 10.6 TFLOP/s luma, 11.1 AF |
| 4 matmul TF32 [square 8192] | 8192 x 8192 x 8192 | 63.28 | 62.08 | 0.98 | yes (max Δ 4.8e-2); luma within 9e-2 of f64 on 24 samples; AF within 9e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 62.913 ms GPU; 17.4 TFLOP/s luma, 17.7 AF |
| 4 matmul f32 [dense] | 256 x 1024 x 1024 | 0.1097 | 0.0892 | 0.81 | yes (max Δ 5.7e-5); luma within 5e-4 of f64 on 24 samples; AF within 5e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.102 ms GPU; 4.9 TFLOP/s luma, 6.0 AF |
| 4 matmul TF32 [dense] | 256 x 1024 x 1024 | 0.0607 | 0.0505 | 0.83 | yes (max Δ 1.6e-2); luma within 3e-2 of f64 on 24 samples; AF within 3e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.057 ms GPU; 8.8 TFLOP/s luma, 10.6 AF |
| 4 matmul f32 [tall] | 2048 x 512 x 128 | 0.0582 | 0.0572 | 0.98 | yes (max Δ 3.1e-5); luma within 4e-4 of f64 on 24 samples; AF within 4e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.054 ms GPU; 4.6 TFLOP/s luma, 4.7 AF |
| 4 matmul TF32 [tall] | 2048 x 512 x 128 | 0.0335 | 0.0435 | 1.30 | yes (max Δ 9.0e-3); luma within 2e-2 of f64 on 24 samples; AF within 2e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.030 ms GPU; 8.0 TFLOP/s luma, 6.2 AF |
| 4 matmul f32 [attention P.V] | 2048 x 2048 x 64 | 0.1470 | 0.1044 | 0.71 | yes (max Δ 3.1e-5); luma within 8e-4 of f64 on 24 samples; AF within 8e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 2 launches, 0.141 ms GPU; 3.7 TFLOP/s luma, 5.1 AF |
| 4 matmul TF32 [attention P.V] | 2048 x 2048 x 64 | 0.0763 | 0.0769 | 1.01 | yes (max Δ 1.8e-2); luma within 5e-2 of f64 on 24 samples; AF within 5e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 2 launches, 0.074 ms GPU; 7.0 TFLOP/s luma, 7.0 AF |
| 4 matmul f32 [attention Q.K^T] | 2048 x 64 x 2048 | 0.1040 | 0.1083 | 1.04 | yes (max Δ 0.0e0); luma within 1e-4 of f64 on 24 samples; AF within 1e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.100 ms GPU; 5.2 TFLOP/s luma, 5.0 AF |
| 4 matmul TF32 [attention Q.K^T] | 2048 x 64 x 2048 | 0.0682 | 0.0782 | 1.15 | yes (max Δ 4.8e-3); luma within 8e-3 of f64 on 24 samples; AF within 8e-3 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.063 ms GPU; 7.9 TFLOP/s luma, 6.9 AF |
| 4 matmul f32 [odd 1001] | 1001 x 1001 x 1001 | 0.3040 | 0.2680 | 0.88 | yes (max Δ 8.0e-5); luma within 5e-4 of f64 on 24 samples; AF within 5e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.303 ms GPU; 6.6 TFLOP/s luma, 7.5 AF |
| 4 matmul TF32 [odd 1001] | 1001 x 1001 x 1001 | 0.2271 | 0.1964 | 0.86 | yes (max Δ 1.4e-2); luma within 3e-2 of f64 on 24 samples; AF within 3e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.224 ms GPU; 8.8 TFLOP/s luma, 10.2 AF |
| 4 matmul f32 [odd 4097] | 4097 x 4097 x 4097 | 17.90 | 16.71 | 0.93 | yes (max Δ 3.5e-4); luma within 1e-3 of f64 on 24 samples; AF within 1e-3 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 17.057 ms GPU; 7.7 TFLOP/s luma, 8.2 AF |
| 4 matmul TF32 [odd 4097] | 4097 x 4097 x 4097 | 10.98 | 9.574 | 0.87 | yes (max Δ 3.1e-2); luma within 6e-2 of f64 on 24 samples; AF within 6e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 2 launches, 10.930 ms GPU; 12.5 TFLOP/s luma, 14.4 AF |
| 4 matmul f32 [skinny (M, 32, N)] | 4096 x 32 x 4096 | 0.2353 | 0.2614 | 1.11 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples; AF within 9e-5 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.229 ms GPU; 4.6 TFLOP/s luma, 4.1 AF |
| 4 matmul TF32 [skinny (M, 32, N)] | 4096 x 32 x 4096 | 0.2093 | 0.2419 | 1.16 | yes (max Δ 3.2e-3); luma within 6e-3 of f64 on 24 samples; AF within 6e-3 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.203 ms GPU; 5.1 TFLOP/s luma, 4.4 AF |
| 4 matmul f32 [skinny (M, 32, N)] | 16384 x 32 x 1024 | 0.2264 | 0.2623 | 1.16 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples; AF within 9e-5 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.220 ms GPU; 4.7 TFLOP/s luma, 4.1 AF |
| 4 matmul TF32 [skinny (M, 32, N)] | 16384 x 32 x 1024 | 0.2121 | 0.2487 | 1.17 | yes (max Δ 3.6e-3); luma within 6e-3 of f64 on 24 samples; AF within 6e-3 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.207 ms GPU; 5.1 TFLOP/s luma, 4.3 AF |
| 4 matmul f16 [square 1024] | 1024 x 1024 x 1024 | 0.1256 | 0.0640 | 0.51 | luma within 4e-2 of f64 on 24 samples; yes (max Δ 1.0e-1) | DIFFERENT ACCUMULATION: f16 operands and result on both sides; luma Array<f16>::matmul accumulates in f32 (tensor cores when the leading dimensions are multiples of 8), AF af_matmul on f16 accumulates in f16 (max deviation from f64 on 24 samples: AF 3.6e-2, tolerance of luma 4.3e-2); luma: 1 launches, 0.123 ms GPU; 17.1 TFLOP/s luma, 33.5 AF |
| 4 matmul f16 [square 4096] | 4096 x 4096 x 4096 | 5.616 | 2.428 | 0.43 | luma within 9e-2 of f64 on 24 samples; yes (max Δ 1.1e0) | DIFFERENT ACCUMULATION: f16 operands and result on both sides; luma Array<f16>::matmul accumulates in f32 (tensor cores when the leading dimensions are multiples of 8), AF af_matmul on f16 accumulates in f16 (max deviation from f64 on 24 samples: AF 1.5e-1, tolerance of luma 8.5e-2); luma: 1 launches, 5.605 ms GPU; 24.5 TFLOP/s luma, 56.6 AF |
| 4 matmul f16 [odd 1001] | 1001 x 1001 x 1001 | 0.1511 | 0.0832 | 0.55 | luma within 4e-2 of f64 on 24 samples; yes (max Δ 2.0e-1) | DIFFERENT ACCUMULATION: f16 operands and result on both sides; luma Array<f16>::matmul accumulates in f32 (tensor cores when the leading dimensions are multiples of 8), AF af_matmul on f16 accumulates in f16 (max deviation from f64 on 24 samples: AF 4.1e-2, tolerance of luma 4.2e-2); luma: 3 launches, 0.146 ms GPU; 13.3 TFLOP/s luma, 24.1 AF |
| 5 batched small matmul f32 | 4096 x (32x32 @ 32x32) | 0.1459 | 0.6761 | 4.64 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples; AF within 9e-5 of f64 on 24 samples | luma matmul_batched (always f32); AF matmul with a batch dimension (cublasSgemmBatched); luma: 1 launches, 0.142 ms GPU |
| 5 batched small matmul f32, shared operand | 4096 x (32x32) @ shared 32x32 | 0.1009 | 0.1692 | 1.68 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples | luma matmul_batched with a batch-1 right operand (broadcast); AF one sgemm over the stacked 131072 x 32 batch (default math); luma: 1 launches, 0.097 ms GPU |
| 6 FFT convolution (real) | signal 1M (x) kernel 4096 | 0.0982 | 0.2600 | 2.65 | yes (max Δ 4.0e-4); luma vs f64 ref max Δ 1.1e-4; AF vs f64 ref max Δ 2.2e-5 | luma conv1d_fft vs AF fft_convolve1 (cuFFT); luma has no standalone FFT API; luma: 5 launches, 0.100 ms GPU |
| 6 FFT convolution (real) | signal 16M (x) kernel 4096 | 1.243 | 5.086 | 4.09 | yes (max Δ 4.6e-4); luma vs f64 ref max Δ 1.1e-4; AF vs f64 ref max Δ 1.2e-5 | luma conv1d_fft vs AF fft_convolve1 (cuFFT); luma has no standalone FFT API; luma: 5 launches, 1.322 ms GPU |
| 6 FFT convolution (real) | signal 1M (x) kernel 1M | 0.7590 | 1.065 | 1.40 | yes (max Δ 4.4e-3); luma vs f64 ref max Δ 3.9e-4; AF vs f64 ref max Δ 1.1e-4 | luma conv1d_fft vs AF fft_convolve1 (cuFFT); luma has no standalone FFT API; luma: 8 launches, 0.761 ms GPU |
| 6 FFT 1D complex c2c (forward) | 1M | 0.1407 | 0.1899 | 1.35 | yes (max Δ 1.8e-3) | luma fft vs AF fft (cuFFT); luma: 2 launches, 0.139 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 1M | 0.1406 | 0.2411 | 1.71 | yes (max Δ 1.9e-9) | luma ifft vs AF ifft (cuFFT); luma: 2 launches, 0.138 ms GPU |
| 6 FFT 1D complex c2c (forward) | 16M | 2.428 | 2.951 | 1.22 | yes (max Δ 9.5e-3) | luma fft vs AF fft (cuFFT); luma: 3 launches, 2.386 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 16M | 2.408 | 3.791 | 1.57 | yes (max Δ 6.5e-10) | luma ifft vs AF ifft (cuFFT); luma: 3 launches, 2.574 ms GPU |
| 6 FFT 1D complex c2c (forward) | 1000003 | 0.6032 | 0.8706 | 1.44 | yes (max Δ 2.5e-3) | luma fft vs AF fft (cuFFT); luma: 4 launches, 0.602 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 1000003 | 0.6017 | 0.9263 | 1.54 | yes (max Δ 2.3e-9) | luma ifft vs AF ifft (cuFFT); luma: 4 launches, 0.604 ms GPU |
| 6 FFT 1D complex c2c (forward) | 1048576 | 0.1256 | 0.1686 | 1.34 | yes (max Δ 1.4e-3) | luma fft vs AF fft (cuFFT); luma: 2 launches, 0.124 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 1048576 | 0.1262 | 0.2196 | 1.74 | yes (max Δ 1.4e-9) | luma ifft vs AF ifft (cuFFT); luma: 2 launches, 0.126 ms GPU |
| 6 FFT 1D complex c2c (forward) | 16777216 | 2.296 | 3.047 | 1.33 | yes (max Δ 6.1e-3) | luma fft vs AF fft (cuFFT); luma: 3 launches, 2.257 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 16777216 | 2.295 | 3.896 | 1.70 | yes (max Δ 3.6e-10) | luma ifft vs AF ifft (cuFFT); luma: 3 launches, 2.268 ms GPU |
| 6 FFT 1D real-to-complex | 1M | 0.0809 | 0.0951 | 1.18 | yes (max Δ 1.1e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 2 launches, 0.078 ms GPU |
| 6 FFT 1D real-to-complex | 16M | 1.322 | 1.491 | 1.13 | yes (max Δ 6.3e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 3 launches, 1.285 ms GPU |
| 6 FFT 1D real-to-complex | 1000003 | 0.5800 | 0.8904 | 1.54 | yes (max Δ 1.6e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 4 launches, 0.577 ms GPU |
| 6 FFT 1D real-to-complex | 1048576 | 0.0717 | 0.0781 | 1.09 | yes (max Δ 1.2e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 2 launches, 0.070 ms GPU |
| 6 FFT 1D real-to-complex | 16777216 | 1.261 | 1.515 | 1.20 | yes (max Δ 4.9e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 3 launches, 1.225 ms GPU |
| 6 FFT 2D complex c2c (forward) | 2048 x 2048 | 0.4793 | 0.6133 | 1.28 | yes (max Δ 3.1e-3) | luma fft2 vs AF fft2; luma: 2 launches, 0.477 ms GPU |
| 6 FFT 2D complex c2c (inverse) | 2048 x 2048 | 0.4770 | 0.8215 | 1.72 | yes (max Δ 8.4e-10) | luma ifft2 vs AF ifft2; luma: 2 launches, 0.474 ms GPU |
| 6 FFT 3D complex c2c (forward) | 256^3 | 2.297 | 3.039 | 1.32 | yes (max Δ 7.1e-3) | luma fft3 vs AF fft3; luma: 3 launches, 2.259 ms GPU |
| 6 FFT convolution 2D (real) | 2048x2048 (x) 15x15 | 1.597 | 4.271 | 2.67 | yes (max Δ 1.7e-5) | luma fft_convolve (same) vs AF fft_convolve (cuFFT); luma: 14 launches, 1.629 ms GPU |
| 6 FFT convolution 2D (real) | 4096x4096 (x) 31x31 | 9.655 | 20.24 | 2.10 | yes (max Δ 4.6e-5) | luma fft_convolve (same) vs AF fft_convolve (cuFFT); luma: 14 launches, 9.808 ms GPU |
| 6 FFT convolution 3D (real) | 256x256x256 (x) 9x9x9 | 6.803 | 35.14 | 5.17 | yes (max Δ 3.2e-5) | luma fft_convolve (same) vs AF fft_convolve (cuFFT); luma: 14 launches, 6.899 ms GPU |
| 7 sort f32 | 10M | 1.262 | 1.350 | 1.07 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 6 launches, 1.279 ms GPU |
| 7 argsort f32 | 10M | 1.853 | 2.400 | 1.29 | luma valid permutation; AF valid permutation | luma argsort returns indices; AF sort_index also materialises the sorted values; luma: 6 launches, 1.864 ms GPU |
| 7 sort_by_key f32 keys, f32 values | 10M | 2.069 | 2.515 | 1.22 | yes (max Δ 0.0e0); luma values follow keys; AF values follow keys | luma sort_by_key (keys and values move together in the radix passes) vs AF sort_by_key; luma: 6 launches, 2.046 ms GPU |
| 7 sort f32 | 100M | 12.04 | 12.78 | 1.06 | yes (max Δ 0.0e0); sorted | luma: 6 launches, 11.979 ms GPU |
| 7 sort along axis (each row) | 1M rows x 64 | 3.013 | 27.31 | 9.06 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 3.049 ms GPU |
| 8 cumsum f32 | 100M | 3.375 | 4.614 | 1.37 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | +-1 input (exact sums); luma: 5 launches, 3.342 ms GPU |
| 8 cumsum along axis 0 (contiguous lines) | 4096 x 4096 | 0.3849 | 0.3910 | 1.02 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | +-1 input (exact sums); luma: 1 launches, 0.380 ms GPU |
| 8 cumsum along axis 1 (strided) | 4096 x 4096 | 0.5729 | 0.7533 | 1.31 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | +-1 input (exact sums); luma: 3 launches, 0.570 ms GPU |
| 9 histogram 256 bins | 10M f32 in [0,1) | 0.1211 | 0.1232 | 1.02 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 0.0e0; AF vs f64 ref max Δ 0.0e0 | edge rounding may move a few values between neighbouring bins; luma: 1 launches, 0.115 ms GPU |
| 10 gather (take / lookup) | 10M random indices into 10M | 2.322 | 3.465 | 1.49 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 2.282 ms GPU |
| 10 bincount (count into 64K bins) | 64M u32 keys | 2.023 | 1.979 | 0.98 | luma vs f64 ref max Δ 0.0e0; AF vs f64 ref max Δ 0.0e0 | luma bincount (atomic scatter-add of 1) vs AF histogram over u32 keys, 65536 bins: the only AF equivalent (unit weights); luma: 1 launches, 1.978 ms GPU |
| 10 scatter-add f32 (weighted) into 64K bins | 64M | 2.120 | 18.82 | 8.88 | luma vs f64 ref max Δ 8.8e-4; AF vs f64 ref max Δ 9.6e-5 | AF has no scatter-add: AF side is sort_by_key + sum_by_key (a different algorithm; valid because every bin is occupied); luma: 1 launches, 2.122 ms GPU |
| 11 stencil: 5-pt Jacobi, luma iterate_all | 2048 x 2048, 100 iterations | 6.883 | 14.75 | 2.14 | yes (max Δ 0.0e0) | periodic (shift); luma: recorded once, replayed as a fused loop; AF: shift kernels + fused add, evaluated every step; luma: 40 launches, 6.825 ms GPU |
| 11 stencil: 5-pt Jacobi, luma eval per step | 2048 x 2048, 100 iterations | 7.500 | 14.81 | 1.98 | yes (max Δ 0.0e0) | periodic (shift); one eval per step on both sides; AF launches each step (4 shift copies + 1 fused add), luma postpones and fuses evals while the GPU is busy (documented Array::eval behaviour); luma: 18 launches, 7.511 ms GPU |
| 11 stencil: 5-pt Jacobi, convolve2 variant | 2048 x 2048, 100 iterations | 14.29 | 29.35 | 2.05 | yes (max Δ 2.4e-7) | zero boundary: luma iterate_all (shift_fill) vs AF convolve2 3x3 (spatial) + fused add per step; luma: 100 launches, 14.517 ms GPU |
| 12 select(mask, a, b) | 10M (50% true) | 0.4430 | 0.4439 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | mask computed from x inside the timed call; luma: 1 launches, 0.439 ms GPU |
| 12 filter (mask compaction) | 10M (50% true) | 0.3275 | 1.357 | 4.14 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma filter vs AF where + lookup (y(mask)); both sizes data-dependent, result stays on device; luma: 7 launches, 0.324 ms GPU |
| 12 where / nonzero (indices) | 10M (50% true) | 0.2164 | 0.5926 | 2.74 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 7 launches, 0.213 ms GPU |
| 20 tile (4x4 of a matrix) | [1024,1024] -> [4096,4096] | 0.2088 | 0.2277 | 1.09 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.205 ms GPU |
| 20b tile (vector repeated) | 1000 x 16384 = 16.4M | 0.1845 | 0.3206 | 1.74 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.179 ms GPU |
| 21 diag extract (k = 100) | [8192,8192] -> 8092 | 0.0078 | 0.0069 | 0.89 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.004 ms GPU |
| 21b diag extract (k = 0) | [8192,8192] -> 8192 | 0.0077 | 0.0067 | 0.87 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.004 ms GPU |
| 21c diag extract (batch of 16) | [1024,1024,16] -> [1024,1,16] | 0.0092 | 0.0082 | 0.90 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.005 ms GPU |
| 22 diag create (vector -> matrix) | 4096 -> [4096,4096] | 0.1897 | 0.1877 | 0.99 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.183 ms GPU |
| 23 identity | [4096,4096] | 0.1885 | 0.2348 | 1.25 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.183 ms GPU |
| 24 lower | [4096,4096] | 0.2903 | 0.2902 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.285 ms GPU |
| 25 upper, unit diagonal | [4096,4096] | 0.2919 | 0.2900 | 0.99 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.287 ms GPU |
| 26 iota (tiled) | [1024,1024] x 4x4 | 0.1889 | 0.1892 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | values up to 2^20: exact in f32; luma: 1 launches, 0.183 ms GPU |
| 26b iota (untiled) | 16.8M | 0.1875 | 0.2358 | 1.26 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ramp 0..2^24: exact in f32; luma: 1 launches, 0.182 ms GPU |
| 27 replace (array) | 16.8M | 0.6042 | 0.6533 | 1.08 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: new array; AF: in place on its own array (the condition does not change, so repeats are idempotent); luma: 1 launches, 0.562 ms GPU |
| 27b replace (scalar) | 16.8M | 0.3876 | 0.4339 | 1.12 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: new array; AF: replace_scalar in place; luma: 1 launches, 0.382 ms GPU |
| 28 diff1 (vector) | 16.8M | 0.3825 | 2.372 | 6.20 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 29 diff2 (vector) | 16.8M | 0.3836 | 2.377 | 6.20 | yes (max Δ 1.2e-7); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 28b diff1 along dim 1 | [4096,4096] -> [4096,4095] | 0.3816 | 0.3810 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 28c diff1 along dim 0 | [4096,4096] -> [4095,4096] | 0.3808 | 0.3815 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.375 ms GPU |
| 14 scan_by_key (add) f32, u32 keys | 10M | 0.4519 | 0.4895 | 1.08 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; +-1 values (exact sums); luma cumsum_by_key; luma: 3 launches, 0.446 ms GPU |
| 14 sum_by_key f32, u32 keys | 10M | 0.3839 | 0.6787 | 1.77 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; results stay on the device, the run count is read back by both; luma: 11 launches, 0.386 ms GPU |
| 14 max_by_key f32, u32 keys | 10M | 0.4015 | 0.6774 | 1.69 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma: 12 launches, 0.414 ms GPU |
| 14 count_by_key (non-zero values), u32 keys | 10M | 0.6148 | 0.6745 | 1.10 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma: 12 launches, 0.508 ms GPU |
| 14 product_by_key f32, u32 keys | 10M | 0.6631 | 0.6767 | 1.02 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; +-1 values (exact products); luma: scan_by_key with * read at the run ends; luma: 14 launches, 0.668 ms GPU |
| 14 min_by_key f32, u32 keys | 10M | 0.4011 | 0.6802 | 1.70 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma: 12 launches, 0.401 ms GPU |
| 14 any_true_by_key f32 0/1 values, u32 keys | 10M | 0.6196 | 0.6729 | 1.09 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma checked against a host reference (ArrayFire's result type is not read back); luma: 13 launches, 0.518 ms GPU |
| 14 all_true_by_key f32 0/1 values, u32 keys | 10M | 0.6183 | 0.6747 | 1.09 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma checked against a host reference (ArrayFire's result type is not read back); luma: 13 launches, 0.511 ms GPU |
| 15 set_unique u32 (unsorted input) | 4M | 0.6549 | 0.6728 | 1.03 | yes (max Δ 0.0e0) | luma: 11 launches, 0.657 ms GPU |
| 15 set_union u32 (unsorted inputs) | 4M | 1.170 | 1.521 | 1.30 | yes (max Δ 0.0e0) | two sets of the same size, duplicates inside each; luma: 14 launches, 1.198 ms GPU |
| 15 set_intersect u32 (unsorted inputs) | 4M | 1.141 | 1.481 | 1.30 | yes (max Δ 0.0e0) | two sets of the same size, duplicates inside each; luma: 14 launches, 1.148 ms GPU |
| 15 set_union u32 (sorted, distinct: is_unique) | 3181963 | 0.1647 | 0.1783 | 1.08 | yes (max Δ 0.0e0) | luma: 2 launches, 0.157 ms GPU |
| 15 set_intersect u32 (sorted, distinct: is_unique) | 3181963 | 0.1281 | 0.1389 | 1.08 | yes (max Δ 0.0e0) | luma: 2 launches, 0.128 ms GPU |
| 13 MLP SGD step, f32 | 784-512-512-10, batch 256 | 0.2682 | 0.2882 | 1.07 | yes (max Δ 2.4e-7); yes (max Δ 3.7e-9); all 6 params + loss compared; luma loss 2.3219, AF 2.3219; rms step 1.2e-2 | both f32 (luma matmul_f32, AF sgemm); luma: 33 launches, 0.318 ms GPU |
| 13 MLP SGD step, TF32 | 784-512-512-10, batch 256 | 0.2113 | 0.2161 | 1.02 | yes (max Δ 2.4e-6); yes (max Δ 6.4e-5); all 6 params + loss compared; luma loss 2.3219, AF 2.3219; rms step 1.2e-2; max deviation of the TF32 step from the AF f32 step: luma 1.7e-4, AF 1.7e-4 | both TF32 where eligible (luma: dims that are multiples of 4 and >= 32; the 10-class products stay f32); luma: 30 launches, 0.253 ms GPU |
| 13 conv2 3x3 | 1920x1080 | 0.0557 | 0.0888 | 1.59 | yes (max Δ 7.2e-7) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.052 ms GPU |
| 13 conv2 7x7 | 1920x1080 | 0.0765 | 0.1597 | 2.09 | yes (max Δ 2.4e-6) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.073 ms GPU |
| 13 conv2 15x15 | 1920x1080 | 0.2055 | 0.5456 | 2.65 | yes (max Δ 1.5e-5) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.203 ms GPU |
| 13 conv2_sep 5 | 1920x1080 | 0.1040 | 0.1249 | 1.20 | yes (max Δ 1.8e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.101 ms GPU |
| 13 conv2_sep 15 | 1920x1080 | 0.1141 | 0.1683 | 1.48 | yes (max Δ 2.4e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.112 ms GPU |
| 13 medfilt2 3x3 | 1920x1080 | 0.0557 | 0.0826 | 1.48 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.052 ms GPU |
| 13 medfilt2 5x5 | 1920x1080 | 0.1246 | 0.1980 | 1.59 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.121 ms GPU |
| 13 medfilt2 7x7 | 1920x1080 | 0.9474 | 12.55 | 13.24 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.914 ms GPU |
| 13 minfilt 3x3 | 1920x1080 | 0.0559 | 0.0801 | 1.43 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.053 ms GPU |
| 13 maxfilt 3x3 | 1920x1080 | 0.0558 | 0.0798 | 1.43 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.052 ms GPU |
| 13 minfilt 15x15 | 1920x1080 | 0.1085 | 0.5542 | 5.11 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.106 ms GPU |
| 13 maxfilt 15x15 | 1920x1080 | 0.1087 | 0.5576 | 5.13 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.105 ms GPU |
| 13 dilate 3x3 cross | 1920x1080 | 0.0562 | 0.0769 | 1.37 | yes (max Δ 0.0e0) | luma: 1 launches, 0.053 ms GPU |
| 13 erode 3x3 cross | 1920x1080 | 0.0563 | 0.0770 | 1.37 | yes (max Δ 0.0e0) | luma: 1 launches, 0.052 ms GPU |
| 13 sobel (dx, dy) | 1920x1080 | 0.0770 | 0.0840 | 1.09 | yes (max Δ 4.8e-7); yes (max Δ 4.8e-7) | both derivatives; interior compared (the borders differ by convention); luma: 1 launches, 0.073 ms GPU |
| 13 grad (dx, dy) | 1920x1080 | 0.0767 | 0.0796 | 1.04 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.073 ms GPU |
| 13 bilateral | 1920x1080 | 0.2612 | 0.3067 | 1.17 | yes (max Δ 4.2e-7) | spatial sigma 2, range sigma 0.1; luma: 1 launches, 0.257 ms GPU |
| 13 sat | 1920x1080 | 0.1151 | 0.1689 | 1.47 | yes (max Δ 1.9e-1) | f32 running sums; summation orders differ; luma: 3 launches, 0.113 ms GPU |
| 13 hist_equal | 1920x1080 | 0.0775 | 0.3070 | 3.96 | yes (max Δ 0.0e0) | same histogram on both sides; lookup by the bin of every pixel; luma: 4 launches, 0.065 ms GPU |
| 13 moments (M00 M01 M10 M11) | 1920x1080 | 0.0610 | 0.6639 | 10.88 | yes (max Δ 6.6e4) | both read the four sums back (ArrayFire's reductions end in a host read); luma: 9 launches, 0.168 ms GPU |
| 14 rgb2gray | 1920x1080 | 0.0974 | 0.1006 | 1.03 | yes (max Δ 0.0e0) | luma: 1 launches, 0.095 ms GPU |
| 14 rgb2hsv | 1920x1080 | 0.1462 | 0.1472 | 1.01 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.142 ms GPU |
| 14 hsv2rgb | 1920x1080 | 0.1461 | 0.1470 | 1.01 | yes (max Δ 0.0e0) | luma: 1 launches, 0.142 ms GPU |
| 14 rgb2ycbcr 601 | 1920x1080 | 0.1465 | 0.1530 | 1.04 | yes (max Δ 3.1e-5) | luma: 1 launches, 0.142 ms GPU |
| 14 ycbcr2rgb 601 | 1920x1080 | 0.1466 | 0.1513 | 1.03 | yes (max Δ 3.6e-7) | luma: 1 launches, 0.143 ms GPU |
| 14 unwrap 3x3 | 1920x1080 | 0.3695 | 0.7566 | 2.05 | yes (max Δ 0.0e0) | column layout, pad 1; luma: 1 launches, 0.368 ms GPU |
| 14 wrap 3x3 | 1920x1080 | 0.2367 | 0.2984 | 1.26 | yes (max Δ 0.0e0) | sum of overlapping windows (luma gathers, AF scatters); luma: 1 launches, 0.234 ms GPU |
| 13 conv2 3x3 | 3840x2160 | 0.1945 | 0.3216 | 1.65 | yes (max Δ 7.2e-7) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.190 ms GPU |
| 13 conv2 7x7 | 3840x2160 | 0.2795 | 0.6630 | 2.37 | yes (max Δ 2.4e-6) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.276 ms GPU |
| 13 conv2 15x15 | 3840x2160 | 0.8653 | 2.132 | 2.46 | yes (max Δ 1.7e-5) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.817 ms GPU |
| 13 conv2_sep 5 | 3840x2160 | 0.3815 | 0.4532 | 1.19 | yes (max Δ 1.8e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.380 ms GPU |
| 13 conv2_sep 15 | 3840x2160 | 0.4181 | 0.6259 | 1.50 | yes (max Δ 2.4e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.421 ms GPU |
| 13 medfilt2 3x3 | 3840x2160 | 0.1973 | 0.3186 | 1.61 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.191 ms GPU |
| 13 medfilt2 5x5 | 3840x2160 | 0.5006 | 0.8062 | 1.61 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.460 ms GPU |
| 13 medfilt2 7x7 | 3840x2160 | 3.687 | 49.52 | 13.43 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 3.681 ms GPU |
| 13 minfilt 3x3 | 3840x2160 | 0.1951 | 0.2873 | 1.47 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.190 ms GPU |
| 13 maxfilt 3x3 | 3840x2160 | 0.1947 | 0.2858 | 1.47 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.193 ms GPU |
| 13 minfilt 15x15 | 3840x2160 | 0.3893 | 2.053 | 5.27 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.390 ms GPU |
| 13 maxfilt 15x15 | 3840x2160 | 0.3909 | 2.077 | 5.31 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.386 ms GPU |
| 13 dilate 3x3 cross | 3840x2160 | 0.1948 | 0.2802 | 1.44 | yes (max Δ 0.0e0) | luma: 1 launches, 0.190 ms GPU |
| 13 erode 3x3 cross | 3840x2160 | 0.1949 | 0.2878 | 1.48 | yes (max Δ 0.0e0) | luma: 1 launches, 0.191 ms GPU |
| 13 sobel (dx, dy) | 3840x2160 | 0.2850 | 0.3130 | 1.10 | yes (max Δ 4.8e-7); yes (max Δ 4.8e-7) | both derivatives; interior compared (the borders differ by convention); luma: 1 launches, 0.281 ms GPU |
| 13 grad (dx, dy) | 3840x2160 | 0.2848 | 0.2952 | 1.04 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.281 ms GPU |
| 13 bilateral | 3840x2160 | 1.055 | 1.227 | 1.16 | yes (max Δ 4.8e-7) | spatial sigma 2, range sigma 0.1; luma: 1 launches, 1.014 ms GPU |
| 13 sat | 3840x2160 | 0.4090 | 0.6026 | 1.47 | yes (max Δ 1.0e0) | f32 running sums; summation orders differ; luma: 3 launches, 0.408 ms GPU |
| 13 hist_equal | 3840x2160 | 0.2193 | 1.119 | 5.10 | yes (max Δ 3.1e-5) | same histogram on both sides; lookup by the bin of every pixel; luma: 4 launches, 0.201 ms GPU |
| 13 moments (M00 M01 M10 M11) | 3840x2160 | 0.1332 | 2.456 | 18.44 | yes (max Δ 1.0e7) | both read the four sums back (ArrayFire's reductions end in a host read); luma: 9 launches, 0.415 ms GPU |
| 14 rgb2gray | 3840x2160 | 0.3692 | 0.3714 | 1.01 | yes (max Δ 0.0e0) | luma: 1 launches, 0.367 ms GPU |
| 14 rgb2hsv | 3840x2160 | 0.6015 | 0.5987 | 1.00 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.561 ms GPU |
| 14 hsv2rgb | 3840x2160 | 0.6015 | 0.5984 | 0.99 | yes (max Δ 0.0e0) | luma: 1 launches, 0.560 ms GPU |
| 14 rgb2ycbcr 601 | 3840x2160 | 0.6020 | 0.6080 | 1.01 | yes (max Δ 3.4e-5) | luma: 1 launches, 0.560 ms GPU |
| 14 ycbcr2rgb 601 | 3840x2160 | 0.6018 | 0.6061 | 1.01 | yes (max Δ 3.6e-7) | luma: 1 launches, 0.561 ms GPU |
| 14 unwrap 3x3 | 3840x2160 | 1.518 | 2.947 | 1.94 | yes (max Δ 0.0e0) | column layout, pad 1; luma: 1 launches, 1.478 ms GPU |
| 14 wrap 3x3 | 3840x2160 | 0.9509 | 1.246 | 1.31 | yes (max Δ 0.0e0) | sum of overlapping windows (luma gathers, AF scatters); luma: 1 launches, 0.910 ms GPU |
| 13 gaussian_kernel 5x5 |  | 0.0057 | 0.0302 | 5.32 | yes (max Δ 3.7e-9) | default sigma; the result stays on the device; luma: 0 launches, 0.000 ms GPU |
| 13 gaussian_kernel 15x15 |  | 0.0060 | 0.0300 | 5.02 | yes (max Δ 1.9e-9) | default sigma; the result stays on the device; luma: 0 launches, 0.000 ms GPU |
| 13 gaussian_kernel 31x31 |  | 0.0073 | 0.0383 | 5.23 | yes (max Δ 4.7e-10) | default sigma; the result stays on the device; luma: 0 launches, 0.000 ms GPU |
| 13 conv3 3x3x3 | 256^3 | 1.101 | 1.690 | 1.54 | yes (max Δ 1.2e-6) | flipped kernel for AF; zero border; luma: 1 launches, 1.059 ms GPU |
| 13 conv3 5x5x5 | 256^3 | 3.181 | 4.057 | 1.28 | yes (max Δ 9.1e-6) | flipped kernel for AF; zero border; luma: 1 launches, 3.251 ms GPU |
| 13 dilate3 3x3x3 (6-neighbourhood) | 256^3 | 0.9543 | 1.224 | 1.28 | yes (max Δ 0.0e0) | luma: 1 launches, 0.922 ms GPU |
| 13 erode3 3x3x3 (6-neighbourhood) | 256^3 | 0.9635 | 1.234 | 1.28 | yes (max Δ 0.0e0) | luma: 1 launches, 0.922 ms GPU |
| 16 upload s16 (host to device) | 1024 x 32768 (32M elements) | 6.968 | 5.547 | 0.80 | yes (identical) | allocation, copy and evaluation; the host slice is the same; luma: 0 launches, 0.000 ms GPU |
| 17 sum of s16 (read as 2 bytes, 32-bit sum) | 1024 x 32768 (32M elements) | 0.2031 | 0.2033 | 1.00 | yes (sum -86234637) | luma: Array<i16>::sum (i32); ArrayFire: sum_all of the s16 array; luma: 1 launches, 0.192 ms GPU |
| 18 cast s16 to f32 + sum | 1024 x 32768 (32M elements) | 0.2023 | 0.9462 | 4.68 | yes (sum -86234637) | luma: the cast is fused into the reduction; ArrayFire: cast (a 4-byte array) then sum_all; luma: 1 launches, 0.193 ms GPU |
| 19 per-column mean + var of s16 | 1024 x 32768 (32M elements) | 0.2387 | 2.372 | 9.94 | yes (max Δ 3.1e-5); yes (max Δ 5.1e0); luma mean vs f64 ref max Δ 0.0e0; luma var vs f64 ref max Δ 5.1e0 | population variance over the traces (axis 1); both results evaluated together; luma: 5 launches, 0.413 ms GPU |
| 20 per-column mean + var of f32 (same data) | 1024 x 32768 (32M elements) | 0.4149 | 1.928 | 4.65 | same data as 19 | the 4-byte baseline of 19; luma: 5 launches, 0.770 ms GPU |
| 21 histogram of u8 (256 bins) | 38M bytes | 0.1964 | 0.4428 | 2.25 | yes (exact) | luma: Array<u8>::histogram; ArrayFire: histogram of the u8 array over [0, 256); luma: 1 launches, 0.191 ms GPU |
| 22 histogram of u16 (16384 bins) | 38M values | 1.320 | 1.320 | 1.00 | yes (exact) | luma: Array<u16>::bincount; ArrayFire: histogram of the u16 array over [0, 16384); luma: 1 launches, 1.268 ms GPU |
| 7 math asin | 16M | 0.3660 | 0.3645 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.361 ms GPU |
| 7 math acos | 16M | 0.3657 | 0.3645 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.360 ms GPU |
| 7 math atan | 16M | 0.3655 | 0.3645 | 1.00 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math sinh | 16M | 0.3656 | 0.3643 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.361 ms GPU |
| 7 math cosh | 16M | 0.3657 | 0.3644 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.359 ms GPU |
| 7 math asinh | 16M | 0.3644 | 0.3642 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math acosh | 16M | 0.3657 | 0.3643 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.360 ms GPU |
| 7 math atanh | 16M | 0.3655 | 0.3642 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.363 ms GPU |
| 7 math erf | 16M | 0.3652 | 0.3642 | 1.00 | yes (max Δ 1.8e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math erfc | 16M | 0.3608 | 0.3641 | 1.01 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math sigmoid | 16M | 0.3665 | 0.3645 | 0.99 | yes (max Δ 1.8e-7) | luma: 1 launches, 0.361 ms GPU |
| 7 math log2 | 16M | 0.3658 | 0.3644 | 1.00 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.361 ms GPU |
| 7 math log10 | 16M | 0.3658 | 0.3645 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math rsqrt | 16M | 0.3658 | 0.3643 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.360 ms GPU |
| 7 math cbrt | 16M | 0.3656 | 0.3643 | 1.00 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.361 ms GPU |
| 7 math lgamma | 16M | 0.3667 | 0.3720 | 1.01 | yes (max Δ 2.3e-5) | luma: 1 launches, 0.361 ms GPU |
| 7 math tgamma | 16M | 0.3724 | 0.3829 | 1.03 | yes (max Δ 1.7e26) | luma: 1 launches, 0.369 ms GPU |
| 7 math pow2 | 16M | 0.3660 | 0.3640 | 0.99 | yes (max Δ 1.2e-4) | luma: 1 launches, 0.360 ms GPU |
| 7 math fused chain asinh(erf(x)) * 2 + sigmoid(x) | 16M | 0.3929 | 0.3672 | 0.93 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.388 ms GPU |
| 7 math pow(array, array) | 16M | 0.5792 | 0.5764 | 1.00 | yes (max Δ 5.3e-5) | luma: 1 launches, 0.534 ms GPU |
| 7 math pow(array, scalar 2.5) | 16M | 0.3647 | 0.3628 | 0.99 | yes (max Δ 1.1e-5) | luma: 1 launches, 0.360 ms GPU |
| 7 math root(3, x) | 16M | 0.3646 | 0.3637 | 1.00 | yes (max Δ 2.4e-7) | AF takes an array of exponents (constant 3); luma: 1 launches, 0.360 ms GPU |
| 7 math mod(array, array) | 16M | 0.5782 | 0.5768 | 1.00 | yes (max Δ 0.0e0) | positive operands; luma: 1 launches, 0.536 ms GPU |
| 7 math clamp(x, lo array, hi array) | 16M | 0.7427 | 0.7432 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.700 ms GPU |
| 7 math iszero | 16M | 0.1929 | 0.2248 | 1.17 | yes (max Δ 0.0e0) | luma: 1 launches, 0.189 ms GPU |
| sparse banded CSR A x (SpMV) | 200000 rows, 999994 nnz | 0.0391 | 0.0521 | 1.33 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.035 ms GPU |
| sparse banded CSR A^T x (SpMV) | 200000 rows, 999994 nnz | 0.0391 | 0.0474 | 1.21 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.035 ms GPU |
| sparse banded CSR A X (SpMM, 16 columns) | 200000 rows, 999994 nnz | 0.1229 | 0.2233 | 1.82 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.120 ms GPU |
| sparse banded COO A x (SpMV) | 200000 rows, 999994 nnz | 0.0374 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse banded CSC A x (SpMV) | 200000 rows, 999994 nnz | 0.0374 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSR A x (SpMV) | 100000 rows, 1117185 nnz | 0.0578 | 0.0602 | 1.04 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 2 launches, 0.055 ms GPU |
| sparse powerlaw CSR A^T x (SpMV) | 100000 rows, 1117185 nnz | 0.0482 | 0.0576 | 1.19 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.044 ms GPU |
| sparse powerlaw CSR A X (SpMM, 16 columns) | 100000 rows, 1117185 nnz | 0.2782 | 1.294 | 4.65 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 3 launches, 0.276 ms GPU |
| sparse powerlaw COO A x (SpMV) | 100000 rows, 1117185 nnz | 0.0549 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSC A x (SpMV) | 100000 rows, 1117185 nnz | 0.0550 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSR A x (SpMV) | 60000 rows, 959196 nnz | 0.0407 | 0.0527 | 1.29 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.037 ms GPU |
| sparse uniform CSR A^T x (SpMV) | 60000 rows, 959196 nnz | 0.0408 | 0.0507 | 1.24 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.037 ms GPU |
| sparse uniform CSR A X (SpMM, 16 columns) | 60000 rows, 959196 nnz | 0.1047 | 0.5466 | 5.22 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.101 ms GPU |
| sparse uniform COO A x (SpMV) | 60000 rows, 959196 nnz | 0.0436 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSC A x (SpMV) | 60000 rows, 959196 nnz | 0.0430 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse banded CSR A x (SpMV) | 2M rows, 9999994 nnz | 0.2950 | 0.3886 | 1.32 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.292 ms GPU |
| sparse banded CSR A^T x (SpMV) | 2M rows, 9999994 nnz | 0.2949 | 0.3533 | 1.20 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.291 ms GPU |
| sparse banded CSR A X (SpMM, 16 columns) | 2M rows, 9999994 nnz | 1.205 | 2.121 | 1.76 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 1.163 ms GPU |
| sparse banded COO A x (SpMV) | 2M rows, 9999994 nnz | 0.2927 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse banded CSC A x (SpMV) | 2M rows, 9999994 nnz | 0.2928 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSR A x (SpMV) | 800000 rows, 9165569 nnz | 0.3697 | 0.3790 | 1.03 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 2 launches, 0.367 ms GPU |
| sparse powerlaw CSR A^T x (SpMV) | 800000 rows, 9165569 nnz | 0.4561 | 0.8562 | 1.88 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.453 ms GPU |
| sparse powerlaw CSR A X (SpMM, 16 columns) | 800000 rows, 9165569 nnz | 2.700 | 32.56 | 12.06 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 3 launches, 2.698 ms GPU |
| sparse powerlaw COO A x (SpMV) | 800000 rows, 9165569 nnz | 0.3744 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSC A x (SpMV) | 800000 rows, 9165569 nnz | 0.3717 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSR A x (SpMV) | 600000 rows, 9598061 nnz | 0.3736 | 0.3865 | 1.03 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.370 ms GPU |
| sparse uniform CSR A^T x (SpMV) | 600000 rows, 9598061 nnz | 0.3655 | 0.4348 | 1.19 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.365 ms GPU |
| sparse uniform CSR A X (SpMM, 16 columns) | 600000 rows, 9598061 nnz | 2.377 | 33.47 | 14.08 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 2.338 ms GPU |
| sparse uniform COO A x (SpMV) | 600000 rows, 9598061 nnz | 0.3738 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSC A x (SpMV) | 600000 rows, 9598061 nnz | 0.3731 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse convert CSR -> CSC | 800000 rows, 9165569 nnz | 2.987 | 5.406 | 1.81 | yes (identical arrays) | AF column = cusparseCsr2cscEx2 called directly (ArrayFire's sparseConvertTo fails on this install); luma: 11 launches, 3.000 ms GPU |
| sparse convert CSR -> COO | 800000 rows, 9165569 nnz | 0.3738 | n/a | n/a | n/a (one side only) | ArrayFire sparseConvertTo CSR -> COO segfaults on this install; no reference measured |
| sparse from triplets (COO -> CSR) | 800000 rows, 9165569 nnz | 2.975 | n/a | n/a | n/a (one side only) | ArrayFire's COO -> CSR conversion segfaults on this install; no reference measured |
| sparse from dense (dense -> CSR) | 4096 x 4096 dense, 322128 nnz | 0.3797 | n/a | n/a | n/a (one side only) | ArrayFire sparse(dense) segfaults on this install; no reference measured |
| sparse to dense (CSR -> dense) | 4096 x 4096 dense, 322128 nnz | 0.2687 | n/a | n/a | n/a (one side only) | ArrayFire dense(sparse) segfaults on this install; no reference measured |
| sparse .* dense | 4096 x 4096 dense, 322128 nnz | 0.0506 | n/a | n/a | n/a (one side only) | ArrayFire sparse .* dense unavailable: no AF row |
| sparse + dense | 4096 x 4096 dense, 322128 nnz | 0.4658 | n/a | n/a | n/a (one side only) | ArrayFire sparse + dense unavailable: no AF row |
| A1 accumulate per-feature mean + var | 64 batches of 256 x 4096 (per feature) | 1.060 | 3.749 | 3.54 | yes (max Δ 7.8e-3); yes (max Δ 5.1e-5); luma vs f64 ref max Δ 1.3e-3; luma var vs f64 ref max Δ 8.3e-6 | luma: incremental pushes (Df32 state, never holds the batches); ArrayFire: mean + var of the concatenated array, computed once (concatenation not timed); luma: 105 launches, 2.340 ms GPU |
| A2 accumulate feature covariance matrix | 32 batches of 1024 x 512 (512 x 512 matrix) | 2.869 | 2.217 | 0.77 | yes (max Δ 5.2e-8) | luma: incremental pushes (full-f32 matmul of the centered batch, Df32 state); ArrayFire: center + SGEMM of the concatenated array (concatenation not timed); luma: 43 launches, 2.910 ms GPU |
| A2b accumulate feature covariance matrix (4096 features) | 32 batches of 256 x 4096 (4096 x 4096 matrix) | 30.71 | 25.34 | 0.83 | yes (max Δ 3.0e-7) | luma: incremental pushes (full-f32 matmul of the centered batch, Df32 state); ArrayFire: center + SGEMM of the concatenated array (concatenation not timed); luma: 40 launches, 28.758 ms GPU |
| A3 accumulate histogram | 32 batches of 1M f32 in [0,1), 64 bins | 0.5020 | 0.3750 | 0.75 | yes (max Δ 0.0e0) | luma: incremental pushes (u32 scatter-add per push, Df32 counts); ArrayFire: histogram of the concatenated array (concatenation not timed); luma: 34 launches, 0.541 ms GPU |
| A4 accumulate top-k with indices | 32 batches of 1M f32, k = 100 | 7.047 | 4.724 | 0.67 | yes (max Δ 0.0e0) | luma: incremental pushes (batch top-k merged with the state's, global indices kept); ArrayFire: topk of the concatenated array (values only here; concatenation not timed); luma: 68 launches, 7.133 ms GPU |
| cholprobe f32 | 128x128 | 0.0441 | 0.0472 | 1.07 |  | probe; luma: 1 launches, 0.037 ms GPU |
| cholprobe f32 | 256x256 | 0.1228 | 0.0835 | 0.68 |  | probe; luma: 4 launches, 0.123 ms GPU |
| cholprobe f32 | 512x512 | 0.2956 | 0.1698 | 0.57 |  | probe; luma: 10 launches, 0.303 ms GPU |
| cholesky f32 | 256x256 | 0.1225 | 0.0834 | 0.68 | |LLt z - A z|/|A z|: luma 2.7e-7, AF 1.5e-7 | AF cholesky (cuSOLVER potrf) out of place, lower; luma: 4 launches, 0.120 ms GPU |
| cholesky f32 | 1024x1024 | 0.7036 | 0.3801 | 0.54 | |LLt z - A z|/|A z|: luma 2.9e-7, AF 1.6e-7 | AF cholesky (cuSOLVER potrf) out of place, lower; luma: 22 launches, 0.712 ms GPU |
| cholesky f32 | 4096x4096 | 7.807 | 7.657 | 0.98 | |LLt z - A z|/|A z|: luma 1.4e-6, AF 3.7e-7 | AF cholesky (cuSOLVER potrf) out of place, lower; luma: 94 launches, 7.509 ms GPU |
| solve_triangular lower f32 | 256x256, 16 rhs | 0.0471 | 0.0583 | 1.24 | backward error: luma 7.9e-9, AF 3.3e-9 | AF solve(MatProp::LOWER) (trsm); luma: 1 launches, 0.043 ms GPU |
| solve_triangular lower f32 | 1024x1024, 16 rhs | 0.1694 | 0.2645 | 1.56 | backward error: luma 4.6e-9, AF 1.6e-9 | AF solve(MatProp::LOWER) (trsm); luma: 1 launches, 0.165 ms GPU |
| solve_triangular lower f32 | 4096x4096, 16 rhs | 0.7674 | 1.144 | 1.49 | backward error: luma 2.6e-9, AF 9.8e-10 | AF solve(MatProp::LOWER) (trsm); luma: 1 launches, 0.725 ms GPU |
| solve SPD f32 | 256x256, 1 rhs | 0.1706 | 0.1302 | 0.76 | backward error: luma 2.2e-8, AF 1.6e-8 | luma solve_spd; AF cholesky + 2 x solve(LOWER/UPPER); luma: 7 launches, 0.172 ms GPU |
| solve SPD f32 | 1024x1024, 1 rhs | 0.8204 | 0.5321 | 0.65 | backward error: luma 9.3e-9, AF 1.4e-8 | luma solve_spd; AF cholesky + 2 x solve(LOWER/UPPER); luma: 25 launches, 0.842 ms GPU |
| solve SPD f32 | 4096x4096, 1 rhs | 7.442 | 7.993 | 1.07 | backward error: luma 2.1e-8, AF 1.3e-8 | luma solve_spd; AF cholesky + 2 x solve(LOWER/UPPER); luma: 97 launches, 7.263 ms GPU |
| lu f32 | 256x256 near identity | 0.4319 | 0.3688 | 0.85 | |LUz - PAz|/|PAz|: luma 1.4e-7, AF 2.8e-7 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 44 launches, 0.491 ms GPU |
| lu f32 | 1024x1024 random | 2.754 | 2.433 | 0.88 | |LUz - PAz|/|PAz|: luma 2.9e-6, AF 2.6e-6 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 291 launches, 3.169 ms GPU |
| lu f32 | 1024x1024 near identity | 2.741 | 2.433 | 0.89 | |LUz - PAz|/|PAz|: luma 1.2e-7, AF 3.8e-7 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 291 launches, 3.168 ms GPU |
| lu f32 | 4096x4096 random | 21.59 | 20.49 | 0.95 | |LUz - PAz|/|PAz|: luma 1.0e-5, AF 1.1e-5 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 1537 launches, 23.801 ms GPU |
| lu f32 | 4096x4096 near identity | 21.50 | 19.20 | 0.89 | |LUz - PAz|/|PAz|: luma 1.2e-7, AF 2.8e-7 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 1537 launches, 23.336 ms GPU |
| solve general f32 | 256x256, 1 rhs | 0.4861 | 0.4413 | 0.91 | backward error: luma 1.4e-8, AF 1.9e-8 | luma solve (LU); AF solve (getrf + getrs); AF given the transposed buffer so both solve the same system; luma: 49 launches, 0.553 ms GPU |
| solve general f32 | 1024x1024, 1 rhs | 2.863 | 2.661 | 0.93 | backward error: luma 4.3e-9, AF 1.7e-8 | luma solve (LU); AF solve (getrf + getrs); AF given the transposed buffer so both solve the same system; luma: 296 launches, 3.301 ms GPU |
| solve general f32 | 4096x4096, 1 rhs | 21.97 | 20.09 | 0.91 | backward error: luma 2.4e-9, AF 1.2e-8 | luma solve (LU); AF solve (getrf + getrs); AF given the transposed buffer so both solve the same system; luma: 1542 launches, 24.295 ms GPU |
| inverse f32 | 256x256 | 0.5936 | 0.4899 | 0.83 | |A X z - z| scaled: luma 1.3e-8, AF 1.9e-8 | luma inverse (LU + 2 triangular solves with I); AF inverse (getrf + getri); luma: 73 launches, 0.698 ms GPU |
| det f32 | 256x256 | 0.4574 | 0.3906 | 0.85 | luma 1.026522e0, AF 1.026513e0 | result read back on both sides; luma: 51 launches, 0.536 ms GPU |
| inverse f32 | 1024x1024 | 3.948 | 3.540 | 0.90 | |A X z - z| scaled: luma 6.3e-9, AF 1.2e-8 | luma inverse (LU + 2 triangular solves with I); AF inverse (getrf + getri); luma: 416 launches, 4.558 ms GPU |
| det f32 | 1024x1024 | 2.771 | 2.461 | 0.89 | luma 9.076042e-1, AF 9.075841e-1 | result read back on both sides; luma: 298 launches, 3.234 ms GPU |
| inverse f32 | 4096x4096 | 45.77 | 45.76 | 1.00 | |A X z - z| scaled: luma 3.3e-9, AF 4.5e-9 | luma inverse (LU + 2 triangular solves with I); AF inverse (getrf + getri); luma: 2108 launches, 50.309 ms GPU |
| det f32 | 4096x4096 | 21.82 | 19.32 | 0.89 | luma 1.025045e0, AF 1.024895e0 | result read back on both sides; luma: 1545 launches, 23.941 ms GPU |
| qr f32 | 256x256 | 0.4698 | 0.8192 | 1.74 | |Q R z - A z|/|A z|: luma 7.2e-7, AF 4.3e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 78 launches, 0.577 ms GPU |
| qr f32 | 1024x1024 | 4.100 | 4.433 | 1.08 | |Q R z - A z|/|A z|: luma 1.3e-6, AF 4.8e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 408 launches, 4.708 ms GPU |
| qr f32 | 4096x4096 | 46.71 | 37.72 | 0.81 | |Q R z - A z|/|A z|: luma 2.8e-6, AF 9.8e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 1837 launches, 48.984 ms GPU |
| qr f32 | 512x256 | 0.6625 | 1.169 | 1.76 | |Q R z - A z|/|A z|: luma 6.4e-7, AF 3.6e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 81 launches, 0.778 ms GPU |
| lstsq f32 | 512x256, 1 rhs | 0.7823 | 1.311 | 1.68 | |At r|/(|A||r|): luma 6.7e-8, AF 3.2e-8 | luma lstsq (QR); AF solve of a tall matrix (QR); luma: 88 launches, 0.905 ms GPU |
| qr f32 | 2048x1024 | 6.279 | 6.310 | 1.00 | |Q R z - A z|/|A z|: luma 1.1e-6, AF 4.6e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 466 launches, 7.007 ms GPU |
| lstsq f32 | 2048x1024, 1 rhs | 6.801 | 6.872 | 1.01 | |At r|/(|A||r|): luma 6.2e-8, AF 2.1e-8 | luma lstsq (QR); AF solve of a tall matrix (QR); luma: 473 launches, 7.544 ms GPU |
| batched cholesky f32 | 2048 x 8x8 | 0.0345 | 47.51 | 1378.70 | |LLt z - A z|/|A z|: luma 1.1e-7, AF 1.2e-7 | one launch vs a loop of AF cholesky calls (AF has no batched LAPACK); luma: 1 launches, 0.030 ms GPU |
| batched solve f32 | 2048 x 8x8 | 0.0893 | 116.6 | 1306.11 | backward error: luma 2.0e-8, AF 1.8e-8 | one launch (lu + 2 trsm) vs a loop of AF solve calls; luma: 5 launches, 0.085 ms GPU |
| batched lu f32 | 2048 x 8x8 | 0.0493 | 68.35 | 1387.56 | n/a (one side only) | one launch vs a loop of AF lu_inplace calls (separate timings, not interleaved) |
| batched qr f32 | 2048 x 8x8 | 0.0887 | 64.05 | 722.30 | n/a (one side only) | one launch vs a loop of AF qr_inplace calls (separate timings) |
| batched inverse f32 | 2048 x 8x8 | 0.0852 | 137.1 | 1609.99 | n/a (one side only) | one launch (lu + 2 trsm with I) vs a loop of AF inverse calls (separate timings) |
| batched det f32 | 2048 x 8x8 | 0.0642 | 112.2 | 1747.97 | n/a (one side only) | one launch (result stays on the device) vs a loop of AF det calls (each returns to the host) |
| batched cholesky f32 | 1024 x 16x16 | 0.0394 | 23.99 | 608.55 | |LLt z - A z|/|A z|: luma 1.4e-7, AF 1.1e-7 | one launch vs a loop of AF cholesky calls (AF has no batched LAPACK); luma: 1 launches, 0.035 ms GPU |
| batched solve f32 | 1024 x 16x16 | 0.1058 | 67.59 | 638.82 | backward error: luma 2.0e-8, AF 2.0e-8 | one launch (lu + 2 trsm) vs a loop of AF solve calls; luma: 5 launches, 0.106 ms GPU |
| batched lu f32 | 1024 x 16x16 | 0.0643 | 41.72 | 649.12 | n/a (one side only) | one launch vs a loop of AF lu_inplace calls (separate timings, not interleaved) |
| batched qr f32 | 1024 x 16x16 | 0.1348 | 45.23 | 335.47 | n/a (one side only) | one launch vs a loop of AF qr_inplace calls (separate timings) |
| batched inverse f32 | 1024 x 16x16 | 0.1054 | 66.88 | 634.47 | n/a (one side only) | one launch (lu + 2 trsm with I) vs a loop of AF inverse calls (separate timings) |
| batched det f32 | 1024 x 16x16 | 0.0813 | 64.71 | 796.12 | n/a (one side only) | one launch (result stays on the device) vs a loop of AF det calls (each returns to the host) |
| batched cholesky f32 | 1024 x 32x32 | 0.1092 | 25.09 | 229.78 | |LLt z - A z|/|A z|: luma 1.4e-7, AF 1.9e-7 | one launch vs a loop of AF cholesky calls (AF has no batched LAPACK); luma: 1 launches, 0.104 ms GPU |
| batched solve f32 | 1024 x 32x32 | 0.2902 | 87.77 | 302.45 | backward error: luma 2.0e-8, AF 1.9e-8 | one launch (lu + 2 trsm) vs a loop of AF solve calls; luma: 5 launches, 0.291 ms GPU |
| batched lu f32 | 1024 x 32x32 | 0.1862 | 58.92 | 316.40 | n/a (one side only) | one launch vs a loop of AF lu_inplace calls (separate timings, not interleaved) |
| batched qr f32 | 1024 x 32x32 | 0.4065 | 75.70 | 186.22 | n/a (one side only) | one launch vs a loop of AF qr_inplace calls (separate timings) |
| batched inverse f32 | 1024 x 32x32 | 0.3403 | 85.89 | 252.37 | n/a (one side only) | one launch (lu + 2 trsm with I) vs a loop of AF inverse calls (separate timings) |
| batched det f32 | 1024 x 32x32 | 0.2141 | 81.58 | 381.00 | n/a (one side only) | one launch (result stays on the device) vs a loop of AF det calls (each returns to the host) |
| svd f32 | 64x64 | 1.315 | 1.628 | 1.24 | svd backward / orthogonality: luma 9.6e-7 / 1.0e-6, AF 1.4e-6 / 9.7e-7; values differ by 8.5e-7 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 1 launches, 1.309 ms GPU |
| singular values f32 | 64x64 | 0.9086 | 1.627 | 1.79 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 1 launches, 0.904 ms GPU |
| svd f32 | 128x128 | 2.952 | 5.041 | 1.71 | svd backward / orthogonality: luma 1.1e-6 / 9.7e-7, AF 2.1e-6 / 1.3e-6; values differ by 2.6e-6 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 218 launches, 2.796 ms GPU |
| singular values f32 | 128x128 | 2.871 | 5.041 | 1.76 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 216 launches, 2.772 ms GPU |
| svd f32 | 256x256 | 7.174 | 12.43 | 1.73 | svd backward / orthogonality: luma 1.5e-6 / 1.5e-6, AF 2.2e-6 / 1.7e-6; values differ by 4.6e-6 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 548 launches, 7.538 ms GPU |
| singular values f32 | 256x256 | 7.054 | 12.41 | 1.76 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 546 launches, 7.484 ms GPU |
| svd f32 | 1024x1024 | 76.84 | 112.7 | 1.47 | svd backward / orthogonality: luma 4.1e-6 / 4.5e-6, AF 5.9e-6 / 3.4e-6; values differ by 1.5e-5 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 2697 launches, 81.837 ms GPU |
| singular values f32 | 1024x1024 | 60.44 | 111.4 | 1.84 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 2688 launches, 65.313 ms GPU |
| svd f32 | 4096x4096 | 3242.4 | 3508.6 | 1.08 | svd backward / orthogonality: luma 8.5e-6 / 1.9e-5, AF 1.8e-5 / 8.5e-6; values differ by 8.2e-5 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 12568 launches, 3248.612 ms GPU |
| singular values f32 | 4096x4096 | 2190.9 | 3518.4 | 1.61 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 12559 launches, 2196.741 ms GPU |
| pinv f32 | 64x64 | 1.247 | 1.644 | 1.32 | |A P A z - A z|/|A z|: luma 1.1e-6, AF 8.4e-7 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 4 launches, 1.253 ms GPU |
| pinv f32 | 128x128 | 3.139 | 4.988 | 1.59 | |A P A z - A z|/|A z|: luma 1.3e-6, AF 1.5e-6 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 221 launches, 2.935 ms GPU |
| pinv f32 | 256x256 | 7.389 | 12.56 | 1.70 | |A P A z - A z|/|A z|: luma 2.1e-6, AF 2.6e-6 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 551 launches, 7.727 ms GPU |
| pinv f32 | 1024x1024 | 76.01 | 115.5 | 1.52 | |A P A z - A z|/|A z|: luma 1.0e-5, AF 3.9e-6 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 2700 launches, 81.472 ms GPU |
| rank f32 | 64x64, rank 32 | 1.457 | 0.5461 | 0.37 | rank 32: luma 32, AF 32 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 2 launches, 1.456 ms GPU |
| rank_tol(4e-3) f32 | 64x64, rank 32 | 1.457 | 0.5448 | 0.37 | rank 32: luma 32, AF 32 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 2 launches, 1.456 ms GPU |
| rank f32 | 128x128, rank 64 | 4.510 | 1.222 | 0.27 | rank 64: luma 64, AF 64 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 332 launches, 4.489 ms GPU |
| rank_tol(4e-3) f32 | 128x128, rank 64 | 0.8626 | 1.221 | 1.42 | rank 64: luma 64, AF 64 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 117 launches, 0.924 ms GPU |
| rank f32 | 256x256, rank 128 | 9.368 | 0.9995 | 0.11 | rank 128: luma 128, AF 128 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 754 launches, 10.107 ms GPU |
| rank_tol(4e-3) f32 | 256x256, rank 128 | 1.635 | 0.9974 | 0.61 | rank 128: luma 128, AF 128 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 183 launches, 1.805 ms GPU |
| rank f32 | 1024x1024, rank 512 | 83.14 | 5.721 | 0.07 | rank 512: luma 512, AF 512 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 3478 launches, 87.051 ms GPU |
| rank_tol(4e-3) f32 | 1024x1024, rank 512 | 9.985 | 5.417 | 0.54 | rank 512: luma 512, AF 512 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 716 launches, 11.005 ms GPU |
| rank f32 | 4096x4096, rank 2048 | 2639.6 | 62.55 | 0.02 | rank 2048: luma 2048, AF 2048 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 14155 launches, 2686.739 ms GPU |
| rank_tol(4e-3) f32 | 4096x4096, rank 2048 | 83.31 | 56.86 | 0.68 | rank 2048: luma 2048, AF 2048 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 2946 launches, 87.441 ms GPU |
| batched svd f32 | 2048 x 8x8 | 0.2572 | 390.0 | 1516.21 | svd backward / orthogonality: luma 3.2e-7 / 3.4e-7, AF 3.0e-7 / 2.4e-7 | one launch (one workgroup per matrix) vs a loop of AF svd calls (AF has no batched LAPACK); luma: 1 launches, 0.244 ms GPU |
| batched singular values f32 | 2048 x 8x8 | 0.2046 | 399.8 | 1954.32 | n/a (one side only) | luma singular_values vs a loop of AF full svd calls (no values-only API); separate timings |
| batched svd f32 | 1024 x 16x16 | 0.2530 | 336.3 | 1329.36 | svd backward / orthogonality: luma 3.9e-7 / 4.3e-7, AF 5.1e-7 / 4.7e-7 | one launch (one workgroup per matrix) vs a loop of AF svd calls (AF has no batched LAPACK); luma: 1 launches, 0.234 ms GPU |
| batched singular values f32 | 1024 x 16x16 | 0.1886 | 333.9 | 1770.42 | n/a (one side only) | luma singular_values vs a loop of AF full svd calls (no values-only API); separate timings |
| batched svd f32 | 1024 x 32x32 | 1.944 | 640.0 | 329.24 | svd backward / orthogonality: luma 6.7e-7 / 8.4e-7, AF 1.1e-6 / 6.7e-7 | one launch (one workgroup per matrix) vs a loop of AF svd calls (AF has no batched LAPACK); luma: 1 launches, 1.894 ms GPU |
| batched singular values f32 | 1024 x 32x32 | 1.528 | 641.6 | 419.85 | n/a (one side only) | luma singular_values vs a loop of AF full svd calls (no values-only API); separate timings |
| approx1 nearest | 1M samples, 1M positions | 0.0409 | 0.0409 | 1.00 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.037 ms GPU |
| approx1 linear | 1M samples, 1M positions | 0.0411 | 0.0412 | 1.00 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.038 ms GPU |
| approx1 cubic | 1M samples, 1M positions | 0.0413 | 0.0419 | 1.01 | yes (max Δ 5.4e-7) | increasing jittered positions; luma: 1 launches, 0.037 ms GPU |
| approx1 nearest | 4M samples, 4M positions | 0.1421 | 0.1399 | 0.98 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.139 ms GPU |
| approx1 linear | 4M samples, 4M positions | 0.1401 | 0.1409 | 1.01 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.136 ms GPU |
| approx1 cubic | 4M samples, 4M positions | 0.1406 | 0.1424 | 1.01 | yes (max Δ 5.1e-7) | increasing jittered positions; luma: 1 launches, 0.137 ms GPU |
| approx1 nearest | 16M samples, 16M positions | 0.5780 | 0.5735 | 0.99 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.539 ms GPU |
| approx1 linear | 16M samples, 16M positions | 0.5729 | 0.5749 | 1.00 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.532 ms GPU |
| approx1 cubic | 16M samples, 16M positions | 0.5764 | 0.5811 | 1.01 | yes (max Δ 5.4e-7) | increasing jittered positions; luma: 1 launches, 0.536 ms GPU |
| approx1 linear | 4M samples, 4M random positions | 0.8124 | 0.8062 | 0.99 | yes (max Δ 0.0e0) | random positions; luma: 1 launches, 0.772 ms GPU |
| approx1 linear, batched | 1024 x 4096 samples (4M positions) | 0.1466 | 0.1483 | 1.01 | yes (max Δ 0.0e0) | luma: 1 launches, 0.142 ms GPU |
| approx2 nearest | 1080p image, 1080p positions | 0.0971 | 0.1013 | 1.04 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.093 ms GPU |
| approx2 bilinear | 1080p image, 1080p positions | 0.0975 | 0.1020 | 1.05 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.094 ms GPU |
| approx2 bicubic | 1080p image, 1080p positions | 0.1016 | 0.1189 | 1.17 | yes (max Δ 4.8e-7) | smooth warp; luma: 1 launches, 0.098 ms GPU |
| approx2 bilinear, hardware filter | 1080p image, 1080p positions | 0.0973 | 0.1020 | 1.05 | yes (max Δ 5.9e-3) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; smooth warp; luma: 1 launches, 0.093 ms GPU |
| approx2 bilinear, scattered | 1080p image, 1080p positions | 0.1512 | 0.1597 | 1.06 | yes (max Δ 0.0e0) | positions within 48 px of the pixel, random; luma: 1 launches, 0.145 ms GPU |
| approx2 bicubic, scattered | 1080p image, 1080p positions | 0.2650 | 0.2776 | 1.05 | yes (max Δ 4.2e-7) | positions within 48 px of the pixel, random; luma: 1 launches, 0.258 ms GPU |
| approx2 nearest | 4K image, 4K positions | 0.3675 | 0.3741 | 1.02 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.364 ms GPU |
| approx2 bilinear | 4K image, 4K positions | 0.3683 | 0.3757 | 1.02 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.365 ms GPU |
| approx2 bicubic | 4K image, 4K positions | 0.3747 | 0.4557 | 1.22 | yes (max Δ 4.8e-7) | smooth warp; luma: 1 launches, 0.371 ms GPU |
| approx2 bilinear, hardware filter | 4K image, 4K positions | 0.3679 | 0.3751 | 1.02 | yes (max Δ 7.2e-3) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; smooth warp; luma: 1 launches, 0.364 ms GPU |
| approx2 bilinear, scattered | 4K image, 4K positions | 0.6146 | 0.6399 | 1.04 | yes (max Δ 0.0e0) | positions within 48 px of the pixel, random; luma: 1 launches, 0.573 ms GPU |
| approx2 bicubic, scattered | 4K image, 4K positions | 1.094 | 1.154 | 1.06 | yes (max Δ 4.8e-7) | positions within 48 px of the pixel, random; luma: 1 launches, 1.041 ms GPU |
| resize nearest | 1080p -> 4K | 0.1247 | 0.1510 | 1.21 | yes (max Δ 0.0e0) | luma: 1 launches, 0.121 ms GPU |
| resize bilinear | 1080p -> 4K | 0.1251 | 0.1973 | 1.58 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.121 ms GPU |
| resize bicubic | 1080p -> 4K | 0.2723 | 0.5401 | 1.98 | yes (max Δ 3.6e-7) | luma: 1 launches, 0.265 ms GPU |
| resize bilinear, hardware filter | 1080p -> 4K | 0.1248 | 0.1950 | 1.56 | yes (max Δ 6.0e-8) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; luma: 1 launches, 0.120 ms GPU |
| resize nearest | 4K -> 1080p | 0.0779 | 0.0780 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.075 ms GPU |
| resize bilinear | 4K -> 1080p | 0.1207 | 0.1207 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.117 ms GPU |
| resize bicubic | 4K -> 1080p | 0.1237 | 0.1838 | 1.49 | yes (max Δ 0.0e0) | luma: 1 launches, 0.120 ms GPU |
| resize bilinear, hardware filter | 4K -> 1080p | 0.0765 | 0.1220 | 1.60 | yes (max Δ 0.0e0) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; luma: 1 launches, 0.073 ms GPU |
| resize bilinear RGB | 1080p -> 4K | 0.3567 | 0.6203 | 1.74 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.354 ms GPU |
| resize bilinear RGB | 4K -> 1080p | 0.3464 | 0.3458 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.343 ms GPU |
| rotate nearest | 1080p, 0.3 rad, crop | 0.0517 | 0.0568 | 1.10 | yes (max Δ 0.0e0) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.049 ms GPU |
| rotate bilinear | 1080p, 0.3 rad, crop | 0.0518 | 0.1051 | 2.03 | yes (max Δ 0.0e0) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.048 ms GPU |
| transform affine bilinear | 1080p, inverse map | 0.0475 | 0.1276 | 2.68 | yes (max Δ 0.0e0) | luma: 1 launches, 0.044 ms GPU |
| transform perspective bilinear | 1080p, inverse map | 0.0534 | 0.1950 | 3.65 | yes (max Δ 1.6e-4) | luma: 1 launches, 0.049 ms GPU |
| rotate nearest | 4K, 0.3 rad, crop | 0.1871 | 0.2131 | 1.14 | yes (1 of 8294400 pixels at an edge differ) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.182 ms GPU |
| rotate bilinear | 4K, 0.3 rad, crop | 0.1925 | 0.4105 | 2.13 | yes (1 of 8294400 pixels at an edge differ) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.189 ms GPU |
| transform affine bilinear | 4K, inverse map | 0.1713 | 0.5103 | 2.98 | yes (max Δ 0.0e0) | luma: 1 launches, 0.167 ms GPU |
| transform perspective bilinear | 4K, inverse map | 0.1840 | 0.7700 | 4.19 | yes (max Δ 3.2e-4) | luma: 1 launches, 0.180 ms GPU |
| scale bilinear | 1080p, 0.7 x 1.3 | 0.0524 | 0.1241 | 2.37 | yes (max Δ 0.0e0) | luma: 1 launches, 0.048 ms GPU |
| fir | 1M samples, 8 taps | 0.0311 | 0.0405 | 1.30 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.8e-7 | luma: 1 launches, 0.028 ms GPU |
| fir | 1M samples, 64 taps | 0.0442 | 0.0789 | 1.78 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.8e-6 | luma: 1 launches, 0.041 ms GPU |
| fir | 1M samples, 128 taps | 0.0598 | 0.1344 | 2.25 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 7.6e-6 | luma: 1 launches, 0.057 ms GPU |
| fir | 1M samples, 256 taps | 0.0947 | 0.2601 | 2.75 | yes (max Δ 2.5e-5); luma vs f64 ref max Δ 1.9e-5 | luma: 1 launches, 0.093 ms GPU |
| fir | 1M samples, 512 taps | 0.0719 | 0.2577 | 3.58 | yes (max Δ 1.4e-4); luma vs f64 ref max Δ 1.5e-4 | luma: 3 launches, 0.073 ms GPU |
| fir | 1M samples, 1024 taps | 0.0749 | 0.2580 | 3.45 | yes (max Δ 1.8e-4); luma vs f64 ref max Δ 1.8e-4 | luma: 3 launches, 0.073 ms GPU |
| fir | 1M samples, 8192 taps | 0.1234 | 0.2603 | 2.11 | yes (max Δ 5.7e-4) | luma: 6 launches, 0.127 ms GPU |
| fir | 16M samples, 8 taps | 0.3666 | 0.5348 | 1.46 | yes (max Δ 0.0e0) | luma: 1 launches, 0.363 ms GPU |
| fir | 16M samples, 64 taps | 0.5400 | 1.213 | 2.25 | yes (max Δ 0.0e0) | luma: 1 launches, 0.499 ms GPU |
| fir | 16M samples, 128 taps | 0.8326 | 2.156 | 2.59 | yes (max Δ 0.0e0) | luma: 1 launches, 0.792 ms GPU |
| fir | 16M samples, 256 taps | 1.441 | 5.083 | 3.53 | yes (max Δ 2.9e-5) | luma: 1 launches, 1.610 ms GPU |
| fir | 16M samples, 1024 taps | 0.8457 | 5.081 | 6.01 | yes (max Δ 2.2e-4) | luma: 3 launches, 0.907 ms GPU |
| fir | 1024 x 4096 samples, 32 taps | 0.1136 | 0.2094 | 1.84 | yes (max Δ 0.0e0) | luma: 1 launches, 0.111 ms GPU |
| iir | 1M samples, biquad | 0.0816 | 273.8 | 3354.87 | luma vs f64 ref max Δ 2.2e-7; AF vs f64 ref max Δ 1.8e-7 | luma: 4 launches, 0.070 ms GPU |
| iir | 4M samples, biquad | 0.3093 | 1095.7 | 3542.73 | luma vs f64 ref max Δ 2.2e-7; AF vs f64 ref max Δ 1.8e-7 | luma: 4 launches, 0.272 ms GPU |
| iir | 16M samples, biquad | 1.090 | 4381.4 | 4018.41 | luma vs f64 ref max Δ 2.2e-7; AF vs f64 ref max Δ 2.0e-7 | luma: 4 launches, 1.029 ms GPU |
| iir | 1M samples, order 4 | 0.0961 | 271.8 | 2829.14 | luma vs f64 ref max Δ 5.5e-7; AF vs f64 ref max Δ 4.9e-7 | luma: 4 launches, 0.075 ms GPU |
| iir | 1024 x 4096 samples, biquad | 0.2997 | 6.197 | 20.68 | luma (first signals) vs f64 ref max Δ 1.6e-7; yes (max Δ 2.4e-7) | luma: 4 launches, 0.293 ms GPU |
| iir | 64 x 65536 samples, biquad | 0.2961 | 18.98 | 64.07 | luma (first signals) vs f64 ref max Δ 1.8e-7; yes (max Δ 2.4e-7) | luma: 4 launches, 0.291 ms GPU |
| 15 fast 9 | 1920x1080 | 0.1981 | 0.2958 | 1.49 | luma 50086 points, ArrayFire 49935: 49814 same score, 118 other score, 3 missing, 154 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.189 ms GPU |
| 15 fast 12 | 1920x1080 | 0.1996 | 0.2962 | 1.48 | luma 20631 points, ArrayFire 20609: 20609 same score, 0 other score, 0 missing, 22 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.184 ms GPU |
| 15 fast 9 without non-max | 1920x1080 | 0.2033 | 0.2842 | 1.40 | luma 196781 points, ArrayFire 196512: 195994 same score, 518 other score, 0 missing, 269 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.188 ms GPU |
| 15 fast 9 | 3840x2160 | 0.7515 | 1.106 | 1.47 | luma 201534 points, ArrayFire 201201: 200702 same score, 480 other score, 19 missing, 352 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.737 ms GPU |
| 15 fast 12 | 3840x2160 | 0.7437 | 1.097 | 1.47 | luma 83756 points, ArrayFire 83710: 83710 same score, 0 other score, 0 missing, 46 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.732 ms GPU |
| 15 fast 9 without non-max | 3840x2160 | 0.7444 | 1.024 | 1.38 | luma 792282 points, ArrayFire 791603: 789577 same score, 2026 other score, 0 missing, 679 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.728 ms GPU |
| 15 homography RANSAC | 1000 points | 0.0538 | 1.332 | 24.75 | luma 800 inliers, max error 1.58e-3 px; ArrayFire 800 inliers, max error 1.49e-4 px (true inliers 800) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 0.047 ms GPU |
| 15 homography LMedS | 1000 points | 0.2511 | 1.260 | 5.02 | luma 799 inliers, max error 7.69e-5 px; ArrayFire 800 inliers, max error 2.00e-4 px (true inliers 800) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 0.246 ms GPU |
| 15 homography RANSAC | 10000 points | 0.1029 | 2.689 | 26.13 | luma 8000 inliers, max error 4.31e-4 px; ArrayFire 8000 inliers, max error 9.15e-3 px (true inliers 8000) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 0.094 ms GPU |
| 15 homography LMedS | 10000 points | 1.767 | 3.286 | 1.86 | luma 7998 inliers, max error 7.21e-5 px; ArrayFire 8000 inliers, max error 2.32e-4 px (true inliers 8000) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 1.770 ms GPU |
| 14 harris 500 (sigma 1) | 1920x1080 | 0.4064 | 0.8375 | 2.06 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 4.1e-7 relative (to the larger of the score and the floor) | Gaussian window of 5 cells; the strongest 500, descending; same corners as ArrayFire, order of ties may differ; luma: 12 launches, 0.406 ms GPU |
| 14 harris all >= 1e5 (sigma 1) | 1920x1080 | 0.3075 | 0.7634 | 2.48 | 4671 corners (ArrayFire 4671), 0 only in luma, 0 only in ArrayFire, scores of the common ones within 7.0e-7 relative (to the larger of the score and the floor) | every corner of response >= 1e5; ArrayFire lists them by column, luma by tile; luma: 6 launches, 0.249 ms GPU |
| 14 harris box 3 | 1920x1080 | 0.3187 | 2.878 | 9.03 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 0.0e0 relative (to the larger of the score and the floor) | window of 3 equal weights (block_size 3, sigma < 0.5); luma: 12 launches, 0.313 ms GPU |
| 14 harris sigma 3 | 1920x1080 | 0.8286 | 2.939 | 3.55 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 4.0e-7 relative (to the larger of the score and the floor) | Gaussian window of 17 cells; luma: 7 launches, 0.814 ms GPU |
| 14 harris 500, no noise | 1920x1080 | 0.3619 | 2.860 | 7.90 | 500 corners (ArrayFire 500), 5 only in luma, 5 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 3.1e-7 relative (to the larger of the score and the floor) | image of blocks without noise (few corners); the strongest 500; luma: 7 launches, 0.348 ms GPU |
| 14 susan r3 | 1920x1080 | 0.2110 | 1.092 | 5.17 | 4538 corners (ArrayFire 4540), 0 only in luma, 2 only in ArrayFire, scores of the common ones within 7.3e-5 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 0.201 ms GPU |
| 14 susan r5 | 1920x1080 | 0.4100 | 2.366 | 5.77 | 4833 corners (ArrayFire 4832), 2 only in luma, 1 only in ArrayFire, scores of the common ones within 7.5e-5 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 0.404 ms GPU |
| 14 dog 1-2 | 1920x1080 | 0.0643 | 1.006 | 15.63 | yes (max Δ 1.2e-4) | zero border, same size; luma: 1 launches, 0.058 ms GPU |
| 14 dog 3-5 | 1920x1080 | 0.1079 | 1.255 | 11.63 | yes (max Δ 2.3e-4) | zero border, same size; luma: 1 launches, 0.102 ms GPU |
| 14 dog 8-4 | 1920x1080 | 0.1662 | 1.610 | 9.69 | yes (max Δ 3.1e-4) | zero border, same size; luma: 1 launches, 0.163 ms GPU |
| 14 harris 500 (sigma 1) | 3840x2160 | 1.229 | 11.58 | 9.42 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 3.9e-7 relative (to the larger of the score and the floor) | Gaussian window of 5 cells; the strongest 500, descending; same corners as ArrayFire, order of ties may differ; luma: 12 launches, 1.227 ms GPU |
| 14 harris all >= 1e5 (sigma 1) | 3840x2160 | 0.9760 | 11.40 | 11.68 | 18638 corners (ArrayFire 18638), 0 only in luma, 0 only in ArrayFire, scores of the common ones within 8.0e-7 relative (to the larger of the score and the floor) | every corner of response >= 1e5; ArrayFire lists them by column, luma by tile; luma: 6 launches, 0.958 ms GPU |
| 14 harris box 3 | 3840x2160 | 1.100 | 11.63 | 10.57 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 0.0e0 relative (to the larger of the score and the floor) | window of 3 equal weights (block_size 3, sigma < 0.5); luma: 12 launches, 1.096 ms GPU |
| 14 harris sigma 3 | 3840x2160 | 3.024 | 11.78 | 3.90 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 3.3e-7 relative (to the larger of the score and the floor) | Gaussian window of 17 cells; luma: 12 launches, 3.066 ms GPU |
| 14 harris 500, no noise | 3840x2160 | 1.072 | 11.47 | 10.70 | 500 corners (ArrayFire 500), 11 only in luma, 11 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 1.3e-7 relative (to the larger of the score and the floor) | image of blocks without noise (few corners); the strongest 500; luma: 12 launches, 1.070 ms GPU |
| 14 susan r3 | 3840x2160 | 0.7981 | 4.229 | 5.30 | 18146 corners (ArrayFire 18147), 1 only in luma, 2 only in ArrayFire, scores of the common ones within 1.9e-4 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 0.797 ms GPU |
| 14 susan r5 | 3840x2160 | 1.581 | 9.331 | 5.90 | 19333 corners (ArrayFire 19333), 3 only in luma, 3 only in ArrayFire, scores of the common ones within 1.9e-4 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 1.600 ms GPU |
| 14 dog 1-2 | 3840x2160 | 0.2247 | 3.568 | 15.88 | yes (max Δ 1.2e-4) | zero border, same size; luma: 1 launches, 0.220 ms GPU |
| 14 dog 3-5 | 3840x2160 | 0.4005 | 4.609 | 11.51 | yes (max Δ 2.1e-4) | zero border, same size; luma: 1 launches, 0.395 ms GPU |
| 14 dog 8-4 | 3840x2160 | 0.6819 | 5.979 | 8.77 | yes (max Δ 3.7e-4) | zero border, same size; luma: 1 launches, 0.639 ms GPU |
| 43 match_template sad 3x3 | 1920x1080 | 0.0617 | 0.3358 | 5.44 | yes (max Δ 9.5e-7) | window starts at the pixel, zero past the image; luma: 1 launches, 0.057 ms GPU |
| 43 match_template ssd 3x3 | 1920x1080 | 0.0617 | 0.3355 | 5.44 | yes (max Δ 4.8e-7) | window starts at the pixel, zero past the image; luma: 1 launches, 0.057 ms GPU |
| 43 match_template sad 7x7 | 1920x1080 | 0.0883 | 0.5994 | 6.79 | yes (max Δ 1.3e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.084 ms GPU |
| 43 match_template ssd 7x7 | 1920x1080 | 0.0887 | 0.6036 | 6.80 | yes (max Δ 6.7e-6) | window starts at the pixel, zero past the image; luma: 1 launches, 0.085 ms GPU |
| 43 match_template sad 16x16 | 1920x1080 | 0.2745 | 1.856 | 6.76 | yes (max Δ 1.4e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 0.270 ms GPU |
| 43 match_template ssd 16x16 | 1920x1080 | 0.2685 | 1.813 | 6.75 | yes (max Δ 6.9e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.265 ms GPU |
| 43 match_template zsad 16x16 | 1920x1080 | 0.5646 | 3.501 | 6.20 | yes (max Δ 1.4e-4) | window starts at the pixel, zero past the image; luma: 4 launches, 0.515 ms GPU |
| 43 match_template lssd 16x16 | 1920x1080 | 0.4711 | 3.383 | 7.18 | yes (max Δ 1.3e-4) | window starts at the pixel, zero past the image; luma: 3 launches, 0.457 ms GPU |
| 43 match_template sad 32x32 | 1920x1080 | 0.9984 | 6.226 | 6.24 | yes (max Δ 1.1e-3) | window starts at the pixel, zero past the image; luma: 1 launches, 0.956 ms GPU |
| 43 match_template ssd 32x32 | 1920x1080 | 0.9975 | 6.197 | 6.21 | yes (max Δ 5.2e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 0.965 ms GPU |
| 43 match_template sad 3x3 | 3840x2160 | 0.2170 | 1.257 | 5.79 | yes (max Δ 1.9e-6) | window starts at the pixel, zero past the image; luma: 1 launches, 0.213 ms GPU |
| 43 match_template ssd 3x3 | 3840x2160 | 0.2167 | 1.257 | 5.80 | yes (max Δ 4.8e-7) | window starts at the pixel, zero past the image; luma: 1 launches, 0.213 ms GPU |
| 43 match_template sad 7x7 | 3840x2160 | 0.2939 | 2.378 | 8.09 | yes (max Δ 1.3e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.287 ms GPU |
| 43 match_template ssd 7x7 | 3840x2160 | 0.2945 | 2.375 | 8.07 | yes (max Δ 7.6e-6) | window starts at the pixel, zero past the image; luma: 1 launches, 0.292 ms GPU |
| 43 match_template sad 16x16 | 3840x2160 | 0.9838 | 7.166 | 7.28 | yes (max Δ 1.4e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 0.931 ms GPU |
| 43 match_template ssd 16x16 | 3840x2160 | 0.9915 | 7.210 | 7.27 | yes (max Δ 7.2e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.939 ms GPU |
| 43 match_template zsad 16x16 | 3840x2160 | 1.855 | 13.97 | 7.53 | yes (max Δ 1.5e-4) | window starts at the pixel, zero past the image; luma: 4 launches, 1.922 ms GPU |
| 43 match_template lssd 16x16 | 3840x2160 | 1.664 | 13.48 | 8.10 | yes (max Δ 1.3e-4) | window starts at the pixel, zero past the image; luma: 3 launches, 1.724 ms GPU |
| 43 match_template sad 32x32 | 3840x2160 | 3.458 | 24.75 | 7.16 | yes (max Δ 1.2e-3) | window starts at the pixel, zero past the image; luma: 1 launches, 3.422 ms GPU |
| 43 match_template ssd 32x32 | 3840x2160 | 3.456 | 24.67 | 7.14 | yes (max Δ 5.6e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 3.413 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 1000x1000 len 64 | 0.0997 | 2.303 | 23.11 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.096 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 1000x1000 len 64 | 0.1469 | 2.284 | 15.54 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.143 ms GPU |
| 44 nearest_neighbour ssd k=8 dim 0 | 1000x1000 len 64 | 0.2373 | 2.297 | 9.68 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.234 ms GPU |
| 44 nearest_neighbour ssd k=16 dim 0 | 1000x1000 len 64 | 0.4095 | 2.300 | 5.62 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.404 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 1000x1000 len 128 | 0.1384 | 3.987 | 28.81 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.134 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 1000x1000 len 128 | 0.1837 | 3.982 | 21.68 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.179 ms GPU |
| 45 hamming_matcher k=1 | 1000x1000 256 bit | 0.0697 | 0.7179 | 10.30 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.065 ms GPU |
| 45 hamming_matcher k=2 | 1000x1000 256 bit | 0.1132 | 0.7162 | 6.33 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.110 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 10000x10000 len 64 | 3.656 | 43.02 | 11.77 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 3.694 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 10000x10000 len 64 | 3.681 | 43.08 | 11.70 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 3.607 ms GPU |
| 44 nearest_neighbour ssd k=8 dim 0 | 10000x10000 len 64 | 5.083 | 44.76 | 8.80 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 4.911 ms GPU |
| 44 nearest_neighbour ssd k=16 dim 0 | 10000x10000 len 64 | 9.686 | 43.87 | 4.53 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 9.843 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 1 | 10000x10000 len 64 | 2.710 | 38.09 | 14.05 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 2.766 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 10000x10000 len 128 | 7.502 | 142.0 | 18.93 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 7.346 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 10000x10000 len 128 | 7.107 | 141.7 | 19.93 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 7.114 ms GPU |
| 45 hamming_matcher k=1 | 10000x10000 256 bit | 0.9282 | 18.99 | 20.46 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.920 ms GPU |
| 45 hamming_matcher k=2 | 10000x10000 256 bit | 0.9760 | 18.95 | 19.41 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.966 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 50000x50000 len 64 | 100.1 | 2361.4 | 23.60 | luma vs f64 reference at 51 sampled queries: max rel Δ 3.3e-7; ArrayFire differs from luma at 0 of 50000 queries | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 102.578 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 50000x50000 len 128 | 222.9 | 4176.3 | 18.74 | luma vs f64 reference at 51 sampled queries: max rel Δ 5.3e-7; ArrayFire differs from luma at 0 of 50000 queries | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 219.336 ms GPU |
| 45 hamming_matcher k=1 | 50000x50000 256 bit | 23.01 | 584.8 | 25.42 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 23.242 ms GPU |
| 45 hamming_matcher k=2 | 50000x50000 256 bit | 23.02 | 584.7 | 25.40 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 23.278 ms GPU |
| 13 canny manual 0.1/0.3 | 1920x1080 | 0.4403 | 2.792 | 6.34 | 33047 edge px (AF 33047), 0 differ (0.000%) | thresholds are ratios of the largest suppressed magnitude; luma: 6 launches, 0.439 ms GPU |
| 13 canny manual fast | 1920x1080 | 0.4003 | 2.874 | 7.18 | 32271 edge px (AF 32271), 0 differ (0.000%) | |gx| + |gy| magnitude; luma: 6 launches, 0.392 ms GPU |
| 13 canny otsu 0.3 | 1920x1080 | 0.6762 | 4.686 | 6.93 | 33274 edge px (AF 33275), 1 differ (0.003%) | Otsu on floor(max) bins, low = 0.3 high; luma: 7 launches, 0.663 ms GPU |
| 13 anisotropic exp grad x5 | 1920x1080 | 0.6611 | 3.366 | 5.09 | one step on the first 296 of 1920 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 3.686e-1 = 23.0% of the mean change 1.605e0, 57.64% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 0.674 ms GPU |
| 13 anisotropic mcde x5 | 1920x1080 | 0.7151 | 4.461 | 6.24 | one step on the first 296 of 1920 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 5.874e-2 = 2.7% of the mean change 2.207e0, 9.13% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 0.734 ms GPU |
| 13 mean_shift s=2 c=30 x5 | 1920x1080 | 0.3148 | 0.8451 | 2.68 | yes (max Δ 0.0e0) | radius 3, whole-number means like ArrayFire; luma: 1 launches, 0.311 ms GPU |
| 13 mean_shift colour s=2 c=40 x5 | 1920x1080 | 0.5273 | 1.571 | 2.98 | yes (max Δ 0.0e0) | joint distance of the three channels; luma: 1 launches, 0.483 ms GPU |
| 13 canny manual 0.1/0.3 | 3840x2160 | 1.188 | 11.75 | 9.89 | 122264 edge px (AF 122264), 0 differ (0.000%) | thresholds are ratios of the largest suppressed magnitude; luma: 6 launches, 1.168 ms GPU |
| 13 canny manual fast | 3840x2160 | 1.266 | 59.24 | 46.79 | 36440 edge px (AF 36440), 0 differ (0.000%) | |gx| + |gy| magnitude; luma: 6 launches, 1.267 ms GPU |
| 13 canny otsu 0.3 | 3840x2160 | 2.004 | 12.51 | 6.25 | 122729 edge px (AF 122729), 0 differ (0.000%) | Otsu on floor(max) bins, low = 0.3 high; luma: 7 launches, 2.019 ms GPU |
| 13 anisotropic exp grad x5 | 3840x2160 | 2.564 | 12.67 | 4.94 | one step on the first 536 of 3840 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 9.316e-1 = 43.4% of the mean change 2.148e0, 87.73% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 2.559 ms GPU |
| 13 anisotropic mcde x5 | 3840x2160 | 2.793 | 17.16 | 6.15 | one step on the first 536 of 3840 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 6.519e-1 = 26.4% of the mean change 2.473e0, 82.15% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 2.810 ms GPU |
| 13 mean_shift s=2 c=30 x5 | 3840x2160 | 1.239 | 3.151 | 2.54 | yes (max Δ 0.0e0) | radius 3, whole-number means like ArrayFire; luma: 1 launches, 1.201 ms GPU |
| 13 mean_shift colour s=2 c=40 x5 | 3840x2160 | 2.032 | 4.542 | 2.24 | yes (max Δ 0.0e0) | joint distance of the three channels; luma: 1 launches, 2.123 ms GPU |
| vr regions noise30 4-conn | 1920x1080 | 0.2296 | 2.117 | 9.22 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.229 ms GPU |
| vr regions noise30 8-conn | 1920x1080 | 0.3477 | 2.836 | 8.16 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.347 ms GPU |
| vr regions noise45 4-conn | 1920x1080 | 0.2725 | 2.460 | 9.02 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.271 ms GPU |
| vr regions noise45 8-conn | 1920x1080 | 0.5179 | 6.240 | 12.05 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.514 ms GPU |
| vr regions noise60 8-conn | 1920x1080 | 0.6015 | 3.808 | 6.33 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.604 ms GPU |
| vr regions blobs 4-conn | 1920x1080 | 0.2656 | 6.924 | 26.07 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.263 ms GPU |
| vr regions blobs 8-conn | 1920x1080 | 0.4277 | 6.230 | 14.57 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.426 ms GPU |
| vr regions holes 8-conn | 1920x1080 | 0.4539 | 2.668 | 5.88 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.454 ms GPU |
| vr regions checker 4-conn | 1920x1080 | 0.1844 | 1.780 | 9.65 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.182 ms GPU |
| vr regions snake 8-conn | 1920x1080 | 0.3196 | 16.76 | 52.43 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.319 ms GPU |
| vr confidence_cc 1 seed, 0 iterations | 1920x1080 | 0.4731 | 18.79 | 39.71 | 217545 pixels differ (luma 1691257 set, ArrayFire 1473712): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 7 launches, 0.484 ms GPU |
| vr confidence_cc 1 seed, 3 iterations | 1920x1080 | 1.812 | 70.64 | 38.98 | 0 pixels differ (luma 1714356 set, ArrayFire 1714356): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 1.845 ms GPU |
| vr confidence_cc 8 seeds, 3 iterations | 1920x1080 | 2.030 | 22.03 | 10.85 | 0 pixels differ (luma 2026232 set, ArrayFire 2026232): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 2.057 ms GPU |
| vr regions noise30 4-conn | 3840x2160 | 0.8843 | 7.427 | 8.40 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.881 ms GPU |
| vr regions noise30 8-conn | 3840x2160 | 1.371 | 10.32 | 7.52 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.365 ms GPU |
| vr regions noise45 4-conn | 3840x2160 | 1.061 | 8.875 | 8.37 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.058 ms GPU |
| vr regions noise45 8-conn | 3840x2160 | 2.076 | 25.69 | 12.37 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 2.095 ms GPU |
| vr regions noise60 8-conn | 3840x2160 | 2.432 | 14.45 | 5.94 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 2.464 ms GPU |
| vr regions blobs 4-conn | 3840x2160 | 1.063 | 18.77 | 17.66 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.081 ms GPU |
| vr regions blobs 8-conn | 3840x2160 | 1.767 | 34.00 | 19.24 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.748 ms GPU |
| vr regions holes 8-conn | 3840x2160 | 1.853 | 9.880 | 5.33 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.877 ms GPU |
| vr regions checker 4-conn | 3840x2160 | 0.7432 | 6.352 | 8.55 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.742 ms GPU |
| vr confidence_cc 1 seed, 0 iterations | 3840x2160 | 1.697 | 10.49 | 6.18 | 6811766 pixels differ (luma 6811767 set, ArrayFire 1): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 7 launches, 1.698 ms GPU |
| vr confidence_cc 1 seed, 3 iterations | 3840x2160 | 6.445 | 14.71 | 2.28 | 6857107 pixels differ (luma 6857108 set, ArrayFire 1): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 6.470 ms GPU |
| vr confidence_cc 8 seeds, 3 iterations | 3840x2160 | 8.859 | 325.0 | 36.68 | 335351 pixels differ (luma 7815562 set, ArrayFire 8150913): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 8.272 ms GPU |
| vr iterative_deconv landweber 10 it psf 5x5 | 1920x1080 | 0.6471 | 2.790 | 4.31 | yes (max Δ 1.4e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 10 launches, 0.654 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 5x5 | 1920x1080 | 5.669 | 18.60 | 3.28 | yes (max Δ 2.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 73 launches, 5.759 ms GPU |
| vr inverse_deconv tikhonov psf 5x5 | 1920x1080 | 0.6422 | 2.854 | 4.44 | yes (max Δ 1.2e-6) | ArrayFire's result divided by N0 * N1; luma: 10 launches, 0.657 ms GPU |
| vr iterative_deconv landweber 10 it psf 15x15 | 1920x1080 | 0.7202 | 2.762 | 3.84 | yes (max Δ 1.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 10 launches, 0.726 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 15x15 | 1920x1080 | 5.743 | 18.59 | 3.24 | yes (max Δ 2.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 73 launches, 5.923 ms GPU |
| vr inverse_deconv tikhonov psf 15x15 | 1920x1080 | 0.7193 | 2.842 | 3.95 | yes (max Δ 8.3e-7) | ArrayFire's result divided by N0 * N1; luma: 10 launches, 0.721 ms GPU |
| vr iterative_deconv landweber 10 it psf 5x5 | 3840x2160 | 2.979 | 9.116 | 3.06 | yes (max Δ 1.7e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 11 launches, 2.968 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 5x5 | 3840x2160 | 27.32 | 64.82 | 2.37 | yes (max Δ 2.4e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 83 launches, 27.524 ms GPU |
| vr inverse_deconv tikhonov psf 5x5 | 3840x2160 | 2.968 | 9.566 | 3.22 | yes (max Δ 1.2e-6) | ArrayFire's result divided by N0 * N1; luma: 11 launches, 2.979 ms GPU |
| vr iterative_deconv landweber 10 it psf 15x15 | 3840x2160 | 3.264 | 9.064 | 2.78 | yes (max Δ 1.3e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 11 launches, 3.285 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 15x15 | 3840x2160 | 27.64 | 64.51 | 2.33 | yes (max Δ 2.6e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 83 launches, 27.673 ms GPU |
| vr inverse_deconv tikhonov psf 15x15 | 3840x2160 | 3.264 | 9.583 | 2.94 | yes (max Δ 8.3e-7) | ArrayFire's result divided by N0 * N1; luma: 11 launches, 3.270 ms GPU |
| vision orb | 1920x1080 | 0.7491 | 2.001 | 2.67 | luma 3000 / AF 3000 points, 100.0% of AF's found in luma, Hamming bits: mean 0.00, worst 0 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 19 launches, 0.746 ms GPU |
| vision orb blur | 1920x1080 | 0.9379 | 2.675 | 2.85 | luma 3000 / AF 3000 points, 100.0% of AF's found in luma, Hamming bits: mean 0.00, worst 1 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 27 launches, 0.940 ms GPU |
| vision sift | 1920x1080 | 9.171 | 41.20 | 4.49 | luma 6691 / AF 6690 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.49, worst 3 | default parameters (double_input); sets compared, orientation in degrees; luma: 131 launches, 9.296 ms GPU |
| vision gloh | 1920x1080 | 9.471 | 43.25 | 4.57 | luma 6691 / AF 6690 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.86, worst 4 | default parameters (double_input); sets compared, orientation in degrees; luma: 131 launches, 9.647 ms GPU |
| vision orb | 3840x2160 | 1.770 | 7.021 | 3.97 | luma 3000 / AF 3000 points, 99.8% of AF's found in luma, Hamming bits: mean 0.00, worst 0 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 19 launches, 1.761 ms GPU |
| vision orb blur | 3840x2160 | 2.442 | 9.944 | 4.07 | luma 3000 / AF 3000 points, 99.8% of AF's found in luma, Hamming bits: mean 0.00, worst 0 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 27 launches, 2.446 ms GPU |
| vision sift | 3840x2160 | 34.77 | 127.4 | 3.66 | luma 23440 / AF 23442 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.50, worst 40 | default parameters (double_input); sets compared, orientation in degrees; luma: 145 launches, 38.342 ms GPU |
| vision gloh | 3840x2160 | 36.40 | 128.6 | 3.53 | luma 23440 / AF 23442 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.89, worst 38 | default parameters (double_input); sets compared, orientation in degrees; luma: 145 launches, 39.979 ms GPU |

### First-call (cold) times

Cold = first call in a fresh process, after the library's own initialisation and an unrelated 400 ms warm-up kernel; median of 5 processes per cell, children interleaved. `cold`: all on-disk kernel caches empty or off; `disk-warm`: caches filled by an earlier identical run. AF TF32 includes the cuBLAS math-mode call.

| case | luma cold ms | ArrayFire cold ms | ratio (AF/luma) | luma disk-warm ms | ArrayFire disk-warm ms | ratio (AF/luma) |
|---|---:|---:|---:|---:|---:|---:|
| 1 elementwise chain, 8 fused ops, 16M | 12.72 | 39.32 | 3.09 | 0.8041 | 0.7047 | 0.88 |
| 4 matmul f32, 4096 x 4096 x 4096 | 119.6 | 40.12 | 0.34 | 11.32 | 42.37 | 3.74 |
| 4 matmul TF32, 4096 x 4096 x 4096 | 50.63 | 33.36 | 0.66 | 8.134 | 35.68 | 4.39 |
| 11 stencil: 5-pt Jacobi, 2048 x 2048, 100 iterations | 47.30 | 69.93 | 1.48 | 8.305 | 14.67 | 1.77 |
