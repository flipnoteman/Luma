# luma v0.6.0 (`b815f9b4` = integ 1f964a1e + afcompare rows) vs ArrayFire 3.10.1 (CUDA 13.4): RTX 3080 Laptop

Release-candidate refresh (W4-RELEASE 4.1), same method as results/v0.5.2/. Driver/GPU: NVIDIA GeForce RTX 3080 Laptop GPU, 615.78.08, 2100 MHz. Steady-state job afcmp-v060b-remote (1-20261203-121948-5393), cold job afcmp-v060-cold2-remote (1-20261203-151404-16993), both through gpuq; fresh LUMA_CACHE_DIR. ArrayFire 3.10.1 through the Rust arrayfire 3.8.0 bindings; TF32 rows matched with afcu_cublasSetMathMode. The f16 rows compare different accumulation (ArrayFire's f16 gemm accumulates in f16): see their notes.

Summary (tools/afcompare/summary.py):


| group | rows | geomean AF/luma | wins | ties | losses |
|---|---:|---:|---:|---:|---:|
| ew | 4 | 1.14 | 2 | 2 | 0 |
| small | 2 | 1.67 | 1 | 0 | 1 |
| reduce | 65 | 2.05 | 48 | 7 | 10 |
| matmul | 25 | 0.88 | 8 | 5 | 12 |
| bmm | 2 | 2.79 | 2 | 0 | 0 |
| fft | 24 | 1.65 | 24 | 0 | 0 |
| sort | 5 | 1.70 | 4 | 1 | 0 |
| scan | 3 | 1.24 | 3 | 0 | 0 |
| hist | 1 | 1.02 | 0 | 1 | 0 |
| gather | 3 | 2.32 | 2 | 1 | 0 |
| stencil | 3 | 2.16 | 3 | 0 | 0 |
| filter | 3 | 2.25 | 2 | 1 | 0 |
| data | 17 | 1.32 | 8 | 6 | 3 |
| bykey | 8 | 1.29 | 7 | 1 | 0 |
| sets | 5 | 1.16 | 5 | 0 | 0 |
| mlp | 2 | 0.77 | 0 | 0 | 2 |
| image | 61 | 1.94 | 53 | 8 | 0 |
| compact | 7 | 2.33 | 4 | 2 | 1 |
| math | 25 | 1.00 | 1 | 23 | 1 |
| sparse | 19 | 1.95 | 18 | 1 | 0 |
| vision-fast | 6 | 1.44 | 6 | 0 | 0 |
| vision-homography | 4 | 8.83 | 4 | 0 | 0 |
| vision corners | 20 | 7.26 | 20 | 0 | 0 |
| vision/matching | 41 | 9.93 | 41 | 0 | 0 |
| vision-edges | 14 | 5.76 | 14 | 0 | 0 |
| vision/regions | 37 | 7.51 | 37 | 0 | 0 |
| vision descriptors | 8 | 3.66 | 8 | 0 | 0 |
| linalg | 51 | 9.95 | 31 | 4 | 16 |
| linalg_svd | 30 | 3.27 | 21 | 0 | 9 |
| accum | 5 | 1.19 | 1 | 0 | 4 |
| signal_approx | 23 | 3.30 | 23 | 0 | 0 |
| signal_image | 19 | 5.82 | 19 | 0 | 0 |
| signal_fir | 13 | 6.23 | 13 | 0 | 0 |
| signal_iir | 6 | 744.21 | 6 | 0 | 0 |
| all | 561 | 3.29 | 439 | 63 | 59 |

Losses (AF/luma < 0.97):
- 2b launch overhead: 64 tiny ops, eval each op [4096]: 0.53
- 3 reduce sum [1M]: 0.81
- 3 reduce max [1M]: 0.80
- 3 reduce sum [100M]: 0.95
- 3 reduce max [100M]: 0.95
- 3 reduce sum along axis 0 (contiguous lines) [4096 x 4096]: 0.93
- 3 reduce prod [1M]: 0.80
- 3 reduce weighted mean [1M]: 0.77
- 3 reduce weighted meanvar (population) [1M]: 0.86
- 3 reduce weighted meanvar (sample) [1M]: 0.80
- 3 reduce prod [100M]: 0.95
- 4 matmul TF32 [square 4096] [4096 x 4096 x 4096]: 0.93
- 4 matmul f32 [square 8192] [8192 x 8192 x 8192]: 0.79
- 4 matmul TF32 [square 8192] [8192 x 8192 x 8192]: 0.89
- 4 matmul f32 [dense] [256 x 1024 x 1024]: 0.81
- 4 matmul TF32 [dense] [256 x 1024 x 1024]: 0.79
- 4 matmul f32 [attention P.V] [2048 x 2048 x 64]: 0.73
- 4 matmul f32 [odd 1001] [1001 x 1001 x 1001]: 0.66
- 4 matmul TF32 [odd 1001] [1001 x 1001 x 1001]: 0.77
- 4 matmul TF32 [odd 4097] [4097 x 4097 x 4097]: 0.85
- 4 matmul f16 [square 1024] [1024 x 1024 x 1024]: 0.51
- 4 matmul f16 [square 4096] [4096 x 4096 x 4096]: 0.42
- 4 matmul f16 [odd 1001] [1001 x 1001 x 1001]: 0.53
- 21 diag extract (k = 100) [[8192,8192] -> 8092]: 0.83
- 21b diag extract (k = 0) [[8192,8192] -> 8192]: 0.87
- 21c diag extract (batch of 16) [[1024,1024,16] -> [1024,1,16]]: 0.90
- 13 MLP SGD step, f32 [784-512-512-10, batch 256]: 0.88
- 13 MLP SGD step, TF32 [784-512-512-10, batch 256]: 0.67
- 16 upload s16 (host to device) [1024 x 32768 (32M elements)]: 0.80
- 7 math fused chain asinh(erf(x)) * 2 + sigmoid(x) [16M]: 0.93
- cholprobe f32 [256x256]: 0.75
- cholprobe f32 [512x512]: 0.60
- cholesky f32 [256x256]: 0.75
- cholesky f32 [1024x1024]: 0.73
- solve SPD f32 [256x256, 1 rhs]: 0.87
- lu f32 [256x256 near identity]: 0.88
- lu f32 [1024x1024 random]: 0.93
- lu f32 [1024x1024 near identity]: 0.94
- lu f32 [4096x4096 near identity]: 0.95
- solve general f32 [256x256, 1 rhs]: 0.96
- solve general f32 [4096x4096, 1 rhs]: 0.97
- inverse f32 [256x256]: 0.86
- det f32 [256x256]: 0.89
- det f32 [1024x1024]: 0.95
- det f32 [4096x4096]: 0.95
- qr f32 [4096x4096]: 0.85
- rank f32 [64x64, rank 32]: 0.40
- rank_tol(4e-3) f32 [64x64, rank 32]: 0.40
- rank f32 [128x128, rank 64]: 0.28
- rank f32 [256x256, rank 128]: 0.11
- rank_tol(4e-3) f32 [256x256, rank 128]: 0.63
- rank f32 [1024x1024, rank 512]: 0.08
- rank_tol(4e-3) f32 [1024x1024, rank 512]: 0.60
- rank f32 [4096x4096, rank 2048]: 0.03
- rank_tol(4e-3) f32 [4096x4096, rank 2048]: 0.78
- A2 accumulate feature covariance matrix [32 batches of 1024 x 512 (512 x 512 matrix)]: 0.83
- A2b accumulate feature covariance matrix (4096 features) [32 batches of 256 x 4096 (4096 x 4096 matrix)]: 0.97
- A3 accumulate histogram [32 batches of 1M f32 in [0,1), 64 bins]: 0.76
- A4 accumulate top-k with indices [32 batches of 1M f32, k = 100]: 0.80

### NVIDIA GeForce RTX 3080 Laptop GPU - luma vs ArrayFire

Steady-state per-call time, median of the timed repetitions of an interleaved (ABBA) run; ratio = AF / luma (> 1: luma faster).

| case | size | luma ms | ArrayFire ms | ratio (AF/luma) | results agree? | note |
|---|---|---:|---:|---:|---|---|
| 1 ew chain, 8 fused ops | 1M | 0.0335 | 0.0387 | 1.15 | yes (max Δ 6.7e-7) | luma: 1 launches, 0.027 ms GPU |
| 1 ew chain, 8 fused ops | 16M | 0.3689 | 0.3740 | 1.01 | yes (max Δ 6.7e-7) | luma: 1 launches, 0.359 ms GPU |
| 1 ew chain, 8 fused ops | 64M | 1.475 | 1.477 | 1.00 | yes (max Δ 6.7e-7) | luma: 1 launches, 1.431 ms GPU |
| 1 ew chain, 32 fused ops | 16M | 0.3704 | 0.5372 | 1.45 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.357 ms GPU |
| 2 launch overhead: 64 tiny ops, one eval | 4096 | 0.0351 | 0.1836 | 5.23 | yes (max Δ 2.4e-7) | chain built and evaluated every call; includes host-side graph building; luma: 1 launches, 0.006 ms GPU |
| 2b launch overhead: 64 tiny ops, eval each op | 4096 | 1.007 | 0.5348 | 0.53 | yes (max Δ 2.4e-7) | extra: one eval per op on both sides; AF launches each, luma postpones and fuses evals while the GPU is busy (documented Array::eval behaviour); luma: 64 launches, 0.366 ms GPU |
| 3 reduce sum | 1M | 0.0299 | 0.0242 | 0.81 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.9e-3; AF vs f64 ref max Δ 4.9e-3 | device-side 1-element result, no host copy; luma: 1 launches, 0.020 ms GPU |
| 3 reduce max | 1M | 0.0300 | 0.0240 | 0.80 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.020 ms GPU |
| 3 reduce sum | 100M | 1.176 | 1.116 | 0.95 | yes (max Δ 4.0e0); luma vs f64 ref max Δ 2.0e0; AF vs f64 ref max Δ 2.0e0 | device-side 1-element result, no host copy; luma: 1 launches, 1.095 ms GPU |
| 3 reduce max | 100M | 1.175 | 1.120 | 0.95 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 1.096 ms GPU |
| 3 reduce sum along axis 0 (contiguous lines) | 4096 x 4096 | 0.2095 | 0.1955 | 0.93 | yes (max Δ 4.9e-4); luma vs f64 ref max Δ 3.0e-4 | luma: 1 launches, 0.208 ms GPU |
| 3 reduce sum along axis 1 (strided) | 4096 x 4096 | 0.2137 | 0.2092 | 0.98 | yes (max Δ 7.3e-4); luma vs f64 ref max Δ 5.2e-4 | luma: 2 launches, 0.218 ms GPU |
| 3 mean + var (describe-like) | 1M x 32 (per feature) | 0.5139 | 1.837 | 3.57 | yes (max Δ 1.8e-7); yes (max Δ 9.7e-8) | population variance; both results evaluated together; luma: 5 launches, 0.740 ms GPU |
| 3 reduce prod | 1M | 0.0300 | 0.0239 | 0.80 | yes (max Δ 1.8e-7); luma vs f64 ref max Δ 1.2e-8; AF vs f64 ref max Δ 1.7e-7 | device-side 1-element result; luma: 1 launches, 0.020 ms GPU |
| 3 reduce mean | 1M | 0.0301 | 0.0306 | 1.02 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 1.7e-8 | device-side 1-element result; luma: 1 launches, 0.020 ms GPU |
| 3 reduce weighted mean | 1M | 0.0583 | 0.0449 | 0.77 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 2.1e-8 | device-side 1-element result; luma: 2 launches, 0.036 ms GPU |
| 3 reduce var (population) | 1M | 0.0343 | 0.0609 | 1.78 | yes (max Δ 1.5e-8); luma vs f64 ref max Δ 1.3e-8 | device-side 1-element result; luma: 2 launches, 0.024 ms GPU |
| 3 reduce stdev (population) | 1M | 0.0318 | 0.0988 | 3.11 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.8e-9 | device-side 1-element result; luma: 2 launches, 0.024 ms GPU |
| 3 reduce var (sample) | 1M | 0.0307 | 0.0599 | 1.95 | yes (max Δ 1.5e-8); luma vs f64 ref max Δ 1.1e-8 | device-side 1-element result; luma: 2 launches, 0.024 ms GPU |
| 3 reduce stdev (sample) | 1M | 0.0307 | 0.0983 | 3.20 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 9.4e-9 | device-side 1-element result; luma: 2 launches, 0.024 ms GPU |
| 3 reduce meanvar | 1M | 0.0344 | 0.0615 | 1.79 | yes (max Δ 0.0e0); yes (max Δ 1.5e-8) | population variance; both results evaluated together; luma: 2 launches, 0.024 ms GPU |
| 3 reduce weighted meanvar (population) | 1M | 0.1096 | 0.0948 | 0.86 | yes (max Δ 6.0e-8); yes (max Δ 5.1e-5) | both results evaluated together; luma: 2 launches, 0.043 ms GPU |
| 3 reduce weighted meanvar (sample) | 1M | 0.1206 | 0.0970 | 0.80 | yes (max Δ 6.0e-8); yes (max Δ 5.1e-5) | both results evaluated together; luma: 2 launches, 0.046 ms GPU |
| 3 reduce cov (sample) | 1M | 0.1057 | 0.1470 | 1.39 | yes (max Δ 2.4e-9); luma vs f64 ref max Δ 2.4e-9 | device-side 1-element result; of independent data (value near 0); luma: 2 launches, 0.044 ms GPU |
| 3 reduce corrcoef | 1M | 0.1413 | 0.2439 | 1.73 | yes (max Δ 6.0e-8); luma vs f64 ref max Δ 9.4e-8 | result read back to the host on both sides; luma: 2 launches, 0.048 ms GPU |
| 3 reduce prod | 100M | 1.173 | 1.112 | 0.95 | yes (max Δ 4.3e-18); luma vs f64 ref max Δ 7.9e-18; AF vs f64 ref max Δ 3.5e-18 | device-side 1-element result; luma: 1 launches, 1.088 ms GPU |
| 3 reduce mean | 100M | 1.168 | 1.158 | 0.99 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 3.3e-8 | device-side 1-element result; luma: 1 launches, 1.090 ms GPU |
| 3 reduce weighted mean | 100M | 2.281 | 2.254 | 0.99 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 1.6e-8 | device-side 1-element result; luma: 2 launches, 2.171 ms GPU |
| 3 reduce var (population) | 100M | 1.223 | 4.513 | 3.69 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 1.2e-9 | device-side 1-element result; luma: 2 launches, 1.122 ms GPU |
| 3 reduce stdev (population) | 100M | 1.217 | 7.504 | 6.17 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 1.9e-8 | device-side 1-element result; luma: 2 launches, 1.112 ms GPU |
| 3 reduce var (sample) | 100M | 1.219 | 4.513 | 3.70 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 2.0e-9 | device-side 1-element result; luma: 2 launches, 1.116 ms GPU |
| 3 reduce stdev (sample) | 100M | 1.222 | 7.501 | 6.14 | yes (max Δ 3.0e-8); luma vs f64 ref max Δ 2.1e-8 | device-side 1-element result; luma: 2 launches, 1.120 ms GPU |
| 3 reduce meanvar | 100M | 1.225 | 4.523 | 3.69 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | population variance; both results evaluated together; luma: 2 launches, 1.113 ms GPU |
| 3 reduce weighted meanvar (population) | 100M | 2.229 | 6.625 | 2.97 | yes (max Δ 3.0e-8); yes (max Δ 2.1e-6) | both results evaluated together; luma: 2 launches, 2.165 ms GPU |
| 3 reduce weighted meanvar (sample) | 100M | 2.212 | 6.621 | 2.99 | yes (max Δ 3.0e-8); yes (max Δ 2.1e-6) | both results evaluated together; luma: 2 launches, 2.165 ms GPU |
| 3 reduce cov (sample) | 100M | 2.206 | 6.726 | 3.05 | yes (max Δ 6.9e-9); luma vs f64 ref max Δ 6.8e-9 | device-side 1-element result; of independent data (value near 0); luma: 2 launches, 2.160 ms GPU |
| 3 reduce corrcoef | 100M | 2.205 | 13.27 | 6.02 | yes (max Δ 3.0e-7); luma vs f64 ref max Δ 8.8e-8 | result read back to the host on both sides; luma: 2 launches, 2.167 ms GPU |
| 3 reduce prod along axis 0 (contiguous lines) | 4096 x 4096 | 0.1919 | 0.1884 | 0.98 | yes (max Δ 2.0e-3); luma vs f64 ref max Δ 1.6e-8 | luma: 1 launches, 0.202 ms GPU |
| 3 reduce mean along axis 0 (contiguous lines) | 4096 x 4096 | 0.1930 | 0.2009 | 1.04 | yes (max Δ 2.4e-7) | luma: 2 launches, 0.193 ms GPU |
| 3 reduce weighted mean along axis 0 (contiguous lines) | 4096 x 4096 | 0.3808 | 0.3815 | 1.00 | yes (max Δ 3.6e-7); luma vs f64 ref max Δ 1.0e-7 | luma: 3 launches, 0.558 ms GPU |
| 3 reduce var (population) along axis 0 (contiguous lines) | 4096 x 4096 | 0.2004 | 0.7623 | 3.80 | yes (max Δ 2.3e-9); luma vs f64 ref max Δ 8.2e-10 | luma: 2 launches, 0.195 ms GPU |
| 3 reduce stdev (population) along axis 0 (contiguous lines) | 4096 x 4096 | 0.2000 | 1.136 | 5.68 | yes (max Δ 2.2e-8) | luma: 2 launches, 0.193 ms GPU |
| 3 reduce var (sample) along axis 0 (contiguous lines) | 4096 x 4096 | 0.2007 | 0.7634 | 3.80 | yes (max Δ 2.3e-9); luma vs f64 ref max Δ 1.1e-9 | luma: 2 launches, 0.196 ms GPU |
| 3 reduce stdev (sample) along axis 0 (contiguous lines) | 4096 x 4096 | 0.2001 | 1.136 | 5.68 | yes (max Δ 2.2e-8) | luma: 2 launches, 0.194 ms GPU |
| 3 reduce meanvar along axis 0 (contiguous lines) | 4096 x 4096 | 0.2016 | 0.7649 | 3.79 | yes (max Δ 1.2e-7); yes (max Δ 2.3e-9) | population variance; both results evaluated together; luma: 2 launches, 0.195 ms GPU |
| 3 reduce prod along axis 1 (strided) | 4096 x 4096 | 0.1966 | 0.2029 | 1.03 | yes (max Δ 4.9e-4); luma vs f64 ref max Δ 1.6e-11 | luma: 2 launches, 0.202 ms GPU |
| 3 reduce mean along axis 1 (strided) | 4096 x 4096 | 0.1982 | 0.2123 | 1.07 | yes (max Δ 3.6e-7) | luma: 3 launches, 0.199 ms GPU |
| 3 reduce weighted mean along axis 1 (strided) | 4096 x 4096 | 0.3952 | 0.3997 | 1.01 | yes (max Δ 4.8e-7); luma vs f64 ref max Δ 2.1e-7 | luma: 5 launches, 0.578 ms GPU |
| 3 reduce var (population) along axis 1 (strided) | 4096 x 4096 | 0.2061 | 0.7908 | 3.84 | yes (max Δ 6.3e-9); luma vs f64 ref max Δ 1.0e-9 | luma: 3 launches, 0.202 ms GPU |
| 3 reduce stdev (population) along axis 1 (strided) | 4096 x 4096 | 0.2059 | 1.171 | 5.69 | yes (max Δ 5.6e-8) | luma: 3 launches, 0.203 ms GPU |
| 3 reduce var (sample) along axis 1 (strided) | 4096 x 4096 | 0.2072 | 0.7940 | 3.83 | yes (max Δ 6.3e-9); luma vs f64 ref max Δ 1.3e-9 | luma: 3 launches, 0.202 ms GPU |
| 3 reduce stdev (sample) along axis 1 (strided) | 4096 x 4096 | 0.2067 | 1.171 | 5.66 | yes (max Δ 5.6e-8) | luma: 3 launches, 0.200 ms GPU |
| 3 reduce meanvar along axis 1 (strided) | 4096 x 4096 | 0.2059 | 0.7917 | 3.85 | yes (max Δ 1.2e-7); yes (max Δ 6.3e-9) | population variance; both results evaluated together; luma: 3 launches, 0.201 ms GPU |
| 3 reduce count along dim 0 (contiguous lines) | 4096 x 4096 bool | 0.0545 | 0.0637 | 1.17 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; both give u32; luma: 1 launches, 0.049 ms GPU |
| 3 reduce allTrue along dim 0 (contiguous lines) | 4096 x 4096 bool | 0.0609 | 0.0658 | 1.08 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 2 launches, 0.056 ms GPU |
| 3 reduce anyTrue along dim 0 (contiguous lines) | 4096 x 4096 bool | 0.0603 | 0.0683 | 1.13 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 2 launches, 0.057 ms GPU |
| 3 reduce count of (x > c) along dim 0 (contiguous lines) | 4096 x 4096 f32 | 0.1928 | 0.3004 | 1.56 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | the comparison is fused into luma's reduction; ArrayFire evaluates it first; luma: 1 launches, 0.187 ms GPU |
| 3 reduce count along dim 1 (strided) | 4096 x 4096 bool | 0.0443 | 0.1109 | 2.51 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; both give u32; luma: 2 launches, 0.041 ms GPU |
| 3 reduce allTrue along dim 1 (strided) | 4096 x 4096 bool | 0.0547 | 0.1123 | 2.05 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 3 launches, 0.049 ms GPU |
| 3 reduce anyTrue along dim 1 (strided) | 4096 x 4096 bool | 0.0559 | 0.1154 | 2.06 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 3 launches, 0.049 ms GPU |
| 3 reduce count of (x > c) along dim 1 (strided) | 4096 x 4096 f32 | 0.2256 | 0.3765 | 1.67 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | the comparison is fused into luma's reduction; ArrayFire evaluates it first; luma: 2 launches, 0.200 ms GPU |
| 3 reduce count (whole array) | 16M bool | 0.0218 | 0.0649 | 2.98 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | evaluated bool input; luma: 2 launches, 0.018 ms GPU |
| 3 reduce allTrue (whole array) | 16M bool | 0.0208 | 0.0644 | 3.09 | luma false / AF false | evaluated bool input; luma: 2 launches, 0.019 ms GPU |
| 3 reduce anyTrue (whole array) | 16M bool | 0.0211 | 0.0658 | 3.13 | luma true / AF true | evaluated bool input; luma: 2 launches, 0.019 ms GPU |
| 3 reduce norm L1 | 100M | 1.099 | 3.327 | 3.03 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 2.0e0 | result read back to the host on both sides; luma: 1 launches, 1.086 ms GPU |
| 3 reduce norm L2 | 100M | 1.096 | 3.325 | 3.03 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 8.4e-5 | result read back to the host on both sides; luma: 1 launches, 1.086 ms GPU |
| 3 reduce norm Linf | 100M | 1.108 | 3.325 | 3.00 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 0.0e0 | result read back to the host on both sides; luma: 2 launches, 1.089 ms GPU |
| 3 reduce norm Lp (p = 3) | 100M | 1.176 | 3.358 | 2.85 | yes (max Δ 1.2e-4); luma vs f64 ref max Δ 1.3e-4 | result read back to the host on both sides; luma: 2 launches, 1.180 ms GPU |
| 3 reduce norm matrix 1-norm | 4096 x 4096 | 0.2547 | 0.6010 | 2.36 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.6e-5 | result read back to the host on both sides; luma: 5 launches, 0.239 ms GPU |
| 3 reduce norm matrix inf-norm | 4096 x 4096 | 0.2579 | 0.6137 | 2.38 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 8.6e-5 | result read back to the host on both sides; luma: 6 launches, 0.221 ms GPU |
| 3 reduce norm Frobenius | 4096 x 4096 | 0.2298 | 0.6005 | 2.61 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 1.1e-4 | result read back to the host on both sides; luma: 1 launches, 0.197 ms GPU |
| 4 matmul f32 [square 1024] | 1024 x 1024 x 1024 | 0.3206 | 0.3170 | 0.99 | yes (max Δ 6.9e-5); luma within 5e-4 of f64 on 24 samples; AF within 5e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.298 ms GPU; 6.7 TFLOP/s luma, 6.8 AF |
| 4 matmul TF32 [square 1024] | 1024 x 1024 x 1024 | 0.2138 | 0.2196 | 1.03 | yes (max Δ 1.6e-2); luma within 3e-2 of f64 on 24 samples; AF within 3e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.205 ms GPU; 10.0 TFLOP/s luma, 9.8 AF |
| 4 matmul f32 [square 4096] | 4096 x 4096 x 4096 | 16.98 | 18.26 | 1.08 | yes (max Δ 4.3e-4); luma within 1e-3 of f64 on 24 samples; AF within 1e-3 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 16.721 ms GPU; 8.1 TFLOP/s luma, 7.5 AF |
| 4 matmul TF32 [square 4096] | 4096 x 4096 x 4096 | 9.638 | 8.994 | 0.93 | yes (max Δ 3.1e-2); luma within 6e-2 of f64 on 24 samples; AF within 6e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 9.847 ms GPU; 14.3 TFLOP/s luma, 15.3 AF |
| 4 matmul f32 [square 8192] | 8192 x 8192 x 8192 | 148.3 | 117.0 | 0.79 | yes (max Δ 0.0e0); luma within 2e-3 of f64 on 24 samples; AF within 2e-3 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 152.184 ms GPU; 7.4 TFLOP/s luma, 9.4 AF |
| 4 matmul TF32 [square 8192] | 8192 x 8192 x 8192 | 75.40 | 67.42 | 0.89 | yes (max Δ 4.8e-2); luma within 9e-2 of f64 on 24 samples; AF within 9e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 70.851 ms GPU; 14.6 TFLOP/s luma, 16.3 AF |
| 4 matmul f32 [dense] | 256 x 1024 x 1024 | 0.1081 | 0.0879 | 0.81 | yes (max Δ 5.7e-5); luma within 5e-4 of f64 on 24 samples; AF within 5e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.103 ms GPU; 5.0 TFLOP/s luma, 6.1 AF |
| 4 matmul TF32 [dense] | 256 x 1024 x 1024 | 0.0645 | 0.0507 | 0.79 | yes (max Δ 1.6e-2); luma within 3e-2 of f64 on 24 samples; AF within 3e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.061 ms GPU; 8.3 TFLOP/s luma, 10.6 AF |
| 4 matmul f32 [tall] | 2048 x 512 x 128 | 0.0584 | 0.0571 | 0.98 | yes (max Δ 3.1e-5); luma within 4e-4 of f64 on 24 samples; AF within 4e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.054 ms GPU; 4.6 TFLOP/s luma, 4.7 AF |
| 4 matmul TF32 [tall] | 2048 x 512 x 128 | 0.0352 | 0.0437 | 1.24 | yes (max Δ 9.0e-3); luma within 2e-2 of f64 on 24 samples; AF within 2e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.032 ms GPU; 7.6 TFLOP/s luma, 6.1 AF |
| 4 matmul f32 [attention P.V] | 2048 x 2048 x 64 | 0.1531 | 0.1117 | 0.73 | yes (max Δ 3.1e-5); luma within 8e-4 of f64 on 24 samples; AF within 8e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 2 launches, 0.145 ms GPU; 3.5 TFLOP/s luma, 4.8 AF |
| 4 matmul TF32 [attention P.V] | 2048 x 2048 x 64 | 0.0784 | 0.0781 | 1.00 | yes (max Δ 1.8e-2); luma within 5e-2 of f64 on 24 samples; AF within 5e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 2 launches, 0.077 ms GPU; 6.8 TFLOP/s luma, 6.9 AF |
| 4 matmul f32 [attention Q.K^T] | 2048 x 64 x 2048 | 0.1031 | 0.1081 | 1.05 | yes (max Δ 0.0e0); luma within 1e-4 of f64 on 24 samples; AF within 1e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.099 ms GPU; 5.2 TFLOP/s luma, 5.0 AF |
| 4 matmul TF32 [attention Q.K^T] | 2048 x 64 x 2048 | 0.0699 | 0.0781 | 1.12 | yes (max Δ 4.8e-3); luma within 8e-3 of f64 on 24 samples; AF within 8e-3 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.066 ms GPU; 7.7 TFLOP/s luma, 6.9 AF |
| 4 matmul f32 [odd 1001] | 1001 x 1001 x 1001 | 0.3965 | 0.2631 | 0.66 | yes (max Δ 8.0e-5); luma within 5e-4 of f64 on 24 samples; AF within 5e-4 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 2 launches, 0.393 ms GPU; 5.1 TFLOP/s luma, 7.6 AF |
| 4 matmul TF32 [odd 1001] | 1001 x 1001 x 1001 | 0.2614 | 0.2006 | 0.77 | yes (max Δ 1.4e-2); luma within 3e-2 of f64 on 24 samples; AF within 3e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 2 launches, 0.259 ms GPU; 7.7 TFLOP/s luma, 10.0 AF |
| 4 matmul f32 [odd 4097] | 4097 x 4097 x 4097 | 17.77 | 17.36 | 0.98 | yes (max Δ 3.5e-4); luma within 1e-3 of f64 on 24 samples; AF within 1e-3 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 2 launches, 17.367 ms GPU; 7.7 TFLOP/s luma, 7.9 AF |
| 4 matmul TF32 [odd 4097] | 4097 x 4097 x 4097 | 11.23 | 9.579 | 0.85 | yes (max Δ 3.1e-2); luma within 6e-2 of f64 on 24 samples; AF within 6e-2 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 2 launches, 11.306 ms GPU; 12.2 TFLOP/s luma, 14.4 AF |
| 4 matmul f32 [skinny (M, 32, N)] | 4096 x 32 x 4096 | 0.2336 | 0.2589 | 1.11 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples; AF within 9e-5 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.222 ms GPU; 4.6 TFLOP/s luma, 4.1 AF |
| 4 matmul TF32 [skinny (M, 32, N)] | 4096 x 32 x 4096 | 0.2093 | 0.2405 | 1.15 | yes (max Δ 3.2e-3); luma within 6e-3 of f64 on 24 samples; AF within 6e-3 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.205 ms GPU; 5.1 TFLOP/s luma, 4.5 AF |
| 4 matmul f32 [skinny (M, 32, N)] | 16384 x 32 x 1024 | 0.2242 | 0.2568 | 1.15 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples; AF within 9e-5 of f64 on 24 samples | luma matmul_f32 (SIMT f32) vs cuBLAS SGEMM; luma: 1 launches, 0.222 ms GPU; 4.8 TFLOP/s luma, 4.2 AF |
| 4 matmul TF32 [skinny (M, 32, N)] | 16384 x 32 x 1024 | 0.2094 | 0.2485 | 1.19 | yes (max Δ 3.6e-3); luma within 6e-3 of f64 on 24 samples; AF within 6e-3 of f64 on 24 samples | both TF32 (AF cuBLAS math mode 3); TF32 tolerance 3e-3*rms; luma: 1 launches, 0.205 ms GPU; 5.1 TFLOP/s luma, 4.3 AF |
| 4 matmul f16 [square 1024] | 1024 x 1024 x 1024 | 0.1258 | 0.0637 | 0.51 | luma within 4e-2 of f64 on 24 samples; yes (max Δ 1.0e-1) | DIFFERENT ACCUMULATION: f16 operands and result on both sides; luma Array<f16>::matmul accumulates in f32 (tensor cores when the leading dimensions are multiples of 8), AF af_matmul on f16 accumulates in f16 (max deviation from f64 on 24 samples: AF 3.6e-2, tolerance of luma 4.3e-2); luma: 1 launches, 0.113 ms GPU; 17.1 TFLOP/s luma, 33.7 AF |
| 4 matmul f16 [square 4096] | 4096 x 4096 x 4096 | 5.812 | 2.450 | 0.42 | luma within 9e-2 of f64 on 24 samples; yes (max Δ 1.1e0) | DIFFERENT ACCUMULATION: f16 operands and result on both sides; luma Array<f16>::matmul accumulates in f32 (tensor cores when the leading dimensions are multiples of 8), AF af_matmul on f16 accumulates in f16 (max deviation from f64 on 24 samples: AF 1.5e-1, tolerance of luma 8.5e-2); luma: 1 launches, 5.766 ms GPU; 23.6 TFLOP/s luma, 56.1 AF |
| 4 matmul f16 [odd 1001] | 1001 x 1001 x 1001 | 0.1576 | 0.0841 | 0.53 | luma within 4e-2 of f64 on 24 samples; yes (max Δ 2.0e-1) | DIFFERENT ACCUMULATION: f16 operands and result on both sides; luma Array<f16>::matmul accumulates in f32 (tensor cores when the leading dimensions are multiples of 8), AF af_matmul on f16 accumulates in f16 (max deviation from f64 on 24 samples: AF 4.1e-2, tolerance of luma 4.2e-2); luma: 3 launches, 0.152 ms GPU; 12.7 TFLOP/s luma, 23.9 AF |
| 5 batched small matmul f32 | 4096 x (32x32 @ 32x32) | 0.1458 | 0.6747 | 4.63 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples; AF within 9e-5 of f64 on 24 samples | luma matmul_batched (always f32); AF matmul with a batch dimension (cublasSgemmBatched); luma: 1 launches, 0.142 ms GPU |
| 5 batched small matmul f32, shared operand | 4096 x (32x32) @ shared 32x32 | 0.1008 | 0.1693 | 1.68 | yes (max Δ 0.0e0); luma within 9e-5 of f64 on 24 samples | luma matmul_batched with a batch-1 right operand (broadcast); AF one sgemm over the stacked 131072 x 32 batch (default math); luma: 1 launches, 0.098 ms GPU |
| 6 FFT convolution (real) | signal 1M (x) kernel 4096 | 0.0977 | 0.2593 | 2.65 | yes (max Δ 4.0e-4); luma vs f64 ref max Δ 1.1e-4; AF vs f64 ref max Δ 2.2e-5 | luma conv1d_fft vs AF fft_convolve1 (cuFFT); luma has no standalone FFT API; luma: 5 launches, 0.101 ms GPU |
| 6 FFT convolution (real) | signal 16M (x) kernel 4096 | 1.243 | 5.090 | 4.10 | yes (max Δ 4.6e-4); luma vs f64 ref max Δ 1.1e-4; AF vs f64 ref max Δ 1.2e-5 | luma conv1d_fft vs AF fft_convolve1 (cuFFT); luma has no standalone FFT API; luma: 5 launches, 1.339 ms GPU |
| 6 FFT convolution (real) | signal 1M (x) kernel 1M | 0.7555 | 1.058 | 1.40 | yes (max Δ 4.4e-3); luma vs f64 ref max Δ 3.9e-4; AF vs f64 ref max Δ 1.1e-4 | luma conv1d_fft vs AF fft_convolve1 (cuFFT); luma has no standalone FFT API; luma: 8 launches, 0.764 ms GPU |
| 6 FFT 1D complex c2c (forward) | 1M | 0.1415 | 0.1903 | 1.35 | yes (max Δ 1.8e-3) | luma fft vs AF fft (cuFFT); luma: 2 launches, 0.138 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 1M | 0.1405 | 0.2412 | 1.72 | yes (max Δ 1.9e-9) | luma ifft vs AF ifft (cuFFT); luma: 2 launches, 0.140 ms GPU |
| 6 FFT 1D complex c2c (forward) | 16M | 2.430 | 2.951 | 1.21 | yes (max Δ 9.5e-3) | luma fft vs AF fft (cuFFT); luma: 3 launches, 2.410 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 16M | 2.416 | 3.795 | 1.57 | yes (max Δ 6.5e-10) | luma ifft vs AF ifft (cuFFT); luma: 3 launches, 2.569 ms GPU |
| 6 FFT 1D complex c2c (forward) | 1000003 | 0.5949 | 0.8662 | 1.46 | yes (max Δ 2.5e-3) | luma fft vs AF fft (cuFFT); luma: 4 launches, 0.594 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 1000003 | 0.5985 | 0.9213 | 1.54 | yes (max Δ 2.3e-9) | luma ifft vs AF ifft (cuFFT); luma: 4 launches, 0.596 ms GPU |
| 6 FFT 1D complex c2c (forward) | 1048576 | 0.1262 | 0.1684 | 1.33 | yes (max Δ 1.4e-3) | luma fft vs AF fft (cuFFT); luma: 2 launches, 0.125 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 1048576 | 0.1259 | 0.2183 | 1.73 | yes (max Δ 1.4e-9) | luma ifft vs AF ifft (cuFFT); luma: 2 launches, 0.124 ms GPU |
| 6 FFT 1D complex c2c (forward) | 16777216 | 2.295 | 3.046 | 1.33 | yes (max Δ 6.1e-3) | luma fft vs AF fft (cuFFT); luma: 3 launches, 2.261 ms GPU |
| 6 FFT 1D complex c2c (inverse) | 16777216 | 2.296 | 3.917 | 1.71 | yes (max Δ 3.6e-10) | luma ifft vs AF ifft (cuFFT); luma: 3 launches, 2.262 ms GPU |
| 6 FFT 1D real-to-complex | 1M | 0.0813 | 0.0960 | 1.18 | yes (max Δ 1.1e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 2 launches, 0.079 ms GPU |
| 6 FFT 1D real-to-complex | 16M | 1.326 | 1.493 | 1.13 | yes (max Δ 6.3e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 3 launches, 1.278 ms GPU |
| 6 FFT 1D real-to-complex | 1000003 | 0.5803 | 0.8909 | 1.54 | yes (max Δ 1.6e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 4 launches, 0.583 ms GPU |
| 6 FFT 1D real-to-complex | 1048576 | 0.0712 | 0.0777 | 1.09 | yes (max Δ 1.2e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 2 launches, 0.070 ms GPU |
| 6 FFT 1D real-to-complex | 16777216 | 1.262 | 1.517 | 1.20 | yes (max Δ 4.9e-3) | luma rfft vs AF fft_r2c (cuFFT R2C); luma: 3 launches, 1.231 ms GPU |
| 6 FFT 2D complex c2c (forward) | 2048 x 2048 | 0.4794 | 0.6141 | 1.28 | yes (max Δ 3.1e-3) | luma fft2 vs AF fft2; luma: 2 launches, 0.481 ms GPU |
| 6 FFT 2D complex c2c (inverse) | 2048 x 2048 | 0.4776 | 0.8247 | 1.73 | yes (max Δ 8.4e-10) | luma ifft2 vs AF ifft2; luma: 2 launches, 0.476 ms GPU |
| 6 FFT 3D complex c2c (forward) | 256^3 | 2.296 | 3.038 | 1.32 | yes (max Δ 7.1e-3) | luma fft3 vs AF fft3; luma: 3 launches, 2.257 ms GPU |
| 6 FFT convolution 2D (real) | 2048x2048 (x) 15x15 | 1.596 | 4.259 | 2.67 | yes (max Δ 1.7e-5) | luma fft_convolve (same) vs AF fft_convolve (cuFFT); luma: 14 launches, 1.640 ms GPU |
| 6 FFT convolution 2D (real) | 4096x4096 (x) 31x31 | 10.22 | 20.23 | 1.98 | yes (max Δ 4.2e-5) | luma fft_convolve (same) vs AF fft_convolve (cuFFT); luma: 15 launches, 10.365 ms GPU |
| 6 FFT convolution 3D (real) | 256x256x256 (x) 9x9x9 | 6.790 | 35.15 | 5.18 | yes (max Δ 3.2e-5) | luma fft_convolve (same) vs AF fft_convolve (cuFFT); luma: 14 launches, 6.857 ms GPU |
| 7 sort f32 | 10M | 1.263 | 1.351 | 1.07 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 6 launches, 1.259 ms GPU |
| 7 argsort f32 | 10M | 1.869 | 2.404 | 1.29 | luma valid permutation; AF valid permutation | luma argsort returns indices; AF sort_index also materialises the sorted values; luma: 6 launches, 1.872 ms GPU |
| 7 sort_by_key f32 keys, f32 values | 10M | 2.122 | 2.585 | 1.22 | yes (max Δ 0.0e0); luma values follow keys; AF values follow keys | luma sort_by_key (keys and values move together in the radix passes) vs AF sort_by_key; luma: 6 launches, 2.043 ms GPU |
| 7 sort f32 | 100M | 13.01 | 13.18 | 1.01 | yes (max Δ 0.0e0); sorted | luma: 6 launches, 12.922 ms GPU |
| 7 sort along axis (each row) | 1M rows x 64 | 3.280 | 27.41 | 8.36 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 3.229 ms GPU |
| 8 cumsum f32 | 100M | 3.377 | 4.672 | 1.38 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | +-1 input (exact sums); luma: 5 launches, 3.343 ms GPU |
| 8 cumsum along axis 0 (contiguous lines) | 4096 x 4096 | 0.3847 | 0.3996 | 1.04 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | +-1 input (exact sums); luma: 1 launches, 0.381 ms GPU |
| 8 cumsum along axis 1 (strided) | 4096 x 4096 | 0.5744 | 0.7555 | 1.32 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | +-1 input (exact sums); luma: 3 launches, 0.574 ms GPU |
| 9 histogram 256 bins | 10M f32 in [0,1) | 0.1223 | 0.1249 | 1.02 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 0.0e0; AF vs f64 ref max Δ 0.0e0 | edge rounding may move a few values between neighbouring bins; luma: 1 launches, 0.115 ms GPU |
| 10 gather (take / lookup) | 10M random indices into 10M | 2.321 | 3.463 | 1.49 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 2.279 ms GPU |
| 10 bincount (count into 64K bins) | 64M u32 keys | 2.065 | 2.022 | 0.98 | luma vs f64 ref max Δ 0.0e0; AF vs f64 ref max Δ 0.0e0 | luma bincount (atomic scatter-add of 1) vs AF histogram over u32 keys, 65536 bins: the only AF equivalent (unit weights); luma: 1 launches, 2.021 ms GPU |
| 10 scatter-add f32 (weighted) into 64K bins | 64M | 2.242 | 19.05 | 8.50 | luma vs f64 ref max Δ 9.1e-4; AF vs f64 ref max Δ 9.6e-5 | AF has no scatter-add: AF side is sort_by_key + sum_by_key (a different algorithm; valid because every bin is occupied); luma: 1 launches, 2.196 ms GPU |
| 11 stencil: 5-pt Jacobi, luma iterate_all | 2048 x 2048, 100 iterations | 7.042 | 15.89 | 2.26 | yes (max Δ 0.0e0) | periodic (shift); luma: recorded once, replayed as a fused loop; AF: shift kernels + fused add, evaluated every step; luma: 40 launches, 6.930 ms GPU |
| 11 stencil: 5-pt Jacobi, luma eval per step | 2048 x 2048, 100 iterations | 7.369 | 15.67 | 2.13 | yes (max Δ 0.0e0) | periodic (shift); one eval per step on both sides; AF launches each step (4 shift copies + 1 fused add), luma postpones and fuses evals while the GPU is busy (documented Array::eval behaviour); luma: 17 launches, 7.565 ms GPU |
| 11 stencil: 5-pt Jacobi, convolve2 variant | 2048 x 2048, 100 iterations | 14.32 | 30.10 | 2.10 | yes (max Δ 2.4e-7) | zero boundary: luma iterate_all (shift_fill) vs AF convolve2 3x3 (spatial) + fused add per step; luma: 100 launches, 14.501 ms GPU |
| 12 select(mask, a, b) | 10M (50% true) | 0.4438 | 0.4444 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | mask computed from x inside the timed call; luma: 1 launches, 0.438 ms GPU |
| 12 filter (mask compaction) | 10M (50% true) | 0.3315 | 1.368 | 4.13 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma filter vs AF where + lookup (y(mask)); both sizes data-dependent, result stays on device; luma: 7 launches, 0.331 ms GPU |
| 12 where / nonzero (indices) | 10M (50% true) | 0.2201 | 0.6039 | 2.74 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 7 launches, 0.212 ms GPU |
| 20 tile (4x4 of a matrix) | [1024,1024] -> [4096,4096] | 0.2097 | 0.2287 | 1.09 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.205 ms GPU |
| 20b tile (vector repeated) | 1000 x 16384 = 16.4M | 0.1853 | 0.3385 | 1.83 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.179 ms GPU |
| 21 diag extract (k = 100) | [8192,8192] -> 8092 | 0.0086 | 0.0071 | 0.83 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.005 ms GPU |
| 21b diag extract (k = 0) | [8192,8192] -> 8192 | 0.0079 | 0.0069 | 0.87 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.005 ms GPU |
| 21c diag extract (batch of 16) | [1024,1024,16] -> [1024,1,16] | 0.0096 | 0.0086 | 0.90 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.006 ms GPU |
| 22 diag create (vector -> matrix) | 4096 -> [4096,4096] | 0.1905 | 0.1879 | 0.99 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.185 ms GPU |
| 23 identity | [4096,4096] | 0.1891 | 0.2446 | 1.29 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.183 ms GPU |
| 24 lower | [4096,4096] | 0.2915 | 0.2925 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.286 ms GPU |
| 25 upper, unit diagonal | [4096,4096] | 0.2923 | 0.2905 | 0.99 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.286 ms GPU |
| 26 iota (tiled) | [1024,1024] x 4x4 | 0.1895 | 0.1898 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | values up to 2^20: exact in f32; luma: 1 launches, 0.182 ms GPU |
| 26b iota (untiled) | 16.8M | 0.1880 | 0.2480 | 1.32 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ramp 0..2^24: exact in f32; luma: 1 launches, 0.183 ms GPU |
| 27 replace (array) | 16.8M | 0.6002 | 0.6536 | 1.09 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: new array; AF: in place on its own array (the condition does not change, so repeats are idempotent); luma: 1 launches, 0.559 ms GPU |
| 27b replace (scalar) | 16.8M | 0.3875 | 0.4346 | 1.12 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: new array; AF: replace_scalar in place; luma: 1 launches, 0.390 ms GPU |
| 28 diff1 (vector) | 16.8M | 0.3825 | 2.431 | 6.36 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 29 diff2 (vector) | 16.8M | 0.3840 | 2.435 | 6.34 | yes (max Δ 1.2e-7); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 28b diff1 along dim 1 | [4096,4096] -> [4096,4095] | 0.3815 | 0.3825 | 1.00 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 28c diff1 along dim 0 | [4096,4096] -> [4095,4096] | 0.3801 | 0.3834 | 1.01 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.376 ms GPU |
| 14 scan_by_key (add) f32, u32 keys | 10M | 0.4590 | 0.5077 | 1.11 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; +-1 values (exact sums); luma cumsum_by_key; luma: 3 launches, 0.452 ms GPU |
| 14 sum_by_key f32, u32 keys | 10M | 0.3973 | 0.7113 | 1.79 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; results stay on the device, the run count is read back by both; luma: 11 launches, 0.392 ms GPU |
| 14 max_by_key f32, u32 keys | 10M | 0.4253 | 0.7192 | 1.69 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma: 12 launches, 0.422 ms GPU |
| 14 count_by_key (non-zero values), u32 keys | 10M | 0.6800 | 0.7715 | 1.13 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma: 12 launches, 0.522 ms GPU |
| 14 product_by_key f32, u32 keys | 10M | 0.7670 | 0.7842 | 1.02 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; +-1 values (exact products); luma: scan_by_key with * read at the run ends; luma: 14 launches, 0.681 ms GPU |
| 14 min_by_key f32, u32 keys | 10M | 0.5012 | 0.7737 | 1.54 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma: 12 launches, 0.417 ms GPU |
| 14 any_true_by_key f32 0/1 values, u32 keys | 10M | 0.6704 | 0.7571 | 1.13 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma checked against a host reference (ArrayFire's result type is not read back); luma: 13 launches, 0.535 ms GPU |
| 14 all_true_by_key f32 0/1 values, u32 keys | 10M | 0.6885 | 0.7836 | 1.14 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | runs of about 100 equal keys; luma checked against a host reference (ArrayFire's result type is not read back); luma: 13 launches, 0.527 ms GPU |
| 15 set_unique u32 (unsorted input) | 4M | 0.6968 | 0.7289 | 1.05 | yes (max Δ 0.0e0) | luma: 11 launches, 0.678 ms GPU |
| 15 set_union u32 (unsorted inputs) | 4M | 1.193 | 1.545 | 1.30 | yes (max Δ 0.0e0) | two sets of the same size, duplicates inside each; luma: 14 launches, 1.206 ms GPU |
| 15 set_intersect u32 (unsorted inputs) | 4M | 1.163 | 1.494 | 1.28 | yes (max Δ 0.0e0) | two sets of the same size, duplicates inside each; luma: 14 launches, 1.182 ms GPU |
| 15 set_union u32 (sorted, distinct: is_unique) | 3181963 | 0.1761 | 0.1934 | 1.10 | yes (max Δ 0.0e0) | luma: 2 launches, 0.176 ms GPU |
| 15 set_intersect u32 (sorted, distinct: is_unique) | 3181963 | 0.1395 | 0.1540 | 1.10 | yes (max Δ 0.0e0) | luma: 2 launches, 0.126 ms GPU |
| 13 MLP SGD step, f32 | 784-512-512-10, batch 256 | 0.5503 | 0.4849 | 0.88 | yes (max Δ 2.4e-7); yes (max Δ 3.7e-9); all 6 params + loss compared; luma loss 2.3219, AF 2.3219; rms step 1.2e-2 | both f32 (luma matmul_f32, AF sgemm); luma: 34 launches, 0.373 ms GPU |
| 13 MLP SGD step, TF32 | 784-512-512-10, batch 256 | 0.7002 | 0.4672 | 0.67 | yes (max Δ 2.4e-6); yes (max Δ 6.4e-5); all 6 params + loss compared; luma loss 2.3219, AF 2.3219; rms step 1.2e-2; max deviation of the TF32 step from the AF f32 step: luma 1.7e-4, AF 1.7e-4 | both TF32 where eligible (luma: dims that are multiples of 4 and >= 32; the 10-class products stay f32); luma: 31 launches, 0.326 ms GPU |
| 13 conv2 3x3 | 1920x1080 | 0.0651 | 0.1046 | 1.61 | yes (max Δ 7.2e-7) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.057 ms GPU |
| 13 conv2 7x7 | 1920x1080 | 0.0917 | 0.1879 | 2.05 | yes (max Δ 2.4e-6) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.083 ms GPU |
| 13 conv2 15x15 | 1920x1080 | 0.2359 | 0.6064 | 2.57 | yes (max Δ 1.5e-5) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.223 ms GPU |
| 13 conv2_sep 5 | 1920x1080 | 0.1123 | 0.1437 | 1.28 | yes (max Δ 1.8e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.108 ms GPU |
| 13 conv2_sep 15 | 1920x1080 | 0.1259 | 0.1924 | 1.53 | yes (max Δ 2.4e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.121 ms GPU |
| 13 medfilt2 3x3 | 1920x1080 | 0.0620 | 0.0931 | 1.50 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.056 ms GPU |
| 13 medfilt2 5x5 | 1920x1080 | 0.1422 | 0.2219 | 1.56 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.133 ms GPU |
| 13 medfilt2 7x7 | 1920x1080 | 1.144 | 12.82 | 11.21 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 1.453 ms GPU |
| 13 minfilt 3x3 | 1920x1080 | 0.0630 | 0.0982 | 1.56 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.056 ms GPU |
| 13 maxfilt 3x3 | 1920x1080 | 0.0625 | 0.0977 | 1.56 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.057 ms GPU |
| 13 minfilt 15x15 | 1920x1080 | 0.1142 | 0.6055 | 5.30 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.113 ms GPU |
| 13 maxfilt 15x15 | 1920x1080 | 0.1137 | 0.6033 | 5.31 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.112 ms GPU |
| 13 dilate 3x3 cross | 1920x1080 | 0.0574 | 0.0841 | 1.46 | yes (max Δ 0.0e0) | luma: 1 launches, 0.053 ms GPU |
| 13 erode 3x3 cross | 1920x1080 | 0.0572 | 0.0827 | 1.45 | yes (max Δ 0.0e0) | luma: 1 launches, 0.052 ms GPU |
| 13 sobel (dx, dy) | 1920x1080 | 0.0781 | 0.0890 | 1.14 | yes (max Δ 4.8e-7); yes (max Δ 4.8e-7) | both derivatives; interior compared (the borders differ by convention); luma: 1 launches, 0.073 ms GPU |
| 13 grad (dx, dy) | 1920x1080 | 0.0776 | 0.0820 | 1.06 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.073 ms GPU |
| 13 bilateral | 1920x1080 | 0.2815 | 0.3305 | 1.17 | yes (max Δ 4.2e-7) | spatial sigma 2, range sigma 0.1; luma: 1 launches, 0.278 ms GPU |
| 13 sat | 1920x1080 | 0.1218 | 0.1750 | 1.44 | yes (max Δ 1.9e-1) | f32 running sums; summation orders differ; luma: 3 launches, 0.121 ms GPU |
| 13 hist_equal | 1920x1080 | 0.0796 | 0.3054 | 3.84 | yes (max Δ 0.0e0) | same histogram on both sides; lookup by the bin of every pixel; luma: 4 launches, 0.062 ms GPU |
| 13 moments (M00 M01 M10 M11) | 1920x1080 | 0.0639 | 0.6950 | 10.87 | yes (max Δ 2.6e5) | both read the four sums back (ArrayFire's reductions end in a host read); luma: 9 launches, 0.153 ms GPU |
| 14 rgb2gray | 1920x1080 | 0.0984 | 0.1011 | 1.03 | yes (max Δ 0.0e0) | luma: 1 launches, 0.096 ms GPU |
| 14 rgb2hsv | 1920x1080 | 0.1463 | 0.1477 | 1.01 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.142 ms GPU |
| 14 hsv2rgb | 1920x1080 | 0.1462 | 0.1473 | 1.01 | yes (max Δ 0.0e0) | luma: 1 launches, 0.142 ms GPU |
| 14 rgb2ycbcr 601 | 1920x1080 | 0.1462 | 0.1539 | 1.05 | yes (max Δ 3.1e-5) | luma: 1 launches, 0.142 ms GPU |
| 14 ycbcr2rgb 601 | 1920x1080 | 0.1464 | 0.1519 | 1.04 | yes (max Δ 3.6e-7) | luma: 1 launches, 0.142 ms GPU |
| 14 unwrap 3x3 | 1920x1080 | 0.3800 | 0.7785 | 2.05 | yes (max Δ 0.0e0) | column layout, pad 1; luma: 1 launches, 0.377 ms GPU |
| 14 wrap 3x3 | 1920x1080 | 0.2373 | 0.2994 | 1.26 | yes (max Δ 0.0e0) | sum of overlapping windows (luma gathers, AF scatters); luma: 1 launches, 0.234 ms GPU |
| 13 conv2 3x3 | 3840x2160 | 0.1945 | 0.3365 | 1.73 | yes (max Δ 7.2e-7) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.190 ms GPU |
| 13 conv2 7x7 | 3840x2160 | 0.2854 | 0.6769 | 2.37 | yes (max Δ 2.4e-6) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.283 ms GPU |
| 13 conv2 15x15 | 3840x2160 | 0.8740 | 2.155 | 2.47 | yes (max Δ 1.7e-5) | luma cross-correlation = AF convolve2 (spatial) with the flipped kernel; zero border, same size; luma: 1 launches, 0.826 ms GPU |
| 13 conv2_sep 5 | 3840x2160 | 0.3817 | 0.4639 | 1.22 | yes (max Δ 1.8e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.379 ms GPU |
| 13 conv2_sep 15 | 3840x2160 | 0.4243 | 0.6466 | 1.52 | yes (max Δ 2.4e-7) | symmetric Gaussian taps along both axes; luma: 2 launches, 0.424 ms GPU |
| 13 medfilt2 3x3 | 3840x2160 | 0.1947 | 0.3271 | 1.68 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.191 ms GPU |
| 13 medfilt2 5x5 | 3840x2160 | 0.5198 | 0.8403 | 1.62 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 0.464 ms GPU |
| 13 medfilt2 7x7 | 3840x2160 | 3.805 | 49.62 | 13.04 | yes (max Δ 0.0e0) | zero border; luma: 1 launches, 3.722 ms GPU |
| 13 minfilt 3x3 | 3840x2160 | 0.1951 | 0.2895 | 1.48 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.191 ms GPU |
| 13 maxfilt 3x3 | 3840x2160 | 0.1945 | 0.2905 | 1.49 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 1 launches, 0.190 ms GPU |
| 13 minfilt 15x15 | 3840x2160 | 0.3930 | 2.122 | 5.40 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.391 ms GPU |
| 13 maxfilt 15x15 | 3840x2160 | 0.3942 | 2.146 | 5.44 | yes (max Δ 0.0e0) | cells outside the image ignored (AF's only mode); luma: 2 launches, 0.391 ms GPU |
| 13 dilate 3x3 cross | 3840x2160 | 0.1947 | 0.2907 | 1.49 | yes (max Δ 0.0e0) | luma: 1 launches, 0.190 ms GPU |
| 13 erode 3x3 cross | 3840x2160 | 0.1948 | 0.2849 | 1.46 | yes (max Δ 0.0e0) | luma: 1 launches, 0.191 ms GPU |
| 13 sobel (dx, dy) | 3840x2160 | 0.2849 | 0.3170 | 1.11 | yes (max Δ 4.8e-7); yes (max Δ 4.8e-7) | both derivatives; interior compared (the borders differ by convention); luma: 1 launches, 0.280 ms GPU |
| 13 grad (dx, dy) | 3840x2160 | 0.2850 | 0.2966 | 1.04 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | luma: 1 launches, 0.281 ms GPU |
| 13 bilateral | 3840x2160 | 1.079 | 1.256 | 1.16 | yes (max Δ 4.8e-7) | spatial sigma 2, range sigma 0.1; luma: 1 launches, 1.026 ms GPU |
| 13 sat | 3840x2160 | 0.4094 | 0.6071 | 1.48 | yes (max Δ 1.0e0) | f32 running sums; summation orders differ; luma: 3 launches, 0.410 ms GPU |
| 13 hist_equal | 3840x2160 | 0.2213 | 1.119 | 5.06 | yes (max Δ 3.1e-5) | same histogram on both sides; lookup by the bin of every pixel; luma: 4 launches, 0.200 ms GPU |
| 13 moments (M00 M01 M10 M11) | 3840x2160 | 0.1394 | 2.504 | 17.96 | yes (max Δ 8.9e6) | both read the four sums back (ArrayFire's reductions end in a host read); luma: 9 launches, 0.421 ms GPU |
| 14 rgb2gray | 3840x2160 | 0.3687 | 0.3717 | 1.01 | yes (max Δ 0.0e0) | luma: 1 launches, 0.366 ms GPU |
| 14 rgb2hsv | 3840x2160 | 0.6014 | 0.5993 | 1.00 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.561 ms GPU |
| 14 hsv2rgb | 3840x2160 | 0.6016 | 0.5992 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.560 ms GPU |
| 14 rgb2ycbcr 601 | 3840x2160 | 0.6020 | 0.6086 | 1.01 | yes (max Δ 3.4e-5) | luma: 1 launches, 0.562 ms GPU |
| 14 ycbcr2rgb 601 | 3840x2160 | 0.6017 | 0.6069 | 1.01 | yes (max Δ 3.6e-7) | luma: 1 launches, 0.560 ms GPU |
| 14 unwrap 3x3 | 3840x2160 | 1.547 | 3.007 | 1.94 | yes (max Δ 0.0e0) | column layout, pad 1; luma: 1 launches, 1.507 ms GPU |
| 14 wrap 3x3 | 3840x2160 | 0.9516 | 1.262 | 1.33 | yes (max Δ 0.0e0) | sum of overlapping windows (luma gathers, AF scatters); luma: 1 launches, 0.911 ms GPU |
| 13 gaussian_kernel 5x5 |  | 0.0055 | 0.0309 | 5.58 | yes (max Δ 3.7e-9) | default sigma; the result stays on the device; luma: 0 launches, 0.000 ms GPU |
| 13 gaussian_kernel 15x15 |  | 0.0059 | 0.0312 | 5.26 | yes (max Δ 1.9e-9) | default sigma; the result stays on the device; luma: 0 launches, 0.000 ms GPU |
| 13 gaussian_kernel 31x31 |  | 0.0073 | 0.0390 | 5.36 | yes (max Δ 4.7e-10) | default sigma; the result stays on the device; luma: 0 launches, 0.000 ms GPU |
| 13 conv3 3x3x3 | 256^3 | 1.101 | 1.690 | 1.54 | yes (max Δ 1.2e-6) | flipped kernel for AF; zero border; luma: 1 launches, 1.060 ms GPU |
| 13 conv3 5x5x5 | 256^3 | 3.219 | 4.105 | 1.28 | yes (max Δ 9.1e-6) | flipped kernel for AF; zero border; luma: 1 launches, 3.251 ms GPU |
| 13 dilate3 3x3x3 (6-neighbourhood) | 256^3 | 0.9833 | 1.260 | 1.28 | yes (max Δ 0.0e0) | luma: 1 launches, 0.932 ms GPU |
| 13 erode3 3x3x3 (6-neighbourhood) | 256^3 | 0.9733 | 1.250 | 1.28 | yes (max Δ 0.0e0) | luma: 1 launches, 0.932 ms GPU |
| 16 upload s16 (host to device) | 1024 x 32768 (32M elements) | 6.959 | 5.558 | 0.80 | yes (identical) | allocation, copy and evaluation; the host slice is the same; luma: 0 launches, 0.000 ms GPU |
| 17 sum of s16 (read as 2 bytes, 32-bit sum) | 1024 x 32768 (32M elements) | 0.2043 | 0.2022 | 0.99 | yes (sum -86234637) | luma: Array<i16>::sum (i32); ArrayFire: sum_all of the s16 array; luma: 1 launches, 0.194 ms GPU |
| 18 cast s16 to f32 + sum | 1024 x 32768 (32M elements) | 0.2041 | 0.9471 | 4.64 | yes (sum -86234637) | luma: the cast is fused into the reduction; ArrayFire: cast (a 4-byte array) then sum_all; luma: 1 launches, 0.193 ms GPU |
| 19 per-column mean + var of s16 | 1024 x 32768 (32M elements) | 0.2403 | 2.382 | 9.91 | yes (max Δ 3.1e-5); yes (max Δ 5.1e0); luma mean vs f64 ref max Δ 0.0e0; luma var vs f64 ref max Δ 5.1e0 | population variance over the traces (axis 1); both results evaluated together; luma: 5 launches, 0.419 ms GPU |
| 20 per-column mean + var of f32 (same data) | 1024 x 32768 (32M elements) | 0.4179 | 1.935 | 4.63 | same data as 19 | the 4-byte baseline of 19; luma: 5 launches, 0.775 ms GPU |
| 21 histogram of u8 (256 bins) | 38M bytes | 0.2009 | 0.4548 | 2.26 | yes (exact) | luma: Array<u8>::histogram; ArrayFire: histogram of the u8 array over [0, 256); luma: 1 launches, 0.195 ms GPU |
| 22 histogram of u16 (16384 bins) | 38M values | 1.347 | 1.320 | 0.98 | yes (exact) | luma: Array<u16>::bincount; ArrayFire: histogram of the u16 array over [0, 16384); luma: 1 launches, 1.296 ms GPU |
| 7 math asin | 16M | 0.3650 | 0.3646 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.360 ms GPU |
| 7 math acos | 16M | 0.3649 | 0.3645 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math atan | 16M | 0.3650 | 0.3649 | 1.00 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.361 ms GPU |
| 7 math sinh | 16M | 0.3647 | 0.3649 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.360 ms GPU |
| 7 math cosh | 16M | 0.3652 | 0.3646 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.360 ms GPU |
| 7 math asinh | 16M | 0.3640 | 0.3643 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math acosh | 16M | 0.3645 | 0.3644 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.358 ms GPU |
| 7 math atanh | 16M | 0.3648 | 0.3645 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.359 ms GPU |
| 7 math erf | 16M | 0.3643 | 0.3646 | 1.00 | yes (max Δ 1.8e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math erfc | 16M | 0.3615 | 0.3645 | 1.01 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.357 ms GPU |
| 7 math sigmoid | 16M | 0.3654 | 0.3646 | 1.00 | yes (max Δ 1.8e-7) | luma: 1 launches, 0.361 ms GPU |
| 7 math log2 | 16M | 0.3653 | 0.3647 | 1.00 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math log10 | 16M | 0.3655 | 0.3646 | 1.00 | yes (max Δ 2.4e-7) | luma: 1 launches, 0.359 ms GPU |
| 7 math rsqrt | 16M | 0.3656 | 0.3645 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.360 ms GPU |
| 7 math cbrt | 16M | 0.3646 | 0.3645 | 1.00 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.360 ms GPU |
| 7 math lgamma | 16M | 0.3674 | 0.3730 | 1.02 | yes (max Δ 2.3e-5) | luma: 1 launches, 0.364 ms GPU |
| 7 math tgamma | 16M | 0.3725 | 0.3831 | 1.03 | yes (max Δ 1.7e26) | luma: 1 launches, 0.367 ms GPU |
| 7 math pow2 | 16M | 0.3656 | 0.3644 | 1.00 | yes (max Δ 1.2e-4) | luma: 1 launches, 0.362 ms GPU |
| 7 math fused chain asinh(erf(x)) * 2 + sigmoid(x) | 16M | 0.3959 | 0.3686 | 0.93 | yes (max Δ 4.8e-7) | luma: 1 launches, 0.388 ms GPU |
| 7 math pow(array, array) | 16M | 0.5789 | 0.5771 | 1.00 | yes (max Δ 5.3e-5) | luma: 1 launches, 0.535 ms GPU |
| 7 math pow(array, scalar 2.5) | 16M | 0.3655 | 0.3634 | 0.99 | yes (max Δ 1.1e-5) | luma: 1 launches, 0.360 ms GPU |
| 7 math root(3, x) | 16M | 0.3652 | 0.3648 | 1.00 | yes (max Δ 2.4e-7) | AF takes an array of exponents (constant 3); luma: 1 launches, 0.359 ms GPU |
| 7 math mod(array, array) | 16M | 0.5794 | 0.5785 | 1.00 | yes (max Δ 0.0e0) | positive operands; luma: 1 launches, 0.533 ms GPU |
| 7 math clamp(x, lo array, hi array) | 16M | 0.7438 | 0.7437 | 1.00 | yes (max Δ 0.0e0) | luma: 1 launches, 0.700 ms GPU |
| 7 math iszero | 16M | 0.1935 | 0.2255 | 1.17 | yes (max Δ 0.0e0) | luma: 1 launches, 0.188 ms GPU |
| sparse banded CSR A x (SpMV) | 200000 rows, 999994 nnz | 0.0390 | 0.0526 | 1.35 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.035 ms GPU |
| sparse banded CSR A^T x (SpMV) | 200000 rows, 999994 nnz | 0.0393 | 0.0475 | 1.21 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.035 ms GPU |
| sparse banded CSR A X (SpMM, 16 columns) | 200000 rows, 999994 nnz | 0.1236 | 0.2244 | 1.82 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.119 ms GPU |
| sparse banded COO A x (SpMV) | 200000 rows, 999994 nnz | 0.0375 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse banded CSC A x (SpMV) | 200000 rows, 999994 nnz | 0.0372 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSR A x (SpMV) | 100000 rows, 1117185 nnz | 0.0579 | 0.0598 | 1.03 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 2 launches, 0.056 ms GPU |
| sparse powerlaw CSR A^T x (SpMV) | 100000 rows, 1117185 nnz | 0.0488 | 0.0590 | 1.21 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.044 ms GPU |
| sparse powerlaw CSR A X (SpMM, 16 columns) | 100000 rows, 1117185 nnz | 0.2782 | 1.296 | 4.66 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 3 launches, 0.276 ms GPU |
| sparse powerlaw COO A x (SpMV) | 100000 rows, 1117185 nnz | 0.0566 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSC A x (SpMV) | 100000 rows, 1117185 nnz | 0.0552 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSR A x (SpMV) | 60000 rows, 959196 nnz | 0.0419 | 0.0539 | 1.29 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.038 ms GPU |
| sparse uniform CSR A^T x (SpMV) | 60000 rows, 959196 nnz | 0.0418 | 0.0517 | 1.24 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.037 ms GPU |
| sparse uniform CSR A X (SpMM, 16 columns) | 60000 rows, 959196 nnz | 0.1054 | 0.5521 | 5.24 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.102 ms GPU |
| sparse uniform COO A x (SpMV) | 60000 rows, 959196 nnz | 0.0446 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSC A x (SpMV) | 60000 rows, 959196 nnz | 0.0429 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse banded CSR A x (SpMV) | 2M rows, 9999994 nnz | 0.2957 | 0.3951 | 1.34 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.292 ms GPU |
| sparse banded CSR A^T x (SpMV) | 2M rows, 9999994 nnz | 0.2956 | 0.3533 | 1.20 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.291 ms GPU |
| sparse banded CSR A X (SpMM, 16 columns) | 2M rows, 9999994 nnz | 1.211 | 2.139 | 1.77 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 1.168 ms GPU |
| sparse banded COO A x (SpMV) | 2M rows, 9999994 nnz | 0.2932 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse banded CSC A x (SpMV) | 2M rows, 9999994 nnz | 0.2934 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSR A x (SpMV) | 800000 rows, 9165569 nnz | 0.3732 | 0.3795 | 1.02 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 2 launches, 0.372 ms GPU |
| sparse powerlaw CSR A^T x (SpMV) | 800000 rows, 9165569 nnz | 0.4245 | 0.8591 | 2.02 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.420 ms GPU |
| sparse powerlaw CSR A X (SpMM, 16 columns) | 800000 rows, 9165569 nnz | 2.700 | 32.54 | 12.05 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 3 launches, 2.707 ms GPU |
| sparse powerlaw COO A x (SpMV) | 800000 rows, 9165569 nnz | 0.3754 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse powerlaw CSC A x (SpMV) | 800000 rows, 9165569 nnz | 0.3762 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSR A x (SpMV) | 600000 rows, 9598061 nnz | 0.3781 | 0.3942 | 1.04 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.376 ms GPU |
| sparse uniform CSR A^T x (SpMV) | 600000 rows, 9598061 nnz | 0.3694 | 0.4412 | 1.19 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 0.369 ms GPU |
| sparse uniform CSR A X (SpMM, 16 columns) | 600000 rows, 9598061 nnz | 2.377 | 33.40 | 14.05 | luma vs f64 ref max Δ 0.0e0; AF side vs f64 ref max Δ 0.0e0 | AF = ArrayFire matmul; luma: 1 launches, 2.335 ms GPU |
| sparse uniform COO A x (SpMV) | 600000 rows, 9598061 nnz | 0.3773 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse uniform CSC A x (SpMV) | 600000 rows, 9598061 nnz | 0.3769 | n/a | n/a | n/a (one side only) | ArrayFire matmul needs a CSR left operand |
| sparse convert CSR -> CSC | 800000 rows, 9165569 nnz | 2.993 | 5.411 | 1.81 | yes (identical arrays) | AF column = cusparseCsr2cscEx2 called directly (ArrayFire's sparseConvertTo fails on this install); luma: 11 launches, 2.995 ms GPU |
| sparse convert CSR -> COO | 800000 rows, 9165569 nnz | 0.3787 | n/a | n/a | n/a (one side only) | ArrayFire sparseConvertTo CSR -> COO segfaults on this install; no reference measured |
| sparse from triplets (COO -> CSR) | 800000 rows, 9165569 nnz | 2.982 | n/a | n/a | n/a (one side only) | ArrayFire's COO -> CSR conversion segfaults on this install; no reference measured |
| sparse from dense (dense -> CSR) | 4096 x 4096 dense, 322128 nnz | 0.3833 | n/a | n/a | n/a (one side only) | ArrayFire sparse(dense) segfaults on this install; no reference measured |
| sparse to dense (CSR -> dense) | 4096 x 4096 dense, 322128 nnz | 0.2689 | n/a | n/a | n/a (one side only) | ArrayFire dense(sparse) segfaults on this install; no reference measured |
| sparse .* dense | 4096 x 4096 dense, 322128 nnz | 0.0513 | n/a | n/a | n/a (one side only) | ArrayFire sparse .* dense unavailable: no AF row |
| sparse + dense | 4096 x 4096 dense, 322128 nnz | 0.4668 | n/a | n/a | n/a (one side only) | ArrayFire sparse + dense unavailable: no AF row |
| 15 fast 9 | 1920x1080 | 0.2064 | 0.3070 | 1.49 | luma 50086 points, ArrayFire 49935: 49814 same score, 118 other score, 3 missing, 154 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.193 ms GPU |
| 15 fast 12 | 1920x1080 | 0.2031 | 0.3000 | 1.48 | luma 20631 points, ArrayFire 20609: 20609 same score, 0 other score, 0 missing, 22 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.191 ms GPU |
| 15 fast 9 without non-max | 1920x1080 | 0.2069 | 0.2875 | 1.39 | luma 196781 points, ArrayFire 196512: 195994 same score, 518 other score, 0 missing, 269 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.191 ms GPU |
| 15 fast 9 | 3840x2160 | 0.7601 | 1.114 | 1.47 | luma 201534 points, ArrayFire 201201: 200702 same score, 480 other score, 19 missing, 352 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.745 ms GPU |
| 15 fast 12 | 3840x2160 | 0.7547 | 1.110 | 1.47 | luma 83756 points, ArrayFire 83710: 83710 same score, 0 other score, 0 missing, 46 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.746 ms GPU |
| 15 fast 9 without non-max | 3840x2160 | 0.7540 | 1.039 | 1.38 | luma 792282 points, ArrayFire 791603: 789577 same score, 2026 other score, 0 missing, 679 extra | threshold 20, edge 3, at most 20% of the pixels; both read the point count back; luma: 4 launches, 0.735 ms GPU |
| 15 homography RANSAC | 1000 points | 0.0535 | 1.333 | 24.92 | luma 800 inliers, max error 1.58e-3 px; ArrayFire 800 inliers, max error 1.49e-4 px (true inliers 800) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 0.048 ms GPU |
| 15 homography LMedS | 1000 points | 0.2510 | 1.254 | 5.00 | luma 799 inliers, max error 7.69e-5 px; ArrayFire 800 inliers, max error 2.00e-4 px (true inliers 800) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 0.246 ms GPU |
| 15 homography RANSAC | 10000 points | 0.1025 | 2.689 | 26.23 | luma 8000 inliers, max error 4.31e-4 px; ArrayFire 8000 inliers, max error 9.15e-3 px (true inliers 8000) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 0.095 ms GPU |
| 15 homography LMedS | 10000 points | 1.775 | 3.304 | 1.86 | luma 7998 inliers, max error 7.21e-5 px; ArrayFire 8000 inliers, max error 2.32e-4 px (true inliers 8000) | 1000 iterations, inlier threshold 3; both read the inlier count back; luma: 2 launches, 1.750 ms GPU |
| 14 harris 500 (sigma 1) | 1920x1080 | 0.4154 | 0.8476 | 2.04 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 4.1e-7 relative (to the larger of the score and the floor) | Gaussian window of 5 cells; the strongest 500, descending; same corners as ArrayFire, order of ties may differ; luma: 12 launches, 0.416 ms GPU |
| 14 harris all >= 1e5 (sigma 1) | 1920x1080 | 0.3138 | 0.7706 | 2.46 | 4671 corners (ArrayFire 4671), 0 only in luma, 0 only in ArrayFire, scores of the common ones within 7.0e-7 relative (to the larger of the score and the floor) | every corner of response >= 1e5; ArrayFire lists them by column, luma by tile; luma: 6 launches, 0.248 ms GPU |
| 14 harris box 3 | 1920x1080 | 0.3191 | 2.875 | 9.01 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 0.0e0 relative (to the larger of the score and the floor) | window of 3 equal weights (block_size 3, sigma < 0.5); luma: 12 launches, 0.316 ms GPU |
| 14 harris sigma 3 | 1920x1080 | 0.8285 | 2.939 | 3.55 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 4.0e-7 relative (to the larger of the score and the floor) | Gaussian window of 17 cells; luma: 7 launches, 0.819 ms GPU |
| 14 harris 500, no noise | 1920x1080 | 0.3558 | 2.848 | 8.01 | 500 corners (ArrayFire 500), 5 only in luma, 5 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 3.1e-7 relative (to the larger of the score and the floor) | image of blocks without noise (few corners); the strongest 500; luma: 7 launches, 0.348 ms GPU |
| 14 susan r3 | 1920x1080 | 0.2127 | 1.109 | 5.21 | 4538 corners (ArrayFire 4540), 0 only in luma, 2 only in ArrayFire, scores of the common ones within 7.3e-5 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 0.204 ms GPU |
| 14 susan r5 | 1920x1080 | 0.4127 | 2.389 | 5.79 | 4833 corners (ArrayFire 4832), 2 only in luma, 1 only in ArrayFire, scores of the common ones within 7.5e-5 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 0.405 ms GPU |
| 14 dog 1-2 | 1920x1080 | 0.0644 | 1.009 | 15.67 | yes (max Δ 1.2e-4) | zero border, same size; luma: 1 launches, 0.059 ms GPU |
| 14 dog 3-5 | 1920x1080 | 0.1080 | 1.252 | 11.59 | yes (max Δ 2.3e-4) | zero border, same size; luma: 1 launches, 0.101 ms GPU |
| 14 dog 8-4 | 1920x1080 | 0.1665 | 1.628 | 9.78 | yes (max Δ 3.1e-4) | zero border, same size; luma: 1 launches, 0.164 ms GPU |
| 14 harris 500 (sigma 1) | 3840x2160 | 1.226 | 11.57 | 9.43 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 3.9e-7 relative (to the larger of the score and the floor) | Gaussian window of 5 cells; the strongest 500, descending; same corners as ArrayFire, order of ties may differ; luma: 12 launches, 1.221 ms GPU |
| 14 harris all >= 1e5 (sigma 1) | 3840x2160 | 0.9824 | 11.39 | 11.59 | 18638 corners (ArrayFire 18638), 0 only in luma, 0 only in ArrayFire, scores of the common ones within 8.0e-7 relative (to the larger of the score and the floor) | every corner of response >= 1e5; ArrayFire lists them by column, luma by tile; luma: 6 launches, 0.969 ms GPU |
| 14 harris box 3 | 3840x2160 | 1.089 | 11.62 | 10.67 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 0.0e0 relative (to the larger of the score and the floor) | window of 3 equal weights (block_size 3, sigma < 0.5); luma: 12 launches, 1.095 ms GPU |
| 14 harris sigma 3 | 3840x2160 | 3.026 | 11.70 | 3.87 | 500 corners (ArrayFire 500), 0 only in luma, 0 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 3.3e-7 relative (to the larger of the score and the floor) | Gaussian window of 17 cells; luma: 12 launches, 3.023 ms GPU |
| 14 harris 500, no noise | 3840x2160 | 1.067 | 11.46 | 10.74 | 500 corners (ArrayFire 500), 11 only in luma, 11 only in ArrayFire (all tied with the weakest of the other), scores of the common ones within 1.3e-7 relative (to the larger of the score and the floor) | image of blocks without noise (few corners); the strongest 500; luma: 12 launches, 1.072 ms GPU |
| 14 susan r3 | 3840x2160 | 0.8051 | 4.279 | 5.31 | 18146 corners (ArrayFire 18147), 1 only in luma, 2 only in ArrayFire, scores of the common ones within 1.9e-4 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 0.820 ms GPU |
| 14 susan r5 | 3840x2160 | 1.611 | 9.512 | 5.90 | 19333 corners (ArrayFire 19333), 3 only in luma, 3 only in ArrayFire, scores of the common ones within 1.9e-4 relative (to the larger of the score and the floor) | x and y compared swapped (ArrayFire's x is the row); luma: 6 launches, 1.635 ms GPU |
| 14 dog 1-2 | 3840x2160 | 0.2246 | 3.572 | 15.90 | yes (max Δ 1.2e-4) | zero border, same size; luma: 1 launches, 0.219 ms GPU |
| 14 dog 3-5 | 3840x2160 | 0.4006 | 4.613 | 11.52 | yes (max Δ 2.1e-4) | zero border, same size; luma: 1 launches, 0.393 ms GPU |
| 14 dog 8-4 | 3840x2160 | 0.6893 | 6.026 | 8.74 | yes (max Δ 3.7e-4) | zero border, same size; luma: 1 launches, 0.646 ms GPU |
| 43 match_template sad 3x3 | 1920x1080 | 0.0615 | 0.3343 | 5.44 | yes (max Δ 9.5e-7) | window starts at the pixel, zero past the image; luma: 1 launches, 0.057 ms GPU |
| 43 match_template ssd 3x3 | 1920x1080 | 0.0616 | 0.3345 | 5.43 | yes (max Δ 4.8e-7) | window starts at the pixel, zero past the image; luma: 1 launches, 0.057 ms GPU |
| 43 match_template sad 7x7 | 1920x1080 | 0.0895 | 0.6119 | 6.84 | yes (max Δ 1.3e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.086 ms GPU |
| 43 match_template ssd 7x7 | 1920x1080 | 0.0902 | 0.6167 | 6.84 | yes (max Δ 6.7e-6) | window starts at the pixel, zero past the image; luma: 1 launches, 0.086 ms GPU |
| 43 match_template sad 16x16 | 1920x1080 | 0.2800 | 1.893 | 6.76 | yes (max Δ 1.4e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 0.275 ms GPU |
| 43 match_template ssd 16x16 | 1920x1080 | 0.2738 | 1.847 | 6.74 | yes (max Δ 6.9e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.266 ms GPU |
| 43 match_template zsad 16x16 | 1920x1080 | 0.5748 | 3.550 | 6.18 | yes (max Δ 1.4e-4) | window starts at the pixel, zero past the image; luma: 4 launches, 0.520 ms GPU |
| 43 match_template lssd 16x16 | 1920x1080 | 0.5211 | 3.458 | 6.63 | yes (max Δ 1.3e-4) | window starts at the pixel, zero past the image; luma: 3 launches, 0.465 ms GPU |
| 43 match_template sad 32x32 | 1920x1080 | 1.019 | 6.362 | 6.25 | yes (max Δ 1.1e-3) | window starts at the pixel, zero past the image; luma: 1 launches, 0.969 ms GPU |
| 43 match_template ssd 32x32 | 1920x1080 | 1.016 | 6.327 | 6.23 | yes (max Δ 5.2e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 0.977 ms GPU |
| 43 match_template sad 3x3 | 3840x2160 | 0.2179 | 1.262 | 5.79 | yes (max Δ 1.9e-6) | window starts at the pixel, zero past the image; luma: 1 launches, 0.214 ms GPU |
| 43 match_template ssd 3x3 | 3840x2160 | 0.2183 | 1.262 | 5.78 | yes (max Δ 4.8e-7) | window starts at the pixel, zero past the image; luma: 1 launches, 0.214 ms GPU |
| 43 match_template sad 7x7 | 3840x2160 | 0.2944 | 2.395 | 8.13 | yes (max Δ 1.3e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.288 ms GPU |
| 43 match_template ssd 7x7 | 3840x2160 | 0.2949 | 2.405 | 8.16 | yes (max Δ 7.6e-6) | window starts at the pixel, zero past the image; luma: 1 launches, 0.287 ms GPU |
| 43 match_template sad 16x16 | 3840x2160 | 0.9920 | 7.245 | 7.30 | yes (max Δ 1.4e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 0.941 ms GPU |
| 43 match_template ssd 16x16 | 3840x2160 | 1.002 | 7.289 | 7.28 | yes (max Δ 7.2e-5) | window starts at the pixel, zero past the image; luma: 1 launches, 0.949 ms GPU |
| 43 match_template zsad 16x16 | 3840x2160 | 1.894 | 14.36 | 7.58 | yes (max Δ 1.5e-4) | window starts at the pixel, zero past the image; luma: 4 launches, 1.880 ms GPU |
| 43 match_template lssd 16x16 | 3840x2160 | 1.687 | 13.74 | 8.14 | yes (max Δ 1.3e-4) | window starts at the pixel, zero past the image; luma: 3 launches, 1.746 ms GPU |
| 43 match_template sad 32x32 | 3840x2160 | 3.468 | 24.99 | 7.21 | yes (max Δ 1.2e-3) | window starts at the pixel, zero past the image; luma: 1 launches, 3.423 ms GPU |
| 43 match_template ssd 32x32 | 3840x2160 | 3.529 | 25.20 | 7.14 | yes (max Δ 5.6e-4) | window starts at the pixel, zero past the image; luma: 1 launches, 3.491 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 1000x1000 len 64 | 0.1002 | 2.307 | 23.03 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.097 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 1000x1000 len 64 | 0.1459 | 2.304 | 15.79 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.143 ms GPU |
| 44 nearest_neighbour ssd k=8 dim 0 | 1000x1000 len 64 | 0.2362 | 2.300 | 9.74 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.232 ms GPU |
| 44 nearest_neighbour ssd k=16 dim 0 | 1000x1000 len 64 | 0.4103 | 2.303 | 5.61 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.406 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 1000x1000 len 128 | 0.1384 | 3.988 | 28.81 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.134 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 1000x1000 len 128 | 0.1837 | 3.986 | 21.70 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.181 ms GPU |
| 45 hamming_matcher k=1 | 1000x1000 256 bit | 0.0700 | 0.7555 | 10.79 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.067 ms GPU |
| 45 hamming_matcher k=2 | 1000x1000 256 bit | 0.1140 | 0.7187 | 6.31 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.109 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 10000x10000 len 64 | 3.699 | 41.37 | 11.18 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 3.662 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 10000x10000 len 64 | 3.716 | 41.42 | 11.15 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 3.688 ms GPU |
| 44 nearest_neighbour ssd k=8 dim 0 | 10000x10000 len 64 | 5.089 | 42.52 | 8.35 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 5.151 ms GPU |
| 44 nearest_neighbour ssd k=16 dim 0 | 10000x10000 len 64 | 9.747 | 42.00 | 4.31 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 9.499 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 1 | 10000x10000 len 64 | 2.725 | 37.07 | 13.60 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 2.720 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 10000x10000 len 128 | 7.493 | 141.0 | 18.82 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 7.465 ms GPU |
| 44 nearest_neighbour ssd k=2 dim 0 | 10000x10000 len 128 | 7.157 | 140.0 | 19.56 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 7.021 ms GPU |
| 45 hamming_matcher k=1 | 10000x10000 256 bit | 0.9328 | 17.99 | 19.29 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.926 ms GPU |
| 45 hamming_matcher k=2 | 10000x10000 256 bit | 0.9795 | 17.97 | 18.34 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 0.973 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 50000x50000 len 64 | 99.92 | 2361.1 | 23.63 | luma vs f64 reference at 51 sampled queries: max rel Δ 3.3e-7; ArrayFire differs from luma at 0 of 50000 queries | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 100.461 ms GPU |
| 44 nearest_neighbour ssd k=1 dim 0 | 50000x50000 len 128 | 214.6 | 4175.1 | 19.46 | luma vs f64 reference at 51 sampled queries: max rel Δ 5.3e-7; ArrayFire differs from luma at 0 of 50000 queries | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 216.005 ms GPU |
| 45 hamming_matcher k=1 | 50000x50000 256 bit | 23.01 | 585.6 | 25.45 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 23.644 ms GPU |
| 45 hamming_matcher k=2 | 50000x50000 256 bit | 23.02 | 586.5 | 25.48 | yes (max Δ 0.0e0); yes (max Δ 0.0e0) | ties: smaller train index first (as ArrayFire CUDA); luma: 2 launches, 23.251 ms GPU |
| 13 canny manual 0.1/0.3 | 1920x1080 | 0.4459 | 3.032 | 6.80 | 33047 edge px (AF 33047), 0 differ (0.000%) | thresholds are ratios of the largest suppressed magnitude; luma: 6 launches, 0.424 ms GPU |
| 13 canny manual fast | 1920x1080 | 0.3973 | 3.056 | 7.69 | 32271 edge px (AF 32271), 0 differ (0.000%) | |gx| + |gy| magnitude; luma: 6 launches, 0.397 ms GPU |
| 13 canny otsu 0.3 | 1920x1080 | 0.6890 | 4.765 | 6.92 | 33274 edge px (AF 33275), 1 differ (0.003%) | Otsu on floor(max) bins, low = 0.3 high; luma: 7 launches, 0.699 ms GPU |
| 13 anisotropic exp grad x5 | 1920x1080 | 0.6625 | 3.364 | 5.08 | one step on the first 296 of 1920 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 3.648e-1 = 22.8% of the mean change 1.602e0, 56.96% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 0.677 ms GPU |
| 13 anisotropic mcde x5 | 1920x1080 | 0.7201 | 4.496 | 6.24 | one step on the first 296 of 1920 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 6.065e-2 = 2.7% of the mean change 2.207e0, 9.52% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 0.738 ms GPU |
| 13 mean_shift s=2 c=30 x5 | 1920x1080 | 0.3168 | 0.8494 | 2.68 | yes (max Δ 0.0e0) | radius 3, whole-number means like ArrayFire; luma: 1 launches, 0.317 ms GPU |
| 13 mean_shift colour s=2 c=40 x5 | 1920x1080 | 0.5329 | 1.573 | 2.95 | yes (max Δ 0.0e0) | joint distance of the three channels; luma: 1 launches, 0.495 ms GPU |
| 13 canny manual 0.1/0.3 | 3840x2160 | 1.209 | 11.84 | 9.79 | 122264 edge px (AF 122264), 0 differ (0.000%) | thresholds are ratios of the largest suppressed magnitude; luma: 6 launches, 1.235 ms GPU |
| 13 canny manual fast | 3840x2160 | 1.275 | 59.59 | 46.75 | 36440 edge px (AF 36440), 0 differ (0.000%) | |gx| + |gy| magnitude; luma: 6 launches, 1.266 ms GPU |
| 13 canny otsu 0.3 | 3840x2160 | 2.080 | 12.67 | 6.09 | 122729 edge px (AF 122729), 0 differ (0.000%) | Otsu on floor(max) bins, low = 0.3 high; luma: 7 launches, 2.051 ms GPU |
| 13 anisotropic exp grad x5 | 3840x2160 | 2.542 | 12.69 | 4.99 | one step on the first 536 of 3840 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 9.307e-1 = 43.3% of the mean change 2.147e0, 87.75% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 2.608 ms GPU |
| 13 anisotropic mcde x5 | 3840x2160 | 2.773 | 17.07 | 6.15 | one step on the first 536 of 3840 columns (the only ones ArrayFire's CUDA kernel updates; its in-place update also races between tiles): mean |Δ| 6.527e-1 = 26.4% of the mean change 2.473e0, 82.31% of pixels differ by more than 0.05 | timed: 5 steps; luma ping-pongs two images, ArrayFire updates in place and its CUDA kernel skips the trailing columns (see the verdict); luma: 15 launches, 2.803 ms GPU |
| 13 mean_shift s=2 c=30 x5 | 3840x2160 | 1.229 | 3.128 | 2.54 | yes (max Δ 0.0e0) | radius 3, whole-number means like ArrayFire; luma: 1 launches, 1.190 ms GPU |
| 13 mean_shift colour s=2 c=40 x5 | 3840x2160 | 2.028 | 4.530 | 2.23 | yes (max Δ 0.0e0) | joint distance of the three channels; luma: 1 launches, 2.105 ms GPU |
| vr regions noise30 4-conn | 1920x1080 | 0.2298 | 2.118 | 9.22 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.231 ms GPU |
| vr regions noise30 8-conn | 1920x1080 | 0.3467 | 2.814 | 8.12 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.345 ms GPU |
| vr regions noise45 4-conn | 1920x1080 | 0.2733 | 2.462 | 9.01 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.272 ms GPU |
| vr regions noise45 8-conn | 1920x1080 | 0.5225 | 6.276 | 12.01 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.525 ms GPU |
| vr regions noise60 8-conn | 1920x1080 | 0.6008 | 3.795 | 6.32 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.600 ms GPU |
| vr regions blobs 4-conn | 1920x1080 | 0.2660 | 6.920 | 26.01 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.266 ms GPU |
| vr regions blobs 8-conn | 1920x1080 | 0.4271 | 6.214 | 14.55 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.426 ms GPU |
| vr regions holes 8-conn | 1920x1080 | 0.4545 | 2.679 | 5.90 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.449 ms GPU |
| vr regions checker 4-conn | 1920x1080 | 0.1844 | 1.781 | 9.66 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.185 ms GPU |
| vr regions snake 8-conn | 1920x1080 | 0.3229 | 16.79 | 51.99 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.327 ms GPU |
| vr confidence_cc 1 seed, 0 iterations | 1920x1080 | 0.4705 | 18.89 | 40.15 | 217545 pixels differ (luma 1691257 set, ArrayFire 1473712): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 7 launches, 0.485 ms GPU |
| vr confidence_cc 1 seed, 3 iterations | 1920x1080 | 1.799 | 70.74 | 39.33 | 0 pixels differ (luma 1714356 set, ArrayFire 1714356): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 1.836 ms GPU |
| vr confidence_cc 8 seeds, 3 iterations | 1920x1080 | 2.045 | 22.14 | 10.83 | 0 pixels differ (luma 2026232 set, ArrayFire 2026232): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 2.073 ms GPU |
| vr regions noise30 4-conn | 3840x2160 | 0.8820 | 7.420 | 8.41 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.883 ms GPU |
| vr regions noise30 8-conn | 3840x2160 | 1.360 | 10.32 | 7.58 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.359 ms GPU |
| vr regions noise45 4-conn | 3840x2160 | 1.060 | 8.898 | 8.39 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.042 ms GPU |
| vr regions noise45 8-conn | 3840x2160 | 2.061 | 25.97 | 12.60 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 2.087 ms GPU |
| vr regions noise60 8-conn | 3840x2160 | 2.421 | 14.51 | 5.99 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 2.392 ms GPU |
| vr regions blobs 4-conn | 3840x2160 | 1.066 | 18.98 | 17.82 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.080 ms GPU |
| vr regions blobs 8-conn | 3840x2160 | 1.777 | 33.91 | 19.08 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.760 ms GPU |
| vr regions holes 8-conn | 3840x2160 | 1.858 | 9.871 | 5.31 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 1.883 ms GPU |
| vr regions checker 4-conn | 3840x2160 | 0.7417 | 6.353 | 8.57 | yes (max Δ 0.0e0) | labels 1..=N in the order of the first pixel in memory (same numbering); u32 labels; luma: 5 launches, 0.741 ms GPU |
| vr confidence_cc 1 seed, 0 iterations | 3840x2160 | 1.698 | 10.51 | 6.19 | 6811766 pixels differ (luma 6811767 set, ArrayFire 1): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 7 launches, 1.703 ms GPU |
| vr confidence_cc 1 seed, 3 iterations | 3840x2160 | 6.449 | 14.71 | 2.28 | 6857107 pixels differ (luma 6857108 set, ArrayFire 1): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 6.485 ms GPU |
| vr confidence_cc 8 seeds, 3 iterations | 3840x2160 | 8.842 | 325.7 | 36.84 | 335351 pixels differ (luma 7815562 set, ArrayFire 8150913): documented, see confidence_cc | radius 2, multiplier 2; ArrayFire's statistics come from an f32 summed-area table (imprecise on big images) and are undefined for several seeds; luma: 25 launches, 8.382 ms GPU |
| vr iterative_deconv landweber 10 it psf 5x5 | 1920x1080 | 0.6467 | 2.781 | 4.30 | yes (max Δ 1.4e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 10 launches, 0.655 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 5x5 | 1920x1080 | 5.652 | 18.50 | 3.27 | yes (max Δ 2.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 73 launches, 5.828 ms GPU |
| vr inverse_deconv tikhonov psf 5x5 | 1920x1080 | 0.6453 | 2.850 | 4.42 | yes (max Δ 1.2e-6) | ArrayFire's result divided by N0 * N1; luma: 10 launches, 0.655 ms GPU |
| vr iterative_deconv landweber 10 it psf 15x15 | 1920x1080 | 0.7206 | 2.765 | 3.84 | yes (max Δ 1.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 10 launches, 0.732 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 15x15 | 1920x1080 | 5.732 | 18.88 | 3.29 | yes (max Δ 2.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 73 launches, 5.939 ms GPU |
| vr inverse_deconv tikhonov psf 15x15 | 1920x1080 | 0.7187 | 2.836 | 3.95 | yes (max Δ 8.3e-7) | ArrayFire's result divided by N0 * N1; luma: 10 launches, 0.726 ms GPU |
| vr iterative_deconv landweber 10 it psf 5x5 | 3840x2160 | 3.296 | 9.213 | 2.80 | yes (max Δ 1.6e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 13 launches, 3.303 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 5x5 | 3840x2160 | 30.62 | 66.01 | 2.16 | yes (max Δ 2.1e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 103 launches, 30.527 ms GPU |
| vr inverse_deconv tikhonov psf 5x5 | 3840x2160 | 3.284 | 9.621 | 2.93 | yes (max Δ 1.2e-6) | ArrayFire's result divided by N0 * N1; luma: 13 launches, 3.379 ms GPU |
| vr iterative_deconv landweber 10 it psf 15x15 | 3840x2160 | 3.587 | 9.144 | 2.55 | yes (max Δ 1.4e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 13 launches, 3.679 ms GPU |
| vr iterative_deconv richardson-lucy 5 it psf 15x15 | 3840x2160 | 30.93 | 66.07 | 2.14 | yes (max Δ 2.6e-6) | image padded with its edge pixels; ArrayFire's Landweber result divided by N0 * N1; luma: 103 launches, 31.054 ms GPU |
| vr inverse_deconv tikhonov psf 15x15 | 3840x2160 | 3.586 | 9.665 | 2.70 | yes (max Δ 8.0e-7) | ArrayFire's result divided by N0 * N1; luma: 13 launches, 3.586 ms GPU |
| vision orb | 1920x1080 | 0.7475 | 1.981 | 2.65 | luma 3000 / AF 3000 points, 100.0% of AF's found in luma, Hamming bits: mean 0.00, worst 0 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 19 launches, 0.755 ms GPU |
| vision orb blur | 1920x1080 | 0.9356 | 2.668 | 2.85 | luma 3000 / AF 3000 points, 100.0% of AF's found in luma, Hamming bits: mean 0.00, worst 1 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 27 launches, 0.947 ms GPU |
| vision sift | 1920x1080 | 9.163 | 41.65 | 4.54 | luma 6691 / AF 6690 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.49, worst 3 | default parameters (double_input); sets compared, orientation in degrees; luma: 131 launches, 9.286 ms GPU |
| vision gloh | 1920x1080 | 9.464 | 42.89 | 4.53 | luma 6691 / AF 6690 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.86, worst 4 | default parameters (double_input); sets compared, orientation in degrees; luma: 131 launches, 9.603 ms GPU |
| vision orb | 3840x2160 | 1.766 | 7.014 | 3.97 | luma 3000 / AF 3000 points, 99.8% of AF's found in luma, Hamming bits: mean 0.00, worst 0 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 19 launches, 1.772 ms GPU |
| vision orb blur | 3840x2160 | 2.438 | 9.940 | 4.08 | luma 3000 / AF 3000 points, 99.8% of AF's found in luma, Hamming bits: mean 0.00, worst 0 | fast_thr 20, max_feat 3000, scale 1.5, 4 levels; sets compared (ArrayFire's order depends on its CUDA blocks); ArrayFire's blur_img smooths its input in place, so its side copies the image first (the copy is timed); luma: 27 launches, 2.449 ms GPU |
| vision sift | 3840x2160 | 34.74 | 127.3 | 3.67 | luma 23440 / AF 23442 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.50, worst 40 | default parameters (double_input); sets compared, orientation in degrees; luma: 145 launches, 38.891 ms GPU |
| vision gloh | 3840x2160 | 36.79 | 129.1 | 3.51 | luma 23440 / AF 23442 points, 100.0% of AF's found in luma, max descriptor entry difference: mean 0.89, worst 38 | default parameters (double_input); sets compared, orientation in degrees; luma: 145 launches, 40.083 ms GPU |
| cholprobe f32 | 128x128 | 0.0449 | 0.0561 | 1.25 |  | probe; luma: 1 launches, 0.038 ms GPU |
| cholprobe f32 | 256x256 | 0.1225 | 0.0923 | 0.75 |  | probe; luma: 4 launches, 0.120 ms GPU |
| cholprobe f32 | 512x512 | 0.2946 | 0.1755 | 0.60 |  | probe; luma: 10 launches, 0.301 ms GPU |
| cholesky f32 | 256x256 | 0.1223 | 0.0923 | 0.75 | |LLt z - A z|/|A z|: luma 2.7e-7, AF 1.5e-7 | AF cholesky (cuSOLVER potrf) out of place, lower; luma: 4 launches, 0.120 ms GPU |
| cholesky f32 | 1024x1024 | 0.7070 | 0.5183 | 0.73 | |LLt z - A z|/|A z|: luma 2.9e-7, AF 1.6e-7 | AF cholesky (cuSOLVER potrf) out of place, lower; luma: 22 launches, 0.723 ms GPU |
| cholesky f32 | 4096x4096 | 7.160 | 8.286 | 1.16 | |LLt z - A z|/|A z|: luma 1.4e-6, AF 3.7e-7 | AF cholesky (cuSOLVER potrf) out of place, lower; luma: 94 launches, 7.030 ms GPU |
| solve_triangular lower f32 | 256x256, 16 rhs | 0.0475 | 0.0620 | 1.30 | backward error: luma 7.9e-9, AF 3.3e-9 | AF solve(MatProp::LOWER) (trsm); luma: 1 launches, 0.042 ms GPU |
| solve_triangular lower f32 | 1024x1024, 16 rhs | 0.1675 | 0.2527 | 1.51 | backward error: luma 4.6e-9, AF 1.6e-9 | AF solve(MatProp::LOWER) (trsm); luma: 1 launches, 0.162 ms GPU |
| solve_triangular lower f32 | 4096x4096, 16 rhs | 0.7705 | 1.150 | 1.49 | backward error: luma 2.6e-9, AF 9.8e-10 | AF solve(MatProp::LOWER) (trsm); luma: 1 launches, 0.721 ms GPU |
| solve SPD f32 | 256x256, 1 rhs | 0.1702 | 0.1484 | 0.87 | backward error: luma 2.2e-8, AF 1.6e-8 | luma solve_spd; AF cholesky + 2 x solve(LOWER/UPPER); luma: 7 launches, 0.169 ms GPU |
| solve SPD f32 | 1024x1024, 1 rhs | 0.8218 | 0.8038 | 0.98 | backward error: luma 9.3e-9, AF 1.4e-8 | luma solve_spd; AF cholesky + 2 x solve(LOWER/UPPER); luma: 25 launches, 0.842 ms GPU |
| solve SPD f32 | 4096x4096, 1 rhs | 7.266 | 10.07 | 1.39 | backward error: luma 2.1e-8, AF 1.3e-8 | luma solve_spd; AF cholesky + 2 x solve(LOWER/UPPER); luma: 97 launches, 7.358 ms GPU |
| lu f32 | 256x256 near identity | 0.4329 | 0.3816 | 0.88 | |LUz - PAz|/|PAz|: luma 1.4e-7, AF 2.8e-7 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 44 launches, 0.487 ms GPU |
| lu f32 | 1024x1024 random | 2.758 | 2.577 | 0.93 | |LUz - PAz|/|PAz|: luma 2.9e-6, AF 2.6e-6 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 291 launches, 3.192 ms GPU |
| lu f32 | 1024x1024 near identity | 2.741 | 2.575 | 0.94 | |LUz - PAz|/|PAz|: luma 1.2e-7, AF 3.8e-7 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 291 launches, 3.182 ms GPU |
| lu f32 | 4096x4096 random | 21.92 | 21.84 | 1.00 | |LUz - PAz|/|PAz|: luma 1.0e-5, AF 1.1e-5 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 1511 launches, 24.525 ms GPU |
| lu f32 | 4096x4096 near identity | 21.87 | 20.69 | 0.95 | |LUz - PAz|/|PAz|: luma 1.2e-7, AF 2.8e-7 | luma lu (packed); AF lu_inplace on a copy (cuSOLVER getrf); luma: 1511 launches, 24.356 ms GPU |
| solve general f32 | 256x256, 1 rhs | 0.4853 | 0.4651 | 0.96 | backward error: luma 1.4e-8, AF 1.9e-8 | luma solve (LU); AF solve (getrf + getrs); AF given the transposed buffer so both solve the same system; luma: 49 launches, 0.551 ms GPU |
| solve general f32 | 1024x1024, 1 rhs | 2.860 | 2.823 | 0.99 | backward error: luma 4.3e-9, AF 1.7e-8 | luma solve (LU); AF solve (getrf + getrs); AF given the transposed buffer so both solve the same system; luma: 296 launches, 3.309 ms GPU |
| solve general f32 | 4096x4096, 1 rhs | 22.22 | 21.49 | 0.97 | backward error: luma 2.4e-9, AF 1.2e-8 | luma solve (LU); AF solve (getrf + getrs); AF given the transposed buffer so both solve the same system; luma: 1516 launches, 24.476 ms GPU |
| inverse f32 | 256x256 | 0.5953 | 0.5121 | 0.86 | |A X z - z| scaled: luma 1.3e-8, AF 1.9e-8 | luma inverse (LU + 2 triangular solves with I); AF inverse (getrf + getri); luma: 73 launches, 0.698 ms GPU |
| det f32 | 256x256 | 0.4589 | 0.4097 | 0.89 | luma 1.026522e0, AF 1.026513e0 | result read back on both sides; luma: 51 launches, 0.526 ms GPU |
| inverse f32 | 1024x1024 | 3.948 | 3.953 | 1.00 | |A X z - z| scaled: luma 6.3e-9, AF 1.2e-8 | luma inverse (LU + 2 triangular solves with I); AF inverse (getrf + getri); luma: 416 launches, 4.589 ms GPU |
| det f32 | 1024x1024 | 2.767 | 2.618 | 0.95 | luma 9.076042e-1, AF 9.075841e-1 | result read back on both sides; luma: 298 launches, 3.218 ms GPU |
| inverse f32 | 4096x4096 | 46.59 | 51.44 | 1.10 | |A X z - z| scaled: luma 3.3e-9, AF 4.5e-9 | luma inverse (LU + 2 triangular solves with I); AF inverse (getrf + getri); luma: 2020 launches, 50.233 ms GPU |
| det f32 | 4096x4096 | 21.96 | 20.79 | 0.95 | luma 1.025045e0, AF 1.024895e0 | result read back on both sides; luma: 1518 launches, 24.441 ms GPU |
| qr f32 | 256x256 | 0.4730 | 0.8414 | 1.78 | |Q R z - A z|/|A z|: luma 7.2e-7, AF 4.3e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 78 launches, 0.581 ms GPU |
| qr f32 | 1024x1024 | 4.126 | 4.729 | 1.15 | |Q R z - A z|/|A z|: luma 1.3e-6, AF 4.8e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 408 launches, 4.740 ms GPU |
| qr f32 | 4096x4096 | 47.93 | 40.92 | 0.85 | |Q R z - A z|/|A z|: luma 2.8e-6, AF 9.8e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 1837 launches, 51.359 ms GPU |
| qr f32 | 512x256 | 0.6646 | 1.181 | 1.78 | |Q R z - A z|/|A z|: luma 6.4e-7, AF 3.6e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 81 launches, 0.786 ms GPU |
| lstsq f32 | 512x256, 1 rhs | 0.7895 | 1.302 | 1.65 | |At r|/(|A||r|): luma 6.7e-8, AF 3.2e-8 | luma lstsq (QR); AF solve of a tall matrix (QR); luma: 88 launches, 0.914 ms GPU |
| qr f32 | 2048x1024 | 6.305 | 6.699 | 1.06 | |Q R z - A z|/|A z|: luma 1.1e-6, AF 4.6e-7 | luma qr (packed factor + T, Q not formed); AF qr_inplace (cuSOLVER geqrf) on a copy; luma: 466 launches, 7.117 ms GPU |
| lstsq f32 | 2048x1024, 1 rhs | 6.839 | 7.403 | 1.08 | |At r|/(|A||r|): luma 6.2e-8, AF 2.1e-8 | luma lstsq (QR); AF solve of a tall matrix (QR); luma: 473 launches, 7.600 ms GPU |
| batched cholesky f32 | 2048 x 8x8 | 0.0345 | 50.33 | 1459.61 | |LLt z - A z|/|A z|: luma 1.1e-7, AF 1.2e-7 | one launch vs a loop of AF cholesky calls (AF has no batched LAPACK); luma: 1 launches, 0.030 ms GPU |
| batched solve f32 | 2048 x 8x8 | 0.0892 | 123.1 | 1380.21 | backward error: luma 2.0e-8, AF 1.8e-8 | one launch (lu + 2 trsm) vs a loop of AF solve calls; luma: 5 launches, 0.086 ms GPU |
| batched lu f32 | 2048 x 8x8 | 0.0495 | 72.83 | 1471.84 | n/a (one side only) | one launch vs a loop of AF lu_inplace calls (separate timings, not interleaved) |
| batched qr f32 | 2048 x 8x8 | 0.0903 | 68.57 | 759.65 | n/a (one side only) | one launch vs a loop of AF qr_inplace calls (separate timings) |
| batched inverse f32 | 2048 x 8x8 | 0.0858 | 145.9 | 1700.73 | n/a (one side only) | one launch (lu + 2 trsm with I) vs a loop of AF inverse calls (separate timings) |
| batched det f32 | 2048 x 8x8 | 0.0649 | 116.5 | 1792.96 | n/a (one side only) | one launch (result stays on the device) vs a loop of AF det calls (each returns to the host) |
| batched cholesky f32 | 1024 x 16x16 | 0.0395 | 25.67 | 650.07 | |LLt z - A z|/|A z|: luma 1.4e-7, AF 1.1e-7 | one launch vs a loop of AF cholesky calls (AF has no batched LAPACK); luma: 1 launches, 0.035 ms GPU |
| batched solve f32 | 1024 x 16x16 | 0.1062 | 71.34 | 671.50 | backward error: luma 2.0e-8, AF 2.0e-8 | one launch (lu + 2 trsm) vs a loop of AF solve calls; luma: 5 launches, 0.107 ms GPU |
| batched lu f32 | 1024 x 16x16 | 0.0648 | 44.00 | 679.25 | n/a (one side only) | one launch vs a loop of AF lu_inplace calls (separate timings, not interleaved) |
| batched qr f32 | 1024 x 16x16 | 0.1364 | 47.94 | 351.37 | n/a (one side only) | one launch vs a loop of AF qr_inplace calls (separate timings) |
| batched inverse f32 | 1024 x 16x16 | 0.1064 | 71.43 | 671.47 | n/a (one side only) | one launch (lu + 2 trsm with I) vs a loop of AF inverse calls (separate timings) |
| batched det f32 | 1024 x 16x16 | 0.0816 | 65.60 | 804.06 | n/a (one side only) | one launch (result stays on the device) vs a loop of AF det calls (each returns to the host) |
| batched cholesky f32 | 1024 x 32x32 | 0.1089 | 26.53 | 243.51 | |LLt z - A z|/|A z|: luma 1.4e-7, AF 1.9e-7 | one launch vs a loop of AF cholesky calls (AF has no batched LAPACK); luma: 1 launches, 0.103 ms GPU |
| batched solve f32 | 1024 x 32x32 | 0.2909 | 93.26 | 320.52 | backward error: luma 2.0e-8, AF 1.9e-8 | one launch (lu + 2 trsm) vs a loop of AF solve calls; luma: 5 launches, 0.290 ms GPU |
| batched lu f32 | 1024 x 32x32 | 0.1865 | 63.27 | 339.16 | n/a (one side only) | one launch vs a loop of AF lu_inplace calls (separate timings, not interleaved) |
| batched qr f32 | 1024 x 32x32 | 0.4184 | 79.58 | 190.21 | n/a (one side only) | one launch vs a loop of AF qr_inplace calls (separate timings) |
| batched inverse f32 | 1024 x 32x32 | 0.3419 | 93.78 | 274.30 | n/a (one side only) | one launch (lu + 2 trsm with I) vs a loop of AF inverse calls (separate timings) |
| batched det f32 | 1024 x 32x32 | 0.2143 | 84.91 | 396.23 | n/a (one side only) | one launch (result stays on the device) vs a loop of AF det calls (each returns to the host) |
| svd f32 | 64x64 | 1.315 | 1.654 | 1.26 | svd backward / orthogonality: luma 9.6e-7 / 1.0e-6, AF 1.4e-6 / 9.7e-7; values differ by 8.5e-7 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 1 launches, 1.307 ms GPU |
| singular values f32 | 64x64 | 0.9081 | 1.651 | 1.82 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 1 launches, 0.904 ms GPU |
| svd f32 | 128x128 | 2.942 | 5.096 | 1.73 | svd backward / orthogonality: luma 1.1e-6 / 9.7e-7, AF 2.1e-6 / 1.3e-6; values differ by 2.6e-6 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 218 launches, 2.798 ms GPU |
| singular values f32 | 128x128 | 2.881 | 5.112 | 1.77 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 216 launches, 2.824 ms GPU |
| svd f32 | 256x256 | 7.138 | 12.48 | 1.75 | svd backward / orthogonality: luma 1.5e-6 / 1.5e-6, AF 2.2e-6 / 1.7e-6; values differ by 4.6e-6 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 548 launches, 7.538 ms GPU |
| singular values f32 | 256x256 | 7.037 | 12.48 | 1.77 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 546 launches, 7.586 ms GPU |
| svd f32 | 1024x1024 | 77.08 | 114.1 | 1.48 | svd backward / orthogonality: luma 4.1e-6 / 4.5e-6, AF 5.9e-6 / 3.4e-6; values differ by 1.5e-5 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 2697 launches, 82.899 ms GPU |
| singular values f32 | 1024x1024 | 60.86 | 112.8 | 1.85 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 2688 launches, 65.704 ms GPU |
| svd f32 | 4096x4096 | 3230.9 | 3521.0 | 1.09 | svd backward / orthogonality: luma 8.5e-6 / 1.9e-5, AF 1.8e-5 / 8.5e-6; values differ by 8.2e-5 of the largest | luma one-sided Jacobi (u, s, vt); AF svd (cuSOLVER gesvd); luma: 12568 launches, 3251.697 ms GPU |
| singular values f32 | 4096x4096 | 2185.3 | 3552.1 | 1.63 | matches svd().s to 0.0e0 | luma singular_values (no V); AF has no values-only API, its full svd is timed; luma: 12559 launches, 2197.626 ms GPU |
| pinv f32 | 64x64 | 1.246 | 1.720 | 1.38 | |A P A z - A z|/|A z|: luma 1.1e-6, AF 8.4e-7 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 4 launches, 1.252 ms GPU |
| pinv f32 | 128x128 | 3.128 | 5.090 | 1.63 | |A P A z - A z|/|A z|: luma 1.3e-6, AF 1.5e-6 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 221 launches, 3.014 ms GPU |
| pinv f32 | 256x256 | 7.363 | 12.69 | 1.72 | |A P A z - A z|/|A z|: luma 2.1e-6, AF 2.6e-6 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 551 launches, 7.728 ms GPU |
| pinv f32 | 1024x1024 | 76.40 | 116.1 | 1.52 | |A P A z - A z|/|A z|: luma 1.0e-5, AF 3.9e-6 | luma pinv_tol(1e-6) (Jacobi svd + matmul_f32); AF pinverse(tol 1e-6); luma: 2700 launches, 82.219 ms GPU |
| rank f32 | 64x64, rank 32 | 1.456 | 0.5793 | 0.40 | rank 32: luma 32, AF 32 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 2 launches, 1.454 ms GPU |
| rank_tol(4e-3) f32 | 64x64, rank 32 | 1.455 | 0.5792 | 0.40 | rank 32: luma 32, AF 32 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 2 launches, 1.455 ms GPU |
| rank f32 | 128x128, rank 64 | 4.510 | 1.266 | 0.28 | rank 64: luma 64, AF 64 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 332 launches, 4.502 ms GPU |
| rank_tol(4e-3) f32 | 128x128, rank 64 | 0.8929 | 1.260 | 1.41 | rank 64: luma 64, AF 64 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 117 launches, 0.925 ms GPU |
| rank f32 | 256x256, rank 128 | 9.360 | 1.040 | 0.11 | rank 128: luma 128, AF 128 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 754 launches, 10.062 ms GPU |
| rank_tol(4e-3) f32 | 256x256, rank 128 | 1.639 | 1.026 | 0.63 | rank 128: luma 128, AF 128 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 183 launches, 1.807 ms GPU |
| rank f32 | 1024x1024, rank 512 | 83.07 | 6.339 | 0.08 | rank 512: luma 512, AF 512 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 3478 launches, 87.380 ms GPU |
| rank_tol(4e-3) f32 | 1024x1024, rank 512 | 9.949 | 5.997 | 0.60 | rank 512: luma 512, AF 512 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 716 launches, 11.003 ms GPU |
| rank f32 | 4096x4096, rank 2048 | 2646.5 | 69.77 | 0.03 | rank 2048: luma 2048, AF 2048 | luma rank (default relative tolerance, see Array::rank); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 14155 launches, 2659.737 ms GPU |
| rank_tol(4e-3) f32 | 4096x4096, rank 2048 | 82.46 | 63.97 | 0.78 | rank 2048: luma 2048, AF 2048 | luma rank_tol(4e-3) (certified by QR factorisations, no singular values); AF rank(tol 1e-2) is an unpivoted QR; result read back on both sides; luma: 2946 launches, 87.705 ms GPU |
| batched svd f32 | 2048 x 8x8 | 0.2574 | 408.2 | 1586.14 | svd backward / orthogonality: luma 3.2e-7 / 3.4e-7, AF 3.0e-7 / 2.4e-7 | one launch (one workgroup per matrix) vs a loop of AF svd calls (AF has no batched LAPACK); luma: 1 launches, 0.245 ms GPU |
| batched singular values f32 | 2048 x 8x8 | 0.2044 | 409.7 | 2004.16 | n/a (one side only) | luma singular_values vs a loop of AF full svd calls (no values-only API); separate timings |
| batched svd f32 | 1024 x 16x16 | 0.2470 | 341.2 | 1381.15 | svd backward / orthogonality: luma 3.9e-7 / 4.3e-7, AF 5.1e-7 / 4.7e-7 | one launch (one workgroup per matrix) vs a loop of AF svd calls (AF has no batched LAPACK); luma: 1 launches, 0.233 ms GPU |
| batched singular values f32 | 1024 x 16x16 | 0.1878 | 338.7 | 1803.83 | n/a (one side only) | luma singular_values vs a loop of AF full svd calls (no values-only API); separate timings |
| batched svd f32 | 1024 x 32x32 | 1.944 | 647.0 | 332.86 | svd backward / orthogonality: luma 6.7e-7 / 8.4e-7, AF 1.1e-6 / 6.7e-7 | one launch (one workgroup per matrix) vs a loop of AF svd calls (AF has no batched LAPACK); luma: 1 launches, 1.885 ms GPU |
| batched singular values f32 | 1024 x 32x32 | 1.542 | 648.6 | 420.53 | n/a (one side only) | luma singular_values vs a loop of AF full svd calls (no values-only API); separate timings |
| A1 accumulate per-feature mean + var | 64 batches of 256 x 4096 (per feature) | 1.169 | 5.726 | 4.90 | yes (max Δ 7.8e-3); yes (max Δ 5.1e-5); luma vs f64 ref max Δ 1.3e-3; luma var vs f64 ref max Δ 8.3e-6 | luma: incremental pushes (Df32 state, never holds the batches); ArrayFire: mean + var of the concatenated array, computed once (concatenation not timed); luma: 105 launches, 2.361 ms GPU |
| A2 accumulate feature covariance matrix | 32 batches of 1024 x 512 (512 x 512 matrix) | 2.834 | 2.353 | 0.83 | yes (max Δ 5.2e-8) | luma: incremental pushes (full-f32 matmul of the centered batch, Df32 state); ArrayFire: center + SGEMM of the concatenated array (concatenation not timed); luma: 43 launches, 2.873 ms GPU |
| A2b accumulate feature covariance matrix (4096 features) | 32 batches of 256 x 4096 (4096 x 4096 matrix) | 31.92 | 30.94 | 0.97 | yes (max Δ 3.0e-7) | luma: incremental pushes (full-f32 matmul of the centered batch, Df32 state); ArrayFire: center + SGEMM of the concatenated array (concatenation not timed); luma: 40 launches, 29.514 ms GPU |
| A3 accumulate histogram | 32 batches of 1M f32 in [0,1), 64 bins | 0.5014 | 0.3807 | 0.76 | yes (max Δ 0.0e0) | luma: incremental pushes (u32 scatter-add per push, Df32 counts); ArrayFire: histogram of the concatenated array (concatenation not timed); luma: 34 launches, 0.536 ms GPU |
| A4 accumulate top-k with indices | 32 batches of 1M f32, k = 100 | 7.069 | 5.622 | 0.80 | yes (max Δ 0.0e0) | luma: incremental pushes (batch top-k merged with the state's, global indices kept); ArrayFire: topk of the concatenated array (values only here; concatenation not timed); luma: 68 launches, 7.083 ms GPU |
| approx1 nearest | 1M samples, 1M positions | 0.0421 | 0.1732 | 4.11 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.038 ms GPU |
| approx1 linear | 1M samples, 1M positions | 0.0419 | 0.1747 | 4.17 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.037 ms GPU |
| approx1 cubic | 1M samples, 1M positions | 0.0420 | 0.1752 | 4.17 | yes (max Δ 5.4e-7) | increasing jittered positions; luma: 1 launches, 0.037 ms GPU |
| approx1 nearest | 4M samples, 4M positions | 0.1433 | 0.5772 | 4.03 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.139 ms GPU |
| approx1 linear | 4M samples, 4M positions | 0.1404 | 0.5777 | 4.11 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.135 ms GPU |
| approx1 cubic | 4M samples, 4M positions | 0.1407 | 0.5785 | 4.11 | yes (max Δ 5.1e-7) | increasing jittered positions; luma: 1 launches, 0.135 ms GPU |
| approx1 nearest | 16M samples, 16M positions | 0.5784 | 1.742 | 3.01 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.536 ms GPU |
| approx1 linear | 16M samples, 16M positions | 0.5707 | 1.742 | 3.05 | yes (max Δ 0.0e0) | increasing jittered positions; luma: 1 launches, 0.527 ms GPU |
| approx1 cubic | 16M samples, 16M positions | 0.5721 | 1.736 | 3.03 | yes (max Δ 5.4e-7) | increasing jittered positions; luma: 1 launches, 0.529 ms GPU |
| approx1 linear | 4M samples, 4M random positions | 0.8097 | 1.244 | 1.54 | yes (max Δ 0.0e0) | random positions; luma: 1 launches, 0.768 ms GPU |
| approx1 linear, batched | 1024 x 4096 samples (4M positions) | 0.1467 | 0.5845 | 3.98 | yes (max Δ 0.0e0) | luma: 1 launches, 0.142 ms GPU |
| approx2 nearest | 1080p image, 1080p positions | 0.0981 | 0.3360 | 3.42 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.093 ms GPU |
| approx2 bilinear | 1080p image, 1080p positions | 0.0979 | 0.3364 | 3.43 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.093 ms GPU |
| approx2 bicubic | 1080p image, 1080p positions | 0.0987 | 0.3395 | 3.44 | yes (max Δ 4.8e-7) | smooth warp; luma: 1 launches, 0.093 ms GPU |
| approx2 bilinear, hardware filter | 1080p image, 1080p positions | 0.0981 | 0.3360 | 3.43 | yes (max Δ 5.9e-3) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; smooth warp; luma: 1 launches, 0.092 ms GPU |
| approx2 bilinear, scattered | 1080p image, 1080p positions | 0.1145 | 0.3679 | 3.21 | yes (max Δ 0.0e0) | positions within 48 px of the pixel, random; luma: 1 launches, 0.111 ms GPU |
| approx2 bicubic, scattered | 1080p image, 1080p positions | 0.2164 | 0.5005 | 2.31 | yes (max Δ 4.2e-7) | positions within 48 px of the pixel, random; luma: 1 launches, 0.209 ms GPU |
| approx2 nearest | 4K image, 4K positions | 0.3686 | 1.250 | 3.39 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.363 ms GPU |
| approx2 bilinear | 4K image, 4K positions | 0.3683 | 1.250 | 3.39 | yes (max Δ 0.0e0) | smooth warp; luma: 1 launches, 0.363 ms GPU |
| approx2 bicubic | 4K image, 4K positions | 0.3692 | 1.285 | 3.48 | yes (max Δ 4.8e-7) | smooth warp; luma: 1 launches, 0.363 ms GPU |
| approx2 bilinear, hardware filter | 4K image, 4K positions | 0.3688 | 1.250 | 3.39 | yes (max Δ 7.2e-3) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; smooth warp; luma: 1 launches, 0.364 ms GPU |
| approx2 bilinear, scattered | 4K image, 4K positions | 0.4536 | 1.482 | 3.27 | yes (max Δ 0.0e0) | positions within 48 px of the pixel, random; luma: 1 launches, 0.450 ms GPU |
| approx2 bicubic, scattered | 4K image, 4K positions | 0.9169 | 1.996 | 2.18 | yes (max Δ 4.8e-7) | positions within 48 px of the pixel, random; luma: 1 launches, 0.893 ms GPU |
| resize nearest | 1080p -> 4K | 0.1248 | 1.014 | 8.12 | yes (max Δ 0.0e0) | luma: 1 launches, 0.121 ms GPU |
| resize bilinear | 1080p -> 4K | 0.1251 | 1.034 | 8.27 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.120 ms GPU |
| resize bicubic | 1080p -> 4K | 0.2104 | 1.295 | 6.15 | yes (max Δ 3.6e-7) | luma: 1 launches, 0.208 ms GPU |
| resize bilinear, hardware filter | 1080p -> 4K | 0.1250 | 1.034 | 8.28 | yes (max Δ 6.0e-8) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; luma: 1 launches, 0.120 ms GPU |
| resize nearest | 4K -> 1080p | 0.0789 | 0.3115 | 3.95 | yes (max Δ 0.0e0) | luma: 1 launches, 0.075 ms GPU |
| resize bilinear | 4K -> 1080p | 0.1214 | 0.3559 | 2.93 | yes (max Δ 0.0e0) | luma: 1 launches, 0.117 ms GPU |
| resize bicubic | 4K -> 1080p | 0.1236 | 0.4336 | 3.51 | yes (max Δ 0.0e0) | luma: 1 launches, 0.118 ms GPU |
| resize bilinear, hardware filter | 4K -> 1080p | 0.0771 | 0.3575 | 4.64 | yes (max Δ 0.0e0) | luma opt-in `Interp::LinearHardware` (8-bit weights) vs AF bilinear; luma: 1 launches, 0.072 ms GPU |
| resize bilinear RGB | 1080p -> 4K | 0.4028 | 2.144 | 5.32 | yes (max Δ 1.2e-7) | luma: 1 launches, 0.397 ms GPU |
| resize bilinear RGB | 4K -> 1080p | 0.3472 | 1.022 | 2.94 | yes (max Δ 0.0e0) | luma: 1 launches, 0.342 ms GPU |
| rotate nearest | 1080p, 0.3 rad, crop | 0.0521 | 0.2910 | 5.59 | yes (max Δ 0.0e0) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.046 ms GPU |
| rotate bilinear | 1080p, 0.3 rad, crop | 0.0528 | 0.3305 | 6.25 | yes (max Δ 0.0e0) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.048 ms GPU |
| transform affine bilinear | 1080p, inverse map | 0.0477 | 0.3459 | 7.26 | yes (max Δ 0.0e0) | luma: 1 launches, 0.042 ms GPU |
| transform perspective bilinear | 1080p, inverse map | 0.0540 | 0.4353 | 8.06 | yes (max Δ 1.6e-4) | luma: 1 launches, 0.048 ms GPU |
| rotate nearest | 4K, 0.3 rad, crop | 0.1847 | 1.074 | 5.81 | yes (1 of 8294400 pixels at an edge differ) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.179 ms GPU |
| rotate bilinear | 4K, 0.3 rad, crop | 0.1905 | 1.228 | 6.45 | yes (1 of 8294400 pixels at an edge differ) | AF rotate() timed; agreement checked against AF transform() with luma's matrix (AF rotate() rounds cos/sin to 3 decimals); luma: 1 launches, 0.185 ms GPU |
| transform affine bilinear | 4K, inverse map | 0.1689 | 1.280 | 7.58 | yes (max Δ 0.0e0) | luma: 1 launches, 0.163 ms GPU |
| transform perspective bilinear | 4K, inverse map | 0.1833 | 1.666 | 9.09 | yes (max Δ 3.2e-4) | luma: 1 launches, 0.177 ms GPU |
| scale bilinear | 1080p, 0.7 x 1.3 | 0.0526 | 0.3402 | 6.46 | yes (max Δ 0.0e0) | luma: 1 launches, 0.047 ms GPU |
| fir | 1M samples, 8 taps | 0.0311 | 0.1717 | 5.51 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.8e-7 | luma: 1 launches, 0.026 ms GPU |
| fir | 1M samples, 64 taps | 0.0410 | 0.2046 | 4.99 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 4.8e-6 | luma: 1 launches, 0.036 ms GPU |
| fir | 1M samples, 128 taps | 0.0555 | 0.2543 | 4.58 | yes (max Δ 0.0e0); luma vs f64 ref max Δ 7.6e-6 | luma: 1 launches, 0.051 ms GPU |
| fir | 1M samples, 256 taps | 0.0887 | 0.6494 | 7.32 | yes (max Δ 2.5e-5); luma vs f64 ref max Δ 1.9e-5 | luma: 1 launches, 0.084 ms GPU |
| fir | 1M samples, 512 taps | 0.0701 | 0.6517 | 9.30 | yes (max Δ 1.4e-4); luma vs f64 ref max Δ 1.5e-4 | luma: 3 launches, 0.067 ms GPU |
| fir | 1M samples, 1024 taps | 0.0721 | 0.6509 | 9.02 | yes (max Δ 1.8e-4); luma vs f64 ref max Δ 1.8e-4 | luma: 3 launches, 0.070 ms GPU |
| fir | 1M samples, 8192 taps | 0.1199 | 0.6521 | 5.44 | yes (max Δ 5.7e-4) | luma: 6 launches, 0.122 ms GPU |
| fir | 16M samples, 8 taps | 0.3729 | 1.582 | 4.24 | yes (max Δ 0.0e0) | luma: 1 launches, 0.367 ms GPU |
| fir | 16M samples, 64 taps | 0.4235 | 2.104 | 4.97 | yes (max Δ 0.0e0) | luma: 1 launches, 0.420 ms GPU |
| fir | 16M samples, 128 taps | 0.7441 | 3.036 | 4.08 | yes (max Δ 0.0e0) | luma: 1 launches, 0.715 ms GPU |
| fir | 16M samples, 256 taps | 1.234 | 9.566 | 7.75 | yes (max Δ 2.9e-5) | luma: 1 launches, 1.233 ms GPU |
| fir | 16M samples, 1024 taps | 0.7791 | 9.568 | 12.28 | yes (max Δ 2.2e-4) | luma: 3 launches, 0.777 ms GPU |
| fir | 1024 x 4096 samples, 32 taps | 0.1061 | 0.6616 | 6.23 | yes (max Δ 0.0e0) | luma: 1 launches, 0.102 ms GPU |
| iir | 1M samples, biquad | 0.0873 | 274.3 | 3141.06 | luma vs f64 ref max Δ 2.2e-7; AF vs f64 ref max Δ 1.8e-7 | luma: 4 launches, 0.066 ms GPU |
| iir | 4M samples, biquad | 0.3115 | 1096.9 | 3521.92 | luma vs f64 ref max Δ 2.2e-7; AF vs f64 ref max Δ 1.8e-7 | luma: 4 launches, 0.274 ms GPU |
| iir | 16M samples, biquad | 1.094 | 4358.5 | 3982.99 | luma vs f64 ref max Δ 2.2e-7; AF vs f64 ref max Δ 2.0e-7 | luma: 4 launches, 1.028 ms GPU |
| iir | 1M samples, order 4 | 0.1067 | 272.5 | 2554.69 | luma vs f64 ref max Δ 5.5e-7; AF vs f64 ref max Δ 4.9e-7 | luma: 4 launches, 0.075 ms GPU |
| iir | 1024 x 4096 samples, biquad | 0.3059 | 7.061 | 23.08 | luma (first signals) vs f64 ref max Δ 1.6e-7; yes (max Δ 2.4e-7) | luma: 4 launches, 0.293 ms GPU |
| iir | 64 x 65536 samples, biquad | 0.3045 | 19.91 | 65.38 | luma (first signals) vs f64 ref max Δ 1.8e-7; yes (max Δ 2.4e-7) | luma: 4 launches, 0.290 ms GPU |

### First-call (cold) times

Job afcmp-v060-cold2-remote (1-20261203-151404-16993), 7 processes per cell, with the queue's builder kept off the laptop CPU during the job (an earlier cold job, 1-20261203-120804-1897, overlapped a background cargo build on that CPU and is not used).

Cold = first call in a fresh process, after the library's own initialisation and an unrelated 400 ms warm-up kernel; median of 7 processes per cell, children interleaved. `cold`: all on-disk kernel caches empty or off; `disk-warm`: caches filled by an earlier identical run. AF TF32 includes the cuBLAS math-mode call.

| case | luma cold ms | ArrayFire cold ms | ratio (AF/luma) | luma disk-warm ms | ArrayFire disk-warm ms | ratio (AF/luma) |
|---|---:|---:|---:|---:|---:|---:|
| 1 elementwise chain, 8 fused ops, 16M | 11.79 | 41.66 | 3.53 | 0.9081 | 0.7143 | 0.79 |
| 4 matmul f32, 4096 x 4096 x 4096 | 97.92 | 39.79 | 0.41 | 12.09 | 41.18 | 3.41 |
| 4 matmul TF32, 4096 x 4096 x 4096 | 34.13 | 31.87 | 0.93 | 8.476 | 34.02 | 4.01 |
| 11 stencil: 5-pt Jacobi, 2048 x 2048, 100 iterations | 44.87 | 71.31 | 1.59 | 8.272 | 14.61 | 1.77 |
