#!/usr/bin/env python3
"""One cuBLAS product through CuPy for `tools/gemmncu.py`: `gemmncu_cupy.py M N K f32|tf32` (`CUPY_TF32=1` for tf32).
Two warm calls, then one inside a profiler range (`--profile-from-start off`)."""

import sys

import cupy
import numpy

m, n, k, unit = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = numpy.random.default_rng(1)
a = cupy.asarray(rng.random((m, k), dtype=numpy.float32) - 0.5)
b = cupy.asarray(rng.random((k, n), dtype=numpy.float32) - 0.5)
for _ in range(2):
    cupy.matmul(a, b)
cupy.cuda.Stream.null.synchronize()
cupy.cuda.runtime.profilerStart()
cupy.matmul(a, b)
cupy.cuda.Stream.null.synchronize()
cupy.cuda.runtime.profilerStop()
