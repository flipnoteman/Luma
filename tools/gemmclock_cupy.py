#!/usr/bin/env python3
"""CuPy product loop for `tools/gemmclock.py`: `gemmclock_cupy.py N f32|tf32 SECONDS`; prints `MS <median ms of the second half>`."""

import sys
import time

import cupy
import numpy

n, seconds = int(sys.argv[1]), float(sys.argv[3])
rng = numpy.random.default_rng(1)
a = cupy.asarray(rng.random((n, n), dtype=numpy.float32) - 0.5)
b = cupy.asarray(rng.random((n, n), dtype=numpy.float32) - 0.5)
times = []
t_end = time.time() + seconds
while time.time() < t_end:
    t = time.time()
    cupy.matmul(a, b)
    cupy.cuda.Stream.null.synchronize()
    times.append(time.time() - t)
half = sorted(times[len(times) // 2:])
print(f"MS {half[len(half) // 2] * 1e3:.3f}")
