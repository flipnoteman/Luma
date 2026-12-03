#!/usr/bin/env python3
"""xcompare runner for CuPy. Protocol: see ../run.py. Needs `cupy` (not installed by this repo).

exact f32: CUPY_TF32=0 (CuPy's default); tf32: CUPY_TF32=1, set before CuPy is imported.
Elementwise chains are UNFUSED (one kernel per operation, as plain CuPy executes them); no cupy.fuse /
ElementwiseKernel is used, and the note of each row says so.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

ARGS = C.parse_args()
os.environ["CUPY_TF32"] = "1" if ARGS.variant == "tf32" else "0"  # before `import cupy`


def probe():
    try:
        import cupy as cp
        n = cp.cuda.runtime.getDeviceCount()
        if n < 1:
            raise RuntimeError("no CUDA device")
        import numpy
        C.emit({"event": "hello", "runner": "cupy", "versions": {
            "cupy": cp.__version__, "numpy": numpy.__version__,
            "cuda_runtime": str(cp.cuda.runtime.runtimeGetVersion()),
            "cuda_driver": str(cp.cuda.runtime.driverGetVersion())}})
        return 0
    except Exception as e:  # ImportError, no device, driver problems
        C.emit({"event": "unavailable", "reason": f"{type(e).__name__}: {e}"[:300]})
        return 3


class Adapter:
    def __init__(self):
        import cupy as cp
        import cupyx.scipy.linalg as cla
        import cupyx.scipy.ndimage as cnd
        self.cp = cp

        def loop(n, body, u):
            for _ in range(n):
                u = body(u)
            return u

        def chol_solve(a, b):
            l = cp.linalg.cholesky(a)
            y = cla.solve_triangular(l, b, lower=True)
            return cla.solve_triangular(l.T, y, lower=False)

        self.hooks = {
            "conv2d": lambda x, k: cnd.correlate(x, k, mode="constant", cval=0.0),
            "loop": loop,
            "einsum": cp.einsum,
            "cholesky_solve": chol_solve,
        }

    def build(self, case):
        import _pyops
        op = case["op"]
        fn = _pyops.make(op, case, self.cp, self.hooks)
        note = {
            "saxpy": "unfused: one kernel per operation",
            "ewchain": "unfused: one kernel per operation (16 kernels), no cupy.fuse",
            "softmax": "unfused, composed of cupy reductions and elementwise kernels",
            "layernorm": "unfused, composed of cupy reductions and elementwise kernels",
            "mlp": "cupy ops, one kernel per operation",
            "heat": "python loop of cupy.roll and elementwise kernels, every step a set of kernel launches",
            "conv2d": "cupyx.scipy.ndimage.correlate (direct, zero border)",
            "cholesky_solve": "cupy.linalg.cholesky + two cupyx triangular solves",
            "einsum_attn": "cupy.einsum",
            "fft": "cupy.fft.fft of a real f32 signal (cuFFT)",
            "fft2": "cupy.fft.fft2 of a real f32 array (cuFFT)",
        }.get(op, "")
        if op in ("matmul", "bmm", "mlp", "einsum_attn"):
            note = (note + "; " if note else "") + f"CUPY_TF32={os.environ['CUPY_TF32']}"
        return fn, note

    def to_device(self, a):
        return self.cp.asarray(a)

    def to_host(self, a):
        return self.cp.asnumpy(a)

    def sync(self, _out=None):
        self.cp.cuda.Stream.null.synchronize()

    def release(self):
        self.cp.get_default_memory_pool().free_all_blocks()


def main():
    if ARGS.probe:
        return probe()
    C.serve("cupy", ARGS, Adapter())
    return 0


if __name__ == "__main__":
    sys.exit(main())
