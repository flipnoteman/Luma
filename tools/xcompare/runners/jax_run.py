#!/usr/bin/env python3
"""xcompare runner for JAX. Protocol: see ../run.py. Needs `jax` with a CUDA backend (not installed by this repo).

exact f32: jax_default_matmul_precision = "highest"; tf32: "default" (TF32 on Ampere GPUs).
Every case is jitted: the first call (compile included) is reported as `first_ms`, the timed calls are
steady state. XLA fuses the elementwise chains; the note says so.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

ARGS = C.parse_args()


def probe():
    try:
        import jax
        import numpy
        devs = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
        if not devs:
            raise RuntimeError(f"no GPU device (jax.devices() = {jax.devices()})")
        import jaxlib
        C.emit({"event": "hello", "runner": "jax", "versions": {
            "jax": jax.__version__, "jaxlib": jaxlib.__version__, "numpy": numpy.__version__,
            "device": str(devs[0])}})
        return 0
    except Exception as e:
        C.emit({"event": "unavailable", "reason": f"{type(e).__name__}: {e}"[:300]})
        return 3


class Adapter:
    def __init__(self, variant):
        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg as jla
        import jax.scipy.signal as jsig
        self.jax, self.jnp = jax, jnp
        self.prec = "highest" if variant == "exact" else "default"
        jax.config.update("jax_default_matmul_precision", self.prec)

        def loop(n, body, u):
            return jax.lax.fori_loop(0, n, lambda _, u: body(u), u)

        def chol_solve(a, b):
            return jla.cho_solve((jnp.linalg.cholesky(a), True), b)

        self.hooks = {
            "conv2d": lambda x, k: jsig.correlate2d(x, k, mode="same"),
            "loop": loop,
            "einsum": jnp.einsum,
            "cholesky_solve": chol_solve,
        }

    def build(self, case):
        import _pyops
        op = case["op"]
        fn = self.jax.jit(_pyops.make(op, case, self.jnp, self.hooks))
        note = "jit: compile in first_ms"
        if op in ("saxpy", "ewchain", "softmax", "layernorm", "mlp"):
            note += "; XLA fuses the elementwise operations"
        if op == "heat":
            note += "; jax.lax.fori_loop inside the jit"
        if op == "conv2d":
            note += "; jax.scipy.signal.correlate2d (lax.conv)"
        if op == "cholesky_solve":
            note += "; jnp.linalg.cholesky + jax.scipy.linalg.cho_solve"
        if op in ("matmul", "bmm", "mlp", "einsum_attn"):
            note += f"; jax_default_matmul_precision={self.prec}"
        return fn, note

    def to_device(self, a):
        return self.jnp.asarray(a)

    def to_host(self, a):
        import numpy as np
        return np.asarray(a)

    def sync(self, out=None):
        if out is not None:
            self.jax.block_until_ready(out)

    def release(self):
        self.jax.clear_caches()


def main():
    if ARGS.probe:
        return probe()
    C.serve("jax", ARGS, Adapter(ARGS.variant))
    return 0


if __name__ == "__main__":
    sys.exit(main())
