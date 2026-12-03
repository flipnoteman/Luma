"""The cases written once against the numpy API, for CuPy (`cupy`) and JAX (`jax.numpy`).

`make(op, case, xp, hooks)` returns f(ins) -> {output name: array}. hooks supplies what the two
frameworks spell differently: conv2d(x, k), cholesky_solve(a, b), loop(n, body, init), einsum(spec, a, b).
Layouts: everything is a row-major numpy array; no transposed copies are made.
"""
from _common import Skip


def make(op, case, xp, hooks):
    if op == "saxpy":
        a = case["a"]
        return lambda i: {"out": a * i["x"] + i["y"]}
    if op == "ewchain":
        def chain(i):
            x, y = i["x"], i["y"]
            a = x * y
            a = a + x
            a = a * 0.5
            a = a - y
            a = xp.tanh(a)
            a = a * a
            a = a + 1.0
            a = xp.sqrt(a)
            a = a * x
            a = a + 0.25
            a = xp.exp(a)
            a = a - y
            a = a * 0.5
            a = xp.abs(a)
            a = a + x
            return {"out": xp.sin(a)}
        return chain
    if op == "sum":
        return lambda i: {"out": i["x"].sum(axis=1)}
    if op == "softmax":
        def softmax(i):
            x = i["x"]
            e = xp.exp(x - x.max(axis=1, keepdims=True))
            return {"out": e / e.sum(axis=1, keepdims=True)}
        return softmax
    if op == "layernorm":
        eps = case["eps"]
        def layernorm(i):
            x = i["x"]
            mu = x.mean(axis=1, keepdims=True)
            c = x - mu
            var = (c * c).mean(axis=1, keepdims=True)
            return {"out": c / xp.sqrt(var + eps)}
        return layernorm
    if op in ("matmul", "bmm"):
        return lambda i: {"out": xp.matmul(i["a"], i["b"])}
    if op == "sort":
        return lambda i: {"out": xp.sort(i["x"])}
    if op == "cumsum":
        return lambda i: {"out": xp.cumsum(i["x"])}
    if op == "fft":
        return lambda i: {"out": xp.fft.fft(i["x"])}
    if op == "fft2":
        return lambda i: {"out": xp.fft.fft2(i["x"])}
    if op == "conv2d":
        return lambda i: {"out": hooks["conv2d"](i["x"], i["k"])}
    if op == "heat":
        alpha, steps = case["alpha"], case["steps"]
        def step(u):
            lap = xp.roll(u, 1, 0) + xp.roll(u, -1, 0) + xp.roll(u, 1, 1) + xp.roll(u, -1, 1) - 4.0 * u
            return u + alpha * lap
        return lambda i: {"out": hooks["loop"](steps, step, i["u0"])}
    if op == "einsum_attn":
        return lambda i: {"out": hooks["einsum"]("bhqd,bhkd->bhqk", i["q"], i["k"])}
    if op == "cholesky_solve":
        return lambda i: {"out": hooks["cholesky_solve"](i["a"], i["b"])}
    if op == "mlp":
        lr, bt = case["lr"], case["batch"]
        def mlp(i):
            x, y = i["x"], i["onehot"]
            z1 = x @ i["w1"] + i["b1"]
            h1 = xp.maximum(z1, 0.0)
            z2 = h1 @ i["w2"] + i["b2"]
            h2 = xp.maximum(z2, 0.0)
            lg = h2 @ i["w3"] + i["b3"]
            m = lg.max(axis=1, keepdims=True)
            e = xp.exp(lg - m)
            s = e.sum(axis=1, keepdims=True)
            loss = ((m + xp.log(s)).sum() - (lg * y).sum()) / bt
            dl = (e / s - y) / bt
            dw3, db3 = h2.T @ dl, dl.sum(axis=0)
            dz2 = xp.where(z2 > 0, dl @ i["w3"].T, 0.0)
            dw2, db2 = h1.T @ dz2, dz2.sum(axis=0)
            dz1 = xp.where(z1 > 0, dz2 @ i["w2"].T, 0.0)
            dw1, db1 = x.T @ dz1, dz1.sum(axis=0)
            g = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}
            out = {k: i[k] - lr * g[k] for k in g}
            out["loss"] = xp.reshape(loss, (1,))
            return out
        return mlp
    raise Skip(f"op {op} is not implemented")
