#!/usr/bin/env python3
"""The TF32 tile rule of `src/jit/structured/contraction/plans.rs` (`tf32_tile_time`) against the measured grid.

    tools/tf32fit.py csv GPU LOG [LOG ...]   append the rows of tf32grid.sh logs as `gpu,m,n,k,route,tile,dev_us` to stdout
    tools/tf32fit.py check [--csv FILE]      per GPU: the geometric-mean regret of the pick against the best tile, next to the rule it replaced
                                             (the largest tile that gives two tiles a multiprocessor); the products it misses by over 4 %
    tools/tf32fit.py fit [--csv FILE]        refit the six constants on the rows (Nelder-Mead on the regret and the log error of the times)

The rows (`tools/tf32-grid.csv`) are the median device microseconds of a call of one product with each of the four tiles forced, on the
route the shape takes (`aligned`: all extents multiples of 4, else `ragged`: 4-byte lanes), from `tools/tf32grid.sh` jobs on an RTX 3090
(82 multiprocessors) and an RTX 3080 Laptop (48). `cost` below is `tf32_tile_time` of the Rust code.
"""
import csv
import math
import os
import random
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
UNITS = {"3090": 82, "3080L": 48}
TILES = [(128, 128), (128, 64), (64, 128), (64, 64)]
# F: fill (steps of K), g: panels, q: last round, then the rate of the big tile on 4-byte lanes, of the four-warp tiles on 16-byte and on 4-byte lanes.
NAMES = ["F", "g", "q", "big_s", "four_v", "four_s"]
CONSTANTS = {"F": 150.0, "g": 0.55, "q": 0.8, "big_s": 1.24, "four_v": 0.9, "four_s": 1.14}


def cost(shape, tile, route, units, p):
    """tf32_tile_time: resident workgroups and rate of the kernel, rounds of the busiest multiprocessor, fill and panels."""
    m, n, k = shape
    scalar = route == "ragged"
    if tile == (128, 128):
        resident, rate = (1, p["big_s"]) if scalar else (2, 1.0)
    elif tile == (64, 64) and scalar:
        resident, rate = 3, p["four_s"]
    else:
        resident, rate = 2, p["four_s"] if scalar else p["four_v"]
    busiest = -(-(-(-m // tile[0])) * (-(-n // tile[1])) // units)
    full, last = divmod(busiest, resident)
    rounds = full + ((last / resident) ** p["q"] if last else 0)
    area, panel = tile[0] * tile[1] / 16384, (tile[0] + tile[1]) / 256
    return rounds * resident * (area * rate * (k + p["F"]) + p["g"] * panel * k)


def two_tiles_a_unit(shape, units):
    """The rule the model replaced: the largest tile of the menu with two tiles a multiprocessor, else the smallest."""
    m, n, _ = shape
    return next((t for t in TILES if -(-m // t[0]) * -(-n // t[1]) >= units * 2), TILES[-1])


def pick(shape, route, units, p):
    """The tile the plan takes: the model's among the tiles with two workgroups a multiprocessor (below that, and over a K that the steps of
    16 of the aligned kernel do not divide, the old rule and K split)."""
    m, n, k = shape
    if -(-m // 64) * -(-n // 64) < 2 * units or (route == "aligned" and k % 16):
        return two_tiles_a_unit(shape, units)
    fits = [t for t in TILES if -(-m // t[0]) * -(-n // t[1]) >= 2 * units]
    return min(fits, key=lambda t: cost(shape, t, route, units, p))


def load(path):
    sets = defaultdict(lambda: defaultdict(lambda: {"cells": {}}))
    for row in csv.DictReader(open(path)):
        shape = (int(row["m"]), int(row["n"]), int(row["k"]))
        cell = sets[row["gpu"]][shape]
        cell["route"] = row["route"]
        cell["cells"][tuple(map(int, row["tile"].split("x")))] = float(row["dev_us"])
    return {gpu: {s: c for s, c in shapes.items() if len(c["cells"]) == 4} for gpu, shapes in sets.items()}


def geomean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def check(sets, p, verbose=True):
    for gpu, shapes in sorted(sets.items()):
        units = UNITS[gpu]
        new, old = [], []
        for shape in sorted(shapes, key=lambda s: (s[0] * s[1] * s[2], s)):
            c = shapes[shape]
            best = min(c["cells"].values())
            t, o = pick(shape, c["route"], units, p), two_tiles_a_unit(shape, units)
            new.append(c["cells"][t] / best)
            old.append(c["cells"][o] / best)
            if verbose and new[-1] > 1.04:
                print(f"  {gpu} {shape} {c['route']}: picks {t[0]}x{t[1]} {new[-1]:.3f} (old {o[0]}x{o[1]} {old[-1]:.3f}), best {min(c['cells'], key=c['cells'].get)}")
        print(f"{gpu}: {len(new)} products, regret geomean {geomean(new):.4f} max {max(new):.3f} (old rule {geomean(old):.4f} max {max(old):.3f})")


def objective(sets, lam=0.15):
    def f(x):
        p = dict(zip(NAMES, x))
        if p["F"] < 0 or p["g"] < 0 or not 0.2 <= p["q"] <= 1.5 or any(not 0.3 < p[k] < 3 for k in NAMES[3:]):
            return 1e9
        regret = fit = count = n = 0
        for gpu, shapes in sets.items():
            units = UNITS[gpu]
            data = [(c["cells"], {t: cost(s, t, c["route"], units, p) for t in c["cells"]}) for s, c in shapes.items()]
            scale = sum(math.log(us / pred[t]) for cells, pred in data for t, us in cells.items()) / (4 * len(data))
            for cells, pred in data:
                regret += math.log(cells[min(pred, key=pred.get)] / min(cells.values()))
                count += 1
                fit += sum((math.log(us / pred[t]) - scale) ** 2 for t, us in cells.items())
                n += 4
        return regret / count + lam * fit / n
    return f


def nelder_mead(f, x0, scale, iters):
    pts = [x0[:]] + [[x + (scale[j] if i == j else 0) for j, x in enumerate(x0)] for i in range(len(x0))]
    vals = [f(p) for p in pts]
    n = len(x0)
    for _ in range(iters):
        order = sorted(range(n + 1), key=vals.__getitem__)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        c = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        r = [2 * c[j] - pts[-1][j] for j in range(n)]
        fr = f(r)
        if fr < vals[0]:
            e = [3 * c[j] - 2 * pts[-1][j] for j in range(n)]
            fe = f(e)
            pts[-1], vals[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = r, fr
        else:
            s = [(c[j] + pts[-1][j]) / 2 for j in range(n)]
            fs = f(s)
            if fs < vals[-1]:
                pts[-1], vals[-1] = s, fs
            else:
                for i in range(1, n + 1):
                    pts[i] = [(pts[0][j] + pts[i][j]) / 2 for j in range(n)]
                    vals[i] = f(pts[i])
    best = min(range(n + 1), key=vals.__getitem__)
    return pts[best], vals[best]


def fit(sets, restarts=12):
    random.seed(0)
    f, best = objective(sets), None
    for _ in range(restarts):
        x0 = [random.uniform(60, 200), random.uniform(0, 0.8), random.uniform(0.4, 1.0)] + [random.uniform(0.9, 1.4) for _ in NAMES[3:]]
        scale = [20, 0.1, 0.1] + [0.1] * 3
        x, v = nelder_mead(f, x0, scale, 900)
        x, v = nelder_mead(f, x, [s * 0.3 for s in scale], 900)
        if best is None or v < best[1]:
            best = (x, v)
    return dict(zip(NAMES, best[0])), best[1]


RESULT = re.compile(r'RESULT alt=(\S+) chosen="[^"]*" first_us=\S+ wall_us=\S+ wall_spread=\S+ dev_us=(\S+)')


def to_csv(gpu, logs):
    w = csv.writer(sys.stdout, lineterminator="\n")
    for path in logs:
        shape = None
        for line in open(path, errors="replace"):
            if line.startswith("## ROW"):
                shape = tuple(map(int, line.split()[2:5]))
            elif shape and (m := RESULT.match(line)) and (t := re.fullmatch(r"r(aligned|ragged)_t(\d+x\d+)", m[1])):
                w.writerow([gpu, *shape, t[1], t[2], m[2]])


def main():
    args = sys.argv[1:]
    if args[:1] == ["csv"]:
        to_csv(args[1], args[2:])
        return
    path = args[args.index("--csv") + 1] if "--csv" in args else os.path.join(HERE, "tf32-grid.csv")
    sets = load(path)
    if args[:1] == ["check"]:
        check(sets, CONSTANTS)
    elif args[:1] == ["fit"]:
        p, v = fit(sets)
        print({k: round(x, 3) for k, x in p.items()}, round(v, 5))
        check(sets, p)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
