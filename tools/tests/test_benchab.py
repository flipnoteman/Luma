#!/usr/bin/env python3
"""Self-test of the two judgements of the adaptive A/B (tools/benchab-job.sh): which rows `benchcmp.py --open` still calls open,
and which cases and backends `benchab-pick.py` takes from a `perfsnap check` output."""
import os
import subprocess
import sys
import tempfile

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, TOOLS)
import benchcmp  # noqa: E402


def rec(n, ms):
    return {"_n": n, "median_ms": ms, "min_ms": ms * 0.99, "launches": 1}


def side(values):
    return [rec(i + 1, v) for i, v in enumerate(values)]


def settled(base, new, th=0.05):
    bs, ns = side(base), side(new)
    b, n = benchcmp.aggregate(bs, "median"), benchcmp.aggregate(ns, "median")
    return benchcmp.is_settled(bs, ns, b, n, "median_ms", th)


def test_settle():
    assert settled([1.0, 1.0, 1.01, 1.0], [1.0, 1.01, 1.0, 1.0]), "a tight unchanged row needs no more rounds"
    assert settled([1.0, 1.0, 1.01, 1.0], [1.2, 1.21, 1.2, 1.2]), "a clear 20 % slowdown is flagged: settled"
    assert not settled([1.0, 1.0, 1.01, 1.0], [1.04, 1.04, 1.045, 1.04]), "4 % against a 5 % threshold is near the edge: the next round decides"
    assert not settled([1.0, 1.0, 1.0, 1.0], [1.2, 1.2, 0.95, 1.2]), "a slowdown whose pairs disagree is not settled"
    # One 40 % outlier: the spread of the side is 40 %, a change must exceed that to be flagged, and a median ratio of 1.01 is far inside.
    assert settled([1.0, 1.0, 1.0, 1.4], [1.01, 1.01, 1.01, 1.01])
    assert not benchcmp.is_settled(side([1.0]), side([1.0]), benchcmp.aggregate(side([1.0]), "median"), benchcmp.aggregate(side([1.0]), "median"), "median_ms", 0.05), "one sample a side"


def test_open_rows():
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, rows):
            with open(os.path.join(tmp, name), "w") as fh:
                for case, ms in rows:
                    fh.write('{"suite":"ml","case":"%s","size":"s","backend":"Cuda","median_ms":%s,"min_ms":%s}\n' % (case, ms, ms * 0.99))
        for n in (1, 2):
            write(f"a-cuda-ml-a{n}.jsonl", [("quiet", 1.0), ("edge", 1.0)])
            write(f"b-cuda-ml-b{n}.jsonl", [("quiet", 1.0), ("edge", 1.04)])
        out = subprocess.run([sys.executable, os.path.join(TOOLS, "benchcmp.py"), "--open", "--base", os.path.join(tmp, "a-cuda-ml-a*.jsonl"),
                              "--new", os.path.join(tmp, "b-cuda-ml-b*.jsonl")], capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout == "ml\tedge\ts\tCuda\n", (out.returncode, out.stdout, out.stderr)


def test_pick():
    text = "\n".join([
        "ml/rules/gram 4096x1024 [rtx3090-cuda, cold]: launch_direct 1 -> 2",
        "ml/attention/single T128 d64 [rtx3080l-wgpu, decisions] decisions (cold):",
        "  - Stage x staged @f.rs",
        "  + Stage x direct @f.rs",
        "ml/attention/single T128 d64 [rtx3090-cuda, decisions] decisions (warm):",
        "cfd/poisson/redblack2d [cpu-16t, warm]: sync 1 -> 0",
        "perfsnap: FAILED",
        "internal counters that changed (not stored in the golden, not a failure):",
        "  jit/fusion/chain 1024 [rtx3090-cuda, cold]: selcache_hit 3 -> 9",
    ])
    run = lambda t: subprocess.run([sys.executable, os.path.join(TOOLS, "benchab-pick.py"), "-"], input=t, capture_output=True, text=True)
    out = run(text)
    assert out.returncode == 0, out.stderr
    got = dict(line.split("=", 1) for line in out.stdout.splitlines())
    assert got["ONLY"] == "ml/rules/gram$,ml/attention/single$,cfd/poisson/redblack2d$", got
    assert got["SUITES"] == "ml,cfd" and got["BACKENDS"] == "cuda wgpu" and got["CPU"] == "1", got
    assert run("perfsnap: unchanged\n").stdout.splitlines()[0] == "ONLY=", "nothing changed: no rows"
    assert run("NOT DETERMINISTIC x y\nperfsnap: FAILED\n").returncode == 2, "a failure that names no case is not a selection"
    assert run("some other output\n").returncode == 2


if __name__ == "__main__":
    test_settle()
    test_open_rows()
    test_pick()
    print("benchab self-test: ok")
