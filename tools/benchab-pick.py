#!/usr/bin/env python3
"""The rows and backends of an A/B, from the output of `tools/perfsnap check` (the front half of `benchab.sh --from-perfsnap`).

usage: benchab-pick.py FILE|-          (the output of `perfsnap check`, a file or stdin)

perfsnap prints one line per changed case and persona, `<suite/group/case> <size> [<persona>, <pass>]: ...` (the lines that follow
a decisions change start with spaces and are ignored). The cases that changed are the rows a GPU A/B has to measure; a persona
that changed names the backend the change can show on:

    rtx3090-cuda, rtx3080l-cuda -> cuda     rtx3090-wgpu, rtx3080l-wgpu, generic-wgpu -> wgpu
    defaults -> cuda and wgpu               apple-m5pro-metal -> none (no A/B queue for Metal)
    cpu-1t, cpu-16t -> none (the CPU backend is measured with `benchab.sh BASE NEW cpu`)

Prints `key=value` lines for benchab.sh:
    ONLY=<case>$,<case>$,...    exact luma-bench --only filters of the changed cases ("" when nothing changed)
    SUITES=ml,cfd,...           the suites of those cases
    BACKENDS=cuda wgpu          the GPU backends of the changed personas ("" when none)
    PERSONAS=...                the changed personas, comma separated
    CPU=1                       only when a cpu persona changed
Exit status 2 when the input has no `perfsnap: unchanged` / `perfsnap: FAILED` line (it is not perfsnap's output) or perfsnap
failed without naming a case (a non-deterministic or missing snapshot: fix that first).
"""
import re
import sys

HEAD = re.compile(r"^(?P<case>[A-Za-z0-9_.+-]+/\S+) (?P<size>.*?)\s*\[(?P<persona>[\w-]+), (?P<which>\w+)\]")
BACKENDS = {
    "rtx3090-cuda": ("cuda",),
    "rtx3080l-cuda": ("cuda",),
    "rtx3090-wgpu": ("wgpu",),
    "rtx3080l-wgpu": ("wgpu",),
    "generic-wgpu": ("wgpu",),
    "defaults": ("cuda", "wgpu"),
    "cpu-1t": (),
    "cpu-16t": (),
    "apple-m5pro-metal": (),
}


def pick(text):
    """(cases in order, personas in order, backends in order, whether a cpu persona changed, final verdict line)."""
    cases, personas, backends, cpu, verdict = [], [], [], False, None
    for line in text.splitlines():
        if line.startswith("perfsnap: "):
            verdict = line[len("perfsnap: "):].strip()
            continue
        m = HEAD.match(line)
        if not m:
            continue
        if m["case"] not in cases:
            cases.append(m["case"])
        p = m["persona"]
        if p not in personas:
            personas.append(p)
        if p.startswith("cpu-"):
            cpu = True
        for b in BACKENDS.get(p, ()):
            if b not in backends:
                backends.append(b)
    return cases, personas, backends, cpu, verdict


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    text = sys.stdin.read() if sys.argv[1] == "-" else open(sys.argv[1]).read()
    cases, personas, backends, cpu, verdict = pick(text)
    if verdict is None:
        print("benchab-pick: no `perfsnap: unchanged|FAILED` line: not the output of `perfsnap check`", file=sys.stderr)
        return 2
    if verdict == "FAILED" and not cases:
        print("benchab-pick: perfsnap FAILED without naming a changed case (NOT DETERMINISTIC, no golden, a failed run?): fix that first", file=sys.stderr)
        return 2
    print("ONLY=" + ",".join(c + "$" for c in cases))
    print("SUITES=" + ",".join(dict.fromkeys(c.split("/")[0] for c in cases)))
    print("BACKENDS=" + " ".join(backends))
    print("PERSONAS=" + ",".join(personas))
    if cpu:
        print("CPU=1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
