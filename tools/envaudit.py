#!/usr/bin/env python3
"""Env-var ledger audit (W0 part B, finalised by W4-RELEASE).

Collects every LUMA_[A-Z0-9_]+ token in the repo's sources and docs and checks it against
tools/env-vars.txt (NAME<TAB>kind<TAB>owner<TAB>removal<TAB>default). Prints one offending name per
line and exits 1 if
  1. a token is not in the ledger (nor a removed variable of tools/removed-symbols.txt),
  2. a ledger entry's token appears nowhere (stale), or
  3. a `dev` entry has no removal.
With --release (the release checklist; a release commit must pass it) it also fails if
  4. any `dev` (temporary) entry is left,
  5. a pattern of tools/removed-symbols.txt (removed variables and the identifiers of their old
     paths) still matches anywhere outside CHANGELOG.md and guide/src/migration.md, or
  6. a `user`, `tuning` or `diagnostic` entry is not named in guide/src/environment.md.
--markdown prints the documented entries as the rows of a Markdown table (name, kind, default).
Usage: envaudit.py [--root DIR] [--release] [--markdown]   (DIR defaults to the repo root; used by the self-test)
"""
import os
import re
import sys

TOKEN = re.compile(rb"LUMA_[A-Z0-9_]+")
SCAN = ["src", "crates", "tests", "tools", "benches", "examples", "guide", "README.md", "CHANGELOG.md"]
SKIP_DIRS = {"target", ".git", "node_modules", "out", "book", "results"}
LEDGER = os.path.join("tools", "env-vars.txt")
REMOVED = os.path.join("tools", "removed-symbols.txt")
# The places a removed name may still be written: the history, the migration guide and the record of the API breaks.
REMOVED_OK = {"CHANGELOG.md", os.path.join("guide", "src", "migration.md"), os.path.join("tools", "public-api", "breaks-0.6.0.txt")}
ENV_DOC = os.path.join("guide", "src", "environment.md")
# user: public or configuration (a ContextOptions field: semver surface); tuning and diagnostic: documented, may change in a
# minor release; test: test and bench hooks; internal: prefix wildcards of the docs; dev: temporary, gone before a release.
KINDS = {"user", "tuning", "diagnostic", "test", "internal", "dev"}
DOCUMENTED = {"user", "tuning", "diagnostic"}


def files(root):
    for entry in SCAN:
        top = os.path.join(root, entry)
        if os.path.isfile(top):
            yield top
            continue
        for d, dirs, names in os.walk(top):
            # tools/tests holds the audit's own fixtures.
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not (entry == "tools" and d == top and x == "tests")]
            for n in names:
                yield os.path.join(d, n)


def read(path):
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    return None if b"\0" in data[:4096] else data


def tokens(root):
    skip = {os.path.abspath(os.path.join(root, x)) for x in (LEDGER, REMOVED)}
    found = set()
    for f in files(root):
        if os.path.abspath(f) in skip:
            continue
        data = read(f)
        if data is not None:
            found.update(m.decode() for m in TOKEN.findall(data))
    return found


def ledger(root):
    entries = {}
    bad = []
    with open(os.path.join(root, LEDGER)) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t")
            name = cols[0]
            entries[name] = cols
            if len(cols) < 5 or cols[1] not in KINDS or not cols[2]:
                bad.append(name)
    return entries, bad


def removed_patterns(root):
    path = os.path.join(root, REMOVED)
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [line.rstrip("\n") for line in fh if line.strip() and not line.startswith("#")]


def removed_hits(root):
    patterns = [(p, re.compile(p.encode())) for p in removed_patterns(root)]
    skip = {os.path.abspath(os.path.join(root, x)) for x in REMOVED_OK | {LEDGER, REMOVED}}
    hits = []
    for f in files(root):
        if os.path.abspath(f) in skip:
            continue
        data = read(f)
        if data is None:
            continue
        for text, pattern in patterns:
            if pattern.search(data):
                hits.append(f"{text}\t{os.path.relpath(f, root)}")
    return hits


def main():
    args = sys.argv[1:]
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    if "--root" in args:
        root = args[args.index("--root") + 1]
    entries, malformed = ledger(root)
    if "--markdown" in args:
        print("| Variable | Kind | Default and values |\n|---|---|---|")
        for name, c in sorted(entries.items()):
            if c[1] in DOCUMENTED:
                print(f"| `{name}` | {c[1]} | {c[4] if len(c) > 4 else ''} |")
        return 0
    found = tokens(root)
    offenders = set(malformed)
    gone = {m.decode() for p in removed_patterns(root) for m in TOKEN.findall(p.encode())}
    offenders |= found - entries.keys() - gone  # 1. unregistered (a removed name is checked by 5)
    offenders |= entries.keys() - found  # 2. stale
    offenders |= {n for n, c in entries.items() if c[1:2] == ["dev"] and (len(c) < 4 or not c[3].strip())}  # 3
    lines = sorted(offenders)
    if "--release" in args:
        lines += [f"{n}\ttemporary (dev) entry left" for n, c in sorted(entries.items()) if c[1] == "dev"]  # 4
        lines += [f"{hit}\tremoved symbol" for hit in removed_hits(root)]  # 5
        with open(os.path.join(root, ENV_DOC), encoding="utf-8") as fh:
            doc = fh.read()
        lines += [f"{n}\tnot in {ENV_DOC}" for n, c in sorted(entries.items())
                  if c[1] in DOCUMENTED and not re.search(r"\b" + re.escape(n) + r"\b", doc)]  # 6
    for line in lines:
        print(line)
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
