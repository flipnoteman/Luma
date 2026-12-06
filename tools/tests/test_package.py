#!/usr/bin/env python3
"""The published `luma` crate holds no tool, result or data file of the repository (W4-RELEASE section 5): its
`cargo package --list` names nothing under the directories the root Cargo.toml excludes."""
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EXCLUDED = ("tools/", "guide/", "benchmarks/", ".github/")


def main():
    listed = subprocess.run(
        ["cargo", "package", "-p", "luma", "--locked", "--allow-dirty", "--list"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.split()
    assert "src/lib.rs" in listed, listed[:20]
    shipped = [path for path in listed if path.startswith(EXCLUDED)]
    assert not shipped, "files that must not ship in the luma crate:\n" + "\n".join(shipped)
    print("package self-test: ok")


if __name__ == "__main__":
    sys.exit(main())
