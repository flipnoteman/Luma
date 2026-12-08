#!/usr/bin/env python3
"""perfsnap's stored format round-trips, and a change in an internal counter never reaches the golden (its `--self-test`)."""
import os
import subprocess
import sys

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    out = subprocess.run([sys.executable, os.path.join(TOOLS, "perfsnap"), "--self-test"], capture_output=True, text=True)
    assert out.returncode == 0 and "self-test ok" in out.stdout, (out.stdout, out.stderr)
    print("perfsnap self-test: ok")


if __name__ == "__main__":
    sys.exit(main())
