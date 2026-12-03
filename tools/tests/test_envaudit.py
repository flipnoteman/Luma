#!/usr/bin/env python3
"""Self-test of tools/envaudit.py on fixture trees: a clean tree passes, and each failure the audit names is found."""
import os
import subprocess
import sys
import tempfile

AUDIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "envaudit.py")
LEDGER = "LUMA_A\tuser\tW0\tnever\toff\nLUMA_T\tdev\tW1\tbefore-release\toff\n"


def tree(files):
    root = tempfile.mkdtemp()
    for path, text in files.items():
        os.makedirs(os.path.dirname(os.path.join(root, path)) or root, exist_ok=True)
        with open(os.path.join(root, path), "w") as fh:
            fh.write(text)
    return root


def audit(root, *flags):
    run = subprocess.run([sys.executable, AUDIT, "--root", root, *flags], capture_output=True, text=True)
    return run.returncode, run.stdout


def main():
    base = {"tools/env-vars.txt": LEDGER, "src/lib.rs": "LUMA_A LUMA_T", "guide/src/environment.md": "`LUMA_A`",
            "tools/removed-symbols.txt": "\\bLUMA_OLD\\b\n\\bOldMode\\b\n", "guide/src/migration.md": "LUMA_OLD OldMode"}
    assert audit(tree(base)) == (0, ""), audit(tree(base))
    code, out = audit(tree(base), "--release")
    assert code == 1 and "LUMA_T\ttemporary" in out, out  # leftover temporary
    clean = dict(base, **{"tools/env-vars.txt": "LUMA_A\tuser\tW0\tnever\toff\n", "src/lib.rs": "LUMA_A"})
    assert audit(tree(clean), "--release") == (0, ""), audit(tree(clean), "--release")
    code, out = audit(tree(dict(clean, **{"src/x.rs": "LUMA_NEW"})))
    assert code == 1 and out.strip() == "LUMA_NEW", out  # unlisted variable
    code, out = audit(tree(dict(clean, **{"src/x.rs": "enum OldMode {}"})), "--release")
    assert code == 1 and "OldMode" in out and "src/x.rs" in out, out  # removed name in code
    code, out = audit(tree(dict(clean, **{"guide/src/environment.md": ""})), "--release")
    assert code == 1 and "LUMA_A\tnot in" in out, out  # missing doc row
    print("envaudit self-test: ok")


if __name__ == "__main__":
    main()
