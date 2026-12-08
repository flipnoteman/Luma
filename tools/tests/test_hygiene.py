#!/usr/bin/env python3
"""Self-test of tools/hygiene on fixture trees: each rule fires on a violation and stays quiet on its sanctioned forms."""
import json
import os
import subprocess
import sys
import tempfile

HYGIENE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hygiene")
BASELINE = "tools/hygiene-baseline.json"


def tree(files):
    root = tempfile.mkdtemp()
    put(root, files)
    return root


def put(root, files):
    for path, text in files.items():
        os.makedirs(os.path.dirname(os.path.join(root, path)) or root, exist_ok=True)
        with open(os.path.join(root, path), "w") as fh:
            fh.write(text)


def run(root, *args):
    done = subprocess.run([sys.executable, HYGIENE, "--root", root, *args], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def check(root, *flags):
    return run(root, "check", *flags)


def baselined(files):
    """A tree whose baseline is its own counts."""
    root = tree(files)
    assert run(root, "baseline")[0] == 0
    assert check(root)[0] == 0
    return root


def fails(root, *needles):
    code, out = check(root)
    assert code == 1, out
    for needle in needles:
        assert needle in out, (needle, out)
    return out


CLEAN = {"src/lib.rs": "pub fn f() {}\n", "crates/luma-x/src/lib.rs": "pub fn g() {}\n"}
TEST_SKIPS = "#[cfg(test)]\nmod tests {\n    #[allow(dead_code)]\n    fn x() {}\n    thread_local! { static T: std::cell::Cell<u8> = const { std::cell::Cell::new(0) }; }\n    fn e() { let _ = std::env::var(\"A\"); }\n}\n"


def main():
    # a clean tree passes; the baseline lists nothing
    root = baselined(CLEAN)
    assert json.load(open(os.path.join(root, BASELINE)))["files"] == {}

    # a synthetic file over the cap fails, naming file, rule and numbers; 1000 lines is fine
    root = baselined(CLEAN)
    put(root, {"src/big.rs": "// x\n" * 1000})
    assert check(root)[0] == 0
    put(root, {"src/big.rs": "// x\n" * 1001})
    fails(root, "src/big.rs: lines: 1001, limit 1000")

    # a file over the cap in the baseline may not grow, may shrink, and the baseline tightens
    root = baselined(dict(CLEAN, **{"src/big.rs": "// x\n" * 1200}))
    assert json.load(open(os.path.join(root, BASELINE)))["files"]["src/big.rs"] == {"lines": 1200}
    put(root, {"src/big.rs": "// x\n" * 1201})
    fails(root, "lines: 1201, limit 1200")
    put(root, {"src/big.rs": "// x\n" * 1100})
    code, out = check(root)
    assert code == 0 and "NOTE" in out, out
    assert check(root, "--tighten")[0] == 0
    assert json.load(open(os.path.join(root, BASELINE)))["files"]["src/big.rs"] == {"lines": 1100}
    put(root, {"src/big.rs": "// x\n" * 1150})
    fails(root, "limit 1100")

    # each rule, with the offending line named
    cases = {
        "global_unjustified": ("thread_local! {\n    static NEW: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };\n}\n", "static NEW"),
        "global_unjustified ": ("static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);\n", "static COUNT"),
        "global_unjustified  ": ("static mut RAW: u8 = 0;\n", "static mut RAW"),
        "ptr_identity": ("fn k(a: &u8) -> usize { a as *const u8 as usize }\n", "as *const u8 as usize"),
        "ptr_identity ": ("fn k(a: &std::sync::Arc<u8>) -> usize { std::sync::Arc::as_ptr(a) as usize }\n", "Arc::as_ptr"),
        "allow_dead": ("#[allow(dead_code)]\nfn unused() {}\n", "allow(dead_code)"),
        "allow_dead ": ("#![allow(unused_variables, clippy::all)]\n", "allow(unused_variables"),
        "exit_hook": ("extern \"C\" { fn atexit(f: extern \"C\" fn()) -> i32; }\nextern \"C\" fn bye() {}\nfn arm() { unsafe { atexit(bye) }; }\n", "atexit(bye)"),
        "exit_hook ": ("fn arm(ctx: &C) { ctx.run_at_exit(Box::new(|d| { std::thread::spawn(|| {}); })); }\n", "run_at_exit"),
        "env_read": ("fn v() -> bool { std::env::var(\"LUMA_X\").is_ok() }\n", "env::var"),
        "env_read ": ("fn v() -> bool { std::env::var_os(\"LUMA_X\").is_some() }\n", "env::var_os"),
        "unsafe_no_safety": ("fn u(p: *const u8) -> u8 { unsafe { *p } }\n", "unsafe { *p }"),
        "unsafe_no_safety ": ("struct S;\nunsafe impl Send for S {}\n", "unsafe impl Send"),
    }
    for key, (source, needle) in cases.items():
        rule = key.strip()
        root = baselined(CLEAN)
        put(root, {"src/new.rs": source})
        out = fails(root, f"src/new.rs: {rule}: baseline 0 -> now", needle)
        assert "src/new.rs:" in out
        # a count that is already in the baseline passes; one more does not
        assert run(root, "baseline")[0] == 0 and check(root)[0] == 0
        put(root, {"src/new.rs": source + source.replace("RAW", "RAW2").replace("NEW", "NEW2").replace("COUNT", "COUNT2").replace("bye", "bye2")})
        assert check(root)[0] == 1, rule

    # sanctioned forms pass
    sanctioned = {
        "justified global is counted, not unjustified": None,
        "test code": TEST_SKIPS,
        "SAFETY above": "fn u(p: *const u8) -> u8 {\n    // SAFETY: p is valid.\n    unsafe { *p }\n}\n",
        "SAFETY same line": "fn u(p: *const u8) -> u8 { unsafe { *p } // SAFETY: p is valid\n}\n",
        "SAFETY inside": "fn u(p: *const u8) -> u8 {\n    unsafe {\n        // SAFETY: p is valid\n        *p\n    }\n}\n",
        "doc Safety": "/// # Safety\n/// p is valid\n#[inline]\npub unsafe fn u(p: *const u8) -> u8 { *p } // SAFETY: documented\n",
        "extern block and fn pointer": "unsafe extern \"C\" { fn getpid() -> i32; }\ntype F = unsafe extern \"C\" fn(i32) -> i32;\ntype G = unsafe fn(u8);\n",
        "text in strings and comments": "// thread_local! { static A: Cell<u8> }\nconst S: &str = \"#[allow(dead_code)] static B: AtomicU8 std::env::var unsafe { }\";\nconst R: &str = r#\"atexit(x) unsafe { }\"#;\n/* #[allow(unused)] /* nested */ static C: Mutex<()> */\n",
        "plain static data": "static TABLE: [u8; 2] = [1, 2];\nstatic NAME: &str = \"Mutex\";\nfn lifetimes(_: &'static str) {}\n",
        "allow under cfg_attr(test)": "#![cfg_attr(test, allow(dead_code))]\n",
        "ptr to ptr": "fn k(a: &u8) -> *const u8 { a as *const u8 }\nfn n(len: u8) -> usize { len as usize }\n",
    }
    for name, source in sanctioned.items():
        if source is None:
            continue
        root = baselined(CLEAN)
        put(root, {"src/ok.rs": source})
        code, out = check(root)
        assert code == 0, (name, out)

    # test files: *_tests.rs, tests.rs, files named by `#[cfg(test)] mod x;` (and what they declare), `#![cfg(test)]`
    root = baselined(CLEAN)
    body = "#[allow(dead_code)]\nfn x() {}\nfn e() { let _ = std::env::var(\"A\"); }\n"
    put(root, {
        "src/lib.rs": "#[cfg(test)]\nmod helper;\nmod unit_tests;\n#[cfg(test)]\nmod tests;\n",
        "src/helper.rs": "mod inner;\n" + body,
        "src/helper/inner.rs": body,
        "src/unit_tests.rs": body,
        "src/tests.rs": body,
        "src/gated.rs": "#![cfg(test)]\n" + body,
        "src/sub/tests/case.rs": body,
    })
    code, out = check(root)
    assert code == 0, out
    put(root, {"src/lib.rs": "mod helper;\n"})  # no longer declared as test code: helper.rs and inner.rs count
    fails(root, "src/helper.rs: allow_dead", "src/helper/inner.rs: env_read")

    # a justified global counts against the baseline too; what another file shed pays for a move, and a comment on an unjustified one
    root = baselined(dict(CLEAN, **{"src/a.rs": "static A: std::sync::Mutex<u8> = std::sync::Mutex::new(0);\n"}))
    put(root, {"src/a.rs": "// global: the process owns it\nstatic A: std::sync::Mutex<u8> = std::sync::Mutex::new(0);\n"})
    assert check(root, "--tighten")[0] == 0  # justifying what was unjustified
    assert json.load(open(os.path.join(root, BASELINE)))["files"] == {"src/a.rs": {"global_justified": 1}}
    put(root, {"src/b.rs": "// global: another\nstatic B: std::sync::Mutex<u8> = std::sync::Mutex::new(0);\n"})
    fails(root, "src/b.rs: global_justified: baseline 0 -> now 1")  # a new justified one is not paid for by anything
    put(root, {"src/a.rs": "", "src/b.rs": "// global: the process owns it\nstatic A: std::sync::Mutex<u8> = std::sync::Mutex::new(0);\n"})
    assert check(root, "--tighten")[0] == 0  # moved
    assert json.load(open(os.path.join(root, BASELINE)))["files"] == {"src/b.rs": {"global_justified": 1}}
    put(root, {"src/c.rs": "static C: std::sync::Mutex<u8> = std::sync::Mutex::new(0);\n"})
    fails(root, "src/c.rs: global_unjustified")  # a justified one never pays for an unjustified one

    # justified: the comment on the item, above it, or above the thread_local! block
    root = baselined(CLEAN)
    put(root, {"src/g.rs": "// global: why\nstatic A: std::sync::Mutex<u8> = std::sync::Mutex::new(0);\n"
                           "static B: std::sync::Mutex<u8> = std::sync::Mutex::new(0); // global: why\n"
                           "// global: why\nthread_local! {\n    static C: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };\n}\n"})
    out = fails(root, "src/g.rs: global_justified: baseline 0 -> now 3")
    assert "global_unjustified" not in out, out

    # the baseline comes from a git ref when given: editing the baseline file does not loosen the ratchet
    root = baselined(CLEAN)
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"], ["branch", "-M", "integ"]):
        subprocess.run(["git", "-C", root, *cmd], check=True, capture_output=True)
    put(root, {"src/new.rs": "#[allow(dead_code)]\nfn a() {}\n"})
    assert run(root, "baseline")[0] == 0  # the branch raises its own baseline
    assert check(root)[0] == 0
    for cmd in (["checkout", "-qb", "branch"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "branch"]):
        subprocess.run(["git", "-C", root, *cmd], check=True, capture_output=True)
    code, out = check(root, "--baseline-ref", "integ")
    assert code == 1 and "src/new.rs: allow_dead: baseline 0 -> now 1" in out and "+ src/new.rs:1:" in out, out

    print("hygiene self-test: ok")


if __name__ == "__main__":
    main()
