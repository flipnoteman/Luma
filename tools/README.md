# tools

Developer tooling; not part of the published crate. Each tool documents its own flags in its header (`tools/<name> --help` or the docstring).

## hygiene: the code-hygiene ratchet

`tools/hygiene` enforces the hygiene rules of `specs/wave-5/PLAN.md` §0 as a ratchet: per file and rule it counts the violations, compares them with `tools/hygiene-baseline.json`, and fails when any count rises. `handoff/merge.sh` runs it right after the trailer check. It is Python 3 without dependencies and takes about 2 s.

Scope is `src/` and `crates/*/src`. The counted rules:

| rule | counted | exception |
|---|---|---|
| `lines` | lines of the file; cap 1000, a file already over it may not grow | none (split first: pure moves, own commit) |
| `global_unjustified` / `global_justified` | `thread_local!` items, `static` Mutex/RwLock/OnceLock/LazyLock/Cell/atomics, `static mut` | a `// global: <why it cannot be owned>` comment on the item (or above it, or above its `thread_local!`) moves it to `global_justified`, which is counted against the baseline too |
| `ptr_identity` | pointers cast to integers: `as_ptr() as usize`, `ptr::from_ref(x) as usize`, `as *const T as usize` | none |
| `allow_dead` | `#[allow(dead_code)]`, `#[allow(unused…)]` (and `expect`), also `#![..]` | `cfg(test)` code |
| `exit_hook` | `atexit`/`on_exit`/`run_at_exit` calls, ctor/dtor/`#[used]` hooks, spawns inside `*exit*` functions and `run_at_exit` closures | `cfg(test)` code |
| `env_read` | `env::var`, `var_os`, `vars` outside `CONFIG_MODULES` | `cfg(test)` code. luma has no single config module yet (reads are in `src/tuning.rs`, `src/context/mod.rs` and 30 other files), so `CONFIG_MODULES` is empty and the baseline records every site |
| `unsafe_no_safety` | `unsafe` block/fn/impl/trait with no `SAFETY:` comment on the line, directly above it, or just inside the block (`# Safety` docs count) | `unsafe extern { .. }` blocks and fn-pointer types |

Test code is exempt from every rule but `lines` and `unsafe_no_safety`: `#[cfg(test)]` items, `#![cfg(test)]` files, files named by a `#[cfg(test)] mod x;` (and what they declare), `tests.rs`, `*_tests.rs` and `tests/` directories. The counts come from a lexer (comments and string contents are blanked) with bracket matching, not from grep; it is a heuristic, so a pattern it cannot see (an address cast across two lines) is not counted.

```
tools/hygiene check [--baseline-ref integ] [--tighten]   # exit 1 and a report on any rise
tools/hygiene report [--top 15]                          # totals per rule, the worst files
tools/hygiene show RULE [PATH]                           # every counted line of a rule
tools/hygiene baseline                                   # rewrite the baseline from the tree (this can raise it)
python3 tools/tests/test_hygiene.py                      # self-test on fixture trees
```

A failing `check` prints, per file and rule, the baseline count, the new count and the counted lines (those added since the merge base are marked `+`).

**Baseline.** `merge.sh` passes `--baseline-ref integ`, so the baseline is the file as committed on `integ`: a branch cannot loosen the ratchet by editing it. A file the baseline does not list (a split or a move target) may hold what other files of the same rule shed in the same change, and a `// global:` comment on an unjustified global replaces its count, so pure moves and justifying existing debt pass. Anything else new, including a justified global, needs the baseline raised on `integ` first: a reviewed `tools/hygiene baseline` commit.

**Tightening.** When counts fall, `check` prints a `NOTE`. Run `tools/hygiene check --tighten` and commit `tools/hygiene-baseline.json` with the branch, so the gain stays.
