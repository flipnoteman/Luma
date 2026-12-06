# Release checklist: luma 0.6.0

For the maintainer who publishes the release (GitHub repository `flipnoteman/Luma` and the crates on crates.io).
The branch `rel-docs` carries everything except the steps that publish something: the version is already 0.6.0
in every manifest and in `Cargo.lock`, the changelog entry is written, and the guide is ready. Nothing has been
tagged, pushed to GitHub or published.

Commands are run from the repository root unless a step says otherwise. Replace `YYYY-MM-DD` with the release
date.

## 0. Before you start

- [ ] **Owner rights on crates.io** for the six existing crates: `luma`, `luma-hal-core`, `luma-hal-cpu`,
      `luma-hal-cuda`, `luma-hal-metal`, `luma-hal-wgpu`. The seventh, **`luma-hal-io`, is new** (the crates.io
      name `luma-io` belongs to an unrelated project; do not rename it back).
- [ ] **A crates.io API token** with the scopes `publish-new` and `publish-update` (needed at least for the first
      publish of `luma-hal-io`; see step 5 for why). `cargo login` with it on the machine you publish from.
- [ ] **Stable Rust 1.99 or newer** (`rust-version = "1.99"`), `jq`, and optionally `mdbook` 0.5.4 to look at the
      guide locally.
- [ ] Note: crates.io's newest luma is **0.5.1**. The `v0.5.2` tag exists (GitHub `main` is at it), but 0.5.2
      never reached crates.io. If a GitHub release was published for `v0.5.2`, read the log of its "Publish to
      crates.io" (`main.yml`) run before you start: whatever stopped it (tests, auth, trusted-publishing setup)
      would stop 0.6.0 too.
      0.6.0 goes straight from 0.5.1 on crates.io; that is fine, 0.5.2 does not have to be published first.

## 1. Bring the release branch up to date

`rel-docs` is based on the integration branch `cpu-offload` at `daffd744`.

```sh
git fetch origin
git switch rel-docs
git log --oneline daffd744..rel-docs      # the release-prep commits, nothing else
```

- [ ] If `cpu-offload` has moved past `daffd744`, rebase: `git rebase cpu-offload`. The usual conflicts are
      `CHANGELOG.md` (keep both sides' entries inside `## [0.6.0] - <date>`) and the lockfiles. For a lockfile
      conflict take the `cpu-offload` side and regenerate: `cargo update --workspace --offline` at the root, in
      `tools/afcompare/` and in `tools/xcompare/runners/luma/` (each changes only the luma crates' versions).
- [ ] `cargo metadata --locked --format-version 1 > /dev/null` succeeds (the lockfile is current).
- [ ] Merge into the integration branch (fast-forward when nothing moved): `git switch cpu-offload && git merge --ff-only rel-docs`.

## 2. Fill the release notes

`release-notes/v0.6.0.md` is the text of the GitHub release. Before publishing:

- [ ] Fill the section "Measured against 0.5.2 and other libraries" (the end-of-wave numbers; they come from
      the project owner) and the matching tables in `guide/src/benchmarks.md` (the `RELEASE:` comments say
      which script generates each).
- [ ] Resolve the row marked **PENDING USER DECISION** (CUDA `ml/train/sgd_*` first call): keep it as an
      accepted cost or replace it with the fix's numbers, as the project owner decides.
- [ ] Remove the "Draft" box and every `TODO(release)` line. `grep -n 'TODO(release)\|PENDING\|pending' release-notes/v0.6.0.md guide/src/benchmarks.md` prints nothing.

## 3. The release commit

```sh
sed -i 's/^## \[0.6.0\] - <date>$/## [0.6.0] - YYYY-MM-DD/' CHANGELOG.md
head -12 CHANGELOG.md     # "## [Unreleased]" (empty) above "## [0.6.0] - YYYY-MM-DD"
git commit -am "chore: release 0.6.0"
```

- [ ] `grep -n '<date>' CHANGELOG.md` prints nothing.
- [ ] `grep -n '^version' Cargo.toml` shows `version = "0.6.0"` in `[workspace.package]`, and the six
      `luma-*` entries of `[workspace.dependencies]` say `version = "0.6.0"`.

## 4. Final local checks (on the release commit)

These are what the release workflow runs, plus the packaging checks. Use a fresh target directory for the
publish dry-run: a dry-run reuses a stale build of a same-version crate from an earlier dry-run and then
reports false compile errors.

```sh
export LUMA_DEVICE=cpu
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --locked
cargo test --release --locked                      # what main.yml runs before publishing
python3 tools/envaudit.py --release                 # no leftover development switch
cargo package --workspace --locked --list | grep -E '^(tools|guide|release-notes|RELEASE)' ; echo "^ must be empty"
CARGO_TARGET_DIR=$(mktemp -d) cargo publish --workspace --dry-run --locked
```

- [ ] All succeed. The workspace dry-run packages and verifies the seven crates in dependency order (it
      resolves the luma crates against each other locally) and ends with seven "aborting upload due to dry run"
      lines. Expected sizes: `luma` about 9.5 MiB (2.5 MiB compressed), the others under 1.1 MiB.
- [ ] Not a failure: `cargo publish --dry-run -p <crate>` for a single crate works only for `luma-hal-core` and
      `luma-hal-io`; the other five fail with "failed to select a version for the requirement
      `luma-hal-core = "^0.6.0"`" until `luma-hal-core` 0.6.0 is on crates.io. Use the workspace dry-run above.

## 5. Choose how the crates get published

`.github/workflows/main.yml` ("Publish to crates.io") runs when a GitHub release is **published**: it checks
that the tag equals the `luma` version, runs `cargo test --release --locked` on the CPU backend, then
`cargo publish --workspace --locked` with a token from crates.io trusted publishing
(`rust-lang/crates-io-auth-action`, GitHub environment `release`).

Trusted publishing cannot create a crate: crates.io accepts it only for crates that already exist and have
trusted publishing configured for this repository and workflow. **`luma-hal-io` does not exist yet**, so the
workflow as it is would publish some crates and then fail at `luma-hal-io`, leaving a half-published release.
And `cargo publish --workspace` refuses to start when any of the seven versions already exists. Pick one path:

**Path A (recommended): publish by hand, then let the release run only its checks.**

1. Publish all seven from the release commit with your API token (step 6) **before** publishing the GitHub
   release.
2. Publish the GitHub release (step 7). `main.yml` then checks the tag and runs the tests, and its `Publish`
   step fails with "crate luma-hal-core@0.6.0 already exists on crates.io index". That failure is expected;
   check that it is exactly that message and that the test step before it passed.
3. Afterwards configure trusted publishing for `luma-hal-io` (crates.io > crate settings > Trusted Publishing:
   repository `flipnoteman/Luma`, workflow `main.yml`, environment `release`), so 0.6.1 can go through the workflow.

**Path B: the workflow publishes.** Publish only `luma-hal-io` by hand first, configure its trusted publishing,
and change the workflow's `Publish` step so it skips versions that already exist (a per-crate loop in the order
of step 6 that checks `https://crates.io/api/v1/crates/<name>/0.6.0` before `cargo publish -p <name> --locked`).
That edit is not on this branch; it needs its own commit and review before the tag.

Under either path, confirm first that the six existing crates have trusted publishing set up for this
repository (crates.io > each crate > Settings), if the workflow is to publish them.

## 6. Publish the crates (path A)

From the release commit, clean tree, logged in with the API token. Order matters: a crate's dependencies must
be in the crates.io index before it is published. `cargo publish` waits until the crate it uploaded appears in
the index before it returns, so the next command can follow directly; if a command fails with "no matching
package named `luma-hal-core`", wait a minute and run it again.

```sh
git status --short            # must print nothing
cargo publish --locked -p luma-hal-core
cargo publish --locked -p luma-hal-io       # new crate: needs publish-new
cargo publish --locked -p luma-hal-cpu
cargo publish --locked -p luma-hal-cuda
cargo publish --locked -p luma-hal-metal
cargo publish --locked -p luma-hal-wgpu
cargo publish --locked -p luma              # last: depends on all six
```

(`cargo publish --workspace --locked` does the same in one command and in this order, but stops at the first
error; the per-crate commands make a partial failure easier to resume.)

- [ ] Each crate shows 0.6.0 on crates.io: `cargo search luma-hal --limit 10` and `cargo search luma --limit 3`.
- [ ] Do **not** publish `luma-bench` or `afcompare` (they are `publish = false` / not workspace members).

## 7. Tag, push and the GitHub release

```sh
git tag -a v0.6.0 -m "luma 0.6.0"
git push origin cpu-offload
git push origin cpu-offload:main            # main moves from v0.5.2 to the release commit (fast-forward)
git push origin v0.6.0
```

- [ ] `git push origin cpu-offload:main` is a fast-forward (GitHub `main` is at `v0.5.2` = `3b9522b0`, an
      ancestor of the release commit). If it is refused, stop and find out what is on `main` that the release
      branch lacks; do not force-push.
- [ ] Create the GitHub release from tag `v0.6.0`: title `luma 0.6.0`, body = `release-notes/v0.6.0.md` (without
      the Draft box), not a pre-release, then **Publish release**.

Publishing the release starts two workflows:

| Workflow | What it does | What to check |
|---|---|---|
| `main.yml` "Publish to crates.io" | Tag == `luma` version check; installs lavapipe; `cargo test --release --locked` with `LUMA_DEVICE=cpu`; `cargo publish --workspace --locked` via trusted publishing | Tag check and tests green. Path A: the `Publish` step fails with "already exists" (expected). Path B: seven "Uploading" lines and success. |
| `guide.yml` "Guide" | Builds the mdBook guide from the tag with mdBook 0.5.4 and commits it to the `gh-pages` branch as `/v0.6.0/`, regenerates `/versions.json` and the root `index.html` (redirect to the newest release) | Green run; https://flipnoteman.github.io/Luma/ redirects to `/v0.6.0/`; the version menu lists `v0.6.0`; `v0.6.0/benchmarks.html`, `explain.html`, `memory.html`, `files.html` load. |

The push to `main` also runs `ci.yml` (envaudit, clippy, nextest, doctests, a 200-case fuzz run, docs; all on
the CPU backend) and `guide.yml` for `/main/`. Both should be green.

## 8. After the release

- [ ] docs.rs built all seven crates (https://docs.rs/luma/0.6.0, `.../luma-hal-io/0.6.0`, ...). A failed docs.rs
      build of a backend crate is not a release blocker but is worth a 0.6.1 fix.
- [ ] A clean project resolves and builds the release from crates.io:
      ```sh
      cargo new /tmp/luma-smoke && cd /tmp/luma-smoke && cargo add luma@0.6.0
      cat > src/main.rs <<'EOF'
      fn main() -> luma::Result<()> {
          let a = luma::Array::from_slice(&[1.0f32, 2.0, 3.0], [3])?;
          println!("{:?}", (&a * 2.0).to_vec()?);
          Ok(())
      }
      EOF
      LUMA_DEVICE=cpu cargo run --release      # prints [2.0, 4.0, 6.0]
      ```
- [ ] Branch for 0.5 fixes: `git branch 0.5.x v0.5.2 && git push origin 0.5.x`.
- [ ] Next cycle: the empty `## [Unreleased]` heading is already on top of `CHANGELOG.md`; new entries go under it.
- [ ] Tell the LumaPy maintainers (it binds luma 0.4.1; the CHANGELOG's Breaking list is its work list).

## Rollback

- **A crate is broken after publishing**: crates.io versions cannot be deleted or replaced. Yank it so new
  projects do not resolve it (`cargo yank --version 0.6.0 <crate>`; `cargo yank --undo` reverses), fix on the
  branch, and release 0.6.1 of the affected crates (bump `[workspace.package] version` and the six
  `[workspace.dependencies]` versions together; all seven move as one).
- **Partial publish** (some crates published, then an error): do not yank what is out. Fix the cause and
  publish the remaining crates in the order of step 6; a published lower crate is fine on its own.
- **Wrong tag**: if the GitHub release is not published yet, `git push origin :refs/tags/v0.6.0` and `git tag -d v0.6.0`,
  then tag again. Once crates are published from it, leave the tag and release 0.6.1 instead.
- **Guide**: re-run `guide.yml` by hand (workflow_dispatch, `ref` = `v0.6.0`, `version` = `v0.6.0`); it replaces
  only `/v0.6.0/` on `gh-pages`.
