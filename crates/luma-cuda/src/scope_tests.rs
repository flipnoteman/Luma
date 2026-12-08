//! The revisions of this crate's kernel emitters cover every source that emits kernels (see `build/scope.rs`).

#[path = "../build/scope.rs"]
mod scope;
#[path = "../build/srcrev.rs"]
mod srcrev;

#[test]
fn no_source_outside_the_revisions_emits_kernels() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let found = srcrev::uncovered(root, &scope::in_scope, scope::MARKERS);
    assert!(found.is_empty(), "these sources emit kernels and no revision covers them (`build/scope.rs`): {found:?}");
}
