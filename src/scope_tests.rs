//! The revision of this crate's kernel generators covers every source that holds kernel code (see `build/scope.rs`).

#[path = "../build/scope.rs"]
mod scope;
#[path = "../build/srcrev.rs"]
mod srcrev;

#[test]
fn no_source_outside_the_revision_holds_kernel_code() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let found = srcrev::uncovered(root, &|path| scope::in_scope(path) || scope::is_test_source(path), scope::MARKERS);
    assert!(found.is_empty(), "these sources generate kernels and the revision leaves them out (`build/scope.rs`): {found:?}");
}
