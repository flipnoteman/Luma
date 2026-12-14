//! The revision of this crate's kernel generators covers every source that holds kernel code (see `build/scope.rs`).

#[path = "../build/scope.rs"]
mod scope;

#[test]
fn no_source_outside_the_revision_holds_kernel_code() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let found = crate::srcrev::uncovered(root, &scope::in_scope, scope::MARKERS);
    assert!(found.is_empty(), "these sources generate kernels and the revision leaves them out (`build/scope.rs`): {found:?}");
}

/// `luma`, `luma-cuda` and `luma-metal` carry a copy of `srcrev.rs` for their build scripts.
#[test]
fn the_copies_of_srcrev_are_the_same_file() {
    let this = include_str!("srcrev.rs");
    assert_eq!(this, include_str!("../../../build/srcrev.rs"), "build/srcrev.rs of `luma` differs: copy crates/luma-core/src/srcrev.rs over it");
    assert_eq!(this, include_str!("../../luma-cuda/build/srcrev.rs"), "build/srcrev.rs of `luma-cuda` differs: copy crates/luma-core/src/srcrev.rs over it");
    assert_eq!(this, include_str!("../../luma-metal/build/srcrev.rs"), "build/srcrev.rs of `luma-metal` differs: copy crates/luma-core/src/srcrev.rs over it");
}
