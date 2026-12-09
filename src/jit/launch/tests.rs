use super::*;
use crate::array::Array;
use crate::context::{Context, ContextOptions};

/// Plans the store of `expr` (one segment, plain kernel) and launches `slab` of it with the kernel of the whole array.
fn launch_partial(expr: &Array<f32>, slab: SlabRange) -> (bool, Result<(), LumaError>) {
    let node = Arc::clone(expr.lazy_node().expect("a lazy array"));
    let args = lock(&node.args).take().expect("unevaluated");
    let (fused, args) = flatten_bounded(&node, args, Tail::Store).ok().expect("flattens");
    drop(args);
    let ctx = node.context();
    let Fused { mut key, inputs, mut scalars, .. } = fused;
    let shifted = plan_shifts(ctx, &mut key, &inputs, &scalars, node.len()).unwrap();
    assert!(shifted.is_none(), "one segment: the plain kernel");
    let relative = reads_relative(&key);
    let core = ctx.jit().kernel(ctx, &mut key, &mut scalars).unwrap();
    let out = Storage::new(ctx, node.len(), ElemTy::F32.layout());
    let result = launch_store_slab(ctx, &core, &key, &[&out], &inputs, &scalars, None, slab);
    (relative, result)
}

fn context() -> Context {
    Context::with_options(ContextOptions::from_env().calibrate(false)).expect("a device is available")
}

/// A plain kernel with a shift or view over a piece of its array reads at the index within the piece: refused, never run.
#[test]
#[cfg(not(debug_assertions))]
fn a_relative_read_on_the_plain_kernel_refuses_a_partial_slab() {
    let ctx = context();
    let x = Array::from_slice_on(&ctx, &(0..64).map(|i| i as f32).collect::<Vec<_>>(), 64).unwrap();
    let (relative, result) = launch_partial(&(x.shift(1) + 1.0), SlabRange { a: 16, n: 16 });
    assert!(relative);
    assert!(matches!(result, Err(LumaError::Gpu(message)) if message.contains("planned for one piece")));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "plain kernel with shifts or views")]
fn a_relative_read_on_the_plain_kernel_asserts_on_a_partial_slab() {
    let ctx = context();
    let x = Array::from_slice_on(&ctx, &(0..64).map(|i| i as f32).collect::<Vec<_>>(), 64).unwrap();
    let _ = launch_partial(&(x.shift(1) + 1.0), SlabRange { a: 16, n: 16 });
}

/// A take reads at an index that does not depend on the piece, and a pointwise program has no relative read: both run on a partial slab.
#[test]
fn takes_and_pointwise_programs_run_on_a_partial_slab() {
    let ctx = context();
    let x = Array::from_slice_on(&ctx, &(0..64).map(|i| i as f32).collect::<Vec<_>>(), 64).unwrap();
    let idx = Array::from_slice_on(&ctx, &(0..64u32).map(|i| 63 - i).collect::<Vec<_>>(), 64).unwrap();
    let (relative, result) = launch_partial(&(x.take(&idx) + 1.0), SlabRange { a: 16, n: 16 });
    assert!(!relative);
    result.unwrap();
    let (relative, result) = launch_partial(&(&x * 2.0 + 1.0), SlabRange { a: 16, n: 16 });
    assert!(!relative);
    result.unwrap();
}
