//! A consumer of a lazy product is absorbed only where it wins (W3-U4 follow-up): when the product's strategy applies it at its stores.
//! Where it does not (the exact `f32` kernels), absorbing would add a separate pass and cost the consumer its fusion into the next
//! kernel (the operand prologue of the next product, the input of a reduction), so it stays an elementwise node. The probe of an
//! unseen call site is lazy, so each case below runs at a fresh site.

use luma::{Array, Context, ContextOptions, Numerics};

fn launches(ctx: &Context, run: impl FnOnce() -> Array<f32>) -> Option<(u32, Vec<f32>)> {
    if !ctx.profiling_supported() {
        return None;
    }
    let (out, profile) = ctx.profile(|| {
        let out = run();
        let values = out.to_vec().unwrap();
        ctx.sync().unwrap();
        values
    })
    .unwrap();
    Some((profile.launches(), out))
}

fn ints(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 7 + seed * 3 + i / 3) % 9) as f32 - 4.0).collect()
}

/// `relu(x W1) W2`, with and without the product forced before its consumer: the launches and the bits are those of the forced one.
#[test]
fn a_consumer_of_an_f32_product_keeps_its_fusion_into_the_next_kernel() {
    let ctx = Context::with_options(ContextOptions::default().numerics(Numerics::strict())).unwrap();
    let (m, k, n) = (256usize, 256usize, 256usize);
    let x = Array::from_slice_on(&ctx, &ints(k * m, 1), [k, m]).unwrap();
    let w1 = Array::from_slice_on(&ctx, &ints(n * k, 2), [n, k]).unwrap();
    let w2 = Array::from_slice_on(&ctx, &ints(n * n, 3), [n, n]).unwrap();
    for array in [&x, &w1, &w2] {
        array.eval().unwrap();
    }
    ctx.sync().unwrap();
    let plain = launches(&ctx, || x.matmul(&w1).maximum(0.0).matmul(&w2));
    let forced = launches(&ctx, || {
        let z = x.matmul(&w1);
        z.eval().unwrap();
        z.maximum(0.0).matmul(&w2)
    });
    if let (Some(plain), Some(forced)) = (plain, forced) {
        assert_eq!(plain.0, forced.0, "the consumer was absorbed into a product that does not apply it");
        assert_eq!(plain.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), forced.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}
