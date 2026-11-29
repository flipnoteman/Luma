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

/// A product with an absorbed scale that a reduction fuses and that is also read directly runs once (W4): the launches and the bits
/// are those of the product forced first, never more (a second product for the chain would add a launch of the whole GEMM).
#[test]
fn a_product_read_by_a_fusing_consumer_and_directly_is_computed_once() {
    let ctx = Context::with_options(ContextOptions::default().numerics(Numerics::strict())).unwrap();
    let (m, k, n) = (256usize, 256usize, 256usize);
    let x = Array::from_slice_on(&ctx, &ints(k * m, 4), [k, m]).unwrap();
    let w = Array::from_slice_on(&ctx, &ints(n * k, 5), [n, k]).unwrap();
    for array in [&x, &w] {
        array.eval().unwrap();
    }
    ctx.sync().unwrap();
    let both = |first: bool| -> Option<(u32, Vec<u32>)> {
        if !ctx.profiling_supported() {
            return None;
        }
        let (bits, profile) = ctx
            .profile(|| {
                let z = &x.matmul(&w) * 0.5;
                let (direct, sums) = if first { (z.to_vec().unwrap(), z.sum_axis(0).to_vec().unwrap()) } else { (Vec::new(), z.sum_axis(0).to_vec().unwrap()) };
                let direct = if first { direct } else { z.to_vec().unwrap() };
                ctx.sync().unwrap();
                direct.iter().chain(&sums).map(|v| v.to_bits()).collect::<Vec<u32>>()
            })
            .unwrap();
        Some((profile.launches(), bits))
    };
    let reference = || -> Option<(u32, Vec<u32>)> {
        if !ctx.profiling_supported() {
            return None;
        }
        let (bits, profile) = ctx
            .profile(|| {
                let p = x.matmul(&w);
                p.eval().unwrap();
                let z = &p * 0.5;
                let direct = z.to_vec().unwrap();
                let sums = z.sum_axis(0).to_vec().unwrap();
                ctx.sync().unwrap();
                direct.iter().chain(&sums).map(|v| v.to_bits()).collect::<Vec<u32>>()
            })
            .unwrap();
        Some((profile.launches(), bits))
    };
    if let (Some(reference), Some(direct_first), Some(consumer_first)) = (reference(), both(true), both(false)) {
        assert_eq!(direct_first.1, reference.1);
        assert_eq!(consumer_first.1, reference.1);
        assert!(direct_first.0 <= reference.0, "forced directly first: {} launches against {}", direct_first.0, reference.0);
        assert!(consumer_first.0 <= reference.0, "read by a reduction first: {} launches against {}", consumer_first.0, reference.0);
    }
}
