//! The 64x64 tile of the shader kernels (a product with few 128x128 tiles for the device) sums every output with the same `fma` chain
//! over ascending `K` as the 128x128 tile, so a product's rows are the same bits whichever tile ran it. The small product is repeated
//! with pauses: the first calls run the 128x128 kernel while the 64x64 one compiles, the later ones the 64x64 kernel.

use crate::common;

use common::values;
use luma::{Array, BackendKind, Context, ContextOptions, Numerics};
use std::time::Duration;

fn exact() -> Context {
    Context::with_options(ContextOptions::from_env().numerics(Numerics::strict())).unwrap()
}

/// Rows of the left operand that make the big product too big for the 64x64 tile on any device (a 256-tile grid).
const EXTRA_ROWS: usize = 128 * 64;

fn check(ctx: &Context, (m, n, k): (usize, usize, usize), transposed: [bool; 2], seed: u64) {
    let a = values(k * (m + EXTRA_ROWS), seed, -1.0, 1.0);
    let b = values(n * k, seed + 1, -1.0, 1.0);
    let lhs = |rows: usize| {
        let data = &a[..k * rows];
        if transposed[0] {
            let mut t = vec![0.0f32; k * rows];
            for r in 0..rows {
                for c in 0..k {
                    t[r + rows * c] = data[c + k * r];
                }
            }
            Array::from_slice_on(ctx, &t, [rows, k]).unwrap().transpose()
        } else {
            Array::from_slice_on(ctx, data, [k, rows]).unwrap()
        }
    };
    let rhs = if transposed[1] {
        let mut t = vec![0.0f32; n * k];
        for r in 0..k {
            for c in 0..n {
                t[r + k * c] = b[c + n * r];
            }
        }
        Array::from_slice_on(ctx, &t, [k, n]).unwrap().transpose()
    } else {
        Array::from_slice_on(ctx, &b, [n, k]).unwrap()
    };
    let big = lhs(m + EXTRA_ROWS).matmul(&rhs).to_vec().unwrap();
    for round in 0..5 {
        let small = lhs(m).matmul(&rhs).to_vec().unwrap();
        let want = &big[..n * m];
        let same = small.iter().zip(want).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same, "{m}x{n}x{k} {transposed:?} round {round}: the small product differs from the rows of the big one");
        std::thread::sleep(Duration::from_millis(400));
    }
}

#[test]
fn the_small_tile_is_bit_identical_to_the_big_one() {
    let ctx = exact();
    // The 64x64 tile is the wgpu shader kernels'. CUDA runs its exact `f32` GEMM kernels, whose tile and K slicing follow the shape (the
    // 128x1024x512 product is `Gemm 64x128` split over K, its slices summed apart, and the big one is not split): products of one
    // bit class only where they slice K alike, as the guide says of measured selection. `Numerics::strict` is exact `f32` arithmetic
    // (no TF32, no rewrite), not one summation order for every shape, so the bits are compared on wgpu only.
    if ctx.backend() != BackendKind::Wgpu {
        return;
    }
    for (i, shape) in [(128, 512, 256), (128, 1024, 512), (256, 256, 128), (130, 514, 250), (257, 300, 33)].into_iter().enumerate() {
        for transposed in [[false; 2], [true, false], [false, true]] {
            check(&ctx, shape, transposed, 11 * (i as u64 + 1));
        }
    }
}
