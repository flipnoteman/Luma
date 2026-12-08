//! Tests of the transpose and fused-transpose kernels.

use std::fmt::Debug;

use crate::array::Array;
use crate::ops::select;
use crate::context::{Context, ContextOptions};
use crate::gpu_type::{Df32, ScalarType};
use crate::jit::cost::CostModel;

fn ctx() -> Context {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

/// The array `data` of `dims` permuted by `perm`, computed on the host.
fn permuted<T: Copy>(data: &[T], dims: [usize; 4], perm: [usize; 4]) -> Vec<T> {
    let out: [usize; 4] = std::array::from_fn(|k| dims[perm[k]]);
    let src_stride: [usize; 4] = std::array::from_fn(|a| dims[..a].iter().product());
    (0..data.len())
        .map(|mut o| {
            let mut at = 0;
            for k in 0..4 {
                at += (o % out[k]) * src_stride[perm[k]];
                o /= out[k];
            }
            data[at]
        })
        .collect()
}

/// Permutes `data` on the context and compares it with the host; `fast` says whether the
/// tiled kernel must have run.
fn check<T: ScalarType + Copy + Debug + PartialEq>(ctx: &Context, make: impl Fn(usize) -> T, dims: [usize; 4], perm: [usize; 4], fast: bool) {
    let len: usize = dims.iter().product();
    let data: Vec<T> = (0..len).map(make).collect();
    let x = Array::from_slice_on(ctx, &data, dims).unwrap();
    let before = ctx.jit().stats();
    let y = x.permute_axes(perm);
    let got = y.to_vec().unwrap();
    let used = ctx.jit().stats().transposes - before.transposes;
    assert_eq!(got, permuted(&data, dims, perm), "{dims:?} permuted by {perm:?}");
    assert_eq!(used, u64::from(fast), "{dims:?} permuted by {perm:?}: tiled kernel launches");
}

fn check_all<T: ScalarType + Copy + Debug + PartialEq>(make: impl Fn(usize) -> T + Copy) {
    let ctx = ctx();
    // A transpose of a matrix: the tiled kernel, at ragged and thin sizes.
    for dims in [[33, 17, 1, 1], [8192, 3, 1, 1], [3, 8192, 1, 1], [64, 64, 1, 1]] {
        check(&ctx, make, dims, [1, 0, 2, 3], true);
    }
    let dims = [40, 31, 3, 2];
    check(&ctx, make, dims, [1, 0, 2, 3], true);
    check(&ctx, make, dims, [2, 0, 1, 3], true);
    check(&ctx, make, dims, [3, 2, 1, 0], true);
    check(&ctx, make, dims, [3, 0, 2, 1], true);
    // Axis 0 stays in place: the generic kernel.
    check(&ctx, make, dims, [0, 2, 1, 3], false);
}

/// The tiled kernel on small integers: `fast` where the output rows are whole words, the generic
/// kernel (which gives the same elements) where they are not.
fn check_small<T: ScalarType + Copy + Debug + PartialEq>(make: impl Fn(usize) -> T + Copy, per: usize) {
    let ctx = ctx();
    for dims in [[64, 64, 1, 1], [33, 16, 1, 1], [8192, 8, 1, 1], [3, 4096, 1, 1], [100, 36, 1, 1]] {
        check(&ctx, make, dims, [1, 0, 2, 3], dims[1] % per == 0);
    }
    // Rows of 17 or 6 elements end inside a word (of 2 or 4): not tiled.
    check(&ctx, make, [33, 17, 1, 1], [1, 0, 2, 3], false);
    check(&ctx, make, [40, 6, 1, 1], [1, 0, 2, 3], per == 2);
    // Batches: a batch of the output starts on a word only if the transposed plane is a multiple of it.
    let dims = [40, 32, 3, 2];
    check(&ctx, make, dims, [1, 0, 2, 3], true);
    check(&ctx, make, [40, 32, 4, 2], [2, 0, 1, 3], true);
    check(&ctx, make, [40, 32, 4, 4], [3, 2, 1, 0], true);
    check(&ctx, make, [40, 31, 3, 2], [3, 2, 1, 0], per == 2);
    check(&ctx, make, dims, [0, 2, 1, 3], false);
    // Whether the rows of these end on words depends on the type; the elements are the same either way.
    for (dims, perm) in [([40, 32, 3, 2], [2, 0, 1, 3]), ([40, 33, 2, 6], [3, 0, 1, 2]), ([7, 5, 3, 2], [1, 2, 3, 0])] {
        let len: usize = dims.iter().product();
        let data: Vec<T> = (0..len).map(make).collect();
        let got = Array::from_slice_on(&ctx, &data, dims).unwrap().permute_axes(perm).to_vec().unwrap();
        assert_eq!(got, permuted(&data, dims, perm), "{dims:?} permuted by {perm:?}");
    }
}

#[test]
fn tiled_transpose_of_bytes_matches_the_host() {
    check_small(|i| (i as u32).wrapping_mul(2654435761).to_be_bytes()[1], 4);
    check_small(|i| (i as i8).wrapping_mul(-37), 4);
}

#[test]
fn tiled_transpose_of_halves_matches_the_host() {
    check_small(|i| ((i as u32).wrapping_mul(2654435761).to_be_bytes()[0] as u16 * 257).wrapping_add(i as u16), 2);
    check_small(|i| (i as i16).wrapping_mul(-1357), 2);
}

#[test]
fn tiled_transpose_f32_matches_the_host() {
    check_all(|i| i as f32 * 0.25 - 100.0);
}

#[test]
fn tiled_transpose_u32_matches_the_host() {
    check_all(|i| (i as u32).wrapping_mul(2654435761));
}

#[test]
fn tiled_transpose_i32_matches_the_host() {
    check_all(|i| (i as i32).wrapping_mul(-1640531527));
}

#[test]
fn tiled_transpose_df32_matches_the_host() {
    let ctx = ctx();
    let make = |i: usize| Df32 { hi: i as f32 + 0.5, lo: (i as f32).recip() * 1e-8 };
    let same = |ctx: &Context, dims: [usize; 4], perm: [usize; 4], fast: bool| {
        let len: usize = dims.iter().product();
        let data: Vec<Df32> = (0..len).map(make).collect();
        let x = Array::from_slice_on(ctx, &data, dims).unwrap();
        let before = ctx.jit().stats();
        let got = x.permute_axes(perm).to_vec().unwrap();
        let used = ctx.jit().stats().transposes - before.transposes;
        let bits = |v: &[Df32]| v.iter().map(|d| (d.hi.to_bits(), d.lo.to_bits())).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&permuted(&data, dims, perm)), "{dims:?} permuted by {perm:?}");
        assert_eq!(used, u64::from(fast), "{dims:?} permuted by {perm:?}: tiled kernel launches");
    };
    same(&ctx, [33, 17, 1, 1], [1, 0, 2, 3], true);
    same(&ctx, [8192, 3, 1, 1], [1, 0, 2, 3], true);
    same(&ctx, [3, 8192, 1, 1], [1, 0, 2, 3], true);
    same(&ctx, [40, 31, 3, 2], [2, 0, 1, 3], true);
    same(&ctx, [40, 31, 3, 2], [3, 2, 1, 0], true);
    same(&ctx, [40, 31, 3, 2], [0, 2, 1, 3], false);
}

/// The public paths a materialized transpose takes: evaluated as it is, copied by a
/// multiplication by one (which simplifies to a copy), cached, and through `permute_axes`.
#[test]
fn transposes_through_the_public_api_take_the_tiled_kernel() {
    let ctx = ctx();
    let (w, h) = (96usize, 70usize);
    let data: Vec<f32> = (0..w * h).map(|i| i as f32 * 0.5 - 7.0).collect();
    let want = permuted(&data, [w, h, 1, 1], [1, 0, 2, 3]);
    let a = Array::from_slice_on(&ctx, &data, [w, h]).unwrap();
    type Build<'a> = Box<dyn Fn() -> Array<f32> + 'a>;
    let cases: [(&str, Build<'_>); 4] = [
        ("transpose", Box::new(|| a.transpose())),
        ("transpose * 1.0", Box::new(|| a.transpose() * 1.0)),
        ("transpose cached", Box::new(|| a.transpose().cache())),
        ("permute_axes", Box::new(|| a.permute_axes([1, 0, 2, 3]))),
    ];
    for (name, build) in cases {
        let before = ctx.jit().stats();
        let got = build().to_vec().unwrap();
        assert_eq!(got, want, "{name}");
        assert_eq!(ctx.jit().stats().transposes - before.transposes, 1, "{name}: tiled kernel launches");
    }
}

/// The launches of the tiled kernel a fused expression takes on the context: `n` on a GPU, none
/// on the CPU backend, which runs the generic kernel.
fn fused(ctx: &Context, n: u64) -> u64 {
    if ctx.is_cpu() { 0 } else { n }
}

/// The fused expression `build` over matrices of `dims` (the operand to transpose first),
/// on the context and on the host: the results are equal (`f32`, the host computing the same
/// operations), and the tiled kernel ran `fast` times.
fn fused_check(ctx: &Context, name: &str, dims: [usize; 4], fast: u64, build: impl Fn(&Array<f32>, &Array<f32>) -> Array<f32>, want: impl Fn(&[f32], &[f32]) -> Vec<f32>) {
    let len: usize = dims.iter().product();
    let xs: Vec<f32> = (0..len).map(|i| ((i * 7919) % 1021) as f32 * 0.25 - 100.0).collect();
    let ys: Vec<f32> = (0..len).map(|i| ((i * 104729) % 997) as f32 * 0.125 + 1.0).collect();
    let x = Array::from_slice_on(ctx, &xs, dims).unwrap();
    let y = Array::from_slice_on(ctx, &ys, [dims[1], dims[0], dims[2], dims[3]]).unwrap();
    let before = ctx.jit().stats();
    let got = build(&x, &y).to_vec().unwrap();
    let used = ctx.jit().stats().transposes - before.transposes;
    assert_eq!(got, want(&xs, &ys), "{name} {dims:?}");
    assert_eq!(used, fused(ctx, fast), "{name} {dims:?}: tiled kernel launches");
}

/// `x` of `dims` transposed on the host (axes 0 and 1 exchanged).
fn swapped(data: &[f32], dims: [usize; 4]) -> Vec<f32> {
    permuted(data, dims, [1, 0, 2, 3])
}

/// Expressions that read a transposed operand elementwise take the fused tiled kernel: at
/// sizes that are not multiples of the tile, with a batch axis, with scalars, with the
/// transpose of a sum, with a broadcast operand, and with an operand that is also read as it is.
#[test]
fn fused_transposed_expressions_match_the_host() {
    let ctx = ctx();
    for dims in [[301, 257, 1, 1], [257, 301, 1, 1], [512, 160, 1, 1], [71, 67, 15, 1], [60, 41, 7, 5]] {
        let t = |data: &[f32]| swapped(data, dims);
        fused_check(&ctx, "a^T + b", dims, 1, |a, b| &a.permute_axes([1, 0, 2, 3]) + b, |a, b| t(a).iter().zip(b).map(|(x, y)| x + y).collect());
        fused_check(&ctx, "a^T * 0.5 - b", dims, 1, |a, b| a.permute_axes([1, 0, 2, 3]) * 0.5 - b, |a, b| t(a).iter().zip(b).map(|(x, y)| x * 0.5 - y).collect());
        fused_check(&ctx, "(a + 2)^T * b", dims, 1, |a, b| (a + 2.0).permute_axes([1, 0, 2, 3]) * b, |a, b| t(a).iter().zip(b).map(|(x, y)| (x + 2.0) * y).collect());
        fused_check(&ctx, "max(a^T, b) + a^T", dims, 1, |a, b| a.permute_axes([1, 0, 2, 3]).maximum(b) + a.permute_axes([1, 0, 2, 3]), |a, b| t(a).iter().zip(b).map(|(x, y)| x.max(*y) + x).collect());
    }
    // Two transposed operands (of one shape), and one that is transposed and also read as is.
    let dims = [301, 257, 1, 1];
    let xs: Vec<f32> = (0..301 * 257).map(|i| (i % 251) as f32 - 100.0).collect();
    let zs: Vec<f32> = (0..301 * 257).map(|i| (i % 13) as f32 * 0.5).collect();
    let x = Array::from_slice_on(&ctx, &xs, dims).unwrap();
    let z = Array::from_slice_on(&ctx, &zs, dims).unwrap();
    let before = ctx.jit().stats();
    let got = (x.transpose() * z.transpose() + x.transpose()).to_vec().unwrap();
    let (tx, tz) = (swapped(&xs, dims), swapped(&zs, dims));
    assert_eq!(got, tx.iter().zip(&tz).map(|(a, b)| a * b + a).collect::<Vec<_>>());
    assert_eq!(ctx.jit().stats().transposes - before.transposes, fused(&ctx, 1));
    // A mask from a transposed comparison selects between transposed and plain operands.
    let w = Array::from_slice_on(&ctx, &zs, [257, 301]).unwrap();
    let before = ctx.jit().stats();
    let got = select(&x.transpose().gt(0.0), x.transpose(), &w).to_vec().unwrap();
    assert_eq!(got, tx.iter().zip(&zs).map(|(&a, &b)| if a > 0.0 { a } else { b }).collect::<Vec<_>>());
    assert_eq!(ctx.jit().stats().transposes - before.transposes, fused(&ctx, 1));
}

/// A transposed operand next to a broadcast row, a broadcast column and a scalar, and with
/// integers.
#[test]
fn fused_transposed_expressions_with_broadcasts_and_integers() {
    let ctx = ctx();
    let (m, n) = (301usize, 257usize);
    let xs: Vec<f32> = (0..m * n).map(|i| (i % 251) as f32 - 100.0).collect();
    let row: Vec<f32> = (0..m).map(|i| i as f32 * 0.5).collect();
    let col: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
    let x = Array::from_slice_on(&ctx, &xs, [m, n]).unwrap();
    let tx = swapped(&xs, [m, n, 1, 1]);
    // The transpose is `n` by `m` (axis 0 the fastest): a `1 x m` row and an `n x 1` column broadcast over it.
    let row_a = Array::from_slice_on(&ctx, &row, [1, m]).unwrap();
    let col_a = Array::from_slice_on(&ctx, &col, [n, 1]).unwrap();
    let before = ctx.jit().stats();
    let got = (x.transpose() * &row_a + &col_a).to_vec().unwrap();
    let want: Vec<f32> = (0..m * n).map(|o| tx[o] * row[o / n] + col[o % n]).collect();
    assert_eq!(got, want);
    assert_eq!(ctx.jit().stats().transposes - before.transposes, fused(&ctx, 1));

    // The other operand dies with the expression, so the result takes over its buffer.
    let ys: Vec<f32> = (0..m * n).map(|i| (i % 17) as f32).collect();
    let doubled = (Array::from_slice_on(&ctx, &ys, [n, m]).unwrap() * 2.0).cache();
    let before = ctx.jit().stats();
    let got = (x.transpose() + doubled).to_vec().unwrap();
    assert_eq!(got, (0..m * n).map(|o| tx[o] + ys[o] * 2.0).collect::<Vec<_>>());
    assert_eq!(ctx.jit().stats().transposes - before.transposes, fused(&ctx, 1));

    let ints: Vec<i32> = (0..m * n).map(|i| (i as i32).wrapping_mul(-1640531527) >> 8).collect();
    let a = Array::from_slice_on(&ctx, &ints, [m, n]).unwrap();
    let b = Array::from_slice_on(&ctx, &ints.iter().rev().copied().collect::<Vec<_>>(), [n, m]).unwrap();
    let before = ctx.jit().stats();
    let got = (a.transpose() + &b - 3).to_vec().unwrap();
    let ti = permuted(&ints, [m, n, 1, 1], [1, 0, 2, 3]);
    let want: Vec<i32> = ti.iter().zip(ints.iter().rev()).map(|(&x, &y)| x.wrapping_add(y).wrapping_sub(3)).collect();
    assert_eq!(got, want);
    assert_eq!(ctx.jit().stats().transposes - before.transposes, fused(&ctx, 1));
}

/// Where the fused tiling does not apply the generic kernel runs, with the same results: small
/// arrays, a transpose that leaves the fastest axis in place, thin matrices.
#[test]
fn fused_transposed_expressions_that_are_not_tiled_still_match() {
    let ctx = ctx();
    fused_check(&ctx, "small a^T + b", [40, 30, 1, 1], 0, |a, b| &a.transpose() + b, |a, b| swapped(a, [40, 30, 1, 1]).iter().zip(b).map(|(x, y)| x + y).collect());
    fused_check(&ctx, "thin a^T + b", [65536 + 3, 1, 1, 1], 0, |a, b| &a.transpose() + b, |a, b| a.iter().zip(b).map(|(x, y)| x + y).collect());
    // A permutation that leaves axis 0 in place is not tiled.
    let (dims, perm) = ([300usize, 260, 3, 1], [0, 2, 1, 3]);
    let xs: Vec<f32> = (0..300 * 260 * 3).map(|i| (i % 509) as f32 - 250.0).collect();
    let ys: Vec<f32> = (0..300 * 260 * 3).map(|i| (i % 7) as f32).collect();
    let x = Array::from_slice_on(&ctx, &xs, dims).unwrap();
    let y = Array::from_slice_on(&ctx, &ys, [300, 3, 260, 1]).unwrap();
    let before = ctx.jit().stats();
    let got = (x.permute_axes(perm) + &y).to_vec().unwrap();
    assert_eq!(got, permuted(&xs, dims, perm).iter().zip(&ys).map(|(a, b)| a + b).collect::<Vec<_>>());
    assert_eq!(ctx.jit().stats().transposes - before.transposes, 0);
    // Two permutations that move axis 0 differently: the generic kernel.
    let (dims, dz) = ([40usize, 33, 60, 1], [60usize, 33, 40, 1]);
    let xs: Vec<f32> = (0..40 * 33 * 60).map(|i| (i % 509) as f32 - 250.0).collect();
    let zs: Vec<f32> = (0..40 * 33 * 60).map(|i| (i % 11) as f32).collect();
    let x = Array::from_slice_on(&ctx, &xs, dims).unwrap();
    let z = Array::from_slice_on(&ctx, &zs, dz).unwrap();
    let before = ctx.jit().stats();
    let got = (x.permute_axes([1, 0, 2, 3]) + z.permute_axes([1, 2, 0, 3])).to_vec().unwrap();
    let want: Vec<f32> = permuted(&xs, dims, [1, 0, 2, 3]).iter().zip(permuted(&zs, dz, [1, 2, 0, 3])).map(|(a, b)| a + b).collect();
    assert_eq!(got, want);
    assert_eq!(ctx.jit().stats().transposes - before.transposes, 0);
}

#[test]
fn the_transpose_kernel_is_valid_wgsl() {
    for ty in ["u32", "vec2<f32>"] {
        let wgsl = super::source(ty);
        luma_core::kir::parse_wgsl(&wgsl, "main", None, luma_core::Features::empty(), [256; 3], 256, 64, true)
            .unwrap_or_else(|error| panic!("{ty}: {error}\n{wgsl}"));
    }
}
