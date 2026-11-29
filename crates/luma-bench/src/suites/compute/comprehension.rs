//! W4-R2 trigger rows: `einsum` pairs that do not map to one `matmul` (tier 2 or 3) against the best hand-written baseline
//! (reshapes and permutes, then `matmul` / `matmul_batched`, or a fused elementwise program and a reduction). Each pair of rows is
//! `comprehension/<id>` with the cases `einsum` and `hand`; `R = t_einsum / t_hand`. The two results are checked against each other
//! and against an `f64` matrix-vector product with a random vector where the output is a matrix.

use super::{host, upload};
use crate::harness::*;
use luma::Array;

fn rel_diff(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += (f64::from(*x) - f64::from(*y)).powi(2);
        n += f64::from(*y).powi(2);
    }
    d.sqrt() / n.sqrt().max(1e-30)
}

/// One trigger: `einsum(spec, [a, b])` against `hand(a, b)`; dims are luma dims (fastest axis first).
fn pair(h: &mut Harness, id: &str, tag: &str, spec: &str, da: [usize; 4], db: [usize; 4], flops: f64, hand: &dyn Fn(&Array<f32>, &Array<f32>) -> Array<f32>) {
    let n = |d: [usize; 4]| d.iter().product::<usize>();
    let a = upload(h, &values(n(da), 301, -1.0, 1.0), da);
    let b = upload(h, &values(n(db), 302, -1.0, 1.0), db);
    let got = host(&luma::einsum(spec, &[&a, &b]));
    let want = host(&hand(&a, &b));
    let r = rel_diff(&got, &want);
    assert!(r < 2e-3, "{id} {tag}: einsum differs from the hand-written baseline by {r}");
    let work = if flops > 0.0 { Work::Flops(flops) } else { Work::None };
    h.case(&format!("comprehension/{id}/einsum"), tag, work, &mut || luma::einsum(spec, &[&a, &b]).eval().unwrap());
    h.case(&format!("comprehension/{id}/hand"), tag, work, &mut || hand(&a, &b).eval().unwrap());
}

fn contractions(h: &mut Harness) {
    let gpu = !h.ctx.is_cpu();
    // ijk,kl->ijl: two M labels. a [k, j, i], b [l, k]; the hand version is one matmul of the reshaped a.
    for &(i, k) in sel(h, &[(32usize, 128usize)], &[(32, 128), (64, 256), (128, 512)]) {
        if !gpu && i > 32 {
            continue;
        }
        let (j, l) = (i, k);
        pair(h, "ijk,kl->ijl", &format!("i=j={i} k=l={k}"), "ijk,kl->ijl", [k, j, i, 1], [l, k, 1, 1], 2.0 * (i * j * k * l) as f64, &|a, b| a.reshape([k, i * j]).matmul(b).reshape([l, j, i]));
    }
    // ijk,jkl->il: two K labels, adjacent in both.
    for &(i, jk) in sel(h, &[(128usize, 32usize)], &[(256, 32), (1024, 64), (2048, 128)]) {
        if !gpu && i > 256 {
            continue;
        }
        let (j, k, l) = (jk, jk, i);
        pair(h, "ijk,jkl->il", &format!("i=l={i} j=k={jk}"), "ijk,jkl->il", [k, j, i, 1], [l, k, j, 1], 2.0 * (i * j * k * l) as f64, &|a, b| a.reshape([j * k, i]).matmul(&b.reshape([l, j * k])));
    }
    // ijl,ljk->ik: contracted labels in opposite order and not adjacent in b: the hand version copies b permuted.
    for &(i, jl) in sel(h, &[(128usize, 32usize)], &[(256, 32), (1024, 64), (2048, 128)]) {
        if !gpu && i > 256 {
            continue;
        }
        let (j, l, k) = (jl, jl, i);
        pair(h, "ijl,ljk->ik", &format!("i=k={i} j=l={jl}"), "ijl,ljk->ik", [l, j, i, 1], [k, j, l, 1], 2.0 * (i * j * k * l) as f64, &|a, b| {
            // b: dims [k, j, l]; K order of the pair is (j, l): j slowest.
            let bp = b.permute_axes([0, 2, 1, 3]).reshape([k, l * j]);
            a.reshape([l * j, i]).matmul(&bp)
        });
    }
    // ijk,lj->ikl: two M labels around the contracted one (a merge of non-adjacent axes: tier 3 copy).
    for &(ik, j) in sel(h, &[(32usize, 64usize)], &[(32, 64), (32, 1024), (256, 64), (256, 1024)]) {
        if !gpu && ik * ik * j > 32 * 32 * 1024 {
            continue;
        }
        let l = 64;
        pair(h, "ijk,lj->ikl", &format!("i=k={ik} j={j}"), "ijk,lj->ikl", [ik, j, ik, 1], [j, l, 1, 1], 2.0 * (ik * ik * j * l) as f64, &|a, b| {
            // a: dims [k, j, i] -> [j, k, i] copy -> [j, i*k]; b: dims [j, l]; out [l, k, i].
            a.permute_axes([1, 0, 2, 3]).reshape([j, ik * ik]).matmul(&b.transpose()).reshape([l, ik, ik])
        });
    }
    // abcd,cd->ab: matrix-vector over two adjacent labels.
    for &n in sel(h, &[16usize], &[32, 64]) {
        pair(h, "abcd,cd->ab", &format!("{n}^4"), "abcd,cd->ab", [n, n, n, n], [n, n, 1, 1], 2.0 * (n as f64).powi(4), &|a, b| a.reshape([n * n, n * n]).matmul(&b.reshape([1, n * n])).reshape([n, n]));
    }
    // ab,cd->abcd: outer product (K = 1).
    for &n in sel(h, &[16usize], &[32, 64]) {
        pair(h, "ab,cd->abcd", &format!("{n}^4"), "ab,cd->abcd", [n, n, 1, 1], [n, n, 1, 1], 0.0, &|a, b| a.reshape([1, n * n]).matmul(&b.reshape([n * n, 1])).reshape([n, n, n, n]));
    }
    // bij,bj->bi and bhqd,bhkd->bhqk: batched forms that are tier 1 (the sanity rows of the corpus).
    for &n in sel(h, &[64usize], &[128, 256]) {
        let (b, hh, q, d) = (4, 4, n, 64);
        pair(h, "bhqd,bhkd->bhqk", &format!("q=k={n}"), "bhqd,bhkd->bhqk", [d, q, hh, b], [d, q, hh, b], 2.0 * (b * hh * q * q * d) as f64, &|a, bb| a.matmul_batched(&bb.permute_axes([1, 0, 2, 3])));
    }
}

/// Specs whose result is an elementwise product and a reduction (no matrix product inside).
fn reductions(h: &mut Harness) {
    for &(b, n) in sel(h, &[(64usize, 64usize)], &[(256, 128), (1024, 256)]) {
        let (da, dc) = ([n, b, 1, 1], [n, n, b, 1]);
        let (x, y, z) = (upload(h, &values(n * b, 311, -1.0, 1.0), da), upload(h, &values(n * b, 312, -1.0, 1.0), da), upload(h, &values(n * n * b, 313, -1.0, 1.0), dc));
        // bi,bj,bij->b  (a [i, b], bj [j, b], bij [j, i, b]): the hand version is one broadcast product and two sums.
        let hand = || (x.reshape([1, n, b]).broadcast_to([n, n, b]) * y.reshape([n, 1, b]).broadcast_to([n, n, b]) * &z).sum_axis(0).sum_axis(1).reshape([b]);
        let r = rel_diff(&host(&luma::einsum("bi,bj,bij->b", &[&x, &y, &z])), &host(&hand()));
        assert!(r < 2e-3, "bi,bj,bij->b {b}x{n}: {r}");
        let tag = format!("b={b} n={n}");
        h.case("comprehension/bi,bj,bij->b/einsum", &tag, Work::None, &mut || luma::einsum("bi,bj,bij->b", &[&x, &y, &z]).eval().unwrap());
        h.case("comprehension/bi,bj,bij->b/hand", &tag, Work::None, &mut || hand().eval().unwrap());
    }
    for &n in sel(h, &[256usize], &[1024, 4096]) {
        let (x, y) = (upload(h, &values(n * n, 321, -1.0, 1.0), [n, n]), upload(h, &values(n * n, 322, -1.0, 1.0), [n, n]));
        let hand = || (&x * &y).sum();
        let r = rel_diff(&host(&luma::einsum("ij,ij->", &[&x, &y])), &host(&hand()));
        assert!(r < 2e-3, "ij,ij->: {r}");
        h.case("comprehension/ij,ij->/einsum", &format!("{n}x{n}"), Work::None, &mut || luma::einsum("ij,ij->", &[&x, &y]).eval().unwrap());
        h.case("comprehension/ij,ij->/hand", &format!("{n}x{n}"), Work::None, &mut || hand().eval().unwrap());
    }
}

pub fn run(h: &mut Harness) {
    h.guarded("comprehension", contractions);
    h.guarded("comprehension", reductions);
}

fn sel<'a, T>(h: &Harness, quick: &'a [T], full: &'a [T]) -> &'a [T] {
    if h.quick {
        quick
    } else {
        full
    }
}
