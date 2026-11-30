//! The rows measured selection (W4-U7) is judged on: strategies that are close, or where a static choice may misfire. Products
//! (contraction, `matmul_f32` and the TF32 default), sort, scan. `luma-bench --tune` runs them inside `Context::tune`, and a later run
//! with `LUMA_TUNE=use` reads what that learned; the gate is that no row is slower than with `LUMA_TUNE=off`.

use super::common::*;
use crate::harness::*;

fn product(h: &mut Harness, name: &str, m: usize, k: usize, n: usize, strict: bool) {
    let ctx = h.ctx.clone();
    let a = A::from_slice_on(&ctx, &values(m * k, 3, -1.0, 1.0), [m, k]).unwrap();
    let b = A::from_slice_on(&ctx, &values(k * n, 4, -1.0, 1.0), [k, n]).unwrap();
    let mode = if strict { "f32" } else { "tf32" };
    h.case(&format!("explore/{name}"), &format!("{m}x{k}x{n} {mode}"), Work::Flops(2.0 * m as f64 * k as f64 * n as f64), &mut || {
        let c = if strict { a.matmul_f32(&b) } else { a.matmul(&b) };
        c.eval().unwrap();
        ctx.sync().unwrap();
    });
}

pub fn run(h: &mut Harness) {
    h.guarded("explore", |h| {
        let big = !h.ctx.is_cpu() && !h.quick;
        for strict in [false, true] {
            product(h, "matmul_square", size(h, 128, 256, 1001), size(h, 128, 256, 1001), size(h, 128, 256, 1001), strict);
            product(h, "matmul_ragged", size(h, 129, 193, 1801), size(h, 129, 193, 1801), size(h, 129, 193, 1801), strict);
            product(h, "matmul_skinny", size(h, 512, 512, 4096), 32, size(h, 512, 512, 4096), strict);
            if big {
                product(h, "matmul_large", 4097, 4097, 4097, strict);
            }
        }
        let ctx = h.ctx.clone();
        let n = size(h, 1 << 14, 1 << 16, 1 << 20);
        let keys = A::from_slice_on(&ctx, &values(n, 9, 0.0, 1000.0), n).unwrap();
        h.case("explore/sort", &format!("n={n}"), per_sec(n, "elem/s"), &mut || {
            keys.sort().eval().unwrap();
            ctx.sync().unwrap();
        });
        h.case("explore/argsort", &format!("n={n}"), per_sec(n, "elem/s"), &mut || {
            keys.argsort().eval().unwrap();
            ctx.sync().unwrap();
        });
        h.case("explore/cumsum", &format!("n={n}"), per_sec(n, "elem/s"), &mut || {
            keys.cumsum(0).eval().unwrap();
            ctx.sync().unwrap();
        });
    });
}
