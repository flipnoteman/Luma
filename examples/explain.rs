//! `explain()`: how luma laid a computation out on the device. An MLP step and a `sum(a·b)` on one context: the second shows a
//! suggestion (the numerics policy forbids the rewrite that skips the product), the first the kernels, the strategy chosen for each
//! product and what each cost.
//!
//! `cargo run --release --example explain`

use luma::*;

fn main() -> Result<()> {
    let ctx = Context::new()?;
    let (batch, inputs, hidden, classes) = (256, 784, 512, 10);
    let weights = |rows, cols, seed: f32| -> Result<Array<f32>> {
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i as f32 * 0.618 + seed).sin()) * 0.05).collect();
        Array::from_slice_on(&ctx, &data, [cols, rows])
    };
    let x = weights(batch, inputs, 1.0)?;
    let (w1, w2) = (weights(inputs, hidden, 2.0)?, weights(hidden, classes, 3.0)?);
    let bias = Array::<f32>::full_on(&ctx, hidden, 0.1)?;
    for a in [&x, &w1, &w2, &bias] {
        a.eval()?;
    }

    // A forward step: the report covers everything the closure left pending.
    let (logits, report) = ctx.explain(|| {
        let hidden = (x.matmul(&w1) + &bias).clamp(0.0, f32::MAX);
        hidden.matmul(&w2)
    })?;
    println!("-- MLP step --\n{report}");
    println!("first logits: {:?}", &logits.to_vec()?[..4]);

    // `sum(a·b)` computes an n x n product that the sum throws away.
    let n = 1024;
    let (a, b) = (weights(n, n, 4.0)?, weights(n, n, 5.0)?);
    a.eval()?;
    b.eval()?;
    let (_, report) = ctx.explain(|| a.matmul(&b).sum().eval())?;
    println!("-- sum(a·b) --\n{report:#}");
    Ok(())
}
