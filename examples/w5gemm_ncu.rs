//! One matrix product, run twice, for `tools/gemmncu.py` (Nsight Compute): `w5gemm_ncu M N K UNIT [lt] [rt]`, `UNIT` `f32` or `tf32`.
//! The context is `safe` (the static plan, no exploration); the plan the decision log names is printed. `w5gemm_ncu M N K UNIT loop SECONDS`
//! (`tools/gemmclock.py`) runs the product back to back for that long and prints `MS` (the median of the second half).

use luma::*;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (m, n, k): (usize, usize, usize) = (args[0].parse().unwrap(), args[1].parse().unwrap(), args[2].parse().unwrap());
    let exact = match args[3].as_str() {
        "f32" => true,
        "tf32" => false,
        other => panic!("unit {other}"),
    };
    let (lt, rt) = (args.iter().any(|a| a == "lt"), args.iter().any(|a| a == "rt"));
    let mut options = ContextOptions::from_env().backend(BackendKind::Cuda);
    options.safe = true;
    let ctx = Context::with_options(options)?;
    let (ashape, bshape) = (if lt { [m, k] } else { [k, m] }, if rt { [k, n] } else { [n, k] });
    let a = Array::from_slice_on(&ctx, &values(m * k, 1), ashape)?;
    let b = Array::from_slice_on(&ctx, &values(k * n, 2), bshape)?;
    a.eval()?;
    b.eval()?;
    if let Some(at) = args.iter().position(|a| a == "loop") {
        let seconds: f64 = args[at + 1].parse().unwrap();
        let (x, y) = (a.clone(), b.clone());
        let start = std::time::Instant::now();
        let mut times = Vec::new();
        while start.elapsed().as_secs_f64() < seconds {
            let t = std::time::Instant::now();
            let c = if exact { x.matmul_f32(&y) } else { x.matmul(&y) };
            c.eval()?;
            ctx.sync()?;
            times.push(t.elapsed().as_secs_f64());
        }
        let mut half = times[times.len() / 2..].to_vec();
        half.sort_by(|p, q| p.partial_cmp(q).unwrap());
        println!("MS {:.3}", half[half.len() / 2] * 1e3);
        return Ok(());
    }
    for call in 0..2 {
        ctx.take_decisions();
        let (x, y) = (if lt { a.transpose() } else { a.clone() }, if rt { b.transpose() } else { b.clone() });
        let c = if exact { x.matmul_f32(&y) } else { x.matmul(&y) };
        c.eval()?;
        ctx.sync()?;
        if call == 0 {
            let plan: Vec<String> = ctx.take_decisions().iter().filter(|d| matches!(d.site, DecisionSite::MatmulPlan)).map(|d| d.chosen.to_string()).collect();
            println!("PLAN {}x{}x{} {} {}", m, k, n, args[3], plan.join(" | "));
        }
    }
    Ok(())
}
