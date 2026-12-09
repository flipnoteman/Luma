//! Rows of the wave-5 K9 / K11 replay (`tools/w5k9.py`): host or device placement of a store over host-resident data, eviction by recompute
//! or by readback, and the submit hold of loops of small launches, timed with each alternative of the decision (`LUMA_FORCE` classes
//! `place`, `lineage`, `submit-hold`) in contexts of one process, rotated round by round.
//!
//! Needs `--features layout-force` (the classes of `LUMA_FORCE` are compiled in only with it).
//!
//! `w5k9_rows --params` prints the device's parameters. `w5k9_rows --op OP --alts "NAME=force;..." [--rounds R] [--backend cuda|wgpu]` times `OP`
//! with each alternative; `OP` is `name:arg:..`:
//! - `place:LOG2N:FAM`: a call makes `x` of 2^LOG2N f32 values from a host slice and two fillers of the same size under a device budget of two and a
//!   half of them, which push `x` to host memory (a spilled operand: only those are placed), runs FAM on it and waits. FAM is `create` (nothing
//!   else: the cost both alternatives share), `map` (`|x - c|`, left on the device or the host), `map_rb` (read back), `chain16`, `chain16_rb`;
//! - `lineage:LOG2N:DEPTH`: twelve intermediates of two resident inputs, each `DEPTH` sines deep, held under a budget of two thirds of them; a call
//!   sums every one (the pager evicts and brings back);
//! - `loop:KIND:N:ITERS`: ITERS steps of a host loop that evaluates every step and waits once: `chain` (`x = x * a + b` over N values), `heat`
//!   (an explicit heat step on an N x N grid), `mandel` (the escape-time step of an N x N plane), `until` (`iterate_until_all` over N values).
//!
//! Every alternative prints one `RESULT` line: the decisions noted, the median wall time of a call (microseconds), its spread and, for lineage rows,
//! the evictions by readback and by recompute of one call.

use luma::*;
use std::time::Instant;

// global: the context options take the force text as a `&'static str`; an example is a process that opens its contexts once.
static ALTS: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) + 0.5
        })
        .collect()
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

enum Data {
    Place { host: Vec<f32>, fam: String },
    Lineage { a: Array<f32>, b: Array<f32>, held: Vec<Array<f32>> },
    Chain { x: Array<f32>, iters: usize },
    Heat { u: Array<f32>, iters: usize },
    Mandel { c: Array<f32>, iters: usize },
    Until { x: Array<f32>, iters: usize },
}

fn heat_step(u: &Array<f32>, n: usize) -> Array<f32> {
    let p = u.pad([(1, 1); 2], PadMode::Edge);
    let at = |axis: usize, o: usize| {
        let mut v = p.clone();
        for b in 0..2 {
            v = if b == axis { v.slice(b, o..o + n) } else { v.slice(b, 1..1 + n) };
        }
        v
    };
    let sum = at(0, 0) + at(0, 2) + at(1, 0) + at(1, 2);
    u + 0.2f32 * (sum - 4.0f32 * u)
}

/// Sixteen operations of the exact set (subtractions and absolute values: no multiplication feeds an addition), which the host may run under the default numerics.
fn chain16(x: &Array<f32>) -> Array<f32> {
    let mut y = x.clone();
    for i in 0..8 {
        y = (&y - (0.5 + i as f32 * 0.01)).abs();
    }
    y
}

/// Sixteen sines: a program of weight 8 an operation, which the host runs only where the numerics allow results that differ in the last bits.
fn sin16(x: &Array<f32>) -> Array<f32> {
    let mut y = x.clone();
    for _ in 0..16 {
        y = y.sin();
    }
    y
}

fn setup(ctx: &Context, op: &str) -> Result<Data> {
    let f: Vec<&str> = op.split(':').collect();
    let n = |i: usize| -> usize { f[i].parse().unwrap() };
    Ok(match f[0] {
        "place" => Data::Place { host: values(1 << n(1), 21), fam: f[2].to_string() },
        "lineage" => {
            let (len, depth, steps) = (1usize << n(1), n(2), 12usize);
            let a = Array::from_slice_on(ctx, &values(len, 400), len)?;
            let b = Array::from_slice_on(ctx, &values(len, 401), len)?;
            let held = (0..steps)
                .map(|k| {
                    let mut t = &a * (k as f32 + 1.0) + &b;
                    for _ in 0..depth {
                        t = (&t * 0.5f32 + &b).sin();
                    }
                    t.eval().unwrap();
                    // One kernel each: evaluations pending together fuse into one multi-output kernel, which has no lineage.
                    ctx.flush().unwrap();
                    t
                })
                .collect();
            ctx.flush()?;
            Data::Lineage { a, b, held }
        }
        "loop" => {
            let (kind, len, iters) = (f[1], n(2), n(3));
            match kind {
                "chain" => Data::Chain { x: Array::from_slice_on(ctx, &values(len, 31), len)?, iters },
                "heat" => Data::Heat { u: Array::from_slice_on(ctx, &values(len * len, 32), [len, len])?, iters },
                "mandel" => Data::Mandel { c: Array::from_slice_on(ctx, &values(len * len, 33), [len, len])?, iters },
                "until" => Data::Until { x: Array::from_slice_on(ctx, &values(len, 34), len)?, iters },
                other => panic!("loop kind {other}"),
            }
        }
        other => panic!("op {other}"),
    })
}

/// The chunk size and the device memory budget an op's contexts run under: a lineage row holds two thirds of the twelve intermediates and the
/// two inputs; a placement row two and a half segments of its size.
fn limits(op: &str) -> (Option<u64>, Option<u64>) {
    let f: Vec<&str> = op.split(':').collect();
    let seg = 4u64 << f.get(1).and_then(|log| log.parse::<u32>().ok()).unwrap_or(0);
    match f[0] {
        "lineage" => (None, Some(seg * 14 * 2 / 3)),
        "place" => (Some(seg), Some(seg * 5 / 2)),
        _ => (None, None),
    }
}

fn call(ctx: &Context, data: &Data) -> Result<()> {
    match data {
        Data::Place { host, fam } => {
            let x = Array::from_slice_on(ctx, host, host.len())?;
            let (f1, f2) = (Array::from_slice_on(ctx, host, host.len())?, Array::from_slice_on(ctx, host, host.len())?);
            f1.eval()?;
            f2.eval()?;
            ctx.sync()?;
            std::hint::black_box((&f1, &f2));
            match fam.as_str() {
                "create" => x.eval(),
                "map" => (&x - 0.5f32).abs().eval(),
                "map_rb" => (&x - 0.5f32).abs().to_vec().map(std::hint::black_box).map(drop),
                "chain16" => chain16(&x).eval(),
                "sin16" => sin16(&x).eval(),
                "sin16_rb" => sin16(&x).to_vec().map(std::hint::black_box).map(drop),
                "chain16_rb" => chain16(&x).to_vec().map(std::hint::black_box).map(drop),
                other => panic!("place family {other}"),
            }?;
            ctx.sync()
        }
        Data::Lineage { a, b, held } => {
            let mut total = 0.0f32;
            for t in held {
                std::hint::black_box((a + b).sum().item()?);
                total += t.sum().item()?;
            }
            std::hint::black_box(total);
            Ok(())
        }
        Data::Chain { x, iters } => {
            let mut y = x * 1.0f32;
            for i in 0..*iters {
                y = &y * 0.999f32 + (i % 3) as f32 * 0.001 + 0.5;
                y.eval()?;
            }
            ctx.sync()
        }
        Data::Heat { u, iters } => {
            let n = u.shape().dims()[0];
            let mut cur = heat_step(u, n);
            cur.eval()?;
            for _ in 1..*iters {
                let next = heat_step(&cur, n);
                next.eval()?;
                cur = next;
            }
            ctx.sync()
        }
        Data::Mandel { c, iters } => {
            // z <- z*z + c on one real axis (the loop body of the escape-time plane: one fused launch a step).
            let mut z = c * 0.0f32;
            for _ in 0..*iters {
                z = &z * &z + c;
                z = z.minimum(4.0f32);
                z.eval()?;
            }
            ctx.sync()
        }
        Data::Until { x, iters } => {
            let run = iterate_until_all(
                (x.clone(),),
                Until::new(*iters).record("max", |s: &(Array<f32>,)| s.0.max()).stop_when(|h| h["max"].last().lt(1e-30)),
                |s, _| (&s.0 * 0.999f32,),
            )?;
            std::hint::black_box(run.steps);
            ctx.sync()
        }
    }
}

struct Alt {
    name: String,
    ctx: Context,
    data: Data,
    wall: Vec<f64>,
    chosen: String,
    evictions: (u64, u64),
    /// Launches, flushes and syncs of one call.
    counts: (u64, u64, u64),
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut op, mut alts, mut rounds, mut params, mut backend) = (None, String::new(), 3usize, false, "cuda".to_string());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--op" => op = args.next(),
            "--alts" => alts = args.next().unwrap_or_default(),
            "--rounds" => rounds = args.next().and_then(|r| r.parse().ok()).unwrap_or(3),
            "--backend" => backend = args.next().unwrap_or_default(),
            "--params" => params = true,
            other => panic!("unknown argument {other}"),
        }
    }
    let kind = match backend.as_str() {
        "cuda" => BackendKind::Cuda,
        "wgpu" => BackendKind::Wgpu,
        other => panic!("backend {other}"),
    };
    let host_numerics = op.as_deref().is_some_and(|op| op.starts_with("place") && op.contains(":sin16"));
    let options = |force: &'static str, (chunk, budget): (Option<u64>, Option<u64>)| {
        let mut options = ContextOptions::from_env().backend(kind);
        options.safe = true;
        if !force.is_empty() {
            options = options.force(force);
        }
        if host_numerics {
            options = options.numerics(Numerics::default().with_reduced(Reduced::HOST_PLACEMENT, true));
        }
        if let Some(chunk) = chunk {
            options = options.chunk_bytes(chunk);
        }
        if let Some(budget) = budget {
            options = options.memory_budget(budget);
        }
        options
    };
    if params {
        let ctx = Context::with_options(options("", (None, None)))?;
        println!("DEVICE_PARAMS device=\"{}\" backend={} {:?}", ctx.device_name(), ctx.backend(), ctx.params());
        // The host executor's CPU context, as `cpu_beside` opens it (calibrated, the process's own threads).
        let cpu = Context::with_options(ContextOptions::from_env().backend(BackendKind::Cpu))?;
        println!("CPU_PARAMS {:?}", cpu.params());
        return Ok(());
    }
    let op = op.expect("--op NAME:ARG:..");
    let limits = limits(&op);
    let alts: &'static str = ALTS.get_or_init(|| alts);
    let mut all = Vec::new();
    for item in alts.split(';').map(str::trim).filter(|item| !item.is_empty()) {
        let (name, force) = item.split_once('=').unwrap_or((item, ""));
        let ctx = match Context::with_options(options(force, limits)) {
            Ok(ctx) => ctx,
            Err(error) => {
                println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
                continue;
            }
        };
        let data = setup(&ctx, &op)?;
        if let Err(error) = call(&ctx, &data).and_then(|()| ctx.sync()) {
            println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
            continue;
        }
        all.push(Alt { name: name.to_string(), ctx, data, wall: vec![], chosen: String::new(), evictions: (0, 0), counts: (0, 0, 0) });
    }
    if let Some(alt) = all.first() {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 {
            call(&alt.ctx, &alt.data)?;
        }
    }
    // Calls a round: about 40 ms of wall time of the first alternative, at least 5 and at most 300.
    let reps = match all.first() {
        Some(alt) => {
            let t = Instant::now();
            for _ in 0..5 {
                call(&alt.ctx, &alt.data)?;
            }
            let each = t.elapsed().as_secs_f64() / 5.0;
            (0.04 / each.max(1e-6)).clamp(5.0, 300.0) as usize
        }
        None => 0,
    };
    for round in 0..rounds {
        for alt in all.iter_mut() {
            for _ in 0..2 {
                call(&alt.ctx, &alt.data)?;
            }
            let before = alt.ctx.paging_stats();
            let mut wall = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                call(&alt.ctx, &alt.data)?;
                wall.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let after = alt.ctx.paging_stats();
            if round == 0 {
                alt.evictions = ((after.readback_evictions - before.readback_evictions) / reps as u64, (after.recompute_evictions - before.recompute_evictions) / reps as u64);
                // One call with the decisions noted (the placement of a store is a `Schedule` decision).
                if alt.ctx.enable_profiling().is_ok() {
                    alt.ctx.take_decisions();
                    call(&alt.ctx, &alt.data)?;
                    let _ = alt.ctx.finish_profiling();
                    alt.chosen = alt
                        .ctx
                        .take_decisions()
                        .iter()
                        .filter(|d| matches!(d.site, DecisionSite::Schedule))
                        .map(|d| format!("{}={}", d.op, d.chosen))
                        .collect::<Vec<_>>()
                        .join(" | ");
                }
            }
            if round == 0 {
                alt.ctx.set_counting(true);
                let base = alt.ctx.counts();
                call(&alt.ctx, &alt.data)?;
                let now = alt.ctx.counts();
                alt.ctx.set_counting(false);
                let d = |c: Counter| now.get(c) - base.get(c);
                alt.counts = (d(Counter::LaunchDirect) + d(Counter::LaunchIndirect), d(Counter::Flush), d(Counter::Sync));
            }
            alt.wall.push(med(&mut wall));
        }
    }
    for alt in &mut all {
        let spread = alt.wall.iter().cloned().fold(f64::MIN, f64::max) / alt.wall.iter().cloned().fold(f64::MAX, f64::min) - 1.0;
        println!(
            "RESULT alt={} chosen=\"{}\" wall_us={:.2} wall_spread={:.3} reps={} wall_min={:.2} rb_evict={} re_evict={} launches={} flushes={} syncs={}",
            alt.name,
            alt.chosen,
            med(&mut alt.wall),
            spread,
            reps,
            alt.wall.iter().cloned().fold(f64::MAX, f64::min),
            alt.evictions.0,
            alt.evictions.1,
            alt.counts.0,
            alt.counts.1,
            alt.counts.2
        );
    }
    Ok(())
}
