//! Rows of the wave-5 K4 replay (`tools/w5k4.py`): one fusion with a pending expression that readers share, shift, view or multiply,
//! timed with each alternative of its cut decision (`LUMA_FORCE` classes of `cut_force.rs`, `LUMA_STRATEGY` families) in contexts of one
//! process, rotated round by round.
//!
//! Needs `--features cut-force` (the cut classes of `LUMA_FORCE` are compiled in only with it). `LUMA_W5_TRACE=1` (with `luma/w5-trace`)
//! prints the work of each store kernel a call launches; every alternative's first call is announced by a `W5ALT name` line on stderr.
//!
//! `w5k4_rows --params` prints the device's parameters. `w5k4_rows --op OP --alts "NAME=force@strategy;..." [--rounds R] [--backend cuda|wgpu]`
//! times `OP` with each alternative; `OP` is `name:arg:arg..`. The expression `y` of a row is a chain of `W` operations over a
//! stored array `x` (`light`: multiplies, adds and minima, one operation each; `heavy`: a `sin` per step, `W` steps):
//! - `share:N:W:C:MODE[:heavy]`: `y` of N elements read by C consumers (`y * (i + 2) + i`), evaluated one by one (`seq`) or together
//!   with `eval_all` (`grp`);
//! - `shift:N:W:K[:heavy]`: `y + sum of y.shift(3 + 7 j)` for K shifts, over N elements (offsets over 2: never staged);
//! - `stencil:NX:NY:W[:heavy]`: the five-point stencil of `y` over `[NX, NY]`;
//! - `view:NX:NY:W[:heavy]`: `y.transpose() * 2 + 1` over `[NX, NY]`;
//! - `skinny:K:M:N:W[:heavy]`: a product of `chain(x)` (`[K, M]`, pending) with a stored `[N, K]` matrix;
//! - `skinnyr:K:M:N:W[:heavy]`: the same with the pending operand on the right (`chain(x) * x2`, `[N, K]`, an expression of two buffers
//!   (a pending operand of one buffer costs a load a read, the rules leave it); `[K, M]` stored);
//! - `dense:K:M:N:W[:heavy]`: `chain(x)` (`[K, M]`, pending) times a stored `[N, K]` matrix, as a dense layer's product;
//! - `ghost:N:W`: a padded `[N, N]` array with two sides of ghost cells assigned a `W`-step expression of the edge cells, read by a five-point
//!   stencil (a boundary condition of a solver: the generated code computes the ghost expression in an `if`, the select of IN8);
//! - `triangle:N`: the lower triangle of a stored `[N, N]` matrix (a select of the matrix and zero: the zeroed half does not read it).
//!
//! Every alternative prints one `RESULT` line: the decisions the context noted, the median wall time of a call with its sync, the
//! median profiled device time of a call and its launches (label=microseconds).

use luma::*;
use std::time::Instant;

// global: the context options take the force text as a `&'static str`; an example is a process that opens its contexts once.
static ALTS: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            0.5 + (state >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// `x` through `w` operations.
fn chain(x: &Array<f32>, w: usize, heavy: bool) -> Array<f32> {
    let mut z = x.clone();
    for i in 0..w {
        z = if heavy {
            z.sin() * 0.99 + 0.01
        } else {
            match i % 4 {
                0 => &z * (0.999 - 0.0001 * (i % 7) as f32),
                1 => &z + 0.01 * (1 + i % 5) as f32,
                2 => z.minimum(3.0),
                _ => &z - 0.005 * (1 + i % 3) as f32,
            }
        };
    }
    z
}

/// The arrays one alternative's context holds for the op.
struct Data {
    kind: String,
    f: Vec<String>,
    heavy: bool,
    x: Array<f32>,
    other: Option<Array<f32>>,
    third: Option<Array<f32>>,
}

fn setup(ctx: &Context, op: &str) -> Result<Data> {
    let f: Vec<String> = op.split(':').map(str::to_string).collect();
    let n = |i: usize| -> usize { f[i].parse().unwrap() };
    let heavy = f.last().is_some_and(|last| last == "heavy");
    let mut third = None;
    let (x, other) = match f[0].as_str() {
        "share" | "shift" => (Array::from_slice_on(ctx, &values(n(1), 1), n(1))?, None),
        "stencil" | "view" => (Array::from_slice_on(ctx, &values(n(1) * n(2), 1), [n(1), n(2)])?, None),
        "ghost" => (Array::from_slice_on(ctx, &values(n(1) * n(1), 1), [n(1), n(1)])?, None),
        "triangle" => (Array::from_slice_on(ctx, &values(n(1) * n(1), 1), [n(1), n(1)])?, None),
        "dense" => (Array::from_slice_on(ctx, &values(n(1) * n(2), 1), [n(1), n(2)])?, Some(Array::from_slice_on(ctx, &values(n(3) * n(1), 2), [n(3), n(1)])?)),
        "skinny" => (Array::from_slice_on(ctx, &values(n(1) * n(2), 1), [n(1), n(2)])?, Some(Array::from_slice_on(ctx, &values(n(3) * n(1), 2), [n(3), n(1)])?)),
        "skinnyr" => {
            third = Some(Array::from_slice_on(ctx, &values(n(3) * n(1), 4), [n(3), n(1)])?);
            (Array::from_slice_on(ctx, &values(n(3) * n(1), 1), [n(3), n(1)])?, Some(Array::from_slice_on(ctx, &values(n(1) * n(2), 2), [n(1), n(2)])?))
        }
        other => panic!("op {other}"),
    };
    x.eval()?;
    if let Some(other) = &other {
        other.eval()?;
    }
    if let Some(third) = &third {
        third.eval()?;
    }
    ctx.sync()?;
    Ok(Data { kind: f[0].clone(), f, heavy, x, other, third })
}

/// One call of the op, evaluated (not synced).
fn call(data: &Data) -> Result<()> {
    let n = |i: usize| -> usize { data.f[i].parse().unwrap() };
    match data.kind.as_str() {
        "share" => {
            let y = chain(&data.x, n(2), data.heavy);
            let outs: Vec<Array<f32>> = (0..n(3)).map(|i| &y * (i + 2) as f32 + i as f32).collect();
            if data.f[4] == "grp" {
                let refs: Vec<&Array<f32>> = outs.iter().collect();
                eval_all(&refs)
            } else {
                outs.iter().try_for_each(Array::eval)
            }
        }
        "shift" => {
            let y = chain(&data.x, n(2), data.heavy);
            let mut z = y.clone();
            for j in 0..n(3) {
                z = z + y.shift(3 + 7 * j as isize);
            }
            z.eval()
        }
        "stencil" => {
            let y = chain(&data.x, n(3), data.heavy);
            let z = y.shift([1, 0]) + y.shift([-1, 0]) + y.shift([0, 1]) + y.shift([0, -1]) - &y * 4.0;
            z.eval()
        }
        "view" => {
            let y = chain(&data.x, n(3), data.heavy);
            (y.transpose() * 2.0 + 1.0).eval()
        }
        "skinny" => {
            let y = chain(&data.x, n(4), data.heavy);
            y.matmul(data.other.as_ref().unwrap()).eval()
        }
        "dense" => {
            let y = chain(&data.x, n(4), data.heavy);
            y.matmul(data.other.as_ref().unwrap()).eval()
        }
        "ghost" => {
            let (n, w) = (n(1), n(2));
            let ghost = |e: &Array<f32>| {
                let mut a = e * 1.5 + 0.25;
                for k in 0..w {
                    a = (&a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
                }
                a
            };
            let u = &data.x;
            let mut p = u.pad([(2, 2), (2, 2)], PadMode::Edge);
            let left = u.pad([(2, 0)], PadMode::Edge).slice(0, 0..2);
            p.slice_mut(0, ..2).slice(1, 2..n + 2).assign(ghost(&left))?;
            let bottom = u.pad([(0, 0), (2, 0)], PadMode::Edge).slice(1, 0..2);
            p.slice_mut(1, ..2).slice(0, 2..n + 2).assign(ghost(&bottom))?;
            let r = p.slice(0, 1..n + 1).slice(1, 2..n + 2) + p.slice(0, 3..n + 3).slice(1, 2..n + 2) + p.slice(0, 2..n + 2).slice(1, 1..n + 1) + p.slice(0, 2..n + 2).slice(1, 3..n + 3)
                - p.slice(0, 2..n + 2).slice(1, 2..n + 2) * 4.0;
            r.eval()
        }
        "triangle" => data.x.lower(false).eval(),
        "skinnyr" => {
            let y = chain(&data.x, n(4), data.heavy) * data.third.as_ref().unwrap();
            data.other.as_ref().unwrap().matmul(&y).eval()
        }
        other => panic!("op {other}"),
    }
}

struct Alt {
    name: String,
    ctx: Context,
    data: Data,
    wall: Vec<f64>,
    dev: Vec<f64>,
    launches: Vec<(String, f64)>,
    chosen: String,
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
    let options = |force: &'static str, strategy: &'static str, algebraic: bool| {
        let mut options = ContextOptions::from_env().backend(kind);
        options.safe = true;
        if algebraic {
            options = options.numerics(Numerics::algebraic());
        }
        if !force.is_empty() {
            options = options.force(force);
        }
        if !strategy.is_empty() {
            options = options.strategy(strategy);
        }
        options
    };
    if params {
        let ctx = Context::with_options(options("", "", false))?;
        let cost = ctx.cost_model();
        println!("PARAMS device=\"{}\" backend={} units={:?} launch_ns={:.1} dram_gbs={:.2} f32_ops_per_ns={:.2}", ctx.device_name(), ctx.backend(), ctx.params().units, ctx.params().launch_ns(), cost.bandwidth_gbs, cost.f32_ops_per_ns);
        println!("DEVICE_PARAMS {:?}", ctx.params());
        return Ok(());
    }
    let op = op.expect("--op NAME:ARG:..");
    let algebraic = false;
    let alts: &'static str = ALTS.get_or_init(|| alts);
    let mut all = Vec::new();
    for item in alts.split(';').map(str::trim).filter(|item| !item.is_empty()) {
        let (name, force) = item.split_once('=').unwrap_or((item, ""));
        let (force, strategy) = force.split_once('@').unwrap_or((force, ""));
        let ctx = match Context::with_options(options(force, strategy, algebraic)) {
            Ok(ctx) => ctx,
            Err(error) => {
                println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
                continue;
            }
        };
        eprintln!("W5ALT {name}");
        let data = setup(&ctx, &op)?;
        if let Err(error) = call(&data).and_then(|()| ctx.sync()) {
            println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
            continue;
        }
        all.push(Alt { name: name.to_string(), ctx, data, wall: vec![], dev: vec![], launches: vec![], chosen: String::new() });
    }
    // Burn in: the clocks of an idle device are lower than the ones the rounds run at.
    if let Some(alt) = all.first() {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 {
            call(&alt.data)?;
            alt.ctx.sync()?;
        }
    }
    // Calls a round: about 25 ms of wall time of the first alternative, at least 15 and at most 400.
    let reps = match all.first() {
        Some(alt) => {
            let t = Instant::now();
            for _ in 0..5 {
                call(&alt.data)?;
                alt.ctx.sync()?;
            }
            let each = t.elapsed().as_secs_f64() / 5.0;
            (0.025 / each.max(1e-6)).clamp(15.0, 400.0) as usize
        }
        None => 0,
    };
    for round in 0..rounds {
        for alt in all.iter_mut() {
            for _ in 0..3 {
                call(&alt.data)?;
                alt.ctx.sync()?;
            }
            let mut wall = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                call(&alt.data)?;
                alt.ctx.sync()?;
                wall.push(t.elapsed().as_secs_f64() * 1e6);
            }
            alt.wall.push(med(&mut wall));
            let mut dev = Vec::new();
            for rep in 0..9 {
                if alt.ctx.enable_profiling().is_err() {
                    break;
                }
                alt.ctx.take_decisions();
                call(&alt.data)?;
                let profile = alt.ctx.finish_profiling()?;
                dev.push(profile.total().as_secs_f64() * 1e6);
                if rep == 0 && round == 0 {
                    alt.launches = profile.timeline.iter().map(|launch| (launch.label.to_string(), launch.duration.as_secs_f64() * 1e6)).collect();
                    alt.chosen = alt
                        .ctx
                        .take_decisions()
                        .iter()
                        .filter(|d| !matches!(d.site, DecisionSite::Launch | DecisionSite::Cut(_)))
                        .map(|d| format!("{}={}", d.op, d.chosen))
                        .collect::<Vec<_>>()
                        .join(" | ");
                }
            }
            if !dev.is_empty() {
                alt.dev.push(med(&mut dev));
            }
        }
    }
    for alt in &mut all {
        let rounds_of = |v: &[f64]| v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join("/");
        let spread = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().cloned().fold(f64::MIN, f64::max) / v.iter().cloned().fold(f64::MAX, f64::min) - 1.0 };
        let launches = alt.launches.iter().map(|(label, us)| format!("{}={us:.2}", label.chars().take(32).collect::<String>().replace([' ', ','], "_"))).collect::<Vec<_>>().join(",");
        let (wall_spread, dev_spread) = (spread(&alt.wall), spread(&alt.dev));
        let (walls, devs) = (rounds_of(&alt.wall), rounds_of(&alt.dev));
        println!(
            "RESULT alt={} chosen=\"{}\" wall_us={:.2} wall_spread={:.3} dev_us={:.2} dev_spread={:.3} reps={} wall_min={:.2} dev_min={:.2} walls={} devs={} launches={}",
            alt.name,
            alt.chosen,
            med(&mut alt.wall),
            wall_spread,
            if alt.dev.is_empty() { f64::NAN } else { med(&mut alt.dev) },
            dev_spread,
            reps,
            alt.wall.iter().cloned().fold(f64::MAX, f64::min),
            alt.dev.iter().cloned().fold(f64::MAX, f64::min),
            walls,
            devs,
            launches
        );
    }
    Ok(())
}
