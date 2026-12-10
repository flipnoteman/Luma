//! xcompare runner for luma. Protocol: see tools/xcompare/run.py.
//!
//! exact f32: `Numerics::strict()` and `matmul_f32`; tf32: the default numerics and `matmul`.
//! A rows x cols numpy matrix (row-major) is a luma array of shape `[cols, rows]`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use luma::{Array, ConvSpec, Context, ContextOptions, Counter, Numerics, C32};
use serde_json::{json, Value};

type L = Array<f32>;

enum Out {
    F(L),
    C(Array<C32>),
}

type Run = Box<dyn Fn() -> Vec<(String, Out)>>;

struct Args {
    probe: bool,
    cases: PathBuf,
    inputs: PathBuf,
    outputs: PathBuf,
    tf32: bool,
    time: bool,
    only: Vec<String>,
    /// `--diag N`: instead of timing, report calls 0..N of each case with the host split and the counter deltas of each call.
    diag: usize,
}

fn args() -> Args {
    let mut a = Args { probe: false, cases: PathBuf::new(), inputs: PathBuf::new(), outputs: PathBuf::new(), tf32: false, time: false, only: vec![], diag: 0 };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--probe" => a.probe = true,
            "--cases" => a.cases = it.next().unwrap().into(),
            "--inputs" => a.inputs = it.next().unwrap().into(),
            "--outputs" => a.outputs = it.next().unwrap().into(),
            "--variant" => a.tf32 = it.next().unwrap() == "tf32",
            "--phase" => a.time = it.next().unwrap() == "time",
            "--diag" => a.diag = it.next().unwrap().parse().unwrap(),
            "--only" => a.only = it.next().unwrap().split(',').filter(|s| !s.is_empty()).map(String::from).collect(),
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

fn luma_version() -> &'static str {
    include_str!("../../../../../Cargo.toml")
        .lines()
        .find_map(|l| l.strip_prefix("version = \"").and_then(|r| r.strip_suffix('"')))
        .unwrap_or("unknown")
}

fn open(tf32: bool) -> Context {
    let mut o = ContextOptions::from_env();
    if !tf32 {
        o = o.numerics(Numerics::strict());
    }
    Context::with_options(o).expect("no luma device")
}

fn emit(v: Value) {
    println!("{v}");
}

fn read_f32(path: &Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn usz(c: &toml::Value, k: &str) -> usize {
    c.get(k).and_then(|v| v.as_integer()).unwrap_or_else(|| panic!("case field {k}")) as usize
}

fn flt(c: &toml::Value, k: &str) -> f32 {
    let v = c.get(k).unwrap_or_else(|| panic!("case field {k}"));
    v.as_float().or_else(|| v.as_integer().map(|i| i as f64)).unwrap() as f32
}

struct Inputs<'a> {
    ctx: &'a Context,
    dir: PathBuf,
}

impl Inputs<'_> {
    /// `dims` are the luma dims (numpy shape reversed by the caller).
    fn get(&self, name: &str, dims: &[usize]) -> L {
        let data = read_f32(&self.dir.join(format!("{name}.f32")));
        let a = Array::from_slice_on(self.ctx, &data, luma::Shape::new(pad4(dims))).unwrap();
        a.eval().unwrap();
        self.ctx.sync().unwrap();
        a
    }
}

fn pad4(d: &[usize]) -> [usize; 4] {
    let mut s = [1usize; 4];
    s[..d.len()].copy_from_slice(d);
    s
}

type Mm = fn(&L, &L) -> L;

fn mlp_step(mm: Mm, p: &[L], x: &L, y: &L, lr: f32, batch: usize) -> Vec<L> {
    let z1 = &mm(x, &p[0]) + &p[1];
    let h1 = z1.maximum(0.0f32);
    let z2 = &mm(&h1, &p[2]) + &p[3];
    let h2 = z2.maximum(0.0f32);
    let logits = &mm(&h2, &p[4]) + &p[5];
    let m = logits.max_axis(0);
    let e = (&logits - &m).exp();
    let s = e.sum_axis(0);
    let inv = 1.0 / batch as f32;
    let loss = &((&m + &s.ln()).sum() - (&logits * y).sum()) * inv;
    let dl = &(&(&e / &s) - y) * inv;
    let dw3 = mm(&h2.transpose(), &dl);
    let db3 = dl.sum_axis(1);
    let dz2 = luma::select(&z2.gt(0.0f32), mm(&dl, &p[4].transpose()), 0.0f32);
    let dw2 = mm(&h1.transpose(), &dz2);
    let db2 = dz2.sum_axis(1);
    let dz1 = luma::select(&z1.gt(0.0f32), mm(&dz2, &p[2].transpose()), 0.0f32);
    let dw1 = mm(&x.transpose(), &dz1);
    let db1 = dz1.sum_axis(1);
    let g = [dw1, db1, dw2, db2, dw3, db3];
    let mut out: Vec<L> = p.iter().zip(&g).map(|(p, g)| p - &(g * lr)).collect();
    out.push(loss);
    out
}

fn one(name: &str, a: L) -> Vec<(String, Out)> {
    vec![(name.to_string(), Out::F(a))]
}

/// Builds the case: (the closure that records the outputs lazily, note). `Err` = skipped.
fn build(case: &toml::Value, inp: &Inputs, tf32: bool) -> Result<(Run, String), String> {
    let op = case["op"].as_str().unwrap();
    let ok = |f: Run, note: &str| Ok((f, note.to_string()));
    match op {
        "saxpy" => {
            let n = usz(case, "n");
            let (x, y, a) = (inp.get("x", &[n]), inp.get("y", &[n]), flt(case, "a"));
            ok(Box::new(move || one("out", &(&x * a) + &y)), "one fused kernel")
        }
        "ewchain" => {
            let n = usz(case, "n");
            let (x, y) = (inp.get("x", &[n]), inp.get("y", &[n]));
            ok(
                Box::new(move || {
                    let mut a = &x * &y;
                    a = &a + &x;
                    a = &a * 0.5f32;
                    a = &a - &y;
                    a = a.tanh();
                    a = &a * &a;
                    a = &a + 1.0f32;
                    a = a.sqrt();
                    a = &a * &x;
                    a = &a + 0.25f32;
                    a = a.exp();
                    a = &a - &y;
                    a = &a * 0.5f32;
                    a = a.abs();
                    a = &a + &x;
                    one("out", a.sin())
                }),
                "16 elementwise ops, lazily fused by luma",
            )
        }
        "sum" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let x = inp.get("x", &[c, r]);
            ok(Box::new(move || one("out", x.sum_axis(0))), "sum_axis(0)")
        }
        "softmax" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let x = inp.get("x", &[c, r]);
            ok(
                Box::new(move || {
                    let m = x.max_axis(0);
                    let e = (&x - &m).exp();
                    let s = e.sum_axis(0);
                    one("out", &e / &s)
                }),
                "composed: max_axis, exp, sum_axis, divide (no fused softmax call)",
            )
        }
        "layernorm" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let eps = flt(case, "eps");
            let x = inp.get("x", &[c, r]);
            ok(
                Box::new(move || {
                    let mu = x.mean_axis(0);
                    let cx = &x - &mu;
                    let var = (&cx * &cx).mean_axis(0);
                    one("out", &cx / &(&var + eps).sqrt())
                }),
                "composed: mean_axis, centred variance, divide",
            )
        }
        "matmul" => {
            let (m, k, n) = (usz(case, "m"), usz(case, "k"), usz(case, "n"));
            let (a, b) = (inp.get("a", &[k, m]), inp.get("b", &[n, k]));
            let f: Mm = if tf32 { luma::matmul } else { luma::matmul_f32 };
            ok(Box::new(move || one("out", f(&a, &b))), if tf32 { "luma::matmul (TF32 where eligible)" } else { "luma::matmul_f32" })
        }
        "bmm" => {
            let (bt, m, k, n) = (usz(case, "batch"), usz(case, "m"), usz(case, "k"), usz(case, "n"));
            let (a, b) = (inp.get("a", &[k, m, bt]), inp.get("b", &[n, k, bt]));
            ok(Box::new(move || one("out", luma::matmul_batched(&a, &b))), "luma::matmul_batched is always f32: both variants run the same kernel")
        }
        "mlp" => {
            let d: Vec<usize> = case["dims"].as_array().unwrap().iter().map(|v| v.as_integer().unwrap() as usize).collect();
            let (bt, lr) = (usz(case, "batch"), flt(case, "lr"));
            let mut p = Vec::new();
            for i in 0..3 {
                p.push(inp.get(&format!("w{}", i + 1), &[d[i + 1], d[i]]));
                p.push(inp.get(&format!("b{}", i + 1), &[d[i + 1], 1]));
            }
            let (x, y) = (inp.get("x", &[d[0], bt]), inp.get("onehot", &[d[3], bt]));
            let mm: Mm = if tf32 { luma::matmul } else { luma::matmul_f32 };
            ok(
                Box::new(move || {
                    let o = mlp_step(mm, &p, &x, &y, lr, bt);
                    let names = ["w1", "b1", "w2", "b2", "w3", "b3", "loss"];
                    o.into_iter().zip(names).map(|(a, n)| (n.to_string(), Out::F(a))).collect()
                }),
                if tf32 { "luma::matmul (TF32 where eligible; the 10-class products stay f32)" } else { "luma::matmul_f32" },
            )
        }
        "sort" => {
            let n = usz(case, "n");
            let x = inp.get("x", &[n]);
            ok(Box::new(move || one("out", x.sort())), "")
        }
        "cumsum" => {
            let n = usz(case, "n");
            let x = inp.get("x", &[n]);
            ok(Box::new(move || one("out", x.cumsum(0))), "")
        }
        "fft" => {
            let n = usz(case, "n");
            let x = inp.get("x", &[n]);
            ok(Box::new(move || vec![("out".to_string(), Out::C(x.fft()))]), "Array<f32>::fft (full spectrum)")
        }
        "fft2" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let x = inp.get("x", &[c, r]);
            ok(Box::new(move || vec![("out".to_string(), Out::C(x.fft_axes(&[0, 1], luma::FftNorm::Backward)))]), "Array<f32>::fft_axes(&[0, 1]) (full 2-D spectrum)")
        }
        "conv2d" => {
            let (r, c, ks) = (usz(case, "rows"), usz(case, "cols"), usz(case, "ksize"));
            let (x, k) = (inp.get("x", &[c, r]), inp.get("k", &[ks, ks]));
            ok(Box::new(move || one("out", x.conv2(&k, ConvSpec::new()))), "Array::conv2 (direct, zero border)")
        }
        "heat" => {
            let (r, c, steps) = (usz(case, "rows"), usz(case, "cols"), usz(case, "steps"));
            let alpha = flt(case, "alpha");
            let u0 = inp.get("u0", &[c, r]);
            ok(
                Box::new(move || {
                    one(
                        "out",
                        u0.iterate(steps, |u| {
                            let ns = &u.shift([1isize, 0]) + &u.shift([-1isize, 0]);
                            let ew = &u.shift([0isize, 1]) + &u.shift([0isize, -1]);
                            let lap = &(&ns + &ew) - &(u * 4.0f32);
                            u + &(&lap * alpha)
                        }),
                    )
                }),
                "Array::iterate: the step is recorded once and replayed on the device",
            )
        }
        "einsum_attn" => {
            let (b, h, q, k, d) = (usz(case, "b"), usz(case, "h"), usz(case, "q"), usz(case, "k"), usz(case, "d"));
            let (qa, ka) = (inp.get("q", &[d, q, h, b]), inp.get("k", &[d, k, h, b]));
            ok(Box::new(move || one("out", luma::einsum("bhqd,bhkd->bhqk", &[&qa, &ka]))), if tf32 { "luma::einsum, default numerics" } else { "luma::einsum, strict numerics" })
        }
        "cholesky_solve" => {
            let (n, nrhs) = (usz(case, "n"), usz(case, "nrhs"));
            let (a, b) = (inp.get("a", &[n, n]), inp.get("b", &[nrhs, n]));
            ok(Box::new(move || one("out", a.solve_spd(&b))), "Array::solve_spd (Cholesky + two triangular solves)")
        }
        other => Err(format!("op {other} not implemented in the luma runner")),
    }
}

fn eval(ctx: &Context, outs: &[(String, Out)]) {
    let f: Vec<&L> = outs.iter().filter_map(|(_, o)| if let Out::F(a) = o { Some(a) } else { None }).collect();
    if !f.is_empty() {
        luma::eval_all(&f).unwrap();
    }
    for (_, o) in outs {
        if let Out::C(a) = o {
            a.eval().unwrap();
        }
    }
    ctx.sync().unwrap();
}

fn write_outputs(dir: &Path, outs: &[(String, Out)]) {
    std::fs::create_dir_all(dir).unwrap();
    for (name, o) in outs {
        let v: Vec<f32> = match o {
            Out::F(a) => a.to_vec().unwrap(),
            Out::C(a) => a.to_vec().unwrap().iter().flat_map(|c| [c.re, c.im]).collect(),
        };
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
    }
}

fn bench(ctx: &Context, run: &Run) -> Value {
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    ctx.set_counting(true);
    let before = ctx.counts();
    let switches = thread_switches();
    let t = Instant::now();
    eval(ctx, &run());
    let first = ms(t);
    let after = ctx.counts();
    ctx.set_counting(false);
    let after_switches = thread_switches();
    let mut first_counts = moved(before, after);
    first_counts.insert("ctx_switch_voluntary".into(), json!(after_switches.0 - switches.0));
    first_counts.insert("ctx_switch_involuntary".into(), json!(after_switches.1 - switches.1));
    // A call of seconds: the first call was the warm-up and 3 repetitions are timed.
    let reps = if first > 2000.0 {
        3
    } else {
        let start = Instant::now();
        let mut n = 0u32;
        while n < 2 || start.elapsed().as_millis() < 250 {
            eval(ctx, &run());
            n += 1;
        }
        let est = start.elapsed().as_secs_f64() / f64::from(n);
        ((0.5 / est.max(1e-9)) as usize).clamp(5, 200)
    };
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            eval(ctx, &run());
            ms(t)
        })
        .collect();
    ts.sort_by(f64::total_cmp);
    json!({"median_ms": ts[ts.len() / 2], "min_ms": ts[0], "first_ms": first, "first_counts": first_counts, "reps": reps})
}

/// Context switches of the calling thread so far (voluntary, involuntary): a first call that the scheduler preempted shows an
/// involuntary one, and costs a scheduler slice (about 3 ms) that no luma counter explains.
fn thread_switches() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/thread-self/status").unwrap_or_default();
    let field = |name: &str| status.lines().find_map(|l| l.strip_prefix(name)).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    (field("voluntary_ctxt_switches:"), field("nonvoluntary_ctxt_switches:"))
}

/// The counters that moved between two readings.
fn moved(before: luma::Counts, after: luma::Counts) -> serde_json::Map<String, Value> {
    Counter::ALL.iter().filter(|&&c| after.get(c) != before.get(c)).map(|&c| (c.name().to_string(), json!(after.get(c) - before.get(c)))).collect()
}

/// Calls 0..`calls` of `run`, each split into record (`run`), issue (`eval_all`) and sync, with the counters that moved during it.
fn diagnose(ctx: &Context, run: &Run, case: &str, variant: &str, calls: usize) {
    ctx.set_counting(true);
    for call in 0..calls {
        let before = ctx.counts();
        let gate = (call == 0).then(|| std::env::var("XC_PERF_CASE").ok().filter(|c| c == case)).flatten().and_then(|_| std::env::var("XC_PERF_CTL").ok());
        if let Some(ctl) = &gate {
            // `perf record --control fifo:CTL`: samples only the first call of the case (a profiling aid; the call is not timed meaningfully).
            let _ = std::fs::write(ctl, "enable\n");
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let t = Instant::now();
        let outs = run();
        let record = t.elapsed().as_secs_f64() * 1e3;
        let f: Vec<&L> = outs.iter().filter_map(|(_, o)| if let Out::F(a) = o { Some(a) } else { None }).collect();
        if !f.is_empty() {
            luma::eval_all(&f).unwrap();
        }
        for (_, o) in &outs {
            if let Out::C(a) = o {
                a.eval().unwrap();
            }
        }
        let issue = t.elapsed().as_secs_f64() * 1e3;
        ctx.sync().unwrap();
        let total = t.elapsed().as_secs_f64() * 1e3;
        if let Some(ctl) = &gate {
            let _ = std::fs::write(ctl, "disable\n");
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let after = ctx.counts();
        let moved = moved(before, after);
        emit(json!({"event": "diag", "case": case, "variant": variant, "call": call, "record_ms": record, "issue_ms": issue, "total_ms": total, "counts": moved}));
    }
    ctx.set_counting(false);
}

fn main() {
    let a = args();
    if a.probe {
        let ctx = open(true);
        if ctx.is_cpu() && std::env::var("LUMA_DEVICE").map_or(true, |v| v != "cpu") {
            emit(json!({"event": "unavailable", "reason": "luma opened the CPU backend (no GPU)"}));
            std::process::exit(3);
        }
        emit(json!({"event": "hello", "runner": "luma", "versions": {"luma": luma_version(), "backend": format!("{:?}", ctx.backend()), "cpu": ctx.is_cpu()}}));
        return;
    }
    let ctx = open(a.tf32);
    let cases: toml::Value = toml::from_str(&std::fs::read_to_string(&a.cases).unwrap()).unwrap();
    let variant = if a.tf32 { "tf32" } else { "exact" };
    for case in cases["case"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let has = case["variants"].as_array().unwrap().iter().any(|v| v.as_str() == Some(variant));
        if !has || (!a.only.is_empty() && !a.only.iter().any(|o| o == id)) {
            continue;
        }
        let base = |status: &str, extra: Value| {
            let mut v = json!({"event": "case", "runner": "luma", "case": id, "variant": variant, "status": status});
            if let (Some(m), Some(e)) = (v.as_object_mut(), extra.as_object()) {
                m.extend(e.clone());
            }
            v
        };
        let inp = Inputs { ctx: &ctx, dir: a.inputs.join(id) };
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build(case, &inp, a.tf32)));
        match built {
            Err(_) => emit(base("error", json!({"reason": "panic while building the case"}))),
            Ok(Err(why)) => emit(base("skipped", json!({"reason": why}))),
            Ok(Ok((run, note))) => {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if a.diag > 0 {
                        diagnose(&ctx, &run, id, variant, a.diag);
                        json!({})
                    } else if a.time {
                        bench(&ctx, &run)
                    } else {
                        let outs = run();
                        eval(&ctx, &outs);
                        write_outputs(&a.outputs.join(id), &outs);
                        json!({})
                    }
                }));
                match r {
                    Ok(extra) => {
                        let mut v = base("ok", extra);
                        v["note"] = json!(note);
                        emit(v);
                    }
                    Err(_) => emit(base("error", json!({"reason": "panic while running the case"}))),
                }
            }
        }
    }
}
