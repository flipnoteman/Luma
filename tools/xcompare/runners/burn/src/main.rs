//! xcompare runner for Burn 0.22.1 (CUDA and wgpu backends). Protocol: see tools/xcompare/run.py.
//!
//! Burn has no precision switch: f32 matrix products are promoted to TF32 by Burn's autotuned matmul
//! where the tensor-core kernels are eligible (burn-cubecl `kernel/matmul/tune`), so the `exact` and `tf32`
//! variants run the same code and run.py's agreement check at each variant's tolerance says which one
//! the result honours. The notes of the rows say so.

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::tensor::activation::softmax;
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, DeviceKind, Tensor, TensorData};
use serde_json::{json, Value};

type Run = Box<dyn Fn() -> Vec<(String, Tensor<1>)>>;

struct Args {
    probe: bool,
    backend: String,
    cases: PathBuf,
    inputs: PathBuf,
    outputs: PathBuf,
    variant: String,
    time: bool,
    only: Vec<String>,
}

fn args() -> Args {
    let mut a = Args { probe: false, backend: "cuda".into(), cases: PathBuf::new(), inputs: PathBuf::new(), outputs: PathBuf::new(), variant: "exact".into(), time: false, only: vec![] };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--probe" => a.probe = true,
            "--backend" => a.backend = it.next().unwrap(),
            "--cases" => a.cases = it.next().unwrap().into(),
            "--inputs" => a.inputs = it.next().unwrap().into(),
            "--outputs" => a.outputs = it.next().unwrap().into(),
            "--variant" => a.variant = it.next().unwrap(),
            "--phase" => a.time = it.next().unwrap() == "time",
            "--only" => a.only = it.next().unwrap().split(',').filter(|s| !s.is_empty()).map(String::from).collect(),
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

fn device_for(backend: &str) -> Device {
    match backend {
        "cuda" => Device::cuda(0),
        "wgpu" => Device::wgpu(DeviceKind::DiscreteGpu(0)),
        other => panic!("unknown backend {other}"),
    }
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
    dev: &'a Device,
    dir: PathBuf,
}

impl Inputs<'_> {
    fn t<const D: usize>(&self, name: &str, dims: [usize; D]) -> Tensor<D> {
        let data = read_f32(&self.dir.join(format!("{name}.f32")));
        Tensor::<D>::from_data(TensorData::new(data, dims), self.dev)
    }
}

fn flat<const D: usize>(name: &str, t: Tensor<D>) -> Vec<(String, Tensor<1>)> {
    let n: usize = t.dims().iter().product();
    vec![(name.to_string(), t.reshape([n]))]
}

/// `u` rolled by +1 (`fwd`) or -1 along `dim`, periodic.
fn roll(u: Tensor<2>, dim: usize, fwd: bool) -> Tensor<2> {
    let n = u.dims()[dim];
    if fwd {
        Tensor::cat(vec![u.clone().narrow(dim, n - 1, 1), u.narrow(dim, 0, n - 1)], dim)
    } else {
        Tensor::cat(vec![u.clone().narrow(dim, 1, n - 1), u.narrow(dim, 0, 1)], dim)
    }
}

const MM_NOTE: &str = "Burn matmul: no precision switch; f32 products may run as TF32 (autotuned), see agreement";

fn build(case: &toml::Value, inp: &Inputs) -> Result<(Run, String), String> {
    let op = case["op"].as_str().unwrap();
    let ok = |f: Run, note: &str| Ok((f, note.to_string()));
    match op {
        "saxpy" => {
            let n = usz(case, "n");
            let (x, y, a) = (inp.t("x", [n]), inp.t("y", [n]), flt(case, "a"));
            ok(Box::new(move || flat("out", x.clone().mul_scalar(a) + y.clone())), "Burn fusion backend fuses elementwise ops")
        }
        "ewchain" => {
            let n = usz(case, "n");
            let (x, y) = (inp.t("x", [n]), inp.t("y", [n]));
            ok(
                Box::new(move || {
                    let (x, y) = (x.clone(), y.clone());
                    let mut a = x.clone() * y.clone();
                    a = a + x.clone();
                    a = a.mul_scalar(0.5);
                    a = a - y.clone();
                    a = a.tanh();
                    a = a.clone() * a;
                    a = a.add_scalar(1.0);
                    a = a.sqrt();
                    a = a * x.clone();
                    a = a.add_scalar(0.25);
                    a = a.exp();
                    a = a - y;
                    a = a.mul_scalar(0.5);
                    a = a.abs();
                    a = a + x;
                    flat("out", a.sin())
                }),
                "16 elementwise ops; Burn fusion backend fuses them",
            )
        }
        "sum" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let x = inp.t("x", [r, c]);
            ok(Box::new(move || flat("out", x.clone().sum_dim(1))), "sum_dim(1)")
        }
        "softmax" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let x = inp.t("x", [r, c]);
            ok(Box::new(move || flat("out", softmax(x.clone(), 1))), "burn::tensor::activation::softmax")
        }
        "layernorm" => {
            let (r, c) = (usz(case, "rows"), usz(case, "cols"));
            let eps = flt(case, "eps");
            let x = inp.t("x", [r, c]);
            ok(
                Box::new(move || {
                    let x = x.clone();
                    let cx = x.clone() - x.mean_dim(1);
                    let var = (cx.clone() * cx.clone()).mean_dim(1);
                    flat("out", cx / var.add_scalar(eps).sqrt())
                }),
                "composed: mean_dim, centred variance, divide",
            )
        }
        "matmul" => {
            let (m, k, n) = (usz(case, "m"), usz(case, "k"), usz(case, "n"));
            let (a, b) = (inp.t("a", [m, k]), inp.t("b", [k, n]));
            ok(Box::new(move || flat("out", a.clone().matmul(b.clone()))), MM_NOTE)
        }
        "bmm" => {
            let (bt, m, k, n) = (usz(case, "batch"), usz(case, "m"), usz(case, "k"), usz(case, "n"));
            let (a, b) = (inp.t("a", [bt, m, k]), inp.t("b", [bt, k, n]));
            ok(Box::new(move || flat("out", a.clone().matmul(b.clone()))), MM_NOTE)
        }
        "mlp" => {
            let d: Vec<usize> = case["dims"].as_array().unwrap().iter().map(|v| v.as_integer().unwrap() as usize).collect();
            let (bt, lr) = (usz(case, "batch"), flt(case, "lr"));
            let w = [inp.t("w1", [d[0], d[1]]), inp.t("w2", [d[1], d[2]]), inp.t("w3", [d[2], d[3]])];
            let b = [inp.t("b1", [1, d[1]]), inp.t("b2", [1, d[2]]), inp.t("b3", [1, d[3]])];
            let (x, y) = (inp.t("x", [bt, d[0]]), inp.t("onehot", [bt, d[3]]));
            ok(
                Box::new(move || {
                    let z1 = x.clone().matmul(w[0].clone()) + b[0].clone();
                    let h1 = z1.clone().clamp_min(0.0);
                    let z2 = h1.clone().matmul(w[1].clone()) + b[1].clone();
                    let h2 = z2.clone().clamp_min(0.0);
                    let lg = h2.clone().matmul(w[2].clone()) + b[2].clone();
                    let m = lg.clone().max_dim(1);
                    let e = (lg.clone() - m.clone()).exp();
                    let s = e.clone().sum_dim(1);
                    let loss = ((m + s.clone().log()).sum() - (lg * y.clone()).sum()).div_scalar(bt as f32);
                    let dl = (e / s - y.clone()).div_scalar(bt as f32);
                    let dw3 = h2.transpose().matmul(dl.clone());
                    let db3 = dl.clone().sum_dim(0);
                    let dz2 = dl.matmul(w[2].clone().transpose()).mask_fill(z2.lower_equal_elem(0.0), 0.0);
                    let dw2 = h1.transpose().matmul(dz2.clone());
                    let db2 = dz2.clone().sum_dim(0);
                    let dz1 = dz2.matmul(w[1].clone().transpose()).mask_fill(z1.lower_equal_elem(0.0), 0.0);
                    let dw1 = x.clone().transpose().matmul(dz1.clone());
                    let db1 = dz1.sum_dim(0);
                    let mut out = Vec::new();
                    out.extend(flat("w1", w[0].clone() - dw1.mul_scalar(lr)));
                    out.extend(flat("b1", b[0].clone() - db1.mul_scalar(lr)));
                    out.extend(flat("w2", w[1].clone() - dw2.mul_scalar(lr)));
                    out.extend(flat("b2", b[1].clone() - db2.mul_scalar(lr)));
                    out.extend(flat("w3", w[2].clone() - dw3.mul_scalar(lr)));
                    out.extend(flat("b3", b[2].clone() - db3.mul_scalar(lr)));
                    out.extend(flat("loss", loss));
                    out
                }),
                "manual gradients (no autodiff); matmul as for the matmul rows",
            )
        }
        "sort" => {
            let n = usz(case, "n");
            let x = inp.t("x", [n]);
            ok(Box::new(move || flat("out", x.clone().sort(0))), "")
        }
        "cumsum" => {
            let n = usz(case, "n");
            let x = inp.t("x", [n]);
            ok(Box::new(move || flat("out", x.clone().cumsum(0))), "")
        }
        "conv2d" => {
            let (r, c, ks) = (usz(case, "rows"), usz(case, "cols"), usz(case, "ksize"));
            let (x, k) = (inp.t("x", [1, 1, r, c]), inp.t("k", [1, 1, ks, ks]));
            let pad = ks / 2;
            ok(Box::new(move || flat("out", conv2d(x.clone(), k.clone(), None, ConvOptions::new([1, 1], [pad, pad], [1, 1], 1)))), "burn::tensor::module::conv2d (zero padding)")
        }
        "heat" => {
            let (r, c, steps) = (usz(case, "rows"), usz(case, "cols"), usz(case, "steps"));
            let alpha = flt(case, "alpha");
            let u0 = inp.t("u0", [r, c]);
            ok(
                Box::new(move || {
                    let mut u = u0.clone();
                    for _ in 0..steps {
                        let lap = roll(u.clone(), 0, true) + roll(u.clone(), 0, false) + roll(u.clone(), 1, true) + roll(u.clone(), 1, false) - u.clone().mul_scalar(4.0);
                        u = u + lap.mul_scalar(alpha);
                    }
                    flat("out", u)
                }),
                "host loop; periodic roll built from narrow + cat (Burn has no roll)",
            )
        }
        "einsum_attn" => {
            let (b, h, q, k, d) = (usz(case, "b"), usz(case, "h"), usz(case, "q"), usz(case, "k"), usz(case, "d"));
            let (qa, ka) = (inp.t("q", [b, h, q, d]), inp.t("k", [b, h, k, d]));
            ok(Box::new(move || flat("out", Tensor::<4>::einsum("bhqd,bhkd->bhqk", [qa.clone().into(), ka.clone().into()]))), "Tensor::einsum (left to right, batched matmul); no precision switch")
        }
        "fft" | "fft2" => Err("no FFT in the Burn build used (burn-signal not enabled)".into()),
        "cholesky_solve" => Err("no Cholesky / triangular solve in the Burn build used (burn-linalg not enabled)".into()),
        other => Err(format!("op {other} not implemented in the Burn runner")),
    }
}

fn write_outputs(dir: &Path, outs: Vec<(String, Tensor<1>)>) {
    std::fs::create_dir_all(dir).unwrap();
    for (name, t) in outs {
        let v = t.into_data().try_to_vec::<f32>().unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
    }
}

fn bench(dev: &Device, run: &Run) -> Value {
    let call = || {
        let outs = run();
        dev.sync().unwrap();
        drop(outs);
    };
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    call();
    let first = ms(t);
    // A call of seconds: the first call was the warm-up and 3 repetitions are timed.
    let reps = if first > 2000.0 {
        3
    } else {
        let start = Instant::now();
        let mut n = 0u32;
        while n < 2 || start.elapsed().as_millis() < 250 {
            call();
            n += 1;
        }
        let est = start.elapsed().as_secs_f64() / f64::from(n);
        ((0.5 / est.max(1e-9)) as usize).clamp(5, 200)
    };
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            call();
            ms(t)
        })
        .collect();
    ts.sort_by(f64::total_cmp);
    json!({"median_ms": ts[ts.len() / 2], "min_ms": ts[0], "first_ms": first, "reps": reps})
}

fn main() {
    let a = args();
    let dev = device_for(&a.backend);
    let runner = format!("burn-{}", a.backend);
    if a.probe {
        let r = std::panic::catch_unwind(|| {
            let dev = device_for(&a.backend);
            let t = Tensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0], [2]), &dev);
            let v = (t.clone() + t).into_data().try_to_vec::<f32>().unwrap();
            assert_eq!(v, [2.0, 4.0]);
        });
        match r {
            Ok(()) => emit(json!({"event": "hello", "runner": runner, "versions": {"burn": "0.22.1", "cubecl": "0.11.4", "backend": a.backend}})),
            Err(_) => {
                emit(json!({"event": "unavailable", "reason": format!("Burn {} device failed to initialise", a.backend)}));
                std::process::exit(3);
            }
        }
        return;
    }
    let cases: toml::Value = toml::from_str(&std::fs::read_to_string(&a.cases).unwrap()).unwrap();
    for case in cases["case"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let has = case["variants"].as_array().unwrap().iter().any(|v| v.as_str() == Some(a.variant.as_str()));
        if !has || (!a.only.is_empty() && !a.only.iter().any(|o| o == id)) {
            continue;
        }
        let base = |status: &str, extra: Value| {
            let mut v = json!({"event": "case", "runner": runner, "case": id, "variant": a.variant, "status": status});
            if let (Some(m), Some(e)) = (v.as_object_mut(), extra.as_object()) {
                m.extend(e.clone());
            }
            v
        };
        let inp = Inputs { dev: &dev, dir: a.inputs.join(id) };
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build(case, &inp)));
        match built {
            Err(_) => emit(base("error", json!({"reason": "panic while building the case"}))),
            Ok(Err(why)) => emit(base("skipped", json!({"reason": why}))),
            Ok(Ok((run, note))) => {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if a.time {
                        bench(&dev, &run)
                    } else {
                        let outs = run();
                        dev.sync().unwrap();
                        write_outputs(&a.outputs.join(id), outs);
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
