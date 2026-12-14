//! The reference verification harness against the real kernels: every variant of every unit the backend advertises passes (a harness
//! that rejects a good kernel would disable good variants), two runs are bit-identical, a broken run fails, and a verdict persists.

#![cfg(target_vendor = "apple")]

use luma_core::hal::verify::{Problem, UnitVerifier};
use luma_core::{Backend, GemmLanes, GemmOut, GemmSpec, GemmUnit};

const ORIENTATIONS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];
const ACC_BOUND: f32 = 16.0 / 16_777_216.0;

fn backend() -> Option<Box<dyn Backend>> {
    match luma_metal::open() {
        Ok(backend) if backend.gemm_ragged() => Some(backend),
        Ok(_) => {
            println!("SKIPPED: the device has no matrix units");
            None
        }
        Err(error) => {
            println!("SKIPPED: no Metal device ({error})");
            None
        }
    }
}

/// Runs the variant `spec` twice and checks it against the reference; returns the failure, if any.
fn check(backend: &dyn Backend, spec: &GemmSpec) -> Result<f32, String> {
    let problem = Problem::new(spec).ok_or("no problem for the unit")?;
    let first = problem.run(backend)?;
    let second = problem.run(backend)?;
    if first.iter().zip(&second).any(|(x, y)| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan())) {
        return Err("two runs differ".into());
    }
    let (ok, worst) = problem.judge(&first);
    if !ok {
        return Err(format!("outside the bound (largest relative error {worst})"));
    }
    Ok(worst)
}

#[test]
fn every_f32_variant_passes() {
    let Some(backend) = backend() else { return };
    let mut failures = Vec::new();
    let mut count = 0;
    let mut worst = 0f32;
    for &(rows, cols) in backend.gemm_tiles(GemmUnit::Fma) {
        for lanes in [GemmLanes::Vec4, GemmLanes::Vec4Tails, GemmLanes::Scalar] {
            for (lhs_t, rhs_t) in ORIENTATIONS {
                let spec = GemmSpec::new(rows, cols, lhs_t, rhs_t, GemmUnit::Fma).with_lanes(lanes);
                count += 1;
                match check(&*backend, &spec) {
                    Ok(error) => worst = worst.max(error),
                    Err(why) => failures.push(format!("{spec:?}: {why}")),
                }
            }
        }
    }
    println!("{count} f32 variants verified, largest relative error {worst:e}");
    assert!(count > 0 && worst < ACC_BOUND);
    assert!(failures.is_empty(), "{} of {count} failed:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_half_unit_variant_passes_its_verification() {
    let Some(backend) = backend() else { return };
    let mut failures = Vec::new();
    let mut count = 0;
    for unit in [GemmUnit::F16, GemmUnit::Bf16, GemmUnit::F16Operands, GemmUnit::Bf16Operands] {
        for &(rows, cols) in backend.gemm_tiles(unit) {
            for lanes in [GemmLanes::Vec4, GemmLanes::Vec4Tails] {
                for (lhs_t, rhs_t) in ORIENTATIONS {
                    for out in [GemmOut::F32, GemmOut::F16, GemmOut::Bf16] {
                        // A bf16 unit stores bf16, an f16 unit f16 (the other is not a combination the planner makes).
                        if (matches!(unit, GemmUnit::F16Operands | GemmUnit::Bf16Operands) && out != GemmOut::F32) || (unit == GemmUnit::F16 && out == GemmOut::Bf16) || (unit == GemmUnit::Bf16 && out == GemmOut::F16) {
                            continue;
                        }
                        let spec = GemmSpec::new(rows, cols, lhs_t, rhs_t, unit).with_lanes(lanes).with_out(out);
                        count += 1;
                        if let Err(why) = check(&*backend, &spec) {
                            failures.push(format!("{spec:?}: {why}"));
                        }
                    }
                }
            }
        }
    }
    println!("{count} half variants verified");
    assert!(count > 0);
    assert!(failures.is_empty(), "{} of {count} failed:\n{}", failures.len(), failures.join("\n"));
}

/// The cache directory is a process-wide environment variable: this test is alone in its binary's use of it.
#[test]
fn a_verdict_persists_and_a_broken_run_fails() {
    let dir = std::env::temp_dir().join(format!("luma-unit-verify-metal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // SAFETY: set before the backend opens, and before any thread of this process that reads it runs; the other tests of this binary
    // do not read the cache directory until they open the backend, which a process-wide device shares.
    unsafe { std::env::set_var("LUMA_CACHE_DIR", &dir) };
    let Some(backend) = backend() else { return };
    let spec = GemmSpec::new(64, 64, true, true, GemmUnit::Fma);
    let cold = UnitVerifier::new();
    let (verdict, waited) = cold.verdict(&*backend, &spec);
    assert!(verdict.ok, "{verdict:?}");
    assert!(waited.is_some());
    assert_eq!(cold.verdict(&*backend, &spec), (verdict, None));
    assert_eq!(UnitVerifier::new().known(&*backend, &spec), Some(verdict), "stored on disk");
    let broken = UnitVerifier::new();
    broken.set_tamper(Some(std::sync::Arc::new(|_, out: &mut [f32]| out.swap(400, 401))));
    let other = GemmSpec::new(64, 32, false, true, GemmUnit::F16).with_out(GemmOut::F16);
    assert!(!broken.verdict(&*backend, &other).0.ok);
    assert_eq!(UnitVerifier::new().known(&*backend, &other), None, "a tampered verdict is not kept");
    let _ = std::fs::remove_dir_all(&dir);
}
