// wgpu's handle types nest deeply; see tests/batching.rs.

//! `explain()` end to end on the default backend.

use crate::common::values;
use luma::*;

fn square(ctx: &Context, n: usize, seed: u64) -> Array<f32> {
    let a = Array::from_slice_on(ctx, &values(n * n, seed, -1.0, 1.0), [n, n]).unwrap();
    a.eval().unwrap();
    a
}

#[test]
fn explain_a_product_names_its_strategy_and_kernels() {
    let ctx = Context::new().unwrap();
    let n = 512;
    let (a, b) = (square(&ctx, n, 1), square(&ctx, n, 2));
    let (c, report) = ctx.explain(|| a.matmul(&b).clamp(-8.0, 8.0)).unwrap();
    let plan = report.choices.iter().find(|choice| choice.site == DecisionSite::MatmulPlan).unwrap_or_else(|| panic!("no MatmulPlan in\n{report}"));
    assert!(!plan.chosen.is_empty());
    assert!(report.kernels.iter().any(|k| k.op == "matmul"), "{report}");
    assert!(!report.kernels.is_empty());
    assert_eq!(report.measured, ctx.profiling_supported());
    if report.measured {
        assert!(report.gpu.is_some() && report.kernels.iter().any(|k| k.measured.is_some()), "{report}");
    }
    // The rejected candidates of a strategy choice carry an estimate or a reason.
    assert!(plan.rejected.iter().all(|r| r.est.is_some() || r.why.is_some()), "{report:#}");
    if ctx.backend() == BackendKind::Cuda {
        assert!(plan.rejected.iter().any(|r| r.est.is_some()), "{report:#}");
    }
    // The array is evaluated and correct.
    let direct = a.matmul(&b).clamp(-8.0, 8.0).to_vec().unwrap();
    assert_eq!(c.to_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn a_copied_transpose_is_recorded_and_a_stored_one_is_not() {
    let ctx = Context::new().unwrap();
    let n = 256;
    let (a, b) = (square(&ctx, n, 3), square(&ctx, n, 4));
    let hints = |make: &dyn Fn() -> Array<f32>| {
        ctx.record_decisions(true);
        make().eval().unwrap();
        let found: Vec<Hint> = ctx.take_decisions().into_iter().flat_map(|d| d.hints).collect();
        ctx.record_decisions(false);
        found
    };
    let stored = hints(&|| a.transpose().matmul(&b));
    assert!(!stored.iter().any(|h| matches!(h, Hint::TransposeCopy { .. })), "{stored:?}");
    let copied = hints(&|| a.flip(0).transpose().matmul(&b));
    if ctx.backend() != BackendKind::Wgpu {
        assert!(copied.iter().any(|h| matches!(h, Hint::TransposeCopy { .. })), "{copied:?}");
    }
}

#[test]
fn a_forbidden_rewrite_is_suggested_and_disappears_under_algebraic() {
    let n = 1024;
    // The product is made lazy at its call (`LUMA_FORCE=lazy:on`): a site that has not been probed yet launches its product at the call on
    // a backend where the lazy route costs a compile, and a launched product is no form for the rewrite to see, as outside `explain`.
    let run = |numerics: Numerics| {
        let ctx = Context::with_options(ContextOptions::from_env().numerics(numerics).force("lazy:on")).unwrap();
        let (a, b) = (square(&ctx, n, 5), square(&ctx, n, 6));
        let (_, report) = ctx.explain(|| a.matmul(&b).sum().eval().unwrap()).unwrap();
        report
    };
    let default = run(Numerics::default());
    let forbidden = default.suggestions.iter().find(|s| s.kind == SuggestionKind::ForbiddenRewrite).unwrap_or_else(|| panic!("{default}"));
    // The estimate is against the product that ran (priced by its kernel): it says the rewrite pays, and the measurement below agrees.
    assert!(forbidden.est_factor.is_some_and(|factor| factor > 1.0) && forbidden.est_gain.is_some_and(|gain| gain > std::time::Duration::ZERO), "{forbidden:?}");
    assert!(forbidden.how.contains("algebraic"));
    let algebraic = run(Numerics::algebraic());
    assert!(!algebraic.suggestions.iter().any(|s| s.kind == SuggestionKind::ForbiddenRewrite), "{algebraic}");
    // The rule the policy forbids is the one that ran.
    assert!(algebraic.choices.iter().any(|c| c.site == DecisionSite::Rewrite && c.chosen == "sum_of_product"), "{algebraic}");
    // And it is faster, as the suggestion said.
    if let (Some(before), Some(after)) = (default.gpu, algebraic.gpu) {
        assert!(after < before, "default {before:?}, algebraic {after:?}\n{default}\n{algebraic}");
    }
}

#[test]
fn explain_does_not_change_results_or_the_plan_cache() {
    let ctx = Context::new().unwrap();
    let n = 128;
    let a = square(&ctx, n, 7);
    let step = |u: &Array<f32>, t: usize| (u.matmul(&a) * (0.5 + 0.01 * t as f32)).clamp(-2.0, 2.0);
    let mut plain = a.clone();
    for t in 0..6 {
        plain = step(&plain, t);
    }
    let want = plain.to_vec().unwrap();
    let mut explained = a.clone();
    for t in 0..6 {
        let next = step(&explained, t);
        if t == 3 {
            next.explain().unwrap();
        }
        explained = next;
    }
    assert_eq!(explained.to_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn explain_cannot_nest_in_profile() {
    let ctx = Context::new().unwrap();
    if !ctx.profiling_supported() {
        return;
    }
    let (inner, _) = ctx.profile(|| ctx.explain(|| 1).map(|_| ())).unwrap();
    assert!(matches!(inner, Err(LumaError::Profiling(_))));
}

#[test]
fn explain_prints_the_report() {
    let ctx = Context::new().unwrap();
    let x = Array::from_slice_on(&ctx, &values(1 << 16, 8, 0.5, 2.0), 1 << 16).unwrap();
    let report = (&x * 2.0 + 1.0).sqrt().explain().unwrap();
    let text = format!("{report}");
    assert!(text.starts_with("explain: "), "{text}");
    assert!(text.contains("suggestions:") && text.contains("residency:"));
    assert!(format!("{report:#}").len() >= text.len());
}

#[test]
fn the_tier_one_shadow_pass_changes_nothing() {
    // `diag(a·b)` and `trace(a·b)` are exact rewrites at the default numerics (they run, they are not suggestions); explaining them
    // runs the shadow pass of tier 1 over every form and must leave the results as they are.
    let ctx = Context::new().unwrap();
    let n = 128;
    let (a, b) = (square(&ctx, n, 9), square(&ctx, n, 10));
    let want = a.matmul(&b).diag(0).sum().item().unwrap();
    let (got, report) = ctx.explain(|| a.matmul(&b).diag(0).sum().item()).unwrap();
    assert_eq!(got.unwrap().to_bits(), want.to_bits());
    assert!(report.suggestions.iter().all(|s| s.kind != SuggestionKind::ForbiddenRewrite), "{report}");
    assert!(!report.kernels.is_empty());
}
