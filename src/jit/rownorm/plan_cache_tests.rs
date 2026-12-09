//! The plan cache with row-resident kernels in the steps (see [`super`]).

use crate::context::{Context, ContextOptions};
use crate::jit::cost::CostModel;
use crate::jit::plancache_tests::{bits, data, A};
use crate::ops::eval_all;

/// A context where reduce-then-broadcast chains run as row-resident kernels (see `jit::rownorm`).
fn rownorm_ctx() -> Context {
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.rownorm = crate::tuning::RowNormMode::Force;
        tuning.reduce_multi_after = 0;
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

/// `steps` eager steps of a softmax with a temperature that changes every step, followed by a layer norm of its values, over a state
/// that each step makes from the last; the bits of the state after every step and, with `hold`, of the row maxima the step kept an array of.
fn rownorm_run(ctx: &Context, steps: usize, hold: bool) -> Vec<Vec<u32>> {
    let (n, rows) = (37, 11);
    let mut x = A::from_slice_on(ctx, &data(n * rows, 3), [n, rows]).unwrap();
    let mut seen = Vec::new();
    for t in 0..steps {
        let scaled = &x * (0.5 + 0.1 * t as f32);
        let max = scaled.max_axis(0);
        let e = (&scaled - &max).exp();
        let p = &e / &e.sum_axis(0);
        let normed = (&p - &p.mean_axis(0)) / &(p.var_axis(0) + 1e-5f32).sqrt();
        let next = &(&normed * 0.25f32) + &(&p * 4.0f32);
        eval_all(&[&p]).unwrap();
        eval_all(&[&next]).unwrap();
        seen.push(bits(&p.to_vec().unwrap()));
        seen.push(bits(&next.to_vec().unwrap()));
        if hold {
            seen.push(bits(&max.to_vec().unwrap()));
        }
        x = next;
    }
    seen
}

#[test]
fn a_step_with_row_resident_chains_replays_its_plan() {
    for hold in [false, true] {
        let ctx = rownorm_ctx();
        ctx.set_counting(true);
        let kernels = || ctx.jit().rownorm.launches();
        ctx.jit().set_plan_cache(false);
        let before = kernels();
        let want = rownorm_run(&ctx, 8, hold);
        let uncached = kernels() - before;
        assert!(uncached >= 8, "the steps run row-resident kernels ({uncached})");
        ctx.jit().set_plan_cache(true);
        let (hits, stats, before) = (ctx.counts().get(crate::Counter::PlanHit), ctx.jit().plan_stats(), kernels());
        let got = rownorm_run(&ctx, 8, hold);
        assert_eq!(got, want, "replayed steps are bit-identical (hold {hold})");
        assert_eq!(kernels() - before, uncached, "a replay launches the kernels the evaluation did (hold {hold})");
        let after = ctx.jit().plan_stats();
        assert!(ctx.counts().get(crate::Counter::PlanHit) > hits, "the plan of a step with a row-resident kernel was replayed (hold {hold}): {after:?}");
        assert_eq!(after.uncacheable, stats.uncacheable, "no structure with a row-resident kernel is left uncacheable (hold {hold})");
    }
}
