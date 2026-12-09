//! The counters of the plan cache (hits, misses, records).

use super::*;
use crate::Counter;

fn heat_loop(ctx: &Context, steps: usize) {
    let mut u = A::from_slice_on(ctx, &data(W * H, 9), [W, H]).unwrap();
    for _ in 0..steps {
        u = heat(&u, 0.1);
        u.eval().unwrap();
    }
}

#[test]
fn plan_hits_misses_and_records_are_counted() {
    let ctx = ctx();
    ctx.set_counting(true);
    ctx.jit().set_plan_cache(true);
    heat_loop(&ctx, 12);
    let counts = ctx.counts();
    let stats = ctx.jit().plan_stats();
    assert!(stats.recorded >= 1 && stats.hits >= 8, "{stats:?}");
    assert_eq!(counts.get(Counter::PlanHit), stats.hits);
    assert_eq!(counts.get(Counter::PlanRecord), stats.recorded);
    assert!(counts.get(Counter::PlanMiss) >= 1, "the first evaluation found no plan");
}

#[test]
fn plan_counters_stay_zero_while_counting_is_off() {
    let ctx = ctx();
    ctx.jit().set_plan_cache(true);
    heat_loop(&ctx, 12);
    let counts = ctx.counts();
    assert_eq!([Counter::PlanHit, Counter::PlanMiss, Counter::PlanRecord].map(|c| counts.get(c)), [0; 3]);
}
