//! The key of a graph holds the outcomes of the comparisons the planner makes with the counts of its nodes (see `jit::outcome`), not the
//! counts: graphs that differ only in how their nodes were made share a plan, graphs that a comparison tells apart do not.

use super::*;
use crate::jit::plancache::StatsSnapshot;
use crate::jit::{ALWAYS_STORED_NODES, MAX_DEPTH, Node, fusion_limit, outcome};

/// `n` steps over `x` in a chain, each with a scalar of its own, `sqrt`s first: a chain of `n` nodes whose weight is `n + 3 * sqrts`.
fn chain(x: &A, n: usize, sqrts: usize) -> A {
    (0..n).fold(x.clone(), |a, i| if i < sqrts { a.sqrt() } else { &a + (1.0 + i as f32) })
}

/// A chain of `n` nodes that weighs `WEIGHT` operations, whatever `n` is (one of those that make a whole number of `sqrt`s).
const WEIGHT: usize = 240;

fn weighted(x: &A, n: usize) -> A {
    assert!(n <= WEIGHT && (WEIGHT - n).is_multiple_of(3) && (WEIGHT - n) / 3 <= n, "no chain of {n} nodes weighs {WEIGHT}");
    let a = chain(x, n, (WEIGHT - n) / 3);
    assert_eq!(a.pending().unwrap().weight(), WEIGHT as f64, "the weight of a chain of {n}");
    a
}

/// A tree of `leaves` nodes that read `x` and the adds that join them: `2 * leaves - 1` nodes that need no more than one buffer.
fn tree(x: &A, leaves: usize) -> A {
    let mut row: Vec<A> = (0..leaves).map(|i| x * (1.5 + i as f32)).collect();
    while row.len() > 1 {
        row = row.chunks(2).map(|pair| if let [a, b] = pair { a + b } else { pair[0].clone() }).collect();
    }
    row.pop().unwrap()
}

fn x(ctx: &Context) -> A {
    A::from_slice_on(ctx, &data(W * H, 5).iter().map(|v| v.abs() + 0.5).collect::<Vec<_>>(), [W, H]).unwrap()
}

/// The array `e` evaluated after `&e + 1.0` was made: a pending node that reads one buffer and was made with the counts of `e`'s expression.
/// (`e` is read, not evaluated with `eval`: a step that reads what the call before it evaluated is a loop, which the graphs here are not.)
fn over_evaluated(e: &A) -> A {
    let y = e + 1.0;
    e.to_vec().unwrap();
    y
}

/// The plan-cache numbers of `count` graphs made one after the other (`make` gets the number of the graph) and evaluated, over a fresh context
/// (`limit`: inside a fusion limit of so many nodes).
fn run_graphs(count: usize, limit: Option<usize>, make: &dyn Fn(&Context, usize) -> A) -> StatsSnapshot {
    let ctx = ctx();
    ctx.jit().set_plan_cache(true);
    for k in 0..count {
        let graph = make(&ctx, k);
        match limit {
            Some(nodes) => fusion_limit(nodes, || graph.eval().unwrap()),
            None => graph.eval().unwrap(),
        }
    }
    let stats = ctx.jit().plan_stats();
    StatsSnapshot { hits: stats.hits, recorded: stats.recorded, uncacheable: stats.uncacheable }
}

fn size_of(a: &A) -> usize {
    a.pending().expect("pending").size()
}

#[test]
fn counts_tell_apart_what_a_comparison_tells_apart_and_nothing_else() {
    let limit = 16384;
    let of = |size, depth, shift| outcome::counts(size, depth, shift, limit);
    // One bit per comparison: the multi-reduction's, the always-stored size, the depth the nodes are cut at, a shifted expression.
    assert_ne!(of(16, 3, 0), of(17, 3, 0), "small");
    assert_ne!(of(ALWAYS_STORED_NODES - 1, 3, 0), of(ALWAYS_STORED_NODES, 3, 0), "always stored");
    assert_ne!(of(40, MAX_DEPTH - 1, 0), of(40, MAX_DEPTH, 0), "too deep");
    assert_ne!(of(40, 3, 0), of(40, 3, 1), "shifted");
    // Nothing else: the counts between the limits are not told apart.
    assert_eq!(of(17, 3, 0), of(ALWAYS_STORED_NODES - 1, MAX_DEPTH - 1, 0));
    assert_eq!(of(40, 0, 1), of(60, 7, 2));
    assert_eq!(of(1, 3, 0), of(16, 9, 0));
    assert_eq!(of(ALWAYS_STORED_NODES, 0, 0), of(limit / 3 - 1, MAX_DEPTH - 1, 0));
    // Near the limit of nodes a new operation could be cut on, the size decides.
    assert_ne!(of(limit / 3, 3, 0), of(limit / 3 + 1, 3, 0), "exact size near the limit");
}

#[test]
fn graphs_made_with_other_counts_share_a_plan() {
    // `y` reads the buffer of `e`, evaluated after `y` was made: the counts it was made with are those of `e`'s expression.
    let stats = run_graphs(3, None, &|ctx, k| over_evaluated(&weighted(&x(ctx), [60, 105, 240][k])));
    assert_eq!((stats.recorded, stats.hits), (1, 2), "{stats:?}");
}

#[test]
fn a_node_made_with_few_operations_is_another_plan_than_one_made_with_many() {
    let stats = run_graphs(2, None, &|ctx, k| {
        let y = over_evaluated(&chain(&x(ctx), [3, 60][k], 0));
        assert_eq!(outcome::small(size_of(&y)), k == 0);
        y
    });
    assert_eq!((stats.recorded, stats.hits), (2, 0), "{stats:?}");
}

#[test]
fn a_node_made_with_thousands_of_operations_is_another_plan() {
    let stats = run_graphs(2, None, &|ctx, k| {
        let x = x(ctx);
        let y = over_evaluated(&if k == 0 { weighted(&x, 60) } else { tree(&x, ALWAYS_STORED_NODES / 2 + 100) });
        assert_eq!(outcome::always_stored(size_of(&y)), k == 1);
        y
    });
    assert_eq!((stats.recorded, stats.hits), (2, 0), "{stats:?}");
}

#[test]
fn a_node_made_over_shifts_is_another_plan_than_one_made_over_none() {
    // Both read the buffer of an operand that was evaluated after them.
    let stats = run_graphs(2, None, &|ctx, k| {
        let x = x(ctx);
        let y = over_evaluated(&if k == 0 { chain(&x, 3, 0) } else { heat(&x, 0.1) });
        assert_eq!(y.pending().unwrap().shift_depth > 0, k == 1);
        y
    });
    assert_eq!((stats.recorded, stats.hits), (2, 0), "{stats:?}");
}

#[test]
fn the_exact_size_separates_graphs_near_the_limit_of_nodes_only() {
    let make = |ctx: &Context, k: usize| over_evaluated(&weighted(&x(ctx), [105, 240][k]));
    // A limit of 200 nodes: an operation made over a node of 67 operations or more could be cut by it.
    let near = run_graphs(2, Some(200), &make);
    assert_eq!((near.recorded, near.hits), (2, 0), "{near:?}");
    let far = run_graphs(2, None, &make);
    assert_eq!((far.recorded, far.hits), (1, 1), "{far:?}");
}

#[test]
fn a_held_node_counts_only_where_it_is_a_candidate_for_evaluating_alongside() {
    let ctx = ctx();
    let x = x(&ctx);
    let state = |node: &Node| outcome::state(node, 16384);
    let held = |a: &A, count: u32, fused: bool, shifted_reads: u32| {
        let node = a.pending().unwrap();
        node.handles.store(count, std::sync::atomic::Ordering::Relaxed);
        node.fused.store(fused, std::sync::atomic::Ordering::Relaxed);
        node.shifted_reads.store(shifted_reads, std::sync::atomic::Ordering::Relaxed);
        state(node)
    };
    let a = &x + 1.0;
    // Not computed inside another kernel, no shift reads it: an array that holds it makes the difference (one claim or two does not).
    assert_ne!(held(&a, 0, false, 0), held(&a, 1, false, 0), "held");
    assert_eq!(held(&a, 1, false, 0), held(&a, 2, false, 0), "how many arrays hold it");
    // Computed inside another kernel (a chain's nodes, held by the reductions that read them), read by shifts: no candidate.
    assert_eq!(held(&a, 0, true, 0), held(&a, 1, true, 0), "held, fused");
    assert_eq!(held(&a, 0, false, 3), held(&a, 1, false, 3), "held, read by shifts");
    // Fusing or not still tells the nodes apart.
    assert_ne!(held(&a, 0, false, 0), held(&a, 0, true, 0), "fused");
}

#[test]
fn an_array_that_holds_a_node_of_the_graph_is_another_plan() {
    // The second graph's middle node is held while the graph is evaluated.
    let held = std::cell::RefCell::new(Vec::new());
    let stats = run_graphs(2, None, &|ctx, k| {
        let x = x(ctx);
        let middle = &x + 1.0;
        let z = &middle * 2.0;
        if k == 1 {
            held.borrow_mut().push(middle);
        }
        z
    });
    assert_eq!((stats.recorded, stats.hits), (2, 0), "{stats:?}");
}

/// One head of attention, as the `ml/attention` rows run it: `softmax(Q K^T * scale) V` over `[d, T]` matrices.
fn attention(q: &A, k: &A, v: &A, scale: f32) -> A {
    let s = &q.matmul(&k.transpose()) * scale;
    let e = (&s - &s.max_axis(0)).exp();
    let p = &e / &e.sum_axis(0);
    p.matmul(v)
}

#[test]
fn the_second_call_of_an_attention_replays_the_plan_the_first_recorded() {
    const T: usize = 128;
    const D: usize = 32;
    for ctx in [ctx(), lazy_ctx()] {
        ctx.jit().set_plan_cache(true);
        let make = |seed| A::from_slice_on(&ctx, &data(T * D, seed), [D, T]).unwrap();
        let (q, k, v) = (make(1), make(2), make(3));
        let run = || attention(&q, &k, &v, 1.0 / (D as f32).sqrt());
        // The verification call reads the result; the timed call after it only evaluates.
        let first = run().to_vec().unwrap();
        let after_first = ctx.jit().plan_stats();
        let second = run();
        second.eval().unwrap();
        let after_second = ctx.jit().plan_stats();
        assert_eq!(bits(&second.to_vec().unwrap()), bits(&first));
        assert_eq!(after_second.recorded, after_first.recorded, "the second call recorded a plan again: {after_first:?} -> {after_second:?}");
        assert!(after_second.hits > after_first.hits || after_first.recorded == 0, "{after_first:?} -> {after_second:?}");
    }
}

/// `chains` chains of 100 clamps (two scalars each, every one of its own) over `x`, added up.
fn clamped(x: &A, chains: usize) -> A {
    let mut next = 0.0f32;
    let mut parts: Vec<A> = (0..chains)
        .map(|_| {
            (0..100).fold(x.clone(), |a, _| {
                next += 1.0;
                a.clamp(-1000.0 - next, 1000.0 + next)
            })
        })
        .collect();
    while parts.len() > 1 {
        parts = parts.chunks(2).map(|pair| if let [a, b] = pair { a + b } else { pair[0].clone() }).collect();
    }
    parts.pop().unwrap()
}

#[test]
fn a_program_cut_on_more_scalars_than_a_uniform_holds_is_never_replayed() {
    let ctx = ctx();
    let words = usize::try_from(ctx.max_uniform_bytes() / 4).unwrap();
    let over = words / 200 + 8;
    // Under the limit the same structure is recorded once and replayed; over it, the evaluation cuts an operand by the sizes of the
    // operands, which graphs of one key differ in, so it is no plan.
    for (chains, planned) in [(over / 2, true), (over, false)] {
        ctx.jit().set_plan_cache(true);
        let before = ctx.jit().plan_stats();
        let mut results = Vec::new();
        for _ in 0..3 {
            let y = clamped(&x(&ctx), chains);
            y.eval().unwrap();
            results.push(bits(&y.to_vec().unwrap()));
        }
        let after = ctx.jit().plan_stats();
        assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
        let (recorded, hits) = (after.recorded - before.recorded, after.hits - before.hits);
        assert_eq!((recorded > 0 && hits > 0), planned, "{chains} chains: {before:?} -> {after:?}");
    }
}
