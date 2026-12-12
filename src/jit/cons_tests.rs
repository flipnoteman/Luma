//! Tests of the table of equal operations (see `cons`): what an evaluated graph leaves in it.

use super::cost::CostModel;
use super::cons::CONS_RELEASE_MIN;
use crate::array::Array;
use crate::context::{Context, ContextOptions};
use crate::ops::eval_all;

fn ctx() -> Context {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    // No trace following: the operations made are the table's own business.
    ctx.jit().set_follow(false);
    ctx.set_assume_idle(true);
    ctx
}

/// A sum of `terms` products by distinct scalars: about twice that many nodes, none shared, no deeper than a few levels.
fn graph(x: &Array<f32>, terms: usize, salt: f32) -> Array<f32> {
    let mut level: Vec<Array<f32>> = (0..terms).map(|i| x * (1.5 + i as f32 * 1e-3 + salt)).collect();
    while level.len() > 1 {
        level = level.chunks(2).map(|pair| if let [a, b] = pair { a + b } else { pair[0].clone() }).collect();
    }
    level.remove(0)
}

/// The nodes of a graph that was evaluated are dead when the evaluation ends, and each keeps the memory of its node allocated for as long
/// as the table keeps its entry: the evaluation lets them go, in the call that made the graph, and not the next call that makes nodes
/// (a sweep of ten thousand entries is 0.3 ms, a first call of its own).
#[test]
fn the_dead_nodes_of_an_evaluated_graph_are_dropped_when_it_is_evaluated() {
    let ctx = ctx();
    let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
    let terms = 2 * CONS_RELEASE_MIN;
    let first = graph(&x, terms, 0.0);
    let (stored, _) = ctx.jit().cons_entries();
    assert!(stored >= terms, "the graph's operations are in the table: {stored}");
    eval_all(&[&first]).unwrap();
    let (stored, dead) = ctx.jit().cons_entries();
    assert_eq!(dead, 0, "dead entries left, of {stored}");
    assert!(stored < CONS_RELEASE_MIN, "{stored}");
    drop(first);
}

/// A graph that is dropped without being evaluated leaves its entries to the inserts that follow.
#[test]
fn the_dead_nodes_of_a_graph_that_was_not_evaluated_are_dropped_by_the_inserts_that_follow() {
    let ctx = ctx();
    let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
    drop(graph(&x, 2 * CONS_RELEASE_MIN, 0.0));
    let (_, dead) = ctx.jit().cons_entries();
    assert!(dead >= 2 * CONS_RELEASE_MIN, "{dead}");
    let next = graph(&x, 100, 0.25);
    let (stored, dead) = ctx.jit().cons_entries();
    assert_eq!(dead, 0, "dead entries left, of {stored}");
    assert!(stored < 2 * 100 + 64, "{stored}");
    drop(next);
}

/// Entries of nodes that are all pending are not what the early drop is for: building a big graph looks at the table's entries no more
/// than once the graph has doubled.
#[test]
fn a_graph_that_is_being_built_keeps_its_entries() {
    let ctx = ctx();
    let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
    let kept = graph(&x, 4 * CONS_RELEASE_MIN, 0.5);
    let (stored, dead) = ctx.jit().cons_entries();
    assert!(stored >= 4 * CONS_RELEASE_MIN && dead == 0, "{stored} {dead}");
    // Nothing of it is dead, so a sweep would drop nothing: and the operations are still found.
    let again = graph(&x, 4 * CONS_RELEASE_MIN, 0.5);
    let (stored_again, _) = ctx.jit().cons_entries();
    assert_eq!(stored_again, stored, "an equal graph shares every node of the first");
    drop((kept, again));
}
