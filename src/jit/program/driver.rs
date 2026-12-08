//! The entry points of the flattening: the passes that decide what is stored and the emission of the program, and the flattening of a traced step.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::array::{Failure, Storage};
use crate::error::LumaError;
use crate::profile::SplitReason;

use crate::jit::inline::Judgement;
use crate::jit::launch::force_group;
use crate::jit::{
    Args, ElemTy, Flattening, Node, OpKind, ShiftKind,
};

use super::instr::{Ref, Tail};
use super::key::Fused;
use super::graph::{Graph, NONE};
use super::flatten::{Flattener, Record};
use super::plain::{evaluation_fits, flatten_plain, force_alone, is_alone, note_shared, outermost, with_read_below, with_siblings};
use super::recipe::Recipe;
#[cfg(any(test, debug_assertions))]
use super::recipe::verify_recipe;

/// Flattens the expressions of `roots` (each with its operands) into one program computing all
/// of them; a root that another root uses is computed once. Returns the program with the
/// instruction of every root, in order.
///
/// A pending node that other pending operations (outside these expressions) also use is
/// evaluated first instead of being recomputed by each of them; shared nodes *within* them are
/// one instruction.
pub(in crate::jit) fn flatten(roots: &[(Arc<Node>, Args)], tail: Tail) -> Result<Fused, Failure> {
    flatten_inner(roots, tail, &[])
}

pub(in crate::jit) fn flatten_stencil(
    node: &Arc<Node>,
    args: Args,
    probe_id: u64,
) -> Result<Fused, Failure> {
    flatten_inner(&[(Arc::clone(node), args)], Tail::Store, &[probe_id])
}

/// [`flatten_once`], then what a program that reads sub-programs needs to run: they only run on
/// arrays that fit one buffer (`launch::plan_shifts`), and a kernel that reads them through views
/// must not grow past what [`Tuning::max_inlined`](crate::tuning::Tuning) allows once they are
/// written out at every index they are read at (see `inline`). Otherwise the sub-programs'
/// nodes are evaluated and the expressions flattened again, which reads them as buffers; every
/// round evaluates a node that was pending, so it ends.
pub(in crate::jit) fn flatten_inner(
    roots: &[(Arc<Node>, Args)],
    tail: Tail,
    probes: &[u64],
) -> Result<Fused, Failure> {
    let mut fused = flatten_unpacked(roots, tail, probes)?;
    // What the traces of loops and stencils flatten keeps the arrays it reads as they are.
    if probes.is_empty()
        && let Some((first, _)) = roots.first()
    {
        crate::jit::pack::read_packs(first.context().jit(), &mut fused);
    }
    Ok(fused)
}

/// [`flatten_inner`] before the windows of packs are read through their packs.
fn flatten_unpacked(
    roots: &[(Arc<Node>, Args)],
    tail: Tail,
    probes: &[u64],
) -> Result<Fused, Failure> {
    let flattening = Flattening::enter(roots.iter().map(|(root, _)| Arc::as_ptr(root)));
    loop {
        let mut fused = flatten_once(roots, tail, probes)?;
        if let Some((first, _)) = roots.first() {
            first.context().jit().intern(&mut fused.key);
        }
        let Some((first, _)) = roots.first().filter(|_| probes.is_empty() && !fused.key.subs.is_empty()) else {
            return Ok(fused);
        };
        let ctx = first.context();
        let jit = ctx.jit();
        // Arrays split over several buffers: the sub-programs cannot run in a kernel over them.
        let splits = roots.iter().any(|(root, _)| root.len() as u64 * root.op().out_ty().stride() > ctx.segment_bytes())
            || fused.inputs.iter().any(|input| input.segments() > 1)
                && fused.key.instrs.iter().chain(fused.key.subs.iter().flatten()).any(|instr| {
                    matches!(instr.op.kind, OpKind::Shift(_))
                        && matches!(instr.args[0], Ref::Input(k) if fused.inputs.get(k as usize).is_some_and(|input| input.segments() > 1))
                });
        if splits {
            let sub_roots = fused.sub_roots.clone();
            drop(fused);
            force_group(&sub_roots)?;
            continue;
        }
        if fused.key.inlines() {
            let judgement = jit.judgement(ctx, &fused.key, first.len(), first.name, first.location);
            match &*judgement {
                Judgement::Materialise { subs, reason } => {
                    jit.note_cut(first.name, first.location, *reason);
                    let nodes: Vec<Arc<Node>> = subs.iter().filter_map(|&sub| fused.sub_roots.get(sub as usize).cloned()).collect();
                    drop(fused);
                    // A cut forced by the instruction cap takes along the live arrays that
                    // share work with the expression; one the cost model chose is priced as
                    // that expression alone, recomputing what it shares with the rest. Inside
                    // the evaluation of a part of another expression (an expression that is
                    // cut again on the way down) nothing is taken along: the arrays that share
                    // work with it include everything built on top of the expression being
                    // evaluated, and evaluating those first evaluates the program in pieces,
                    // each of which is cut again.
                    let forced = matches!(reason, SplitReason::Inlined { .. }) && !flattening.nested();
                    match nodes.as_slice() {
                        [] => {}
                        [node] if !forced => force_alone(node)?,
                        [node] => {
                            jit.evaluate_alongside(Arc::clone(node));
                            if let Err(error) = node.force() {
                                return Err(Failure::Inherited(Arc::clone(error)));
                            }
                        }
                        [first_node, ..] => {
                            if forced {
                                jit.evaluate_alongside(Arc::clone(first_node));
                            }
                            force_group(&nodes)?;
                        }
                    }
                    continue;
                }
                Judgement::Run { staging } => fused.key.staging = staging.clone(),
            }
        }
        return Ok(fused);
    }
}

/// Flattens `roots` once (see [`flatten`]).
fn flatten_once(
    roots: &[(Arc<Node>, Args)],
    tail: Tail,
    probes: &[u64],
) -> Result<Fused, Failure> {
    if let [(root, args)] = roots
        && probes.is_empty()
        && root.shift_depth() == 0
        && let Some(fused) = flatten_plain(root, args, tail)?
    {
        return Ok(fused);
    }
    let jit = roots.first().map(|(root, _)| root.context().jit());
    let (graph, root_at, passes, signature) = loop {
        // Every pending node below the roots is read once, here: the walks below only follow
        // indices (see [`Graph`]).
        let mut graph = Graph::new(roots.iter().map(|(root, _)| root), false, Vec::new(), probes);
        let added: Vec<(u32, bool)> = roots.iter().map(|(root, args)| graph.add_root(root, args.clone())).collect();
        for &(at, new) in &added {
            if new {
                graph.link_root(at)?;
            }
        }
        let root_at: Vec<u32> = added.iter().map(|&(at, _)| at).collect();
        let n = graph.items.len();
        // Something is shared with another operation only if a node has a reader outside the
        // program and its sub-programs, which are the nodes of the graph. Most nodes have all their
        // readers there, which counting tells without looking at them; only if one may not, the
        // nodes of each program are told apart (below).
        let alone = matches!(roots, [(root, _)] if is_alone(root));
        let root_count = root_at.iter().copied().max().map_or(0, |last| last as usize + 1);
        let mut readers = vec![0u32; n];
        for item in &graph.items {
            for (slot, &kid) in item.kids.iter().enumerate() {
                if kid != NONE && !item.kids[..slot].contains(&kid) {
                    readers[kid as usize] += 1;
                }
            }
        }
        let by_address_map = std::cell::OnceCell::new();
        let by_address = || by_address_map.get_or_init(|| graph.by_address());
        let in_graph = |ptr: *const Node| by_address().contains_key(&ptr);
        let may_share = graph.items.iter().enumerate().skip(root_count).any(|(at, item)| {
            let node = &item.node;
            (node.requested.load(Ordering::Relaxed) && node.is_pending())
                || (!alone && node.consumers.load(Ordering::Relaxed) > readers[at] && crate::jit::worth_storing(node) && node.has_consumer_outside(in_graph))
        });
        if !may_share {
            // The program of a graph of the same shape as one flattened before is that program
            // over the buffers and scalars of this one.
            let signature = jit.and_then(|_| graph.signature(&root_at, tail));
            if let (Some(jit), Some(signature)) = (jit, &signature)
                && let Some(fused) = jit.recipe(signature, &graph).and_then(|recipe| recipe.instantiate(&graph, tail))
            {
                #[cfg(any(test, debug_assertions))]
                verify_recipe(&graph, &root_at, tail, &fused)?;
                return Ok(fused);
            }
            let passes = graph.passes(&root_at);
            break (graph, root_at, passes, signature);
        }
        let passes = graph.passes(&root_at);
        let mut sub_members = Vec::new();
        // Only expressions read through shifts add to what was seen.
        let mut with_subs: Option<Vec<bool>> = None;
        for &at in &passes.members {
            let kid = graph.items[at as usize].source();
            if kid != NONE {
                let all_seen = with_subs.get_or_insert_with(|| passes.seen.clone());
                graph.collect(kid, &mut sub_members, all_seen);
            }
        }
        // The shifted members are in `seen` already, so their expressions are collected here.
        for &at in &passes.targets {
            let all_seen = with_subs.get_or_insert_with(|| passes.seen.clone());
            graph.collect_kids(at, false, &mut sub_members, all_seen);
            sub_members.push(at);
        }
        // Sub-programs read further sub-programs through shifts of their own: those expressions
        // are part of the kernel too, and nothing in them is read from outside it.
        let mut next = 0;
        while let Some(&at) = sub_members.get(next) {
            next += 1;
            let kid = graph.items[at as usize].source();
            if kid != NONE {
                let all_seen = with_subs.get_or_insert_with(|| passes.seen.clone());
                graph.collect(kid, &mut sub_members, all_seen);
            }
        }
        let all_seen = with_subs.as_ref().unwrap_or(&passes.seen);
        let inside = |ptr: *const Node| by_address().get(&ptr).is_some_and(|&at| all_seen[at as usize]);
        let is_root = |at: u32| root_at.contains(&at);
        // A node that `eval` asked for (and whose evaluation was postponed) is computed on its
        // own once anyway: read inside a sub-program, it would be recomputed at every instance.
        let requested = |at: u32| {
            let node = &graph.items[at as usize].node;
            node.requested.load(Ordering::Relaxed) && node.is_pending()
        };
        let extents = std::cell::OnceCell::new();
        let read_outside: Vec<u32> = passes
            .members
            .iter()
            .chain(&sub_members)
            .copied()
            .filter(|&at| {
                let node = &graph.items[at as usize].node;
                let extent = || extents.get_or_init(|| graph.read_extents())[at as usize];
                !alone && !is_root(at) && crate::jit::worth_storing_over(node, node.weight(), extent()) && node.has_consumer_outside(inside)
            })
            .collect();
        let shared: Vec<Arc<Node>> = graph
            .to_store(&read_outside)
            .into_iter()
            .chain(sub_members.iter().copied().filter(|&at| !is_root(at) && requested(at)))
            .map(|at| Arc::clone(&graph.items[at as usize].node))
            .collect();
        if shared.is_empty() {
            break (graph, root_at, passes, None);
        }
        let shared = outermost(shared);
        if shared.iter().any(|node| probes.iter().any(|&id| node.depends_on(id))) {
            return Err(Failure::New(LumaError::Gpu("stencil probe shared outside step".into())));
        }
        if !evaluation_fits(roots.iter().map(|(root, args)| (root, args)), &shared) {
            break (graph, root_at, passes, None);
        }
        let candidates = passes.members.iter().chain(&sub_members).filter(|&&at| !is_root(at)).map(|&at| &graph.items[at as usize].node);
        // Requested nodes are cut too, but only the ones that pending operations outside the
        // kernel read are shared.
        if let Some((root, _)) = roots.first() {
            let read_outside: Vec<Arc<Node>> = shared.iter().filter(|node| node.has_consumer_outside(inside)).cloned().collect();
            note_shared(root, &read_outside);
        }
        let forced = with_read_below(with_siblings(shared, candidates.clone(), inside), candidates);
        force_group(&forced)?;
    };

    let (mut fused, recorded) = emit_program(&graph, &root_at, &passes.members, passes.shifted, tail, signature.is_some())?;
    if let (Some(jit), Some(signature), Some(recorded)) = (jit, signature, recorded)
        && !recorded.record.impure
    {
        // The recipe keeps the program every equal one shares (see `JitState::intern`).
        jit.intern(&mut fused.key);
        if let Some(recipe) = Recipe::new(signature, &graph, &fused, recorded) {
            jit.keep_recipe(recipe);
        }
    }
    Ok(fused)
}

/// What [`emit_program`] noted besides the program.
pub(super) struct Recorded {
    pub(super) record: Record,
    /// The items whose nodes are computed inside the program, the one each main instruction
    /// computes (`NONE`: none), and the one each sub-program computes.
    pub(super) fused_items: Vec<u32>,
    pub(super) instr_items: Vec<u32>,
    pub(super) sub_root_items: Vec<u32>,
}

/// The program of `members` (the main program) and of the sub-programs they read, over the items
/// of `graph`; `record` notes where its buffers and scalars come from.
pub(super) fn emit_program(
    graph: &Graph,
    root_at: &[u32],
    members: &[u32],
    shifted: Vec<(u32, ShiftKind)>,
    tail: Tail,
    record: bool,
) -> Result<(Fused, Option<Recorded>), Failure> {
    let mut flattener = Flattener::default();
    if record {
        flattener.record = Some(Record::default());
    }
    flattener.begin(graph.items.len());
    for (at, kind) in shifted {
        flattener.shifted[at as usize] = Some(kind);
    }
    flattener.instrs.reserve(members.len());
    let mut member_at = Vec::with_capacity(members.len());
    for &at in members {
        let value = flattener.emit(graph, at)?;
        flattener.mark(at, value);
        member_at.push(value);
    }
    let mut instr_items = vec![NONE; flattener.instrs.len()];
    for (&at, value) in members.iter().zip(&member_at) {
        if let Ref::Tmp(k) = value
            && let Some(slot) = instr_items.get_mut(*k as usize)
        {
            *slot = at;
        }
    }
    let mut outputs = Vec::with_capacity(root_at.len());
    for &at in root_at {
        match flattener.emitted.get(at as usize) {
            Some(Ref::Tmp(value)) => outputs.push(*value),
            _ => return Err(Failure::New(LumaError::Gpu("fused root without an instruction".into()))),
        }
    }
    let mut fused_items = std::mem::take(&mut flattener.fused_items);
    for &at in members {
        if !root_at.contains(&at) || tail.consumes_roots() {
            fused_items.push(at);
        }
    }
    let sub_root_items = std::mem::take(&mut flattener.sub_root_items);
    let node = |at: u32| Arc::clone(&graph.items[at as usize].node);
    flattener.fused_nodes = fused_items.iter().map(|&at| node(at)).collect();
    flattener.sub_roots = sub_root_items.iter().map(|&at| node(at)).collect();
    flattener.instr_nodes = instr_items.iter().map(|&at| (at != NONE).then(|| node(at))).collect();
    let record = flattener.record.take();
    let fused = flattener.finish(tail, outputs);
    Ok((fused, record.map(|record| Recorded { record, fused_items, instr_items, sub_root_items })))
}

/// What a traced step reads as state `j`: a pending node (matched by address) or a buffer.
pub(crate) enum StateRef {
    Node(Arc<Node>),
    Buffer(Arc<Storage>),
}

/// A step program computing `roots` from `states`; inputs `0..states.len()` are the states.
pub(in crate::jit) struct Traced {
    pub(in crate::jit) fused: Fused,
    /// The node whose value instruction `k` computes, roots included. Callers that keep a traced
    /// step use it to find the nodes of its instructions.
    pub(in crate::jit) members: Vec<Option<Arc<Node>>>,
}

/// Flattens the expressions of `roots` as a function of `states` without evaluating or
/// otherwise changing any node, for finding out whether a step repeats. A pending state is
/// a boundary: the walk stops there and its uses read input `j`, shifts included. `None` if the
/// expressions cannot be traced that way: they read an unevaluated node that is not a state
/// (shifted ones included), share a node with an operation outside them, have a failed node, a
/// root twice or a root that is a state, or leave a state unread.
pub(in crate::jit) fn flatten_step(roots: &[Arc<Node>], states: &[StateRef], tail: Tail) -> Option<Traced> {
    let ctx = roots.first()?.context();
    let mut flat = Flattener { trace: true, ..Flattener::default() };
    for (j, state) in states.iter().enumerate() {
        let (storage, node) = match state {
            StateRef::Buffer(storage) => (Arc::clone(storage), None),
            StateRef::Node(node) => match node.result.get() {
                Some(Ok(storage)) => (Arc::clone(storage), Some(node)),
                Some(Err(_)) => return None,
                // Nothing is allocated for it unless something pins it.
                None => (Arc::new(Storage::new(ctx, node.len(), ElemTy::F32.layout())), Some(node)),
            },
        };
        let at = flat.input(&storage, ElemTy::F32);
        if at != Ref::Input(u32::try_from(j).ok()?) {
            return None;
        }
        if let Some(node) = node {
            flat.boundary.push((Arc::as_ptr(node), at));
        }
    }
    if roots.iter().enumerate().any(|(i, root)| {
        flat.is_boundary(Arc::as_ptr(root)) || roots[..i].iter().any(|other| Arc::ptr_eq(other, root))
    }) {
        return None;
    }

    let mut graph = Graph::new(roots.iter(), true, flat.boundary.iter().map(|&(ptr, _)| ptr).collect(), &[]);
    let mut root_at = Vec::with_capacity(roots.len());
    for root in roots {
        if !root.is_pending() {
            return None;
        }
        root_at.push(graph.add_root(root, root.operands()?).0);
    }
    for &at in &root_at {
        graph.link_root(at).ok()?;
    }
    let n = graph.items.len();
    let mut members = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for &at in &root_at {
        graph.collect_kids(at, true, &mut members, &mut seen);
    }
    for &at in &root_at {
        if !seen[at as usize] {
            seen[at as usize] = true;
            members.push(at);
        }
    }
    let by_address_map = std::cell::OnceCell::new();
    let inside = |ptr: *const Node| {
        flat.is_boundary(ptr) || by_address_map.get_or_init(|| graph.by_address()).get(&ptr).is_some_and(|&at| seen[at as usize])
    };
    if members.iter().any(|&at| !root_at.contains(&at) && graph.items[at as usize].node.has_consumer_outside(inside)) {
        return None;
    }

    let mut nodes = Vec::with_capacity(members.len());
    flat.begin(n);
    flat.instrs.reserve(members.len());
    for &at in &members {
        let value = flat.emit(&graph, at).ok()?;
        flat.mark(at, value);
        nodes.push(Some(Arc::clone(&graph.items[at as usize].node)));
    }
    let mut outputs = Vec::with_capacity(roots.len());
    for &at in &root_at {
        match flat.emitted.get(at as usize) {
            Some(Ref::Tmp(value)) => outputs.push(*value),
            _ => return None,
        }
    }
    let read = |j: usize| flat.instrs.iter().any(|instr| instr.args.contains(&Ref::Input(j as u32)));
    if !(0..states.len()).all(read) {
        return None;
    }
    let fused = flat.finish(tail, outputs);
    // Traced steps are for the 4-byte machinery (loops, speculation, stencils).
    fused.key.plain_words().then_some(Traced { fused, members: nodes })
}

/// Whether `a` and `b` are the same step: the same program with the same scalar values and the
/// same buffers behind every input after the first `states` (which are the states).
pub(in crate::jit) fn same_program(a: &Fused, b: &Fused, states: usize) -> bool {
    a.key == b.key
        && a.scalars == b.scalars
        && a.inputs.len() == b.inputs.len()
        && a.inputs.iter().zip(&b.inputs).skip(states).all(|(x, y)| Arc::ptr_eq(x, y))
}
