//! Running a recorded structured step again (see [`super`]).

use super::*;

/// Runs the value of the node `step.at` again: the strategy that ran it, with the parameters it ran with and the programs it flattened,
/// over the buffers and scalars of this walk.
pub(super) fn replay_structured(ctx: &Context, step: &StructuredStep, walk: &Walk, class_words: &[u32], outs: &mut Vec<Vec<Arc<Storage>>>) -> Result<(), ()> {
    let node = walk.nodes.get(step.at as usize).ok_or(())?;
    let value = node.deferred_value().ok_or(())?;
    // A value recorded alone found no partners, and the key holds no value outside the graph; one recorded in a group runs it only with
    // the values it was recorded with (`replay_group`).
    if step.strategy.family() == FamilyTag::Reduce && step.members.is_empty() && ctx.jit().may_have_independent_partners(value) {
        return Err(());
    }
    let mut members = Vec::with_capacity(step.members.len());
    let mut expect = Vec::new();
    for &member in &step.members {
        let value_at = |at: u32| walk.nodes.get(at as usize).and_then(|node| node.deferred_value()).ok_or(());
        match member {
            Member::Node(at) => members.push(Arc::clone(value_at(at)?)),
            Member::Outside { like, sig } => {
                let like = value_at(like)?;
                if !like.is_axis() {
                    return Err(());
                }
                expect.push((members.len(), Arc::clone(like.operand()), sig));
            }
        }
    }
    // A group with values outside the graph runs with the ones the search finds now, if they are what was recorded (see `replayed_group`).
    let expect = if expect.is_empty() {
        None
    } else {
        let mut slots: Vec<Expect> = members.drain(..).map(Expect::Value).collect();
        for (position, operand, sig) in expect.into_iter().rev() {
            slots.insert(position, Expect::Outside { operand, sig });
        }
        Some(slots)
    };
    let mut prepared = Vec::with_capacity(step.prepared.len());
    for program in &step.prepared {
        let mut inputs = Vec::with_capacity(program.inputs.len());
        for input in &program.inputs {
            inputs.push(match *input {
                Input::Leaf(at) => Arc::clone(walk.leaves.get(at as usize).ok_or(())?),
                Input::Out { step, out } => Arc::clone(outs.get(step as usize).and_then(|outputs| outputs.get(out as usize)).ok_or(())?),
                Input::Acc | Input::Tail { .. } => return Err(()),
            });
        }
        let mut scalars = program.scalars.clone();
        for &(slot, class) in &program.patches {
            scalars[slot as usize] = class_words[class as usize];
        }
        let fused_nodes = program.fused.iter().map(|&at| Arc::clone(&walk.nodes[at as usize])).collect();
        prepared.push(Some(Fused { key: program.key.clone(), inputs, scalars, fused_nodes, instr_nodes: Vec::new(), sub_roots: Vec::new() }));
    }
    let tail = match &step.tail {
        Some(tail) => {
            let mut steps = Vec::with_capacity(tail.steps.len());
            for pass in &tail.steps {
                let mut inputs = Vec::with_capacity(pass.inputs.len());
                for input in &pass.inputs {
                    inputs.push(match *input {
                        Input::Leaf(at) => TailIn::Ready(Arc::clone(walk.leaves.get(at as usize).ok_or(())?)),
                        Input::Out { step, out } => TailIn::Ready(Arc::clone(outs.get(step as usize).and_then(|outputs| outputs.get(out as usize)).ok_or(())?)),
                        Input::Acc => TailIn::Acc,
                        Input::Tail { step, out } => TailIn::Pass(step, out),
                    });
                }
                let mut scalars = pass.scalars.clone();
                for &(slot, class) in &pass.patches {
                    scalars[slot as usize] = class_words[class as usize];
                }
                let fused = pass.fused.iter().map(|&at| Arc::clone(&walk.nodes[at as usize])).collect();
                steps.push(TailPass { key: pass.key.clone(), len: pass.len, inputs, scalars, fused });
            }
            Some(TailRun { steps, result: tail.result })
        }
        None => None,
    };
    let replaying = Replaying::begin(ReplayCmd { owner: Arc::as_ptr(value) as usize, strategy: step.strategy, params: step.params, prepared, next: 0, taken: false, nested: 0, diverged: false, tail, members, expect });
    let result = {
        let _computing = crate::jit::Computing::enter(node.id());
        value.record_once(ctx).clone()
    };
    let cmd = replaying.end().ok_or(())?;
    if cmd.diverged || !cmd.taken {
        return Err(());
    }
    let storage = result.map_err(|_| ())?;
    let mut outputs = Vec::with_capacity(1 + cmd.members.len());
    outputs.push(storage);
    if cmd.members.len() != step.members.len() {
        return Err(());
    }
    // The members hold the buffers of the group's kernel by now.
    for member in &cmd.members {
        match member.result_if_recorded() {
            Some(Ok(buffer)) => outputs.push(Arc::clone(buffer)),
            _ => return Err(()),
        }
    }
    for &(out, at) in &step.done {
        walk.nodes[at as usize].finish_shared(Arc::clone(outputs.get(out as usize).ok_or(())?));
    }
    outs.push(outputs);
    Ok(())
}
