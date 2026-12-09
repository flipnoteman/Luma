//! The row-resident kernel in the plan cache: its recorded step, the recording of a launch and the replay of a step (see [`super`], [`crate::jit::rownorm`]).

use super::*;

/// One row-resident kernel (see [`rownorm`]): the kernel with the shape it ran in, and where its buffers and scalars come from. Its outputs
/// are the stored values (output 0) and the values of each of its reductions, which the values that stand for them (`stages`) adopt, and
/// the nodes that read those finish with.
#[derive(Debug)]
pub(in crate::jit) struct RowStep {
    pub(super) launch: rownorm::Launch,
    /// The buffers of the kernel by kind: the arrays of every cell, the vectors of one value per column and those of one value per row.
    pub(super) rows: Vec<Input>,
    pub(super) columns: Vec<Input>,
    pub(super) vectors: Vec<Input>,
    /// The words of the uniform scalars, with those that come from scalars of the graph at 0.
    pub(super) scalars: Vec<u32>,
    /// (slot, class): the slots to fill with the value of scalar class `class` of the walk.
    pub(super) patches: Vec<(u32, u32)>,
    /// The nodes the kernel computed inside itself.
    pub(super) fused: Vec<u32>,
    /// The node of the walk whose value each reduction is, in the order of the outputs after the first.
    pub(super) stages: Vec<u32>,
    /// (output, node): the nodes the outputs became the results of, in the order the evaluation finished them.
    pub(super) done: Vec<(u32, u32)>,
}

impl Recorder {
    /// The step for a launch of the row-resident kernel of `plan`, or `Err` why it cannot be one.
    fn row_step(&mut self, plan: &rownorm::Plan, launch: &rownorm::Launch) -> Result<RowStep, &'static str> {
        let bind = |recorder: &Self, list: &[Arc<Storage>]| {
            list.iter()
                .map(|input| match (recorder.leaf_at.get(&input.id()), recorder.produced.get(&input.id())) {
                    (Some(&at), _) => Ok(Input::Leaf(at)),
                    (None, Some(&(step, out))) => Ok(Input::Out { step, out }),
                    (None, None) => Err("an input that is neither a buffer of the graph nor a result of the evaluation"),
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let buffers = plan.buffers();
        let rows = bind(self, buffers.rows)?;
        let columns = bind(self, buffers.columns)?;
        let vectors = bind(self, buffers.vectors)?;
        let tys = vec![ElemTy::F32; plan.scalars().len()];
        let (scalars, patches) = self.bind_scalars(plan.scalars(), &tys)?;
        let fused = plan.nodes().iter().map(|node| self.node_at.get(&node.id).copied().ok_or("a fused node outside the graph")).collect::<Result<Vec<_>, _>>()?;
        let stages = plan.values().map(|value| self.nodes.iter().position(|node| node.upgrade().is_some_and(|node| node.deferred_value().is_some_and(|deferred| Arc::ptr_eq(deferred, value)))).map(|at| at as u32).ok_or("a reduction outside the graph")).collect::<Result<Vec<_>, _>>()?;
        Ok(RowStep { launch: launch.clone(), rows, columns, vectors, scalars, patches, fused, stages, done: Vec::new() })
    }
}

/// Called by a row-resident launch (`rownorm::Plan::run`) once `plan`'s kernel ran (`launch`), before the values of its reductions are
/// adopted: a recording makes a step of it, which a replay runs again without planning. A trace being followed holds none.
#[inline(always)]
pub(in crate::jit) fn row_launched(plan: &rownorm::Plan, launch: &rownorm::Launch, out: &Storage, reds: &[Arc<Storage>]) {
    if RECORDING.with(Cell::get) & (WALKING | TAPING) != 0 {
        row_cold(plan, launch, out, reds);
    }
}

#[cold]
#[inline(never)]
fn row_cold(plan: &rownorm::Plan, launch: &rownorm::Launch, out: &Storage, reds: &[Arc<Storage>]) {
    taint_tape("a row-resident kernel");
    if !recording_has(WALKING) {
        return;
    }
    RECORDER.with_borrow_mut(|recorder| {
        let Some(recorder) = recorder.as_mut() else { return };
        if recorder.tainted.is_some() {
            return;
        }
        if recorder.tail.as_ref().is_some_and(|tail| tail.depth == recorder.frames.len()) {
            recorder.tainted = Some("a row-resident kernel among the separate passes of a product");
            return;
        }
        match recorder.row_step(plan, launch) {
            Ok(step) => {
                let at = recorder.steps.len() as u32;
                for &node in &step.fused {
                    recorder.fused_marks[node as usize] = true;
                }
                recorder.produced.insert(out.id(), (at, 0));
                for (k, red) in reds.iter().enumerate() {
                    recorder.produced.insert(red.id(), (at, k as u32 + 1));
                }
                recorder.steps.push(Step::Row(step));
            }
            Err(why) => recorder.tainted = Some(why),
        }
    });
}

/// Runs a row-resident kernel again over the buffers and scalars of this walk, and hands the values of its reductions to the values of
/// the walk that stand for them.
pub(super) fn replay_row(ctx: &Context, step: &RowStep, walk: &Walk, class_words: &[u32], outs: &mut Vec<Vec<Arc<Storage>>>) -> Result<(), ()> {
    // A tape that is being recorded cannot hold the kernel.
    taint_tape("a row-resident kernel");
    let bind = |inputs: &[Input]| -> Result<Vec<Arc<Storage>>, ()> {
        inputs
            .iter()
            .map(|input| match *input {
                Input::Leaf(at) => walk.leaves.get(at as usize).map(Arc::clone).ok_or(()),
                Input::Out { step, out } => outs.get(step as usize).and_then(|outputs| outputs.get(out as usize)).map(Arc::clone).ok_or(()),
                Input::Acc | Input::Tail { .. } => Err(()),
            })
            .collect()
    };
    let (rows, columns, vectors) = (bind(&step.rows)?, bind(&step.columns)?, bind(&step.vectors)?);
    let values = step
        .stages
        .iter()
        .map(|&at| walk.nodes.get(at as usize).and_then(|node| node.deferred_value()).filter(|value| value.is_unforced()).ok_or(()))
        .collect::<Result<Vec<_>, ()>>()?;
    let mut scalars = step.scalars.clone();
    for &(slot, class) in &step.patches {
        scalars[slot as usize] = class_words[class as usize];
    }
    for &at in &step.fused {
        walk.nodes[at as usize].fused.store(true, Ordering::Relaxed);
    }
    let (out, reds) = step.launch.run(ctx, rownorm::Buffers { rows: &rows, columns: &columns, vectors: &vectors }, &scalars).map_err(|_| ())?;
    let out = Arc::new(out);
    for (value, red) in values.into_iter().zip(&reds) {
        value.adopt(Arc::clone(red));
    }
    for &(output, at) in &step.done {
        if output == 0 {
            walk.nodes[at as usize].finish_shared(Arc::clone(&out));
        }
    }
    let mut outputs = Vec::with_capacity(1 + reds.len());
    outputs.push(out);
    outputs.extend(reds);
    outs.push(outputs);
    Ok(())
}
