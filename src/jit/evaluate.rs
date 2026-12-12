//! Evaluating pending nodes.

use super::*;


impl JitState {
    /// Evaluates every lazy array that is still alive, newest first (an expression is looked at
    /// before the operands it fused, which usually died with it). Arrays of the same length are
    /// computed together, as many per kernel as the bindings allow: inputs they share are read
    /// once, and one of them that another uses is computed once.
    pub(crate) fn request(&self, node: &Arc<Node>) {
        if node.requested.swap(true, Ordering::Relaxed) {
            return;
        }
        let mut requested = lock(&self.requested);
        if requested.nodes.len() >= requested.prune_at.max(REQUESTED_PRUNE_AT) {
            requested.nodes.retain(|weak| weak.upgrade().is_some_and(|node| node.is_pending()));
            requested.prune_at = requested.nodes.len().saturating_mul(2);
        }
        requested.nodes.push(Arc::downgrade(node));
    }

    /// Takes the requested nodes that read node `id` out of the list, for a lazy product being recorded: it asks for the expressions
    /// waiting to be evaluated, and one that reads the product would wait for it forever. [`JitState::release_requested`] puts them back.
    pub(crate) fn hold_requested_reading(&self, id: u64) -> Vec<Weak<Node>> {
        let mut requested = lock(&self.requested);
        if requested.nodes.is_empty() {
            return Vec::new();
        }
        let (held, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut requested.nodes).into_iter().partition(|weak| weak.upgrade().is_some_and(|node| node.thread == current_thread() && node.below_contains(id)));
        requested.nodes = kept;
        held
    }

    /// Puts back what [`JitState::hold_requested_reading`] took.
    pub(crate) fn release_requested(&self, held: Vec<Weak<Node>>) {
        if !held.is_empty() {
            lock(&self.requested).nodes.extend(held);
        }
    }

    /// Whether one of the newest requested nodes reads other expressions through views and
    /// depends on a requested node that is still pending: a stencil step whose input is the
    /// postponed result of the step before. Postponing such steps chains them into one expression
    /// (the stencil recomputes its input at every index it reads), so they are computed as they
    /// are requested.
    pub(crate) fn requested_stencil_chain(&self) -> bool {
        const NEWEST: usize = 8;
        let requested = lock(&self.requested);
        let pending = |weak: &Weak<Node>| weak.upgrade().filter(|node| node.is_pending());
        requested.nodes.iter().rev().take(NEWEST).filter_map(pending).filter(|node| node.shift_depth() > 0).any(|node| {
            requested.nodes.iter().filter_map(pending).any(|other| !Arc::ptr_eq(&node, &other) && node.below_contains(other.id))
        })
    }

    /// Computes the requested nodes that are still alive and were created by this thread, those
    /// of one length together in multi-output kernels. What other threads requested stays
    /// requested: they are building and flattening those expressions right now, and a recording
    /// they may have under way must not be fed with launches of another thread (see
    /// [`Node::thread`]).
    pub(crate) fn evaluate_requested(&self) {
        let me = current_thread();
        // The list keeps what other threads requested, and goes back with its capacity (the next request does not allocate it again).
        let mut list = std::mem::take(&mut lock(&self.requested).nodes);
        let mut pending: Vec<Arc<Node>> = Vec::with_capacity(list.len());
        list.retain(|weak| {
            let Some(node) = weak.upgrade() else { return false };
            if node.thread != me {
                return true;
            }
            node.requested.store(false, Ordering::Relaxed);
            if node.is_pending() && node.special.load(Ordering::Relaxed) & SPECIAL_CONCAT != 0 {
                stack::convert_concat(&node);
            }
            if node.is_pending() {
                if node.epilogue().is_some() {
                    structured::lazy::convert(&node);
                }
                pending.push(node);
            }
            false
        });
        {
            let mut requested = lock(&self.requested);
            if requested.nodes.is_empty() {
                requested.nodes = list;
            } else {
                requested.nodes.append(&mut list);
            }
        }
        plancache::evaluate(self, pending, |pending| self.evaluate_pending(pending));
        self.cons_release();
    }

    /// Computes `pending` (pending nodes of this thread), those of one length together.
    fn evaluate_pending(&self, mut pending: Vec<Arc<Node>>) {
        while let Some(first) = pending.first() {
            let len = first.len;
            // The usual case, one length, takes no second list; otherwise the group is taken out in place (the order of both is kept).
            if pending.iter().all(|node| node.len == len) {
                evaluate_group(&pending);
                return;
            }
            let same: Vec<Arc<Node>> = pending.extract_if(.., |node| node.len == len).collect();
            evaluate_group(&same);
        }
    }

    /// Computes the lazy arrays this thread created that are still alive (see
    /// [`JitState::evaluate_requested`] for the other threads'). The ones whose value was only
    /// computed inside the kernel of another array stay lazy: they are usually temporaries.
    pub(crate) fn evaluate_live(&self) {
        self.evaluate_swept(false);
    }

    /// [`JitState::evaluate_live`], and also the arrays of this thread that were only computed
    /// inside another array's kernel: afterwards no array this thread holds is lazy. A traced loop
    /// needs that (see `Trace::start`): a lazy array it reads would be evaluated by the recording.
    pub(crate) fn evaluate_held(&self) {
        self.evaluate_swept(true);
    }

    /// How many kernels this context has generated and compiled so far (cache hits are not counted).
    pub(crate) fn kernels_built(&self) -> u64 {
        self.stats.built.load(Ordering::Relaxed)
    }

    /// The sweep of [`JitState::evaluate_live`]; `held` also computes the arrays that were
    /// fused into the kernel of another one.
    fn evaluate_swept(&self, held: bool) {
        // The live list is what this reads: a step that follows a tape ends here.
        follow::interrupt(self);
        let me = current_thread();
        let nodes = self.with_live(|live| live.take_if(|node| node.thread == me));
        let mut pending: Vec<Arc<Node>> = nodes.into_iter().rev().filter_map(|weak| weak.upgrade()).collect();
        while let Some(first) = pending.first() {
            let len = first.len;
            let (same, mut rest): (Vec<_>, Vec<_>) = pending.into_iter().partition(|node| node.len == len);
            let mut group: Vec<Arc<Node>> = Vec::new();
            let (mut inputs, mut below) = (Vec::new(), IdSet::default());
            for node in same {
                // Computed inside a kernel of an earlier group (the value of an array is wanted
                // all the same when `held`).
                let kept = held && node.handles.load(Ordering::Relaxed) > 0;
                if !node.is_pending() || (node.fused.load(Ordering::Relaxed) && !kept) {
                    // Still wanted by a later `evaluate_held`.
                    if !held && node.is_pending() && node.handles.load(Ordering::Relaxed) > 0 {
                        self.with_live(|live| live.add_weak(Arc::downgrade(&node)));
                    }
                    continue;
                }
                // Part of an expression of the group: it is computed inside that kernel and only
                // evaluated on its own afterwards if it is still pending then.
                if below.contains(node.id) {
                    rest.push(node);
                    continue;
                }
                let mut tmp = Vec::new();
                let mut more_inputs = inputs.clone();
                union_into(&mut more_inputs, &mut tmp, &self.inputs_within(&node, &inputs, false, self.max_inputs()));
                let (_, new_below) = below.overlap(&node);
                let fits = more_inputs.len() + self.output_bindings(&group, &node) <= self.max_inputs() + 1
                    && below.len() + new_below + group.len() < MAX_NODES_LIMIT;
                if fits || group.is_empty() {
                    inputs = more_inputs;
                    below.add(&node, false);
                    group.push(node);
                } else {
                    rest.push(node);
                }
            }
            launch::evaluate_group(&group);
            pending = rest;
        }
        self.cons_release();
    }

    /// The ids of the buffers the expression of `node` reads, sorted: those it was made with
    /// (see [`Node::inputs`]), unless they would not fit next to the `have` ones in `room`
    /// bindings. Evaluations since then have replaced what the expression read by buffers that
    /// may be fewer (or windows of one pack), so then they are counted again.
    pub(super) fn inputs_within(&self, node: &Arc<Node>, have: &[u64], recounted: bool, room: usize) -> Vec<u64> {
        let made = node.inputs();
        if !recounted {
            let extra = made.iter().filter(|id| have.binary_search(id).is_err()).count();
            if have.len() + extra < room {
                return made.to_vec();
            }
        }
        match node.operands() {
            Some(args) => count_inputs(args.get(..node.op.kind.arity()).unwrap_or(&[]), &[]),
            None => made.to_vec(),
        }
    }

    /// The buffers a kernel binds for the outputs of `group` and `node`: one each, or one for all
    /// of them if they are written into a pack (see [`launch::run_packed`]).
    fn output_bindings(&self, group: &[Arc<Node>], node: &Arc<Node>) -> usize {
        let count = group.len() + 1;
        let ty = node.op.out_ty();
        let packed = group.iter().all(|member| member.op.out_ty() == ty && member.len == node.len) && launch::packable(&node.ctx, count, node.len, ty);
        if packed { 1 } else { count }
    }

    /// Evaluates `seed` (an operand of an expression that got too big) together with the live
    /// pending arrays of its length that read nodes of its expression, newest first, as many as
    /// one kernel takes: [`MAX_NODES_LIMIT`] operations (what [`Context::flush`] allows) and the
    /// bindings the device allows. Computing them together evaluates what they share once.
    pub(crate) fn evaluate_alongside(&self, seed: Arc<Node>) {
        let me = current_thread();
        let len = seed.len;
        // A node that reads a node this thread is computing right now cannot be computed before
        // that one is: it would wait for it forever.
        let computing = COMPUTING.with_borrow(Clone::clone);
        let flying = FLATTENING.with_borrow(Clone::clone);
        let mut candidates = Vec::new();
        self.with_live(|live| live.for_each_newest(|weak| {
            let Some(node) = weak.upgrade() else { return };
            if node.len != len
                || node.thread != me
                || !node.is_pending()
                || node.fused.load(Ordering::Relaxed)
                || flying.contains(&node.id)
                || computing.iter().any(|&id| node.below_contains(id))
                || node.id == seed.id
            {
                return;
            }
            candidates.push(node);
        }));
        // With no pending array of its length beside it, the seed is evaluated on its own, and what is below it is never asked
        // (a followed step's nodes have no ids until something reads them: see `follow`).
        if candidates.is_empty() {
            let _ = seed.force();
            return;
        }
        let max_inputs = self.max_inputs();
        let mut recounted = false;
        let mut packed = false;
        let mut inputs = self.inputs_within(&seed, &[], false, max_inputs);
        let mut below = IdSet::of(&seed, true);
        let plain_seed = seed.shift_depth() == 0;
        let mut group = vec![seed];
        let held_in_below = |node: &Node| plain_seed && outcome::held_below(node);
        candidates.retain(|node| !(below.contains(node.id) && !held_in_below(node)));
        let mut tmp = Vec::new();
        for (idx, node) in candidates.iter().enumerate() {
            if group.iter().any(|m| m.id == node.id) || (below.contains(node.id) && !held_in_below(node)) {
                continue;
            }
            let (shared_below, new_below) = if below.contains(node.id) { (1, 0) } else { below.overlap(node) };
            if shared_below == 0 || below.len() + new_below + group.len() >= MAX_NODES_LIMIT + 1024 {
                continue;
            }
            let mut node_inputs = self.inputs_within(node, &inputs, recounted, max_inputs);
            let (_, mut new_inputs) = overlap(&node_inputs, &inputs);
            let out_bindings = self.output_bindings(&group, node);
            if inputs.len() + new_inputs + out_bindings > max_inputs + 1 && !recounted {
                recounted = true;
                let srcs: Vec<Src> = group.iter().map(|m| Src::Node(Arc::clone(m))).collect();
                inputs = count_inputs(&srcs, &[]);
                node_inputs = self.inputs_within(node, &inputs, true, max_inputs);
                (_, new_inputs) = overlap(&node_inputs, &inputs);
            }
            if inputs.len() + new_inputs + out_bindings > max_inputs + 1 && !packed {
                packed = true;
                let all: Vec<Arc<Node>> = group.iter().chain(&candidates[idx..]).cloned().collect();
                if pack::repack_nodes(&group[0].ctx, &all, usize::MAX) {
                    let srcs: Vec<Src> = group.iter().map(|m| Src::Node(Arc::clone(m))).collect();
                    inputs = count_inputs(&srcs, &[]);
                    node_inputs = self.inputs_within(node, &inputs, true, max_inputs);
                    (_, new_inputs) = overlap(&node_inputs, &inputs);
                }
            }
            if inputs.len() + new_inputs + out_bindings <= max_inputs + 1 {
                union_into(&mut inputs, &mut tmp, &node_inputs);
                below.add(node, true);
                group.push(Arc::clone(node));
            }
        }
        drop(candidates);
        match group.as_slice() {
            // On its own, nothing but the node holds its operands, which lets its kernel
            // overwrite a dying operand's buffer.
            [node] => {
                let _ = node.force();
            }
            _ => launch::evaluate_group(&group),
        }
    }

}
