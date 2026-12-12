//! Calls: following the tape at `create`.

use super::*;


// -- Calls ------------------------------------------------------------------------------------------

/// What `begin` hands back to `create`.
pub(in crate::jit) enum Begun {
    /// The call is answered with this node.
    Done(Arc<Node>),
    /// The call goes on as ever, with the operands as they are now (see [`begin`]).
    Go(Go),
}

/// What `create` tells [`finish_created`] and [`finish_hit`].
#[derive(Clone, Copy)]
pub(in crate::jit) enum Go {
    Off,
    /// Neither recorded nor followed (any more).
    Skip,
    /// Being recorded.
    Record,
}

/// Whether the usable node `node` is one a hash-consing lookup would hand out.
pub(super) fn consable(node: &Node) -> bool {
    node.is_pending() && node.handles.load(Ordering::Relaxed) == 0 && !node.fused.load(Ordering::Relaxed) && node.looped().is_none()
}

/// Called by `create` for every call while the thread is not skipping (see [`gate`]).
///
/// `args` are the operands of the call; they are handed back (as they are after the rewrites a
/// followed call tried, and the cut it replayed) unless the call is answered with a node.
#[inline(never)]
pub(in crate::jit) fn begin(ctx: &Context, len: usize, op: &Op, args: &mut Args, arity: usize, name: &'static str, location: &'static std::panic::Location<'static>) -> Begun {
    let entered = STATE.with_borrow_mut(|state| state.enter(ctx, len, op, args, arity, name, location));
    match entered {
        Entered::Done(begun) => begun,
        Entered::Cut(job) => finish_cut(ctx, *job, args, name, location),
    }
}

/// The operands left behind by a call that was answered with a node.
pub(super) fn taken(args: &mut Args) -> Args {
    std::mem::replace(args, [Src::unused(), Src::unused(), Src::unused()])
}

/// A call whose entry holds a cut: the launches are made outside the state.
pub(super) struct CutJob {
    fol: Box<Fol>,
    op: Op,
    len: usize,
    arity: usize,
    rewritten: Option<(Op, usize)>,
    /// The operands as the call came, if rewrites changed them.
    saved: Option<Args>,
}

pub(super) enum Entered {
    Done(Begun),
    Cut(Box<CutJob>),
}

impl State {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn enter(&mut self, ctx: &Context, len: usize, op: &Op, args: &mut Args, arity: usize, name: &'static str, location: &'static std::panic::Location<'static>) -> Entered {
        let jit = ctx.jit();
        if self.jit != jit.id {
            self.set(Phase::Idle);
            self.kinds.clear();
            self.jit = jit.id;
            self.stats = Some(Arc::clone(&jit.follow.stats));
        }
        if jit.follow.shared.load(Ordering::Relaxed) || rerun::active() || FUSION_LIMIT.with(Cell::get).is_some() {
            self.stop();
            return Entered::Done(Begun::Go(Go::Skip));
        }
        // `begin` runs while the gate is open: a `Skip` left over from a step that `eval_begin` ended is no step at all.
        if matches!(self.phase, Phase::Skip) {
            self.phase = Phase::Idle;
        }
        match &mut self.phase {
            Phase::Skip => unreachable!(),
            Phase::Rec(rec) => {
                let begun = rec.begin(len, op, args, arity);
                if rec.poisoned.is_some() {
                    self.stop();
                }
                return Entered::Done(begun);
            }
            Phase::Fol(_) => return self.follow(ctx, len, op, args, arity, name, location),
            Phase::Idle => {}
        }
        // A step begins.
        if jit.follow.paused.load(Ordering::Relaxed) || !jit.follow.claim() {
            self.set(Phase::Skip);
            return Entered::Done(Begun::Go(Go::Skip));
        }
        let quiet = QUIET.get();
        if quiet > 0 {
            QUIET.set(quiet - 1);
            // A kind first seen while the thread leaves its steps alone is left alone on its next step too: that step would be
            // recorded as the first of its kind, and the one after it would follow. A program checks a result and then runs the
            // same step again (`compute/comprehension/ab,cd->abcd`: a check call while quiet, then the first timed call), and the
            // recording would be paid on the step right after the check, the one that is timed or that the program waits for.
            let key = step_key(op, len, args, arity, jit.pending_nodes.load(Ordering::Relaxed));
            if !self.kinds.iter().any(|kind| kind.key == key) {
                self.kind(key).seen = 1;
            }
            self.set(Phase::Skip);
            return Entered::Done(Begun::Go(Go::Skip));
        }
        // A step the plan cache cannot be used at the end of is recorded in vain (`record_end` gives it up): without the cache (`LUMA_PLAN_CACHE=off`,
        // `set_plan_cache`) or checking results. (Profiling and a host that runs the operations itself are not asked: that takes a lock of the backend.) Recording it costs about half of what the step costs
        // and counts as a failure, so leave it alone, and leave the backoff of the other steps as it is.
        // `usable_cheap` is `usable` without its locks: whatever `usable` accepts it accepts (it may accept more, and the end of the recording asks the rest).
        debug_assert!(!plancache::usable(jit, ctx) || plancache::usable_cheap(jit, ctx));
        if !plancache::usable_cheap(jit, ctx) {
            self.set(Phase::Skip);
            return Entered::Done(Begun::Go(Go::Skip));
        }
        let pending = jit.pending_nodes.load(Ordering::Relaxed);
        let key = step_key(op, len, args, arity, pending);
        let kind = self.kind(key);
        if kind.cooldown > 0 {
            kind.cooldown -= 1;
            self.set(Phase::Skip);
            return Entered::Done(Begun::Go(Go::Skip));
        }
        if kind.seen < RECORD_AFTER && kind.tape.is_none() && !kind.lost {
            kind.seen += 1;
            self.set(Phase::Skip);
            return Entered::Done(Begun::Go(Go::Skip));
        }
        let stamp = plancache::stamp(jit, ctx);
        if let Some(tape) = kind.tape.as_ref().filter(|tape| tape.jit == jit.id && tape.stamp == stamp && tape.pending_start == pending) {
            let tape = Rc::clone(tape);
            let fol = Fol {
                kind: key,
                pos: 0,
                leaves: Vec::with_capacity(tape.leaves.len()),
                classes: Vec::with_capacity(tape.classes.len()),
                class_set: None,
                nodes: Vec::with_capacity(tape.entries.len()),
                survivors: Vec::new(),
                swept: 0,
                sweep_at: FOL_SWEEP_MIN,
                outs: Vec::with_capacity(tape.plan.steps.len()),
                write_epoch: jit.write_epoch.load(Ordering::Relaxed),
                fast: ctx.rules_flagged(),
                registered: 0,
                tape,
            };
            self.set(Phase::Fol(Box::new(fol)));
            return self.follow(ctx, len, op, args, arity, name, location);
        }
        // A tape of this kind that does not fit this step (another plan-cache stamp, or another count of pending arrays at its start),
        // or that was dropped for the tape of another kind before a step followed it (a call that makes more kinds of steps than a
        // thread keeps tapes, `attention/heads H16`, in turn), was recorded in vain: the kind backs off as after a failure, or it would
        // record every one of its steps and follow none. The tape goes (and the kind is no longer `lost`): the step after the backoff
        // records a tape that fits, instead of finding the old one again and backing off for good.
        if kind.tape.as_ref().map_or(kind.lost, |tape| tape.jit == jit.id) {
            self.failed(key, false);
            let kind = self.kind(key);
            kind.lost = false;
            if kind.cooldown > 0 {
                kind.cooldown -= 1;
                self.set(Phase::Skip);
                return Entered::Done(Begun::Go(Go::Skip));
            }
        }
        let kind = self.kind(key);
        // The tape of the step before stays until a step makes another.
        let calls = kind.calls.min(RESERVE_CALLS);
        plancache::tape_begin(calls);
        let rec = Rec {
            jit: jit.id,
            kind: key,
            stamp,
            pending_start: pending,
            write_epoch: jit.write_epoch.load(Ordering::Relaxed),
            poisoned: None,
            entries: self.entries(calls),
            leaves: Vec::new(),
            leaf_sigs: Vec::new(),
            classes: Vec::new(),
            class_sigs: Vec::new(),
            class_at: FxMap::default(),
            cons: FxMap::with_capacity_and_hasher(calls, Default::default()),
            boundary: None,
            call: None,
        };
        let mut rec = Box::new(rec);
        let begun = rec.begin(len, op, args, arity);
        let poisoned = rec.poisoned;
        self.set(Phase::Rec(rec));
        if poisoned.is_some() {
            self.stop();
        }
        Entered::Done(begun)
    }

    /// Stops recording or following (the step goes on as ever) and leaves the next steps alone
    /// for a while.
    pub(super) fn stop(&mut self) {
        match std::mem::replace(&mut self.phase, Phase::Idle) {
            Phase::Fol(mut fol) => {
                fol.register_all();
                if let Some(stats) = &self.stats {
                    stats.diverged.fetch_add(1, Ordering::Relaxed);
                }
                let kind = fol.kind;
                drop(fol);
                self.failed(kind, false);
            }
            Phase::Rec(rec) => {
                if let Some(stats) = &self.stats {
                    stats.abandoned.fetch_add(1, Ordering::Relaxed);
                }
                self.failed(rec.kind, true);
            }
            _ => {}
        }
        self.set(Phase::Skip);
    }

    /// Whether `d` describes the operand `src`.
    #[allow(clippy::too_many_arguments)]
    fn follow(&mut self, ctx: &Context, len: usize, op: &Op, args: &mut Args, arity: usize, name: &'static str, location: &'static std::panic::Location<'static>) -> Entered {
        let jit = ctx.jit();
        let Phase::Fol(fol) = &mut self.phase else { unreachable!("follow is called while following") };
        let tape = Rc::clone(&fol.tape);
        let verdict = (|| {
            let Some(e) = tape.entries.get(fol.pos) else { return Err("the step is longer than the tape") };
            if e.len != len || e.arity as usize != arity || e.op != *op {
                return Err("a call that is not the next entry");
            }
            for i in 0..arity {
                if !fol.operand(e.raw[i], &args[i]) {
                    return Err("an operand that is not the entry's");
                }
            }
            if fol.write_epoch != jit.write_epoch.load(Ordering::Relaxed) {
                return Err("a write");
            }
            Ok(e)
        })();
        let e = match verdict {
            Ok(e) => e,
            Err(_) => {
                self.stop();
                return Entered::Done(Begun::Go(Go::Skip));
            }
        };
        // Rewrites depend on the values of some scalars: try them again where they could differ.
        let mut rewritten: Option<(Op, usize)> = None;
        let mut saved: Option<Args> = None;
        if jit.simplify_enabled() && (e.rewrite || fol.fast) {
            saved = Some(args.clone());
            let mut rounds = 0u8;
            let mut now: Option<Op> = None;
            while rounds < 4
                && let Some((next_op, operands)) = simplify::rewrite(now.as_ref().unwrap_or(op), args, ctx.numerics_ref())
            {
                now = Some(next_op);
                *args = operands;
                rounds += 1;
            }
            if rounds != e.rounds {
                *args = saved.take().expect("saved above");
                self.stop();
                return Entered::Done(Begun::Go(Go::Skip));
            }
            if let Some(now) = now {
                let farity = now.kind.arity();
                rewritten = Some((now, farity));
                if convert_evaluated(args, farity).is_err() {
                    *args = saved.take().expect("saved above");
                    self.stop();
                    return Entered::Done(Begun::Go(Go::Skip));
                }
            } else {
                saved = None;
            }
        } else if e.rounds != 0 {
            self.stop();
            return Entered::Done(Begun::Go(Go::Skip));
        }
        let (fop, farity) = rewritten.unwrap_or((*op, arity));
        if e.cut.is_some() {
            // The launches of the cut are made without the state borrowed (launching can create nodes).
            let Phase::Fol(fol) = std::mem::replace(&mut self.phase, Phase::Skip) else { unreachable!() };
            GATE.with(|gate| gate.set(false));
            ACTIVE.set(false);
            return Entered::Cut(Box::new(CutJob { fol, op: *op, len, arity, rewritten: Some((fop, farity)), saved }));
        }
        self.make(ctx, len, fop, args, saved, farity, name, location)
    }

    /// Makes the phantom of the entry at the cursor (its operands are the final ones: `args`).
    #[allow(clippy::too_many_arguments)]
    fn make(&mut self, ctx: &Context, len: usize, fop: Op, args: &mut Args, saved: Option<Args>, farity: usize, name: &'static str, location: &'static std::panic::Location<'static>) -> Entered {
        let jit = ctx.jit();
        let Phase::Fol(fol) = &mut self.phase else { unreachable!("make is called while following") };
        let tape = Rc::clone(&fol.tape);
        let e = &tape.entries[fol.pos];
        let wanted = e.fin.as_deref().map_or((&e.op, e.arity as usize, &e.raw), |fin| (&fin.op, fin.arity as usize, &fin.desc));
        let mut matches = fop == *wanted.0 && farity == wanted.1;
        if matches && e.fin.is_some() {
            for i in 0..farity {
                matches &= fol.operand(wanted.2[i], &args[i]);
            }
        }
        if !matches {
            if let Some(saved) = saved {
                *args = saved;
            }
            self.stop();
            return Entered::Done(Begun::Go(Go::Skip));
        }
        match e.kind {
            Kind::Hit(j) => {
                let found = fol.nodes.get(j as usize).and_then(Weak::upgrade).filter(|node| consable(node));
                match found {
                    Some(node) => {
                        fol.push_node(Weak::new());
                        fol.pos += 1;
                        Entered::Done(Begun::Done(node))
                    }
                    None => {
                        if let Some(saved) = saved {
                            *args = saved;
                        }
                        self.stop();
                        Entered::Done(Begun::Go(Go::Skip))
                    }
                }
            }
            Kind::Create => {
                if e.cand != NONE && fol.nodes.get(e.cand as usize).and_then(Weak::upgrade).is_some_and(|node| consable(&node)) {
                    if let Some(saved) = saved {
                        *args = saved;
                    }
                    self.stop();
                    return Entered::Done(Begun::Go(Go::Skip));
                }
                let mut registered = [Registered::None; 3]; let known = registered_of(args, farity, &mut registered);
                let node = new_node(ctx, len, &fop, taken(args), name, location, 0, e.below, no_ids(), SPECIAL_LAZY | SPECIAL_UNREGISTERED, e.shift_depth, e.depth, e.weight);
                jit.pending_nodes.fetch_add(1, Ordering::Relaxed);
                let weak = Arc::downgrade(&node);
                // A node that reads a buffer is on its readers from the start: whoever overwrites the
                // buffer (another thread, say) flushes it, which evaluates it as any node would be.
                for entry in &registered[..known] {
                    match *entry {
                        Registered::Buffer(storage) => {
                            // SAFETY: the node's `args` hold the buffer.
                            unsafe { (*storage).readers.add_weak(weak.clone()) };
                            node.special.fetch_or(SPECIAL_GUARDED, Ordering::Release);
                        }
                        // An operand an array holds can be reached by another thread, which may overwrite
                        // its value once it has one: the readers it hands to its buffer must be there.
                        Registered::Node(operand) => {
                            // SAFETY: the node's `args` hold the operand.
                            unsafe {
                                if (*operand).handles.load(Ordering::Relaxed) > 0 {
                                    (*operand).readers.add_weak(weak.clone());
                                }
                            }
                        }
                        Registered::None => {}
                    }
                }
                fol.push_node(weak);
                fol.pos += 1;
                if let Some(cut) = &e.cut {
                    // The references the nodes of the step hold are the recorded ones, or the
                    // launches the plan made were for other nodes than these.
                    if fol.nodes[..fol.pos - 1].iter().map(Weak::strong_count).ne(cut.strong.iter().map(|&count| count as usize)) {
                        self.stop();
                    }
                }
                Entered::Done(Begun::Done(node))
            }
        }
    }
}

/// The launches of a cut, then the rest of the call.
pub(super) fn finish_cut(ctx: &Context, job: CutJob, args: &mut Args, name: &'static str, location: &'static std::panic::Location<'static>) -> Begun {
    let jit = ctx.jit();
    let CutJob { mut fol, op, len, arity, rewritten, saved } = job;
    let tape = Rc::clone(&fol.tape);
    let e = &tape.entries[fol.pos];
    let cut = e.cut.as_deref().expect("a job is made for a cut");
    let replayed = if cut.steps.start as usize == fol.next_step() && !takes_over(&fol) {
        run_steps(ctx, &mut fol, cut.steps.end as usize)
    } else {
        Err(())
    };
    let ok = replayed.is_ok() && {
        let farity = rewritten.map_or(arity, |(_, farity)| farity);
        convert_evaluated(args, farity).is_ok()
    };
    if ok {
        jit.follow.stats.cuts.fetch_add(1, Ordering::Relaxed);
        if let Some(reason) = cut.reason {
            jit.note_cut(name, location, reason);
        }
        // `create` does this after a cut: without it a long chain built without `eval` keeps the GPU idle.
        let _ = ctx.submit();
    }
    let outcome = STATE.with_borrow_mut(|state| {
        if state.jit != jit.id || !matches!(state.phase, Phase::Skip | Phase::Idle) {
            // Something else took the state over meanwhile: the step goes on as ever.
            fol.register_all();
            return Entered::Done(Begun::Go(Go::Skip));
        }
        state.set(Phase::Fol(fol));
        if !ok {
            if let Some(saved) = saved {
                *args = saved;
            }
            state.stop();
            return Entered::Done(Begun::Go(Go::Skip));
        }
        let (fop, farity) = rewritten.unwrap_or((op, arity));
        state.make(ctx, len, fop, args, saved, farity, name, location)
    });
    match outcome {
        Entered::Done(begun) => begun,
        Entered::Cut(_) => unreachable!("an entry with a cut makes no second cut"),
    }
}

impl Fol {
    /// Whether `src` is operand `d` of the entry being followed: the node its entry made, the
    /// next leaf or the one it was, a scalar of the class it was, the output of a launch of
    /// the plan.
    fn operand(&mut self, d: Desc, src: &Src) -> bool {
        match (d, src) {
            (Desc::Node(j), Src::Node(node)) => self.nodes.get(j as usize).is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))),
            (Desc::Leaf(k), Src::Buffer(storage)) => self.leaf(k, storage),
            (Desc::Out(step, out), Src::Buffer(storage)) => self.outs.get(step as usize).and_then(|outs| outs.get(out as usize)).is_some_and(|made| Arc::ptr_eq(made, storage)),
            (Desc::Scalar(c, ty), Src::Scalar(scalar)) => self.class(c, ty, scalar),
            _ => false,
        }
    }

    fn leaf(&mut self, k: u32, storage: &Arc<Storage>) -> bool {
        let k = k as usize;
        if let Some(have) = self.leaves.get(k) {
            return std::ptr::eq(have.as_ptr(), Arc::as_ptr(storage));
        }
        if k != self.leaves.len() || self.leaves.iter().any(|have| std::ptr::eq(have.as_ptr(), Arc::as_ptr(storage))) {
            return false;
        }
        let Some(sig) = self.tape.leaves.get(k) else { return false };
        if storage.len() != sig.len || storage.layout() != sig.layout || storage.segments() != 1 || storage.is_alias() || storage.is_window() {
            return false;
        }
        self.leaves.push(Arc::downgrade(storage));
        true
    }

    fn class(&mut self, c: u32, ty: ElemTy, scalar: &crate::jit::Scalar) -> bool {
        if scalar.ty != ty {
            return false;
        }
        let c = c as usize;
        if let Some(&(have_ty, bits)) = self.classes.get(c) {
            return have_ty == ty && bits == scalar.bits;
        }
        if c != self.classes.len() || ty.slots() != 1 {
            return false;
        }
        let key = (ty, scalar.bits);
        if let Some(set) = &mut self.class_set {
            if set.insert(key, ()).is_some() {
                return false;
            }
        } else if self.classes.contains(&key) {
            return false;
        } else if self.classes.len() >= 16 {
            let mut set: FxMap<(ElemTy, u64), ()> = self.classes.iter().map(|&k| (k, ())).collect();
            set.insert(key, ());
            self.class_set = Some(set);
        }
        let sig = &self.tape.classes[c];
        if ty == ElemTy::U32 && (scalar.bits == 0 || self.tape.lens.binary_search(&scalar.bits).is_ok()) != sig.special {
            return false;
        }
        // A value that rewrites look for where the step before had none, or the other way round, is
        // another step.
        if !sig.sensitive && simplify::sensitive(ty, scalar.bits) {
            return false;
        }
        self.classes.push(key);
        true
    }

    pub(super) fn next_step(&self) -> usize {
        self.outs.len()
    }

    /// Registers the phantoms that are not yet, in the order they were made.
    /// Notes the node of the next entry. A `Weak` keeps the memory of its node allocated, so a followed step that makes and drops many
    /// nodes (the graph of steps built and dropped without an evaluation, `*_build_step`) put every new node in fresh memory, faulted in
    /// page by page, until the step ended (the recorder of a step lets go of its dead nodes the same way, `Recorder::sweep_nodes`). The
    /// dead ones are let go of in sweeps whose cost per entry is constant: an entry of a gone node reads as one of a call that made none
    /// (`upgrade` and `strong_count` say the same), and an entry is read only through those.
    #[inline]
    fn push_node(&mut self, weak: Weak<Node>) {
        self.nodes.push(weak);
        if self.nodes.len() >= self.sweep_at {
            self.sweep_nodes();
        }
    }

    /// Lets go of the nodes of the entries noted so far that are gone: looks at the survivors of the last sweep and the entries noted since,
    /// and runs again after as many more entries as survived (at least [`FOL_SWEEP_MIN`]).
    fn sweep_nodes(&mut self) {
        let Self { nodes, survivors, swept, .. } = self;
        let len = nodes.len();
        let mut alive = |at: &u32| {
            let node = &mut nodes[*at as usize];
            if node.strong_count() == 0 {
                *node = Weak::new();
                false
            } else {
                true
            }
        };
        survivors.retain(&mut alive);
        survivors.extend((*swept as u32..len as u32).filter(|at| alive(at)));
        *swept = len;
        self.sweep_at = len + survivors.len().max(FOL_SWEEP_MIN);
    }

    pub(super) fn register_all(&mut self) {
        for weak in &self.nodes[self.registered..] {
            if let Some(node) = weak.upgrade() {
                register(&node);
            }
        }
        self.registered = self.nodes.len();
    }
}

/// Whether a launch of the plan would take over a buffer that nothing outside the step holds, which
/// `run_store` does when it runs a program that can (a replay holds the buffers it is given, so
/// it would not): the step is then left to `create`'s own evaluation, which does.
pub(super) fn takes_over(fol: &Fol) -> bool {
    fol.tape.watch.iter().any(|(leaf, holders)| {
        let Some(weak) = fol.leaves.get(*leaf as usize) else { return false };
        let internal: u32 = holders.iter().filter(|(at, _)| fol.nodes.get(*at as usize).and_then(Weak::upgrade).is_some_and(|node| node.is_pending())).map(|(_, slots)| slots).sum();
        weak.strong_count() <= internal as usize
    })
}

/// What a replay of the plan rebinds: the buffers, scalars and nodes of the step being followed.
pub(super) struct View<'a> {
    leaves: &'a [Weak<Storage>],
    classes: &'a [(ElemTy, u64)],
    nodes: &'a [Weak<Node>],
}

impl Rebind for View<'_> {
    #[inline]
    fn leaf(&self, at: u32) -> Option<Arc<Storage>> {
        self.leaves.get(at as usize)?.upgrade()
    }

    #[inline]
    fn word(&self, class: u32) -> u32 {
        self.classes[class as usize].1 as u32
    }

    #[inline]
    fn node(&self, at: u32) -> Option<Arc<Node>> {
        self.nodes.get(at as usize)?.upgrade()
    }
}

/// Replays the launches of the plan up to (not including) `upto`.
pub(super) fn run_steps(ctx: &Context, fol: &mut Fol, upto: usize) -> Result<(), ()> {
    let tape = Rc::clone(&fol.tape);
    let jit = ctx.jit();
    let recording = jit.recording_decisions();
    if recording {
        jit.pause_decisions(true);
    }
    let mut outcome = Ok(());
    while fol.outs.len() < upto {
        let step = &tape.plan.steps[fol.outs.len()];
        let view = View { leaves: &fol.leaves, classes: &fol.classes, nodes: &fol.nodes };
        outcome = plancache::run_step(ctx, step, &mut fol.outs, &view);
        if outcome.is_err() {
            break;
        }
    }
    if recording {
        jit.pause_decisions(false);
    }
    outcome
}
