//! Making nodes: `create`, `settle`, deferred values.

use super::*;


/// Adds a lazy operation `op` on `args` (checked by the caller) producing `len` elements.
///
/// This is where fusion is limited: operands that already have a consumer, and the biggest operand
/// while the expression is too large, are evaluated first (see the module documentation).
#[inline(always)]
pub(crate) fn create(
    ctx: &Context,
    len: usize,
    op: Op,
    args: Args,
    name: &'static str,
    location: &'static Location<'static>,
) -> std::result::Result<Arc<Node>, Failure> {
    // By reference: an `Op` is big, and passing it by value copies it for every callee.
    create_with(ctx, len, &op, args, name, location)
}

pub(super) fn create_with(
    ctx: &Context,
    len: usize,
    first_op: &Op,
    mut args: Args,
    name: &'static str,
    location: &'static Location<'static>,
) -> std::result::Result<Arc<Node>, Failure> {
    let jit = ctx.jit();
    let mut arity = first_op.kind.arity();

    // Operands evaluated since they were created become plain buffers.
    convert_evaluated(&mut args, arity)?;

    // A tape of the step before may make this call, or the step is being recorded (see [`follow`]).
    let mut go = follow::Go::Off;
    if jit.follow_on() && follow::gate() {
        match follow::begin(ctx, len, first_op, &mut args, arity, name, location) {
            follow::Begun::Done(node) => return Ok(node),
            follow::Begun::Go(how) => go = how,
        }
    }

    // Algebraic simplification (see [`simplify`]); the operands a rewrite takes from a pending
    // operand may have been evaluated since it was created.
    let mut rewritten_op: Option<Op> = None;
    let mut rounds = 0;
    if jit.simplify_enabled() {
        while rounds < 4
            && let Some((rewritten, operands)) = simplify::rewrite(rewritten_op.as_ref().unwrap_or(first_op), &args, ctx.numerics_ref())
        {
            rewritten_op = Some(rewritten);
            args = operands;
            rounds += 1;
        }
        if rounds > 0 {
            arity = rewritten_op.as_ref().unwrap_or(first_op).kind.arity();
            convert_evaluated(&mut args, arity)?;
        }
    }
    let op: &Op = rewritten_op.as_ref().unwrap_or(first_op);
    check_supported(ctx, op, name).map_err(Failure::New)?;

    // Equal operations on identical operands are one node (see `ConsTable`).
    let cons_key = (!matches!(op.kind, OpKind::Unary(UnOp::Id))).then(|| cons_hash(op, len, &args));
    // An equal node would read every node operand too, which counts it as a consumer: an operand
    // nobody reads yet has no equal operation to find.
    let may_exist = args.iter().take(arity).all(|arg| !matches!(arg, Src::Node(node) if node.consumers.load(Ordering::Relaxed) == 0));
    if let Some(hash) = cons_key
        && may_exist
        && let Some(found) = jit.cons_lookup(hash, op, len, &args)
    {
        rerun::reused(&found);
        if !matches!(go, follow::Go::Off) {
            follow::finish_hit(go, rounds, &found);
        }
        return Ok(found);
    }

    let max_nodes = outcome::creation_limit(jit);
    let max_inputs = jit.max_inputs();
    // Most operations are within every limit: the cutting is in `settle`, which keeps this
    // function short (it runs for every operation).
    let first = measure(args.get(..arity).unwrap_or(&[]));
    let within = first.below < max_nodes
        && first.inputs <= max_inputs
        && !args.iter().take(arity).any(|arg| matches!(arg, Src::Node(node) if node.depth() >= MAX_DEPTH));
    let (measured, cut, exact_depth) = if within {
        (first, false, None)
    } else {
        drop(first);
        settle(ctx, op, &mut args, arity, name, location, max_nodes, max_inputs)?
    };
    if cut {
        // Without this, a long chain built without `eval` keeps the GPU idle until its end.
        let _ = ctx.submit();
    }
    // What the operands add up to: the levels of shifts and of nesting, and an upper bound of the
    // work of the expression (operands that are shared count once per use).
    let is_shift = matches!(op.kind, OpKind::Shift(_));
    if is_shift {
        check_not_wide(len, &args).map_err(Failure::New)?;
    }
    let (mut shift_depth, mut deepest, mut operand_weight) = (0u8, None::<u16>, 0.0);
    for (i, arg) in args.iter().take(arity).enumerate() {
        if let Src::Node(operand) = arg {
            shift_depth = shift_depth.max(operand.shift_depth().saturating_add(u8::from(i == 0 && is_shift)));
            deepest = deepest.max(Some(operand.depth()));
            operand_weight += operand.weight();
        }
    }
    // Operands that share nodes count them once per use (`operand_weight` unfolds the expression into
    // a tree, which doubles with every level of a flux that two readers read, say): no operation
    // weighs more than `MAX_AVERAGE_WEIGHT` on average, so that is what an expression of that many
    // distinct nodes is bounded by.
    let weight = (cost::op_weight(op, &ctx.cost_model()) + operand_weight).min((measured.below + 1) as f64 * crate::tuning::cut_forced!(ctx.tuning(), avg_weight, u32).map_or(MAX_AVERAGE_WEIGHT, f64::from));
    let depth = exact_depth.unwrap_or(deepest).map_or(0, |deepest| deepest.saturating_add(1));

    let trace = rerun::created(op, len, &args, arity);
    // The distinct operands the node registers with once it exists (see [`registered_of`]).
    let mut registered = [Registered::None; 3];
    let known = registered_of(&args, arity, &mut registered);
    // What the table is told: a cut changed the operands, so the hash is made again.
    let table_hash = cons_key.map(|hash| if cut { cons_hash(op, len, &args) } else { hash });
    let node = new_node(ctx, len, op, args, name, location, trace, measured.below, Ids::from(measured), 0, shift_depth, depth, weight);
    let weak = Arc::downgrade(&node);
    register_node(jit, &weak, &registered[..known]);
    if let Some(hash) = table_hash {
        jit.cons_insert(hash, weak);
    }
    if !matches!(go, follow::Go::Off) {
        follow::finish_created(go, rounds, cut, &node);
    }
    Ok(node)
}

/// The distinct operands a new node registers with once it exists, and how many there are. The
/// node owns `args` from then on, which keeps them alive, so only their addresses are noted (an
/// `Arc` cloned for every operand costs an atomic operation to take and another to give back).
#[inline(always)]
pub(super) fn registered_of(args: &Args, arity: usize, registered: &mut [Registered; 3]) -> usize {
    let mut known = 0;
    for (i, arg) in args.iter().enumerate().take(arity) {
        let repeated = |other: &Src| match (arg, other) {
            (Src::Buffer(a), Src::Buffer(b)) => Arc::ptr_eq(a, b),
            (Src::Node(a), Src::Node(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if args.iter().take(i).any(repeated) {
            continue;
        }
        let entry = match arg {
            Src::Buffer(storage) => Registered::Buffer(Arc::as_ptr(storage)),
            Src::Node(operand) => Registered::Node(Arc::as_ptr(operand)),
            Src::Scalar(_) => continue,
        };
        if let Some(slot) = registered.get_mut(known) {
            *slot = entry;
            known += 1;
        }
    }
    known
}

/// A node, built where it lives: the node is bigger than what a move of it copies cheaply.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn new_node(
    ctx: &Context,
    len: usize,
    op: &Op,
    args: Args,
    name: &'static str,
    location: &'static Location<'static>,
    trace: u64,
    below_len: usize,
    ids: Ids,
    special: u8,
    shift_depth: u8,
    depth: u16,
    weight: f64,
) -> Arc<Node> {
    let ptr = Arc::into_raw(Arc::<Node>::new_uninit()).cast::<Node>().cast_mut();
    // SAFETY: `ptr` is the one reference of a fresh allocation of a `Node`, whose fields are
    // all written (one by one: a struct literal would be built on the stack and copied) before
    // the `Arc` is made again.
    unsafe {
        std::ptr::addr_of_mut!((*ptr).trace).write(trace);
        std::ptr::addr_of_mut!((*ptr).thread).write(current_thread());
        std::ptr::addr_of_mut!((*ptr).ctx).write(ctx.clone());
        std::ptr::addr_of_mut!((*ptr).op).write(*op);
        std::ptr::addr_of_mut!((*ptr).len).write(len);
        // The operands are moved into the mutex where it stands: `Mutex::new(Some(args))` is built in a temporary that is copied
        // into the node by loads that overlap the stores that made it (a store-forwarding stall of about as long as the rest of the node).
        std::ptr::addr_of_mut!((*ptr).args).write(Mutex::new(None));
        *(*ptr).args.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(args);
        std::ptr::addr_of_mut!((*ptr).result).write(OnceLock::new());
        std::ptr::addr_of_mut!((*ptr).name).write(name);
        std::ptr::addr_of_mut!((*ptr).location).write(location);
        std::ptr::addr_of_mut!((*ptr).id).write(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed));
        std::ptr::addr_of_mut!((*ptr).below_len).write(below_len);
        let (ids, ids_words) = ids.into_cells();
        std::ptr::addr_of_mut!((*ptr).ids).write(ids);
        std::ptr::addr_of_mut!((*ptr).ids_words).write(ids_words);
        std::ptr::addr_of_mut!((*ptr).special).write(AtomicU8::new(special));
        std::ptr::addr_of_mut!((*ptr).consumers).write(AtomicU32::new(0));
        std::ptr::addr_of_mut!((*ptr).fused).write(AtomicBool::new(false));
        std::ptr::addr_of_mut!((*ptr).shift_depth).write(shift_depth);
        std::ptr::addr_of_mut!((*ptr).depth).write(depth);
        std::ptr::addr_of_mut!((*ptr).weight).write(weight);
        std::ptr::addr_of_mut!((*ptr).shifted_reads).write(AtomicU32::new(0));
        std::ptr::addr_of_mut!((*ptr).readers).write(Readers::default());
        std::ptr::addr_of_mut!((*ptr).requested).write(AtomicBool::new(false));
        std::ptr::addr_of_mut!((*ptr).leaf_free).write(AtomicBool::new(false));
        std::ptr::addr_of_mut!((*ptr).side).write(OnceLock::new());
        std::ptr::addr_of_mut!((*ptr).handles).write(AtomicU32::new(0));
        Arc::from_raw(ptr)
    }
}

/// Tells the operands (the readers of a buffer or of a pending node, the consumer count of a
/// node) and the context (live nodes, pending count) of a node that was just made.
#[inline(always)]
pub(super) fn register_node(jit: &JitState, weak: &Weak<Node>, registered: &[Registered]) {
    for entry in registered {
        // SAFETY: the operand is held by the node's `args` (which only this thread has touched
        // since the node was made).
        unsafe {
            match *entry {
                Registered::Buffer(storage) => (*storage).readers.add_weak(weak.clone()),
                Registered::Node(operand) => {
                    (*operand).consumers.fetch_add(1, Ordering::Relaxed);
                    (*operand).readers.add_weak(weak.clone());
                }
                Registered::None => {}
            }
        }
    }
    jit.with_live(|live| live.add_weak(weak.clone()));
    jit.pending_nodes.fetch_add(1, Ordering::Relaxed);
}

/// An operand a new node registers with (see [`create_with`]).
#[derive(Clone, Copy)]
pub(super) enum Registered {
    None,
    Buffer(*const Storage),
    Node(*const Node),
}

/// What [`create`] does about an operation whose operands make it too big, too deep or too wide
/// to be one kernel: measures it and evaluates operands until it fits. Returns what it measured,
/// whether it evaluated anything, and the depth counted exactly, if it had to be.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn settle(
    ctx: &Context,
    op: &Op,
    args: &mut Args,
    arity: usize,
    name: &'static str,
    location: &'static Location<'static>,
    max_nodes: usize,
    max_inputs: usize,
) -> std::result::Result<(Measure, bool, Option<Option<u16>>), Failure> {
    let jit = ctx.jit();
    // What this evaluates is part of the call, not the end of a step (see [`follow::escape`]).
    let _settling = follow::Settling::enter();
    // The first time the expression is over a limit, its biggest operand is evaluated together
    // with the live arrays that share pending work with it (see the module documentation)
    // instead of alone.
    let mut batched = false;
    let mut packed = false;
    let mut cut = false;
    let mut noted = false;
    let mut exact_depth: Option<Option<u16>>;
    loop {
        let mut measured = measure(args.get(..arity).unwrap_or(&[]));
        let (mut below, mut inputs) = (measured.below, measured.inputs);
        if below >= max_nodes {
            // `measure` adds up what the operands held when they were created, which includes
            // what has been evaluated since: count the pending operations that are left. A count
            // that is a little too high is left alone (the cut it makes comes early, which keeps
            // arrays that advance together in the same kernels, see the tests); one that is
            // several times too high would cut every operation made after a cut.
            let pending = count_pending(args.get(..arity).unwrap_or(&[]));
            if pending.len() * STALE_COUNT <= below {
                measured = measure_pending(&pending, &measured);
                below = measured.below;
            }
        }
        if inputs > max_inputs {
            // `measure` adds up what the operands read when they were created: a part of the
            // expression evaluated since reads its one buffer now. Count what is read.
            let ids = count_inputs(args.get(..arity).unwrap_or(&[]), &[]);
            inputs = ids.len();
            measured.set_inputs(&ids);
            // Many buffers of one kind are copied into one that they then are windows of, which
            // takes one binding (see `pack`); only if that cannot be done is the expression cut.
            if inputs > max_inputs && !packed {
                packed = true;
                if pack::repack(ctx, *op, args.get(..arity).unwrap_or(&[]), inputs - max_inputs) {
                    continue;
                }
            }
        }
        let deepest = args.iter().take(arity).filter_map(|arg| match arg {
            Src::Node(node) => Some(node.depth()),
            _ => None,
        });
        let mut deepest_operand = deepest.max();
        exact_depth = None;
        if deepest_operand.unwrap_or(0) >= MAX_DEPTH {
            // Like the count of operations, the depth includes what was evaluated since.
            deepest_operand = pending_depth(args.get(..arity).unwrap_or(&[]));
            exact_depth = Some(deepest_operand);
        }
        let deep = deepest_operand.unwrap_or(0) >= MAX_DEPTH;
        let too_big = below >= max_nodes || inputs > max_inputs;
        if !too_big && !deep {
            return Ok((measured, cut, exact_depth));
        }
        if !noted {
            noted = true;
            let reason = if below >= max_nodes {
                SplitReason::Nodes { nodes: below + 1, limit: max_nodes }
            } else if inputs > max_inputs {
                SplitReason::Inputs { inputs, limit: max_inputs }
            } else {
                SplitReason::Depth { limit: usize::from(MAX_DEPTH) }
            };
            jit.note_cut(name, location, reason);
            if jit.follow_on() {
                follow::cut_reason(reason);
            }
        }
        if !too_big {
            // Only the nesting: evaluating the deepest operand cuts the chain.
            let deepest = args
                .iter()
                .take(arity)
                .enumerate()
                .filter_map(|(i, a)| match a {
                    Src::Node(n) => Some((i, n.depth())),
                    _ => None,
                })
                .max_by_key(|&(_, depth)| depth);
            if let Some((i, _)) = deepest {
                cut = true;
                // Like the cut on the node limit: with the live arrays that share its work.
                if let Some(Src::Node(seed)) = args.get(i) {
                    jit.evaluate_alongside(Arc::clone(seed));
                }
                evaluate_operand(&mut *args, i)?;
            }
            continue;
        }
        if !batched {
            batched = true;
            let seed = args
                .iter()
                .take(arity)
                .filter_map(|arg| match arg {
                    Src::Node(node) => Some(node),
                    _ => None,
                })
                .max_by_key(|node| node.size())
                .map(Arc::clone);
            if let Some(seed) = seed {
                cut = true;
                jit.evaluate_alongside(seed);
                for i in 0..arity {
                    if matches!(args.get(i), Some(Src::Node(node)) if node.result.get().is_some()) {
                        evaluate_operand(&mut *args, i)?;
                    }
                }
                continue;
            }
        }
        let biggest = args
            .iter()
            .take(arity)
            .enumerate()
            .filter_map(|(i, a)| match a {
                Src::Node(n) => Some((i, n.size())),
                _ => None,
            })
            .max_by_key(|&(_, size)| size);
        match biggest {
            Some((i, _)) => {
                cut = true;
                evaluate_operand(&mut *args, i)?;
            }
            // Only buffers and scalars left: at most three operands, within any sane limit.
            None => return Ok((measured, cut, exact_depth)),
        }
    }
}

/// A node of `len` elements of type `ty` that stands for the value of `value`: evaluating it
/// records the value. Operations on a reduction that cannot extend its last pass (any on a
/// `Df32` sum) read this node, so that building them evaluates nothing; the reduction is
/// recorded when something that needs the value is, after the arrays it shares work with. It has
/// no operands: expressions that read it find it evaluated first, like a loop leaf.
pub(crate) fn deferred_value(ctx: &Context, len: usize, ty: ElemTy, value: Arc<structured::Structured>, name: &'static str, location: &'static Location<'static>) -> Arc<Node> {
    follow::interrupt(ctx.jit());
    let measured = measure(&[]);
    let below_len = measured.below;
    let (ids, ids_words) = Ids::from(measured).into_cells();
    let node = Arc::new(Node {
        trace: 0,
        thread: current_thread(),
        ctx: ctx.clone(),
        op: Op::new(OpKind::Unary(UnOp::Id), ty),
        len,
        args: Mutex::new(None),
        result: OnceLock::new(),
        name,
        location,
        id: NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed),
        below_len,
        ids,
        ids_words,
        special: AtomicU8::new(0),
        consumers: AtomicU32::new(0),
        fused: AtomicBool::new(false),
        shift_depth: 0,
        depth: 0,
        weight: 0.0,
        shifted_reads: AtomicU32::new(0),
        readers: Readers::default(),
        requested: AtomicBool::new(false),
        leaf_free: AtomicBool::new(false),
        side: OnceLock::new(),
        handles: AtomicU32::new(0),
    });
    let _ = node.side().deferred.set(value);
    ctx.jit().with_live(|live| live.add_weak(Arc::downgrade(&node)));
    ctx.jit().pending_nodes.fetch_add(1, Ordering::Relaxed);
    ctx.jit().deferred_seen.store(true, Ordering::Relaxed);
    node
}

/// Whether the value of the arrays holding `node` can be replaced by another expression with
/// [`supersede`]: `node` is a pending expression that has not been taken apart yet, and kernels
/// can read it as a sub-program (see [`recompute_viewed`]).
pub(crate) fn can_supersede(node: &Arc<Node>) -> bool {
    node.is_pending() && recompute_viewed(node) && lock(&node.args).is_some()
}

/// From now on the arrays that hold `old` (a claim on the latest node of their value, see
/// [`Held::end`]) denote `new`. Expressions recorded earlier that read the node as an operand
/// keep its value. `new` may read that node; the claims own `new`, not the node (see [`Link`]).
pub(crate) fn supersede(old: &Held, new: Arc<Node>) {
    let _ = old.end().link().next.set(Held::new(new));
}
