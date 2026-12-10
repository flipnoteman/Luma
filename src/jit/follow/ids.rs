//! Making the ids of phantoms and registering phantoms.

use super::*;


// -- Serializing the writes of the ids of nodes that were made without them ----------------------

/// Serializes the writes of [`make_ids`] (the cells are read without a lock, see [`crate::jit::IdsCell`]).
pub(super) static IDS_LOCK: Mutex<()> = Mutex::new(());

/// Makes the ids of `root` and of every node below it that was made without them (see
/// [`crate::jit::SPECIAL_LAZY`]), operands first and without recursion.
#[cold]
#[inline(never)]
pub(in crate::jit) fn make_ids(root: &Node) {
    let lazy = |node: &Node| node.special.load(Ordering::Acquire) & SPECIAL_LAZY != 0;
    fn operands(node: &Node) -> Vec<Arc<Node>> {
        let arity = node.op.kind.arity();
        match lock(&node.args).as_ref() {
            Some(args) => args.iter().take(arity).filter_map(|arg| if let Src::Node(operand) = arg { Some(Arc::clone(operand)) } else { None }).collect(),
            None => Vec::new(),
        }
    }
    // Post-order over the operands that still need theirs (the expression is a DAG).
    let mut order: Vec<Arc<Node>> = Vec::new();
    let mut seen = crate::gpu::hash::FxSet::default();
    let mut stack: Vec<(Arc<Node>, bool)> = operands(root).into_iter().filter(|operand| lazy(operand)).map(|operand| (operand, false)).collect();
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            order.push(node);
            continue;
        }
        if !lazy(&node) || !seen.insert(Arc::as_ptr(&node) as usize) {
            continue;
        }
        let below = operands(&node);
        stack.push((node, true));
        stack.extend(below.into_iter().filter(|operand| lazy(operand)).map(|operand| (operand, false)));
    }
    for node in &order {
        fill(node);
    }
    fill(root);
}

/// Makes the ids of `node` from those of its operands (which are made).
pub(super) fn fill(node: &Node) {
    if node.special.load(Ordering::Acquire) & SPECIAL_LAZY == 0 {
        return;
    }
    let args = lock(&node.args).clone();
    let ids = match args {
        Some(args) => Ids::from(crate::jit::measure(args.get(..node.op.kind.arity()).unwrap_or(&[]))),
        // Evaluated meanwhile: nothing reads what is below a node that is not pending.
        None => no_ids(),
    };
    let _guard = IDS_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if node.special.load(Ordering::Acquire) & SPECIAL_LAZY != 0 {
        // SAFETY: the flag is set and the lock held: nobody reads the cell, nobody else writes it.
        unsafe { node.write_ids(ids) };
        node.special.fetch_and(!SPECIAL_LAZY, Ordering::Release);
    }
}

pub(super) fn no_ids() -> Ids {
    Ids { ids: Box::new([]), base: 0, words: 0, sparse: true }
}

// -- Registering phantoms ---------------------------------------------------------------------------

/// Registers a phantom as `create` would have: with the readers of its operands (a buffer's
/// readers, a pending node's readers and consumer count; the buffer of an operand that was
/// evaluated meanwhile), the live list and the hash-consing table. Does nothing for a node that is
/// registered, evaluated, or has no operands left.
pub(in crate::jit) fn register(node: &Arc<Node>) {
    if node.special.fetch_and(!SPECIAL_UNREGISTERED, Ordering::AcqRel) & SPECIAL_UNREGISTERED == 0 {
        return;
    }
    if node.result.get().is_some() {
        return;
    }
    let Some(args) = node.operands() else { return };
    let jit = node.ctx.jit();
    let arity = node.op.kind.arity();
    if node.thread != crate::jit::current_thread() {
        jit.follow.shared.store(true, Ordering::Relaxed);
    }
    let weak = Arc::downgrade(node);
    let guarded = node.special.load(Ordering::Acquire) & SPECIAL_GUARDED != 0;
    for (i, arg) in args.iter().enumerate().take(arity) {
        let repeated = |other: &Src| match (arg, other) {
            (Src::Buffer(a), Src::Buffer(b)) => Arc::ptr_eq(a, b),
            (Src::Node(a), Src::Node(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if args.iter().take(i).any(repeated) {
            continue;
        }
        match arg {
            Src::Buffer(storage) => {
                if !guarded {
                    storage.readers.add_weak(weak.clone());
                }
            }
            Src::Node(operand) => match operand.result.get() {
                // Its readers went to its buffer when it was evaluated.
                Some(Ok(storage)) => storage.readers.add_weak(weak.clone()),
                Some(Err(_)) => {}
                None => {
                    operand.consumers.fetch_add(1, Ordering::Relaxed);
                    operand.readers.add_weak(weak.clone());
                }
            },
            Src::Scalar(_) => {}
        }
    }
    jit.with_live(|live| live.add_weak(weak.clone()));
    if !matches!(node.op.kind, OpKind::Unary(UnOp::Id)) {
        jit.cons_insert(cons_hash(&node.op, node.len, &args), weak);
    }
}
