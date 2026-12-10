//! Measuring what is below a node about to be made.

use super::*;


/// Working memory of [`measure`], kept per thread so that measuring allocates nothing but the
/// ids it returns.
#[derive(Default)]
pub(super) struct Measured {
    inputs: Vec<u64>,
    below: Vec<u64>,
    decoded: Vec<u64>,
    tmp: Vec<u64>,
}

// global: the nesting of this thread's own flattenings: it is a property of one thread's call stack, not of the context.
thread_local! {
    /// The ids of the roots of the expressions being flattened on this thread, outermost first.
    pub(super) static FLATTENING: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

// global: the nodes this thread's call stack is computing; a property of one thread, which asks whether a node waits on one of them.
thread_local! {
    /// The ids of the nodes this thread is computing (see [`Node::force`]), outermost first.
    pub(super) static COMPUTING: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Marks a node as being computed by this thread until it is dropped.
pub(super) struct Computing;

impl Computing {
    pub(super) fn enter(id: u64) -> Self {
        COMPUTING.with_borrow_mut(|computing| computing.push(id));
        Computing
    }
}

impl Drop for Computing {
    fn drop(&mut self) {
        COMPUTING.with_borrow_mut(|computing| computing.pop());
    }
}

/// Marks nodes as being flattened by this thread until it is dropped: they have been taken to
/// be evaluated already, so [`JitState::evaluate_alongside`] must not take them along (a group
/// containing the very expression that is too big to compile would be too big again).
pub(crate) struct Flattening(usize);

impl Flattening {
    pub(crate) fn enter(roots: impl Iterator<Item = u64>) -> Self {
        FLATTENING.with_borrow_mut(|flying| {
            let before = flying.len();
            flying.extend(roots);
            Flattening(before)
        })
    }

    /// Whether another expression was being flattened already when this one began: this
    /// flattening is part of evaluating a part of that one.
    pub(crate) fn nested(&self) -> bool {
        self.0 > 0
    }
}

impl Drop for Flattening {
    fn drop(&mut self) {
        FLATTENING.with_borrow_mut(|flying| flying.truncate(self.0));
    }
}

// global: scratch vectors of this thread's `measure`, kept so that a `create` allocates nothing; owned by a context they would need a lock or one set per thread.
thread_local! {
    pub(super) static MEASURED: std::cell::RefCell<Measured> = const { std::cell::RefCell::new(Measured { inputs: Vec::new(), below: Vec::new(), decoded: Vec::new(), tmp: Vec::new() }) };
}

/// What an operation on some operands has below it: the counts, and the ids as a [`Node`] keeps
/// them.
pub(super) struct Measure {
    /// Distinct nodes below.
    pub(super) below: usize,
    /// Distinct buffers read.
    pub(super) inputs: usize,
    pub(super) ids: Box<[u64]>,
    pub(super) base: u64,
    pub(super) words: u32,
    pub(super) sparse: bool,
}

/// The distinct nodes below and distinct buffers read by an operation on `args`.
pub(super) fn measure(args: &[Src]) -> Measure {
    measure_nodes(args).unwrap_or_else(|| measure_any(args))
}

/// [`measure`] for the operations nearly every expression is made of: one or two pending
/// operands (scalars beside them) whose sets are bit sets, read without a buffer operand. Merges
/// the buffers on the stack instead of through the thread's working memory. `None` if `args` are
/// anything else.
#[inline]
pub(super) fn measure_nodes(args: &[Src]) -> Option<Measure> {
    let mut nodes: [Option<&Arc<Node>>; 2] = [None; 2];
    let mut count = 0;
    let (mut buffers, mut n_buffers) = ([0u64; 3], 0);
    for arg in args {
        match arg {
            Src::Scalar(_) => {}
            Src::Buffer(storage) => {
                *buffers.get_mut(n_buffers)? = storage.binding_id();
                n_buffers += 1;
            }
            Src::Node(node) => {
                if nodes.iter().take(count).flatten().any(|first| Arc::ptr_eq(first, node)) {
                    continue;
                }
                *nodes.get_mut(count)? = Some(node);
                count += 1;
            }
        }
    }
    if count == 0 {
        // Buffers and scalars only: the sorted distinct buffers are all there is.
        let found = buffers.get_mut(..n_buffers)?;
        found.sort_unstable();
        let mut distinct = 0;
        for at in 0..found.len() {
            if at == 0 || found[at] != found[at - 1] {
                found[distinct] = found[at];
                distinct += 1;
            }
        }
        let mut ids = bits::zeroed(distinct);
        ids.copy_from_slice(&found[..distinct]);
        return Some(Measure { below: 0, inputs: distinct, ids, base: 0, words: 0, sparse: true });
    }
    if n_buffers > 0 {
        return None;
    }
    let [Some(first), second] = nodes else { return None };
    if first.ids().sparse || second.is_some_and(|node| node.ids().sparse) {
        return None;
    }
    // The buffers: the operand's own, or the union of both operands'.
    let (a, b) = (first.inputs(), second.map_or(&[][..], |node| node.inputs()));
    let merged = !(a == b || b.is_empty() || a.is_empty());
    let inputs_len = if merged { union_len(a, b) } else { a.len().max(b.len()) };
    let (mut lo, mut hi, mut upper, mut used) = (u64::MAX, 0u64, 0usize, 0usize);
    for node in [Some(first), second].into_iter().flatten() {
        (lo, hi, upper) = (lo.min(node.id), hi.max(node.id), upper + 1 + node.below_len());
        used += 1 + node.below_part().len();
        if let Some((first, last)) = node.below_span() {
            (lo, hi) = (lo.min(first), hi.max(last));
        }
    }
    let width = ((hi >> 6) - (lo >> 6) + 1) as usize;
    if width > 2 * used + 8 {
        return None;
    }
    let base = lo & !63;
    let mut ids = bits::zeroed(width + inputs_len);
    let (dense, tail) = ids.split_at_mut(width);
    for node in [Some(first), second].into_iter().flatten() {
        mark(dense, base, node.id);
        node.mark_below(dense, base);
    }
    if merged {
        union_write(a, b, tail);
    } else {
        tail.copy_from_slice(if a.is_empty() { b } else { a });
    }
    let below = if second.is_none() { upper } else { bits::count_ones(dense) };
    Some(Measure { below, inputs: inputs_len, ids, base, words: width as u32, sparse: false })
}

/// [`measure`] for any operands.
pub(super) fn measure_any(args: &[Src]) -> Measure {
    // Nodes made without their ids make them by measuring, which needs the working memory below.
    for arg in args {
        if let Src::Node(node) = arg {
            let _ = node.ids();
        }
    }
    MEASURED.with_borrow_mut(|m| {
        let Measured { inputs, below, decoded, tmp } = m;
        inputs.clear();
        let mut nodes: [Option<&Arc<Node>>; 3] = [None; 3];
        let mut count = 0;
        for arg in args {
            match arg {
                Src::Scalar(_) => {}
                Src::Buffer(storage) => insert_sorted(inputs, storage.binding_id()),
                Src::Node(node) => {
                    // `x * x`: the second operand adds nothing.
                    if nodes.iter().take(count).flatten().any(|first| Arc::ptr_eq(first, node)) {
                        continue;
                    }
                    if let Some(slot) = nodes.get_mut(count) {
                        *slot = Some(node);
                        count += 1;
                    }
                    union_into(inputs, tmp, node.inputs());
                }
            }
        }
        let operands = || nodes.iter().take(count).flatten();
        let (mut lo, mut hi, mut upper, mut used) = (u64::MAX, 0u64, 0usize, 0usize);
        for node in operands() {
            (lo, hi, upper) = (lo.min(node.id), hi.max(node.id), upper + 1 + node.below_len());
            used += 1 + if node.ids().sparse { node.below_part().len() / 2 } else { node.below_part().len() };
            if let Some((first, last)) = node.below_span() {
                (lo, hi) = (lo.min(first), hi.max(last));
            }
        }
        if count == 0 {
            return Measure { below: 0, inputs: inputs.len(), ids: concat_ids(&[], inputs), base: 0, words: 0, sparse: true };
        }
        // The ids of nodes made around the same time are close together: one bit each, which
        // merges with a handful of word operations. Sets with big gaps between their words are
        // merged as sorted lists of the words in use.
        let width = ((hi >> 6) - (lo >> 6) + 1) as usize;
        if width <= 2 * used + 8 {
            let base = lo & !63;
            // One allocation: the set (zeroed, then merged into) and the buffers behind it.
            let mut ids = bits::zeroed(width + inputs.len());
            let (dense, tail) = ids.split_at_mut(width);
            for node in operands() {
                mark(dense, base, node.id);
                node.mark_below(dense, base);
            }
            tail.copy_from_slice(inputs);
            // One operand: its set plus itself, which is not in it.
            let below = if count == 1 { upper } else { bits::count_ones(dense) };
            return Measure { below, inputs: inputs.len(), ids, base, words: width as u32, sparse: false };
        }
        below.clear();
        for node in operands() {
            let part = node.below_part();
            if node.ids().sparse || part.is_empty() {
                merge_sets(below, tmp, part);
            } else {
                // A bit set: its words that are not empty, as pairs.
                decoded.clear();
                for (k, &word) in part.iter().enumerate() {
                    if word != 0 {
                        decoded.extend([(node.ids().base >> 6) + k as u64, word]);
                    }
                }
                merge_sets(below, tmp, decoded);
            }
            add_id(below, node.id);
        }
        let distinct = below.as_chunks::<2>().0.iter().map(|&[_, bits]| bits.count_ones() as usize).sum();
        Measure { below: distinct, inputs: inputs.len(), ids: concat_ids(below, inputs), base: 0, words: below.len() as u32, sparse: true }
    })
}

impl Measure {
    /// Replaces the buffers by `inputs` (sorted), counted exactly.
    pub(super) fn set_inputs(&mut self, inputs: &[u64]) {
        self.ids = concat_ids(self.ids.get(..self.words as usize).unwrap_or(&[]), inputs);
        self.inputs = inputs.len();
    }
}

/// The ids of a node: `below` (see [`Node::ids`]) followed by `inputs`, in one allocation.
pub(super) fn concat_ids(below: &[u64], inputs: &[u64]) -> Box<[u64]> {
    let mut ids = Vec::with_capacity(below.len() + inputs.len());
    ids.extend_from_slice(below);
    ids.extend_from_slice(inputs);
    ids.into_boxed_slice()
}

/// Sorted ids of the distinct buffers the expressions `args` read, counted by walking them (so
/// not for every operation, see [`create`]): an evaluated node is its buffer, a node of `stop`
/// (which the caller is about to evaluate) is one buffer of its own, with the top bit of its id
/// set. Unlike [`Node::inputs`] this does not count what lies below a part of the expression
/// that was evaluated after the node was created.
pub(super) fn count_inputs(args: &[Src], stop: &[Arc<Node>]) -> Vec<u64> {
    const STOPPED: u64 = 1 << 63;
    let mut ids = Vec::new();
    let mut seen: FxMap<u64, ()> = FxMap::default();
    let mut work: Vec<Src> = args.to_vec();
    while let Some(src) = work.pop() {
        let Src::Node(node) = src else {
            if let Src::Buffer(storage) = src {
                insert_sorted(&mut ids, storage.binding_id());
            }
            continue;
        };
        if seen.insert(node.id, ()).is_some() {
            continue;
        }
        if let Some(storage) = node.evaluated() {
            insert_sorted(&mut ids, storage.binding_id());
        } else if stop.iter().any(|stopped| Arc::ptr_eq(stopped, &node)) {
            insert_sorted(&mut ids, STOPPED | node.id);
        } else if let Some(operands) = node.operands() {
            work.extend(operands.into_iter().take(node.op.kind.arity()));
        } else {
            node.inputs().iter().for_each(|&id| insert_sorted(&mut ids, id));
        }
    }
    ids
}

/// Sorted ids of the pending operations the expressions `args` consist of, counted by walking
/// them: unlike [`Node::below_len`] this does not count what lies below a part of the expression
/// that was evaluated after the node was created.
pub(super) fn count_pending(args: &[Src]) -> Vec<u64> {
    let mut ids = Vec::new();
    let mut seen: FxMap<u64, ()> = FxMap::default();
    let mut work: Vec<Arc<Node>> = args.iter().filter_map(|arg| if let Src::Node(node) = arg { Some(Arc::clone(node)) } else { None }).collect();
    while let Some(node) = work.pop() {
        if seen.insert(node.id, ()).is_some() || node.evaluated().is_some() {
            continue;
        }
        ids.push(node.id);
        if node.looped().is_some() {
            continue;
        }
        if let Some(operands) = node.operands() {
            work.extend(operands.into_iter().take(node.op.kind.arity()).filter_map(|operand| if let Src::Node(inner) = operand { Some(inner) } else { None }));
        }
    }
    ids.sort_unstable();
    ids
}

/// The greatest depth (see [`Node::depth`]) among the node operands `args` have, counting only
/// what is still pending.
pub(super) fn pending_depth(args: &[Src]) -> Option<u16> {
    let mut memo: FxMap<u64, u16> = FxMap::default();
    let roots: Vec<Arc<Node>> = args.iter().filter_map(|arg| if let Src::Node(node) = arg { Some(Arc::clone(node)) } else { None }).collect();
    let mut stack: Vec<(Arc<Node>, bool)> = roots.iter().map(|node| (Arc::clone(node), false)).collect();
    while let Some((node, expanded)) = stack.pop() {
        if memo.contains_key(&node.id) {
            continue;
        }
        let operands = if node.evaluated().is_some() || node.looped().is_some() { None } else { node.operands() };
        let Some(operands) = operands else {
            memo.insert(node.id, node.depth());
            continue;
        };
        // The operands that are still pending (an iterator over the copy: no allocation per node).
        let inner = operands.into_iter().take(node.op.kind.arity()).filter_map(|operand| match operand {
            Src::Node(inner) if inner.evaluated().is_none() => Some(inner),
            _ => None,
        });
        if !expanded {
            stack.push((node, true));
            stack.extend(inner.filter(|operand| !memo.contains_key(&operand.id)).map(|operand| (operand, false)));
            continue;
        }
        let depth = inner.filter_map(|operand| memo.get(&operand.id)).map(|d| d.saturating_add(1)).max().unwrap_or(0);
        memo.insert(node.id, depth);
    }
    roots.iter().filter_map(|node| memo.get(&node.id).copied()).max()
}

/// The [`Measure`] of `old` with the nodes below replaced by the sorted `pending` ids (as sorted
/// words of 64 ids, see [`Node::ids`]).
pub(super) fn measure_pending(pending: &[u64], old: &Measure) -> Measure {
    let mut pairs: Vec<u64> = Vec::new();
    for &id in pending {
        let n = pairs.len();
        if n >= 2 && pairs[n - 2] == id >> 6 {
            pairs[n - 1] |= 1 << (id & 63);
        } else {
            pairs.extend([id >> 6, 1 << (id & 63)]);
        }
    }
    let inputs = old.ids.get(old.words as usize..).unwrap_or(&[]);
    Measure { below: pending.len(), inputs: old.inputs, ids: concat_ids(&pairs, inputs), base: 0, words: pairs.len() as u32, sparse: true }
}

/// Replaces `args[i]` and every operand that is the same node by its evaluated buffer.
pub(super) fn evaluate_operand(args: &mut [Src], i: usize) -> std::result::Result<(), Failure> {
    let node = match args.get(i) {
        Some(Src::Node(node)) => Arc::clone(node),
        _ => return Ok(()),
    };
    let storage = match node.force() {
        Ok(storage) => Arc::clone(storage),
        Err(error) => return Err(Failure::Inherited(Arc::clone(error))),
    };
    for arg in args.iter_mut() {
        if matches!(arg, Src::Node(n) if Arc::ptr_eq(n, &node)) {
            *arg = Src::Buffer(Arc::clone(&storage));
        }
    }
    Ok(())
}

/// Past 2^32 elements (a file array, see `Array::open`) only the operations that reach nothing but
/// their own element run: a shift (a view reads another element than its own) needs a 32-bit index,
/// of the result or of what it reads. (A generator cannot be that long: only a file array's shape
/// passes `Shape::validate_wide`.)
#[inline(never)]
pub(super) fn check_not_wide(len: usize, args: &Args) -> std::result::Result<(), LumaError> {
    let read = match &args[0] {
        Src::Buffer(storage) => storage.len(),
        Src::Node(node) => node.len(),
        Src::Scalar(_) => 0,
    };
    if len.max(read) > u32::MAX as usize {
        return Err(LumaError::DimensionTooLarge { shape: [len.max(read), 1, 1, 1] });
    }
    Ok(())
}

/// Fails with [`LumaError::Unsupported`] if `op` does not exist for its element type: `f64` has
/// the math functions and `powf` only on the CUDA and CPU backends (and needs a device with 64-bit shader floats), `Df32`
/// only the operations of its library, `C32` the field operations, `exp`, `sqrt`, equality and the
/// real parts, and none of the three has generators; the bitwise operations only
/// exist for `u32` and `i32` (the rotations for `u32` alone), `u32` has no negation, and `i32` has
/// no float math. `bool` has no generators (their values would not be 0 or 1).
pub(super) fn check_supported(ctx: &Context, op: &Op, name: &str) -> std::result::Result<(), LumaError> {
    let wide = matches!(op.ty, ElemTy::F64 | ElemTy::Df32 | ElemTy::C32);
    let exists = match op.kind {
        OpKind::Unary(unary) => unary.expr_for(op.ty).is_some(),
        OpKind::Binary(binary) => binary.expr_for(op.ty).is_some(),
        OpKind::Compare(cmp) => cmp.exists_for(op.ty),
        OpKind::Select | OpKind::Shift(_) | OpKind::Cast(_) | OpKind::Part(_) | OpKind::Make => true,
        OpKind::Clamp => op.ty != ElemTy::C32,
        OpKind::Call { .. } => matches!(op.ty, ElemTy::F32 | ElemTy::U32 | ElemTy::I32),
        OpKind::Classify(_) => !matches!(op.ty, ElemTy::U32 | ElemTy::I32 | ElemTy::Bool | ElemTy::C32),
        OpKind::Powf => matches!(op.ty, ElemTy::F32 | ElemTy::F64 | ElemTy::Df32 | ElemTy::F16 | ElemTy::BF16),
        // A `bool` holds only 0 or 1, which no ramp or counter keeps.
        OpKind::Generate(_) => !wide && op.ty != ElemTy::Bool,
    };
    if !exists {
        return Err(LumaError::Unsupported(format!("{name} is not available for {} arrays", op.ty.display())));
    }
    if (op.ty == ElemTy::F64 || op.out_ty() == ElemTy::F64) && !ctx.caps().contains(crate::caps::Caps::F64) {
        return Err(LumaError::Unsupported("f64 arrays need a GPU with 64-bit shader floats (Vulkan)".into()));
    }
    // WGSL has no `f64` math functions: they exist where the backend lowers them itself.
    let math = match op.kind {
        OpKind::Unary(unary) => unary.wide_math(),
        OpKind::Binary(binary) => binary.wide_math(),
        OpKind::Powf => true,
        _ => false,
    };
    if op.ty == ElemTy::F64 && math && !matches!(ctx.backend(), luma_core::BackendKind::Cuda | luma_core::BackendKind::Cpu) {
        return Err(LumaError::Unsupported(format!("{name} of f64 arrays needs the CUDA or the CPU backend")));
    }
    Ok(())
}

/// Turns the operands among the first `arity` that were evaluated since they were created into
/// plain buffers; an operand that failed makes the operation fail the same way.
#[inline(always)]
pub(super) fn convert_evaluated(args: &mut Args, arity: usize) -> std::result::Result<(), Failure> {
    for i in 0..arity {
        let evaluated = match args.get(i) {
            Some(Src::Node(node)) => match node.result.get() {
                Some(Ok(_)) => true,
                Some(Err(error)) => return Err(Failure::Inherited(Arc::clone(error))),
                None => false,
            },
            _ => false,
        };
        if evaluated {
            evaluate_operand(args, i)?;
        }
    }
    Ok(())
}
