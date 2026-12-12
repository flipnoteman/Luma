//! The plain flattening: expressions without shifts or views, and the grouping of shared nodes.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::array::{Failure, Storage};
use crate::error::LumaError;
use crate::profile::SplitReason;

use crate::jit::launch::force_group;
use crate::jit::{
    Args, Node, OpKind, Scalar, Src,
    lock,
};

use super::instr::{Instr, Ref, Tail};
use super::key::Fused;
use super::graph::Seen;
use super::flatten::{Flattener, ScalarSrc};

/// What an operand of an instruction being emitted by [`Plain`] stands for.
enum Resolved {
    /// Slot beyond the operation's arity.
    Unused,
    Scalar(Scalar),
    /// A buffer that is not an input of the program yet when this was resolved.
    Buffer(Arc<Storage>),
    /// Input `k` of the program.
    Input(u32),
    /// The result of instruction `k`.
    Tmp(u32),
    /// A pending node whose instruction is not emitted yet.
    Pending(Arc<Node>),
}

/// Why [`Plain`] gave up.
enum Abandoned {
    Failed(Failure),
    /// A shift reads a pending expression: it needs sub-programs, see [`Flattener::sub`].
    Shift,
}

impl From<Failure> for Abandoned {
    fn from(failure: Failure) -> Self {
        Abandoned::Failed(failure)
    }
}

/// Flattens the expression of one root without shifted sub-expressions in a single walk: the
/// instruction of a node is emitted right after those of its operands, which is the program
/// [`collect`] and [`Flattener`] build in two passes. Operands are looked up by their position
/// in `seen` (instruction `k` is member `k`), and a node's operands are borrowed under its lock
/// instead of being copied out, which saves most of the reference counting.
struct Plain {
    flat: Flattener,
    /// Addresses of the nodes emitted so far, in instruction order.
    seen: Seen,
    /// The nodes below the root, in instruction order.
    members: Vec<Arc<Node>>,
    /// How many emitted nodes read member `k`: with [`Node::consumers`] this tells that nothing
    /// outside reads it, without looking at its readers.
    readers: Vec<u32>,
}

impl Plain {
    fn with_capacity(n: usize) -> Self {
        let mut flat = Flattener::default();
        flat.instrs.reserve(n);
        flat.scalar_hint = n;
        Plain {
            flat,
            seen: Seen::with_capacity(n),
            members: Vec::with_capacity(n),
            readers: Vec::with_capacity(n),
        }
    }

    /// What `arg` is, without recursing.
    fn resolve(&self, arg: &Src, shift_operand: bool) -> Result<Resolved, Abandoned> {
        Ok(match arg {
            Src::Scalar(scalar) => Resolved::Scalar(*scalar),
            Src::Buffer(storage) => self.buffer(storage),
            Src::Node(node) => {
                let key = Arc::as_ptr(node);
                if let Some(at) = self.seen.position(key) {
                    return Ok(Resolved::Tmp(at));
                }
                match node.result.get() {
                    Some(Ok(storage)) => self.buffer(storage),
                    Some(Err(error)) => return Err(Failure::Inherited(Arc::clone(error)).into()),
                    None if shift_operand => return Err(Abandoned::Shift),
                    None => Resolved::Pending(Arc::clone(node)),
                }
            }
        })
    }

    fn buffer(&self, storage: &Arc<Storage>) -> Resolved {
        match self.flat.inputs.iter().position(|known| Arc::ptr_eq(known, storage)) {
            Some(at) => Resolved::Input(at as u32),
            None => Resolved::Buffer(Arc::clone(storage)),
        }
    }

    /// What the operands of `node` are: those `given`, else its own. `None` if it has none (another
    /// thread is evaluating it). Looks under its lock and takes nothing but references out.
    fn operands(&self, node: &Node, given: Option<&Args>) -> Result<Option<[Resolved; 3]>, Abandoned> {
        let op = node.op();
        let resolve_all = |args: &Args| {
            let mut operands = [Resolved::Unused, Resolved::Unused, Resolved::Unused];
            for (index, (slot, arg)) in operands.iter_mut().zip(args).enumerate().take(op.kind.arity()) {
                *slot = self.resolve(arg, index == 0 && matches!(op.kind, OpKind::Shift(_)))?;
            }
            Ok(Some(operands))
        };
        match given {
            Some(args) => resolve_all(args),
            None => lock(&node.args).as_ref().map_or(Ok(None), resolve_all),
        }
    }

    /// Emits the instruction of the pending `node` with the operands `given` (its own if `None`)
    /// after those of the nodes it reads, and says where its value lives. A node that another
    /// thread is evaluating is waited for and becomes a buffer. The root is `given` its operands
    /// and not kept as a member.
    fn visit(&mut self, node: Arc<Node>, given: Option<&Args>) -> Result<Resolved, Abandoned> {
        let Some(mut operands) = self.operands(&node, given)? else {
            // Another thread is evaluating it right now; wait for its buffer.
            return match node.force() {
                Ok(storage) => Ok(Resolved::Buffer(Arc::clone(storage))),
                Err(error) => Err(Failure::Inherited(Arc::clone(error)).into()),
            };
        };
        for slot in &mut operands {
            if let Resolved::Pending(operand) = slot {
                let operand = Arc::clone(operand);
                // The same node twice (`x * x`) or below an earlier operand was emitted meanwhile.
                let key = Arc::as_ptr(&operand);
                *slot = match self.seen.position(key) {
                    Some(at) => Resolved::Tmp(at),
                    None => self.visit(operand, None)?,
                };
            }
        }
        self.emit(node, &operands, given.is_none())
    }

    /// Appends the instruction of `node`, whose operands are all emitted (`member`: keep the node).
    fn emit(&mut self, node: Arc<Node>, operands: &[Resolved; 3], member: bool) -> Result<Resolved, Abandoned> {
        let op = node.op();
        let mut refs = [Ref::Unused; 3];
        for (index, (slot, operand)) in refs.iter_mut().zip(operands).enumerate().take(op.kind.arity()) {
            let ty = op.operand_ty(index);
            *slot = match operand {
                Resolved::Scalar(scalar) => self.flat.scalar(scalar, ScalarSrc::Const(*scalar)),
                Resolved::Buffer(storage) => self.flat.input(storage, ty),
                Resolved::Input(at) => Ref::Input(*at),
                Resolved::Tmp(at) => {
                    let repeated = operands.iter().take(index).any(|earlier| matches!(earlier, Resolved::Tmp(k) if k == at));
                    if !repeated && let Some(count) = self.readers.get_mut(*at as usize) {
                        *count += 1;
                    }
                    Ref::Tmp(*at)
                }
                Resolved::Unused | Resolved::Pending(_) => Ref::Unused,
            };
        }
        let at = u32::try_from(self.flat.instrs.len()).unwrap_or(u32::MAX);
        self.flat.instrs.push(Instr { op: *op, args: refs });
        self.seen.push(Arc::as_ptr(&node));
        if member {
            self.members.push(node);
            self.readers.push(0);
        }
        Ok(Resolved::Tmp(at))
    }
}

/// Notes the cut of each of `shared`, nodes evaluated before the expression of `root` because
/// pending operations outside it read them too.
pub(super) fn note_shared(root: &Arc<Node>, shared: &[Arc<Node>]) {
    let jit = root.context().jit();
    for node in shared {
        jit.note_cut(node.name, node.location, SplitReason::Shared { weight: node.weight() as usize });
    }
}

/// The nodes of `shared` that no other of them reads. Evaluating those first leaves the others
/// without a reader outside the expression (what made them shared) once the readers that made
/// them shared are evaluated: they are then computed inside those kernels, once, instead of in
/// kernels of their own that nothing is left to read.
pub(super) fn outermost(shared: Vec<Arc<Node>>) -> Vec<Arc<Node>> {
    let outer: Vec<bool> = shared.iter().map(|node| !shared.iter().any(|other| !Arc::ptr_eq(other, node) && other.below_contains(node.id))).collect();
    shared.into_iter().zip(outer).filter_map(|(node, outer)| outer.then_some(node)).collect()
}

/// `shared` and the pending nodes among `candidates` that are its siblings: of the same length,
/// created by the same operation at the same place in the program (the other fields of a record
/// that a loop builds), reading nodes the shared node reads, and not related to it by reading it
/// or being read by it, and read by pending operations outside the program (`inside` tells the
/// nodes of it): a sibling that only the kernels computing it read would be written for nothing,
/// and a scheme whose matrix entries are all made by one helper has hundreds of them. A shared
/// node evaluated alone would leave everything its siblings share with it with readers outside
/// its own expression, and each such node would be evaluated first on its own, level by level;
/// evaluated together they are one kernel.
pub(super) fn with_siblings<'a>(shared: Vec<Arc<Node>>, candidates: impl Iterator<Item = &'a Arc<Node>> + Clone, inside: impl Fn(*const Node) -> bool) -> Vec<Arc<Node>> {
    let mut forced = shared.clone();
    for node in &shared {
        let below = node.below_vec();
        for other in candidates.clone() {
            if other.len() == node.len()
                && other.name == node.name
                && std::ptr::eq(other.location, node.location)
                && other.is_pending()
                && other.has_consumer_outside(&inside)
                && !forced.iter().any(|known| Arc::ptr_eq(known, other))
                && !node.below_contains(other.id)
                && !other.below_contains(node.id)
                // An earlier generation of a field that was assigned into several times is read by
                // the next one: computed inside its kernel, not on its own.
                && !other.readers.any_pending(|weak| weak.upgrade().is_some_and(|reader| reader.name == other.name && std::ptr::eq(reader.location, other.location)))
                && other.below_vec().iter().any(|id| below.binary_search(id).is_ok())
            {
                forced.push(Arc::clone(other));
            }
        }
    }
    forced
}

/// `group` and the pending nodes among `candidates` that the kernel computing `group` evaluates
/// anyway (they are read below a member of the same length) and that pending operations outside
/// that kernel read too. Evaluated on their own first, each would be a kernel of its own before
/// the group's, and what they read that others outside read too a kernel before it, level by
/// level; as outputs of the group's kernel they cost one more store each.
pub(super) fn with_read_below<'a>(group: Vec<Arc<Node>>, candidates: impl Iterator<Item = &'a Arc<Node>>) -> Vec<Arc<Node>> {
    let mut forced = group.clone();
    for other in candidates {
        if other.is_pending()
            && !forced.iter().any(|known| Arc::ptr_eq(known, other))
            && group.iter().any(|node| node.len() == other.len() && node.below_contains(other.id))
            && crate::jit::worth_storing(other)
            && other.consumers.load(Ordering::Relaxed) >= 2
            && !other.inputs().is_empty()
            && other.readers.any_pending(|weak| {
                weak.upgrade().is_some_and(|reader| !group.iter().any(|node| node.id == reader.id || node.below_contains(reader.id)))
            })
        {
            forced.push(Arc::clone(other));
        }
    }
    forced
}

/// Whether the `shared` nodes of the expressions `roots` can be evaluated before them without
/// the program over them reading more buffers than a kernel binds. Each evaluated node is a
/// buffer it reads (besides those it reads below it when others read them too): past the limit
/// the shared nodes are recomputed in the program instead, which is a result just as right.
pub(super) fn evaluation_fits<'a>(roots: impl Iterator<Item = (&'a Arc<Node>, &'a Args)> + Clone, shared: &[Arc<Node>]) -> bool {
    let Some((first, _)) = roots.clone().next() else { return true };
    let operands: Vec<Src> = roots.clone().flat_map(|(root, args)| args.iter().take(root.op().kind.arity()).cloned()).collect();
    crate::jit::count_inputs(&operands, shared).len() + roots.count() <= first.context().jit().max_inputs() + 1
}

/// [`flatten_inner`] for one root without shifted sub-expressions, in one walk (see [`Plain`]).
/// `None` if the expression has one after all.
pub(super) fn flatten_plain(root: &Arc<Node>, args: &Args, tail: Tail) -> Result<Option<Fused>, Failure> {
    loop {
        let mut plain = Plain::with_capacity(root.size());
        let outcome = plain.visit(Arc::clone(root), Some(args));
        match outcome {
            Ok(Resolved::Tmp(_)) => {}
            Ok(_) => return Err(Failure::New(LumaError::Gpu("fused root without an instruction".into()))),
            Err(Abandoned::Failed(failure)) => return Err(failure),
            Err(Abandoned::Shift) => return Ok(None),
        }
        let Plain { mut flat, seen, members, readers } = plain;
        // A node that something outside also reads is evaluated first instead of being
        // recomputed by both. Most have all their readers inside, which is known without
        // looking at them.
        let shared: Vec<Arc<Node>> = members
            .iter()
            .zip(&readers)
            .filter(|&(member, &inside)| {
                member.consumers.load(Ordering::Relaxed) > inside
                    && crate::jit::worth_storing(member)
                    && member.has_consumer_outside(|ptr| seen.contains(ptr))
            })
            .map(|(member, _)| Arc::clone(member))
            .collect();
        if !shared.is_empty() && !is_alone(root) && evaluation_fits(std::iter::once((root, args)), &shared) {
            note_shared(root, &shared);
            force_group(&shared)?;
            continue;
        }
        let outputs = vec![u32::try_from(flat.instrs.len() - 1).unwrap_or(u32::MAX)];
        let ctx = root.context();
        if flat.instrs.len() + flat.inputs.len() > ctx.jit().max_live(ctx.tuning()) {
            flat.instr_nodes = members.iter().map(|member| Some(Arc::clone(member))).chain(Some(Some(Arc::clone(root)))).collect();
        }
        flat.fused_nodes = members;
        if tail.consumes_roots() {
            flat.fused_nodes.push(Arc::clone(root));
        }
        return Ok(Some(flat.finish(tail, outputs)));
    }
}

thread_local! {
    /// The node [`force_alone`] is evaluating on this thread, if any.
    static ALONE: std::cell::Cell<*const Node> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// Whether `root` is being evaluated by [`force_alone`].
pub(super) fn is_alone(root: &Arc<Node>) -> bool {
    ALONE.with(|alone| std::ptr::eq(alone.get(), Arc::as_ptr(root)))
}

/// Restores the previous [`ALONE`] node when dropped.
struct Alone(*const Node);

impl Drop for Alone {
    fn drop(&mut self) {
        ALONE.with(|alone| alone.set(self.0));
    }
}

/// Evaluates `node` as one kernel that recomputes the nodes its expression shares with other
/// pending operations, instead of evaluating those first: what `inline::judge` priced when it
/// chose to evaluate the sub-program `node` computes before the program reading it.
pub(super) fn force_alone(node: &Arc<Node>) -> Result<(), Failure> {
    let _restore = Alone(ALONE.with(|alone| alone.replace(Arc::as_ptr(node))));
    match node.force() {
        Ok(_) => Ok(()),
        Err(error) => Err(Failure::Inherited(Arc::clone(error))),
    }
}
