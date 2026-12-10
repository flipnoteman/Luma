//! The recipes: the program a graph shape flattened to once, replayed for graphs of the same signature.

use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::Ordering;

#[cfg(any(test, debug_assertions))]
use crate::array::Failure;
use crate::array::Storage;
use smallvec::SmallVec;

use crate::gpu::hash::FxMap;

use crate::jit::{
    ElemTy, JitState, Node, Op, Src,
    lock,
};

use super::instr::{Instr, Tail};
use super::key::{Fused, FusedKey};
use super::graph::{Graph, NONE};
use super::flatten::ScalarSrc;
use super::driver::Recorded;
#[cfg(any(test, debug_assertions))]
use super::driver::emit_program;

/// Where an operand of a graph stands in the program built from it, by what that program
/// depends on: scalars by type (their values are not part of the program), buffers by the order
/// they are first read in (two reads of one buffer are one input), pending nodes by item.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgSig {
    Unused,
    Scalar(ElemTy),
    Input(u32),
    Item(u32),
}

impl ArgSig {
    fn code(self) -> u64 {
        match self {
            ArgSig::Unused => 0,
            ArgSig::Scalar(ty) => 1 | (ty as u64) << 8,
            ArgSig::Input(k) => 2 | u64::from(k) << 8,
            ArgSig::Item(k) => 3 | u64::from(k) << 8,
        }
    }
}

#[derive(PartialEq)]
struct ItemSig {
    len: usize,
    args: [ArgSig; 3],
}

/// Everything the program built from a graph is a function of, besides the buffers it reads and
/// the values of its scalars: two graphs with the same signature flatten to the same program.
#[derive(PartialEq)]
pub(super) struct Signature {
    hash: u64,
    items: Vec<ItemSig>,
    roots: SmallVec<[u32; 4]>,
    tail: Tail,
}

impl Graph {
    /// The signature of the graph of the roots `root_at`; `None` if an operand is a node that
    /// has no buffer (and is not an item), which the program then depends on.
    pub(super) fn signature(&self, root_at: &[u32], tail: Tail) -> Option<Signature> {
        use std::hash::{Hash, Hasher};
        let mut buffers: SmallVec<[*const Storage; 8]> = SmallVec::new();
        let mut canon = |storage: &Arc<Storage>| -> u32 {
            let ptr = Arc::as_ptr(storage);
            let at = buffers.iter().position(|&known| known == ptr).unwrap_or_else(|| {
                buffers.push(ptr);
                buffers.len() - 1
            });
            u32::try_from(at).unwrap_or(u32::MAX)
        };
        let mut hasher = crate::gpu::hash::FxHasher::default();
        let mut items = Vec::with_capacity(self.items.len());
        for item in &self.items {
            let mut args = [ArgSig::Unused; 3];
            for (index, (slot, arg)) in args.iter_mut().zip(&item.args).enumerate().take(usize::from(item.arity)) {
                *slot = match (arg, item.kids[index]) {
                    (Src::Scalar(scalar), _) => ArgSig::Scalar(scalar.ty),
                    (Src::Buffer(storage), _) => ArgSig::Input(canon(storage)),
                    (Src::Node(_), kid) if kid != NONE => ArgSig::Item(kid),
                    (Src::Node(node), _) => ArgSig::Input(canon(node.evaluated()?)),
                };
            }
            let (op, len) = (&item.node.op, item.node.len);
            op.hash(&mut hasher);
            hasher.write_usize(len);
            for arg in args {
                hasher.write_u64(arg.code());
            }
            items.push(ItemSig { len, args });
        }
        root_at.hash(&mut hasher);
        tail.hash(&mut hasher);
        Some(Signature { hash: hasher.finish(), items, roots: SmallVec::from_slice(root_at), tail })
    }
}

/// The program built from a graph, to be built again from another graph with the same
/// [`Signature`] without walking it: the program itself (the instructions every equal program
/// shares), and where the buffers, scalars and nodes of the program come from in the graph (by
/// item).
pub(in crate::jit) struct Recipe {
    /// The operation of every item of the graph the recipe was made from: a graph has the
    /// recipe's signature only if its items have these (the signature hashes them, and the hash
    /// is not what decides).
    ops: Vec<Op>,
    sig: Signature,
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    input_tys: Vec<ElemTy>,
    scalar_tys: Vec<ElemTy>,
    outputs: Vec<u32>,
    guard: Option<u32>,
    shape: u64,
    inputs: Vec<(u32, u8)>,
    scalars: Vec<ScalarSrc>,
    aliases: Vec<(u32, ScalarSrc)>,
    fused: Vec<u32>,
    instr_items: Vec<u32>,
    sub_roots: Vec<u32>,
}

impl Recipe {
    pub(super) fn new(sig: Signature, graph: &Graph, fused: &Fused, recorded: Recorded) -> Option<Recipe> {
        let Recorded { record, fused_items, instr_items, sub_root_items } = recorded;
        (record.inputs.len() == fused.inputs.len()).then(|| Recipe {
            sig,
            ops: graph.items.iter().map(|item| item.node.op).collect(),
            instrs: Arc::clone(&fused.key.instrs),
            subs: Arc::clone(&fused.key.subs),
            input_tys: fused.key.input_tys.clone(),
            scalar_tys: fused.key.scalar_tys.clone(),
            outputs: fused.key.outputs.clone(),
            guard: fused.key.guard,
            shape: fused.key.shape,
            inputs: record.inputs,
            scalars: record.scalars,
            aliases: record.aliases,
            fused: fused_items,
            instr_items,
            sub_roots: sub_root_items,
        })
    }

    /// The program over the buffers, scalars and nodes of `graph`, which has this recipe's
    /// signature. `None` if the graph does not have what the program reads (a node that is not
    /// evaluated any more), if scalars that were equal when it was recorded (one slot) are not
    /// any more, or if scalars recorded in different slots are equal now (the flattening would
    /// share a slot).
    pub(super) fn instantiate(&self, graph: &Graph, tail: Tail) -> Option<Fused> {
        let operand = |item: u32, slot: u8| graph.items.get(item as usize).and_then(|item| item.args.get(usize::from(slot)));
        let mut inputs = Vec::with_capacity(self.inputs.len());
        for &(item, slot) in &self.inputs {
            inputs.push(match operand(item, slot)? {
                Src::Buffer(storage) => Arc::clone(storage),
                Src::Node(node) => Arc::clone(node.evaluated()?),
                Src::Scalar(_) => return None,
            });
        }
        let value = |source: ScalarSrc| match source {
            ScalarSrc::Const(scalar) => Some(scalar),
            ScalarSrc::Operand(item, slot) => match operand(item, slot)? {
                Src::Scalar(scalar) => Some(*scalar),
                _ => None,
            },
        };
        let mut scalars: Vec<u32> = Vec::with_capacity(self.scalar_tys.len());
        // (type, start, end) of each slot's words in `scalars`, to spot scalars that now are equal.
        let mut seen: SmallVec<[(ElemTy, usize, usize); 8]> = SmallVec::with_capacity(self.scalars.len());
        for &source in &self.scalars {
            let scalar = value(source)?;
            let words = &scalar.words()[..scalar.ty.slots()];
            if seen.iter().any(|&(ty, from, to)| ty == scalar.ty && scalars[from..to] == *words) {
                return None;
            }
            let from = scalars.len();
            scalars.extend_from_slice(words);
            seen.push((scalar.ty, from, scalars.len()));
        }
        for &(at, source) in &self.aliases {
            let scalar = value(source)?;
            let words = &scalar.words()[..scalar.ty.slots()];
            if scalars.get(at as usize..at as usize + words.len()) != Some(words) {
                return None;
            }
        }
        if self.guard.is_some() {
            scalars.push(0);
        }
        if scalars.len() != self.scalar_tys.len() {
            return None;
        }
        let node = |at: u32| graph.items.get(at as usize).map(|item| Arc::clone(&item.node));
        let fused_nodes: Option<Vec<Arc<Node>>> = self.fused.iter().map(|&at| node(at)).collect();
        let sub_roots: Option<Vec<Arc<Node>>> = self.sub_roots.iter().map(|&at| node(at)).collect();
        let instr_nodes: Option<Vec<Option<Arc<Node>>>> =
            self.instr_items.iter().map(|&at| if at == NONE { Some(None) } else { node(at).map(Some) }).collect();
        Some(Fused {
            key: FusedKey {
                shape: self.shape,
                instrs: Arc::clone(&self.instrs),
                input_tys: self.input_tys.clone(),
                scalar_tys: self.scalar_tys.clone(),
                subs: Arc::clone(&self.subs),
                outputs: self.outputs.clone(),
                tail,
                in_place: Vec::new(),
                runs: false,
                spans: Vec::new(),
                tile: None,
                staging: None,
                guard: self.guard,
                params: None,
                coarsen: 1,
                vec: 1,
            },
            inputs,
            scalars,
            fused_nodes: fused_nodes?,
            instr_nodes: instr_nodes?,
            sub_roots: sub_roots?,
        })
    }
}

/// The recipes of a context by the hash of their signatures.
#[derive(Default)]
pub(in crate::jit) struct RecipeTable {
    map: FxMap<u64, Vec<Arc<Recipe>>>,
    /// Items in the signatures kept.
    items: usize,
}

impl std::fmt::Debug for RecipeTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecipeTable({} signatures, {} items)", self.map.len(), self.items)
    }
}

/// Signatures kept before the table starts again.
const RECIPE_ITEMS: usize = 60_000;

impl JitState {
    /// The recipe whose signature is `signature`, if one was kept (`graph` is the graph the
    /// signature is of).
    pub(super) fn recipe(&self, signature: &Signature, graph: &Graph) -> Option<Arc<Recipe>> {
        let found = lock(&self.recipes)
            .map
            .get(&signature.hash)?
            .iter()
            .find(|recipe| recipe.sig == *signature && recipe.ops.iter().zip(&graph.items).all(|(op, item)| *op == item.node.op))
            .cloned();
        #[cfg(test)]
        if found.is_some() {
            self.recipe_hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    pub(super) fn keep_recipe(&self, recipe: Recipe) {
        let mut table = lock(&self.recipes);
        if table.items + recipe.sig.items.len() > RECIPE_ITEMS {
            table.map.clear();
            table.items = 0;
        }
        table.items += recipe.sig.items.len();
        table.map.entry(recipe.sig.hash).or_default().push(Arc::new(recipe));
    }
}

/// Checks a program made from a recipe against the one flattening the graph builds.
#[cfg(any(test, debug_assertions))]
pub(super) fn verify_recipe(graph: &Graph, root_at: &[u32], tail: Tail, fast: &Fused) -> Result<(), Failure> {
    let passes = graph.passes(root_at);
    let (slow, _) = emit_program(graph, root_at, &passes.members, passes.shifted, tail, false)?;
    let same_nodes = |a: &[Arc<Node>], b: &[Arc<Node>]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y));
    let same_inputs = fast.inputs.len() == slow.inputs.len() && fast.inputs.iter().zip(&slow.inputs).all(|(x, y)| Arc::ptr_eq(x, y));
    let same_instr_nodes = fast.instr_nodes.len() == slow.instr_nodes.len()
        && fast.instr_nodes.iter().zip(&slow.instr_nodes).all(|(x, y)| match (x, y) {
            (Some(x), Some(y)) => Arc::ptr_eq(x, y),
            (None, None) => true,
            _ => false,
        });
    assert!(
        fast.key == slow.key
            && fast.scalars == slow.scalars
            && same_inputs
            && same_nodes(&fast.fused_nodes, &slow.fused_nodes)
            && same_nodes(&fast.sub_roots, &slow.sub_roots)
            && same_instr_nodes,
        "a program made from a recipe differs from the flattened one:\nrecipe {fast:?}\nflattened {slow:?}"
    );
    Ok(())
}
