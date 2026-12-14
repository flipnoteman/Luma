//! The host interpreter: operands, the expression evaluator and the view mapping.

use std::sync::Arc;

use crate::array::{Array, Storage};
use crate::builtin::BinOp;
use crate::context::Context;
use crate::gpu::hash::FxMap;
use crate::gpu_type::GpuType;
use crate::jit::{Edge, ElemTy, Gen, Node, OpKind, ShiftKind, Src, ViewMap};

use super::{Eval, load, MAX_HOST_ELEMS, MAX_WORK, store_words, supported, Words};
use super::scalar::{binary, cast_fn, classify, compare, unary};

/// An operand of an operation: one value for every element, or one per element.
#[derive(Clone)]
pub(super) enum Opnd {
    Scalar(u32),
    Arr(Words),
}

impl Opnd {
    #[inline(always)]
    pub(super) fn at(&self, i: usize) -> u32 {
        match self {
            Opnd::Scalar(v) => *v,
            Opnd::Arr(words) => words[i],
        }
    }
}

pub(super) fn zip(len: usize, a: &Opnd, b: &Opnd, c: &Opnd, f: impl Fn(u32, u32, u32) -> u32) -> Vec<u32> {
    match (a, b, c) {
        (Opnd::Arr(a), Opnd::Arr(b), Opnd::Scalar(c)) => a[..len].iter().zip(&b[..len]).map(|(&x, &y)| f(x, y, *c)).collect(),
        (Opnd::Arr(a), Opnd::Scalar(b), Opnd::Scalar(c)) => a[..len].iter().map(|&x| f(x, *b, *c)).collect(),
        (Opnd::Scalar(a), Opnd::Arr(b), Opnd::Scalar(c)) => b[..len].iter().map(|&y| f(*a, y, *c)).collect(),
        (Opnd::Arr(a), Opnd::Arr(b), Opnd::Arr(c)) => (0..len).map(|i| f(a[i], b[i], c[i])).collect(),
        _ => (0..len).map(|i| f(a.at(i), b.at(i), c.at(i))).collect(),
    }
}

impl<'a> Eval<'a> {
    pub(super) fn new(ctx: &'a Context) -> Self {
        Eval { ctx, nodes: FxMap::default(), bufs: FxMap::default(), work: 0 }
    }

    fn charge(&mut self, n: usize) -> Option<()> {
        self.work += n;
        (self.work <= MAX_WORK).then_some(())
    }

    fn buffer(&mut self, storage: &Storage) -> Option<Words> {
        if let Some(words) = self.bufs.get(&storage.id()) {
            return Some(Arc::clone(words));
        }
        if storage.len() > MAX_HOST_ELEMS {
            return None;
        }
        self.charge(storage.len())?;
        let words = Arc::new(load(storage)?);
        self.bufs.insert(storage.id(), Arc::clone(&words));
        Some(words)
    }

    /// Whether `node` can be evaluated as far as its leaves go: every buffer it reads is held where the host reads it now, every
    /// deferred value it reads can run there, and the work is within the budget. Computes and allocates nothing, so an expression that
    /// reads a result still on the device is turned down before any of it is evaluated.
    pub(super) fn feasible(&self, node: &Arc<Node>) -> bool {
        let mut plan = Plan { ev: self, known: FxMap::default(), buffers: FxMap::default(), work: self.work };
        plan.node(node)
    }

    pub(super) fn src(&mut self, src: &Src, len: usize) -> Option<Opnd> {
        let words = match src {
            Src::Scalar(s) => return supported(s.ty).then_some(Opnd::Scalar(s.bits as u32)),
            Src::Buffer(storage) => self.buffer(storage)?,
            Src::Node(node) => self.node(node)?,
        };
        (words.len() == len).then_some(Opnd::Arr(words))
    }

    /// The value of a scalar operand.
    fn scalar(src: &Src) -> Option<u32> {
        match src {
            Src::Scalar(s) if supported(s.ty) => Some(s.bits as u32),
            _ => None,
        }
    }

    pub(super) fn node(&mut self, node: &Arc<Node>) -> Option<Words> {
        if let Some(words) = self.nodes.get(&node.id()) {
            return Some(Arc::clone(words));
        }
        if node.len() > MAX_HOST_ELEMS || node.failure().is_some() || node.is_looped() || !supported(node.op().out_ty()) {
            return None;
        }
        let words = if let Some(storage) = node.evaluated() {
            self.buffer(storage)?
        } else if let Some(reduced) = node.deferred_value() {
            let storage = reduced.host_result(self.ctx)?;
            self.buffer(&storage)?
        } else {
            let args = node.operands()?;
            self.charge(node.len())?;
            let computed = Arc::new(self.compute(node, &args)?);
            if node.has_consumer_outside(|_| false)
                && let Some(storage) = store_words(self.ctx, node.len(), node.op().out_ty(), &computed)
            {
                self.bufs.insert(storage.id(), Arc::clone(&computed));
                node.finish_shared(storage);
            }
            computed
        };
        if words.len() != node.len() {
            return None;
        }
        self.nodes.insert(node.id(), Arc::clone(&words));
        Some(words)
    }

    /// The words of any array that is host resident or computable on the host.
    pub(super) fn array<T: GpuType>(&mut self, array: &Array<T>) -> Option<Words> {
        let words = if let Some(node) = array.pending() {
            if !self.feasible(node) {
                return None;
            }
            let words = self.node(node)?;
            if node.is_pending()
                && let Some(storage) = store_words(self.ctx, node.len(), node.op().out_ty(), &words)
            {
                self.bufs.insert(storage.id(), Arc::clone(&words));
                node.finish_shared(storage);
            }
            words
        } else if let Some(reduced) = array.structured() {
            match reduced.result_if_recorded() {
                Some(Ok(storage)) => self.buffer(storage)?,
                Some(Err(_)) => return None,
                None => { let storage = reduced.host_result(self.ctx)?; self.buffer(&storage)? }
            }
        } else if let Some(storage) = array.storage_if_valid() {
            self.buffer(storage)?
        } else {
            self.buffer(array.held()?.latest().evaluated()?)?
        };
        (words.len() == array.len()).then_some(words)
    }

    fn compute(&mut self, node: &Arc<Node>, args: &[Src; 3]) -> Option<Vec<u32>> {
        let op = node.op();
        let (ty, len) = (op.ty, node.len());
        if !supported(ty) {
            return None;
        }
        let none = Opnd::Scalar(0);
        let operand = |this: &mut Self, j: usize| if j < op.kind.arity() { this.src(&args[j], len) } else { Some(none.clone()) };
        match op.kind {
            OpKind::Generate(kind) => self.generate(kind, ty, len, args),
            OpKind::Shift(kind) => self.shift(kind, op.ty, len, args),
            kind => {
                let (a, b, c) = (operand(self, 0)?, operand(self, 1)?, operand(self, 2)?);
                Some(match kind {
                    OpKind::Unary(u) => {
                        u.expr_for(ty)?;
                        if u.needs_helper() || ty == ElemTy::F64 {
                            return None;
                        }
                        zip(len, &a, &b, &c, |x, _, _| unary(u, ty, x))
                    }
                    OpKind::Binary(bin) => {
                        bin.expr_for(ty)?;
                        if bin.needs_helper() || bin == BinOp::Mod || ty == ElemTy::F64 {
                            return None;
                        }
                        zip(len, &a, &b, &c, |x, y, _| binary(bin, ty, x, y))
                    }
                    OpKind::Compare(cmp) => zip(len, &a, &b, &c, |x, y, _| compare(cmp, ty, x, y)),
                    OpKind::Classify(class) => {
                        if ty != ElemTy::F32 {
                            return None;
                        }
                        zip(len, &a, &b, &c, |x, _, _| classify(class, x))
                    }
                    OpKind::Powf => {
                        if ty != ElemTy::F32 {
                            return None;
                        }
                        zip(len, &a, &b, &c, |x, y, _| f32::from_bits(x).powf(f32::from_bits(y)).to_bits())
                    }
                    OpKind::Clamp => match ty {
                        ElemTy::F32 => zip(len, &a, &b, &c, |x, lo, hi| f32::from_bits(x).max(f32::from_bits(lo)).min(f32::from_bits(hi)).to_bits()),
                        ElemTy::I32 => zip(len, &a, &b, &c, |x, lo, hi| (x as i32).max(lo as i32).min(hi as i32) as u32),
                        _ => zip(len, &a, &b, &c, |x, lo, hi| x.max(lo).min(hi)),
                    },
                    OpKind::Select => zip(len, &a, &b, &c, |cond, x, y| if cond != 0 { x } else { y }),
                    OpKind::Cast(to) => {
                        let cast = cast_fn(ty, to)?;
                        zip(len, &a, &b, &c, |x, _, _| cast(x))
                    }
                    OpKind::Generate(_) | OpKind::Shift(_) | OpKind::Part(_) | OpKind::Make | OpKind::Call { .. } => return None,
                })
            }
        }
    }

    fn generate(&mut self, kind: Gen, ty: ElemTy, len: usize, args: &[Src; 3]) -> Option<Vec<u32>> {
        let shaped = |coord: u32| match ty {
            ElemTy::F32 => Some((coord as f32).to_bits()),
            ElemTy::U32 | ElemTy::I32 => Some(coord),
            _ => None,
        };
        // Bools have no generators.
        shaped(0)?;
        let at = |i: usize| i as u32;
        match kind {
            Gen::Index => Some((0..len).map(|i| shaped(at(i)).unwrap_or(0)).collect()),
            Gen::RangePow2 => {
                let (shift, mask) = (Self::scalar(&args[0])?, Self::scalar(&args[1])?);
                Some((0..len).map(|i| shaped(at(i).wrapping_shr(shift) & mask).unwrap_or(0)).collect())
            }
            Gen::RangeConst { stride, size, .. } => {
                if stride == 0 || size == 0 {
                    return None;
                }
                Some((0..len).map(|i| shaped((at(i) / stride) % size).unwrap_or(0)).collect())
            }
            Gen::Linspace => {
                if ty != ElemTy::F32 {
                    return None;
                }
                let (start, step) = (f32::from_bits(Self::scalar(&args[0])?), f32::from_bits(Self::scalar(&args[1])?));
                Some((0..len).map(|i| (start + (i as f32) * step).to_bits()).collect())
            }
            Gen::Bits | Gen::Uniform | Gen::Normal | Gen::ParamRange { .. } => None,
        }
    }

    fn shift(&mut self, kind: ShiftKind, ty: ElemTy, len: usize, args: &[Src; 3]) -> Option<Vec<u32>> {
        if !supported(ty) {
            return None;
        }
        match kind {
            ShiftKind::Linear => {
                let (s, total) = (Self::scalar(&args[1])? as usize, Self::scalar(&args[2])? as usize);
                let src = self.src(&args[0], len)?;
                if total != len || s > len {
                    return None;
                }
                Some((0..len).map(|i| src.at(if i < s { i + (len - s) } else { i - s })).collect())
            }
            ShiftKind::Dims { dims, shifts } => {
                let d = dims.map(|d| d as usize);
                if d.contains(&0) || d.iter().product::<usize>() != len {
                    return None;
                }
                let src = self.src(&args[0], len)?;
                let strides = [1, d[0], d[0] * d[1], d[0] * d[1] * d[2]];
                Some(
                    (0..len)
                        .map(|i| {
                            let mut at = 0;
                            for a in 0..4 {
                                let c = (i / strides[a]) % d[a];
                                at += ((c + d[a] - (shifts[a] as usize % d[a])) % d[a]) * strides[a];
                            }
                            src.at(at)
                        })
                        .collect(),
                )
            }
            ShiftKind::View { map, edge } => {
                let src_len: usize = map.src.iter().map(|&d| d as usize).product();
                if map.out_len() != len {
                    return None;
                }
                let src = self.src(&args[0], src_len)?;
                let fill = if edge == Edge::Fill { Self::scalar(&args[1])? } else { 0 };
                view_words(&src, src_len, &map, edge, fill)
            }
            ShiftKind::Take { len: src_len } => {
                let src_len = src_len as usize;
                let src = self.src(&args[0], src_len)?;
                let indices = self.src(&args[1], len)?;
                let top = src_len.checked_sub(1)?;
                Some((0..len).map(|i| src.at((indices.at(i) as usize).min(top))).collect())
            }
            ShiftKind::ParamView { .. } | ShiftKind::ParamTake { .. } | ShiftKind::ParamDims { .. } => None,
        }
    }
}

fn mirror(c: i64, n: i64) -> i64 {
    let a = if c < 0 { -c - 1 } else { c };
    let b = if a >= n { 2 * n - 1 - a } else { a };
    b.clamp(0, n - 1)
}

/// The elements of `src` (`src_len` of them, laid out as `map.src`) that `map` reads, `edge`
/// deciding what coordinates outside read. `None` for a view that reads outside without an edge.
fn view_words(src: &Opnd, src_len: usize, map: &ViewMap, edge: Edge, fill: u32) -> Option<Vec<u32>> {
    let out = map.out.map(|d| d as usize);
    let sd = map.src.map(|d| d as usize);
    if sd.contains(&0) || out.contains(&0) || sd.iter().product::<usize>() != src_len {
        return None;
    }
    let sstride = [1, sd[0], sd[0] * sd[1], sd[0] * sd[1] * sd[2]];
    let total: usize = out.iter().product();
    let mut result = Vec::with_capacity(total);
    if edge == Edge::None {
        for (a, &extent) in sd.iter().enumerate() {
            let (lo, hi) = map.ends(a);
            if lo < 0 || hi < 0 || lo >= extent as i64 || hi >= extent as i64 {
                return None;
            }
        }
        let base0: i64 = (0..4).map(|a| i64::from(map.axes[a].start) * sstride[a] as i64).sum();
        let step_for = |dim: u8| -> i64 {
            (0..4).filter(|&a| map.axes[a].from == dim).map(|a| i64::from(map.axes[a].step) * sstride[a] as i64).sum()
        };
        let [st0, st1, st2, st3] = [0, 1, 2, 3].map(step_for);
        for c3 in 0..out[3] as i64 {
            let b3 = base0 + c3 * st3;
            for c2 in 0..out[2] as i64 {
                let b2 = b3 + c2 * st2;
                for c1 in 0..out[1] as i64 {
                    let mut at = b2 + c1 * st1;
                    if st0 == 0 {
                        result.extend(std::iter::repeat_n(src.at(at as usize), out[0]));
                    } else if st0 == 1
                        && let Opnd::Arr(w) = src
                    {
                        let u = at as usize;
                        result.extend_from_slice(&w[u..u + out[0]]);
                    } else {
                        for _ in 0..out[0] {
                            result.push(src.at(at as usize));
                            at += st0;
                        }
                    }
                }
            }
        }
        return Some(result);
    }
    for c3 in 0..out[3] {
        for c2 in 0..out[2] {
            for c1 in 0..out[1] {
                for c0 in 0..out[0] {
                    let c = [c0, c1, c2, c3];
                    let (mut at, mut filled) = (0usize, false);
                    for a in 0..4 {
                        let axis = map.axes[a];
                        let raw = i64::from(axis.start) + i64::from(axis.step) * c[axis.from as usize] as i64;
                        let n = sd[a] as i64;
                        let inside = (0..n).contains(&raw);
                        let coord = match edge {
                            Edge::None if !inside => return None,
                            Edge::None => raw,
                            Edge::Fill if !inside => {
                                filled = true;
                                0
                            }
                            Edge::Fill => raw,
                            Edge::Clamp => raw.clamp(0, n - 1),
                            Edge::Mirror => mirror(raw, n),
                            Edge::Wrap => raw.rem_euclid(n),
                        };
                        at += coord as usize * sstride[a];
                    }
                    result.push(if filled { fill } else { src.at(at) });
                }
            }
        }
    }
    Some(result)
}

/// The walk of [`Eval::feasible`].
struct Plan<'e, 'a> {
    ev: &'e Eval<'a>,
    known: FxMap<u64, bool>,
    /// The buffers seen (a buffer read twice is charged once, as [`Eval::buffer`] does).
    buffers: FxMap<u64, bool>,
    work: usize,
}

impl Plan<'_, '_> {
    fn charge(&mut self, n: usize) -> bool {
        self.work += n;
        self.work <= MAX_WORK
    }

    fn buffer(&mut self, storage: &Storage) -> bool {
        if self.ev.bufs.contains_key(&storage.id()) {
            return true;
        }
        if let Some(&known) = self.buffers.get(&storage.id()) {
            return known;
        }
        let layout = storage.layout();
        let ok = storage.len() <= MAX_HOST_ELEMS
            && self.charge(storage.len())
            && (layout.is_bits() || (layout.stride() == 4 && !layout.is_packed()))
            && storage.with_host_bytes(|_| ()).is_some();
        self.buffers.insert(storage.id(), ok);
        ok
    }

    fn src(&mut self, src: &Src) -> bool {
        match src {
            Src::Scalar(s) => supported(s.ty),
            Src::Buffer(storage) => self.buffer(storage),
            Src::Node(node) => self.node(node),
        }
    }

    fn node(&mut self, node: &Arc<Node>) -> bool {
        if self.ev.nodes.contains_key(&node.id()) {
            return true;
        }
        if let Some(&known) = self.known.get(&node.id()) {
            return known;
        }
        let ok = self.node_ok(node);
        self.known.insert(node.id(), ok);
        ok
    }

    fn node_ok(&mut self, node: &Arc<Node>) -> bool {
        if node.len() > MAX_HOST_ELEMS || node.failure().is_some() || node.is_looped() || !supported(node.op().out_ty()) {
            return false;
        }
        if let Some(storage) = node.evaluated() {
            return self.buffer(storage);
        }
        if let Some(reduced) = node.deferred_value() {
            return reduced.host_feasible(self.ev.ctx);
        }
        let Some(args) = node.operands() else { return false };
        // The operands past the operation's arity are not read.
        self.charge(node.len()) && args.iter().take(node.op().kind.arity()).all(|src| self.src(src))
    }
}
