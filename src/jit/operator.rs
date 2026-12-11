//! Elementwise expressions of two arguments as WGSL functions, the operator of a scan.

use std::fmt::Write;
use std::sync::Arc;

use crate::array::{Failure, Storage};
use crate::builtin::BinOp;
use crate::gpu::lock;

use super::codegen::{expression, NO_NAMES};
use super::program::{flatten, Ref, Tail};
use super::{ElemTy, Node, OpKind};

/// `fn op(x0: T, x1: T) -> T` and the scalars it reads.
pub(crate) struct Operator {
    /// The WGSL function `op`; its scalars are the uniform fields `p.s{k}` of `scalar_tys[k]`.
    pub source: String,
    pub scalar_tys: Vec<ElemTy>,
    /// The bit patterns of the scalars, in the order of `scalar_tys`.
    pub scalars: Vec<u32>,
    /// The operator is `min` or `max` of its two arguments: it picks one of them, so a scan of it
    /// gives the same result however it groups its operands (a sum of floats does not).
    pub extremum: bool,
    /// What the operator's kernels are found by: a hash of `source` and `scalar_tys` (what the kernels of a scan are a function of),
    /// made once, when the operator is made, so that a scan call finds its kernels by hashing three words, not the source.
    pub id: u64,
}

impl Operator {
    pub(crate) fn new(source: String, scalar_tys: Vec<ElemTy>, scalars: Vec<u32>, extremum: bool) -> Self {
        let mut bytes = source.as_bytes().to_vec();
        bytes.extend(scalar_tys.iter().map(|ty| *ty as u8));
        let id = luma_core::hal::cache::fnv1a(&bytes);
        Operator { source, scalar_tys, scalars, extremum, id }
    }
}

/// `node = op(a, b)` as the WGSL function `fn op(x0: T, x1: T) -> T`, its scalars being the uniform
/// fields `p.s{k}`. `Ok(None)` if it is not an elementwise expression of `a` and `b` alone.
pub(crate) fn operator_source(
    node: &Arc<Node>,
    a: &Arc<Storage>,
    b: &Arc<Storage>,
) -> Result<Option<Operator>, Failure> {
    let Some(args) = lock(&node.args).take() else { return Ok(None) };
    let fused = flatten(&[(Arc::clone(node), args)], Tail::Store)?;
    let key = &fused.key;
    let Some(last) = key.instrs.len().checked_sub(1) else { return Ok(None) };
    let bad = !key.subs.is_empty()
        || key.outputs != [last as u32]
        || key.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Shift(_) | OpKind::Generate(_) | OpKind::Classify(_)));
    if bad {
        return Ok(None);
    }
    // Which argument each input of the program is.
    let mut slots = Vec::with_capacity(fused.inputs.len());
    for input in &fused.inputs {
        if Arc::ptr_eq(input, a) {
            slots.push("x0");
        } else if Arc::ptr_eq(input, b) {
            slots.push("x1");
        } else {
            return Ok(None);
        }
    }
    let ty = key.instrs[last].op.out_ty().wgsl();
    let mut source = format!("fn op(x0: {ty}, x1: {ty}) -> {ty} {{\n");
    for (k, slot) in slots.iter().enumerate() {
        let _ = writeln!(source, "    let a{k}: {} = {slot};", key.input_tys[k].wgsl());
    }
    for (k, instr) in key.instrs.iter().enumerate() {
        let value = expression(instr, "0u", false, &NO_NAMES);
        let _ = writeln!(source, "    let t{k}: {} = {value};", instr.op.out_ty().wgsl());
    }
    let _ = writeln!(source, "    return t{last};\n}}");
    let extremum = key.instrs.len() == 1
        && matches!(key.instrs[0].op.kind, OpKind::Binary(BinOp::Min | BinOp::Max))
        && matches!(key.instrs[0].args[..2], [Ref::Input(_), Ref::Input(_)]);
    Ok(Some(Operator::new(source, key.scalar_tys.clone(), fused.scalars.clone(), extremum)))
}
