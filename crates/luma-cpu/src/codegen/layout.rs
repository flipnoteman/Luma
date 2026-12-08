//! Leaf layout of KIR types, and the small structural analyses of statement lists the lowering starts from.

use super::*;

pub(super) fn vty(s: ScalarTy) -> Type {
    match s {
        ScalarTy::F32 | ScalarTy::F16 => F32X4,
        ScalarTy::F64 => F64X2,
        _ => I32X4,
    }
}

fn leaf_scalars(ty: &KirType, structs: &[StructDecl], out: &mut Vec<ScalarTy>) {
    match ty {
        KirType::Scalar(s) | KirType::Atomic(s) => out.push(*s),
        KirType::Vec { elem, lanes } => out.extend(std::iter::repeat_n(*elem, usize::from(*lanes))),
        KirType::Array { elem, len, .. } => {
            for _ in 0..*len {
                leaf_scalars(elem, structs, out);
            }
        }
        KirType::Struct(id) => {
            for f in &structs[*id as usize].fields {
                leaf_scalars(&f.ty, structs, out);
            }
        }
    }
}

pub(super) fn scalars_of(ty: &KirType, structs: &[StructDecl]) -> Vec<ScalarTy> {
    let mut v = Vec::new();
    leaf_scalars(ty, structs, &mut v);
    v
}

pub(super) fn leaf_count(ty: &KirType, structs: &[StructDecl]) -> usize {
    match ty {
        KirType::Scalar(_) | KirType::Atomic(_) => 1,
        KirType::Vec { lanes, .. } => usize::from(*lanes),
        KirType::Array { elem, len, .. } => *len as usize * leaf_count(elem, structs),
        KirType::Struct(id) => structs[*id as usize]
            .fields
            .iter()
            .map(|f| leaf_count(&f.ty, structs))
            .sum(),
    }
}

/// `(byte offset, scalar)` of every leaf of `ty` under the WGSL host-shareable layout.
pub(super) fn layout_leaves(ty: &KirType, structs: &[StructDecl], base: u32, out: &mut Vec<(u32, ScalarTy)>) {
    match ty {
        KirType::Scalar(s) | KirType::Atomic(s) => out.push((base, *s)),
        KirType::Vec { elem, lanes } => {
            for i in 0..u32::from(*lanes) {
                out.push((base + i * elem.size_bytes(), *elem));
            }
        }
        KirType::Array { elem, len, stride } => {
            for i in 0..*len {
                layout_leaves(elem, structs, base + i * stride, out);
            }
        }
        KirType::Struct(id) => {
            for f in &structs[*id as usize].fields {
                layout_leaves(&f.ty, structs, base + f.offset, out);
            }
        }
    }
}

/// Byte size of one leaf in a scratch slot (`f64` 8, everything else 4).
pub(super) fn slot_leaf_bytes(s: ScalarTy) -> u32 {
    if s == ScalarTy::F64 { 8 } else { 4 }
}

pub(super) fn lit_index(e: &Expr) -> Option<u32> {
    match e {
        Expr::LitU32(k) => Some(*k),
        Expr::LitI32(k) if *k >= 0 => Some(*k as u32),
        _ => None,
    }
}

fn lvalue_local(lv: &LValue) -> Option<LocalId> {
    match lv {
        LValue::Local(l) => Some(*l),
        LValue::Index { base, .. } | LValue::Field { base, .. } => lvalue_local(base),
        LValue::Private(_) | LValue::Storage { .. } | LValue::Shared { .. } => None,
    }
}

/// Which of the `n` locals of `body` are defined by exactly one `Let` and written by nothing else.
pub(super) fn let_only_locals(n: usize, body: &[Stmt]) -> Vec<bool> {
    let mut lets = vec![0u32; n];
    let mut written = vec![false; n];
    walk_stmts(body, &mut |s| match s {
        Stmt::Let { local, .. } => lets[local.0 as usize] += 1,
        Stmt::Var { local, .. } => written[local.0 as usize] = true,
        Stmt::Assign { dst, .. } => {
            if let Some(l) = lvalue_local(dst) {
                written[l.0 as usize] = true;
            }
        }
        Stmt::AtomicRmw { dst: Some(d), .. } => written[d.0 as usize] = true,
        Stmt::AtomicCompareExchange {
            dst_old,
            dst_exchanged,
            ..
        } => {
            written[dst_old.0 as usize] = true;
            written[dst_exchanged.0 as usize] = true;
        }
        _ => {}
    });
    lets.iter()
        .zip(&written)
        .map(|(&c, &w)| c == 1 && !w)
        .collect()
}

pub(super) fn expr_has_mem_or_div(e: &Expr) -> bool {
    let mut found = false;
    e.walk(&mut |x| match x {
        Expr::Load { .. }
        | Expr::StorageRead { .. }
        | Expr::SharedLoad { .. }
        | Expr::SharedRead { .. }
        | Expr::AtomicLoad { .. }
        | Expr::UniformRead { .. } => found = true,
        Expr::Binary {
            op: IrBinOp::Div | IrBinOp::Rem,
            ..
        }
        | Expr::Call { .. } => found = true,
        _ => {}
    });
    found
}

/// Which exits (return / break / continue) can reach the root scope of a statement list.
pub(super) fn root_exits(stmts: &[Stmt], in_loop: bool, in_switch: bool, acc: &mut [bool; 3]) {
    for s in stmts {
        match s {
            Stmt::Return(_) => acc[0] = true,
            Stmt::Break if !in_loop && !in_switch => acc[1] = true,
            Stmt::Continue if !in_loop => acc[2] = true,
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                root_exits(then_body, in_loop, in_switch, acc);
                root_exits(else_body, in_loop, in_switch, acc);
            }
            Stmt::Loop {
                body, continuing, ..
            } => {
                root_exits(body, true, in_switch, acc);
                root_exits(continuing, true, in_switch, acc);
            }
            Stmt::Switch { cases, default, .. } => {
                for (_, b, _) in cases {
                    root_exits(b, in_loop, true, acc);
                }
                root_exits(default, in_loop, true, acc);
            }
            _ => {}
        }
    }
}
