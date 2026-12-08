//! Names, literals and the small analyses of a body the emitter starts from.

use std::collections::BTreeSet;

use luma_core::kir::*;

pub(super) fn scalar_name(s: ScalarTy) -> &'static str {
    match s {
        ScalarTy::Bool => "bool",
        ScalarTy::U32 => "uint",
        ScalarTy::I32 => "int",
        ScalarTy::F16 => "half",
        ScalarTy::F32 => "float",
        // MSL has no double: the compiler rejects it loudly.
        ScalarTy::F64 => "double",
    }
}

pub(super) fn vec_name(s: ScalarTy, lanes: u8) -> String {
    if lanes <= 1 { scalar_name(s).to_owned() } else { format!("{}{}", scalar_name(s), lanes) }
}

pub(super) fn uname(t: &KirType) -> String {
    vec_name(ScalarTy::U32, t.lanes())
}

pub(super) fn f32_lit(v: f32) -> String {
    if v.is_nan() {
        "as_type<float>(0x7fc00000u)".into()
    } else if v.is_infinite() {
        if v > 0.0 { "as_type<float>(0x7f800000u)".into() } else { "as_type<float>(0xff800000u)".into() }
    } else if v.is_sign_negative() {
        format!("({v:?}f)")
    } else {
        format!("{v:?}f")
    }
}

pub(super) fn is_vec3(t: &KirType) -> bool {
    matches!(t, KirType::Vec { elem, lanes: 3 } if *elem != ScalarTy::Bool)
}

pub(super) fn pad(out: &mut String, ind: usize) {
    for _ in 0..ind {
        out.push_str("    ");
    }
}

/// Declared at the top level of `body`, so visible to the `continuing` block of the loop.
pub(super) fn top_decls(body: &[Stmt]) -> Vec<LocalId> {
    let mut v = Vec::new();
    for s in body {
        match s {
            Stmt::Let { local, .. } | Stmt::Var { local, .. } => v.push(*local),
            Stmt::AtomicRmw { dst: Some(d), .. } => v.push(*d),
            Stmt::AtomicCompareExchange { dst_old, dst_exchanged, .. } => {
                v.push(*dst_old);
                v.push(*dst_exchanged);
            }
            _ => {}
        }
    }
    v
}

/// A `continue` that targets the loop whose body this is (nested loops excluded).
pub(super) fn has_continue(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::Continue => true,
        Stmt::If { then_body, else_body, .. } => has_continue(then_body) || has_continue(else_body),
        Stmt::Switch { cases, default, .. } => cases.iter().any(|(_, b, _)| has_continue(b)) || has_continue(default),
        _ => false,
    })
}

#[derive(Default, Clone)]
pub(super) struct Res {
    pub(super) grid: bool,
    pub(super) binds: BTreeSet<u32>,
    pub(super) lens: bool,
    pub(super) shared: BTreeSet<u32>,
    pub(super) privs: bool,
    pub(super) calls: BTreeSet<u32>,
}

pub(super) fn lvalue_res(l: &LValue, r: &mut Res) {
    match l {
        LValue::Local(_) => {}
        LValue::Private(_) => r.privs = true,
        LValue::Storage { binding, .. } => {
            r.binds.insert(*binding);
        }
        LValue::Shared { shared, .. } => {
            r.shared.insert(*shared);
        }
        LValue::Index { base, .. } | LValue::Field { base, .. } => lvalue_res(base, r),
    }
}

pub(super) fn atomic_res(t: &AtomicTarget, r: &mut Res) {
    match t {
        AtomicTarget::Storage { binding, .. } => {
            r.binds.insert(*binding);
        }
        AtomicTarget::Shared { shared, .. } => {
            r.shared.insert(*shared);
        }
    }
}

pub(super) fn builtin_attr(b: BuiltinVar) -> &'static str {
    match b {
        BuiltinVar::GlobalInvocationId => "thread_position_in_grid",
        BuiltinVar::LocalInvocationId => "thread_position_in_threadgroup",
        BuiltinVar::LocalInvocationIndex => "thread_index_in_threadgroup",
        BuiltinVar::WorkgroupId => "threadgroup_position_in_grid",
        BuiltinVar::NumWorkgroups => "threadgroups_per_grid",
        BuiltinVar::SubgroupInvocationId => "thread_index_in_simdgroup",
        BuiltinVar::SubgroupSize => "threads_per_simdgroup",
    }
}
