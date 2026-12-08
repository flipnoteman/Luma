//! Tests of the NVVM IR emitter.

use super::*;
use super::analysis::ssa_locals;

fn build(f: impl FnOnce(&mut ModuleBuilder)) -> KernelModule {
    let mut mb = ModuleBuilder::new("t", "main", [64, 1, 1]);
    f(&mut mb);
    mb.finish()
}

#[test]
fn inline_uniform_budget_and_fallback() {
    let m = build(|mb| {
        let arr = |n| KirType::Array { elem: Box::new(KirType::U32), len: n, stride: 4 };
        mb.add_uniform("a", arr(750));
        mb.add_uniform("b", arr(750));
        mb.add_uniform("big", arr(2000));
        mb.add_storage_read_write("out", KirType::U32);
        mb.entry_builder().finish();
    });
    let t = emit(&m, None);
    assert_eq!(
        t.param_abis,
        vec![CudaArgAbi::InlineUniform { size: 3000 }, CudaArgAbi::UniformPtr, CudaArgAbi::UniformPtr, CudaArgAbi::DevicePtr]
    );
}

#[test]
fn uniform_inline_limit_edges() {
    let arr = |n| KirType::Array { elem: Box::new(KirType::U32), len: n, stride: 4 };
    let at_limit = build(|mb| {
        mb.add_uniform("u", arr(896));
        mb.add_storage_read_write("out", KirType::U32);
        mb.entry_builder().finish();
    });
    assert_eq!(emit(&at_limit, None).param_abis, vec![CudaArgAbi::InlineUniform { size: 3584 }, CudaArgAbi::DevicePtr]);
    let over = build(|mb| {
        mb.add_uniform("u", arr(900));
        mb.add_storage_read_write("out", KirType::U32);
        mb.entry_builder().finish();
    });
    assert_eq!(emit(&over, None).param_abis, vec![CudaArgAbi::UniformPtr, CudaArgAbi::DevicePtr]);
    // Alignment padding counts: an align-16 uniform after an 8-byte pointer pads to 32.
    let aligned = build(|mb| {
        let s = mb.add_struct_layout("A", &[("v", KirType::vec(ScalarTy::F32, 4)), ("pad", arr(892))]);
        mb.add_storage_read_write("out", KirType::U32);
        mb.add_uniform("u", KirType::Struct(s));
        mb.entry_builder().finish();
    });
    let t = emit(&aligned, None);
    assert_eq!(t.param_abis, vec![CudaArgAbi::DevicePtr, CudaArgAbi::InlineUniform { size: 3584 }]);
}

fn local(i: u32) -> Box<Expr> {
    Box::new(Expr::Local(LocalId(i)))
}

fn lit(v: u32) -> Box<Expr> {
    Box::new(Expr::LitU32(v))
}

fn add(a: Box<Expr>, b: Box<Expr>) -> Expr {
    Expr::Binary { op: IrBinOp::Add, lhs: a, rhs: b, ty: KirType::U32 }
}

fn decls(n: usize) -> Vec<(String, KirType, bool)> {
    (0..n).map(|i| (format!("l{i}"), KirType::U32, false)).collect()
}

fn let_(l: u32, e: Expr) -> Stmt {
    Stmt::Let { local: LocalId(l), init: e }
}

#[test]
fn locals_are_ssa_values_only_where_their_let_dominates_every_use() {
    // let a; let b = a + 1; if .. { let c = a + b; } use(b)
    let body = vec![
        let_(0, Expr::LitU32(1)),
        let_(1, add(local(0), lit(1))),
        Stmt::If { cond: Expr::LitBool(true), then_body: vec![let_(2, add(local(0), local(1)))], else_body: vec![] },
        Stmt::Discard(*local(1)),
    ];
    assert_eq!(ssa_locals(&decls(3), &body, &[]), vec![true, true, true]);
    // A `let` in a branch is not visible after it.
    let body = vec![
        Stmt::If { cond: Expr::LitBool(true), then_body: vec![let_(0, Expr::LitU32(1))], else_body: vec![] },
        Stmt::Discard(*local(0)),
    ];
    assert_eq!(ssa_locals(&decls(1), &body, &[]), vec![false]);
    // Neither is one in the other branch.
    let body = vec![Stmt::If { cond: Expr::LitBool(true), then_body: vec![let_(0, Expr::LitU32(1))], else_body: vec![Stmt::Discard(*local(0))] }];
    assert_eq!(ssa_locals(&decls(1), &body, &[]), vec![false]);
    // Used before it is declared.
    let body = vec![Stmt::Discard(*local(0)), let_(0, Expr::LitU32(1))];
    assert_eq!(ssa_locals(&decls(1), &body, &[]), vec![false]);
}

#[test]
fn written_and_redeclared_locals_keep_their_slots() {
    let assign = Stmt::Assign { dst: LValue::Local(LocalId(0)), val: Expr::LitU32(2) };
    let body = vec![let_(0, Expr::LitU32(1)), assign, Stmt::Discard(*local(0))];
    assert_eq!(ssa_locals(&decls(1), &body, &[]), vec![false]);
    let body = vec![Stmt::Var { local: LocalId(0), init: Some(Expr::LitU32(1)) }, Stmt::Discard(*local(0))];
    assert_eq!(ssa_locals(&decls(1), &body, &[]), vec![false]);
    let body = vec![let_(0, Expr::LitU32(1)), let_(0, Expr::LitU32(2)), Stmt::Discard(*local(0))];
    assert_eq!(ssa_locals(&decls(1), &body, &[]), vec![false]);
    // The result of an atomic is stored into its local.
    let rmw = Stmt::AtomicRmw { dst: Some(LocalId(0)), op: IrAtomicOp::Add, elem_ty: ScalarTy::U32, target: AtomicTarget::Storage { binding: 0, index: None }, val: Expr::LitU32(1) };
    assert_eq!(ssa_locals(&decls(1), &[rmw, Stmt::Discard(*local(0))], &[]), vec![false]);
    // Aggregates and vectors are never SSA values.
    let mut d = decls(2);
    d[0].1 = KirType::vec(ScalarTy::F32, 4);
    d[1].1 = KirType::Array { elem: Box::new(KirType::U32), len: 4, stride: 4 };
    let body = vec![let_(0, Expr::ZeroVal(d[0].1.clone())), let_(1, Expr::ZeroVal(d[1].1.clone()))];
    assert_eq!(ssa_locals(&d, &body, &[]), vec![false, false]);
    // The builtins the prologue declares are values.
    assert_eq!(ssa_locals(&decls(1), &[Stmt::Discard(*local(0))], &[LocalId(0)]), vec![true]);
}

#[test]
fn a_continue_hides_the_body_from_the_continuing_block() {
    let uses_in_continuing = |body: Vec<Stmt>| {
        let l = Stmt::Loop { body, continuing: vec![Stmt::Discard(*local(0))], break_if: None };
        ssa_locals(&decls(1), &[l], &[])[0]
    };
    assert!(uses_in_continuing(vec![let_(0, Expr::LitU32(1))]));
    let skip = Stmt::If { cond: Expr::LitBool(true), then_body: vec![Stmt::Continue], else_body: vec![] };
    assert!(!uses_in_continuing(vec![skip, let_(0, Expr::LitU32(1))]));
    // The loop's own `break_if` sees the same.
    let l = Stmt::Loop { body: vec![let_(0, Expr::LitU32(1))], continuing: vec![], break_if: Some(Expr::Local(LocalId(0))) };
    assert!(ssa_locals(&decls(1), &[l], &[])[0]);
}

/// A kernel with a loop, a `let`, a subgroup reduction every lane reaches and a store.
fn reducing_module() -> KernelModule {
    let mut mb = ModuleBuilder::new("t", "main", [64, 1, 1]);
    let out = mb.add_storage_read_write("out", KirType::U32);
    mb.entry_builder().finish();
    let mut m = mb.finish();
    m.entry_locals = vec![
        ("lid".into(), KirType::U32, false),
        ("sg".into(), KirType::U32, false),
        ("x".into(), KirType::U32, false),
        ("n".into(), KirType::U32, true),
        ("s".into(), KirType::F32, false),
    ];
    m.entry_builtins = vec![(BuiltinVar::LocalInvocationIndex, LocalId(0)), (BuiltinVar::SubgroupSize, LocalId(1))];
    let total = Expr::Subgroup { op: IrSubgroupOp::Add, arg: Some(Box::new(Expr::Cast { kind: CastKind::Convert, expr: local(2), src_ty: KirType::U32, dst_ty: KirType::F32 })), lane: None, ty: KirType::F32 };
    m.entry_body = vec![
        let_(2, add(local(0), lit(1))),
        Stmt::Var { local: LocalId(3), init: Some(Expr::LitU32(0)) },
        Stmt::Loop {
            body: vec![Stmt::If { cond: Expr::Binary { op: IrBinOp::Ge, lhs: local(3), rhs: lit(4), ty: KirType::BOOL }, then_body: vec![Stmt::Break], else_body: vec![] }],
            continuing: vec![Stmt::Assign { dst: LValue::Local(LocalId(3)), val: add(local(3), lit(1)) }],
            break_if: None,
        },
        Stmt::Let { local: LocalId(4), init: total },
        Stmt::Store {
            binding: out,
            index: *local(0),
            val: add(Box::new(Expr::Cast { kind: CastKind::Convert, expr: local(4), src_ty: KirType::F32, dst_ty: KirType::U32 }), local(3)),
        },
    ];
    m
}

#[test]
fn a_converged_reduction_takes_the_full_warp_path_and_no_slots_for_its_lets() {
    let t = emit(&reducing_module(), None);
    assert!(t.source.contains("@luma_sg_add_f32_c("), "{}", t.source);
    assert!(!t.source.contains("activemask"), "{}", t.source);
    // `x` and `s` are values; only the loop counter has a stack slot.
    assert_eq!(t.source.matches("alloca").count(), 1, "{}", t.source);
    // Dynamically indexed accesses keep the byte form (see `Fb::typed_ptr`).
}

/// `if lid < 5 { store }` (the warp splits and merges), then `if lid < 5 { sum }`, whose
/// operation takes `activemask`.
fn splitting_module() -> KernelModule {
    let mut m = reducing_module();
    let div = || Expr::Binary { op: IrBinOp::Lt, lhs: local(0), rhs: lit(5), ty: KirType::BOOL };
    let total = Expr::Subgroup { op: IrSubgroupOp::Add, arg: Some(Box::new(Expr::Cast { kind: CastKind::Convert, expr: local(2), src_ty: KirType::U32, dst_ty: KirType::F32 })), lane: None, ty: KirType::F32 };
    m.entry_body = vec![
        let_(2, add(local(0), lit(1))),
        Stmt::If { cond: div(), then_body: vec![Stmt::Store { binding: 0, index: *local(0), val: *local(2) }], else_body: vec![] },
        Stmt::If { cond: div(), then_body: vec![Stmt::Let { local: LocalId(4), init: total }], else_body: vec![] },
    ];
    m
}

#[test]
fn a_split_before_an_operation_on_activemask_ends_in_a_warp_barrier() {
    let t = emit(&splitting_module(), None);
    // The lanes that enter the first `if` meet again at its end, so that `activemask` in the
    // second sees all of the branch; the second `if` has nothing after it.
    assert_eq!(t.source.matches("bar.warp.sync").count(), 1, "{}", t.source);
    let at = |needle: &str| t.source.find(needle).unwrap_or_else(|| panic!("no {needle} in {}", t.source));
    assert!(at("activemask") < at("bar.warp.sync"), "{}", t.source);
    // Every subgroup instruction is convergent: the optimizer may not move one across a branch.
    assert!(t.source.lines().filter(|l| l.contains("asm sideeffect")).all(|l| l.contains("mov.u32 $0, %laneid") || l.ends_with("convergent")), "{}", t.source);
    // Fully converged code has neither.
    assert!(!emit(&reducing_module(), None).source.contains("bar.warp.sync"));
}

#[test]
fn emitted_ir_compiles_with_nvvm_when_the_driver_has_it() {
    let Ok(nvvm) = crate::nvvm::Nvvm::open(7, 5) else {
        eprintln!("no NVVM in this environment, skipped");
        return;
    };
    let ptx = nvvm.compile(&emit(&reducing_module(), None).source, 7, 5).unwrap();
    assert!(ptx.contains("shfl.sync.bfly.b32"), "{ptx}");
    assert!(!ptx.contains("activemask"), "{ptx}");
}
