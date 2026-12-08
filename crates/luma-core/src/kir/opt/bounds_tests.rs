use super::*;
use crate::hal::BindingKind;

/// A value of the evaluator: scalars, and arrays or vectors as `A`.
#[derive(Clone, Debug, PartialEq)]
enum V {
    B(bool),
    U(u32),
    I(i32),
    A(Vec<V>),
}

fn zero(ty: &KirType) -> V {
    match ty {
        KirType::Scalar(ScalarTy::Bool) => V::B(false),
        KirType::Scalar(ScalarTy::U32) | KirType::Atomic(ScalarTy::U32) => V::U(0),
        KirType::Scalar(ScalarTy::I32) | KirType::Atomic(ScalarTy::I32) => V::I(0),
        KirType::Vec { elem, lanes } => V::A(vec![zero(&KirType::Scalar(*elem)); usize::from(*lanes)]),
        KirType::Array { elem, len, .. } => V::A(vec![zero(elem); *len as usize]),
        other => unimplemented!("{other:?}"),
    }
}

fn idx(v: &V) -> usize {
    match v {
        V::U(u) => *u as usize,
        V::I(i) => usize::try_from(*i).expect("negative index reached memory"),
        other => panic!("index {other:?}"),
    }
}

macro_rules! int_ops {
    ($c:path, $x:expr, $y:expr, $op:expr) => {
        match $op {
            IrBinOp::Add => $c($x.wrapping_add($y)),
            IrBinOp::Sub => $c($x.wrapping_sub($y)),
            IrBinOp::Mul => $c($x.wrapping_mul($y)),
            IrBinOp::Lt => V::B($x < $y),
            IrBinOp::Le => V::B($x <= $y),
            IrBinOp::Gt => V::B($x > $y),
            IrBinOp::Ge => V::B($x >= $y),
            IrBinOp::Eq => V::B($x == $y),
            IrBinOp::Ne => V::B($x != $y),
            other => unimplemented!("{other:?}"),
        }
    };
}

enum Root {
    Local(usize),
    Storage(usize),
    Shared(usize),
}

/// Interprets the entry body. Storage is memory with a capacity (the vectors' length) and a
/// bound (`counts`, what `ArrayLength` answers); any access past the capacity panics, so a
/// test that survives an out-of-range index proves it was never evaluated.
struct Machine<'a> {
    m: &'a KernelModule,
    storage: Vec<Vec<V>>,
    counts: Vec<u32>,
    shared: Vec<Vec<V>>,
    locals: Vec<Option<V>>,
    /// Atomic loads evaluated.
    loads: std::cell::Cell<u32>,
}

impl<'a> Machine<'a> {
    fn run(m: &'a KernelModule, storage: Vec<Vec<V>>, counts: Vec<u32>) -> Self {
        let shared = m.shared.iter().map(|d| vec![zero(&d.elem_ty); d.len.unwrap_or(1) as usize]).collect();
        let mut machine = Machine { m, storage, counts, shared, locals: vec![None; m.entry_locals.len()], loads: std::cell::Cell::new(0) };
        machine.block(&m.entry_body);
        machine
    }

    fn local(&self, l: usize) -> &V {
        self.locals[l].as_ref().expect("local was never declared")
    }

    fn follow(&self, mut v: V, steps: &[AccessStep]) -> V {
        for step in steps {
            let i = match step {
                AccessStep::Field(k) => *k as usize,
                AccessStep::Index(e) => idx(&self.eval(e)),
            };
            let V::A(items) = v else { panic!("access into a scalar") };
            v = items.get(i).expect("out-of-range access reached memory").clone();
        }
        v
    }

    fn eval(&self, e: &Expr) -> V {
        match e {
            Expr::LitBool(b) => V::B(*b),
            Expr::LitU32(u) => V::U(*u),
            Expr::LitI32(i) => V::I(*i),
            Expr::ZeroVal(t) => zero(t),
            Expr::Local(l) => self.local(l.0 as usize).clone(),
            Expr::ArrayLength { binding } => V::U(self.counts[*binding as usize]),
            Expr::Load { binding, index, .. } => self.storage[*binding as usize][idx(&self.eval(index))].clone(),
            Expr::StorageRead { binding, path, .. } => {
                let b = *binding as usize;
                let root = if self.m.bindings[b].is_unsized_array { V::A(self.storage[b].clone()) } else { self.storage[b][0].clone() };
                self.follow(root, path)
            }
            Expr::SharedLoad { shared, index, .. } => self.shared[*shared as usize][idx(&self.eval(index))].clone(),
            Expr::SharedRead { shared, path, .. } => {
                let s = *shared as usize;
                let root = if self.m.shared[s].len.is_some() { V::A(self.shared[s].clone()) } else { self.shared[s][0].clone() };
                self.follow(root, path)
            }
            Expr::Access { base, step, .. } => self.follow(self.eval(base), std::slice::from_ref(step)),
            Expr::Binary { op, lhs, rhs, .. } => match (self.eval(lhs), self.eval(rhs)) {
                (V::B(x), V::B(y)) => match op {
                    IrBinOp::And => V::B(x && y),
                    IrBinOp::Or => V::B(x || y),
                    other => unimplemented!("{other:?}"),
                },
                (V::U(x), V::U(y)) => int_ops!(V::U, x, y, op),
                (V::I(x), V::I(y)) => int_ops!(V::I, x, y, op),
                other => unimplemented!("{other:?}"),
            },
            Expr::Ternary { op: IrTernaryOp::Select, a, b, c, .. } => match self.eval(a) {
                V::B(true) => self.eval(b),
                V::B(false) => self.eval(c),
                other => panic!("select on {other:?}"),
            },
            Expr::Cast { expr, dst_ty, .. } => match (self.eval(expr), dst_ty) {
                (V::I(x), KirType::Scalar(ScalarTy::U32)) => V::U(x as u32),
                (V::U(x), KirType::Scalar(ScalarTy::I32)) => V::I(x as i32),
                other => unimplemented!("{other:?}"),
            },
            Expr::AtomicLoad { target, .. } => {
                self.loads.set(self.loads.get() + 1);
                self.atomic_ref(target).clone()
            }
            other => unimplemented!("{other:?}"),
        }
    }

    fn atomic_index(&self, index: &Option<Box<Expr>>) -> usize {
        index.as_ref().map_or(0, |e| idx(&self.eval(e)))
    }

    fn atomic_ref(&self, t: &AtomicTarget) -> &V {
        match t {
            AtomicTarget::Storage { binding, index } => &self.storage[*binding as usize][self.atomic_index(index)],
            AtomicTarget::Shared { shared, index } => &self.shared[*shared as usize][self.atomic_index(index)],
        }
    }

    fn atomic_mut(&mut self, t: &AtomicTarget) -> &mut V {
        let i = match t {
            AtomicTarget::Storage { index, .. } | AtomicTarget::Shared { index, .. } => self.atomic_index(index),
        };
        match t {
            AtomicTarget::Storage { binding, .. } => &mut self.storage[*binding as usize][i],
            AtomicTarget::Shared { shared, .. } => &mut self.shared[*shared as usize][i],
        }
    }

    /// The root of a place and the indices from it down.
    fn flatten(&self, lv: &LValue) -> (Root, Vec<usize>) {
        let steps = |path: &[AccessStep]| -> Vec<usize> {
            path.iter()
                .map(|s| match s {
                    AccessStep::Field(k) => *k as usize,
                    AccessStep::Index(e) => idx(&self.eval(e)),
                })
                .collect()
        };
        match lv {
            LValue::Local(l) => (Root::Local(l.0 as usize), Vec::new()),
            LValue::Storage { binding, path } => (Root::Storage(*binding as usize), steps(path)),
            LValue::Shared { shared, path } => (Root::Shared(*shared as usize), steps(path)),
            LValue::Index { base, index } => {
                let (root, mut s) = self.flatten(base);
                s.push(idx(&self.eval(index)));
                (root, s)
            }
            LValue::Field { base, field } => {
                let (root, mut s) = self.flatten(base);
                s.push(*field as usize);
                (root, s)
            }
            LValue::Private(_) => unimplemented!("private"),
        }
    }

    fn place(&mut self, lv: &LValue) -> &mut V {
        let (root, steps) = self.flatten(lv);
        let (mut cur, rest): (&mut V, &[usize]) = match root {
            Root::Local(l) => (self.locals[l].as_mut().expect("local was never declared"), &steps[..]),
            Root::Storage(b) if self.m.bindings[b].is_unsized_array => (&mut self.storage[b][steps[0]], &steps[1..]),
            Root::Storage(b) => (&mut self.storage[b][0], &steps[..]),
            Root::Shared(s) if self.m.shared[s].len.is_some() => (&mut self.shared[s][steps[0]], &steps[1..]),
            Root::Shared(s) => (&mut self.shared[s][0], &steps[..]),
        };
        for &i in rest {
            let V::A(items) = cur else { panic!("write into a scalar") };
            cur = &mut items[i];
        }
        cur
    }

    fn block(&mut self, block: &[Stmt]) {
        for s in block {
            self.stmt(s);
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Let { local, init } => self.locals[local.0 as usize] = Some(self.eval(init)),
            Stmt::Var { local, init } => {
                let v = match init {
                    Some(e) => self.eval(e),
                    None => zero(&self.m.entry_locals[local.0 as usize].1),
                };
                self.locals[local.0 as usize] = Some(v);
            }
            Stmt::Assign { dst, val } => {
                let v = self.eval(val);
                *self.place(dst) = v;
            }
            Stmt::Store { binding, index, val } => {
                let (i, v) = (idx(&self.eval(index)), self.eval(val));
                self.storage[*binding as usize][i] = v;
            }
            Stmt::SharedStore { shared, index, val } => {
                let (i, v) = (idx(&self.eval(index)), self.eval(val));
                self.shared[*shared as usize][i] = v;
            }
            Stmt::If { cond, then_body, else_body } => match self.eval(cond) {
                V::B(true) => self.block(then_body),
                V::B(false) => self.block(else_body),
                other => panic!("if on {other:?}"),
            },
            Stmt::AtomicStore { target, val } => {
                let v = self.eval(val);
                *self.atomic_mut(target) = v;
            }
            Stmt::AtomicRmw { dst, op, target, val, .. } => {
                let v = self.eval(val);
                let cell = self.atomic_mut(target);
                let old = cell.clone();
                let (V::U(a), V::U(b)) = (&old, &v) else { unimplemented!("non-u32 atomics") };
                *cell = V::U(match op {
                    IrAtomicOp::Add => a.wrapping_add(*b),
                    IrAtomicOp::Sub => a.wrapping_sub(*b),
                    IrAtomicOp::Min => *a.min(b),
                    IrAtomicOp::Max => *a.max(b),
                    IrAtomicOp::And => a & b,
                    IrAtomicOp::Or => a | b,
                    IrAtomicOp::Xor => a ^ b,
                    IrAtomicOp::Exchange => *b,
                });
                if let Some(d) = dst {
                    self.locals[d.0 as usize] = Some(old);
                }
            }
            Stmt::AtomicCompareExchange { dst_old, dst_exchanged, target, cmp, val, .. } => {
                let (cmp, v) = (self.eval(cmp), self.eval(val));
                let cell = self.atomic_mut(target);
                let old = cell.clone();
                let exchanged = old == cmp;
                if exchanged {
                    *cell = v;
                }
                self.locals[dst_old.0 as usize] = Some(old);
                self.locals[dst_exchanged.0 as usize] = Some(V::B(exchanged));
            }
            Stmt::Loop { body, continuing, break_if } => {
                for _ in 0..1000 {
                    self.block(body);
                    self.block(continuing);
                    if let Some(c) = break_if
                        && self.eval(c) == V::B(true)
                    {
                        return;
                    }
                }
                panic!("loop did not end");
            }
            other => unimplemented!("{other:?}"),
        }
    }
}

fn lu(k: u32) -> Expr {
    Expr::LitU32(k)
}

fn local(l: u32) -> Expr {
    Expr::Local(LocalId(l))
}

fn id(l: u32) -> LocalId {
    LocalId(l)
}

fn unsized_binding(name: &str, kind: BindingKind, elem_ty: KirType) -> BindingDecl {
    BindingDecl { name: name.into(), kind, elem_ty, is_unsized_array: true, element_stride: Some(4), min_size: None }
}

fn load(binding: u32, index: Expr) -> Expr {
    Expr::Load { binding, index: index.boxed(), ty: KirType::U32 }
}

fn locals(types: &[(KirType, bool)]) -> Vec<(String, KirType, bool)> {
    types.iter().enumerate().map(|(i, (ty, m))| (format!("l{i}"), ty.clone(), *m)).collect()
}

fn module(bindings: Vec<BindingDecl>, shared: Vec<SharedDecl>, entry_locals: Vec<(String, KirType, bool)>, entry_body: Vec<Stmt>) -> KernelModule {
    KernelModule {
        label: "t".into(),
        entry: "main".into(),
        workgroup_size: [1, 1, 1],
        uses_exact_f32: false,
        relaxed_atomic_loads: false,
        structs: Vec::new(),
        bindings,
        shared,
        privates: Vec::new(),
        functions: Vec::new(),
        entry_builtins: Vec::new(),
        entry_locals,
        entry_body,
    }
}

fn words(values: impl IntoIterator<Item = u32>) -> Vec<V> {
    values.into_iter().map(V::U).collect()
}

fn src_dst() -> Vec<BindingDecl> {
    vec![
        unsized_binding("src", BindingKind::StorageRead, KirType::U32),
        unsized_binding("dst", BindingKind::StorageReadWrite, KirType::U32),
    ]
}

#[test]
fn constant_in_range_accesses_need_no_checks() {
    let arr = KirType::Array { elem: Box::new(KirType::U32), len: 4, stride: 4 };
    let m = module(
        Vec::new(),
        vec![SharedDecl { name: "s".into(), elem_ty: KirType::U32, len: Some(4) }],
        locals(&[(arr.clone(), true), (KirType::U32, false), (KirType::U32, false)]),
        vec![
            Stmt::Var { local: id(0), init: None },
            Stmt::SharedStore { shared: 0, index: lu(3), val: lu(1) },
            Stmt::Assign { dst: LValue::Index { base: Box::new(LValue::Local(id(0))), index: lu(2).boxed() }, val: lu(5) },
            Stmt::Let { local: id(1), init: Expr::SharedLoad { shared: 0, index: lu(3).boxed(), ty: KirType::U32 } },
            Stmt::Let { local: id(2), init: Expr::Access { base: local(0).boxed(), step: AccessStep::Index(lu(1).boxed()), ty: KirType::U32 } },
        ],
    );
    assert!(matches!(with_bounds_checks(&m), Cow::Borrowed(_)));
}

#[test]
fn in_range_storage_accesses_behave_as_before() {
    let m = module(
        src_dst(),
        Vec::new(),
        locals(&[(KirType::U32, false), (KirType::U32, false)]),
        vec![
            Stmt::Let { local: id(0), init: lu(2) },
            Stmt::Let { local: id(1), init: load(0, local(0)) },
            Stmt::Store { binding: 1, index: local(0), val: local(1) },
        ],
    );
    let checked = with_bounds_checks(&m);
    assert!(matches!(checked, Cow::Owned(_)));
    let run = |m: &KernelModule| Machine::run(m, vec![words(100..108), words([50; 8])], vec![4, 4]).storage[1].clone();
    assert_eq!(run(&m), run(&checked));
    assert_eq!(run(&checked)[2], V::U(102));
}

#[test]
fn out_of_range_storage_reads_are_zero_and_writes_are_skipped() {
    let prefix = vec![
        Stmt::Let { local: id(0), init: lu(5) },
        Stmt::Let { local: id(1), init: load(0, local(0)) },
        Stmt::Store { binding: 1, index: lu(0), val: local(1) },
        Stmt::Store { binding: 1, index: local(0), val: lu(7) },
        Stmt::Store { binding: 1, index: lu(2), val: load(0, lu(1)) },
    ];
    let mut body = prefix.clone();
    body.extend([
        Stmt::Let { local: id(2), init: Expr::LitI32(-1) },
        Stmt::Let { local: id(3), init: load(0, local(2)) },
        Stmt::Store { binding: 1, index: lu(1), val: local(3) },
        Stmt::Store { binding: 1, index: local(2), val: lu(9) },
        Stmt::Store { binding: 1, index: lu(6), val: lu(9) },
    ]);
    let types = locals(&[(KirType::U32, false), (KirType::U32, false), (KirType::I32, false), (KirType::U32, false)]);
    let storage = || vec![words(100..108), words([50; 8])];

    // Without the pass the capacity (8), not the bound (4), limits the accesses.
    let unchecked = module(src_dst(), Vec::new(), types.clone(), prefix);
    let raw = Machine::run(&unchecked, storage(), vec![4, 4]);
    assert_eq!((&raw.storage[1][0], &raw.storage[1][5]), (&V::U(105), &V::U(7)));

    let m = module(src_dst(), Vec::new(), types, body);
    let checked = with_bounds_checks(&m);
    let run = Machine::run(&checked, storage(), vec![4, 4]);
    assert_eq!(run.storage[1], words([0, 0, 101, 50, 50, 50, 50, 50]), "reads yield zero, writes past the bound are skipped");
    assert_eq!(run.storage[0], words(100..108), "the source is untouched");
}

#[test]
fn fixed_arrays_in_shared_and_local_memory_are_bounded() {
    let arr = KirType::Array { elem: Box::new(KirType::U32), len: 4, stride: 4 };
    let access = |i| Expr::Access { base: local(0).boxed(), step: AccessStep::Index(i), ty: KirType::U32 };
    let m = module(
        Vec::new(),
        vec![SharedDecl { name: "s".into(), elem_ty: KirType::U32, len: Some(4) }],
        locals(&[
            (arr, true),
            (KirType::U32, false),
            (KirType::U32, false),
            (KirType::U32, false),
            (KirType::U32, false),
            (KirType::I32, false),
        ]),
        vec![
            Stmt::Var { local: id(0), init: None },
            Stmt::Let { local: id(1), init: lu(6) },
            Stmt::SharedStore { shared: 0, index: lu(1), val: lu(11) },
            Stmt::SharedStore { shared: 0, index: local(1), val: lu(99) },
            Stmt::Assign { dst: LValue::Index { base: Box::new(LValue::Local(id(0))), index: lu(2).boxed() }, val: lu(22) },
            Stmt::Assign { dst: LValue::Index { base: Box::new(LValue::Local(id(0))), index: local(1).boxed() }, val: lu(98) },
            Stmt::Let { local: id(2), init: Expr::SharedLoad { shared: 0, index: local(1).boxed(), ty: KirType::U32 } },
            Stmt::Let { local: id(3), init: Expr::SharedLoad { shared: 0, index: lu(1).boxed(), ty: KirType::U32 } },
            Stmt::Let { local: id(4), init: access(local(1).boxed()) },
            Stmt::Let { local: id(5), init: Expr::LitI32(-2) },
            Stmt::SharedStore { shared: 0, index: local(5), val: lu(97) },
        ],
    );
    let checked = with_bounds_checks(&m);
    let run = Machine::run(&checked, Vec::new(), Vec::new());
    assert_eq!(run.shared[0], words([0, 11, 0, 0]));
    assert_eq!(run.local(0), &V::A(words([0, 0, 22, 0])));
    assert_eq!((run.local(2), run.local(3), run.local(4)), (&V::U(0), &V::U(11), &V::U(0)));
}

#[test]
fn nested_paths_check_every_dynamic_index() {
    let row = KirType::Array { elem: Box::new(KirType::U32), len: 3, stride: 4 };
    let at = |j: u32| vec![AccessStep::Index(local(0).boxed()), AccessStep::Index(local(j).boxed())];
    let m = module(
        Vec::new(),
        vec![SharedDecl { name: "s".into(), elem_ty: row, len: Some(2) }],
        locals(&[(KirType::U32, false), (KirType::U32, false), (KirType::U32, false), (KirType::U32, false), (KirType::U32, false)]),
        vec![
            Stmt::Let { local: id(0), init: lu(1) },
            Stmt::Let { local: id(1), init: lu(2) },
            Stmt::Let { local: id(2), init: lu(3) },
            Stmt::Assign { dst: LValue::Shared { shared: 0, path: at(1) }, val: lu(5) },
            Stmt::Assign { dst: LValue::Shared { shared: 0, path: at(2) }, val: lu(6) },
            Stmt::Let { local: id(3), init: Expr::SharedRead { shared: 0, path: at(1), ty: KirType::U32 } },
            Stmt::Let { local: id(4), init: Expr::SharedRead { shared: 0, path: at(2), ty: KirType::U32 } },
        ],
    );
    let checked = with_bounds_checks(&m);
    let run = Machine::run(&checked, Vec::new(), Vec::new());
    assert_eq!(run.shared[0], vec![V::A(words([0, 0, 0])), V::A(words([0, 0, 5]))]);
    assert_eq!((run.local(3), run.local(4)), (&V::U(5), &V::U(0)));
}

#[test]
fn a_binding_that_is_not_an_array_is_guarded_as_a_whole() {
    let x = BindingDecl { name: "x".into(), kind: BindingKind::StorageReadWrite, elem_ty: KirType::U32, is_unsized_array: false, element_stride: None, min_size: None };
    let m = module(
        vec![x],
        Vec::new(),
        locals(&[(KirType::U32, false)]),
        vec![
            Stmt::Assign { dst: LValue::Storage { binding: 0, path: Vec::new() }, val: lu(7) },
            Stmt::Let { local: id(0), init: Expr::StorageRead { binding: 0, path: Vec::new(), ty: KirType::U32 } },
        ],
    );
    let checked = with_bounds_checks(&m);
    assert_eq!(checked.bindings[0].element_stride, Some(4), "bytes / 4 counts whole objects");
    assert_eq!(m.bindings[0].element_stride, None, "the caller's module is untouched");
    let fits = Machine::run(&checked, vec![words([3])], vec![1]);
    assert_eq!((&fits.storage[0][0], fits.local(0)), (&V::U(7), &V::U(7)));
    let short = Machine::run(&checked, vec![words([3])], vec![0]);
    assert_eq!((&short.storage[0][0], short.local(0)), (&V::U(3), &V::U(0)));
}

#[test]
fn atomic_results_stay_in_scope_and_are_zero_when_skipped() {
    let hist = unsized_binding("hist", BindingKind::StorageReadWrite, KirType::Atomic(ScalarTy::U32));
    let out = unsized_binding("out", BindingKind::StorageReadWrite, KirType::U32);
    let at = |i: Expr| AtomicTarget::Storage { binding: 0, index: Some(i.boxed()) };
    let flag = |l: u32| Expr::Ternary { op: IrTernaryOp::Select, a: local(l).boxed(), b: lu(1).boxed(), c: lu(0).boxed(), ty: KirType::U32 };
    let u = (KirType::U32, false);
    let b = (KirType::BOOL, false);
    let m = module(
        vec![hist, out],
        Vec::new(),
        locals(&[u.clone(), u.clone(), u.clone(), u.clone(), u.clone(), b.clone(), u.clone(), b]),
        vec![
            Stmt::Let { local: id(0), init: lu(1) },
            Stmt::AtomicRmw { dst: Some(id(1)), op: IrAtomicOp::Add, elem_ty: ScalarTy::U32, target: at(local(0)), val: lu(5) },
            Stmt::Store { binding: 1, index: lu(0), val: local(1) },
            Stmt::Let { local: id(2), init: lu(6) },
            Stmt::AtomicRmw { dst: Some(id(3)), op: IrAtomicOp::Add, elem_ty: ScalarTy::U32, target: at(local(2)), val: lu(5) },
            Stmt::Store { binding: 1, index: lu(1), val: local(3) },
            Stmt::AtomicRmw { dst: None, op: IrAtomicOp::Add, elem_ty: ScalarTy::U32, target: at(local(2)), val: lu(5) },
            Stmt::AtomicCompareExchange { dst_old: id(4), dst_exchanged: id(5), elem_ty: ScalarTy::U32, target: at(lu(0)), cmp: lu(10), val: lu(77) },
            Stmt::Store { binding: 1, index: lu(2), val: local(4) },
            Stmt::Store { binding: 1, index: lu(3), val: flag(5) },
            Stmt::AtomicCompareExchange { dst_old: id(6), dst_exchanged: id(7), elem_ty: ScalarTy::U32, target: at(local(2)), cmp: lu(0), val: lu(1) },
            Stmt::Store { binding: 1, index: lu(4), val: local(6) },
            Stmt::Store { binding: 1, index: lu(5), val: flag(7) },
            Stmt::AtomicStore { target: at(local(2)), val: lu(1) },
        ],
    );
    let checked = with_bounds_checks(&m);
    let before = m.entry_locals.len();
    assert!(checked.entry_locals.len() > before, "fresh temporaries");
    for l in [1, 3, 4, 5, 6, 7] {
        assert!(checked.entry_locals[l].2, "result local {l} is assigned after its declaration");
    }
    let run = Machine::run(&checked, vec![words([10, 20, 30, 40, 0, 0, 0, 0]), words([99; 8])], vec![4, 8]);
    assert_eq!(run.storage[0], words([77, 25, 30, 40, 0, 0, 0, 0]), "only the in-range cells changed");
    assert_eq!(run.storage[1], words([20, 0, 10, 1, 0, 0, 99, 99]), "skipped atomics report zero and false");
}

fn loaded() -> Expr {
    Expr::AtomicLoad { target: AtomicTarget::Storage { binding: 0, index: Some(lu(0).boxed()) }, ty: ScalarTy::U32 }
}

#[test]
fn an_index_with_effects_is_evaluated_once() {
    let hist = unsized_binding("hist", BindingKind::StorageReadWrite, KirType::Atomic(ScalarTy::U32));
    let m = module(
        vec![hist, unsized_binding("src", BindingKind::StorageRead, KirType::U32), unsized_binding("dst", BindingKind::StorageReadWrite, KirType::U32)],
        Vec::new(),
        locals(&[(KirType::U32, false)]),
        vec![
            Stmt::Store { binding: 2, index: loaded(), val: lu(7) },
            Stmt::Let { local: id(0), init: load(1, loaded()) },
            Stmt::Store { binding: 2, index: lu(0), val: local(0) },
        ],
    );
    let checked = with_bounds_checks(&m);
    let run = |first: u32| {
        let storage = vec![words([first, 0, 0, 0, 0, 0, 0, 0]), words(100..108), words([50; 8])];
        let machine = Machine::run(&checked, storage, vec![4, 4, 4]);
        (machine.loads.get(), machine.storage[2].clone())
    };
    assert_eq!(run(2), (2, words([102, 50, 7, 50, 50, 50, 50, 50])), "each index is loaded once, checked and used");
    assert_eq!(run(6), (2, words([0, 50, 50, 50, 50, 50, 50, 50])), "out of range: write skipped, read zero, loads unchanged");
}

fn select(cond: Expr, then: Expr, otherwise: Expr) -> Expr {
    Expr::Ternary { op: IrTernaryOp::Select, a: cond.boxed(), b: then.boxed(), c: otherwise.boxed(), ty: KirType::U32 }
}

fn effect_bindings() -> Vec<BindingDecl> {
    vec![
        unsized_binding("hist", BindingKind::StorageReadWrite, KirType::Atomic(ScalarTy::U32)),
        unsized_binding("src", BindingKind::StorageRead, KirType::U32),
        unsized_binding("dst", BindingKind::StorageReadWrite, KirType::U32),
    ]
}

#[test]
fn a_select_arm_with_effects_runs_only_when_selected() {
    // (condition, hist[0], atomic loads that must happen, dst[0])
    for (cond, first, loads, expected) in [(true, 2, 1, 102), (true, 6, 1, 0), (false, 2, 0, 9)] {
        let m = module(
            effect_bindings(),
            Vec::new(),
            locals(&[(KirType::U32, false)]),
            vec![
                Stmt::Let { local: id(0), init: select(Expr::LitBool(cond), load(1, loaded()), lu(9)) },
                Stmt::Store { binding: 2, index: lu(0), val: local(0) },
            ],
        );
        let checked = with_bounds_checks(&m);
        let run = Machine::run(&checked, vec![words([first, 0, 0, 0, 0, 0, 0, 0]), words(100..108), words([50; 8])], vec![4, 4, 4]);
        assert_eq!((run.loads.get(), run.storage[2][0].clone()), (loads, V::U(expected)), "condition {cond}, hist[0] = {first}");
    }
}

#[test]
fn effects_in_a_loop_exit_condition_run_once_per_iteration() {
    let m = module(
        effect_bindings(),
        Vec::new(),
        locals(&[(KirType::U32, true)]),
        vec![
            Stmt::Var { local: id(0), init: Some(lu(0)) },
            Stmt::Loop {
                body: vec![Stmt::Assign {
                    dst: LValue::Local(id(0)),
                    val: Expr::Binary { op: IrBinOp::Add, lhs: local(0).boxed(), rhs: lu(1).boxed(), ty: KirType::U32 },
                }],
                continuing: Vec::new(),
                break_if: Some(Expr::Binary {
                    op: IrBinOp::Ge,
                    lhs: local(0).boxed(),
                    rhs: select(Expr::LitBool(true), load(1, loaded()), lu(0)).boxed(),
                    ty: KirType::BOOL,
                }),
            },
            Stmt::Store { binding: 2, index: lu(0), val: local(0) },
        ],
    );
    let checked = with_bounds_checks(&m);
    assert!(matches!(&checked.entry_body[1], Stmt::Loop { continuing, .. } if !continuing.is_empty()), "the lets run after `continuing`, before the exit test");
    // hist[0] = 2 selects src[2] = 3: the loop ends at n = 3, after three tests.
    let run = Machine::run(&checked, vec![words([2, 0, 0, 0, 0, 0, 0, 0]), words(1..9), words([50; 8])], vec![4, 4, 4]);
    assert_eq!((run.loads.get(), run.storage[2][0].clone()), (3, V::U(3)));
}

#[test]
fn constant_invalid_accesses_are_rewritten() {
    let m = module(
        Vec::new(),
        vec![SharedDecl { name: "s".into(), elem_ty: KirType::U32, len: Some(4) }],
        locals(&[(KirType::U32, false)]),
        vec![
            Stmt::SharedStore { shared: 0, index: lu(9), val: lu(1) },
            Stmt::SharedStore { shared: 0, index: lu(2), val: lu(3) },
            Stmt::Let { local: id(0), init: Expr::SharedLoad { shared: 0, index: lu(9).boxed(), ty: KirType::U32 } },
        ],
    );
    let checked = with_bounds_checks(&m);
    assert!(matches!(checked, Cow::Owned(_)));
    let run = Machine::run(&checked, Vec::new(), Vec::new());
    assert_eq!(run.shared[0], words([0, 0, 3, 0]));
    assert_eq!(run.local(0), &V::U(0));
}
/// The number of guards (selects and `if`s the pass added) in the entry body of `src` after
/// the pass.
fn guards_of(src: &str) -> usize {
    let parsed = crate::kir::parse_wgsl(src, "main", None, crate::hal::Features::SUBGROUP, [256, 256, 64], 256, 8, false).expect("parses").1;
    let checked = with_bounds_checks(&parsed);
    let mut count = 0;
    let mut body = checked.entry_body.clone();
    walk_stmts(&body, &mut |s| {
        if let Stmt::If { cond, .. } = s {
            // The kernels below have no `if` of their own besides loop guards.
            count += usize::from(!matches!(cond, Expr::Binary { op: IrBinOp::Lt, rhs, .. } if matches!(**rhs, Expr::LitU32(_))));
        }
    });
    rewrite_exprs(&mut body, &mut |e| count += usize::from(matches!(e, Expr::Ternary { op: IrTernaryOp::Select, .. })));
    count
}

fn tiled(shared_len: u32, limit: &str, step: &str, body: &str) -> String {
    format!(
        "var<workgroup> t: array<vec4<f32>, {shared_len}>;
@group(1) @binding(0) var<storage, read_write> out: array<f32>;
@group(1) @binding(1) var<uniform> p: vec4<u32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
var acc = vec4<f32>(0.0);
for (var kk = 0u; kk < {limit}; kk = kk + {step}) {{
    {body}
}}
t[li] = acc;
out[li] = acc.x;
}}"
    )
}

#[test]
fn workgroup_reads_proven_in_range_need_no_guard() {
    // `li` < 256 and the sum stays below the array; the global store is of unknown bound.
    let unrolled = "let o = (kk + 1u) * 32u; acc = acc + t[o + lid.y] + t[o + lid.y + 16u];";
    // kk takes 0, 2, .. 14: the largest index is 15 * 32 + 15 + 16 = 511.
    assert_eq!(guards_of(&tiled(512, "16u", "2u", unrolled)), 1, "only the store to `out`");
    // One element fewer and the last index is out of range: both reads (and the store) are guarded.
    assert_eq!(guards_of(&tiled(511, "16u", "2u", unrolled)), 2, "the read past the end and the store to `out`");
}

#[test]
fn a_counter_in_a_nested_loop_is_proven_too() {
    // The inner variable is declared and assigned inside a loop of unknown length.
    let nested = "for (var k0 = 0u; k0 < p.x; k0 = k0 + 16u) {
        for (var j = 0u; j < 16u; j = j + 2u) { acc = acc + t[(j + 1u) * 32u + lid.y + 16u]; }
    }";
    let src = tiled(512, "1u", "1u", nested);
    assert_eq!(guards_of(&src), 2, "the outer loop's test and the store to `out`");
    assert_eq!(guards_of(&src.replace("512", "511")), 3, "one short: the read is guarded too");
}

#[test]
fn counters_without_a_proof_keep_their_guards() {
    let read = "acc = acc + t[kk * 32u + lid.y];";
    // The limit is a runtime value (its test is an `if` of the kernel too).
    assert_eq!(guards_of(&tiled(512, "p.x", "1u", read)), 3);
    // The counter is also assigned in the body.
    assert_eq!(guards_of(&tiled(512, "16u", "1u", "acc = acc + t[kk * 32u + lid.y]; kk = kk + 1u;")), 2);
    // The step makes the last value 15 and 15 * 32 + 15 does not fit 480 elements.
    assert_eq!(guards_of(&tiled(480, "16u", "1u", read)), 2);
    // Proven: 15 * 32 + 15 = 495 < 512.
    assert_eq!(guards_of(&tiled(512, "16u", "1u", read)), 1);
}
