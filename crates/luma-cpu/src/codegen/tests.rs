//! Tests of the SIMD codegen: kernels built in KIR, compiled and run on small inputs.

use luma_core::BindingKind;
use luma_core::kir::{BarrierScope, BindingDecl, SharedDecl};

use super::*;
use crate::exec::{AlignedBuf, WorkgroupPool};

fn bind(kind: BindingKind, ty: ScalarTy) -> BindingDecl {
    BindingDecl {
        name: "b".into(),
        kind,
        elem_ty: KirType::Scalar(ty),
        is_unsized_array: true,
        element_stride: Some(4),
        min_size: None,
    }
}

fn module(
    wg: u32,
    bindings: Vec<BindingDecl>,
    shared: Vec<SharedDecl>,
    extra_locals: Vec<KirType>,
    body: Vec<Stmt>,
) -> KernelModule {
    let mut locals = vec![
        ("gid".to_string(), KirType::vec(ScalarTy::U32, 3), false),
        ("li".to_string(), KirType::U32, false),
    ];
    locals.extend(
        extra_locals
            .into_iter()
            .enumerate()
            .map(|(i, t)| (format!("x{i}"), t, true)),
    );
    KernelModule {
        label: "t".into(),
        entry: "main".into(),
        workgroup_size: [wg, 1, 1],
        uses_exact_f32: true,
        relaxed_atomic_loads: false,
        structs: vec![],
        bindings,
        shared,
        privates: vec![],
        functions: vec![],
        entry_builtins: vec![
            (BuiltinVar::GlobalInvocationId, LocalId(0)),
            (BuiltinVar::LocalInvocationIndex, LocalId(1)),
        ],
        entry_locals: locals,
        entry_body: body,
    }
}

fn gid_x() -> Expr {
    Expr::Access {
        base: Box::new(Expr::Local(LocalId(0))),
        step: AccessStep::Field(0),
        ty: KirType::U32,
    }
}

fn li() -> Expr {
    Expr::Local(LocalId(1))
}

fn load(b: u32, idx: Expr, ty: ScalarTy) -> Expr {
    Expr::Load {
        binding: b,
        index: Box::new(idx),
        ty: KirType::Scalar(ty),
    }
}

fn bin(op: IrBinOp, l: Expr, r: Expr, ty: ScalarTy) -> Expr {
    Expr::Binary {
        op,
        lhs: Box::new(l),
        rhs: Box::new(r),
        ty: KirType::Scalar(ty),
    }
}

fn un(op: IrUnOp, a: Expr, ty: ScalarTy) -> Expr {
    Expr::Unary {
        op,
        arg: Box::new(a),
        ty: KirType::Scalar(ty),
    }
}

fn store(b: u32, idx: Expr, val: Expr) -> Stmt {
    Stmt::Store {
        binding: b,
        index: idx,
        val,
    }
}

/// Runs `m` over `groups` workgroups with the given zero-padded buffers; returns them afterwards.
fn run(m: &KernelModule, bufs: &[Vec<u8>], groups: u32) -> Vec<Vec<u8>> {
    let (k, _) = compile(m, None, false).expect("compile");
    let alloc: Vec<AlignedBuf> = bufs
        .iter()
        .map(|d| {
            let b = AlignedBuf::new(d.len() as u64).unwrap();
            // SAFETY: freshly allocated buffer of at least `d.len()` bytes.
            unsafe { b.as_mut_slice(d.len()).copy_from_slice(d) };
            b
        })
        .collect();
    let ptrs: Vec<*mut u8> = alloc.iter().map(AlignedBuf::as_ptr).collect();
    let bytes: Vec<u64> = bufs.iter().map(|d| d.len() as u64).collect();
    let pool = WorkgroupPool::new(2);
    let n = groups * m.workgroup_size[0];
    pool.dispatch(
        k.exec.as_fn(),
        [n, 1, 1],
        [groups, 1, 1],
        &ptrs,
        &bytes,
        &[],
        k.plan.shared_bytes,
        k.plan.scratch_bytes,
        false,
        &k.cost,
    );
    // SAFETY: dispatch has completed; buffers are live.
    alloc
        .iter()
        .zip(bufs)
        .map(|(b, d)| unsafe { b.as_slice(d.len()).to_vec() })
        .collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn rd_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn rd_u32(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// `out[i] = f(in[i])` over one workgroup of 4.
fn elementwise(
    in_ty: ScalarTy,
    out_ty: ScalarTy,
    f: impl Fn(Expr) -> Expr,
    input: Vec<u8>,
) -> Vec<u8> {
    let body = vec![
        Stmt::Let {
            local: LocalId(2),
            init: gid_x(),
        },
        store(
            1,
            Expr::Local(LocalId(2)),
            f(load(0, Expr::Local(LocalId(2)), in_ty)),
        ),
    ];
    let mut m = module(
        4,
        vec![
            bind(BindingKind::StorageRead, in_ty),
            bind(BindingKind::StorageReadWrite, out_ty),
        ],
        vec![],
        vec![],
        body,
    );
    m.entry_locals.push(("i".into(), KirType::U32, false));
    run(&m, &[input, vec![0u8; 16]], 1).remove(1)
}

#[test]
fn saxpy_over_many_workgroups() {
    let body = vec![
        Stmt::Let {
            local: LocalId(2),
            init: gid_x(),
        },
        store(
            1,
            Expr::Local(LocalId(2)),
            bin(
                IrBinOp::Add,
                bin(
                    IrBinOp::Mul,
                    Expr::LitF32(2.0),
                    load(0, Expr::Local(LocalId(2)), ScalarTy::F32),
                    ScalarTy::F32,
                ),
                load(1, Expr::Local(LocalId(2)), ScalarTy::F32),
                ScalarTy::F32,
            ),
        ),
    ];
    let mut m = module(
        64,
        vec![
            bind(BindingKind::StorageRead, ScalarTy::F32),
            bind(BindingKind::StorageReadWrite, ScalarTy::F32),
        ],
        vec![],
        vec![],
        body,
    );
    m.entry_locals.push(("i".into(), KirType::U32, false));
    let x: Vec<f32> = (0..256).map(|i| i as f32).collect();
    let y: Vec<f32> = (0..256).map(|i| 1000.0 - i as f32).collect();
    let out = rd_f32(&run(&m, &[f32s(&x), f32s(&y)], 4)[1]);
    for i in 0..256 {
        assert_eq!(out[i], 2.0 * x[i] + y[i], "lane {i}");
    }
}

#[test]
fn partial_packet_does_not_write_past_the_workgroup() {
    let body = vec![
        Stmt::Let {
            local: LocalId(2),
            init: gid_x(),
        },
        store(
            0,
            Expr::Local(LocalId(2)),
            bin(
                IrBinOp::Add,
                Expr::Local(LocalId(2)),
                Expr::LitU32(1),
                ScalarTy::U32,
            ),
        ),
    ];
    let mut m = module(
        6,
        vec![bind(BindingKind::StorageReadWrite, ScalarTy::U32)],
        vec![],
        vec![],
        body,
    );
    m.entry_locals.push(("i".into(), KirType::U32, false));
    let out = rd_u32(&run(&m, &[vec![0u8; 32]], 1)[0]);
    assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 0, 0]);
}

#[test]
fn integer_and_saturating_ops() {
    let hi = elementwise(
        ScalarTy::U32,
        ScalarTy::U32,
        |x| {
            bin(
                IrBinOp::MulHiU32,
                x,
                Expr::LitU32(0xffff_ffff),
                ScalarTy::U32,
            )
        },
        u32s(&[0xffff_ffff, 0x8000_0000, 3, 0]),
    );
    assert_eq!(rd_u32(&hi), vec![0xffff_fffe, 0x7fff_ffff, 2, 0]);

    let sat = elementwise(
        ScalarTy::F32,
        ScalarTy::U32,
        |x| Expr::Cast {
            kind: CastKind::FloatToIntSat,
            expr: Box::new(x),
            src_ty: KirType::F32,
            dst_ty: KirType::U32,
        },
        f32s(&[f32::NAN, 1e20, -5.0, 3.7]),
    );
    assert_eq!(rd_u32(&sat), vec![0, u32::MAX, 0, 3]);

    let div = elementwise(
        ScalarTy::U32,
        ScalarTy::U32,
        |x| bin(IrBinOp::Div, Expr::LitU32(100), x, ScalarTy::U32),
        u32s(&[0, 1, 7, 100]),
    );
    assert_eq!(rd_u32(&div), vec![100, 100, 14, 1]);
}

#[test]
fn exact_two_sum_is_not_reassociated() {
    // err = (a - (s - bb)) + (b - bb) with s = a + b, bb = s - a, written with exact ops.
    let two_sum = |a: Expr| {
        let b = Expr::LitF32(0.1);
        let s = un(
            IrUnOp::OpaqueGuard,
            bin(IrBinOp::AddExact, a.clone(), b.clone(), ScalarTy::F32),
            ScalarTy::F32,
        );
        let bb = un(
            IrUnOp::OpaqueGuard,
            bin(IrBinOp::SubExact, s.clone(), a.clone(), ScalarTy::F32),
            ScalarTy::F32,
        );
        let t = bin(
            IrBinOp::SubExact,
            a,
            bin(IrBinOp::SubExact, s, bb.clone(), ScalarTy::F32),
            ScalarTy::F32,
        );
        bin(
            IrBinOp::AddExact,
            t,
            bin(IrBinOp::SubExact, b, bb, ScalarTy::F32),
            ScalarTy::F32,
        )
    };
    let xs = [1.0e8f32, 3.0, -7.5e3, 0.0];
    let out = rd_f32(&elementwise(
        ScalarTy::F32,
        ScalarTy::F32,
        two_sum,
        f32s(&xs),
    ));
    for (i, &a) in xs.iter().enumerate() {
        let b = 0.1f32;
        let s = a + b;
        let bb = s - a;
        let want = (a - (s - bb)) + (b - bb);
        assert_eq!(out[i].to_bits(), want.to_bits(), "lane {i}");
    }
}

#[test]
fn transcendentals_match_libm() {
    let xs = [0.5f32, -2.0, 20.0, -30.0];
    let out = rd_f32(&elementwise(
        ScalarTy::F32,
        ScalarTy::F32,
        |x| un(IrUnOp::Tanh, x, ScalarTy::F32),
        f32s(&xs),
    ));
    for (i, &x) in xs.iter().enumerate() {
        assert!(
            (out[i] - x.tanh()).abs() < 1e-6,
            "lane {i}: {} vs {}",
            out[i],
            x.tanh()
        );
    }
}

#[test]
fn divergent_loop_breaks_per_lane() {
    // acc = 0; loop { if acc >= i { break } acc += 1 }  =>  out[i] = i
    let acc = Expr::Local(LocalId(3));
    let body = vec![
        Stmt::Let {
            local: LocalId(2),
            init: gid_x(),
        },
        Stmt::Var {
            local: LocalId(3),
            init: Some(Expr::LitU32(0)),
        },
        Stmt::Loop {
            body: vec![
                Stmt::If {
                    cond: bin(
                        IrBinOp::Ge,
                        acc.clone(),
                        Expr::Local(LocalId(2)),
                        ScalarTy::Bool,
                    ),
                    then_body: vec![Stmt::Break],
                    else_body: vec![],
                },
                Stmt::Assign {
                    dst: LValue::Local(LocalId(3)),
                    val: bin(IrBinOp::Add, acc.clone(), Expr::LitU32(1), ScalarTy::U32),
                },
            ],
            continuing: vec![],
            break_if: None,
        },
        store(0, Expr::Local(LocalId(2)), acc),
    ];
    let mut m = module(
        8,
        vec![bind(BindingKind::StorageReadWrite, ScalarTy::U32)],
        vec![],
        vec![],
        body,
    );
    m.entry_locals.push(("i".into(), KirType::U32, false));
    m.entry_locals.push(("acc".into(), KirType::U32, true));
    let out = rd_u32(&run(&m, &[vec![0u8; 32]], 1)[0]);
    assert_eq!(out, (0..8).collect::<Vec<u32>>());
}

#[test]
fn shared_memory_barrier_and_subgroup_add() {
    let shared = vec![SharedDecl {
        name: "s".into(),
        elem_ty: KirType::F32,
        len: Some(8),
    }];
    let body = vec![
        Stmt::SharedStore {
            shared: 0,
            index: li(),
            val: load(0, li(), ScalarTy::F32),
        },
        Stmt::Barrier(BarrierScope::Workgroup),
        // out1[li] = shared[li ^ 1]
        store(
            1,
            li(),
            Expr::SharedLoad {
                shared: 0,
                index: Box::new(bin(IrBinOp::BitXor, li(), Expr::LitU32(1), ScalarTy::U32)),
                ty: KirType::F32,
            },
        ),
        // out2[li] = subgroup_add(in[li])
        store(
            2,
            li(),
            Expr::Subgroup {
                op: IrSubgroupOp::Add,
                arg: Some(Box::new(load(0, li(), ScalarTy::F32))),
                lane: None,
                ty: KirType::F32,
            },
        ),
    ];
    let m = module(
        8,
        vec![
            bind(BindingKind::StorageRead, ScalarTy::F32),
            bind(BindingKind::StorageReadWrite, ScalarTy::F32),
            bind(BindingKind::StorageReadWrite, ScalarTy::F32),
        ],
        shared,
        vec![],
        body,
    );
    let xs: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let out = run(&m, &[f32s(&xs), vec![0u8; 32], vec![0u8; 32]], 1);
    let (swap, sums) = (rd_f32(&out[1]), rd_f32(&out[2]));
    for i in 0..8 {
        assert_eq!(swap[i], xs[i ^ 1], "swap {i}");
        let g = i / 4 * 4;
        assert_eq!(sums[i], xs[g..g + 4].iter().sum::<f32>(), "sum {i}");
    }
}

#[test]
fn loop_depth_counts_nested_loops() {
    // `depth` loops, each inside the previous one, around one block.
    fn nest(depth: usize) -> usize {
        let mut func = Function::new();
        let mut fbc = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut func, &mut fbc);
        let entry = b.create_block();
        let headers: Vec<Block> = (0..depth).map(|_| b.create_block()).collect();
        let latches: Vec<Block> = (0..depth).map(|_| b.create_block()).collect();
        let exit = b.create_block();
        b.switch_to_block(entry);
        let more = b.ins().iconst(types::I32, 1);
        b.ins().jump(headers.first().copied().unwrap_or(exit), &[]);
        for i in 0..depth {
            b.switch_to_block(headers[i]);
            b.ins().jump(headers.get(i + 1).copied().unwrap_or(latches[depth - 1]), &[]);
        }
        for i in (0..depth).rev() {
            b.switch_to_block(latches[i]);
            let after = if i == 0 { exit } else { latches[i - 1] };
            b.ins().brif(more, headers[i], &[], after, &[]);
        }
        b.switch_to_block(exit);
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(ISA_SPEED.as_ref().expect("host isa").frontend_config());
        max_loop_depth(&func)
    }
    for depth in 0..5 {
        assert_eq!(nest(depth), depth, "{depth} nested loops");
    }
}
