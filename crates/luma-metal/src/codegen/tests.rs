//! Tests of the MSL emitter.

use luma_core::BindingKind;

use super::*;

fn module() -> KernelModule {
    KernelModule {
        label: "t".into(),
        entry: "main".into(),
        workgroup_size: [64, 1, 1],
        uses_exact_f32: false,
        relaxed_atomic_loads: false,
        structs: Vec::new(),
        bindings: Vec::new(),
        shared: Vec::new(),
        privates: Vec::new(),
        functions: Vec::new(),
        entry_builtins: Vec::new(),
        entry_locals: Vec::new(),
        entry_body: Vec::new(),
    }
}

fn rw(name: &str, elem: KirType) -> BindingDecl {
    BindingDecl { name: name.into(), kind: BindingKind::StorageReadWrite, elem_ty: elem, is_unsized_array: true, element_stride: Some(4), min_size: None }
}

fn lit(v: f32) -> Expr {
    Expr::LitF32(v)
}

fn store(binding: u32, val: Expr) -> Stmt {
    Stmt::Store { binding, index: Expr::LitU32(0), val }
}

fn load(binding: u32, ty: KirType) -> Expr {
    Expr::Load { binding, index: Expr::LitU32(0).boxed(), ty }
}

#[test]
fn padded_uniform_layout() {
    let mut m = module();
    m.structs.push(StructDecl {
        name: "Padded".into(),
        fields: vec![
            StructField { name: "a".into(), ty: KirType::F32, offset: 0 },
            StructField { name: "v".into(), ty: KirType::vec(ScalarTy::F32, 3), offset: 16 },
            StructField { name: "b".into(), ty: KirType::F32, offset: 28 },
        ],
        size: 32,
        align: 16,
    });
    m.bindings.push(BindingDecl {
        name: "p".into(),
        kind: BindingKind::Uniform,
        elem_ty: KirType::Struct(0),
        is_unsized_array: false,
        element_stride: None,
        min_size: Some(32),
    });
    m.bindings.push(rw("out", KirType::F32));
    let v = Expr::UniformRead { binding: 0, path: vec![AccessStep::Field(1)], ty: KirType::vec(ScalarTy::F32, 3) };
    m.entry_body.push(store(1, Expr::Access { base: v.boxed(), step: AccessStep::Field(0), ty: KirType::F32 }));
    let t = emit(&m, None);
    assert_eq!(t.abi, MslAbi::Direct);
    assert!(t.source.contains("struct LumaGrid { packed_uint3 size; uint _pad; };"));
    assert!(t.source.contains("struct alignas(16) S0"));
    assert!(t.source.contains("uchar _pad0[12];"));
    assert!(t.source.contains("packed_float3 m1;"));
    assert!(t.source.contains("float m2;"));
    assert!(t.source.contains("static_assert(sizeof(S0) == 32"));
    assert!(t.source.contains("constant S0& b0 [[buffer(1)]]"));
    assert!(t.source.contains("device float* __restrict b1 [[buffer(2)]]"));
}

#[test]
fn mulhi_and_tanh() {
    let mut m = module();
    m.bindings.push(rw("o", KirType::U32));
    m.bindings.push(rw("f", KirType::F32));
    m.entry_body.push(store(
        0,
        Expr::Binary { op: IrBinOp::MulHiU32, lhs: Expr::LitU32(7).boxed(), rhs: Expr::LitU32(9).boxed(), ty: KirType::U32 },
    ));
    m.entry_body.push(store(1, Expr::Unary { op: IrUnOp::Tanh, arg: lit(0.5).boxed(), ty: KirType::F32 }));
    let t = emit(&m, None);
    assert!(t.source.contains("mulhi(7u, 9u)"));
    assert!(t.source.contains("select(tanh(x), select(-1.0f, 1.0f, x > 0.0f), fabs(x) > 15.0f)"));
}

#[test]
fn select_on_float4() {
    let f4 = KirType::vec(ScalarTy::F32, 4);
    let b4 = KirType::vec(ScalarTy::Bool, 4);
    let mut m = module();
    m.bindings.push(rw("a", f4.clone()));
    m.bindings.push(rw("c", f4.clone()));
    let cond = Expr::Binary { op: IrBinOp::Lt, lhs: load(0, f4.clone()).boxed(), rhs: load(1, f4.clone()).boxed(), ty: b4 };
    let sel = Expr::Ternary { op: IrTernaryOp::Select, a: cond.boxed(), b: load(0, f4.clone()).boxed(), c: load(1, f4.clone()).boxed(), ty: f4.clone() };
    m.entry_body.push(Stmt::Store { binding: 0, index: Expr::LitU32(1), val: sel });
    let scalar = Expr::Ternary { op: IrTernaryOp::Select, a: Expr::LitBool(true).boxed(), b: load(0, f4.clone()).boxed(), c: load(1, f4.clone()).boxed(), ty: f4.clone() };
    m.entry_body.push(Stmt::Store { binding: 0, index: Expr::LitU32(2), val: scalar });
    let t = emit(&m, None);
    assert!(t.source.contains("select(b1[0u], b0[0u], (b0[0u] < b1[0u]))"));
    assert!(t.source.contains("((true) ? (b0[0u]) : (b1[0u]))"));
}

#[test]
fn subgroup_ops() {
    let mut m = module();
    m.bindings.push(rw("o", KirType::U32));
    let u4 = KirType::vec(ScalarTy::U32, 4);
    let x = || Some(Expr::LitU32(3).boxed());
    let sg = |op, arg: Option<Box<Expr>>, lane: Option<Box<Expr>>, ty: KirType| Expr::Subgroup { op, arg, lane, ty };
    m.entry_body.push(store(0, Expr::Access { base: sg(IrSubgroupOp::Ballot, Some(Expr::LitBool(true).boxed()), None, u4).boxed(), step: AccessStep::Field(0), ty: KirType::U32 }));
    m.entry_body.push(store(0, sg(IrSubgroupOp::Add, x(), None, KirType::U32)));
    m.entry_body.push(store(0, sg(IrSubgroupOp::Min, x(), None, KirType::U32)));
    m.entry_body.push(store(0, sg(IrSubgroupOp::Max, x(), None, KirType::U32)));
    m.entry_body.push(store(0, sg(IrSubgroupOp::ExclusiveAdd, x(), None, KirType::U32)));
    m.entry_body.push(store(0, sg(IrSubgroupOp::Shuffle, x(), Some(Expr::LitU32(1).boxed()), KirType::U32)));
    let src = emit(&m, None).source;
    for s in [
        "uint4(ulong(simd_ballot(true)), 0u, 0u, 0u)",
        "simd_sum(3u)",
        "simd_min(3u)",
        "simd_max(3u)",
        "simd_prefix_exclusive_sum(3u)",
        "simd_shuffle(3u, ushort(1u))",
    ] {
        assert!(src.contains(s), "missing {s}");
    }
}

#[test]
fn many_bindings_use_an_argument_buffer() {
    let mut m = module();
    for i in 0..80 {
        m.bindings.push(rw(&format!("b{i}"), KirType::F32));
        m.entry_body.push(store(i, lit(1.0)));
    }
    let t = emit(&m, None);
    assert_eq!(t.abi, MslAbi::ArgBuffer);
    assert!(t.source.contains("struct LumaArgs"));
    assert!(t.source.contains("device float* b79;"));
    assert!(t.source.contains("constant LumaArgs& _luma_args [[buffer(1)]]"));
    assert!(t.source.contains("device float* __restrict b79 = _luma_args.b79;"));
    // 30 active bindings fit directly (31 slots); 31 do not.
    let used30: Vec<bool> = (0..80).map(|i| i < 30).collect();
    assert_eq!(emit(&m, Some(&used30)).abi, MslAbi::Direct);
    let used31: Vec<bool> = (0..80).map(|i| i < 31).collect();
    assert_eq!(emit(&m, Some(&used31)).abi, MslAbi::ArgBuffer);
}

#[test]
fn sparse_active_bindings_are_renumbered() {
    let mut m = module();
    for i in 0..3 {
        m.bindings.push(rw(&format!("b{i}"), KirType::F32));
    }
    m.entry_body.push(store(2, lit(1.0)));
    let t = emit(&m, Some(&[false, false, true]));
    assert!(t.source.contains("device float* __restrict b2 [[buffer(1)]]"));
    assert!(!t.source.contains("b0"));
}

#[test]
fn array_length_abi() {
    let mut m = module();
    m.bindings.push(BindingDecl { kind: BindingKind::StorageRead, ..rw("a", KirType::F32) });
    m.bindings.push(rw("o", KirType::U32));
    m.entry_body.push(store(1, Expr::ArrayLength { binding: 0 }));
    let t = emit(&m, None);
    assert_eq!(t.array_lengths, vec![0]);
    assert_eq!(t.abi, MslAbi::Direct);
    assert!(t.source.contains("constant uint* _luma_lengths [[buffer(3)]]"));
    assert!(t.source.contains("_ll[0]"));

    // With the length slot the count is 1 + 30 + 1: the argument buffer takes over.
    let mut m = module();
    for i in 0..31 {
        m.bindings.push(rw(&format!("b{i}"), KirType::U32));
        m.entry_body.push(store(i, Expr::ArrayLength { binding: 0 }));
    }
    let t = emit(&m, Some(&(0..31).map(|i| i < 30).collect::<Vec<_>>()));
    assert_eq!(t.abi, MslAbi::ArgBuffer);
    assert_eq!(t.array_lengths, vec![0]);
    assert!(t.source.contains("uint _lens[1];"));
    assert!(t.source.contains("constant uint* _ll = _luma_args._lens;"));
}

#[test]
fn loop_with_continuing_shares_body_locals() {
    let mut m = module();
    m.bindings.push(rw("o", KirType::U32));
    m.entry_locals.push(("i".into(), KirType::U32, true));
    m.entry_locals.push(("t".into(), KirType::U32, false));
    m.entry_body.push(Stmt::Var { local: LocalId(0), init: Some(Expr::LitU32(0)) });
    m.entry_body.push(Stmt::Loop {
        body: vec![
            Stmt::Let { local: LocalId(1), init: Expr::Local(LocalId(0)) },
            Stmt::If { cond: Expr::LitBool(true), then_body: vec![Stmt::Continue], else_body: vec![] },
            store(0, Expr::Local(LocalId(1))),
        ],
        continuing: vec![Stmt::Assign {
            dst: LValue::Local(LocalId(0)),
            val: Expr::Binary { op: IrBinOp::Add, lhs: Expr::Local(LocalId(1)).boxed(), rhs: Expr::LitU32(1).boxed(), ty: KirType::U32 },
        }],
        break_if: Some(Expr::Binary { op: IrBinOp::Ge, lhs: Expr::Local(LocalId(0)).boxed(), rhs: Expr::LitU32(8).boxed(), ty: KirType::BOOL }),
    });
    let src = emit(&m, None).source;
    assert!(src.contains("for (;;) {"));
    assert!(src.contains("uint l1;"));
    assert!(src.contains("l1 = l0;"));
    assert!(src.contains("bool _first1 = true;"));
    assert!(src.contains("if (!_first1) {"));
    assert!(!src.contains("goto"));
    assert!(src.contains("l0 = (l1 + 1u);"));
    assert!(src.contains("if ((l0 >= 8u)) { break; }"));
}

#[test]
fn float_atomics_use_compare_exchange() {
    let mut m = module();
    m.bindings.push(BindingDecl { elem_ty: KirType::Atomic(ScalarTy::U32), ..rw("a", KirType::U32) });
    m.entry_body.push(Stmt::AtomicRmw {
        dst: None,
        op: IrAtomicOp::Add,
        elem_ty: ScalarTy::F32,
        target: AtomicTarget::Storage { binding: 0, index: Some(Expr::LitU32(0).boxed()) },
        val: lit(1.0),
    });
    let src = emit(&m, None).source;
    assert!(src.contains("atomic_compare_exchange_weak_explicit"));
    assert!(src.contains("_luma_af32_add_device("));
    assert!(src.contains("device atomic_uint* b0"));
}

#[test]
fn exact_kernels_disable_contraction() {
    let mut m = module();
    m.uses_exact_f32 = true;
    let src = emit(&m, None).source;
    assert!(src.contains("fp contract(off)"));
    assert!(src.contains("kernel void luma_main("));
}

fn shared_module() -> KernelModule {
    let mut m = module();
    m.shared.push(SharedDecl { name: "h".into(), elem_ty: KirType::Scalar(ScalarTy::F16), len: Some(5) });
    m.shared.push(SharedDecl { name: "f".into(), elem_ty: KirType::BOOL, len: None });
    m.shared.push(SharedDecl { name: "a".into(), elem_ty: KirType::Atomic(ScalarTy::U32), len: Some(3) });
    m
}

#[test]
fn workgroup_memory_is_initialized_per_element_type() {
    let src = emit(&shared_module(), None).source;
    assert!(src.contains("uint _tidx [[thread_index_in_threadgroup]]"));
    assert!(src.contains("for (uint _z = _tidx; _z < 5u; _z += 64u) { s0[_z] = half(0); }"));
    assert!(src.contains("if (_tidx == 0u) { s1 = false; }"));
    assert!(src.contains("atomic_store_explicit(&s2[_z], 0, memory_order_relaxed);"));
    assert!(!src.contains("sizeof(s"));
    assert!(src.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
}

#[test]
fn trusted_kernels_skip_workgroup_initialization() {
    let src = emit_with_workgroup_init(&shared_module(), None, false).source;
    assert!(!src.contains("_tidx"));
    assert!(!src.contains("threadgroup_barrier"));
    assert!(src.contains("threadgroup half s0[5];"));
}

#[test]
fn workgroup_initialization_reuses_the_index_builtin() {
    let mut m = shared_module();
    m.entry_locals.push(("li".into(), KirType::U32, false));
    m.entry_builtins.push((BuiltinVar::LocalInvocationIndex, LocalId(0)));
    let src = emit(&m, None).source;
    assert!(!src.contains("_tidx"));
    assert_eq!(src.matches("thread_index_in_threadgroup").count(), 1);
    assert!(src.contains("_z = _bi0;"));
}


#[test]
fn bool_vectors_use_componentwise_bit_ops() {
    let b4 = KirType::vec(ScalarTy::Bool, 4);
    let mut m = module();
    m.entry_locals.push(("x".into(), b4.clone(), false));
    let bin = |op| Expr::Binary { op, lhs: Expr::ZeroVal(b4.clone()).boxed(), rhs: Expr::ZeroVal(b4.clone()).boxed(), ty: b4.clone() };
    m.entry_body.push(Stmt::Let { local: LocalId(0), init: bin(IrBinOp::BitAnd) });
    m.entry_body.push(Stmt::Let { local: LocalId(0), init: bin(IrBinOp::BitOr) });
    let src = emit(&m, None).source;
    assert!(src.contains("bool4(uint4(bool4(false)) & uint4(bool4(false)))"));
    assert!(src.contains("bool4(uint4(bool4(false)) | uint4(bool4(false)))"));
    assert!(!src.contains("&&"));
}

fn image(name: &str, kind: BindingKind) -> BindingDecl {
    BindingDecl { name: name.into(), kind, elem_ty: KirType::U32, is_unsized_array: false, element_stride: None, min_size: None }
}

fn fetch(op: TextureOp, binding: u32, coords: Expr) -> Expr {
    Expr::Texture { op, binding, coords: coords.boxed() }
}

fn xy(ty: ScalarTy, x: Expr, y: Expr) -> Expr {
    Expr::Compose { ty: KirType::vec(ty, 2), comps: vec![x, y] }
}

/// Texture 0, buffer 1, sampler 2 and buffer 3, each fetch stored into its own element.
fn textured() -> KernelModule {
    let mut m = module();
    m.bindings.push(image("t", BindingKind::Texture2d));
    m.bindings.push(rw("a", KirType::vec(ScalarTy::F32, 4)));
    m.bindings.push(image("s", BindingKind::Sampler));
    m.bindings.push(rw("b", KirType::vec(ScalarTy::F32, 4)));
    let at = |x: f32, y: f32| xy(ScalarTy::F32, lit(x), lit(y));
    m.entry_body.push(store(1, fetch(TextureOp::Load, 0, xy(ScalarTy::I32, Expr::LitI32(3), Expr::LitI32(-2)))));
    m.entry_body.push(store(3, fetch(TextureOp::Gather(2), 0, at(0.5, 0.25))));
    m.entry_body.push(store(1, fetch(TextureOp::Sample, 0, at(0.5, 0.25))));
    m
}

#[test]
fn textures_and_samplers_use_their_own_slots() {
    let t = emit(&textured(), None);
    assert_eq!(t.abi, MslAbi::Direct);
    let src = &t.source;
    for s in [
        "texture2d<float, access::sample> b0 [[texture(0)]]",
        "device float4* __restrict b1 [[buffer(1)]]",
        "sampler b2 [[sampler(0)]]",
        "device float4* __restrict b3 [[buffer(2)]]",
    ] {
        assert!(src.contains(s), "missing {s}\n{src}");
    }
}

#[test]
fn texture_fetches_lower_to_the_wgsl_semantics() {
    let src = emit(&textured(), None).source;
    // The load clamps to the texture, as clamp-to-edge addressing does; the gather takes component `k & 3`.
    assert!(src.contains("_luma_texture_load(b0, int2(int2(3, (-2))))"), "{src}");
    assert!(src.contains("t.read(uint2(clamp(c, int2(0), int2(int(t.get_width()), int(t.get_height())) - 1)))"), "{src}");
    assert!(src.contains("b0.gather(b2, float2(float2(0.5f, 0.25f)), int2(0), component::z)"), "{src}");
    assert!(src.contains("b0.sample(b2, float2(float2(0.5f, 0.25f)), level(0.0f))"), "{src}");
}

#[test]
fn only_buffers_count_toward_the_direct_slots() {
    let mut m = module();
    for i in 0..31 {
        m.bindings.push(rw(&format!("b{i}"), KirType::F32));
        m.entry_body.push(store(i, lit(1.0)));
    }
    m.bindings.push(image("t", BindingKind::Texture2d));
    m.bindings.push(image("s", BindingKind::Sampler));
    m.entry_body.push(store(0, fetch(TextureOp::Sample, 31, xy(ScalarTy::F32, lit(0.5), lit(0.5)))));
    // 30 buffers and the grid fill the 31 slots; the texture and the sampler take none.
    let used: Vec<bool> = (0..33).map(|i| i != 30).collect();
    let t = emit(&m, Some(&used));
    assert_eq!(t.abi, MslAbi::Direct);
    assert!(t.source.contains("texture2d<float, access::sample> b31 [[texture(0)]]"), "{}", t.source);
    // One more buffer needs the argument buffer, where the texture and the sampler stay parameters.
    let t = emit(&m, None);
    assert_eq!(t.abi, MslAbi::ArgBuffer);
    assert!(t.source.contains("texture2d<float, access::sample> b31 [[texture(0)]]"), "{}", t.source);
    assert!(t.source.contains("sampler b32 [[sampler(0)]]"), "{}", t.source);
    assert!(!t.source.contains("b31;"), "{}", t.source);
}

#[test]
fn helpers_that_sample_take_the_texture_and_the_sampler() {
    let mut m = textured();
    let sample = fetch(TextureOp::Sample, 0, xy(ScalarTy::F32, lit(0.5), lit(0.5)));
    m.functions.push(KirFunction {
        name: "f".into(),
        params: Vec::new(),
        ret_ty: Some(KirType::vec(ScalarTy::F32, 4)),
        locals: Vec::new(),
        body: vec![Stmt::Return(Some(sample))],
    });
    m.entry_body.push(store(1, Expr::Call { func: FnId(0), args: Vec::new(), ty: Some(KirType::vec(ScalarTy::F32, 4)) }));
    let src = emit(&m, None).source;
    assert!(src.contains("f0(texture2d<float, access::sample> b0, sampler b2)"), "{src}");
    assert!(src.contains("f0(b0, b2)"), "{src}");
}
