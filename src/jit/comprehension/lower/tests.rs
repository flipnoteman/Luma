//! The generic lowering against the f64 reference of the form (W2-R0 §5.3-5.6, "fallback tests"). Forms are `Origin::Rewritten`, so
//! no recogniser can take them.

use smallvec::{SmallVec, smallvec};

use super::{build, lowerable, prepare, tile_budget, TEST_BUDGET};
use crate::array::Array;
use crate::builtin::BinOp;
use crate::context::{Context, ContextOptions};
use crate::jit::comprehension::{AffineMap, AffineRow, Access, Body, CombineOp, CombinePart, Combiner, Comprehension, Dim, Epilogue, MapRef, OutMap, Props, Origin, RuleId};
use crate::jit::program::{Instr, Ref};
use crate::jit::{Edge, ElemTy, Op, OpKind, Scalar};

/// The context of the environment (`LUMA_BACKEND`, `LUMA_DEVICE`): the GPU gate runs these tests on the GPU backends.
pub(super) fn device() -> Context {
    Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap()
}

/// A source of `shape` of small integers (exact in `f32` and `f64` for any sum of these tests) and its values.
pub(super) fn source(ctx: &Context, shape: [u32; 4], seed: usize) -> (crate::jit::Src, Vec<f64>) {
    let len: usize = shape.iter().map(|&e| e as usize).product();
    let values: Vec<f32> = (0..len).map(|i| ((i * 7 + seed * 5 + i / 13) % 9) as f32 - 3.0).collect();
    let array = Array::<f32>::from_slice_on(ctx, &values, [shape[0] as usize, shape[1] as usize, shape[2] as usize, shape[3] as usize]).unwrap();
    (array.src().ok().unwrap(), values.into_iter().map(f64::from).collect())
}

pub(super) fn binary(op: BinOp, a: Ref, b: Ref) -> Instr {
    Instr { op: Op::new(OpKind::Binary(op), ElemTy::F32), args: [a, b, Ref::Unused] }
}

/// A row reading `terms` of dims (`(dim, coefficient)`) plus `offset`.
pub(super) fn row(terms: &[(usize, i32)], offset: i64) -> AffineRow {
    let mut row = AffineRow::ZERO;
    for &(d, c) in terms {
        row.coeff[d] = c;
    }
    row.offset = offset;
    row
}

/// One access: its source of `shape` (with its values) read through `rows`.
#[derive(Clone)]
pub(super) struct Read {
    pub(super) shape: [u32; 4],
    pub(super) rows: Vec<AffineRow>,
    pub(super) edge: Edge,
    pub(super) fill: Option<f32>,
}

impl Read {
    pub(super) fn plain(shape: [u32; 4], rows: Vec<AffineRow>) -> Read {
        Read { shape, rows, edge: Edge::None, fill: None }
    }
}

/// A form over `dims` (extent, reduce) whose output follows the parallel dims in the order `out` (fastest first), with the data of
/// every access.
pub(super) fn form(ctx: &Context, dims: &[(u64, bool)], out: &[usize], reads: &[Read], instrs: Vec<Instr>, part: CombinePart) -> (Comprehension, Vec<Vec<f64>>) {
    let mut data = Vec::new();
    let mut inputs: SmallVec<[Access; 2]> = SmallVec::new();
    for (j, read) in reads.iter().enumerate() {
        let (src, values) = source(ctx, read.shape, j + 1);
        data.push(values);
        let mut map = AffineMap::ZERO;
        for (slot, row) in map.rows.iter_mut().zip(&read.rows) {
            *slot = *row;
        }
        inputs.push(Access { src, shape: read.shape, ty: ElemTy::F32, map: MapRef::owned(map), edge: read.edge, fill: read.fill.map(Scalar::f32), indirect: None, props: Props::NONE });
    }
    let mut axes = [None; 4];
    for (slot, &d) in axes.iter_mut().zip(out) {
        *slot = Some(d as u8);
    }
    let last = instrs.len() as u32 - 1;
    let reduces = dims.iter().any(|d| d.1);
    let form = Comprehension {
        space: dims.iter().map(|&(extent, reduce)| if reduce { Dim::reduce(extent) } else { Dim::parallel(extent) }).collect(),
        inputs,
        body: Body { instrs: std::sync::Arc::new(instrs), scalars: smallvec![], outs: smallvec![last] },
        combiner: reduces.then(|| Combiner::of(CombineOp::Single(part), ElemTy::F32)),
        epilogue: Epilogue::None,
        output: OutMap::new(axes),
        props: Props::NONE,
        origin: Origin::Rewritten(RuleId(0)),
        ty: ElemTy::F32,
    };
    form.validate().expect("a valid form");
    (form, data)
}

pub(super) fn reference(form: &Comprehension, data: &[Vec<f64>]) -> Vec<f64> {
    let refs: Vec<&[f64]> = data.iter().map(Vec::as_slice).collect();
    form.eval_reference(&refs)
}

pub(super) fn values(array: &Array<f32>) -> Vec<f64> {
    array.to_vec().expect("the form lowered").into_iter().map(f64::from).collect()
}

/// Builds the form and checks it against the reference, exactly (the data are small integers).
pub(super) fn check(ctx: &Context, form: &Comprehension, data: &[Vec<f64>], what: &str) {
    assert!(lowerable(form) || super::contract::prepare(form).is_some(), "{what}: the form has a lowering");
    let got = values(&build(ctx, form));
    let expected = reference(form, data);
    assert_eq!(got.len(), expected.len(), "{what}");
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(g, e, "{what}: element {i}");
    }
}

fn mul01() -> Vec<Instr> {
    vec![binary(BinOp::Mul, Ref::Input(0), Ref::Input(1))]
}

/// All permutations of 0..n.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 1 {
        return vec![vec![0]];
    }
    let mut out = Vec::new();
    for rest in permutations(n - 1) {
        for at in 0..n {
            let mut p = rest.clone();
            p.insert(at, n - 1);
            out.push(p);
        }
    }
    out
}

/// `sum_k lhs(.., ) * rhs(..)` over dims `n`, `m`, `k` in every order of the dims, every order of the axes of each operand and
/// both orders of the output, with a broadcast axis of extent 1 on the operands: G-B1 against the f64 reference.
#[test]
fn a_product_sum_over_every_permutation_of_axes() {
    let ctx = device();
    let (n, m) = (5u64, 3u64);
    for k in [1u64, 2, 31, 40] {
        let extents = [n, m, k];
        for space_order in permutations(3) {
            for lhs_axes in permutations(2) {
                for rhs_axes in permutations(2) {
                    for out_swap in [false, true] {
                        // The dims in the order `space_order`: dim `i` stands for the logical dim `space_order[i]` (0 = n, 1 = m, 2 = k).
                        let dims: Vec<(u64, bool)> = space_order.iter().map(|&l| (extents[l], l == 2)).collect();
                        let at = |logical: usize| space_order.iter().position(|&l| l == logical).unwrap();
                        // lhs reads (k, m) in the axes `lhs_axes`, rhs reads (n, k).
                        let side = |logicals: [usize; 2], axes: &[usize]| {
                            let ordered: Vec<usize> = axes.iter().map(|&a| logicals[a]).collect();
                            let mut shape = [1u32; 4];
                            let mut rows = Vec::new();
                            for (a, &l) in ordered.iter().enumerate() {
                                shape[a] = extents[l] as u32;
                                rows.push(row(&[(at(l), 1)], 0));
                            }
                            // A trailing axis of extent 1 that every point reads at 0.
                            shape[2] = 1;
                            rows.push(row(&[], 0));
                            rows.push(row(&[], 0));
                            Read::plain(shape, rows)
                        };
                        let reads = [side([2, 1], &lhs_axes), side([0, 2], &rhs_axes)];
                        let (n_dim, m_dim) = (at(0), at(1));
                        let out: Vec<usize> = if out_swap { vec![m_dim, n_dim] } else { vec![n_dim, m_dim] };
                        let (f, data) = form(&ctx, &dims, &out, &reads, mul01(), CombinePart::Add);
                        check(&ctx, &f, &data, &format!("k={k} space={space_order:?} lhs={lhs_axes:?} rhs={rhs_axes:?} swap={out_swap}"));
                    }
                }
            }
        }
    }
}

#[test]
fn reversed_and_sliced_maps_read_the_right_elements() {
    let ctx = device();
    // lhs is a slice of a wider source (offset 2, step 1), rhs reads k reversed.
    let (n, m, k) = (4u64, 3u64, 33u64);
    let dims = [(n, false), (m, false), (k, true)];
    let reads = [
        Read::plain([(k + 5) as u32, m as u32, 1, 1], vec![row(&[(2, 1)], 2), row(&[(1, 1)], 0)]),
        Read::plain([n as u32, k as u32, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, -1)], k as i64 - 1)]),
    ];
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, mul01(), CombinePart::Add);
    check(&ctx, &f, &data, "slice and reverse");
}

#[test]
fn a_k_of_4097_and_prime_extents() {
    let ctx = device();
    for (n, m, k) in [(7u64, 11u64, 4097u64), (1, 13, 4097), (2, 1, 17)] {
        let dims = [(n, false), (m, false), (k, true)];
        let reads = [
            Read::plain([k as u32, m as u32, 1, 1], vec![row(&[(2, 1)], 0), row(&[(1, 1)], 0)]),
            Read::plain([n as u32, k as u32, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, 1)], 0)]),
        ];
        let (f, data) = form(&ctx, &dims, &[0, 1], &reads, mul01(), CombinePart::Add);
        check(&ctx, &f, &data, &format!("n={n} m={m} k={k}"));
    }
}

#[test]
fn min_max_and_prod_combiners_and_bodies_of_one_access() {
    let ctx = device();
    let dims = [(5u64, false), (3, false), (9, true)];
    let reads = [
        Read::plain([9, 3, 1, 1], vec![row(&[(2, 1)], 0), row(&[(1, 1)], 0)]),
        Read::plain([5, 9, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, 1)], 0)]),
    ];
    for part in [CombinePart::Min, CombinePart::Max] {
        let (f, data) = form(&ctx, &dims, &[0, 1], &reads, vec![binary(BinOp::Add, Ref::Input(0), Ref::Input(1))], part);
        check(&ctx, &f, &data, &format!("{part:?}"));
    }
    // A squared distance `sum (a - b)^2`.
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, vec![binary(BinOp::Sub, Ref::Input(0), Ref::Input(1)), binary(BinOp::Mul, Ref::Tmp(0), Ref::Tmp(0))], CombinePart::Add);
    check(&ctx, &f, &data, "distance");
    // Nothing reduces: the body per point.
    let dims = [(5u64, false), (3, false)];
    let reads = [Read::plain([5, 3, 1, 1], vec![row(&[(0, 1)], 0), row(&[(1, 1)], 0)]), Read::plain([3, 5, 1, 1], vec![row(&[(1, 1)], 0), row(&[(0, 1)], 0)])];
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, mul01(), CombinePart::Add);
    check(&ctx, &f, &data, "elementwise");
}

#[test]
fn a_budget_smaller_than_the_space_tiles_it() {
    let ctx = device();
    let (n, m, k) = (6u64, 5u64, 40u64);
    let dims = [(n, false), (m, false), (k, true)];
    let reads = [
        Read::plain([k as u32, m as u32, 1, 1], vec![row(&[(2, 1)], 0), row(&[(1, 1)], 0)]),
        Read::plain([n as u32, k as u32, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, 1)], 0)]),
    ];
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, mul01(), CombinePart::Add);
    let whole = values(&build(&ctx, &f));
    // Slabs of the output only (the reduce axis fits), then chunks of the reduce axis too (partial results combine in order).
    for budget in [200u64, 60, 41, 40, 39, 17, 7] {
        TEST_BUDGET.with(|b| b.set(Some(budget)));
        let plan = prepare(&f).unwrap();
        assert!(plan.tiles() > 1 || budget >= n * m * k, "budget {budget}");
        let first = values(&build(&ctx, &f));
        let second = values(&build(&ctx, &f));
        TEST_BUDGET.with(|b| b.set(None));
        assert_eq!(first, whole, "budget {budget}");
        assert_eq!(first, second, "chunk-order determinism at budget {budget}");
        assert_eq!(first, reference(&f, &data), "budget {budget}");
    }
    assert!(tile_budget() > 1 << 20);
}

// -- G-B2: the taps of a window --

use crate::error::LumaError;
use crate::image::{Border, ConvSpec};
use crate::jit::comprehension::build::WindowGeom;
use crate::jit::structured::strategy::FamilyTag;
use crate::profile::DecisionSite;

/// The form of an API op as a form no tag claims.
fn untagged(mut form: Comprehension) -> Comprehension {
    form.origin = Origin::Rewritten(RuleId(1));
    form
}

fn stored(ctx: &Context, len: usize, seed: usize) -> Array<f32> {
    let values: Vec<f32> = (0..len).map(|i| ((i * 5 + seed * 3 + i / 7) % 9) as f32 - 3.0).collect();
    Array::from_slice_on(ctx, &values, len).unwrap()
}

#[test]
fn a_correlation_with_few_taps_is_unrolled() {
    let ctx = device();
    for taps in [3usize, 9, 64] {
        for (stride, padding) in [(1usize, 0usize), (1, taps / 2), (2, 1)] {
            let len = 100usize;
            let (x, w) = (stored(&ctx, len, 1), stored(&ctx, taps, 2));
            let out = (len + 2 * padding - taps) / stride + 1;
            let form = untagged(Comprehension::conv1d(x.src().ok().unwrap(), w.src().ok().unwrap(), len, taps, out, stride, padding).unwrap());
            let plan = prepare(&form).expect("a lowering");
            assert!(plan.unrolls() && plan.taps() == taps as u64, "taps={taps}");
            let expected = x.conv1d(&w, stride, padding).to_vec().unwrap();
            let got = build(&ctx, &form).to_vec().unwrap();
            assert_eq!(got, expected, "taps={taps} stride={stride} padding={padding}");
        }
    }
}

fn geom2(src: [u32; 2], k: [u32; 2], before: [u32; 2], out: [u32; 2]) -> WindowGeom {
    WindowGeom { src: [src[0], src[1], 1, 1], k: [k[0], k[1], 1], stride: [1, 1, 1], before: [before[0], before[1], 0], out: [out[0], out[1], 1], three_d: false }
}

#[test]
fn a_2d_correlation_matches_conv2_for_every_border() {
    let ctx = device();
    let (w, h, kw, kh) = (13u32, 9u32, 3u32, 5u32);
    let x = stored(&ctx, (w * h) as usize, 3).reshape([w as usize, h as usize]);
    let kernel = stored(&ctx, (kw * kh) as usize, 4).reshape([kw as usize, kh as usize]);
    for border in [Border::Zero, Border::Edge, Border::Mirror, Border::Wrap] {
        let geom = geom2([w, h], [kw, kh], [kw / 2, kh / 2], [w, h]);
        let (xs, ks) = (x.src().ok().unwrap(), kernel.src().ok().unwrap());
        let form = untagged(Comprehension::conv(ConvSpec::new().border(border), &geom, border, xs, ks).unwrap());
        let plan = prepare(&form).expect("a lowering");
        assert!(plan.unrolls() && plan.taps() == u64::from(kw * kh));
        let expected = x.conv2(&kernel, ConvSpec::new().border(border)).to_vec().unwrap();
        assert_eq!(build(&ctx, &form).to_vec().unwrap(), expected, "{border:?}");
    }
}

#[test]
fn more_than_the_unroll_limit_has_no_lowering() {
    let ctx = device();
    let taps = 65usize;
    let len = 200usize;
    let (x, w) = (stored(&ctx, len, 1), stored(&ctx, taps, 2));
    let form = untagged(Comprehension::conv1d(x.src().ok().unwrap(), w.src().ok().unwrap(), len, taps, len - taps + 1, 1, 0).unwrap());
    assert!(!lowerable(&form));
    let built = build(&ctx, &form);
    match built.to_vec() {
        Err(error) => assert!(format!("{error:?}").contains("InvalidShape") || format!("{error}").contains("no lowering"), "{error}"),
        Ok(_) => panic!("a form without a lowering poisons its array"),
    }
    let _ = LumaError::InvalidShape(String::new());
}

// -- The registry --

#[test]
fn the_generic_strategies_record_their_decision() {
    let ctx = device();
    ctx.record_decisions(true);
    let dims = [(5u64, false), (3, false), (9, true)];
    let reads = [
        Read::plain([9, 3, 1, 1], vec![row(&[(2, 1)], 0), row(&[(1, 1)], 0)]),
        Read::plain([5, 9, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, 1)], 0)]),
    ];
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, mul01(), CombinePart::Add);
    let got = values(&build(&ctx, &f));
    assert_eq!(got, reference(&f, &data));
    let decisions: Vec<_> = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::Comprehension).collect();
    assert_eq!(decisions.len(), 1, "{decisions:?}");
    assert!(decisions[0].chosen.starts_with("generic-"), "{}", decisions[0].chosen);
    assert_eq!(decisions[0].chosen, "generic-reduce");
    // A taps form is the unrolled strategy.
    let (x, w) = (stored(&ctx, 40, 1), stored(&ctx, 5, 2));
    let conv = untagged(Comprehension::conv1d(x.src().ok().unwrap(), w.src().ok().unwrap(), 40, 5, 36, 1, 0).unwrap());
    let _ = build(&ctx, &conv).to_vec().unwrap();
    let decisions: Vec<_> = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::Comprehension).collect();
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].chosen, "generic-unrolled");
    assert_eq!(crate::jit::structured::strategy::StrategyId::GENERIC_REDUCE.family(), FamilyTag::Generic);
}

#[test]
fn an_api_form_never_reaches_the_generic_strategies() {
    let ctx = device();
    let (x, w) = (stored(&ctx, 40, 1), stored(&ctx, 5, 2));
    let api = Comprehension::conv1d(x.src().ok().unwrap(), w.src().ok().unwrap(), 40, 5, 36, 1, 0).unwrap();
    assert!(build(&ctx, &api).to_vec().is_err(), "an API form runs through its own strategy");
}

// -- Compensation --

use crate::jit::comprehension::Compensation;

fn ulp(x: f64) -> f64 {
    let x = x as f32;
    (f32::from_bits(x.to_bits() + 1) - x).abs() as f64
}

/// A sum of `len` values that a plain `f32` accumulation rounds badly: of mixed magnitudes, all positive.
fn lumpy(len: usize) -> Vec<f32> {
    (0..len).map(|i| 0.1 + ((i.wrapping_mul(2654435761)) % 1000) as f32 / 1000.0).collect()
}

#[test]
fn compensated_sums_are_accurate_to_an_ulp() {
    let ctx = device();
    let len = 10_000_000usize;
    let values = lumpy(len);
    let array = Array::<f32>::from_slice_on(&ctx, &values, len).unwrap();
    let truth: f64 = values.iter().map(|&v| f64::from(v)).sum();
    for compensation in [Compensation::None, Compensation::Neumaier] {
        let mut f = Comprehension::reduce(array.src().ok().unwrap(), len, crate::builtin::ReduceList::new(&[crate::builtin::ReduceOp::Sum]), ElemTy::F32);
        f.origin = Origin::Rewritten(RuleId(2));
        f.combiner.as_mut().unwrap().compensation = compensation;
        let got = f64::from(build(&ctx, &f).to_vec().unwrap()[0]);
        let error = (got - truth).abs();
        if compensation == Compensation::Neumaier {
            assert!(error <= ulp(truth), "Neumaier: {got} vs {truth} (ulp {})", ulp(truth));
        }
        // The control (`Compensation::None`) rounds like the device's `f32` accumulation: bits of the CPU backend's blocked sum are
        // as good as an ulp here, so it is asserted by the GPU gate (`tests/all/recognition.rs`), not here.
    }
}

#[test]
fn a_compensated_dot_product_multiplies_exactly() {
    let ctx = device();
    let len = 1_000_000usize;
    let a: Vec<f32> = (0..len).map(|i| 1000.0 + (i % 977) as f32 * 0.37).collect();
    let b: Vec<f32> = (0..len).map(|i| if i % 2 == 0 { 1.0 + (i % 31) as f32 * 1e-3 } else { -(1.0 + (i % 29) as f32 * 1e-3) }).collect();
    let (sa, sb) = (Array::<f32>::from_slice_on(&ctx, &a, len).unwrap(), Array::<f32>::from_slice_on(&ctx, &b, len).unwrap());
    let truth: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    let dot = |c: Compensation| {
        let mut f = Comprehension::dot(Array::<f32>::from_slice_on(&ctx, &[0f32; 1], 1).unwrap().src().ok().unwrap(), 1, ElemTy::F32);
        // Two accesses over one reduce dim.
        let access = |s: &Array<f32>| Access { src: s.src().ok().unwrap(), shape: [len as u32, 1, 1, 1], ty: ElemTy::F32, map: MapRef::owned(AffineMap::following([0])), edge: Edge::None, fill: None, indirect: None, props: Props::NONE };
        f.inputs = smallvec![access(&sa), access(&sb)];
        f.space[0].extent = len as u64;
        f.body = Body { instrs: std::sync::Arc::new(mul01()), scalars: smallvec![], outs: smallvec![0] };
        f.origin = Origin::Rewritten(RuleId(3));
        f.combiner.as_mut().unwrap().compensation = c;
        f64::from(build(&ctx, &f).to_vec().unwrap()[0])
    };
    let got = dot(Compensation::Dot2);
    assert!((got - truth).abs() <= ulp(truth), "Dot2: {got} vs {truth}");
    let neumaier = dot(Compensation::Neumaier);
    assert!((neumaier - truth).abs() <= 4.0 * ulp(truth), "Neumaier of f32 products: {neumaier} vs {truth}");
}

// -- G-A: the contraction tail --

use crate::jit::structured::emit::Emit;
use std::panic::Location;

/// Runs G-A directly (the registry would take the reduction tail for a product this small) and compares with the reference.
#[track_caller]
fn check_contract(ctx: &Context, form: &Comprehension, data: &[Vec<f64>], what: &str) {
    let plan = super::contract::prepare(form).unwrap_or_else(|| panic!("{what}: the form has a contraction lowering"));
    let mut emit = Emit::now(ctx);
    let storage = plan.run(&mut emit, Location::caller()).unwrap_or_else(|f| panic!("{what}: {}", f.into_error()));
    let dims = super::output_dims(form);
    let got = Array::<f32>::from_storage(ctx, crate::shape::Shape::from(dims), storage).to_vec().unwrap();
    let expected = reference(form, data);
    assert_eq!(got.len(), expected.len(), "{what}");
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(f64::from(*g), *e, "{what}: element {i}");
    }
}

fn product_reads(n: u64, m: u64, k: u64) -> [Read; 2] {
    [
        Read::plain([k as u32, m as u32, 1, 1], vec![row(&[(2, 1)], 0), row(&[(1, 1)], 0)]),
        Read::plain([n as u32, k as u32, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, 1)], 0)]),
    ]
}

#[test]
fn contractions_of_other_bodies_and_combiners() {
    let ctx = device();
    // Aligned (32, 32, 32) and every kind of unaligned shape (the k guard: K = 17 pads the last slice).
    for (n, m, k) in [(32u64, 32u64, 32u64), (33, 35, 17), (5, 3, 9), (64, 1, 40), (1, 7, 3)] {
        let dims = [(n, false), (m, false), (k, true)];
        let reads = product_reads(n, m, k);
        let cases: Vec<(&str, Vec<Instr>, CombinePart)> = vec![
            ("sum of products", mul01(), CombinePart::Add),
            ("min plus", vec![binary(BinOp::Add, Ref::Input(0), Ref::Input(1))], CombinePart::Min),
            ("max plus", vec![binary(BinOp::Add, Ref::Input(0), Ref::Input(1))], CombinePart::Max),
            ("max times", mul01(), CombinePart::Max),
            ("min times", mul01(), CombinePart::Min),
            ("distance", vec![binary(BinOp::Sub, Ref::Input(0), Ref::Input(1)), binary(BinOp::Mul, Ref::Tmp(0), Ref::Tmp(0))], CombinePart::Add),
            ("asymmetric", vec![binary(BinOp::Sub, Ref::Input(0), Ref::Input(1)), binary(BinOp::Max, Ref::Tmp(0), Ref::Input(1))], CombinePart::Add),
        ];
        for (name, instrs, part) in cases {
            let (f, data) = form(&ctx, &dims, &[0, 1], &reads, instrs, part);
            check_contract(&ctx, &f, &data, &format!("{name} n={n} m={m} k={k}"));
        }
    }
}

#[test]
fn contractions_with_the_operands_exchanged() {
    // The output has `m` faster than `n`: the sides are exchanged, and an asymmetric body reads its arguments in the right order.
    let ctx = device();
    let (n, m, k) = (6u64, 5u64, 19u64);
    let dims = [(n, false), (m, false), (k, true)];
    let reads = product_reads(n, m, k);
    for body in [mul01(), vec![binary(BinOp::Sub, Ref::Input(0), Ref::Input(1)), binary(BinOp::Max, Ref::Tmp(0), Ref::Input(1))]] {
        let (f, data) = form(&ctx, &dims, &[1, 0], &reads, body, CombinePart::Add);
        check_contract(&ctx, &f, &data, "m before n");
    }
}

#[test]
fn batched_contractions_share_or_do_not_share_operands() {
    let ctx = device();
    let (n, m, k, b) = (7u64, 5u64, 18u64, 3u64);
    // dims: n, m, b, k.
    let dims = [(n, false), (m, false), (b, false), (k, true)];
    let both = [
        Read::plain([k as u32, m as u32, b as u32, 1], vec![row(&[(3, 1)], 0), row(&[(1, 1)], 0), row(&[(2, 1)], 0)]),
        Read::plain([n as u32, k as u32, b as u32, 1], vec![row(&[(0, 1)], 0), row(&[(3, 1)], 0), row(&[(2, 1)], 0)]),
    ];
    for (name, body, part) in [("sum", mul01(), CombinePart::Add), ("min plus", vec![binary(BinOp::Add, Ref::Input(0), Ref::Input(1))], CombinePart::Min)] {
        let (f, data) = form(&ctx, &dims, &[0, 1, 2], &both, body.clone(), part);
        check_contract(&ctx, &f, &data, &format!("batched {name}"));
        // A shared rhs (no batch row): the batch of the lhs is more rows.
        let shared = [both[0].clone(), Read::plain([n as u32, k as u32, 1, 1], vec![row(&[(0, 1)], 0), row(&[(3, 1)], 0)])];
        let (f, data) = form(&ctx, &dims, &[0, 1, 2], &shared, body, part);
        check_contract(&ctx, &f, &data, &format!("shared rhs {name}"));
    }
    // Two batch dims.
    let dims = [(4u64, false), (3, false), (2, false), (3, false), (9, true)];
    let reads = [
        Read::plain([9, 3, 2, 3], vec![row(&[(4, 1)], 0), row(&[(1, 1)], 0), row(&[(2, 1)], 0), row(&[(3, 1)], 0)]),
        Read::plain([4, 9, 2, 3], vec![row(&[(0, 1)], 0), row(&[(4, 1)], 0), row(&[(2, 1)], 0), row(&[(3, 1)], 0)]),
    ];
    let (f, data) = form(&ctx, &dims, &[0, 1, 2, 3], &reads, mul01(), CombinePart::Add);
    check_contract(&ctx, &f, &data, "two batch dims");
}

#[test]
fn a_body_of_three_inputs_is_two_operand_expressions() {
    // sum_k (a(k, m) * s(k)) * b(n, k): the scale rides with one side.
    let ctx = device();
    let (n, m, k) = (5u64, 4u64, 21u64);
    let dims = [(n, false), (m, false), (k, true)];
    let reads = [
        Read::plain([k as u32, m as u32, 1, 1], vec![row(&[(2, 1)], 0), row(&[(1, 1)], 0)]),
        Read::plain([k as u32, 1, 1, 1], vec![row(&[(2, 1)], 0)]),
        Read::plain([n as u32, k as u32, 1, 1], vec![row(&[(0, 1)], 0), row(&[(2, 1)], 0)]),
    ];
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, vec![binary(BinOp::Mul, Ref::Input(0), Ref::Input(1)), binary(BinOp::Mul, Ref::Tmp(0), Ref::Input(2))], CombinePart::Add);
    check_contract(&ctx, &f, &data, "scaled product");
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, vec![binary(BinOp::Mul, Ref::Input(0), Ref::Input(1)), binary(BinOp::Mul, Ref::Tmp(0), Ref::Input(2))], CombinePart::Max);
    check_contract(&ctx, &f, &data, "scaled product, max");
}

#[test]
fn the_registry_picks_the_contraction_tail_for_a_big_product() {
    let ctx = device();
    ctx.record_decisions(true);
    let (n, m, k) = (64u64, 64u64, 64u64);
    let dims = [(n, false), (m, false), (k, true)];
    let reads = product_reads(n, m, k);
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, vec![binary(BinOp::Add, Ref::Input(0), Ref::Input(1))], CombinePart::Min);
    let got = values(&build(&ctx, &f));
    assert_eq!(got, reference(&f, &data));
    let decisions: Vec<_> = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::Comprehension).collect();
    assert_eq!(decisions.len(), 1, "{decisions:?}");
    assert_eq!(decisions[0].chosen, "generic-contract", "{:?}", decisions[0]);
}

// -- gathers --

use crate::jit::comprehension::Indirect;

#[test]
fn a_gathered_access_reads_the_elements_an_index_names() {
    // y[i] = sum_j x[col[j, i]] * val[j, i]: the rows of a sparse matrix, dense in `j`.
    let ctx = device();
    let (rows, per, columns) = (6u64, 4u64, 11u64);
    let col_values: Vec<u32> = (0..rows * per).map(|e| ((e * 5 + 3) % columns) as u32).collect();
    let col = Array::<u32>::from_slice_on(&ctx, &col_values, [per as usize, rows as usize]).unwrap().src().ok().unwrap();
    // Dims: i (P), j (R).
    let dims = [(rows, false), (per, true)];
    let reads = [
        Read::plain([columns as u32, 1, 1, 1], vec![AffineRow::ZERO]),
        Read::plain([per as u32, rows as u32, 1, 1], vec![row(&[(1, 1)], 0), row(&[(0, 1)], 0)]),
    ];
    let (mut f, data) = form(&ctx, &dims, &[0], &reads, mul01(), CombinePart::Add);
    let mut index_map = AffineMap::ZERO;
    index_map.rows[0] = row(&[(1, 1)], 0);
    index_map.rows[1] = row(&[(0, 1)], 0);
    f.inputs[0].indirect = Some(Box::new(Indirect { index: col, index_shape: [per as u32, rows as u32, 1, 1], index_map, row: 0 }));
    f.validate().unwrap();
    assert!(lowerable(&f));
    let index_values: Vec<f64> = col_values.iter().map(|&v| f64::from(v)).collect();
    let refs: Vec<&[f64]> = data.iter().map(Vec::as_slice).collect();
    let expected = f.eval_reference_with(&refs, &[Some(&index_values), None]);
    assert_eq!(values(&build(&ctx, &f)), expected);
}

#[test]
fn a_product_sum_equals_the_hand_written_broadcast_sum() {
    // `(a.broadcast_to([K, M, N]) * b.broadcast_to([K, M, N])).sum_axis(0)`: the program G-B1 builds is that one.
    let ctx = device();
    let (k, m, n) = (31u64, 5u64, 7u64);
    let dims = [(m, false), (n, false), (k, true)];
    let reads = [
        Read::plain([k as u32, m as u32, 1, 1], vec![row(&[(2, 1)], 0), row(&[(0, 1)], 0)]),
        Read::plain([k as u32, 1, n as u32, 1], vec![row(&[(2, 1)], 0), AffineRow::ZERO, row(&[(1, 1)], 0)]),
    ];
    let (f, data) = form(&ctx, &dims, &[0, 1], &reads, mul01(), CombinePart::Add);
    let as_f32 = |values: &[f64]| values.iter().map(|&v| v as f32).collect::<Vec<f32>>();
    let a = Array::<f32>::from_slice_on(&ctx, &as_f32(&data[0]), [k as usize, m as usize, 1]).unwrap();
    let b = Array::<f32>::from_slice_on(&ctx, &as_f32(&data[1]), [k as usize, 1, n as usize]).unwrap();
    let by_hand = (&a.broadcast_to([k as usize, m as usize, n as usize]) * &b.broadcast_to([k as usize, m as usize, n as usize])).sum_axis(0).to_vec().unwrap();
    assert_eq!(build(&ctx, &f).to_vec().unwrap(), by_hand);
}

/// A form with no parallel dim (one output point) over a long reduce dim: exact where every partial sum is exact in `f32`, and on a
/// GPU fast at 16M elements (it took 3000x the hand-written `(a * b).sum()` when one workgroup reduced the whole line).
#[test]
fn a_reduction_with_no_parallel_dim_is_split_over_the_device() {
    let ctx = device();
    let sizes: &[u64] = if ctx.is_cpu() { &[1 << 16, 1 << 17] } else { &[1 << 20, 1 << 24] };
    for &n in sizes {
        for (part, name) in [(CombinePart::Add, "sum"), (CombinePart::Min, "min"), (CombinePart::Max, "max"), (CombinePart::Mul, "prod")] {
            // `prod` of many values is not finite: three values (`n` is the reduce extent of the other combiners only).
            let n = if part == CombinePart::Mul { 3 } else { n };
            let reads = [Read::plain([n as u32, 1, 1, 1], vec![row(&[(0, 1)], 0)]), Read::plain([n as u32, 1, 1, 1], vec![row(&[(0, 1)], 0)])];
            let (f, data) = form(&ctx, &[(n, true)], &[], &reads, mul01(), part);
            let started = std::time::Instant::now();
            let got = values(&build(&ctx, &f));
            let took = started.elapsed();
            let want = reference(&f, &data);
            assert_eq!(got.len(), 1, "{name}");
            // The sums of 2^24 products exceed what `f32` holds exactly: those rows are timed, not compared for the last bits.
            if n < 1 << 22 || part != CombinePart::Add {
                assert_eq!(got[0], want[0], "{name} of {n}");
            }
            if !ctx.is_cpu() && n >= 1 << 22 {
                // The hand-written sum of 16M products takes well under 10 ms; the single workgroup took over a second.
                assert!(took < std::time::Duration::from_millis(300), "{name} of {n} elements took {took:?}");
            }
        }
    }
}

// -- segments --

#[test]
fn a_segmented_dim_reduces_the_entries_of_each_segment() {
    let ctx = device();
    let offsets = [0u32, 2, 2, 6, 7, 10];
    let (rows, entries) = (5u64, 10u64);
    let ptr = Array::<u32>::from_slice_on(&ctx, &offsets, offsets.len()).unwrap().src().ok().unwrap();
    for part in [CombinePart::Add, CombinePart::Min, CombinePart::Max] {
        // Dims: r (P, the rows), j (the entries, segmented by r).
        let dims = [(rows, false), (entries, true)];
        let reads = [Read::plain([entries as u32, 1, 1, 1], vec![row(&[(1, 1)], 0)]), Read::plain([entries as u32, 1, 1, 1], vec![row(&[(1, 1)], 0)])];
        let (mut f, data) = form(&ctx, &dims, &[0], &reads, mul01(), part);
        f.space[1].kind = crate::jit::comprehension::DimKind::Segmented { offsets: Box::new(ptr.clone()), selector: 0 };
        f.validate().unwrap();
        let products: Vec<f64> = data[0].iter().zip(&data[1]).map(|(a, b)| a * b).collect();
        let expected: Vec<f64> = offsets
            .windows(2)
            .map(|w| {
                let segment = &products[w[0] as usize..w[1] as usize];
                match part {
                    CombinePart::Add => segment.iter().sum(),
                    CombinePart::Min => segment.iter().copied().fold(f64::INFINITY, f64::min),
                    _ => segment.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                }
            })
            .collect();
        assert!(lowerable(&f));
        assert_eq!(values(&build(&ctx, &f)), expected, "{part:?}");
    }
}
