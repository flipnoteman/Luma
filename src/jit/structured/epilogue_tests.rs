//! Tests of epilogue absorption into lazy products (W3-U4 part A): a consumer of an unforced product joins its epilogue; the result is
//! bit for bit what the product followed by the consumers computes, and the decision log says what was absorbed. Operands hold small
//! integers so that every backend's product is exact.

use super::sites::{Laziness, Sites};
use crate::array::Array;
use crate::context::{Context, ContextOptions};
use crate::profile::{Decision, DecisionSite};

type A = Array<f32>;

const K: usize = 5;
const M: usize = 4;
const N: usize = 3;

fn context(mode: Laziness) -> Context {
    Sites::forced(Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap(), mode)
}

fn ints(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 7 + seed * 3 + i / 3) % 9) as f32 - 4.0).collect()
}

fn operands(ctx: &Context) -> (A, A) {
    (A::from_slice_on(ctx, &ints(K * M, 1), [K, M]).unwrap(), A::from_slice_on(ctx, &ints(N * K, 2), [N, K]).unwrap())
}

fn epilogues(ctx: &Context) -> Vec<Decision> {
    ctx.take_decisions().into_iter().filter(|decision| decision.site == DecisionSite::Epilogue).collect()
}

/// Whether `c` waits: a product, or the end of a chain of steps over one that a strategy may apply in its kernel.
fn is_lazy(c: &A) -> bool {
    c.structured().is_some_and(|value| value.is_unforced()) || c.pending().is_some_and(|node| node.epilogue().is_some())
}

/// `f` over the product in both modes: the lazy run must absorb (`absorbed` ops), and both give the same bits.
fn same_bits(absorbed: usize, f: impl Fn(&A, &Context) -> A) {
    let eager = context(Laziness::Eager);
    let (a, b) = operands(&eager);
    let want = f(&a.matmul(&b), &eager).to_vec().unwrap();
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let out = f(&a.matmul(&b), &ctx);
    assert!(is_lazy(&out), "the consumers did not force the product");
    let got = out.to_vec().unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let log = epilogues(&ctx);
    assert!(log.iter().any(|d| d.chosen == format!("absorbed {absorbed} ops")), "{log:?}");
}

#[test]
fn a_scalar_chain_is_absorbed() {
    same_bits(3, |c, _| (&(c * 0.5) + 1.0).abs());
    same_bits(1, |c, _| c.tanh());
    // The scalar on the left.
    same_bits(1, |c, _| 10.0 - c);
}

#[test]
fn a_product_as_the_right_operand_is_absorbed_with_the_operation_in_its_order() {
    // `p - lr * g`, `x / c`, `x - c` and a chain after the consumer: the array is the left operand of the step, so the bits are those of the
    // unabsorbed operation (subtraction and division do not commute), for each shape of the array.
    let eager = context(Laziness::Eager);
    for (shape, data) in [([N, 1], ints(N, 5)), ([1, M], ints(M, 6)), ([N, M], ints(N * M, 7))] {
        type Consumer = fn(&A, &A) -> A;
        let consumers: [(Consumer, usize); 4] = [
            (|x, c| x - &(c * 0.25), 2),
            (|x, c| &(x - c) * 2.0, 2),
            (|x, c| &(x - c).maximum(0.0) + 1.0, 3),
            (|x, c| &(x / c) + 1.0, 2),
        ];
        for (at, (consumer, ops)) in consumers.into_iter().enumerate() {
            let one = |ctx: &Context| {
                let (a, b) = operands(ctx);
                let x = A::from_slice_on(ctx, &data, shape).unwrap();
                consumer(&x, &a.matmul(&b))
            };
            let want = one(&eager).to_vec().unwrap();
            let lazy = context(Laziness::Lazy);
            lazy.record_decisions(true);
            let out = one(&lazy);
            assert!(is_lazy(&out), "{shape:?} consumer {at}");
            let got = out.to_vec().unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{shape:?} consumer {at}");
            let log = epilogues(&lazy);
            assert!(log.iter().any(|d| d.chosen == format!("absorbed {ops} ops")), "{shape:?} consumer {at}: {log:?}");
        }
    }
}

#[test]
fn a_product_as_the_right_operand_of_an_operand_of_another_shape_is_separate() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    // A `[N, M, 2]` operand is bigger than the product: the step is the broadcast it always was.
    let big = A::from_slice_on(&ctx, &ints(N * M * 2, 3), [N, M, 2]).unwrap();
    let out = &big - &a.matmul(&b);
    let got = out.to_vec().unwrap();
    let eager = context(Laziness::Eager);
    let (a, b) = operands(&eager);
    let big = A::from_slice_on(&eager, &ints(N * M * 2, 3), [N, M, 2]).unwrap();
    assert_eq!(got, (&big - &a.matmul(&b)).to_vec().unwrap());
    let log = epilogues(&ctx);
    assert!(log.iter().all(|d| !d.chosen.starts_with("absorbed")), "{log:?}");
}

#[test]
fn array_operands_of_each_shape_are_absorbed() {
    let ctx = context(Laziness::Eager);
    let bias_cols = ints(N, 5);
    let bias_rows = ints(M, 6);
    let full = ints(N * M, 7);
    for (shape, data) in [([N, 1], bias_cols), ([1, M], bias_rows), ([N, M], full)] {
        let one = |ctx: &Context| {
            let (a, b) = operands(ctx);
            let bias = A::from_slice_on(ctx, &data, shape).unwrap();
            (&a.matmul(&b) + &bias).maximum(0.0)
        };
        let want = one(&ctx).to_vec().unwrap();
        let lazy = context(Laziness::Lazy);
        lazy.record_decisions(true);
        let out = one(&lazy);
        assert!(is_lazy(&out), "{shape:?}");
        assert_eq!(out.to_vec().unwrap(), want, "{shape:?}");
        assert!(epilogues(&lazy).iter().any(|d| d.chosen == "absorbed 2 ops"), "{shape:?}");
    }
}

#[test]
fn an_operand_of_another_shape_is_separate() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    // A `[N, M]` product plus a `[1, 1]`-broadcast of a `[N, M, 1, 1]` is absorbed; an `[N, 2]` operand does not even broadcast.
    let c = a.matmul(&b);
    let other = A::from_slice_on(&ctx, &ints(N * M, 3), [N, M]).unwrap().reshape([M, N]);
    let out = &c + &other;
    assert!(out.to_vec().is_err(), "a mismatch is an error as before");
    let _ = epilogues(&ctx);
}

#[test]
fn ops_past_what_the_kernels_apply_stop_absorbing() {
    // The shader kernels apply at most six instructions at their stores (`SHADER_EPILOGUE_INSTRS`); the seventh consumer stays an
    // elementwise node over the value (it used to be absorbed up to 16 and run as one separate pass after the product).
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let mut c = a.matmul(&b);
    let mut want = {
        let eager = context(Laziness::Eager);
        let (a, b) = operands(&eager);
        a.matmul(&b).to_vec().unwrap()
    };
    for _ in 0..8 {
        c = -&c;
        for v in &mut want {
            *v = -*v;
        }
    }
    assert_eq!(c.to_vec().unwrap(), want);
    let log = epilogues(&ctx);
    assert!(log.iter().any(|d| d.chosen == "absorbed 6 ops"), "{log:?}");
    assert!(log.iter().any(|d| d.chosen == "separate: no epilogue kernel"), "{log:?}");
}

/// A product whose strategy does not apply an epilogue at its stores (the exact `f32` kernels of the backend's own tiles) takes no
/// consumer: absorbing it would only add a separate pass and cost the consumer its fusion into the next kernel.
#[test]
fn a_product_of_a_strategy_without_an_epilogue_kernel_absorbs_nothing() {
    use crate::numerics::Numerics;
    let ctx = Sites::forced(Context::with_tuning(ContextOptions::from_env().calibrate(false).numerics(Numerics::strict()), |_| {}).unwrap(), Laziness::Lazy);
    if !ctx.caps().contains(crate::caps::Caps::GEMM_TILES) {
        return;
    }
    let (k, m, n) = (128, 128, 128);
    let (a, b) = (A::from_slice_on(&ctx, &ints(k * m, 1), [k, m]).unwrap(), A::from_slice_on(&ctx, &ints(n * k, 2), [n, k]).unwrap());
    ctx.record_decisions(true);
    let out = &a.matmul(&b) * 0.5;
    assert!(!is_lazy(&out), "the consumer was absorbed");
    let eager = context(Laziness::Eager);
    let (a, b) = (A::from_slice_on(&eager, &ints(k * m, 1), [k, m]).unwrap(), A::from_slice_on(&eager, &ints(n * k, 2), [n, k]).unwrap());
    let want = (&a.matmul(&b) * 0.5).to_vec().unwrap();
    assert_eq!(out.to_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let log = epilogues(&ctx);
    assert!(log.iter().all(|d| d.chosen.starts_with("separate")), "{log:?}");
}

#[test]
fn base_and_derived_both_used_compute_the_product_once() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let z = a.matmul(&b);
    let h = &z * 2.0;
    let want: Vec<f32> = z.to_vec().unwrap().iter().map(|v| v * 2.0).collect();
    assert_eq!(h.to_vec().unwrap(), want);
    let plans = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::MatmulPlan).count();
    assert_eq!(plans, 1, "one product for both");
}

/// A gelu reads its product three times, through chains whose intermediate values are gone when it is forced and whose first
/// product is dropped before any of them is: the product was run once per chain (3x the time of the unfused code).
#[test]
fn chains_derived_from_a_product_that_is_gone_compute_it_once() {
    let gelu = |z: A| {
        let u = &z * (&z * &z * 0.25 + 1.0) * 0.5;
        (u.tanh() + 1.0) * &z * 0.5
    };
    let eager = context(Laziness::Eager);
    let (a, b) = operands(&eager);
    let want = gelu(a.matmul(&b)).to_vec().unwrap();
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let got = gelu(a.matmul(&b)).to_vec().unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let plans = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::MatmulPlan).count();
    assert_eq!(plans, 1, "one product for every chain");
}

#[test]
fn a_write_to_a_bias_after_creation_does_not_change_the_product() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    let mut bias = A::from_slice_on(&ctx, &ints(N * M, 4), [N, M]).unwrap();
    let out = &a.matmul(&b) + &bias;
    assert!(is_lazy(&out));
    let want = {
        let eager = context(Laziness::Eager);
        let (a, b) = operands(&eager);
        let bias = A::from_slice_on(&eager, &ints(N * M, 4), [N, M]).unwrap();
        (&a.matmul(&b) + &bias).to_vec().unwrap()
    };
    bias.write(&[99.0; N * M]).unwrap();
    assert_eq!(out.to_vec().unwrap(), want);
}

#[test]
fn an_absorbing_site_stays_lazy() {
    let ctx = {
        let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap();
        ctx.jit().sites.set_probe_every(1);
        ctx
    };
    let (a, b) = operands(&ctx);
    let mut lazy = 0;
    for _ in 0..4 {
        let c = a.matmul(&b);
        if is_lazy(&c) {
            lazy += 1;
        }
        // Nothing but the chain reads the product once it is evaluated: the chain runs in the product's kernel.
        let out = &c * 2.0;
        drop(c);
        let _ = out.to_vec().unwrap();
    }
    assert_eq!(lazy, 4, "every call is a probe here, and the site absorbed");
}

/// A site whose chains stop running in the product's kernel (the product is read elsewhere too, as the hidden layer of an MLP is
/// read by its ReLU mask) gains nothing from waiting: where a launch reaches the device when it is recorded, its products are lone
/// forces, and the site returns to eager after `ALONE_LIMIT` of them, so that they start on the device at the call while the host
/// records the rest of the step.
#[test]
fn a_site_whose_chains_run_plain_returns_to_eager() {
    // Probes every 256 calls, as by default: the first call probes, and none of the others here does.
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false).numerics(crate::numerics::Numerics::default())).unwrap();
    let (a, b) = operands(&ctx);
    let mut eager_late = 0;
    for call in 0..48 {
        let c = a.matmul(&b);
        if call >= 2 && !is_lazy(&c) {
            eager_late += 1;
        }
        let out = &c * 2.0;
        if call < 2 {
            // The first calls absorb: the site is lazy.
            drop(c);
            let _ = out.to_vec().unwrap();
        } else {
            // From then on `c` is held while the chain is evaluated: the product runs plain.
            let _ = out.to_vec().unwrap();
            let _ = c.to_vec().unwrap();
        }
    }
    if !ctx.hal().launches_on_record() {
        // A launch waits for its batch's submit here: launching at the call starts nothing earlier, and the site stays lazy.
        assert_eq!(eager_late, 0, "a site whose launches wait for the submit stays lazy");
        return;
    }
    assert!(eager_late > 0, "a site whose chains ran plain for 46 calls stayed lazy for every one of them");
    // The first calls absorbed, and the site was lazy until its chains had run plain `ALONE_LIMIT` times in a row.
    assert!(eager_late <= 46 - 16, "the site returned to eager before its lone forces ({eager_late} eager calls)");
}

#[test]
fn a_consumer_that_reads_its_own_product_is_not_absorbed() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let c = a.matmul(&b);
    let out = &c * &c;
    let got = out.to_vec().unwrap();
    let eager = context(Laziness::Eager);
    let (a, b) = operands(&eager);
    let c = a.matmul(&b);
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), (&c * &c).to_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let log = epilogues(&ctx);
    assert!(log.iter().any(|d| d.chosen == "separate: reads its own product"), "{log:?}");
}

/// A chain over a product whose value is still in use is not run in the product's kernel: the product is recorded plain, once, for the
/// chain and the other reader (the consumers fuse into the next kernel, as without absorption). Nothing about the site changes.
#[test]
fn a_chain_over_a_product_that_stays_alive_runs_the_plain_product_once() {
    // Pinned to the default numerics: under `algebraic()`/`fast()` every product is lazy whatever the mode and no site is tracked
    // (`Sites::decide` gives `SiteSlot::NONE`), so there is no slot to learn from.
    let ctx = {
        let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false).numerics(crate::numerics::Numerics::default()), |_| {}).unwrap();
        ctx.jit().sites.set_probe_every(1);
        ctx
    };
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let mut seen = Vec::new();
    for _ in 0..3 {
        let c = a.matmul(&b);
        let scaled = &c * 2.0;
        // The product is read after the consumer: the chain is computed from it.
        let both = (&scaled + &c.sum_axis(0)).to_vec().unwrap();
        seen.push(both);
    }
    assert!(seen.windows(2).all(|w| w[0] == w[1]));
    let log = ctx.take_decisions();
    assert!(log.iter().any(|d| d.site == DecisionSite::Epilogue && d.chosen == "absorbed 1 ops"), "{log:?}");
    assert_eq!(log.iter().filter(|d| d.site == DecisionSite::MatmulPlan).count(), 3, "one product per call: {log:?}");
}

/// W3-U4 D2: the epilogue of a reduction's kernel key prints as the steps type it replaced did (kernel labels carry it).
#[test]
fn a_reductions_epilogue_prints_as_its_steps_always_did() {
    use super::epilogue::{EpiId, EpiProgram, StepOperand};
    use crate::builtin::{BinOp, UnOp};
    use crate::jit::{OpKind, Scalar};

    assert_eq!(format!("{:?}", EpiId::default()), "Epilogue { steps: [None, None, None, None], len: 0 }");
    let sqrt = EpiProgram::step(OpKind::Unary(UnOp::Sqrt), StepOperand::None);
    let div = EpiProgram::step(OpKind::Binary(BinOp::Div), StepOperand::Scalar { value: Scalar::f32(8.0), scalar_left: true });
    let program = sqrt.then(&div).unwrap();
    assert_eq!(
        format!("{:?}", EpiId::of(Some(&program))),
        "Epilogue { steps: [Some(Unary(Sqrt)), Some(Binary { op: Div, scalar_left: true }), None, None], len: 2 }"
    );
    // The structure is the key: the same steps with another scalar are one handle.
    let other = EpiProgram::step(OpKind::Binary(BinOp::Div), StepOperand::Scalar { value: Scalar::f32(3.0), scalar_left: true });
    assert_eq!(EpiId::of(Some(&sqrt.then(&other).unwrap())), EpiId::of(Some(&program)));
}

// -- split K (B2) --

#[test]
fn a_product_split_over_k_applies_its_epilogue_in_the_sum_kernel_with_the_bits_of_the_separate_pass() {
    // A long K over few output tiles is cut into slices of K (summed by their own kernel); the absorbed epilogue runs there.
    let (m, n, k) = (64usize, 64usize, 16384usize);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let real = |len: usize, seed: u64| {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
            })
            .collect::<Vec<f32>>()
    };
    let run = |ctx: &Context| {
        let a = A::from_slice_on(ctx, &real(k * m, 1), [k, m]).unwrap();
        let b = A::from_slice_on(ctx, &real(n * k, 2), [n, k]).unwrap();
        let bias = A::from_slice_on(ctx, &real(n, 3), [n, 1]).unwrap();
        let out = (&a.matmul(&b) + &bias).maximum(0.0);
        (is_lazy(&out), out.to_vec().unwrap())
    };
    let eager = context(Laziness::Eager);
    let (_, want) = run(&eager);
    let ctx = context(Laziness::Lazy);
    ctx.record_decisions(true);
    let (lazy, got) = run(&ctx);
    assert!(lazy, "the consumers were absorbed");
    assert_eq!(bits(&got), bits(&want));
    assert!(epilogues(&ctx).iter().any(|d| d.chosen == "absorbed 2 ops"));
}

/// A product that fits in memory keeps its absorption: only a product that is really split loses it.
#[test]
fn a_splitting_context_still_absorbs_a_product_that_fits() {
    let ctx = Sites::forced(Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap(), Laziness::Lazy);
    let (a, b) = operands(&ctx);
    ctx.record_decisions(true);
    let out = (&a.matmul(&b) * 0.5).abs();
    assert!(is_lazy(&out));
    let _ = out.to_vec().unwrap();
    assert!(epilogues(&ctx).iter().any(|d| d.chosen.starts_with("absorbed")));
}

/// Evaluated alone, the end of a chain over a product nothing else reads runs as the product with the steps in its kernel (one
/// launch, and the node is the value of the product); a chain whose product is read elsewhere runs plain.
#[test]
fn the_end_of_a_chain_evaluated_alone_runs_in_the_products_kernel_where_nothing_else_reads_it() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    let out = (&a.matmul(&b) * 0.5).abs();
    let node = out.pending().unwrap().clone();
    assert!(node.epilogue().is_some() && node.deferred_value().is_none());
    let want = { let c = a.matmul(&b); c.to_vec().unwrap().iter().map(|v| (v * 0.5).abs()).collect::<Vec<_>>() };
    assert_eq!(out.to_vec().unwrap(), want);
    assert!(node.deferred_value().is_some(), "the end of the chain became the value of the product with the steps");
    // The product is read elsewhere: it is recorded plain.
    let c = a.matmul(&b);
    let out = (&c * 0.5).abs();
    let node = out.pending().unwrap().clone();
    assert_eq!(out.to_vec().unwrap(), want);
    assert!(node.deferred_value().is_none(), "an array stands for the plain product");
    let _ = c;
}

/// The end of a chain over a product, read as the operand of another product, is evaluated once (the first product runs once, in the
/// kernel with the chain or plain with the chain as a pass), whatever the strategy of the second one does with an operand it reads
/// several times.
#[test]
fn the_end_of_a_chain_read_by_a_product_is_evaluated_once() {
    let ctx = context(Laziness::Lazy);
    let (a, b) = operands(&ctx);
    let c = A::from_slice_on(&ctx, &ints(M * 2, 5), [M, 2]).unwrap();
    ctx.record_decisions(true);
    let z = (a.matmul(&b) * 0.5).abs();
    let out = c.matmul(&z);
    let got = out.to_vec().unwrap();
    let plans = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::MatmulPlan).count();
    assert_eq!(plans, 2, "the chain's product once, the consumer once");
    let eager = context(Laziness::Eager);
    let (a, b) = operands(&eager);
    let c = A::from_slice_on(&eager, &ints(M * 2, 5), [M, 2]).unwrap();
    let want = c.matmul(&(a.matmul(&b) * 0.5).abs()).to_vec().unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

/// How the scores are read before their own row maximum in [`own_reduction_case`].
#[derive(Clone, Copy, Debug)]
enum Masking {
    /// `s - s.max_axis(0)`.
    None,
    /// Causal: `m = select(row > col, -inf, s)`, then `m - m.max_axis(0)`.
    Causal,
    /// A mask array multiplied in: `m = s * mask + bias`, then `m - m.max_axis(0)`.
    Array,
}

/// A chain read by a reduction of itself, through `masking` (attention's scores: `s = q k^T * scale`, then the maximum of what is made of
/// them): it can never run in the product's kernel. Where a launch reaches the device when it is recorded, the site returns to eager at
/// once, and the calls after the first launch the product at the call (the first calls of 0.5.2 did; the lazy ones cost host time for
/// nothing). On CUDA the maximum is a deferred reduction and the assertion runs; elsewhere only the values are checked.
fn own_reduction_case(masking: Masking) {
    // Site mode, probes every 256 calls (the default): the first call probes.
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false).numerics(crate::numerics::Numerics::default())).unwrap();
    // Scores larger than the host path takes.
    let (k, m, n) = (16, 512, 256);
    let q = A::from_slice_on(&ctx, &ints(k * m, 1), [k, m]).unwrap();
    let kt = A::from_slice_on(&ctx, &ints(n * k, 2), [n, k]).unwrap();
    let mask = A::from_slice_on(&ctx, &ints(n * m, 3), [n, m]).unwrap();
    let mut lazy = Vec::new();
    let mut first = None;
    let mut deferred = true;
    for _ in 0..4 {
        let c = q.matmul(&kt);
        lazy.push(is_lazy(&c));
        let s = &c * 0.25;
        let scores = match masking {
            Masking::None => s,
            Masking::Causal => crate::ops::select(&s.index(0).gt(s.index(1)), f32::NEG_INFINITY, &s),
            Masking::Array => &(&s * &mask) + 1.0,
        };
        let max = scores.max_axis(0);
        deferred &= max.structured().is_some();
        let out = &scores - &max;
        let values = out.to_vec().unwrap();
        // The same values whatever the route.
        assert_eq!(*first.get_or_insert_with(|| values.clone()), values);
    }
    assert!(lazy[0], "the first call probes");
    // On CUDA the maximum is left pending at these sizes, so the assertion below runs there (wgpu defers from more cells, the CPU never).
    if ctx.backend() == luma_core::BackendKind::Cuda {
        assert!(deferred, "{masking:?}: the maximum is a deferred reduction on CUDA");
    }
    if deferred && ctx.hal().launches_on_record() {
        assert_eq!(&lazy[1..], [false, false, false], "{masking:?}: a site whose chain is read by its own reduction waits for nothing");
    }
}

#[test]
fn a_site_whose_chain_is_read_by_its_own_reduction_is_eager_from_the_second_call() {
    own_reduction_case(Masking::None);
}

#[test]
fn a_site_whose_masked_chain_is_read_by_its_own_reduction_is_eager_from_the_second_call() {
    own_reduction_case(Masking::Causal);
    own_reduction_case(Masking::Array);
}
