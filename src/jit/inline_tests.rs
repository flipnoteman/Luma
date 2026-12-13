use super::*;
use super::acquire::BuiltKernels;

/// [`super::judge`] without a measured L2 bandwidth.
fn judge(key: &FusedKey, len: usize, cap: usize, (cost, launch_ns): (&CostModel, f64), tuning: &Tuning, staging_on: bool) -> (Judgement, Estimates) {
    super::judge(key, len, cap, cost, launch_ns, StageDevice::default(), tuning, staging_on, Searching::Whole)
}

const LAUNCH_NS: f64 = 2900.0;
const SLOW_LAUNCH_NS: f64 = 1e9;
use crate::builtin::{BinOp, CmpOp, UnOp};
use crate::jit::program::Tail;
use crate::jit::{ElemTy, Gen};

fn instr(kind: OpKind, args: [Ref; 3]) -> Instr {
    Instr { op: Op::new(kind, ElemTy::F32), args }
}

fn key(instrs: Vec<Instr>, subs: Vec<Vec<Instr>>) -> FusedKey {
    let outputs = vec![instrs.len() as u32 - 1];
    FusedKey {
        shape: crate::jit::program::shape_of(&instrs, &subs),
        instrs: std::sync::Arc::new(instrs),
        input_tys: vec![ElemTy::F32],
        scalar_tys: vec![ElemTy::F32, ElemTy::F32],
        outputs,
        subs: std::sync::Arc::new(subs),
        tail: Tail::Store,
        in_place: Vec::new(),
        runs: false,
        spans: Vec::new(),
        tile: None,
        staging: None,
        guard: None,
        params: None,
        coarsen: 1,
        vec: 1,
    }
}

/// The slice `start..start + out` of a 1-D array of `n` elements.
fn slice(n: u32, start: i32, out: u32) -> ShiftKind {
    let mut map = ViewMap::identity([n, 1, 1, 1]);
    map.out[0] = out;
    map.axes[0].start = start;
    ShiftKind::View { map, edge: Edge::None }
}

fn shift(kind: ShiftKind, sub: u32) -> Instr {
    instr(OpKind::Shift(kind), [Ref::Sub(sub), Ref::Unused, Ref::Unused])
}

/// `e = sqrt(x * s0 + s1)`: three instructions.
fn expression() -> Vec<Instr> {
    vec![
        instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(0), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Scalar(1), Ref::Unused]),
        instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(1), Ref::Unused, Ref::Unused]),
    ]
}

fn fits(verdict: Verdict) -> Inlined {
    match verdict {
        Verdict::Fits(inlined) => inlined,
        Verdict::TooBig { sub, instructions } => panic!("too big: sub {sub}, {instructions} instructions"),
    }
}

#[test]
fn lowered_programs_pass_validation_and_broken_ones_do_not() {
    let main = vec![shift(slice(9, 1, 8), 0), shift(slice(9, 0, 8), 0), instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused])];
    let k = key(main, vec![expression()]);
    assert_eq!(crate::jit::program::validate(&k, 1, 2), Ok(()));
    let mut inlined = fits(inline(&k, 1000, &CostModel::TEST, INPUT_READ));
    assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
    assert!(validate_inlined(&inlined, 0, false).unwrap_err().contains("input 0"));
    inlined.ctxs[1].parent = 1;
    assert!(validate_inlined(&inlined, 1, false).unwrap_err().contains("parent"));
}

#[test]
fn one_level_of_views_computes_the_expression_once_per_index() {
    // `e.slice(1..) - e.slice(..n - 1)` with n = 9.
    let main = vec![
        shift(slice(9, 1, 8), 0),
        shift(slice(9, 0, 8), 0),
        instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
    ];
    let inlined = fits(inline(&key(main, vec![expression()]), 1000, &CostModel::TEST, INPUT_READ));
    // Two indices of `e` (three instructions each) and the difference; the shifts are aliases.
    assert_eq!(inlined.instrs.len(), 7);
    assert_eq!(inlined.ctxs.len(), 3);
    assert_eq!(inlined.main, vec![2, 5, 6]);
    let last = &inlined.instrs[6];
    assert_eq!((last.at, last.args[0], last.args[1]), (0, Ref::Tmp(2), Ref::Tmp(5)));
}

#[test]
fn slices_of_slices_reach_the_same_index_as_one_context() {
    // f = e.slice(1..) - e.slice(..n - 1); g = f.slice(1..) * f.slice(..n - 2) + f.slice(1..).
    let f = vec![
        shift(slice(9, 1, 8), 0),
        shift(slice(9, 0, 8), 0),
        instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
    ];
    let g = vec![
        shift(slice(8, 1, 7), 1),
        shift(slice(8, 0, 7), 1),
        instr(OpKind::Binary(BinOp::Mul), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(2), Ref::Tmp(0), Ref::Unused]),
    ];
    let inlined = fits(inline(&key(g, vec![expression(), f]), 1000, &CostModel::TEST, INPUT_READ));
    // `e` at the starts 0, 1 and 2 (1 is reached twice): 3 x 3; `f` at two indices; `*` and `+`.
    assert_eq!(inlined.instrs.len(), 13);
    // Contexts: the two slices of `f`, and the three composed slices of `e`.
    assert_eq!(inlined.ctxs.len(), 1 + 2 + 3);
    let starts: Vec<i32> = inlined
        .ctxs
        .iter()
        .skip(1)
        .filter_map(|ctx| match ctx.kind {
            ShiftKind::View { map, .. } if map.src[0] == 9 => Some(map.axes[0].start),
            _ => None,
        })
        .collect();
    assert_eq!(starts, vec![2, 1, 0]);
}

#[test]
fn a_view_of_everything_is_the_element_itself() {
    let identity = ShiftKind::View { map: ViewMap::identity([9, 1, 1, 1]), edge: Edge::None };
    let main = vec![shift(identity, 0), instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Input(0), Ref::Unused])];
    let inlined = fits(inline(&key(main, vec![expression()]), 1000, &CostModel::TEST, INPUT_READ));
    assert_eq!(inlined.ctxs.len(), 1);
    assert!(inlined.instrs.iter().all(|flat| flat.at == 0));
}

#[test]
fn a_fill_view_keeps_its_select_and_never_merges_with_a_plain_one() {
    let mut map = ViewMap::identity([9, 1, 1, 1]);
    map.axes[0].start = -1;
    let main = vec![
        instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Fill }), [Ref::Sub(0), Ref::Scalar(0), Ref::Unused]),
        shift(ShiftKind::View { map, edge: Edge::Clamp }, 0),
    ];
    let inlined = fits(inline(&key(main, vec![expression()]), 1000, &CostModel::TEST, INPUT_READ));
    // The fill is one instruction on top of the expression at its context; clamp is an alias
    // of the expression at another context.
    assert_eq!(inlined.instrs.len(), 3 + 1 + 3);
    assert_eq!(inlined.ctxs.len(), 3);
}

#[test]
fn equal_instructions_of_different_sub_programs_are_one() {
    // Two sub-programs that both contain `e` (the same instructions): read at one index.
    let a = vec![expression()[0].clone(), expression()[1].clone(), instr(OpKind::Unary(UnOp::Abs), [Ref::Tmp(1), Ref::Unused, Ref::Unused])];
    let b = vec![expression()[0].clone(), expression()[1].clone(), instr(OpKind::Unary(UnOp::Neg), [Ref::Tmp(1), Ref::Unused, Ref::Unused])];
    let main = vec![
        shift(slice(9, 1, 8), 0),
        shift(slice(9, 1, 8), 1),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
    ];
    let inlined = fits(inline(&key(main, vec![a, b]), 1000, &CostModel::TEST, INPUT_READ));
    // Mul, Add shared; Abs, Neg; the sum.
    assert_eq!(inlined.instrs.len(), 5);
}

#[test]
fn too_big_names_the_sub_program_with_the_most_repeated_instructions() {
    // `short` is read at 2 indices, `long` at 4: evaluating `long` saves the most.
    let long = expression();
    let short = vec![expression()[0].clone()];
    let main = vec![
        shift(slice(9, 1, 8), 0),
        shift(slice(9, 0, 8), 0),
        shift(slice(9, 2, 7), 1),
        shift(slice(9, 0, 7), 1),
        shift(slice(9, 3, 6), 0),
        shift(slice(9, 4, 5), 0),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
    ];
    let verdict = inline(&key(main.clone(), vec![long, short]), 8, &CostModel::TEST, INPUT_READ);
    assert!(matches!(verdict, Verdict::TooBig { sub: 0, .. }), "{verdict:?}");
    // Within the cap it fits.
    let again = inline(&key(main, vec![expression(), vec![expression()[0].clone()]]), 100, &CostModel::TEST, INPUT_READ);
    assert!(matches!(again, Verdict::Fits(_)));
}

/// `e.slice(1..) - e.slice(..n - 1)` over a long array.
pub(in crate::jit) fn difference_key() -> FusedKey {
    let main = vec![
        shift(slice(1 << 20, 1, (1 << 20) - 1), 0),
        shift(slice(1 << 20, 0, (1 << 20) - 1), 0),
        instr(OpKind::Binary(BinOp::Sub), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
    ];
    key(main, vec![expression()])
}

/// [`difference_key`] of an expression of 20 operations.
fn long_difference_key() -> FusedKey {
    let mut long = expression();
    for k in 2..19 {
        long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(k), Ref::Unused, Ref::Unused]));
    }
    FusedKey { subs: std::sync::Arc::new(vec![long]), ..difference_key() }
}

#[test]
fn costly_launches_keep_the_recomputation_and_costly_arithmetic_stores_the_expression() {
    let key = long_difference_key();
    let len = 1 << 20;
    let tuning = Tuning::for_tests();
    let (cheap_launch, _) = judge(&key, len, 1000, (&CostModel::TEST, SLOW_LAUNCH_NS), &tuning, true);
    assert!(matches!(cheap_launch, Judgement::Run { .. }), "{cheap_launch:?}");
    let (cheap_memory, estimates) = judge(&key, len, 1000, (&CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }), LAUNCH_NS), &tuning, false);
    let Judgement::Materialise { subs, reason: SplitReason::Materialised { instances: 2 } } = &cheap_memory else { panic!("{cheap_memory:?} {estimates:?}") };
    assert_eq!(subs, &[0], "{cheap_memory:?}");
    assert!(estimates.best_sub.is_some_and(|(_, t)| t < estimates.inline_ns), "{estimates:?}");
    // A short expression costs less to recompute than its two reads through views.
    let (short, estimates) = judge(&difference_key(), len, 1000, (&CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }), LAUNCH_NS), &tuning, false);
    assert!(matches!(short, Judgement::Run { staging: None }), "{short:?} {estimates:?}");
}

#[test]
fn a_search_is_cut_where_the_calls_have_not_paid_for_it_and_finishes_with_what_the_cut_ones_found() {
    let key = long_difference_key();
    let len = 1 << 20;
    let tuning = Tuning::for_tests();
    let slow = CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; });
    let (whole, estimates) = judge(&key, len, 1000, (&slow, LAUNCH_NS), &tuning, false);
    assert!(matches!(whole, Judgement::Materialise { .. }), "{whole:?}");
    // A lowered instruction costs as much as a call can save: the calls pay for as many instructions as they are.
    let unit_ns = Search::gain_ns(estimates.inline_ns, LAUNCH_NS);
    let mut meter = Meter { calls: 1, unit_ns, memo: Memo::default(), cut: false, provisional: None, affordable_at: 0, plans: None };
    let mut cut = 0;
    let found = loop {
        let (judged, _) = super::judge(&key, len, 1000, &slow, LAUNCH_NS, StageDevice::default(), &tuning, false, Searching::Within(&mut meter));
        if !meter.cut {
            break judged;
        }
        assert!(matches!(judged, Judgement::Run { staging: None }), "a search that was cut judges the program as one kernel: {judged:?}");
        // The next try starts from the plans of this one: the program is not lowered whole again.
        assert!(meter.plans.is_some());
        cut += 1;
        assert!(meter.calls < 1 << 20, "the search is never done");
        meter.calls *= 2;
    };
    assert!(cut > 0, "one call does not pay for the search");
    assert_eq!(format!("{found:?}"), format!("{whole:?}"));
    // What the cut searches found is kept: the program is not lowered again.
    assert!(!meter.memo.is_empty());
    // A search that is done keeps nothing of the program.
    assert!(meter.plans.is_none());
    // A program that does not fit one kernel is cut where the search says, whatever it costs: by the group of one level at its first call,
    // and by the whole search once the calls have paid for it.
    let mut none = Meter { calls: 1, unit_ns: 1e18, memo: Memo::default(), cut: false, provisional: None, affordable_at: 0, plans: None };
    let (first, _) = super::judge(&key, len, 4, &slow, SLOW_LAUNCH_NS, StageDevice::default(), &tuning, false, Searching::Within(&mut none));
    assert!(none.cut && matches!(first, Judgement::Materialise { reason: SplitReason::Inlined { .. }, .. }), "{first:?}");
    // The second call has not paid for the whole search at that price: the cut of the first call stays.
    (none.calls, none.cut) = (2, false);
    let (second, _) = super::judge(&key, len, 4, &slow, SLOW_LAUNCH_NS, StageDevice::default(), &tuning, false, Searching::Within(&mut none));
    assert!(none.cut, "the whole search is not paid for yet");
    assert_eq!(format!("{second:?}"), format!("{first:?}"));
    // Where the calls have paid for it, the whole search replaces it.
    (none.calls, none.unit_ns, none.cut) = (1 << 40, 1e-9, false);
    let (third, _) = super::judge(&key, len, 4, &slow, SLOW_LAUNCH_NS, StageDevice::default(), &tuning, false, Searching::Within(&mut none));
    let (whole_cut, _) = judge(&key, len, 4, (&slow, SLOW_LAUNCH_NS), &tuning, false);
    assert!(!none.cut && matches!(third, Judgement::Materialise { reason: SplitReason::Inlined { .. }, .. }), "{third:?}");
    assert_eq!(format!("{third:?}"), format!("{whole_cut:?}"));
}

#[test]
fn a_program_over_the_cap_is_cut_whatever_the_model_says() {
    let slow = (&CostModel::TEST, SLOW_LAUNCH_NS);
    let (judgement, estimates) = judge(&difference_key(), 1 << 20, 4, slow, &Tuning::for_tests(), false);
    assert!(matches!(judgement, Judgement::Materialise { reason: SplitReason::Inlined { limit: 4, .. }, .. }), "{judgement:?}");
    assert!(estimates.inline_ns.is_infinite());
}

#[test]
fn a_program_over_the_cap_is_staged_when_staging_makes_it_fit() {
    let slow = (&CostModel::TEST, SLOW_LAUNCH_NS);
    let (judgement, estimates) = judge(&difference_key(), 1 << 20, 4, slow, &Tuning::for_tests(), true);
    assert!(matches!(judgement, Judgement::Run { staging: Some(_) }), "{judgement:?} {estimates:?}");
    assert!(estimates.staged_ns.is_some() && estimates.inline_ns.is_infinite(), "{estimates:?}");
    let (judgement, _) = judge(&difference_key(), 1 << 20, 2, slow, &Tuning::for_tests(), true);
    assert!(matches!(judgement, Judgement::Materialise { reason: SplitReason::Inlined { limit: 2, .. }, .. }), "{judgement:?}");
}

#[test]
fn the_neighbour_reads_a_staged_kernel_saves_count_where_the_l2_bandwidth_is_known() {
    // Memory-bound in the bandwidth term (arithmetic is free): the staged kernel and the direct one look alike.
    let fast = CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e6; });
    let tuning = Tuning::for_tests();
    let (without, estimates) = super::judge(&difference_key(), 1 << 20, 1000, &fast, LAUNCH_NS, StageDevice::default(), &tuning, true, Searching::Whole);
    assert!(matches!(without, Judgement::Run { staging: None }), "{without:?} {estimates:?}");
    // The direct kernel reads the input at both neighbours; the staged one once per cell.
    let (with, estimates) = super::judge(&difference_key(), 1 << 20, 1000, &fast, LAUNCH_NS, StageDevice { l2_gbs: Some(1.0), compute_units: None, ..StageDevice::default() }, &tuning, true, Searching::Whole);
    assert!(matches!(with, Judgement::Run { staging: Some(_) }), "{with:?} {estimates:?}");
    // A fast L2 makes the repeated loads negligible again.
    let (fast_l2, estimates) = super::judge(&difference_key(), 1 << 20, 1000, &fast, LAUNCH_NS, StageDevice { l2_gbs: Some(1e12), compute_units: None, ..StageDevice::default() }, &tuning, true, Searching::Whole);
    assert!(matches!(fast_l2, Judgement::Run { staging: None }), "{fast_l2:?} {estimates:?}");
}

/// `select(coordinate >= s0, e read through a clamped view of a 4-cell array, input)` over 64
/// cells, `e` being `expression()` followed by `extra` square roots (or the mask read from
/// the input, which makes it depend on data).
fn region_key(extra: u32, data_mask: bool) -> FusedKey {
    let mut long = expression();
    for k in 0..extra {
        long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(2 + k), Ref::Unused, Ref::Unused]));
    }
    let mut map = ViewMap::identity([4, 1, 1, 1]);
    map.out[0] = 64;
    let (first, mask) = if data_mask {
        (Instr { op: Op::new(OpKind::Binary(BinOp::Add), ElemTy::U32), args: [Ref::Input(1), Ref::Input(1), Ref::Unused] }, Ref::Tmp(0))
    } else {
        (Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] }, Ref::Tmp(0))
    };
    let main = vec![
        first,
        Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [mask, Ref::Scalar(0), Ref::Unused] },
        instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Clamp }), [Ref::Sub(0), Ref::Unused, Ref::Unused]),
        instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(2), Ref::Input(0)]),
    ];
    let mut key = key(main, vec![long]);
    key.input_tys = vec![ElemTy::F32, ElemTy::U32];
    key
}

#[test]
fn a_select_on_coordinates_computes_the_operand_only_where_it_is_taken() {
    let cost = CostModel::TEST;
    let inlined = fits(inline(&region_key(20, false), 1000, &cost, INPUT_READ));
    // The expression (3 + 20 instructions, no other reader) is computed where the mask holds.
    let select = inlined.instrs.len() - 1;
    assert_eq!(select, 25);
    assert!(inlined.branch[select], "{:?}", inlined.region);
    assert!(inlined.region[2..25].iter().all(|&region| region == Region::Taken(select as u32)), "{:?}", inlined.region);
    assert!([0, 1, select].iter().all(|&n| inlined.region[n] == Region::Top), "{:?}", inlined.region);
    // 4 of the 64 cells take it: the operations are the program's four plus 1/16 of the expression's.
    let all: f64 = inlined.instrs.iter().map(|flat| op_weight(&flat.op, &cost)).sum();
    let expression: f64 = inlined.instrs.iter().zip(&inlined.region).filter(|&(_, &region)| region != Region::Top).map(|(flat, _)| op_weight(&flat.op, &cost)).sum();
    assert!((inlined.ops - (all - expression + expression / 16.0)).abs() < 1e-9, "{} of {all}, expression {expression}", inlined.ops);
    assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
}

#[test]
fn a_cheap_branch_or_a_mask_that_reads_data_stays_a_select() {
    let cost = CostModel::TEST;
    let cheap = fits(inline(&region_key(0, false), 1000, &cost, INPUT_READ));
    assert!(cheap.branch.iter().all(|&branch| !branch), "{:?}", cheap.region);
    assert!(cheap.region.iter().all(|&region| region == Region::Top));
    let data = fits(inline(&region_key(20, true), 1000, &cost, INPUT_READ));
    assert!(data.branch.iter().all(|&branch| !branch));
}

/// The fields of a record assigned over half of a 64-cell array: per field a select by one
/// mask between that field's operation on `e` (the expression and `extra` square roots, read
/// through a clamped view of a 32-cell array: a region assigned) and the field's old value.
/// `read_first`: another instruction reads the first field's result before the others are
/// selected.
fn record_key(fields: usize, extra: u32, read_first: bool) -> FusedKey {
    let mut long = expression();
    for k in 0..extra {
        long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(2 + k), Ref::Unused, Ref::Unused]));
    }
    let mut map = ViewMap::identity([32, 1, 1, 1]);
    map.out[0] = 64;
    let mut main = vec![
        Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] },
        Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused] },
        instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Clamp }), [Ref::Sub(0), Ref::Unused, Ref::Unused]),
    ];
    let mut outputs = Vec::new();
    for (k, op) in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Max].into_iter().cycle().take(fields).enumerate() {
        main.push(instr(OpKind::Binary(op), [Ref::Tmp(2), Ref::Scalar(1), Ref::Unused]));
        let arm = main.len() as u32 - 1;
        main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(arm), Ref::Input(0)]));
        let select = main.len() as u32 - 1;
        outputs.push(select);
        if read_first && k == 0 {
            main.push(instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(select), Ref::Scalar(1), Ref::Unused]));
            outputs.push(main.len() as u32 - 1);
        }
    }
    let mut key = key(main, vec![long]);
    key.outputs = outputs;
    key
}

fn selects(inlined: &Inlined) -> Vec<usize> {
    (0..inlined.instrs.len()).filter(|&n| matches!(inlined.instrs[n].op.kind, OpKind::Select)).collect()
}

#[test]
fn the_fields_of_a_record_assigned_over_a_region_share_one_branch_and_the_work_of_their_arms() {
    let cost = CostModel::TEST;
    for fields in [2usize, 5] {
        let inlined = fits(inline(&record_key(fields, 20, false), 1000, &cost, INPUT_READ));
        let selects = selects(&inlined);
        assert_eq!(selects.len(), fields);
        let anchor = selects[fields - 1] as u32;
        for &s in &selects {
            assert!(inlined.branch[s], "{fields} fields: select {s}: {:?}", inlined.region);
            assert_eq!(inlined.group[s], anchor, "{fields} fields: select {s}");
            assert_eq!(inlined.region[s], Region::Top);
        }
        // The shared expression (23 instructions) and every field's operation are computed
        // only where the mask holds, once: they are all in the region of the one group.
        let inside = |n: usize| !selects.contains(&n) && n >= 2;
        let count = (0..inlined.instrs.len()).filter(|&n| inside(n)).count();
        assert_eq!(count, 23 + fields);
        assert!((0..inlined.instrs.len()).filter(|&n| inside(n)).all(|n| inlined.region[n] == Region::Taken(anchor)), "{fields} fields: {:?}", inlined.region);
        // Half the cells take it: the operations are the others' plus half of those inside.
        let weight = |n: usize| op_weight(&inlined.instrs[n].op, &cost);
        let all: f64 = (0..inlined.instrs.len()).map(weight).sum();
        let taken: f64 = (0..inlined.instrs.len()).filter(|&n| inside(n)).map(weight).sum();
        assert!((inlined.ops - (all - taken / 2.0)).abs() < 1e-9, "{} of {all}, inside {taken}", inlined.ops);
        assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
    }
}

#[test]
fn a_select_whose_result_is_read_before_the_last_of_its_mask_is_not_grouped() {
    let inlined = fits(inline(&record_key(3, 20, true), 1000, &CostModel::TEST, INPUT_READ));
    let selects = selects(&inlined);
    assert_eq!(selects.len(), 3);
    // The first one's result is read before the others are selected: the `if` of the others
    // assigns theirs afterwards, so it is not one of them.
    assert_eq!(inlined.group[selects[0]], selects[0] as u32, "{:?}", inlined.group);
    assert_ne!(inlined.group[selects[0]], inlined.group[selects[2]], "{:?}", inlined.group);
    assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
}

/// Two region assigns over a record one after the other, as a boundary condition does: field
/// `k` is `select(m2, arm2_k, select(m1, arm1_k, old_k))`, the arms read two expressions each
/// of the fields share. The program is written field by field, as the lowering meets it: field
/// 0's two selects, then field 1's, ...
fn chained_record_key(fields: usize) -> FusedKey {
    let chain = |extra: u32, scale: bool| {
        let mut long = expression();
        if scale {
            long[0] = instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(1), Ref::Unused]);
        }
        for k in 0..extra {
            long.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(2 + k), Ref::Unused, Ref::Unused]));
        }
        long
    };
    let view = |src: u32| {
        let mut map = ViewMap::identity([src, 1, 1, 1]);
        map.out[0] = 64;
        ShiftKind::View { map, edge: Edge::Clamp }
    };
    let mut main = vec![
        Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] },
        Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused] },
        Instr { op: Op::new(OpKind::Compare(CmpOp::Lt), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(1), Ref::Unused] },
        instr(OpKind::Shift(view(32)), [Ref::Sub(0), Ref::Unused, Ref::Unused]),
        instr(OpKind::Shift(view(16)), [Ref::Sub(1), Ref::Unused, Ref::Unused]),
    ];
    let mut outputs = Vec::new();
    for (k, op) in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Max].into_iter().cycle().take(fields).enumerate() {
        // Scalar 1 for the first fields, a scalar of its own beyond the cycle of operations.
        let scalar = Ref::Scalar(if k < 5 { 1 } else { 2 + k as u32 });
        main.push(instr(OpKind::Binary(op), [Ref::Tmp(3), scalar, Ref::Unused]));
        main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(main.len() as u32 - 1), Ref::Input(0)]));
        let inner = main.len() as u32 - 1;
        main.push(instr(OpKind::Binary(op), [Ref::Tmp(4), scalar, Ref::Unused]));
        main.push(instr(OpKind::Select, [Ref::Tmp(2), Ref::Tmp(main.len() as u32 - 1), Ref::Tmp(inner)]));
        outputs.push(main.len() as u32 - 1);
    }
    let mut key = key(main, vec![chain(20, false), chain(20, true)]);
    key.outputs = outputs;
    key
}

#[test]
fn the_fields_of_a_record_assigned_over_two_regions_in_a_row_are_two_groups_one_in_the_other() {
    for fields in [2usize, 5] {
        let inlined = fits(inline(&chained_record_key(fields), 1000, &CostModel::TEST, INPUT_READ));
        let selects = selects(&inlined);
        assert_eq!(selects.len(), 2 * fields);
        // The outer select of every field (the last of its mask): the stored values.
        let (inner, outer): (Vec<usize>, Vec<usize>) = (0..fields).map(|k| (selects[2 * k], selects[2 * k + 1])).unzip();
        let (inner_anchor, outer_anchor) = (inner[fields - 1] as u32, outer[fields - 1] as u32);
        for k in 0..fields {
            assert!(inlined.branch[inner[k]] && inlined.branch[outer[k]], "{fields} fields, field {k}: {:?}", inlined.region);
            assert_eq!((inlined.group[inner[k]], inlined.group[outer[k]]), (inner_anchor, outer_anchor), "{fields} fields, field {k}: {:?}", inlined.group);
            assert_eq!(inlined.region[outer[k]], Region::Top);
            assert_eq!(inlined.region[inner[k]], Region::Skipped(outer_anchor), "{fields} fields, field {k}");
        }
        // The first expression and the arms using it are computed where the inner mask holds and
        // the outer does not, the second expression where the outer mask holds.
        let first = inlined.instrs.iter().position(|flat| matches!(flat.op.kind, OpKind::Unary(UnOp::Sqrt))).expect("a sqrt");
        assert_eq!(inlined.region[first], Region::Taken(inner_anchor), "{:?}", inlined.region);
        let last = inlined.instrs.iter().rposition(|flat| matches!(flat.op.kind, OpKind::Unary(UnOp::Sqrt))).expect("a sqrt");
        assert_eq!(inlined.region[last], Region::Taken(outer_anchor), "{:?}", inlined.region);
        assert_eq!(validate_inlined(&inlined, 1, false), Ok(()));
    }
}

/// `branches` runs its region loop again after every group it splits or drops: a record of
/// hundreds of fields assigned over two regions (3000 selects) must stay far from quadratic.
#[test]
fn the_branches_of_a_program_with_thousands_of_selects_are_found_in_a_moment() {
    let key = chained_record_key(1500);
    let started = std::time::Instant::now();
    let inlined = fits(inline(&key, 1_000_000, &CostModel::TEST, INPUT_READ));
    let took = started.elapsed();
    assert_eq!(selects(&inlined).len(), 3000);
    let grouped = (0..inlined.instrs.len()).filter(|&n| inlined.branch[n] && inlined.group[n] != n as u32).count();
    assert!(grouped >= 2900, "{grouped} of 3000 selects are in a group of others");
    assert!(took < std::time::Duration::from_secs(5), "{took:?} for {} instructions", inlined.instrs.len());
}

/// `select(mask, value, old)` over 64 cells where the value is a thin region of 4 cells (an
/// evaluated array read through a clamped view) or a scalar, and `old` is a long chain of
/// square roots of the input: nearly every cell takes the old value.
/// `with_sibling`: a second select by the same mask takes the thin view, and the first (the one
/// of the group that is last) a scalar.
fn thin_region_key(with_sibling: bool) -> FusedKey {
    let mut map = ViewMap::identity([4, 1, 1, 1]);
    map.out[0] = 64;
    let mut main = vec![
        Instr { op: Op::new(OpKind::Generate(Gen::RangePow2), ElemTy::U32), args: [Ref::Scalar(0), Ref::Scalar(0), Ref::Unused] },
        Instr { op: Op::new(OpKind::Compare(CmpOp::Ge), ElemTy::U32), args: [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused] },
        instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::Clamp }), [Ref::Input(1), Ref::Unused, Ref::Unused]),
        instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(0), Ref::Unused]),
    ];
    for _ in 0..20 {
        main.push(instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(main.len() as u32 - 1), Ref::Unused, Ref::Unused]));
    }
    let old = main.len() as u32 - 1;
    let mut outputs = Vec::new();
    if with_sibling {
        main.push(instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(old), Ref::Scalar(1), Ref::Unused]));
        let plus = main.len() as u32 - 1;
        main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(2), Ref::Tmp(plus)]));
        outputs.push(main.len() as u32 - 1);
        main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Scalar(1), Ref::Tmp(old)]));
    } else {
        main.push(instr(OpKind::Select, [Ref::Tmp(1), Ref::Tmp(2), Ref::Tmp(old)]));
    }
    outputs.push(main.len() as u32 - 1);
    let mut key = key(main, Vec::new());
    key.input_tys = vec![ElemTy::F32, ElemTy::F32];
    key.outputs = outputs;
    key
}

/// The operations of `inlined` if 4 of 64 cells take every `Taken` region: those of the
/// others' at the share of the cells that compute them.
fn thin_ops(inlined: &Inlined, cost: &CostModel) -> f64 {
    let chance = |region| match region {
        Region::Top => 1.0,
        Region::Taken(_) => 1.0 / 16.0,
        Region::Skipped(_) => 15.0 / 16.0,
    };
    (0..inlined.instrs.len()).map(|n| op_weight(&inlined.instrs[n].op, cost) * chance(inlined.region[n])).sum()
}

#[test]
fn a_thin_region_read_from_an_evaluated_array_counts_the_old_expression_at_nearly_every_cell() {
    // 60 of the 64 cells take the old value: its 81 operations count at 15/16, the thin
    // view's read at 1/16 (an evaluated array's view used to show no share, so that both
    // counted at a half).
    let cost = CostModel::TEST;
    let inlined = fits(inline(&thin_region_key(false), 1000, &cost, INPUT_READ));
    assert!(inlined.branch[inlined.instrs.len() - 1], "{:?}", inlined.region);
    assert!((inlined.ops - thin_ops(&inlined, &cost)).abs() < 1e-9, "{} against {}", inlined.ops, thin_ops(&inlined, &cost));
}

#[test]
fn a_scalar_assigned_over_a_region_takes_the_share_another_field_of_the_mask_shows() {
    // The scalar's select is the last of its mask and shows nothing; the other field's thin view does.
    let cost = CostModel::TEST;
    let inlined = fits(inline(&thin_region_key(true), 1000, &cost, INPUT_READ));
    let selects = selects(&inlined);
    assert_eq!(selects.len(), 2);
    assert!(selects.iter().all(|&s| inlined.branch[s] && inlined.group[s] == selects[1] as u32), "{:?}", inlined.region);
    assert!((inlined.ops - thin_ops(&inlined, &cost)).abs() < 1e-9, "{} against {}", inlined.ops, thin_ops(&inlined, &cost));
}

#[test]
fn staged_sub_programs_over_one_region_share_their_instructions() {
    use crate::jit::staging::StagedSub;
    // Two sub-programs over the same region that share their first two instructions (like the
    // fields of a flux), the main program reads each at two offsets.
    let first = expression();
    let second = vec![first[0].clone(), first[1].clone(), instr(OpKind::Unary(UnOp::Abs), [Ref::Tmp(1), Ref::Unused, Ref::Unused])];
    let main = vec![
        shift(slice(9, 1, 8), 0),
        shift(slice(9, 0, 8), 0),
        shift(slice(9, 1, 8), 1),
        shift(slice(9, 0, 8), 1),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(2), Ref::Tmp(3), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Mul), [Ref::Tmp(4), Ref::Tmp(5), Ref::Unused]),
    ];
    let key = key(main, vec![first, second]);
    let region = |sub| StagedSub {
        sub,
        dims: [9, 1],
        lo: [0, 0],
        hi: [16, 0],
    };
    let staging = Staging {
        dims: [8, 1],
        slots: None,
        tile: [16, 1],
        subs: vec![region(0), region(1)],
        levels: vec![0, 2],
    };
    let programs = lower_staged(&key, &staging, 1000, &CostModel::TEST, INPUT_READ).expect("lowers");
    assert_eq!(programs.groups.len(), 1);
    let group = &programs.groups[0];
    assert_eq!(group.members, vec![0, 1]);
    // Mul, Add, Sqrt, Abs: the first two are one instruction.
    assert_eq!(group.body.instrs.len(), 4);
    assert_eq!(group.values, vec![2, 3]);
    assert_eq!(validate_inlined(&group.body, 1, true), Ok(()));
}

/// `s0 = e(x)`, `s1 = sqrt(s0[..8])`, an unused `s2`, and a main program reading `s1` at two offsets.
fn chain_key() -> FusedKey {
    let reads_s0 = vec![shift(slice(9, 0, 8), 0), instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(0), Ref::Unused, Ref::Unused])];
    let main = vec![
        shift(slice(8, 1, 7), 1),
        shift(slice(8, 0, 7), 1),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
    ];
    key(main, vec![expression(), reads_s0, expression()])
}

#[test]
fn what_is_left_of_a_program_reads_the_evaluated_sub_program_from_a_buffer() {
    let key = chain_key();
    // `s1` evaluated: its reads are reads of a new input, and nothing else is reached.
    let (rest, originals) = rest_key(&key, &[1]).expect("s1 has a value");
    assert!(rest.subs.is_empty() && originals.is_empty(), "{rest:?}");
    assert_eq!(rest.input_tys.len(), 2);
    assert!(rest.instrs.iter().take(2).all(|instr| instr.args[0] == Ref::Input(1)), "{rest:?}");
    // `s0` evaluated: `s1` is left, reading it; the unused `s2` is gone and `s1` is renumbered.
    let (rest, originals) = rest_key(&key, &[0]).expect("s0 has a value");
    assert_eq!(originals, vec![1]);
    assert_eq!(rest.subs.len(), 1);
    assert_eq!(rest.subs[0][0].args[0], Ref::Input(1));
    assert_eq!(rest.instrs[0].args[0], Ref::Sub(0));
}

#[test]
fn sub_programs_evaluated_together_are_one_program_storing_each() {
    let key = chain_key();
    let together = group_key(&key, &[0, 1]).expect("both have values");
    // `s0`'s three instructions, then `s1`'s two (after them), each stored; `s1` reads `s0`.
    assert_eq!(together.instrs.len(), 5);
    assert_eq!(together.outputs, vec![2, 4]);
    assert_eq!(together.subs.len(), 1);
    assert!(matches!(together.instrs[3].args[0], Ref::Sub(0)));
    let alone = group_key(&key, &[1]).expect("s1 has a value");
    assert_eq!((alone.instrs.len(), alone.subs.len(), alone.outputs.clone()), (2, 1, vec![1]));
}

#[test]
fn siblings_that_leave_too_much_alone_are_evaluated_together() {
    // Two expressions read at two offsets each; over a cap of 10 instructions, evaluating one
    // leaves 11, both leave 7.
    let first = expression();
    let second = vec![
        instr(OpKind::Binary(BinOp::Mul), [Ref::Input(0), Ref::Scalar(1), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Scalar(0), Ref::Unused]),
        instr(OpKind::Unary(UnOp::Sqrt), [Ref::Tmp(1), Ref::Unused, Ref::Unused]),
    ];
    let main = vec![
        shift(slice(9, 1, 8), 0),
        shift(slice(9, 0, 8), 0),
        shift(slice(9, 1, 8), 1),
        shift(slice(9, 0, 8), 1),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(0), Ref::Tmp(1), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Add), [Ref::Tmp(2), Ref::Tmp(3), Ref::Unused]),
        instr(OpKind::Binary(BinOp::Mul), [Ref::Tmp(4), Ref::Tmp(5), Ref::Unused]),
    ];
    let key = key(main, vec![first, second]);
    let (judgement, estimates) = judge(&key, 1 << 20, 10, (&CostModel::TEST, LAUNCH_NS), &Tuning::for_tests(), false);
    let Judgement::Materialise { subs, reason: SplitReason::Inlined { limit: 10, .. } } = &judgement else { panic!("{judgement:?} {estimates:?}") };
    assert_eq!(subs, &[0, 1], "{estimates:?}");
    // With room for the whole program nothing is cut.
    let (judgement, estimates) = judge(&key, 1 << 20, 100, (&CostModel::TEST, LAUNCH_NS), &Tuning::for_tests(), false);
    assert!(matches!(judgement, Judgement::Run { staging: None }), "{judgement:?} {estimates:?}");
}

/// The parameters of a device that compiles `per_kernel` ns a kernel and `per_instruction` ns an instruction on the calling thread.
fn compiling(per_kernel: f64, per_instruction: f64) -> DeviceParams {
    DeviceParams::TEST.with(|p| {
        p.compile_ns = Some(per_kernel);
        p.compile_instr_ns = Some(per_instruction);
    })
}

#[test]
fn a_first_call_that_must_compile_the_one_kernel_may_spend_what_its_pieces_save_of_it_on_the_search() {
    let key = long_difference_key();
    let len = 1 << 20;
    let tuning = Tuning::for_tests();
    let slow = CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; });
    let (whole, estimates) = judge(&key, len, 1000, (&slow, LAUNCH_NS), &tuning, false);
    assert!(matches!(whole, Judgement::Materialise { .. }), "{whole:?}");
    // A lowered instruction costs as much as a call can save: one call pays for one instruction, and the search costs more.
    let unit_ns = Search::gain_ns(estimates.inline_ns, LAUNCH_NS);
    let judged = |params: Option<DeviceParams>, built: &BuiltKernels<'_>| {
        let mut meter = Meter { calls: 1, unit_ns, memo: Memo::default(), cut: false, provisional: None, affordable_at: 0, plans: None };
        let device = StageDevice { params, built: Some(built), ..StageDevice::default() };
        let (judged, _) = super::judge(&key, len, 1000, &slow, LAUNCH_NS, device, &tuning, false, Searching::Within(&mut meter));
        (judged, meter.cut)
    };
    let none: &BuiltKernels<'_> = &|_, _| false;
    let (run, cut) = judged(None, none);
    assert!(matches!(run, Judgement::Run { staging: None }) && cut, "one call does not pay for the search: {run:?}");
    // The program written out has twice the instructions of its pieces' once: at a compile of each instruction that costs a hundred runs, the
    // first call pays for the search of what the pieces save.
    let params = compiling(0.0, 100.0 * estimates.inline_ns);
    let (found, cut) = judged(Some(params), none);
    assert_eq!(format!("{found:?}"), format!("{whole:?}"));
    assert!(cut, "the search made one level deep: it is made whole when the calls have doubled");
    // Not where this process compiled that kernel, or where nothing prices compiling.
    let built: &BuiltKernels<'_> = &|shape, staging| shape == key.shape && staging.is_none();
    let (run, cut) = judged(Some(params), built);
    assert!(matches!(run, Judgement::Run { staging: None }) && cut, "{run:?}");
    let (run, cut) = judged(Some(DeviceParams::TEST), none);
    assert!(matches!(run, Judgement::Run { staging: None }) && cut, "{run:?}");
}

#[test]
fn a_program_evaluated_in_pieces_by_the_first_call_is_not_run_as_one_kernel_by_the_calls_before_the_whole_search_is_made() {
    let key = long_difference_key();
    let len = 1 << 20;
    let tuning = Tuning::for_tests();
    let slow = CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; });
    let (whole, estimates) = judge(&key, len, 1000, (&slow, LAUNCH_NS), &tuning, false);
    let unit_ns = Search::gain_ns(estimates.inline_ns, LAUNCH_NS);
    let mut meter = Meter { calls: 1, unit_ns, memo: Memo::default(), cut: false, provisional: None, affordable_at: 0, plans: None };
    let none: &BuiltKernels<'_> = &|_, _| false;
    let first = StageDevice { params: Some(compiling(0.0, 100.0 * estimates.inline_ns)), built: Some(none), ..StageDevice::default() };
    let (found, _) = super::judge(&key, len, 1000, &slow, LAUNCH_NS, first, &tuning, false, Searching::Within(&mut meter));
    assert_eq!(format!("{found:?}"), format!("{whole:?}"));
    assert!(meter.cut && meter.provisional.is_some());
    // The calls that follow pay for two instructions of the search only (nothing is saved of a compile): the whole search is cut again.
    meter.calls = 2;
    meter.cut = false;
    let built: &BuiltKernels<'_> = &|_, _| true;
    let later = StageDevice { built: Some(built), ..first };
    let (kept, _) = super::judge(&key, len, 1000, &slow, LAUNCH_NS, later, &tuning, false, Searching::Within(&mut meter));
    assert!(meter.cut, "the whole search is not paid for yet");
    assert_eq!(format!("{kept:?}"), format!("{whole:?}"), "the pieces of the first call stay");
    // Made whole, the search replaces it.
    meter.calls = 1 << 20;
    meter.cut = false;
    let (done, _) = super::judge(&key, len, 1000, &slow, LAUNCH_NS, later, &tuning, false, Searching::Within(&mut meter));
    assert!(!meter.cut && meter.provisional.is_none());
    assert_eq!(format!("{done:?}"), format!("{whole:?}"));
}

#[test]
fn a_search_is_tried_again_when_the_calls_double_and_can_pay_for_one_lowering() {
    let meter = |affordable_at| Meter { calls: 1, unit_ns: 1.0, memo: Memo::default(), cut: true, provisional: None, affordable_at, plans: None };
    assert_eq!(meter(0).next_try(1), 2);
    assert_eq!(meter(0).next_try(2), 4);
    assert_eq!(meter(100).next_try(1), 128);
    assert_eq!(meter(128).next_try(4), 128);
    assert_eq!(meter(u64::MAX).next_try(2), u64::MAX);
}
