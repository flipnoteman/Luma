//! The look-back scan (see [`Pass::ChunkLookback`]) on the CPU backend, whose atomics order
//! memory across workgroups (the flag is on by default only for CUDA), against the host and
//! against the two-pass scan.

use std::cell::Cell;
use std::fmt::Debug;

use luma_core::{BackendKind, DeviceKind};

use super::*;
use crate::array::Array;
use crate::context::{Context, ContextOptions};
use crate::gpu_type::Numeric;

thread_local! {
    /// The window of [`lookback_window`] on this thread, if a test narrows it.
    pub(super) static WINDOW: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Narrows the look-back window of this thread until dropped.
struct Window;

impl Window {
    fn of(window: u32) -> Window {
        WINDOW.set(Some(window));
        Window
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        WINDOW.set(None);
    }
}

/// A CPU context whose scans of long contiguous lines look back or take two passes.
fn cpu(lookback: bool) -> Context {
    let options = ContextOptions { backend: BackendKind::Cpu, device: DeviceKind::Cpu, ..ContextOptions::from_env() }.calibrate(false);
    Context::with_tuning(options, |tuning| tuning.lookback_scan = lookback).unwrap()
}

/// Cells of a chunk of the look-back kernel (the two-pass kernels take 1024).
const CHUNK: usize = LOOKBACK_CHUNK as usize;

/// The edges of a chunk of either kind (lines of up to a chunk are scanned by the two-pass
/// kernels), one short of one, one, one more, several, a line of many.
const LENGTHS: [usize; 18] =
    [1, 2, 255, 256, 257, 1023, 1024, 1025, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK - 1, 2 * CHUNK, 2 * CHUNK + 1, 3 * CHUNK, 3 * CHUNK + 1, 1 << 20, (1 << 20) + 7];

fn words(n: usize, seed: u64) -> Vec<u32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        })
        .collect()
}

fn floats(n: usize, seed: u64) -> Vec<f32> {
    words(n, seed).into_iter().map(|w| (w >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0).collect()
}

/// The inclusive scan of every line of `n` cells.
fn host_scan<T: Copy>(data: &[T], n: usize, combine: impl Fn(T, T) -> T) -> Vec<T> {
    let mut out = data.to_vec();
    for line in out.chunks_mut(n) {
        for i in 1..line.len() {
            line[i] = combine(line[i - 1], line[i]);
        }
    }
    out
}

fn first_difference<T: PartialEq>(got: &[T], want: &[T]) -> Option<usize> {
    assert_eq!(got.len(), want.len(), "length");
    got.iter().zip(want).position(|(g, w)| g != w)
}

/// Scans `data` as lines of `n` cells along axis 0 on both contexts, twice in a row (the
/// status words must be zero again for the next launch), and checks the results are `want`.
fn exact<T: Numeric + Copy + PartialEq + Debug>(
    contexts: (&Context, &Context),
    data: &[T],
    n: usize,
    op: &ScanOp<'_, T>,
    host: impl Fn(T, T) -> T,
    what: &str,
) {
    let want = host_scan(data, n, host);
    let shape = [n, data.len() / n];
    for (name, ctx) in [("look-back", contexts.0), ("two-pass", contexts.1)] {
        let x = Array::from_slice_on(ctx, data, shape).unwrap();
        for round in 0..2 {
            let got = x.scan(0, op).to_vec().unwrap();
            if let Some(at) = first_difference(&got, &want) {
                panic!("{what}, {name}, n = {n}, lines = {}, round {round}: element {at} is {:?}, want {:?}", shape[1], got[at], want[at]);
            }
        }
    }
}

/// Associative but not commutative: the left operand wins (`y - y` is zero; it makes the
/// operator an expression of both of its arguments).
#[allow(clippy::eq_op)]
fn first(x: &Array<u32>, y: &Array<u32>) -> Array<u32> {
    x + &(y - y)
}

/// Associative but not commutative: the right operand wins.
#[allow(clippy::eq_op)]
fn last(x: &Array<u32>, y: &Array<u32>) -> Array<u32> {
    y + &(x - x)
}

/// Every operator on `u32` and `i32` data, along lines of every length.
fn every_operator(window: Option<u32>, lengths: &[usize], lines: usize) {
    let _window = window.map(Window::of);
    let (look, two) = (cpu(true), cpu(false));
    for (k, &n) in lengths.iter().enumerate() {
        let len = n * lines;
        let seed = k as u64 + 1;
        let unsigned = words(len, seed);
        let signed: Vec<i32> = unsigned.iter().map(|&w| w as i32).collect();
        let contexts = (&look, &two);
        exact(contexts, &unsigned, n, &|x, y| x + y, u32::wrapping_add, "u32 sum");
        exact(contexts, &unsigned, n, &|x, y| x.minimum(y), u32::min, "u32 min");
        exact(contexts, &unsigned, n, &|x, y| x.maximum(y), u32::max, "u32 max");
        exact(contexts, &signed, n, &|x, y| x + y, i32::wrapping_add, "i32 sum");
        exact(contexts, &signed, n, &|x, y| x.minimum(y), i32::min, "i32 min");
        exact(contexts, &signed, n, &|x, y| x.maximum(y), i32::max, "i32 max");
        // Associative but not commutative: the first cell of the line wins, so a prefix that
        // folds the chunks out of order is wrong.
        exact(contexts, &unsigned, n, &first, |x, _| x, "u32 first");
        // The last wins.
        exact(contexts, &unsigned, n, &last, |_, y| y, "u32 last");
    }
}

#[test]
fn integer_scans_of_a_line_look_back() {
    every_operator(None, &LENGTHS, 1);
}

/// Windows that are not the workgroup: the walk over several of them, with the carry.
#[test]
fn narrow_windows_walk_back_over_several() {
    let lengths = [CHUNK + 1, 3 * CHUNK + 1, 37 * CHUNK + 5, 1 << 20];
    for window in [1, 3, 32] {
        every_operator(Some(window), &lengths, 1);
    }
}

/// Several lines along axis 0: the tickets run over lines and no chunk looks into the line before it.
#[test]
fn integer_scans_of_several_lines_look_back() {
    every_operator(None, &[CHUNK + 1, 3 * CHUNK, 5000, 9 * CHUNK + 1], 5);
    every_operator(Some(2), &[CHUNK + 1, 3 * CHUNK, 5000], 7);
}

/// Float sums keep the fixed grouping of the two passes whatever the flag says (a look-back
/// would group them by the timing of the chunks): bit for bit the same as without it, and
/// the same on every run.
#[test]
fn float_sums_are_bit_identical_with_and_without_the_look_back() {
    let (look, two) = (cpu(true), cpu(false));
    for (k, &n) in LENGTHS.iter().enumerate() {
        let data = floats(n, k as u64 + 1);
        let want = host_scan(&data.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(), n, |a, b| a + b);
        let mut running = 0.0f64;
        let magnitude: Vec<f64> = data
            .iter()
            .map(|&v| {
                running += f64::from(v).abs();
                running
            })
            .collect();
        let bits = |ctx: &Context| -> Vec<Vec<u32>> {
            let x = Array::from_slice_on(ctx, &data, n).unwrap();
            let mut results = Vec::new();
            for _ in 0..2 {
                results.push(x.cumsum(0).to_vec().unwrap());
                results.push(x.scan(0, |a, b| a + b).to_vec().unwrap());
            }
            results.into_iter().map(|got| got.into_iter().map(f32::to_bits).collect()).collect()
        };
        let (with, without) = (bits(&look), bits(&two));
        for (round, (a, b)) in with.iter().zip(&without).enumerate() {
            assert!(a == b, "n = {n}, result {round}: the sums differ from the two-pass ones at element {:?}", first_difference(a, b));
        }
        for (round, got) in without.iter().enumerate() {
            assert!(got == &without[round % 2], "n = {n}, result {round}: the sums differ between runs");
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let tolerance = 4e-6 * magnitude[i] + 1e-5;
                assert!((f64::from(f32::from_bits(g)) - w).abs() <= tolerance, "n = {n}: element {i} is {}, want {w} (tolerance {tolerance})", f32::from_bits(g));
            }
        }
    }
}

/// The minima and maxima of floats look back (they pick one of their operands, so the result
/// does not depend on the grouping): exactly the host's and the two-pass ones, every run.
#[test]
fn float_extrema_look_back_exactly() {
    let (look, two) = (cpu(true), cpu(false));
    for (k, &n) in LENGTHS.iter().enumerate() {
        let data = floats(n, k as u64 + 1);
        let (min, max) = (host_scan(&data, n, f32::min), host_scan(&data, n, f32::max));
        for (name, ctx) in [("look-back", &look), ("two-pass", &two)] {
            let x = Array::from_slice_on(ctx, &data, n).unwrap();
            for round in 0..2 {
                assert!(x.scan(0, |a, b| a.minimum(b)).to_vec().unwrap() == min, "{name}, n = {n}, round {round}: min");
                assert!(x.scan(0, |a, b| a.maximum(b)).to_vec().unwrap() == max, "{name}, n = {n}, round {round}: max");
            }
        }
    }
}

/// The launches `scan` of `x` records, after everything before it went out.
fn launches<T: Numeric>(ctx: &Context, x: &Array<T>, op: &ScanOp<'_, T>) -> u32 {
    ctx.flush().unwrap();
    let before = ctx.pending_dispatches();
    let y = x.scan(0, op);
    let launches = ctx.pending_dispatches() - before;
    y.to_vec().unwrap();
    launches
}

/// The scan of a line of several chunks is two launches (the zeroing of the status, then the
/// scan) instead of the three of the two-pass scan, and no host work in between: for
/// integers and the minima and maxima of floats, not for float sums. A line of one chunk of
/// the look-back kernel (but several of the two-pass ones) is three either way.
#[test]
fn only_scans_independent_of_the_grouping_are_two_launches() {
    let n = 3 * CHUNK;
    let (look, two) = (cpu(true), cpu(false));
    let (unsigned, signed, float) = (words(n, 7), words(n, 8).into_iter().map(|w| w as i32).collect::<Vec<_>>(), floats(n, 9));
    for (ctx, sums, extrema) in [(&look, 2, 2), (&two, 3, 3)] {
        let (u, i, f) = (
            Array::from_slice_on(ctx, &unsigned, n).unwrap(),
            Array::from_slice_on(ctx, &signed, n).unwrap(),
            Array::from_slice_on(ctx, &float, n).unwrap(),
        );
        let lookback = ctx.tuning().lookback_scan;
        assert_eq!(launches(ctx, &u, &|x, y| x + y), sums, "u32 sum, look-back: {lookback}");
        assert_eq!(launches(ctx, &i, &|x, y| x + y), sums, "i32 sum, look-back: {lookback}");
        assert_eq!(launches(ctx, &u, &|x, y| x.maximum(y)), extrema, "u32 max, look-back: {lookback}");
        assert_eq!(launches(ctx, &f, &|x, y| x.minimum(y)), extrema, "f32 min, look-back: {lookback}");
        assert_eq!(launches(ctx, &f, &|x, y| x.maximum(y)), extrema, "f32 max, look-back: {lookback}");
        assert_eq!(launches(ctx, &f, &|x, y| x + y), 3, "f32 sum, look-back: {lookback}");
        assert_eq!(launches(ctx, &f, &|x, y| x * y), 3, "f32 product, look-back: {lookback}");
    }
    let short = Array::<u32>::from_slice_on(&look, &words(CHUNK, 7), CHUNK).unwrap();
    assert_eq!(launches(&look, &short, &|x, y| x + y), 3, "one chunk");
}

/// The sum of a pending operand is computed in the scan's kernels (fold and scan of a line of several chunks, the look-back,
/// strided lines): the same bits as the scan of the evaluated operand, for integers and for floats whose grouping is fixed.
#[test]
fn a_pending_operand_scans_as_its_buffer_does() {
    for lookback in [true, false] {
        let ctx = cpu(lookback);
        for (k, &len) in LENGTHS.iter().enumerate() {
            let data = words(len, k as u64 + 11);
            let x = Array::<u32>::from_slice_on(&ctx, &data, len).unwrap();
            let got = (&x * 3u32 + 1u32).cumsum(0).to_vec().unwrap();
            let mut run = 0u32;
            let want: Vec<u32> = data
                .iter()
                .map(|&v| {
                    run = run.wrapping_add(v.wrapping_mul(3).wrapping_add(1));
                    run
                })
                .collect();
            assert!(got == want, "u32, length {len}, look-back {lookback}: element {:?} differs", first_difference(&got, &want));

            let data = floats(len, k as u64 + 1);
            let (pending, other) = (Array::from_slice_on(&ctx, &data, len).unwrap(), Array::from_slice_on(&ctx, &data, len).unwrap());
            let evaluated = &other * 0.5f32;
            evaluated.eval().unwrap();
            let (got, want) = ((&pending * 0.5f32).cumsum(0).to_vec().unwrap(), evaluated.cumsum(0).to_vec().unwrap());
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "f32, length {len}, look-back {lookback}");
        }
        // Strided lines: one invocation each, and blocks with a fold.
        for (n, lines) in [(40usize, 7usize), (3000, 5)] {
            let data = words(n * lines, 5);
            let x = Array::<u32>::from_slice_on(&ctx, &data, [lines, n]).unwrap();
            let got = (&x + 7u32).cumsum(1).to_vec().unwrap();
            let mut want = vec![0u32; n * lines];
            for l in 0..lines {
                let mut run = 0u32;
                for s in 0..n {
                    run = run.wrapping_add(data[l + lines * s].wrapping_add(7));
                    want[l + lines * s] = run;
                }
            }
            assert!(got == want, "strided {n} x {lines}, look-back {lookback}");
        }
    }
}

/// A step that scans, traced once and replayed (`Array::iterate`): the zeroing of the status
/// is among the replayed launches, so every step starts from zero.
#[test]
fn a_replayed_step_zeroes_the_status_every_time() {
    let n = 3 * CHUNK + 5;
    let data = floats(n, 9);
    let steps = 9;
    let mut want = data.clone();
    for _ in 0..steps {
        let before = want.clone();
        let mut max = f32::NEG_INFINITY;
        for (v, &u) in want.iter_mut().zip(&before) {
            max = max.max(u);
            *v = max * 0.5 + u * 0.25;
        }
    }
    for lookback in [true, false] {
        let ctx = cpu(lookback);
        let x = Array::from_slice_on(&ctx, &data, n).unwrap();
        let got = x.iterate(steps, |u| &(&u.scan(0, |a, b| a.maximum(b)) * 0.5f32) + &(u * 0.25f32)).to_vec().unwrap();
        assert!(got == want, "look-back: {lookback}: element {:?} differs", first_difference(&got, &want));
    }
}

/// The kernels of a scan are found by what its operator says, not where the operator is: operators traced again from the same
/// closure find the kernels of the first (nothing is built or stored for them), distinct closures find their own, and
/// the scans that alternate between them, whose operators the heap places wherever it likes, each give their own result.
#[test]
fn scan_kernels_follow_the_operator_and_not_where_it_lives() {
    let ctx = cpu(false);
    let n = 3000;
    let data = words(n, 3);
    let x = Array::<u32>::from_slice_on(&ctx, &data, n).unwrap();
    type Case<'a> = (&'a str, &'a ScanOp<'a, u32>, fn(u32, u32) -> u32);
    let ops: [Case<'_>; 4] = [
        ("max", &|a, b| a.maximum(b), u32::max),
        ("min", &|a, b| a.minimum(b), u32::min),
        ("sum", &|a, b| a + b, u32::wrapping_add),
        ("product", &|a, b| a * b, u32::wrapping_mul),
    ];
    let wants: Vec<Vec<u32>> = ops.iter().map(|(_, _, host)| host_scan(&data, n, host)).collect();
    let mut known = None;
    for round in 0..6 {
        for ((name, op, _), want) in ops.iter().zip(&wants) {
            let got = x.scan(0, op).to_vec().unwrap();
            assert!(got == *want, "{name}, round {round}: element {:?} differs", first_difference(&got, want));
        }
        let count = ctx.jit().operator_scan_count();
        assert!(count > 0 && *known.get_or_insert(count) == count, "round {round}: {count} kernels found by operator, the first round left {known:?}");
    }
    let trace = |op: &ScanOp<'_, u32>| x.trace_operator(op).map_err(Failure::into_error).unwrap();
    let (a, b) = (trace(&|a, b| a.maximum(b)), trace(&|a, b| a.maximum(b)));
    let (c, d) = (trace(&|a, b| a.minimum(b)), trace(&|a, b| a + b));
    assert_eq!(a.id, b.id, "one text, one id");
    assert!(a.id != c.id && a.id != d.id && c.id != d.id, "distinct texts, distinct ids");
}
