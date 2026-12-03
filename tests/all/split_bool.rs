//! Bit-packed `bool` reductions over several segments (W3-U6 part E, bit-packed carry-over): `count`, `any`, `all`, `min`, `max` of a
//! mask run as exact per-slab partials in a context of segments, and give the bits a context without segments gives, whatever the length (a last word that is
//! not full), the segment size and the way the mask is made.

use luma::{Array, Context, ContextOptions};

fn context(chunk: u64) -> Context {
    Context::with_options(ContextOptions::from_env().chunk_bytes(chunk)).expect("a device is available")
}

fn whole() -> Context {
    Context::with_options(ContextOptions::from_env()).expect("a device is available")
}

fn floats(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i + salt) * 37) % 101) as f32 * 0.125 - 5.0).collect()
}

/// A mask of `n` elements that is true for about a third of them and false for the first and the last element (so that `all` and `any`
/// differ from the trivial answer), with the pattern `pattern` choosing a degenerate mask: 0 mixed, 1 all true, 2 all false, 3 one true
/// element at the end.
fn mask_data(n: usize, pattern: u8) -> Vec<bool> {
    (0..n)
        .map(|i| match pattern {
            0 => i % 3 == 1 && i + 1 != n,
            1 => true,
            2 => false,
            _ => i + 1 == n,
        })
        .collect()
}

/// Every reduction of a pending mask `(x > y)`, of an evaluated mask and of a mask built from evaluated ones, as host values.
fn results(ctx: &Context, n: usize, pattern: u8) -> Vec<u64> {
    let x = Array::from_slice_on(ctx, &floats(n, 0), n).unwrap();
    let y = Array::from_slice_on(ctx, &floats(n, 11), n).unwrap();
    let pending = x.gt(&y);
    let mut out = vec![u64::from(pending.count().item().unwrap()), u64::from(pending.sum().item().unwrap())];
    let (any, all) = (x.gt(&y).any().item().unwrap(), x.gt(&y).all().item().unwrap());
    out.extend([u64::from(any), u64::from(all), u64::from(x.gt(&y).min().item().unwrap()), u64::from(x.gt(&y).max().item().unwrap())]);
    // An evaluated mask is reduced a word at a time.
    let host = mask_data(n, pattern);
    let mask = Array::from_slice_on(ctx, &host, n).unwrap();
    out.extend([u64::from(mask.count().item().unwrap()), u64::from(mask.sum().item().unwrap())]);
    out.extend([u64::from(mask.any().item().unwrap()), u64::from(mask.all().item().unwrap()), u64::from(mask.min().item().unwrap()), u64::from(mask.max().item().unwrap())]);
    // A pending expression over evaluated masks.
    let other = Array::from_slice_on(ctx, &mask_data(n, 0), n).unwrap();
    let joined = &mask & &other;
    out.extend([u64::from(joined.count().item().unwrap()), u64::from(joined.any().item().unwrap()), u64::from(joined.all().item().unwrap())]);
    let evaluated = x.gt(&y);
    evaluated.eval().unwrap();
    out.extend([u64::from(evaluated.count().item().unwrap()), u64::from(evaluated.any().item().unwrap()), u64::from(evaluated.all().item().unwrap())]);
    // Through a shift of the operand (a halo across the slab boundaries).
    out.push(u64::from(x.shift(1).gt(&x).any().item().unwrap()));
    out.push(u64::from(x.shift(-3).le(&x).all().item().unwrap()));
    out.push(u64::from(x.shift(1).gt(&x).count().item().unwrap()));
    let want_count = host.iter().filter(|&&b| b).count() as u64;
    assert_eq!(out[6], want_count, "count of the evaluated mask, n={n} pattern={pattern}");
    assert_eq!(out[8], u64::from(host.iter().any(|&b| b)));
    assert_eq!(out[9], u64::from(host.iter().all(|&b| b)));
    out
}

/// Lengths whose last word holds 0, 1, 17 and 31 elements, around segment (1024 bytes: 256 `f32`, 8192 bits) boundaries.
const LENGTHS: [usize; 9] = [1, 31, 33, 255 * 32 + 17, 8 * 1024 + 1, 3 * 8192 + 17, 3 * 8192 + 31, 4 * 8192, 5 * 8192 + 1];

#[test]
fn bool_reductions_over_segments_are_bit_equal_to_a_context_without_segments() {
    for chunk in [1024u64, 4096] {
        let (on, off) = (context(chunk), whole());
        for &n in &LENGTHS {
            for pattern in 0..4u8 {
                assert_eq!(results(&on, n, pattern), results(&off, n, pattern), "chunk {chunk} n {n} pattern {pattern}");
            }
        }
    }
}

/// An `any` of a pending mask over several segments is one reduction step over the slabs (a schedule or an immediate reduction), never
/// the mask itself, and a mask that is read once is not uploaded or stored.
#[test]
fn a_pending_mask_is_reduced_without_forming_it() {
    let ctx = context(1024);
    let n = 8 * 1024 + 5;
    let x = Array::from_slice_on(&ctx, &floats(n, 0), n).unwrap();
    let y = Array::from_slice_on(&ctx, &floats(n, 11), n).unwrap();
    let before = ctx.stream_stats();
    let any = (&x * 2.0).gt(&y).any().item().unwrap();
    let count = (&x * 2.0).gt(&y).count().item().unwrap();
    let after = ctx.stream_stats();
    let want = floats(n, 0).iter().zip(floats(n, 11)).filter(|&(a, b)| a * 2.0 > b).count() as u32;
    assert_eq!(count, want);
    assert_eq!(any, want > 0);
    assert!(after.immediate_reductions + after.schedules >= before.immediate_reductions + before.schedules + 2, "{before:?} {after:?}");
}

/// An evaluated mask of several segments is reduced as per-slab partials (no per-segment collect).
#[test]
fn an_evaluated_mask_of_several_segments_is_a_reduction_over_its_slabs() {
    let ctx = context(1024);
    let n = 3 * 8192 + 17;
    let host = mask_data(n, 0);
    let mask = Array::from_slice_on(&ctx, &host, n).unwrap();
    let before = ctx.stream_stats().immediate_reductions;
    assert_eq!(mask.count().item().unwrap(), host.iter().filter(|&&b| b).count() as u32);
    assert!(mask.any().item().unwrap());
    assert!(!mask.all().item().unwrap());
    assert!(ctx.stream_stats().immediate_reductions >= before + 3, "{:?}", ctx.stream_stats());
}
