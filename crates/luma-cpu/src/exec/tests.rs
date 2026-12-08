//! Tests of the executable memory, aligned buffers and the workgroup pool.

use std::sync::{Arc, LazyLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::abi::WorkgroupCtx;

use super::buffer::{AlignedBuf, ExecBlob};
use super::pool::WorkgroupPool;

use super::*;

#[test]
fn aligned_buf_is_aligned_and_zeroed() {
    let buf = AlignedBuf::new(100).unwrap();
    assert_eq!(buf.as_ptr() as usize % 64, 0);
    assert_eq!(buf.len(), 100);
    // SAFETY: exclusive test access within bounds.
    unsafe {
        assert!(buf.as_slice(100).iter().all(|&b| b == 0));
        buf.as_mut_slice(100)[7] = 42;
        assert_eq!(buf.as_slice(100)[7], 42);
    }
}

#[test]
fn exec_blob_rejects_empty() {
    assert!(ExecBlob::new(&[]).is_err());
}

unsafe extern "C" fn test_wg(ctx: *const WorkgroupCtx) {
    // SAFETY: test harness passes a valid ctx with one u32 binding sized for all workgroups.
    unsafe {
        let ctx = &*ctx;
        let out = (*ctx.bindings).cast::<u32>();
        let n = ctx.num_workgroups;
        let id = ctx.workgroup_id;
        let lin = id[0] + n[0] * (id[1] + n[1] * id[2]);
        *out.add(lin as usize) = id[0] + id[1] * 1000 + id[2] * 1_000_000 + 1;
    }
}

/// A hint that makes every launch look like `ns` nanoseconds per workgroup.
fn hint(ns: u64) -> CostHint {
    CostHint(AtomicU64::new(ns << 10), AtomicU64::new(0))
}

fn check(data: &[u32], wg: [u32; 3]) {
    for z in 0..wg[2] {
        for y in 0..wg[1] {
            for x in 0..wg[0] {
                let lin = (x + wg[0] * (y + wg[1] * z)) as usize;
                assert_eq!(
                    data[lin],
                    x + y * 1000 + z * 1_000_000 + 1,
                    "workgroup {x},{y},{z}"
                );
            }
        }
    }
}

fn run_with(pool: &WorkgroupPool, wg: [u32; 3], cost: &CostHint) {
    let count = (wg[0] * wg[1] * wg[2]) as usize;
    let buf = AlignedBuf::new(count as u64 * 4).unwrap();
    let bindings = [buf.as_ptr()];
    let bytes = [count as u64 * 4];
    pool.dispatch(
        test_wg,
        [1, 1, 1],
        wg,
        &bindings,
        &bytes,
        &[],
        16,
        16,
        true,
        cost,
    );
    // SAFETY: dispatch has completed.
    check(
        unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u32>(), count) },
        wg,
    );
}

fn run(pool: &WorkgroupPool, wg: [u32; 3]) {
    // Unmeasured, cheap and expensive kernels: inline, a few threads, all threads.
    for cost in [CostHint::default(), hint(1), hint(1_000_000)] {
        run_with(pool, wg, &cost);
    }
}

#[test]
fn dispatch_zero_one_and_many_workgroups() {
    for (threads, spin) in [(1, 1000), (2, 1000), (4, 1000), (9, 1000), (4, 0), (9, 0)] {
        let pool = WorkgroupPool::with_spin(threads, Duration::from_micros(spin));
        run(&pool, [1, 1, 1]);
        run(&pool, [2, 1, 1]);
        run(&pool, [3, 1, 1]);
        run(&pool, [64, 2, 1]);
        run(&pool, [7, 5, 3]);
        run(&pool, [1000, 1, 1]);
        run(&pool, [0, 2, 1]);
        run(&pool, [2, 0, 1]);
        run(&pool, [2, 1, 0]);
    }
}

#[test]
fn dispatch_learns_the_cost_of_a_kernel() {
    let pool = WorkgroupPool::new(4);
    let cost = CostHint::default();
    assert_eq!(cost.0.load(Ordering::Relaxed), 0);
    run_with(&pool, [64, 1, 1], &cost);
    assert_ne!(cost.0.load(Ordering::Relaxed), 0);
    assert!(cost.estimate_ns(64, 64) > 0);
}

#[test]
fn small_launches_stay_on_the_calling_thread() {
    let pool = WorkgroupPool::new(8);
    // Little work: no helper is enlisted however many workgroups there are.
    assert_eq!(pool.plan(1_000, 64).0, 1);
    assert_eq!(pool.plan(0, 64).0, 1);
    // A lot of work: all threads, but never more than there are workgroups.
    assert_eq!(pool.plan(100_000_000, 64).0, 8);
    assert_eq!(pool.plan(100_000_000, 3).0, 3);
    assert_eq!(pool.plan(100_000_000, 1).0, 1);
}

#[test]
fn dispatch_after_workers_went_to_sleep() {
    let pool = WorkgroupPool::with_spin(6, Duration::from_micros(50));
    run_with(&pool, [256, 1, 1], &hint(1_000_000));
    let give_up = Instant::now() + Duration::from_secs(20);
    while pool.shared.sleepers.load(Ordering::SeqCst) < 5 {
        assert!(Instant::now() < give_up, "workers never went to sleep");
        std::thread::sleep(Duration::from_millis(1));
    }
    for _ in 0..50 {
        run_with(&pool, [256, 1, 1], &hint(1_000_000));
    }
}

#[test]
fn back_to_back_dispatches() {
    let pool = WorkgroupPool::new(8);
    for i in 0..2000u32 {
        let cost = if i % 3 == 0 {
            hint(100)
        } else {
            hint(1_000_000)
        };
        run_with(&pool, [1 + i % 40, 1, 1], &cost);
    }
}

#[test]
fn concurrent_dispatch_from_several_threads() {
    let pool = WorkgroupPool::new(6);
    std::thread::scope(|scope| {
        for t in 0..5u32 {
            let pool = &pool;
            scope.spawn(move || {
                for i in 0..300u32 {
                    let cost = if (i + t) % 2 == 0 {
                        hint(1_000_000)
                    } else {
                        hint(10)
                    };
                    run_with(pool, [1 + (i * 7 + t) % 90, 1 + i % 3, 1], &cost);
                }
            });
        }
    });
}

static NESTED_POOL: LazyLock<Arc<WorkgroupPool>> = LazyLock::new(|| WorkgroupPool::new(4));

unsafe extern "C" fn nested_wg(ctx: *const WorkgroupCtx) {
    // SAFETY: as in `test_wg`; the nested dispatch has its own buffer.
    unsafe {
        let outer = &*ctx;
        let out = (*outer.bindings).cast::<u32>();
        let id = outer.workgroup_id[0];
        // A dispatch issued from inside a workgroup (on the dispatching thread or on a worker)
        // finds the pool busy and runs inline.
        let inner = AlignedBuf::new(16 * 4).unwrap();
        let bindings = [inner.as_ptr()];
        let bytes = [16u64 * 4];
        NESTED_POOL.dispatch(
            test_wg,
            [1, 1, 1],
            [16, 1, 1],
            &bindings,
            &bytes,
            &[],
            16,
            16,
            true,
            &hint(1_000_000),
        );
        let data = std::slice::from_raw_parts(inner.as_ptr().cast::<u32>(), 16);
        let ok = data.iter().enumerate().all(|(i, &v)| v == i as u32 + 1);
        *out.add(id as usize) = if ok { id + 1 } else { 0 };
    }
}

#[test]
fn nested_dispatch_runs_inline() {
    let buf = AlignedBuf::new(64 * 4).unwrap();
    let bindings = [buf.as_ptr()];
    let bytes = [64u64 * 4];
    NESTED_POOL.dispatch(
        nested_wg,
        [1, 1, 1],
        [64, 1, 1],
        &bindings,
        &bytes,
        &[],
        16,
        16,
        true,
        &hint(1_000_000),
    );
    // SAFETY: dispatch has completed.
    let data = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u32>(), 64) };
    assert!(
        data.iter().enumerate().all(|(i, &v)| v == i as u32 + 1),
        "{data:?}"
    );
}

#[test]
fn dropping_the_pool_stops_its_workers() {
    let pool = WorkgroupPool::new(5);
    run_with(&pool, [64, 1, 1], &hint(1_000_000));
    drop(pool);
    let pool = WorkgroupPool::with_spin(5, Duration::from_micros(50));
    run_with(&pool, [64, 1, 1], &hint(1_000_000));
    std::thread::sleep(Duration::from_millis(5));
    drop(pool);
}
