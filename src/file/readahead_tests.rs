//! Tests of the read-ahead of file-backed arrays.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use luma_io::TileIo;

use crate::array::Array;
use crate::context::Context;
use crate::error::LumaError;

use super::*;
use crate::context::ContextOptions;
use luma_io::{FailPlan, FailingIo, Fault, PoolIo};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn temp(name: &str, bytes: &[u8]) -> Temp {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("luma-readahead-{}-{n}-{name}", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    Temp(path)
}

/// 4 KiB segments, a 16 KiB device budget and 256 KiB of host budget: the staging budget is 32 KiB (8 segments' worth, capped at the depth).
fn ctx(depth: usize) -> Context {
    let ctx = Context::with_options(ContextOptions::from_env().calibrate(false).chunk_bytes(1 << 12).memory_budget(1 << 14).host_budget(Some(1 << 18))).unwrap();
    ctx.pager().set_readahead_depth(depth);
    ctx
}

fn values(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 7 + 3) % 1021) as f32).collect()
}

fn bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn results_are_bit_identical_with_and_without_read_ahead() {
    let len = 1 << 16;
    let data = values(len);
    let file = temp("identical", &bytes(&data));
    let mut sums = Vec::new();
    for depth in [0, 4] {
        let ctx = ctx(depth);
        let x = Array::<f32>::open_on(&ctx, &file.0, FileOptions::raw().shape(len)).unwrap();
        let sum = x.sum().item().unwrap();
        let chain = ((&x * 2.0f32 + 1.0f32).abs() - 0.5f32).sum().item().unwrap();
        let out = temp("identical-out", &[]);
        std::fs::remove_file(&out.0).unwrap();
        let mut y = Array::<f32>::create_on(&ctx, &out.0, len, FileOptions::raw().sidecar(false)).unwrap();
        (&x * 2.0f32 + 1.0f32).store(&mut y).unwrap();
        y.flush().unwrap();
        drop(y);
        let stored = std::fs::read(&out.0).unwrap();
        sums.push((sum.to_bits(), chain.to_bits(), stored));
        if depth > 0 && !ctx.is_cpu() {
            assert!(ctx.paging_stats().readahead_peak_bytes > 0, "the walk read ahead");
        }
    }
    assert_eq!(sums[0], sums[1]);
}

#[test]
fn read_ahead_stays_within_the_staging_budget() {
    let len = 1 << 16;
    let file = temp("budget", &bytes(&values(len)));
    let ctx = ctx(8);
    let x = Array::<f32>::open_on(&ctx, &file.0, FileOptions::raw().shape(len)).unwrap();
    x.sum().item().unwrap();
    assert!(ctx.paging_stats().readahead_peak_bytes <= (1 << 18) / 8, "{:?}", ctx.paging_stats());
}

#[test]
fn a_short_last_segment_reads_with_a_zero_tail() {
    // 4099 bytes: the second segment of a u8 array holds 3 bytes of the file in a word.
    let len = 4099;
    let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8 + 1).collect();
    let file = temp("tail", &data);
    let ctx = ctx(4);
    let x = Array::<u8>::open_on(&ctx, &file.0, FileOptions::raw().shape(len)).unwrap();
    assert_eq!(x.to_vec().unwrap(), data);
    let x = Array::<u8>::open_on(&ctx, &file.0, FileOptions::raw().shape(len)).unwrap();
    assert_eq!((&x + 1u8).to_vec().unwrap(), data.iter().map(|v| v + 1).collect::<Vec<u8>>());
}

#[test]
fn a_failed_read_ahead_surfaces_at_the_pin_that_needs_it() {
    let len = 1 << 14;
    let data = values(len);
    let file = temp("failing", &bytes(&data));
    let ctx = ctx(4);
    // The 4th read (segment 3 when reads go in order) fails.
    let engine: Arc<dyn TileIo> = Arc::new(FailingIo::new(PoolIo::new(2), FailPlan { read: Some((3, Fault::Fail(std::io::ErrorKind::Other))), ..FailPlan::default() }));
    let x = Array::<f32>::open_on(&ctx, &file.0, FileOptions::raw().shape(len).engine(engine)).unwrap();
    let error = (&x * 2.0f32).sum().item().unwrap_err();
    assert!(matches!(error.root(), LumaError::Io { op: "read", .. }), "{error}");
}

/// `x * 2 + 1` stored into a new file on `ctx`: the file, the array and the values it holds.
fn stored(ctx: &Context, input: &Temp, len: usize, engine: Option<Arc<dyn TileIo>>) -> (Temp, Array<f32>, Vec<f32>) {
    let data = values(len);
    let out = temp("wb-out", &[]);
    std::fs::remove_file(&out.0).unwrap();
    let x = Array::<f32>::open_on(ctx, &input.0, FileOptions::raw().shape(len)).unwrap();
    let mut opts = FileOptions::raw().sidecar(false);
    if let Some(engine) = engine {
        opts = opts.engine(engine);
    }
    let mut y = Array::<f32>::create_on(ctx, &out.0, len, opts).unwrap();
    (&x * 2.0f32 + 1.0f32).store(&mut y).unwrap();
    let want = data.iter().map(|v| v * 2.0 + 1.0).collect();
    (out, y, want)
}

#[test]
fn a_write_back_that_fails_in_the_background_surfaces_at_flush_and_keeps_the_data() {
    let len = 1 << 14;
    let file = temp("wb-fail", &bytes(&values(len)));
    let ctx = ctx(4);
    if ctx.is_cpu() {
        // The synchronous path fails the operation that evicts.
        return;
    }
    // The third write fails, while the segments after it compute.
    let engine: Arc<dyn TileIo> = Arc::new(FailingIo::new(PoolIo::new(2), FailPlan { write: Some((2, Fault::Fail(std::io::ErrorKind::Other))), ..FailPlan::default() }));
    let (out, y, want) = stored(&ctx, &file, len, Some(engine));
    let error = y.flush().unwrap_err();
    assert!(matches!(error.root(), LumaError::Io { op: "write", .. }), "{error}");
    // Nothing was lost: the segment is back in memory, dirty.
    assert_eq!(y.to_vec().unwrap(), want);
    y.flush().unwrap();
    drop(y);
    assert_eq!(std::fs::read(&out.0).unwrap(), bytes(&want));
}

#[test]
fn a_read_sees_the_bytes_of_the_writes_still_pending() {
    let len = 1 << 15;
    let file = temp("wb-read", &bytes(&values(len)));
    let ctx = ctx(4);
    let (out, y, want) = stored(&ctx, &file, len, None);
    // No flush: the read waits for the write-backs of the extents it reads.
    assert_eq!(y.to_vec().unwrap(), want);
    assert_eq!((&y + 1.0f32).sum().item().unwrap(), want.iter().map(|v| f64::from(*v) + 1.0).sum::<f64>() as f32);
    y.flush().unwrap();
    drop(y);
    assert_eq!(std::fs::read(&out.0).unwrap(), bytes(&want));
}

#[test]
fn write_backs_stay_within_the_staging_budget_and_dropping_the_array_lands_them() {
    let len = 1 << 16;
    let file = temp("wb-budget", &bytes(&values(len)));
    let ctx = ctx(4);
    let (out, y, want) = stored(&ctx, &file, len, None);
    // No flush: the drop of the array writes what is left.
    drop(y);
    assert_eq!(std::fs::read(&out.0).unwrap(), bytes(&want));
    if !ctx.is_cpu() {
        let peak = ctx.paging_stats().writeback_peak_bytes;
        // 4 segments in flight and two more (4 KiB each).
        assert!(peak > 0 && peak <= 6 * 4096, "{peak}");
    }
}

#[test]
fn results_are_bit_identical_when_writes_stay_synchronous() {
    let len = 1 << 15;
    let file = temp("wb-sync", &bytes(&values(len)));
    let mut stored_bytes = Vec::new();
    for depth in [0, 4] {
        let ctx = ctx(depth);
        let (out, y, _) = stored(&ctx, &file, len, None);
        drop(y);
        stored_bytes.push(std::fs::read(&out.0).unwrap());
    }
    assert_eq!(stored_bytes[0], stored_bytes[1]);
}
