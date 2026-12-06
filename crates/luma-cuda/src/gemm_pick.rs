//! The faster of two builds of a native GEMM kernel, by timing them on this device.
//!
//! The PTX of a matrix product compiles two ways: as a relocatable object linked by `cuLink`, or whole-program by the driver's own
//! compiler (what the module load of the PTX does, and what 0.5.2 ran). Neither is faster everywhere, and the registers (more from the
//! link) and the workgroups per SM (the same, bounded by workgroup memory) do not tell them apart: on an RTX 3090 the link's code ran
//! `dense/relu` 32x4096x4096 13 % faster and `matmul_nt` 1024^3 3 % faster, while on an RTX 3080 Laptop the whole-program code ran
//! `dense/relu` 1024^3 7 % and 256x512x8192 6 % faster, and `square` 128 3 % faster on both. Which one wins depends on the launch too
//! (problems shaped otherwise than the program's own, timed on the 3090, favoured the other build). So the launches of a kernel built
//! in this process note their shapes ([`ShapeLog`]), and when the process exits both builds are timed on those shapes, on buffers of
//! their own (no call waits, and none of the program's work shares the device then: see `jit::run_at_exit`); the disk cache keeps the
//! faster build, which a later process loads without compiling.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::driver::{result, sys, CudaContext, DriverError};
use luma_core::{GemmOut, GemmSpec, GemmUnit};

use crate::jit::LoadedFunction;

/// What timing a plain product kernel needs besides its launches: its block and the sizes of its elements.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GemmBench {
    threads: u32,
    shared_bytes: u32,
    lhs_t: bool,
    rhs_t: bool,
    /// Bytes of an operand element and of an output element.
    elem: u32,
    out: u32,
}

impl GemmBench {
    /// The bench of `spec`, `None` for the kernels it cannot launch alone: a hook (operands of its own), a half-work tile (a triangular grid)
    /// or a batch.
    pub(crate) fn of(spec: &GemmSpec, threads: u32, shared_bytes: u32) -> Option<GemmBench> {
        if spec.hook.is_some() || spec.half || spec.batched {
            return None;
        }
        let elem = if matches!(spec.unit, GemmUnit::F16 | GemmUnit::Bf16) { 2 } else { 4 };
        let out = if spec.out == GemmOut::F32 { 4 } else { 2 };
        Some(GemmBench { threads, shared_bytes, lhs_t: spec.lhs_transposed, rhs_t: spec.rhs_transposed, elem, out })
    }
}

/// One launch of a product kernel: its grid, its invocations and the words of its uniform (see `gemm_copy::UNIFORM_BYTES`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Shape {
    grid: [u32; 3],
    size: [u32; 3],
    uniform: [u32; 12],
}

/// The first launches of a kernel that is to be timed: the distinct shapes among the first [`NOTED_LAUNCHES`].
#[derive(Debug, Default)]
pub(crate) struct ShapeLog {
    noted: AtomicU32,
    shapes: Mutex<Vec<Shape>>,
}

/// Launches of a kernel whose shapes are noted (after them a launch costs one load).
const NOTED_LAUNCHES: u32 = 8;
/// Distinct shapes kept, and timed.
const MAX_SHAPES: usize = 3;

impl ShapeLog {
    /// Notes a launch on `grid` with `size` invocations and the uniform `bytes`.
    #[inline]
    pub(crate) fn note(&self, grid: [u32; 3], size: [u32; 3], bytes: &[u8]) {
        if self.noted.load(Ordering::Relaxed) >= NOTED_LAUNCHES {
            return;
        }
        self.note_slow(grid, size, bytes);
    }

    #[cold]
    #[inline(never)]
    fn note_slow(&self, grid: [u32; 3], size: [u32; 3], bytes: &[u8]) {
        self.noted.fetch_add(1, Ordering::Relaxed);
        let mut uniform = [0u32; 12];
        for (word, chunk) in uniform.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*chunk);
        }
        let shape = Shape { grid, size, uniform };
        let mut shapes = self.shapes.lock().unwrap_or_else(PoisonError::into_inner);
        if shapes.len() < MAX_SHAPES && !shapes.contains(&shape) {
            shapes.push(shape);
        }
    }

    /// Whether no launch was noted.
    pub(crate) fn is_empty(&self) -> bool {
        self.shapes.lock().unwrap_or_else(PoisonError::into_inner).is_empty()
    }

    fn shapes(&self) -> Vec<Shape> {
        self.shapes.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

/// Launches before the timing (clocks, instruction caches).
const WARM: u32 = 2;
/// Rounds of the comparison, alternating which build goes first, and launches per timed sample.
const ROUNDS: u32 = 5;
const PER_SAMPLE: u32 = 3;
/// How much faster the link's build must be to be kept over the whole-program one.
const LINK_MARGIN: f64 = 0.99;

/// Whether the link's build (`linked`) is faster than the whole-program one (`whole`) on the launches `log` noted, and the ratio of their
/// times (the geometric mean over the shapes); `None` where nothing was noted or the builds could not be timed.
pub(crate) fn linked_is_faster(ctx: &Arc<CudaContext>, bench: &GemmBench, log: &ShapeLog, linked: &LoadedFunction, whole: &LoadedFunction) -> Option<(bool, f64)> {
    let shapes = log.shapes();
    if shapes.is_empty() {
        return None;
    }
    ctx.bind_to_thread().ok()?;
    for function in [linked, whole] {
        if bench.shared_bytes > 48 * 1024 {
            function.set_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bench.shared_bytes as i32).ok()?;
        }
    }
    let stream = ctx.new_stream().ok()?;
    let mut log_ratio = 0.0f64;
    for shape in &shapes {
        let problem = Problem::new(bench, shape).ok()?;
        let time = |function: &LoadedFunction| -> Result<f32, DriverError> {
            let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            start.record(&stream)?;
            for _ in 0..PER_SAMPLE {
                problem.launch(bench, function, stream.cu_stream())?;
            }
            end.record(&stream)?;
            end.synchronize()?;
            start.elapsed_ms(&end)
        };
        for _ in 0..WARM {
            problem.launch(bench, linked, stream.cu_stream()).ok()?;
            problem.launch(bench, whole, stream.cu_stream()).ok()?;
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for round in 0..ROUNDS {
            if round % 2 == 0 {
                a.push(time(linked).ok()?);
                b.push(time(whole).ok()?);
            } else {
                b.push(time(whole).ok()?);
                a.push(time(linked).ok()?);
            }
        }
        let median = |samples: &mut Vec<f32>| {
            samples.sort_by(f32::total_cmp);
            f64::from(samples[samples.len() / 2])
        };
        let (a, b) = (median(&mut a), median(&mut b));
        if !(a > 0.0 && b > 0.0) {
            return None;
        }
        log_ratio += (a / b).ln();
    }
    let ratio = (log_ratio / shapes.len() as f64).exp();
    Some((ratio < LINK_MARGIN, ratio))
}

/// The device buffers of one timed shape; freed when dropped.
struct Problem {
    a: sys::CUdeviceptr,
    b: sys::CUdeviceptr,
    c: sys::CUdeviceptr,
    shape: Shape,
}

impl Problem {
    /// Buffers that hold everything the launch `shape` reads and writes: the operands as its uniform lays them out (`{m, n, k, kc, lda, ldb,
    /// a_off, b_off, ..}`), and the output of `m x n` per slice of `K` (the third dimension of its grid).
    fn new(bench: &GemmBench, shape: &Shape) -> Result<Problem, DriverError> {
        let [m, n, k, _, lda, ldb, a_off, b_off, ..] = shape.uniform.map(|w| w as usize);
        let a_rows = if bench.lhs_t { k } else { m };
        let b_rows = if bench.rhs_t { n } else { k };
        // A whole 16-byte chunk past the end of either operand (the aligned copies read chunks).
        let a_bytes = (a_off + a_rows * lda + 8) * bench.elem as usize;
        let b_bytes = (b_off + b_rows * ldb + 8) * bench.elem as usize;
        let c_bytes = shape.grid[2].max(1) as usize * m * n * bench.out as usize;
        // The operands hold values of both signs below 1 (operands of zeros run the matrix units faster than data does, and favoured the
        // other build than the program's own products); the output is written before it is read.
        let alloc = |bytes: usize, filled: bool| -> Result<sys::CUdeviceptr, DriverError> {
            let bytes = bytes.max(16).next_multiple_of(4);
            // SAFETY: a plain allocation, freed by `Drop`, written in full before any launch reads it.
            unsafe {
                let ptr = result::malloc_sync(bytes)?;
                let written = if filled {
                    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ bytes as u64;
                    let words: Vec<u32> = (0..bytes / 4)
                        .map(|_| {
                            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                            let x = (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                            if bench.elem == 2 { u32::from(half_bits(x)) | u32::from(half_bits(-x)) << 16 } else { x.to_bits() }
                        })
                        .collect();
                    result::memcpy_htod_sync(ptr, &words)
                } else {
                    result::memset_d8_sync(ptr, 0, bytes)
                };
                if let Err(e) = written {
                    let _ = result::free_sync(ptr);
                    return Err(e);
                }
                Ok(ptr)
            }
        };
        let a = alloc(a_bytes, true)?;
        let b = alloc(b_bytes, true).inspect_err(|_| {
            // SAFETY: allocated above, not used after this.
            let _ = unsafe { result::free_sync(a) };
        })?;
        let c = alloc(c_bytes, false).inspect_err(|_| {
            // SAFETY: as above.
            let _ = unsafe { (result::free_sync(a), result::free_sync(b)) };
        })?;
        Ok(Problem { a, b, c, shape: *shape })
    }

    /// One launch of `function` on the problem, with the parameters of `luma_main` as the backend passes them (`Params::build`).
    fn launch(&self, bench: &GemmBench, function: &LoadedFunction, stream: sys::CUstream) -> Result<(), DriverError> {
        let [x, y, z] = self.shape.size;
        let mut size = [x, y, z, 0];
        let mut indirect = 0u64;
        let (mut c, mut a, mut b) = (self.c, self.a, self.b);
        let mut uniform = self.shape.uniform;
        let mut params: [*mut c_void; 6] = [
            size.as_mut_ptr().cast(),
            (&raw mut indirect).cast(),
            (&raw mut c).cast(),
            (&raw mut a).cast(),
            (&raw mut b).cast(),
            uniform.as_mut_ptr().cast(),
        ];
        let [gx, gy, gz] = self.shape.grid;
        // SAFETY: the parameters are those of the kernel's entry (`luma[16]`, `luma_indirect`, `pc`, `pa`, `pb`, `pu[48]`), each pointing at
        // a value that lives until the call returns; the buffers hold everything the noted launch read and wrote.
        unsafe { result::launch_kernel(function.cu_function(), (gx, gy, gz), (bench.threads, 1, 1), bench.shared_bytes, stream, &mut params) }
    }
}

impl Drop for Problem {
    fn drop(&mut self) {
        // SAFETY: allocated by `new`; the timing waited for every launch on them (an end event synchronised).
        unsafe {
            let _ = result::free_sync(self.a);
            let _ = result::free_sync(self.b);
            let _ = result::free_sync(self.c);
        }
    }
}

/// The bits of the `f16` nearest `x` for `|x| < 1` (normal or zero: a timing operand needs no subnormals or rounding to even).
fn half_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}
