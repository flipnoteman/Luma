//! The faster of two builds of a native GEMM kernel for each kind of launch, by timing them on this device.
//!
//! The PTX of a matrix product compiles two ways: as a relocatable object linked by `cuLink`, or whole-program by the driver's own
//! compiler (what the module load of the PTX does, and what 0.5.2 ran). Neither is faster everywhere, and the registers (more from the
//! link) and the workgroups per SM (the same, bounded by workgroup memory) do not tell them apart: on an RTX 3090 the link's code of
//! one 64x64 kernel ran `dense/relu` 32x4096x4096 13 % faster and 256x1024x1024 2 % slower; on an RTX 3080 Laptop the whole-program
//! code ran `dense/relu` 1024^3 7 % faster; `square` 128 ran 3 % faster whole-program on both. So the winner depends on the kernel, the
//! device and the launch.
//!
//! A kernel runs its whole-program build, except for the classes of launches ([`class`]: how many waves of workgroups the grid fills,
//! and the length of `K`) that its [`Table`] says the link's build runs faster. The launches of a class the table does not know yet note
//! their shapes ([`ShapeLog`]); when the process exits, both builds are timed on one shape of each such class, on buffers of their own (no
//! call waits, and none of the program's work shares the device then: see `jit::run_at_exit`), and the table the disk cache keeps
//! grows by those classes. Both cubins are made during the run by `jit::run_later`'s worker, so a later process loads them and compiles
//! nothing, and picks its build per launch by one read of the table.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use cudarc::driver::{result, sys, CudaContext, DriverError};
use luma_core::hal::cache::CUBIN_MAGIC;
use luma_core::hal::DiskCache;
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

/// The class of a launch of `blocks` workgroups over `k`, for a kernel of which `per_wave` workgroups are resident on the device at once:
/// 4 buckets of waves (under half a wave, under one, under two, more) times 4 of `K` (under 256, under 1024, under 4096, more). Integer
/// arithmetic only: every launch of a kernel with a table asks it.
#[inline(always)]
pub(crate) fn class(blocks: u32, per_wave: u32, k: u32) -> u32 {
    let half_waves = u64::from(blocks) * 2 / u64::from(per_wave.max(1));
    let waves = match half_waves {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    };
    let k = match k {
        0..256 => 0,
        256..1024 => 1,
        1024..4096 => 2,
        _ => 3,
    };
    waves * 4 + k
}

/// Which classes of launches were timed, and in which of those the link's build was faster (bit `class`). Kept in the disk cache as four
/// little-endian bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Table {
    pub(crate) timed: u16,
    pub(crate) linked: u16,
}

impl Table {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<Table> {
        let &[a, b, c, d] = bytes else { return None };
        let table = Table { timed: u16::from_le_bytes([a, b]), linked: u16::from_le_bytes([c, d]) };
        // A class can only be linked where it was timed.
        (table.linked & !table.timed == 0).then_some(table)
    }

    pub(crate) fn to_bytes(self) -> [u8; 4] {
        let [a, b] = self.timed.to_le_bytes();
        let [c, d] = self.linked.to_le_bytes();
        [a, b, c, d]
    }
}

/// The link's build of a kernel, loaded by the first launch of a class that runs it: a launch of another class never pays the module load.
#[derive(Debug)]
pub(crate) struct Link {
    ctx: Arc<CudaContext>,
    disk: Arc<DiskCache>,
    stem: String,
    shared_bytes: u32,
    function: OnceLock<Option<LoadedFunction>>,
}

impl Link {
    /// The link's build kept under `stem` in `disk`, for a kernel that runs with `shared_bytes` of workgroup memory.
    pub(crate) fn new(ctx: Arc<CudaContext>, disk: Arc<DiskCache>, stem: String, shared_bytes: u32) -> Link {
        Link { ctx, disk, stem, shared_bytes, function: OnceLock::new() }
    }

    /// The loaded build, loaded on the first ask (`None`: the cubin is gone or does not load: the launches run the whole-program build).
    pub(crate) fn get(&self) -> Option<&LoadedFunction> {
        self.function
            .get_or_init(|| {
                let linked = self.disk.load_blob(&self.stem, CUBIN_MAGIC).and_then(|cubin| crate::jit::load(&self.ctx, &cubin, "main").ok()).filter(|linked| linked.allow_dynamic_shared(self.shared_bytes).is_ok());
                if linked.is_some() {
                    self.disk.note_kernel_loaded();
                }
                linked
            })
            .as_ref()
    }
}

/// What a launch of a kernel with a table needs: the link's build where some class takes it, the table, the resident workgroups of a wave,
/// and the shapes of the launches of classes not timed yet.
#[derive(Debug)]
pub(crate) struct Pick {
    pub(crate) linked: Option<Link>,
    pub(crate) table: Table,
    pub(crate) per_wave: u32,
    pub(crate) log: ShapeLog,
}

impl Pick {
    /// The function of the launch on `grid` with the uniform `bytes` (`k` its third word): the link's build where the table says so,
    /// else `None` (the whole-program build). A launch of a class not timed yet notes its shape. No lock, no allocation.
    #[inline]
    pub(crate) fn function(&self, grid: [u32; 3], size: [u32; 3], bytes: &[u8]) -> Option<&LoadedFunction> {
        let k = bytes.get(8..12).map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        let class = class(grid[0].saturating_mul(grid[1]).saturating_mul(grid[2]), self.per_wave, k);
        let bit = 1u16 << class;
        if self.table.timed & bit == 0 {
            self.log.note(class, grid, size, bytes);
            return None;
        }
        if self.table.linked & bit != 0 { self.linked.as_ref().and_then(Link::get) } else { None }
    }
}

/// One launch of a product kernel: its class, its grid, its invocations and the words of its uniform (see `gemm_copy::UNIFORM_BYTES`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Shape {
    class: u32,
    grid: [u32; 3],
    size: [u32; 3],
    uniform: [u32; 12],
}

/// The first launches of the classes a kernel's table does not know: one shape per class, of the first [`NOTED_LAUNCHES`] such launches.
#[derive(Debug, Default)]
pub(crate) struct ShapeLog {
    noted: AtomicU32,
    shapes: Mutex<Vec<Shape>>,
}

/// Launches of a kernel whose shapes are noted (after them a launch costs one load).
const NOTED_LAUNCHES: u32 = 16;
/// Classes timed per kernel and process (the rest are timed by a later one).
const MAX_CLASSES: usize = 4;

impl ShapeLog {
    #[inline]
    fn note(&self, class: u32, grid: [u32; 3], size: [u32; 3], bytes: &[u8]) {
        if self.noted.load(Ordering::Relaxed) >= NOTED_LAUNCHES {
            return;
        }
        self.note_slow(class, grid, size, bytes);
    }

    #[cold]
    #[inline(never)]
    fn note_slow(&self, class: u32, grid: [u32; 3], size: [u32; 3], bytes: &[u8]) {
        self.noted.fetch_add(1, Ordering::Relaxed);
        let mut uniform = [0u32; 12];
        for (word, chunk) in uniform.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*chunk);
        }
        let mut shapes = self.shapes.lock().unwrap_or_else(PoisonError::into_inner);
        if shapes.len() < MAX_CLASSES && !shapes.iter().any(|shape| shape.class == class) {
            shapes.push(Shape { class, grid, size, uniform });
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
/// Milliseconds of timing a class takes at most (fewer samples of longer launches), and the longest launch timed at all (a class of
/// longer ones keeps the whole-program build: three rounds of them would take most of the exit's budget).
const CLASS_MS: f32 = 6.0;
const LONGEST_MS: f32 = 2.0;
/// Bytes of operands made per second for a timing (generated on the host and copied), for the estimate of what a class costs.
const FILL_BYTES_PER_S: f64 = 2e9;
/// The most multiply-adds (twice) of a product timed at exit: about 1 ms on an RTX 3090 and 2.5 ms on an RTX 3080 Laptop.
const LONGEST_FLOP: f64 = 4e10;
/// How much faster the link's build must be to be taken in a class.
const LINK_MARGIN: f64 = 0.99;

/// `table` with the classes `log` noted timed: the link's build (`linked`) against the whole-program one (`whole`) on the shape noted of
/// each, and the times' ratios (link over whole-program) by class. A class whose timing fails stays untimed.
pub(crate) fn time_classes(ctx: &Arc<CudaContext>, bench: &GemmBench, log: &ShapeLog, linked: &LoadedFunction, whole: &LoadedFunction, mut table: Table, deadline: Instant) -> (Table, Vec<(u32, f64)>) {
    let mut ratios = Vec::new();
    let shapes = log.shapes();
    if shapes.is_empty() || ctx.bind_to_thread().is_err() {
        return (table, ratios);
    }
    for function in [linked, whole] {
        if function.allow_dynamic_shared(bench.shared_bytes).is_err() {
            return (table, ratios);
        }
    }
    let Ok(stream) = ctx.new_stream() else { return (table, ratios) };
    for shape in &shapes {
        let [m, n, k, ..] = shape.uniform.map(u64::from);
        let bit = 1u16 << shape.class;
        // A product too big to time at exit keeps the whole-program build, untimed.
        if 2.0 * (m * n * k) as f64 > LONGEST_FLOP {
            table.timed |= bit;
            table.linked &= !bit;
            continue;
        }
        // What timing the class costs at most: its buffers (filled from the host) and its launches.
        let bytes = (m * k + k * n) * u64::from(bench.elem) + u64::from(shape.grid[2].max(1)) * m * n * u64::from(bench.out);
        let cost = std::time::Duration::from_secs_f64(bytes as f64 / FILL_BYTES_PER_S + f64::from(CLASS_MS + 2.0 * LONGEST_MS) / 1e3);
        if Instant::now() + cost > deadline {
            continue;
        }
        let Some(ratio) = time_shape(ctx, &stream, bench, shape, linked, whole) else { continue };
        table.timed |= bit;
        if ratio < LINK_MARGIN {
            table.linked |= bit;
        } else {
            table.linked &= !bit;
        }
        ratios.push((shape.class, ratio));
    }
    (table, ratios)
}

/// The ratio of the times of `linked` and `whole` on `shape` (medians of up to [`ROUNDS`] samples of [`PER_SAMPLE`] launches, fewer where
/// launches are long, within [`CLASS_MS`]); 1 (no difference: the whole-program build stays) for launches too long to time at exit.
fn time_shape(ctx: &Arc<CudaContext>, stream: &Arc<cudarc::driver::CudaStream>, bench: &GemmBench, shape: &Shape, linked: &LoadedFunction, whole: &LoadedFunction) -> Option<f64> {
    let problem = Problem::new(bench, shape).ok()?;
    let time = |function: &LoadedFunction, launches: u32| -> Result<f32, DriverError> {
        let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        start.record(stream)?;
        for _ in 0..launches {
            problem.launch(bench, function, stream.cu_stream())?;
        }
        end.record(stream)?;
        end.synchronize()?;
        start.elapsed_ms(&end)
    };
    // The first launch of each build warms it and says how long a launch is.
    let first = time(whole, 1).ok()?.max(time(linked, 1).ok()?);
    if first > LONGEST_MS {
        return Some(1.0);
    }
    for _ in 1..WARM {
        problem.launch(bench, linked, stream.cu_stream()).ok()?;
        problem.launch(bench, whole, stream.cu_stream()).ok()?;
    }
    let per_sample = if first * (2 * ROUNDS * PER_SAMPLE) as f32 <= CLASS_MS { PER_SAMPLE } else { 1 };
    let rounds = ((CLASS_MS / (first * 2.0 * per_sample as f32)) as u32).clamp(3, ROUNDS);
    let time = |function: &LoadedFunction| time(function, per_sample);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for round in 0..rounds {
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
    (a > 0.0 && b > 0.0).then_some(a / b)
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
                    // A pattern of 4096 words, repeated (made once per buffer: the timing must not cost the exit more than it measures).
                    let mut state = 0x9E37_79B9_7F4A_7C15u64;
                    let pattern: Vec<u32> = (0..4096)
                        .map(|_| {
                            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                            let x = (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                            if bench.elem == 2 { u32::from(half_bits(x)) | u32::from(half_bits(-x)) << 16 } else { x.to_bits() }
                        })
                        .collect();
                    let words: Vec<u32> = pattern.iter().copied().cycle().take(bytes / 4).collect();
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
