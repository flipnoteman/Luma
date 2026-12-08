//! Runtime `Backend` implementation for `luma-cpu`.
//!
//! Buffers are 64-byte-aligned host allocations and launches run synchronously on the
//! [`WorkgroupPool`], so there is no batch to flush and nothing to wait for.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use luma_core::hal::cache;
use luma_core::kir::KernelModule;
use luma_core::{
    Backend, BackendError, BackendKind, Buffer, BufferUsage, CompiledKernel,
    CostModel, DeviceInfo, DeviceLimits, DiskCache, Dispatch, ExecGraph, Features, FreeUploads, TuningProfile,
};

use crate::codegen::CompiledCpuKernel;
use crate::exec::{AlignedBuf, WorkgroupPool};
use crate::gemm::{NativeBatchedMatmul, NativeMatmul};
use crate::solve::NativeLineSolve;

#[cfg(test)]
mod cache_tests;
mod compile;
mod device;
mod launch;
#[cfg(test)]
mod tests;

use self::compile::code_revision;

/// Most idle bytes of recycled mappable storage kept for reuse.
const MAPPABLE_CAP: u64 = 256 << 20;
const MAPPABLE_STORAGE_USAGE: BufferUsage = BufferUsage::STORAGE
    .union(BufferUsage::COPY_SRC)
    .union(BufferUsage::COPY_DST)
    .union(BufferUsage::MAP_WRITE);

/// Locks `mutex`, ignoring poisoning: every guarded value stays consistent if a holder panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn raw(buffer: &Buffer) -> Result<&AlignedBuf, BackendError> {
    buffer
        .downcast_ref::<AlignedBuf>()
        .ok_or_else(|| BackendError::Unsupported("the buffer belongs to another backend".into()))
}

struct CpuShared {
    pool: Arc<WorkgroupPool>,
    info: DeviceInfo,
    disk: Arc<DiskCache>,
    /// The compiled kernels' part of `disk`: a directory of this code revision (see `DiskCache::kernels`).
    kernels: Arc<DiskCache>,
    cost: Arc<OnceLock<CostModel>>,
}

static SHARED: LazyLock<CpuShared> = LazyLock::new(|| {
    let pool = Arc::clone(WorkgroupPool::global());
    let info = DeviceInfo {
        backend: BackendKind::Cpu,
        name: format!(
            "CPU ({}, {} threads)",
            std::env::consts::ARCH,
            pool.threads()
        ),
        cpu: true,
        zero_copy: true,
        profile: TuningProfile::Cpu,
        features: Features::TIMESTAMP_QUERY
            | Features::SUBGROUP
            | Features::SHADER_F16
            | Features::SHADER_F64,
        subgroup_size: Some((4, 4)),
        memory_bytes: None,
        ieee_f32_intrinsics: true,
        hardware_fma: Some(true),
        limits: DeviceLimits {
            max_buffer_bytes: (1u64 << 31) & !3,
            max_storage_buffers: 256,
            max_uniform_bytes: 65536,
            uniform_align: 16,
            max_dynamic_uniforms: u32::MAX,
            max_workgroups_per_dim: 65535,
            max_workgroup_size: [1024, 1024, 64],
            max_workgroup_invocations: 1024,
            max_workgroup_storage_bytes: 65536,
        },
        compute_units: Some(pool.threads() as u32),
        threads_per_unit: None,
    };
    let key = format!(
        "cpu-{:016x}",
        cache::fnv1a(crate::codegen::host_isa_key().as_bytes())
    );
    let disk = DiskCache::open(cache::directory(), key);
    let kernels = disk.kernels("cpu", code_revision());
    CpuShared {
        pool,
        info,
        disk,
        kernels,
        cost: Arc::new(OnceLock::new()),
    }
});

/// The native CPU backend.
type ProfileSamples = Vec<(Arc<str>, Duration)>;

pub struct CpuBackend {
    info: DeviceInfo,
    disk: Arc<DiskCache>,
    kernels: Arc<DiskCache>,
    cost: Arc<OnceLock<CostModel>>,
    pool: Arc<WorkgroupPool>,
    dispatches: AtomicU32,
    mappable: Mutex<FreeUploads>,
    profiler: Mutex<Option<ProfileSamples>>,
    /// Whether `armed_tag` names the next launch, which `Backend::time_next_launch` asked to time.
    armed: AtomicBool,
    armed_tag: AtomicU64,
    /// Finished timings of armed launches, taken by `Backend::drain_launch_times`.
    launch_times: Mutex<Vec<(u64, Duration)>>,
}

impl fmt::Debug for CpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuBackend")
            .field("name", &self.info.name)
            .finish()
    }
}

/// Opens the native CPU backend.
pub fn open() -> Result<Box<dyn Backend>, BackendError> {
    let shared = &*SHARED;
    Ok(Box::new(CpuBackend {
        info: shared.info.clone(),
        disk: Arc::clone(&shared.disk),
        kernels: Arc::clone(&shared.kernels),
        cost: Arc::clone(&shared.cost),
        pool: Arc::clone(&shared.pool),
        dispatches: AtomicU32::new(0),
        mappable: Mutex::new(FreeUploads::new(MAPPABLE_CAP)),
        profiler: Mutex::new(None),
        armed: AtomicBool::new(false),
        armed_tag: AtomicU64::new(0),
        launch_times: Mutex::new(Vec::new()),
    }))
}

/// Alignment of the offset of a bound storage range.
const STORAGE_OFFSET_ALIGN: u64 = 16;

/// One argument of a captured launch, owned.
#[derive(Debug)]
enum GraphArg {
    Storage {
        buffer: Buffer,
        bytes: u64,
        writable: bool,
    },
    Uniform(Box<[u8]>),
}

/// The workgroups of a captured launch; an indirect one reads its counts when the graph runs.
#[derive(Debug)]
enum CapturedDispatch {
    Direct([u32; 3]),
    Indirect {
        buffer: Buffer,
        offset: u64,
        max_workgroups: [u32; 3],
    },
}

impl CapturedDispatch {
    fn dispatch(&self) -> Dispatch<'_> {
        match self {
            CapturedDispatch::Direct(workgroups) => Dispatch::Direct(*workgroups),
            CapturedDispatch::Indirect {
                buffer,
                offset,
                max_workgroups,
            } => Dispatch::Indirect {
                buffer,
                offset: *offset,
                max_workgroups: *max_workgroups,
            },
        }
    }
}

#[derive(Debug)]
struct CapturedCpuLaunch {
    kernel: CompiledKernel,
    dispatch: CapturedDispatch,
    size: [u32; 3],
    args: Vec<GraphArg>,
}

#[derive(Debug)]
struct CpuExecGraph {
    launches: Vec<CapturedCpuLaunch>,
}

impl ExecGraph for CpuExecGraph {}

/// What a launched kernel runs: compiled shader code or a native solve.
enum CpuKernel<'a> {
    Compiled(&'a CompiledCpuKernel),
    LineSolve(&'a NativeLineSolve),
    Matmul(&'a NativeMatmul),
    BatchedMatmul(&'a NativeBatchedMatmul),
}

impl CpuBackend {
    /// The mask and workgroup size checks of a kernel, which fail before any compiling.
    fn check_module(&self, module: &KernelModule, used: Option<&[bool]>, label: &str) -> Result<(), BackendError> {
        if let Some(mask) = used
            && mask.len() != module.bindings.len()
        {
            return Err(BackendError::KernelBinding(format!(
                "kernel `{label}`: the used mask has {} entries for {} bindings",
                mask.len(),
                module.bindings.len()
            )));
        }
        if module.bindings.iter().any(|b| matches!(b.kind, luma_core::BindingKind::Texture2d | luma_core::BindingKind::Sampler)) {
            return Err(BackendError::Unsupported(format!("kernel `{label}` reads a texture; the CPU backend has no textures")));
        }
        let limits = &self.info.limits;
        let invocations: u64 = module
            .workgroup_size
            .iter()
            .map(|&x| u64::from(x.max(1)))
            .product();
        let too_wide = module
            .workgroup_size
            .iter()
            .zip(limits.max_workgroup_size)
            .any(|(&x, max)| x > max);
        if too_wide || invocations > u64::from(limits.max_workgroup_invocations) {
            return Err(BackendError::KernelWorkgroup(format!(
                "kernel `{label}` has workgroup size {:?} ({invocations} invocations), the device allows {:?} and {} invocations",
                module.workgroup_size, limits.max_workgroup_size, limits.max_workgroup_invocations
            )));
        }
        Ok(())
    }
}
