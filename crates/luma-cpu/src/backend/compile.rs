//! Compiling a kernel for the CPU: the cache key and revision, the native code and the workgroup geometry.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use luma_core::{
    BackendError,
    CompiledKernel,
    DiskCache,
    Dispatch,
};
use luma_core::hal::cache;
use luma_core::kir::KernelModule;

use crate::fission;
use crate::codegen::CompiledCpuKernel;
use crate::exec::{CostHint, ExecBlob};
use crate::gemm::{NativeBatchedMatmul, NativeMatmul};
use crate::solve::NativeLineSolve;

use super::{CpuKernel, raw};

/// Revision of the code this crate generates and the tables that code calls through: a hash of
/// the sources of the code generator, the ABI (the layout of the math table the machine code
/// indexes), the packet math routines, the planner and the runtime, so that a blob written by a
/// build that differs in any of them is never loaded.
pub(super) fn code_revision() -> u64 {
    static REVISION: OnceLock<u64> = OnceLock::new();
    *REVISION.get_or_init(|| {
        let mut sources = crate::codegen::SOURCES.to_vec();
        sources.extend([
            include_str!("../abi.rs"),
            include_str!("../vecmath.rs"),
            include_str!("../fission.rs"),
            include_str!("../exec.rs"),
            include_str!("../exec/buffer.rs"),
            include_str!("../exec/pool.rs"),
            include_str!("../gemm.rs"),
            include_str!("../solve.rs"),
            include_str!("../backend.rs"),
            include_str!("compile.rs"),
            include_str!("launch.rs"),
            include_str!("device.rs"),
        ]);
        cache::source_revision(&sources)
    })
}

/// The file name of the compiled blob of the optimized kernel `kir` (its text) under `revision`.
pub(super) fn cache_stem(kir: &str, used: Option<&[bool]>, zero_workgroup_memory: bool, revision: u64) -> String {
    let identity = format!(
        "{kir}\n{used:?}\n{zero_workgroup_memory}\n{}\n{}\n{revision:016x}",
        crate::codegen::host_isa_key(),
        crate::codegen::REVISION
    );
    format!("cpu-{:016x}", cache::fnv1a(identity.as_bytes()))
}

/// Plans, compiles (or loads from the disk cache) the kernel of a checked `module`; runs on the
/// calling thread, which may be a compile worker.
pub(super) fn compile_native(
    disk: &DiskCache,
    max_shared_bytes: u32,
    module: &KernelModule,
    used: Option<&[bool]>,
    label: &str,
    trust: luma_core::KernelTrust,
) -> Result<CompiledCpuKernel, BackendError> {
    let checked = if trust.checks_bounds() {
        luma_core::kir::opt::with_bounds_checks(module)
    } else {
        Cow::Borrowed(module)
    };
    let optimized = luma_core::kir::optimize_for_target(&checked, true);
    let plan = fission::plan(&optimized, used, trust.zero_workgroup_memory());
    if plan.shared_bytes > max_shared_bytes {
        return Err(BackendError::KernelWorkgroup(format!(
            "kernel `{label}` uses {} bytes of workgroup memory, the device allows {}",
            plan.shared_bytes, max_shared_bytes
        )));
    }
    let stem = cache_stem(&format!("{optimized:?}"), used, trust.zero_workgroup_memory(), code_revision());
    if let Some(bytes) = disk.load_blob(&stem, cache::CPU_MAGIC)
        && let Ok(blob) = ExecBlob::new(&bytes)
    {
        disk.note_kernel_loaded();
        return Ok(CompiledCpuKernel { exec: Arc::new(blob), plan, cost: CostHint::default() });
    }
    disk.note_kernel_compiled();
    let (compiled, bytes) =
        crate::codegen::compile(&optimized, used, trust.zero_workgroup_memory()).map_err(|e| match e {
            BackendError::ShaderCompile(m) => {
                BackendError::ShaderCompile(format!("kernel `{label}`: {m}"))
            }
            other => other,
        })?;
    disk.store_blob(&stem, cache::CPU_MAGIC, &bytes);
    Ok(compiled)
}

/// The kernel behind `kernel`, waiting for its compilation: a compile error is reported as is.
pub(super) fn native(kernel: &CompiledKernel) -> Result<CpuKernel<'_>, BackendError> {
    // One wait: a launch of a native product used to wait four times and build (and drop) a message per failed type.
    let any = kernel.raw.resolve_any()?;
    if let Some(compiled) = any.downcast_ref::<CompiledCpuKernel>() {
        return Ok(CpuKernel::Compiled(compiled));
    }
    if let Some(solve) = any.downcast_ref::<NativeLineSolve>() {
        return Ok(CpuKernel::LineSolve(solve));
    }
    if let Some(product) = any.downcast_ref::<NativeBatchedMatmul>() {
        return Ok(CpuKernel::BatchedMatmul(product));
    }
    any.downcast_ref::<NativeMatmul>().map(CpuKernel::Matmul).ok_or_else(|| BackendError::Unsupported("the kernel belongs to another backend".into()))
}

pub(super) fn invalid(what: &str) -> BackendError {
    BackendError::Unsupported(what.into())
}

/// The workgroup counts of a dispatch, read from its buffer when indirect.
pub(super) fn workgroups_of(dispatch: Dispatch<'_>) -> Result<[u32; 3], BackendError> {
    match dispatch {
        Dispatch::Direct(workgroups) => Ok(workgroups),
        Dispatch::Indirect { buffer, offset, .. } => {
            let end = offset
                .checked_add(12)
                .filter(|&end| end <= buffer.size())
                .ok_or_else(|| invalid("indirect dispatch arguments lie outside their buffer"))?;
            let buf = raw(buffer)?;
            // SAFETY: `end <= buffer.size() <= buf.len()`; execution is synchronous so nothing writes concurrently.
            let bytes = unsafe { buf.as_slice(end as usize) };
            let word = |i: usize| {
                let at = offset as usize + 4 * i;
                u32::from_ne_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
            };
            Ok([word(0), word(1), word(2)])
        }
    }
}
