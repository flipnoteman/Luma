//! Compiled kernels and the resources of a batch or a graph.

use super::*;

/// A compiled kernel.
#[derive(Debug)]
pub(super) struct CudaKernel {
    pub(super) func: crate::jit::LoadedFunction,
    /// The link's build of a plain product kernel and the table of the classes of launches it runs (see `gemm_pick`); `func` is the
    /// whole-program build then.
    pub(super) pick: Option<Arc<crate::gemm_pick::Pick>>,
    /// The stem of the cache file `func` was loaded from, for a kernel of one whole function (the structural index names it; see
    /// [`CudaBackend::index_record`]).
    pub(super) stem: Option<String>,
    /// Whether the kernel is a plain matrix product made from its spec ([`Backend::compile_gemm`] without a hook): the structural index
    /// keeps nothing of it but that (see [`luma_core::hal::kidx::NATIVE_RECORD`]); the product is made from the spec again.
    pub(super) native: bool,
    pub(super) workgroup: [u32; 3],
    /// Dynamic shared memory of a workgroup.
    pub(super) shared_bytes: u32,
    pub(super) param_abis: Vec<CudaArgAbi>,
    /// The bindings whose length is passed, and the element stride dividing their bound bytes.
    pub(super) array_lengths: Vec<u32>,
    pub(super) strides: Vec<u32>,
}

impl NativeKernel for CudaKernel {}

impl CudaKernel {
    /// The function a launch on `grid` with `args` runs: the link's build of a plain product kernel for a class of launches its table gives
    /// to it, else `func` (see `gemm_pick`). One read of the table, no lock or allocation, but for the load of the link's build by the first launch of a class that runs it.
    #[inline]
    pub(super) fn function(&self, grid: [u32; 3], size: [u32; 3], args: &[RawArg<'_>]) -> sys::CUfunction {
        if let Some(pick) = &self.pick
            && let Some(RawArg::Uniform(bytes)) = args.last()
            && let Some(linked) = pick.function(grid, size, bytes)
        {
            return linked.cu_function();
        }
        self.func.cu_function()
    }
}

/// What a graph keeps alive: everything its kernel nodes read, write or run.
#[derive(Debug)]
pub(super) struct GraphRes {
    pub(super) buffers: Vec<Buffer>,
    pub(super) kernels: Vec<RawKernel>,
    /// Device copy of the uniforms too large to pass by value; held until the graph is dropped, never read.
    pub(super) _scratch: Option<CudaBuffer>,
    /// Size of `_scratch`.
    pub(super) scratch_bytes: u64,
}

pub(super) struct GraphCell(pub(super) CudaGraph);

// SAFETY: a `CudaGraph` must not be used from two threads at once; every access goes through the
// `Mutex` in `CudaExecGraph`, and the graph is only used with its own context, which is bound
// first.
unsafe impl Send for GraphCell {}

impl fmt::Debug for GraphCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CudaGraph")
    }
}

/// A captured sequence of launches.
#[derive(Debug)]
pub(super) struct CudaExecGraph {
    pub(super) exec: Mutex<GraphCell>,
    pub(super) res: Arc<GraphRes>,
    pub(super) ctx: Arc<CudaContext>,
}

impl ExecGraph for CudaExecGraph {
    fn device_bytes(&self) -> u64 {
        self.res.scratch_bytes
    }
}

impl Drop for CudaExecGraph {
    fn drop(&mut self) {
        // The graph's own drop calls the driver; it needs the context current. An executing
        // graph is released by the driver once it completes.
        let _ = bind_raw(&self.ctx);
    }
}

/// Resources of the work since a flush.
#[derive(Default)]
pub(super) struct Held {
    pub(super) buffers: Vec<Buffer>,
    pub(super) kernels: Vec<RawKernel>,
    pub(super) pinned: Vec<Pinned>,
    pub(super) scratch: Vec<CudaBuffer>,
    pub(super) graphs: Vec<Arc<GraphRes>>,
}
