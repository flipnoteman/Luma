//! The environment of the CUDA backend: the one place it is read.

use std::path::PathBuf;

/// What the process environment sets for the CUDA backend, read once when the device is opened.
#[derive(Debug, Default)]
pub(crate) struct CudaConfig {
    /// `LUMA_CUDA_DUMP`: a directory that receives the NVVM IR (`.ll`), the PTX (`.ptx`) and the label (`.label`) of every kernel the
    /// backend builds or loads from the cache, named like the cache entry.
    pub(crate) dump_dir: Option<PathBuf>,
}

impl CudaConfig {
    pub(crate) fn from_env() -> CudaConfig {
        CudaConfig { dump_dir: std::env::var_os("LUMA_CUDA_DUMP").filter(|v| !v.is_empty()).map(Into::into) }
    }
}
