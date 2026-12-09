//! The CUDA backend of luma: NVVM IR code generation for the kernel IR (compiled with the NVIDIA
//! driver's NVVM, linking NVIDIA's libdevice)
//! and a [`Backend`] that runs on one ordered compute stream (a second stream carries the HAL's
//! transfer lane) and replays CUDA graphs.
//!
//! Licence: luma's code is MIT OR Apache-2.0. The embedded `vendor/libdevice.10.bc` (NVIDIA's
//! libdevice) is redistributed under the NVIDIA CUDA Toolkit EULA, `vendor/NVIDIA-CUDA-EULA.txt`.

#![warn(missing_docs)]

#[macro_use]
mod ptx;
pub mod backend;
pub mod codegen;
mod config;
mod gemm_copy;
mod gemm_pick;
mod jit;
mod markers;
#[cfg(test)]
mod scope_tests;
mod nvvm;
mod ptxjit;
mod sgemm;
mod tensor;
mod tensor16;

pub use backend::CudaBackend;

use luma_core::{Backend, BackendError};

/// Opens the first CUDA device (taking the process-wide shared one when another context holds
/// it) and returns the backend running on it. `Err(NoAdapter)` without an NVIDIA driver, a usable
/// driver NVVM or device.
pub fn open() -> Result<Box<dyn Backend>, BackendError> {
    CudaBackend::new().map(|backend| Box::new(backend) as Box<dyn Backend>)
}
