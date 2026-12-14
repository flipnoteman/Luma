//! The matrix products of `MetalBackend` (`Backend::compile_gemm` and what advertises it): kernels of [`crate::gemm`] on the
//! `simdgroup_matrix` units of Apple GPUs.

use std::sync::Arc;

use luma_core::kir::KernelModule;
use luma_core::{BackendError, GemmOut, GemmSpec, GemmUnit, RawKernel, TuningProfile};
use objc2::rc::autoreleasepool;
use objc2_foundation::NSString;
use objc2_metal::{MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLibrary};

use crate::codegen::MslAbi;
use crate::gemm::{self, TILES_F32, TILES_HALF};

use super::{MetalBackend, MetalKernel, MetalSharedDevice, lock};

impl MetalSharedDevice {
    fn apple_silicon(&self) -> bool {
        self.info.profile == TuningProfile::Apple
    }

    /// Compiles the MSL `source` of a product (never in fast math: the matrix units must keep `NaN` and infinities exact).
    fn compile_gemm_msl(&self, source: String, group: [u32; 3], label: &str) -> Result<MetalKernel, BackendError> {
        let fail = |what: &str, message: String| BackendError::ShaderCompile(format!("matrix product `{label}`: {what}: {message}"));
        let key = (source, false);
        let cached = lock(&self.pipelines).get(&key).cloned();
        let pipeline = match cached {
            Some(pipeline) => pipeline,
            None => {
                let pipeline = autoreleasepool(|_| {
                    let options = MTLCompileOptions::new();
                    #[allow(deprecated)]
                    options.setFastMathEnabled(false);
                    let text = NSString::from_str(&key.0);
                    let library = self.device.newLibraryWithSource_options_error(&text, Some(&options)).map_err(|e| fail("Metal library", e.localizedDescription().to_string()))?;
                    let function = library.newFunctionWithName(&NSString::from_str("luma_main")).ok_or_else(|| fail("entry point", "`luma_main` is missing".into()))?;
                    self.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| fail("pipeline", e.localizedDescription().to_string()))
                })?;
                lock(&self.pipelines).insert(key, pipeline.clone());
                pipeline
            }
        };
        let threads = group.iter().map(|&x| u64::from(x)).product::<u64>();
        let limit = pipeline.maxTotalThreadsPerThreadgroup() as u64;
        if threads > limit {
            return Err(BackendError::KernelWorkgroup(format!("matrix product `{label}` runs {threads} threads per threadgroup, the pipeline allows {limit}")));
        }
        Ok(MetalKernel { pipeline, abi: MslAbi::Direct, array_lengths: Vec::new(), group: Some(group) })
    }
}

impl MetalBackend {
    pub(super) fn gemm_tiles_of(&self, unit: GemmUnit) -> &'static [(u32, u32)] {
        let shared = &self.shared;
        match unit {
            GemmUnit::Fma if shared.apple_silicon() => TILES_F32,
            GemmUnit::F16 | GemmUnit::F16Operands if shared.apple_silicon() => TILES_HALF,
            GemmUnit::Bf16 | GemmUnit::Bf16Operands if shared.apple8 => TILES_HALF,
            _ => &[],
        }
    }

    pub(super) fn gemm_enabled(&self) -> bool {
        self.shared.apple_silicon()
    }

    pub(super) fn compile_gemm_kernel(&self, spec: &GemmSpec, hook: Option<&Arc<KernelModule>>) -> Option<RawKernel> {
        let bf16 = matches!(spec.unit, GemmUnit::Bf16 | GemmUnit::Bf16Operands) || spec.out == GemmOut::Bf16;
        if !self.shared.apple_silicon() || (bf16 && !self.shared.apple8) || !self.gemm_tiles_of(spec.unit).contains(&(spec.rows, spec.cols)) {
            return None;
        }
        if spec.hook.is_some() != hook.is_some() {
            return None;
        }
        // The text is generated on the worker too: a failure arrives at the first resolve.
        let shared = Arc::clone(&self.shared);
        let spec = *spec;
        let hook = hook.cloned();
        gemm::Config::of(&spec)?;
        Some(RawKernel::spawn(move || {
            let label = format!("{spec:?}");
            let (source, group) = gemm::generate(&spec, hook.as_deref()).map_err(|e| BackendError::ShaderCompile(format!("matrix product `{label}`: {e}")))?;
            shared.compile_gemm_msl(source, group, &label).inspect_err(|error| log::warn!("luma-metal: the matrix product {spec:?} did not compile: {error}"))
        }))
    }
}
