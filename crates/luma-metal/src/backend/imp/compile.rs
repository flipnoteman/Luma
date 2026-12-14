//! Compiling kernels: KIR to MSL to a pipeline, through the binary archive and the in-memory cache.

use std::borrow::Cow;

use luma_core::kir::KernelModule;
use luma_core::{BackendError, BindingKind, KernelTrust};
use objc2::rc::autoreleasepool;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{MTLCompileOptions, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLPipelineOption};

use super::index::{IndexRecord, MSL_MAGIC, msl_stem};
use super::{MetalKernel, MetalSharedDevice, MtlPipeline, lock};
use crate::codegen::emit_with_workgroup_init;
use luma_core::TuningProfile;

/// The checks of a module that need no compiling.
pub(super) fn check_module(module: &KernelModule, used: Option<&[bool]>, label: &str) -> Result<(), BackendError> {
    if let Some(mask) = used
        && mask.len() != module.bindings.len()
    {
        return Err(BackendError::KernelBinding(format!("the used-binding mask has {} entries for {} bindings", mask.len(), module.bindings.len())));
    }
    if module.bindings.iter().any(|b| matches!(b.kind, BindingKind::Texture2d | BindingKind::Sampler)) {
        return Err(BackendError::Unsupported(format!("kernel `{label}` reads a texture; the Metal backend has no textures")));
    }
    Ok(())
}

impl MetalSharedDevice {
    /// Compiles `module`, keeping its MSL in the kernel cache so a later process can load the kernel by name.
    pub(super) fn compile_msl_module(&self, module: &KernelModule, used: Option<&[bool]>, label: &str, trust: KernelTrust) -> Result<MetalKernel, BackendError> {
        check_module(module, used, label)?;
        let checked = if trust.checks_bounds() { luma_core::kir::opt::with_bounds_checks(module) } else { Cow::Borrowed(module) };
        let optimized = luma_core::kir::optimize_for_target(&checked, false);
        let msl = emit_with_workgroup_init(&optimized, used, trust.zero_workgroup_memory());
        let array_lengths: Vec<(u32, u32)> = msl.array_lengths.iter().map(|&binding| (binding, checked.bindings.get(binding as usize).and_then(|b| b.element_stride).unwrap_or(1))).collect();
        let fast_math = !optimized.uses_exact_f32;
        let invocations: u64 = optimized.workgroup_size.iter().map(|&x| u64::from(x.max(1))).product();
        let pipeline = self.pipeline_for(&msl.source, &msl.entry_name, fast_math, invocations, label)?;
        let stem = msl_stem(fast_math, &msl.source);
        // The cache is checked, not trusted to keep what this process stored: a pruned file is written again.
        let kept = self.kernels.has_blob(&stem) || self.kernels.store_blob(&stem, MSL_MAGIC, msl.source.as_bytes());
        let index = kept.then(|| IndexRecord { fast_math, abi: msl.abi, has_textures: false, workgroup: optimized.workgroup_size, entry: msl.entry_name.clone(), array_lengths: array_lengths.clone(), msl_stem: stem }.encode());
        Ok(MetalKernel { pipeline, abi: msl.abi, array_lengths, index })
    }

    /// The kernel the record `record` names, made from the stored MSL without lowering anything.
    pub(super) fn load_msl_record(&self, record: &[u8]) -> Option<MetalKernel> {
        let decoded = IndexRecord::decode(record)?;
        let source = String::from_utf8(self.kernels.find_blob(&decoded.msl_stem, MSL_MAGIC).found()?).ok()?;
        let invocations: u64 = decoded.workgroup.iter().map(|&x| u64::from(x.max(1))).product();
        let pipeline = self.pipeline_for(&source, &decoded.entry, decoded.fast_math, invocations, "an indexed kernel").ok()?;
        Some(MetalKernel { pipeline, abi: decoded.abi, array_lengths: decoded.array_lengths, index: Some(record.to_vec()) })
    }

    /// The pipeline of the MSL `source`: one a backend of the process made already, else loaded from the binary archive, else compiled.
    pub(super) fn pipeline_for(&self, source: &str, entry: &str, fast_math: bool, invocations: u64, label: &str) -> Result<MtlPipeline, BackendError> {
        let invocations = u32::try_from(invocations).unwrap_or(u32::MAX);
        let key = (source.to_owned(), fast_math, invocations);
        let cached = lock(&self.pipelines).get(&key).cloned();
        let pipeline = match cached {
            Some(pipeline) => {
                // Made from the same binary as one in the archive: a load all the same.
                self.kernels.note_kernel_loaded();
                pipeline
            }
            None => {
                let pipeline = autoreleasepool(|_| self.build_pipeline(source, entry, fast_math, invocations, label))?;
                lock(&self.pipelines).insert(key, pipeline.clone());
                pipeline
            }
        };
        let limit = pipeline.maxTotalThreadsPerThreadgroup() as u64;
        if u64::from(invocations) > limit {
            return Err(BackendError::KernelWorkgroup(format!("kernel `{label}` runs {invocations} invocations per workgroup, the pipeline allows {limit}")));
        }
        Ok(pipeline)
    }

    fn build_pipeline(&self, source: &str, entry: &str, fast_math: bool, invocations: u32, label: &str) -> Result<MtlPipeline, BackendError> {
        let fail = |what: &str, message: String| BackendError::ShaderCompile(format!("kernel `{label}`: {what}: {message}"));
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(fast_math);
        let library = self.device.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options)).map_err(|e| fail("Metal library", e.localizedDescription().to_string()))?;
        let function = library.newFunctionWithName(&NSString::from_str(entry)).ok_or_else(|| fail("entry point", format!("`{entry}` is missing")))?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        descriptor.setMaxTotalThreadsPerThreadgroup(invocations.min(self.info.limits.max_workgroup_invocations).max(1) as usize);
        if invocations.is_multiple_of(32) && matches!(self.info.profile, TuningProfile::Apple) {
            // SAFETY: every dispatch of the kernel uses a threadgroup of exactly `invocations` threads, a multiple of the execution width.
            unsafe { descriptor.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true) };
        }
        let archive = lock(&self.archive).handle(&self.device, self.kernels.dir());
        if let Some(archive) = &archive {
            descriptor.setBinaryArchives(Some(&NSArray::from_retained_slice(std::slice::from_ref(archive))));
            if let Ok(pipeline) = self.device.newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, MTLPipelineOption::FailOnBinaryArchiveMiss, None) {
                self.kernels.note_kernel_loaded();
                return Ok(pipeline);
            }
        }
        let pipeline = self
            .kernels
            .timed_compile(|| self.device.newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, MTLPipelineOption::None, None))
            .map_err(|e| fail("pipeline", e.localizedDescription().to_string()))?;
        self.kernels.note_kernel_compiled();
        if archive.is_some() {
            lock(&self.archive).add(&descriptor);
        }
        Ok(pipeline)
    }
}
