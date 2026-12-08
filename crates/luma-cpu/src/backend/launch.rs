//! The launch machinery of `CpuBackend`: dispatching kernels and captured graphs on the workgroup pool.

use std::sync::Arc;
use std::time::{Duration, Instant};

use luma_core::{
    BackendError,
    CompiledKernel,
    RawArg,
};

use super::{CpuBackend, CpuKernel, lock, raw, STORAGE_OFFSET_ALIGN};
use super::compile::{invalid, native};

impl CpuBackend {
    /// Runs one launch synchronously; returns the elapsed time.
    pub(super) fn run(
        &self,
        kernel: &CompiledKernel,
        workgroups: [u32; 3],
        size: [u32; 3],
        args: &[RawArg<'_>],
    ) -> Result<Duration, BackendError> {
        kernel.check_count(args.len())?;
        kernel.check_kinds(args)?;
        kernel.check_offsets(args, STORAGE_OFFSET_ALIGN)?;
        let native = native(kernel)?;
        if workgroups.contains(&0) {
            return Ok(Duration::ZERO);
        }
        // Uniforms are copied into 16-byte-aligned storage padded to the declared type size.
        let mut sizes = Vec::new();
        for ((_, arg), info) in kernel.bound(args).zip(&kernel.bindings) {
            if let RawArg::Uniform(bytes) = arg {
                let min = info.min_size.map_or(0, |m| m as usize);
                sizes.push(bytes.len().max(min).max(16).next_multiple_of(16));
            }
        }
        let mut store = vec![0u128; sizes.iter().sum::<usize>() / 16];
        let store_ptr = store.as_mut_ptr().cast::<u8>();
        let mut bindings: Vec<*mut u8> = Vec::with_capacity(kernel.bindings.len());
        let mut binding_bytes: Vec<u64> = Vec::with_capacity(kernel.bindings.len());
        let (mut next_uniform, mut offset) = (0, 0);
        for (_, arg) in kernel.bound(args) {
            match arg {
                RawArg::Storage { buffer, bytes, .. } => {
                    // SAFETY: `check_offsets` kept `offset + bytes` within the buffer.
                    bindings.push(unsafe { raw(buffer)?.as_ptr().add(buffer.offset() as usize) });
                    binding_bytes.push(*bytes);
                }
                RawArg::Uniform(bytes) => {
                    // SAFETY: `offset + sizes[next_uniform]` stays within `store`, which holds the sum of all sizes.
                    let dst = unsafe { store_ptr.add(offset) };
                    // SAFETY: the destination region holds at least `bytes.len()` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
                    bindings.push(dst);
                    binding_bytes.push(sizes[next_uniform] as u64);
                    offset += sizes[next_uniform];
                    next_uniform += 1;
                }
            }
        }
        let compiled = match native {
            CpuKernel::Compiled(compiled) => compiled,
            CpuKernel::Matmul(product) => {
                let uniform = bindings.last().ok_or_else(|| invalid("a matrix product without its uniform"))?;
                // The uniform's storage is 16-byte aligned and padded to what the launch passed (see `sizes`): the words need 32 bytes.
                if binding_bytes.last().is_none_or(|&bytes| bytes < 4 * crate::gemm::UNIFORM_WORDS as u64) {
                    return Err(invalid("a matrix product's uniform of fewer than eight words"));
                }
                // SAFETY: just checked: the storage holds the eight words.
                let words = unsafe { uniform.cast::<[u32; crate::gemm::UNIFORM_WORDS]>().read() };
                product.validate(&binding_bytes, words, workgroups)?;
                if product.cost.unlearned() {
                    product.cost.set_prior(product.prior_ns(words));
                }
                let start = Instant::now();
                self.pool.dispatch_native(
                    product.func,
                    std::ptr::from_ref(product).cast(),
                    size,
                    workgroups,
                    &bindings,
                    &binding_bytes,
                    &[],
                    0,
                    0,
                    false,
                    &product.cost,
                );
                drop(store);
                return Ok(start.elapsed());
            }
            CpuKernel::BatchedMatmul(product) => {
                let uniform = bindings.last().ok_or_else(|| invalid("a batched matrix product without its uniform"))?;
                // SAFETY: the uniform's storage is 16-byte aligned and at least 32 bytes (the shader's `Params`).
                let words = unsafe { uniform.cast::<[u32; 8]>().read() };
                product.validate(&binding_bytes, words, workgroups)?;
                let start = Instant::now();
                self.pool.dispatch_native(
                    product.func,
                    std::ptr::from_ref(product).cast(),
                    size,
                    workgroups,
                    &bindings,
                    &binding_bytes,
                    &[],
                    0,
                    0,
                    false,
                    &product.cost,
                );
                drop(store);
                return Ok(start.elapsed());
            }
            CpuKernel::LineSolve(solve) => {
                let uniform = bindings.last().ok_or_else(|| invalid("a line solve without its uniform"))?;
                // SAFETY: the uniform's storage is 16-byte aligned and at least 16 bytes.
                let words = unsafe { uniform.cast::<[u32; 3]>().read() };
                solve.validate(&binding_bytes, words)?;
                let start = Instant::now();
                self.pool.dispatch_native(
                    solve.func,
                    std::ptr::from_ref(solve).cast(),
                    size,
                    workgroups,
                    &bindings,
                    &binding_bytes,
                    &[],
                    0,
                    0,
                    false,
                    &solve.cost,
                );
                drop(store);
                return Ok(start.elapsed());
            }
        };
        let lengths: Vec<u32> = compiled
            .plan
            .array_lengths
            .iter()
            .map(|&(binding, stride)| match args.get(binding as usize) {
                Some(RawArg::Storage { bytes, .. }) => {
                    u32::try_from(bytes / u64::from(stride.max(1))).unwrap_or(u32::MAX)
                }
                _ => 0,
            })
            .collect();
        let start = Instant::now();
        self.pool.dispatch(
            compiled.exec.as_fn(),
            size,
            workgroups,
            &bindings,
            &binding_bytes,
            &lengths,
            compiled.plan.shared_bytes,
            compiled.plan.scratch_bytes,
            compiled.plan.initialize_shared,
            &compiled.cost,
        );
        drop(store);
        Ok(start.elapsed())
    }

    pub(super) fn sample(&self, kernel: &CompiledKernel, elapsed: Duration) {
        if let Some(samples) = lock(&self.profiler).as_mut() {
            samples.push((Arc::clone(&kernel.label), elapsed));
        }
    }
}
