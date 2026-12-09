//! The dummy buffers [`WgpuBackend::prime_kernel`](crate::WgpuBackend) binds to run a kernel once over no workgroups.

use luma_core::BindingInfo;

/// What a dummy buffer holds at least.
pub(crate) const PRIME_BYTES: u64 = 256;

/// Bytes of the dummy buffer bound for `info`: a launch binds the whole buffer, and a binding whose shader type has a size (a
/// uniform struct, which grows with the kernel's inputs) needs the buffer to cover it.
pub(crate) fn prime_bytes(info: &BindingInfo) -> u64 {
    PRIME_BYTES.max(u64::from(info.min_size.unwrap_or(0)).next_multiple_of(PRIME_BYTES))
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::sync::Arc;
    use std::time::Duration;

    use luma_core::kir::{KirType, ModuleBuilder, used_bindings};
    use luma_core::{Backend, BackendError, BindingKind, BufferUsage, CompiledKernel, DeviceKind, Dispatch, KernelTrust, RawArg};

    use super::*;
    use crate::WgpuBackend;

    #[test]
    fn prime_buffers_cover_the_size_a_binding_needs() {
        let binding = |kind, min_size| BindingInfo { name: "b".into(), kind, element_stride: None, min_size };
        assert_eq!(prime_bytes(&binding(BindingKind::StorageRead, None)), 256);
        assert_eq!(prime_bytes(&binding(BindingKind::Uniform, Some(32))), 256);
        assert_eq!(prime_bytes(&binding(BindingKind::Uniform, Some(256))), 256);
        assert_eq!(prime_bytes(&binding(BindingKind::Uniform, Some(276))), 512);
        assert_eq!(prime_bytes(&binding(BindingKind::Uniform, Some(65536))), 65536);
    }

    /// A kernel whose parameters are `words` words of uniform (the parameters of a kernel grow with its inputs), writing the
    /// last word to `out[0]`.
    fn wide_params_kernel(backend: &WgpuBackend, words: usize) -> CompiledKernel {
        let mut mb = ModuleBuilder::new("wide", "main", [1, 1, 1]);
        let names: Vec<String> = (0..words).map(|i| format!("w{i}")).collect();
        let p = mb.add_uniform_u32_struct("P", &names.iter().map(String::as_str).collect::<Vec<_>>());
        let params = mb.add_uniform("p", KirType::Struct(p));
        let out = mb.add_storage_read_write("out", KirType::U32);
        let mut b = mb.entry_builder();
        let zero = b.lit_u32(0);
        let last = b.uniform_field(params, words as u32 - 1, KirType::U32);
        b.store(out, zero, last);
        b.finish();
        let module = mb.finish();
        let (declared, used) = used_bindings(&module);
        let raw_kernel = backend.compile_kernel(&module, used.as_deref(), "wide", KernelTrust::Trusted).expect("compiles");
        let infos = module.bindings.iter().map(|decl| decl.info()).collect();
        CompiledKernel::new(Arc::from("wide"), raw_kernel, infos, declared, used, [1, 1, 1])
    }

    /// Priming a kernel whose uniform is bigger than the dummy buffers' 256 bytes (69 words) was a validation error ("bound with
    /// size 256 where the shader expects 276"), reported at the next sync: the failure of the dense banded product (33 diagonals)
    /// in the K6 replay.
    #[test]
    fn priming_a_kernel_with_a_large_uniform_is_valid() {
        let backend = match WgpuBackend::new(DeviceKind::Auto) {
            Ok(backend) => backend,
            Err(BackendError::NoAdapter(_) | BackendError::NoDevice(_) | BackendError::RequestDevice(_)) => return,
            Err(other) => panic!("{other}"),
        };
        let usage = BufferUsage::STORAGE.union(BufferUsage::COPY_DST).union(BufferUsage::COPY_SRC);
        for words in [8, 64, 69, 300] {
            let kernel = wide_params_kernel(&backend, words);
            backend.prime_kernel(&kernel);
            backend.sync(Duration::ZERO).unwrap_or_else(|error| panic!("{words} uniform words: {error}"));
            let params: Vec<u8> = (0..words as u32).flat_map(u32::to_le_bytes).collect();
            let out = backend.create_buffer(16, usage, false).expect("a buffer");
            backend.record_launch(&kernel, Dispatch::Direct([1, 1, 1]), [1, 1, 1], &[RawArg::Uniform(&params), RawArg::write(&out, 16)]).unwrap();
            let mut read = vec![MaybeUninit::<u8>::uninit(); 4];
            backend.read_into(&out, &mut read, false, Duration::ZERO).unwrap();
            // SAFETY: `read_into` returned `Ok`, so it wrote every byte of `read`.
            let back = u32::from_le_bytes([0, 1, 2, 3].map(|k| unsafe { read[k].assume_init() }));
            assert_eq!(back, words as u32 - 1);
        }
    }
}
