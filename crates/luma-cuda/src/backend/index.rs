//! Kernel cache keys and the structural-index record of a kernel.

use super::*;

/// Whether the kernel of the cache key `stem` is compiled whole-program (as the module load does): the native GEMM kernels (`cubin-g…`) are
/// linked instead, see `jit::compile_cubin`.
pub(super) fn is_whole_program(stem: &str) -> bool {
    !stem.starts_with("cubin-g")
}

/// A stem that names a file of the kernel cache and nothing else.
pub(super) fn stem_is_plain(stem: &str) -> bool {
    stem.starts_with("cubin-") && stem.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

/// What the structural index keeps of a [`CudaKernel`] built from NVVM IR: the cache file its function is loaded from, and how it is launched.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct IndexRecord {
    pub(super) stem: String,
    pub(super) workgroup: [u32; 3],
    pub(super) shared_bytes: u32,
    pub(super) param_abis: Vec<CudaArgAbi>,
    pub(super) array_lengths: Vec<u32>,
    pub(super) strides: Vec<u32>,
}

impl IndexRecord {
    pub(super) fn encode(&self) -> Vec<u8> {
        // The code generator's revision comes first: a record made by a generator that has changed since names a binary it made.
        let mut out = cuda_code_revision().to_le_bytes().to_vec();
        let word = |out: &mut Vec<u8>, value: u32| out.extend_from_slice(&value.to_le_bytes());
        word(&mut out, self.stem.len() as u32);
        out.extend_from_slice(self.stem.as_bytes());
        for value in self.workgroup.into_iter().chain([self.shared_bytes]) {
            word(&mut out, value);
        }
        word(&mut out, self.param_abis.len() as u32);
        for abi in &self.param_abis {
            let (tag, size) = match *abi {
                CudaArgAbi::DevicePtr => (0, 0),
                CudaArgAbi::InlineUniform { size } => (1, size as u32),
                CudaArgAbi::UniformPtr => (2, 0),
                CudaArgAbi::Texture => (3, 0),
                CudaArgAbi::Unbound => (4, 0),
            };
            out.push(tag);
            word(&mut out, size);
        }
        for list in [&self.array_lengths, &self.strides] {
            word(&mut out, list.len() as u32);
            for &value in list {
                word(&mut out, value);
            }
        }
        out
    }

    pub(super) fn decode(bytes: &[u8]) -> Option<IndexRecord> {
        let mut at = luma_core::hal::kidx::Reader(bytes);
        let revision = u64::from(at.word()?) | u64::from(at.word()?) << 32;
        if revision != cuda_code_revision() {
            return None;
        }
        let len = at.word()? as usize;
        let stem = String::from_utf8(at.take(len)?.to_vec()).ok().filter(|stem| stem_is_plain(stem))?;
        let workgroup = [at.word()?, at.word()?, at.word()?];
        let shared_bytes = at.word()?;
        let count = at.word()? as usize;
        let mut param_abis = Vec::with_capacity(count.min(1 << 10));
        for _ in 0..count {
            let tag = at.byte()?;
            let size = at.word()? as usize;
            param_abis.push(match tag {
                0 => CudaArgAbi::DevicePtr,
                1 => CudaArgAbi::InlineUniform { size },
                2 => CudaArgAbi::UniformPtr,
                3 => CudaArgAbi::Texture,
                4 => CudaArgAbi::Unbound,
                _ => return None,
            });
        }
        let mut lists = [Vec::new(), Vec::new()];
        for list in &mut lists {
            let count = at.word()? as usize;
            for _ in 0..count {
                list.push(at.word()?);
            }
        }
        let [array_lengths, strides] = lists;
        at.0.is_empty().then_some(IndexRecord { stem, workgroup, shared_bytes, param_abis, array_lengths, strides })
    }
}
