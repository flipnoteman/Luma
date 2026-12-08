//! The structural index of built kernels (`kidx-{fingerprint}` markers): what a later process needs to take a kernel of a program from the
//! kernel cache without generating its source. A marker holds what the host learned about the kernel when it generated it (its bindings,
//! which of them the entry point uses, its workgroup size: [`CompiledKernel`]'s fields besides the backend's kernel) and what the backend
//! keeps to load it by name (see [`Backend::index_record`](super::Backend::index_record)).

use std::sync::Arc;

use super::{BindingInfo, BindingKind, CompiledKernel};

/// Magic of a marker file.
pub const KERNEL_INDEX_MAGIC: [u8; 8] = *b"LUMAKIX1";

/// The backend record of a kernel the backend makes from a description the caller has (a matrix product from its spec, see
/// `kernel::Native`): the marker holds what the host learned of the kernel, and the caller builds the kernel again from its spec without
/// parsing the shader that describes it.
pub const NATIVE_RECORD: &[u8] = b"native";

/// A hash of the sources of this crate (see `build.rs`).
pub const SOURCE_REVISION: &str = env!("LUMA_CORE_SRC_REVISION");

/// A marker's content, decoded.
#[derive(Debug, PartialEq, Eq)]
pub struct IndexedKernel {
    /// The bindings the entry point uses.
    pub bindings: Vec<BindingInfo>,
    /// The arguments a launch passes.
    pub declared: usize,
    /// Which of the declared arguments the entry point reads.
    pub used: Option<Box<[bool]>>,
    /// The workgroup size.
    pub workgroup: [u32; 3],
    /// The backend's record of the kernel.
    pub backend: Vec<u8>,
}

impl IndexedKernel {
    /// The marker's payload for `kernel`, whose backend's record is `backend`.
    pub fn encode(kernel: &CompiledKernel, backend: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + backend.len() + kernel.bindings.len() * 24);
        let word = |out: &mut Vec<u8>, value: u32| out.extend_from_slice(&value.to_le_bytes());
        for extent in kernel.workgroup {
            word(&mut out, extent);
        }
        word(&mut out, kernel.declared as u32);
        match &kernel.used {
            None => out.push(0),
            Some(used) => {
                out.push(1);
                word(&mut out, used.len() as u32);
                out.extend(used.iter().map(|&bound| u8::from(bound)));
            }
        }
        word(&mut out, kernel.bindings.len() as u32);
        for binding in &kernel.bindings {
            word(&mut out, binding.name.len() as u32);
            out.extend_from_slice(binding.name.as_bytes());
            out.push(match binding.kind {
                BindingKind::StorageRead => 0,
                BindingKind::StorageReadWrite => 1,
                BindingKind::Uniform => 2,
                BindingKind::Texture2d => 3,
                BindingKind::Sampler => 4,
            });
            for field in [binding.element_stride, binding.min_size] {
                out.push(u8::from(field.is_some()));
                word(&mut out, field.unwrap_or(0));
            }
        }
        word(&mut out, backend.len() as u32);
        out.extend_from_slice(backend);
        out
    }

    /// The content of a marker's payload, `None` if it is not one `encode` wrote.
    pub fn decode(bytes: &[u8]) -> Option<IndexedKernel> {
        let mut at = Reader(bytes);
        let workgroup = [at.word()?, at.word()?, at.word()?];
        let declared = at.word()? as usize;
        let used = match at.byte()? {
            0 => None,
            1 => {
                let len = at.word()? as usize;
                Some(at.take(len)?.iter().map(|&bound| bound != 0).collect::<Box<[bool]>>())
            }
            _ => return None,
        };
        let count = at.word()? as usize;
        let mut bindings = Vec::with_capacity(count.min(1 << 10));
        for _ in 0..count {
            let len = at.word()? as usize;
            let name = String::from_utf8(at.take(len)?.to_vec()).ok()?;
            let kind = match at.byte()? {
                0 => BindingKind::StorageRead,
                1 => BindingKind::StorageReadWrite,
                2 => BindingKind::Uniform,
                3 => BindingKind::Texture2d,
                4 => BindingKind::Sampler,
                _ => return None,
            };
            let mut optional = || -> Option<Option<u32>> {
                let present = at.byte()? != 0;
                let value = at.word()?;
                Some(present.then_some(value))
            };
            let (element_stride, min_size) = (optional()?, optional()?);
            bindings.push(BindingInfo { name, kind, element_stride, min_size });
        }
        let len = at.word()? as usize;
        let backend = at.take(len)?.to_vec();
        at.0.is_empty().then_some(IndexedKernel { bindings, declared, used, workgroup, backend })
    }

    /// The kernel this marker describes, running as `raw`.
    pub fn into_kernel(self, label: Arc<str>, raw: super::RawKernel) -> CompiledKernel {
        CompiledKernel::new(label, raw, self.bindings, self.declared, self.used, self.workgroup)
    }
}

/// A cursor over a payload (also for a backend's record).
pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    /// The next `len` bytes.
    pub fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len)?;
        self.0 = tail;
        Some(head)
    }

    /// The next byte.
    pub fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|bytes| bytes[0])
    }

    /// The next little-endian word.
    pub fn word(&mut self) -> Option<u32> {
        self.take(4).map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// The file name stem of the marker of `fingerprint`: `kidx-` and the 32 hex digits of two independent 64-bit hashes.
pub fn stem(fingerprint: [u64; 2]) -> String {
    format!("kidx-{:016x}{:016x}", fingerprint[0], fingerprint[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hal::RawKernel;

    #[derive(Debug)]
    struct Nothing;
    impl crate::hal::NativeKernel for Nothing {}

    fn kernel(used: Option<Box<[bool]>>) -> CompiledKernel {
        let bindings = vec![
            BindingInfo { name: "a".into(), kind: BindingKind::StorageRead, element_stride: Some(4), min_size: None },
            BindingInfo { name: "u".into(), kind: BindingKind::Uniform, element_stride: None, min_size: Some(16) },
        ];
        CompiledKernel::new(Arc::from("k"), RawKernel::new(Nothing), bindings, 3, used, [64, 2, 1])
    }

    #[test]
    fn a_marker_round_trips_and_a_damaged_one_is_refused() {
        for used in [None, Some(vec![true, false, true].into_boxed_slice())] {
            let kernel = kernel(used);
            let bytes = IndexedKernel::encode(&kernel, b"record");
            let decoded = IndexedKernel::decode(&bytes).expect("decodes");
            assert_eq!((decoded.bindings.clone(), decoded.declared, decoded.used.clone(), decoded.workgroup), (kernel.bindings.clone(), 3, kernel.used.clone(), [64, 2, 1]));
            assert_eq!(decoded.backend, b"record");
            for cut in 0..bytes.len() {
                assert_eq!(IndexedKernel::decode(&bytes[..cut]), None, "a payload cut at {cut} is refused");
            }
            let mut longer = bytes;
            longer.push(0);
            assert_eq!(IndexedKernel::decode(&longer), None, "trailing bytes are refused");
        }
    }
}
