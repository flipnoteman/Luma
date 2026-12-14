//! The structural-index record of a Metal kernel and the cache name of its MSL.

use luma_core::hal::{cache, kidx::Reader};

use crate::codegen::MslAbi;

/// Magic of the blob that holds the MSL of a kernel.
pub(super) const MSL_MAGIC: [u8; 8] = *b"LUMAMSL1";

/// The file stem of the MSL `source` compiled with `fast_math`.
pub(super) fn msl_stem(fast_math: bool, source: &str) -> String {
    let mut keyed = Vec::with_capacity(source.len() + 1);
    keyed.push(u8::from(fast_math));
    keyed.extend_from_slice(source.as_bytes());
    format!("msl-{:016x}", cache::fnv1a(&keyed))
}

/// A stem that names an MSL blob and nothing else.
fn stem_is_plain(stem: &str) -> bool {
    stem.strip_prefix("msl-").is_some_and(|hex| hex.len() == 16 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

/// What the structural index keeps of a [`MetalKernel`](super::MetalKernel): the MSL it is compiled from and how it is launched.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct IndexRecord {
    pub(super) fast_math: bool,
    pub(super) abi: MslAbi,
    pub(super) has_textures: bool,
    pub(super) workgroup: [u32; 3],
    pub(super) entry: String,
    pub(super) array_lengths: Vec<(u32, u32)>,
    pub(super) msl_stem: String,
}

impl IndexRecord {
    pub(super) fn encode(&self) -> Vec<u8> {
        // The generator's revision comes first: a record made by one that has changed since names MSL it made.
        let mut out = crate::CODE_REVISION.to_le_bytes().to_vec();
        let word = |out: &mut Vec<u8>, value: u32| out.extend_from_slice(&value.to_le_bytes());
        out.extend([u8::from(self.fast_math), u8::from(self.abi == MslAbi::ArgBuffer), u8::from(self.has_textures)]);
        for extent in self.workgroup {
            word(&mut out, extent);
        }
        word(&mut out, self.array_lengths.len() as u32);
        for &(binding, stride) in &self.array_lengths {
            word(&mut out, binding);
            word(&mut out, stride);
        }
        for text in [&self.entry, &self.msl_stem] {
            word(&mut out, text.len() as u32);
            out.extend_from_slice(text.as_bytes());
        }
        out
    }

    pub(super) fn decode(bytes: &[u8]) -> Option<IndexRecord> {
        let mut at = Reader(bytes);
        let revision = u64::from(at.word()?) | u64::from(at.word()?) << 32;
        if revision != crate::CODE_REVISION {
            return None;
        }
        let flag = |at: &mut Reader<'_>| match at.byte()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        let (fast_math, arg_buffer, has_textures) = (flag(&mut at)?, flag(&mut at)?, flag(&mut at)?);
        let workgroup = [at.word()?, at.word()?, at.word()?];
        let count = at.word()? as usize;
        let mut array_lengths = Vec::with_capacity(count.min(1 << 10));
        for _ in 0..count {
            array_lengths.push((at.word()?, at.word()?));
        }
        let mut text = || {
            let len = at.word()? as usize;
            String::from_utf8(at.take(len)?.to_vec()).ok()
        };
        let (entry, msl_stem) = (text()?, text()?);
        if !stem_is_plain(&msl_stem) || entry.is_empty() {
            return None;
        }
        let abi = if arg_buffer { MslAbi::ArgBuffer } else { MslAbi::Direct };
        at.0.is_empty().then_some(IndexRecord { fast_math, abi, has_textures, workgroup, entry, array_lengths, msl_stem })
    }
}
