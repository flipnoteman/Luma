//! The `MTLBinaryArchive` of one pipeline, kept between processes: a file per pipeline, so a process reads and writes only the pipelines it uses.

use std::path::{Path, PathBuf};

use luma_core::hal::cache;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::msg_send;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor, MTLDevice};

/// The one archive of every pipeline that versions before the archives of single pipelines kept.
const LEGACY_FILE: &str = "pipelines.metallib";

fn file_url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

/// Deletes the legacy archive, which grew with every pipeline and was read whole by every process.
pub(super) fn remove_legacy(dir: &Path) {
    let _ = std::fs::remove_file(dir.join(LEGACY_FILE));
}

/// The file of the pipeline of the MSL `source` built with `fast_functions` for threadgroups of `invocations`.
pub(super) fn path(dir: &Path, source: &str, fast_functions: bool, invocations: u32) -> PathBuf {
    let mut keyed = Vec::with_capacity(source.len() + 5);
    keyed.extend_from_slice(source.as_bytes());
    keyed.push(u8::from(fast_functions));
    keyed.extend_from_slice(&invocations.to_le_bytes());
    dir.join(format!("pso-{:016x}.metallib", cache::fnv1a(&keyed)))
}

/// The archive stored at `path`; `None` if there is none, and a file Metal cannot load (written by another OS or GPU, or damaged) is deleted.
pub(super) fn open(device: &ProtocolObject<dyn MTLDevice>, path: &Path) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    if !path.exists() {
        return None;
    }
    let descriptor = MTLBinaryArchiveDescriptor::new();
    descriptor.setUrl(Some(&file_url(path)));
    match device.newBinaryArchiveWithDescriptor_error(&descriptor) {
        Ok(archive) => Some(archive),
        Err(error) => {
            log::debug!("luma: the pipeline archive does not load, compiling again: {}", error.localizedDescription());
            let _ = std::fs::remove_file(path);
            None
        }
    }
}

/// Archives of compiled pipelines not yet written: serializing while the process is busy compiling and launching crashes Metal.
#[derive(Default)]
pub(super) struct Pending(Vec<(PathBuf, Retained<ProtocolObject<dyn MTLBinaryArchive>>)>);

// SAFETY: the archives are only used under the mutex that owns this value.
unsafe impl Send for Pending {}

impl Pending {
    /// Keeps the pipeline `descriptor` describes for [`Pending::flush`], to be written at `path`.
    pub(super) fn add(&mut self, device: &ProtocolObject<dyn MTLDevice>, path: PathBuf, descriptor: &MTLComputePipelineDescriptor) {
        let Ok(archive) = device.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new()) else { return };
        match archive.addComputePipelineFunctionsWithDescriptor_error(descriptor) {
            Ok(()) => self.0.push((path, archive)),
            Err(error) => log::debug!("luma: adding a pipeline to its archive failed: {}", error.localizedDescription()),
        }
    }

    /// Writes every kept archive, each to a sibling that is renamed over its file. A pipeline Metal does not write stays a working one, only not kept.
    pub(super) fn flush(&mut self) {
        for (path, archive) in self.0.drain(..) {
            let Some(dir) = path.parent() else { continue };
            let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
            // SAFETY: `serializeToURL:error:` takes a null error pointer, and the URL outlives the call.
            let written = std::fs::create_dir_all(dir).is_ok() && unsafe { msg_send![&*archive, serializeToURL: &*file_url(&tmp), error: std::ptr::null_mut::<*mut AnyObject>()] };
            if !written || std::fs::rename(&tmp, &path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
}
