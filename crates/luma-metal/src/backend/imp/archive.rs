//! The `MTLBinaryArchive` that keeps the compiled pipelines of a device between processes.

use std::path::Path;
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor, MTLDevice};

/// File of the archive in the kernel cache directory.
const ARCHIVE_FILE: &str = "pipelines.metallib";

/// The archive of a device, opened on first use.
#[derive(Default)]
pub(super) struct MetalArchive {
    archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
    opened: bool,
    /// Whether pipelines were added that the file does not hold.
    dirty: bool,
    /// When the last write ended and how long it took.
    last_flush: Option<(Instant, Duration)>,
}

/// Serializing rewrites every pipeline of the archive (about 5 ms each), so a write waits until the time since the last one is this many times what that one took.
const FLUSH_SPACING: u32 = 20;

// SAFETY: the archive is only used under the mutex that owns this value.
unsafe impl Send for MetalArchive {}

fn file_url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

impl MetalArchive {
    /// The archive, loaded from `dir` the first time; `None` where the cache is off or Metal makes none.
    pub(super) fn handle(&mut self, device: &ProtocolObject<dyn MTLDevice>, dir: Option<&Path>) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
        if !self.opened {
            self.opened = true;
            self.archive = dir.and_then(|dir| open(device, &dir.join(ARCHIVE_FILE)));
        }
        self.archive.clone()
    }

    /// Adds the pipeline `descriptor` describes; a pipeline Metal does not take stays a working one, only not kept.
    pub(super) fn add(&mut self, descriptor: &MTLComputePipelineDescriptor) {
        let Some(archive) = &self.archive else { return };
        match archive.addComputePipelineFunctionsWithDescriptor_error(descriptor) {
            Ok(()) => self.dirty = true,
            Err(error) => log::debug!("luma: adding a pipeline to the binary archive failed: {}", error.localizedDescription()),
        }
    }

    /// Writes the archive when it holds pipelines the file does not (to a sibling, then renamed over the file), unless the last write was too recent.
    pub(super) fn flush(&mut self, dir: Option<&Path>) {
        let (Some(archive), Some(dir)) = (&self.archive, dir) else { return };
        if !self.dirty || self.last_flush.is_some_and(|(at, took)| at.elapsed() < took * FLUSH_SPACING) {
            return;
        }
        let started = Instant::now();
        let tmp = dir.join(format!("{ARCHIVE_FILE}.tmp-{}", std::process::id()));
        let written = std::fs::create_dir_all(dir).is_ok() && archive.serializeToURL_error(&file_url(&tmp)).map_err(|error| log::debug!("luma: serializing the binary archive failed: {}", error.localizedDescription())).is_ok();
        if written && std::fs::rename(&tmp, dir.join(ARCHIVE_FILE)).is_ok() {
            self.dirty = false;
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
        self.last_flush = Some((Instant::now(), started.elapsed()));
    }
}

/// The archive stored at `path`; an empty one if there is none, and a file Metal cannot load (written by another OS or GPU, or damaged) is deleted.
fn open(device: &ProtocolObject<dyn MTLDevice>, path: &Path) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    let descriptor = MTLBinaryArchiveDescriptor::new();
    if path.exists() {
        descriptor.setUrl(Some(&file_url(path)));
        match device.newBinaryArchiveWithDescriptor_error(&descriptor) {
            Ok(archive) => return Some(archive),
            Err(error) => {
                log::debug!("luma: the binary archive does not load, starting an empty one: {}", error.localizedDescription());
                let _ = std::fs::remove_file(path);
                descriptor.setUrl(None);
            }
        }
    }
    device.newBinaryArchiveWithDescriptor_error(&descriptor).ok()
}
