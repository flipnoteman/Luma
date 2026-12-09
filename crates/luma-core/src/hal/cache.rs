//! The on-disk cache: compiled kernels and measured device costs, kept between processes.
//!
//! One directory ([`directory`]: `LUMA_CACHE_DIR`, else `$XDG_CACHE_HOME/luma`, else
//! `~/.cache/luma`; `LUMA_CACHE=off` disables it) holds, per device and driver key, opaque blobs
//! (wgpu pipeline caches, CUDA PTX), the calibrated [`CostModel`] and small notes. Every file is
//! written to a temporary name and renamed over the old one, so concurrent processes never see a
//! half-written file (the last writer wins); every file carries a checksum, and one that does not
//! match is ignored as if it were absent. Nothing here ever fails an operation: unreadable or
//! unwritable cache files only cost the speed-up.

use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use log::{debug, info};

use super::{CostModel, MemoryModel, TransferModel};

/// Layout version of the files; bumping it makes older files unreadable (and so replaced).
const FORMAT: u32 = 2;
/// Magic of the pipeline cache file.
pub const PIPELINES_MAGIC: [u8; 8] = *b"LUMAPIPE";
/// Magic of compiled PTX blobs.
pub const PTX_MAGIC: [u8; 8] = *b"LUMAPTX1";
/// Magic of compiled CUDA cubins (the driver JIT's output for one device, see `luma-cuda`).
pub const CUBIN_MAGIC: [u8; 8] = *b"LUMACUB1";
/// Magic of compiled CPU machine-code blobs.
pub const CPU_MAGIC: [u8; 8] = *b"LUMACPU1";
/// Magic of the calibration file (2: measured with the faster `Df32` library; 5: probes timed over milliseconds of launches on a warmed
/// device, which on wgpu had read low; older files are not read).
const COST: [u8; 8] = *b"LUMACOS5";
/// Magic of the tuning file (measured strategy costs, verdicts and wins).
const TUNE: [u8; 8] = *b"LUMATUN1";
/// Bytes of one [`TuneRecord`] in the file.
const TUNE_RECORD: usize = 50;
/// Most records the file keeps (a file past it is cut: the oldest, first in the file, go).
const TUNE_MAX_RECORDS: usize = 1024;
/// Magic of the file with the result of the `fma` test.
const FMA: [u8; 8] = *b"LUMAFMA ";
/// Magic of the file noting that a calibration looked contended.
const CONTENDED: [u8; 8] = *b"LUMACONT";
/// How long a contended calibration stops other processes from measuring again: a machine whose
/// measurements always look contended would otherwise measure twice on every device it opens.
const CONTENDED_RETRY: Duration = Duration::from_secs(24 * 60 * 60);
/// The largest pipeline cache that is kept, in bytes. A larger one is dropped (not loaded, not
/// written) and starts again from empty: NVIDIA's driver crashed at exit about one run in five
/// with a 116 MB cache still being worked through on its compiler threads.
pub const MAX_PIPELINES: usize = 32 << 20;
/// Magic, format, payload length, payload checksum.
const HEADER: usize = 8 + 4 + 8 + 8;

/// FNV-1a: a stable 64-bit hash, for checksums and file names.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
}

/// Bytes of the legacy numbers of a calibration file: 18 `f64`.
const COST_LEGACY: usize = 18 * 8;
/// Bytes of one keyed field of a FORMAT 3 calibration file: a `u16` id and an `f64` value.
const COST_FIELD: usize = 2 + 8;

/// A keyed field of a FORMAT 3 calibration file: id and value.
type Field = (u16, f64);

/// The payload of a calibration file as its 18 legacy numbers and its keyed fields (FORMAT 3: pairs after the legacy numbers; a
/// FORMAT 2 file has none); `None` for any other length.
fn split_fields(payload: &[u8]) -> Option<(&[u8], Vec<Field>)> {
    let (legacy, rest) = payload.split_at_checked(COST_LEGACY)?;
    let (pairs, tail) = rest.as_chunks::<COST_FIELD>();
    if !tail.is_empty() {
        return None;
    }
    let fields = pairs.iter().map(|pair| (u16::from_le_bytes([pair[0], pair[1]]), f64::from_le_bytes(pair[2..].try_into().unwrap()))).collect();
    Some((legacy, fields))
}

/// A fast 64-bit checksum for the cache files (four independent multiply-rotate lanes over 8-byte
/// words, the shape of xxHash64): several GB/s where the byte-serial [`fnv1a`] manages 1, which
/// made a 32 MB pipeline cache cost 30 ms every time it was read or compared.
pub fn checksum(bytes: &[u8]) -> u64 {
    const P1: u64 = 0x9e37_79b1_85eb_ca87;
    const P2: u64 = 0xc2b2_ae3d_27d4_eb4f;
    const P3: u64 = 0x1656_67b1_9e37_79f9;
    const P4: u64 = 0x85eb_ca77_c2b2_ae63;
    const P5: u64 = 0x27d4_eb2f_1656_67c5;
    let round = |acc: u64, word: u64| acc.wrapping_add(word.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    let mut lanes = [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1)];
    let (blocks, tail) = bytes.as_chunks::<32>();
    for block in blocks {
        let (words, _) = block.as_chunks::<8>();
        for (lane, word) in lanes.iter_mut().zip(words) {
            *lane = round(*lane, u64::from_le_bytes(*word));
        }
    }
    let mut hash = lanes[0].rotate_left(1).wrapping_add(lanes[1].rotate_left(7)).wrapping_add(lanes[2].rotate_left(12)).wrapping_add(lanes[3].rotate_left(18));
    for lane in lanes {
        hash = (hash ^ round(0, lane)).wrapping_mul(P1).wrapping_add(P4);
    }
    hash = hash.wrapping_add(bytes.len() as u64);
    let (words, rest) = tail.as_chunks::<8>();
    for word in words {
        hash = (hash ^ round(0, u64::from_le_bytes(*word))).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
    }
    for &byte in rest {
        hash = (hash ^ u64::from(byte).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
    }
    hash = (hash ^ (hash >> 33)).wrapping_mul(P2);
    hash = (hash ^ (hash >> 29)).wrapping_mul(P3);
    hash ^ (hash >> 32)
}

/// A revision of generated code, from the text of the sources that generate it (a backend passes
/// its `include_str!`s): part of the key of every compiled blob, so a build whose code generator
/// (or the tables its machine code calls through) differs from the one that wrote a blob never
/// reads it. Any edit of those sources changes it, with no constant to remember to bump.
pub fn source_revision(sources: &[&str]) -> u64 {
    sources.iter().fold(0, |acc, text| acc.rotate_left(17) ^ checksum(text.as_bytes()).wrapping_add(text.len() as u64))
}

/// Whether the environment value `text` switches a feature off (`0`, `off`, `false`).
fn is_off(text: &OsString) -> bool {
    text.to_str().is_some_and(|text| ["0", "off", "false"].contains(&text.to_ascii_lowercase().as_str()))
}

/// The cache directory for the environment `var` describes, `None` when caching is off or no
/// directory can be found.
fn resolve(var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if var("LUMA_CACHE").is_some_and(|text| is_off(&text)) {
        return None;
    }
    let set = |name: &str| var(name).filter(|value| !value.is_empty());
    if let Some(dir) = set("LUMA_CACHE_DIR") {
        return Some(PathBuf::from(dir));
    }
    if let Some(base) = set("XDG_CACHE_HOME").map(PathBuf::from).filter(|base| base.is_absolute()) {
        return Some(base.join("luma"));
    }
    if cfg!(windows)
        && let Some(base) = set("LOCALAPPDATA")
    {
        return Some(PathBuf::from(base).join("luma"));
    }
    set("HOME").or_else(|| set("USERPROFILE")).map(|home| PathBuf::from(home).join(".cache").join("luma"))
}

/// The directory tests use instead of the user's cache.
pub fn test_directory() -> PathBuf {
    std::env::temp_dir().join("luma-test-cache")
}

/// The cache directory of this process, from the environment.
///
/// Unit tests, and processes with `LUMA_TEST_CACHE=1`, use [`test_directory`] unless
/// `LUMA_CACHE_DIR` or `LUMA_CACHE` is set, so that they neither read nor fill the user's cache.
pub fn directory() -> Option<PathBuf> {
    let unset = std::env::var_os("LUMA_CACHE_DIR").is_none() && std::env::var_os("LUMA_CACHE").is_none();
    if unset && (cfg!(test) || std::env::var_os("LUMA_TEST_CACHE").is_some_and(|v| v == "1")) {
        return Some(test_directory());
    }
    resolve(|name| std::env::var_os(name))
}

/// The whole file at `path` (header included) and its checksum, if it is complete, of this
/// format and magic, has the checksum its header states and is at most `max` bytes.
fn read_checked(path: &Path, magic: [u8; 8], max: usize) -> Option<(Vec<u8>, u64)> {
    let mut file = std::fs::File::open(path).ok()?;
    // Size the buffer once: `fs::read` would too, but a file over `max` is not read at all.
    let size = usize::try_from(file.metadata().ok()?.len()).ok().filter(|&size| size <= HEADER + max)?;
    let mut bytes = Vec::with_capacity(size + 1);
    file.read_to_end(&mut bytes).ok()?;
    let header = bytes.get(..HEADER)?;
    let format = u32::from_le_bytes(header[8..12].try_into().ok()?);
    let length = u64::from_le_bytes(header[12..20].try_into().ok()?);
    let stated = u64::from_le_bytes(header[20..28].try_into().ok()?);
    let valid = header[..8] == magic && format == FORMAT && length == (bytes.len() - HEADER) as u64 && stated == checksum(&bytes[HEADER..]);
    valid.then_some((bytes, stated))
}

/// The payload of the file at `path` if it is complete, of this format and has the checksum its
/// header states.
fn read_blob(path: &Path, magic: [u8; 8]) -> Option<Vec<u8>> {
    let (mut bytes, _) = read_checked(path, magic, usize::MAX - HEADER)?;
    bytes.drain(..HEADER);
    Some(bytes)
}

/// Distinguishes the temporary files of threads of one process.
/// An advisory lock on a file of its own (`flock`), held until dropped: it serialises the processes that read, extend and replace a file
/// whose replacement is atomic but whose content depends on what it held.
struct Lock(std::fs::File);

impl Lock {
    fn take(path: &Path) -> Option<Lock> {
        let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path).ok()?;
        file.lock().ok()?;
        Some(Lock(file))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

static TEMPORARY: AtomicU64 = AtomicU64::new(0);

/// Writes `payload` to `path` atomically: a temporary file in the same directory, renamed over
/// `path`.
fn write_blob(path: &Path, magic: [u8; 8], payload: &[u8]) -> std::io::Result<()> {
    write_checked(path, magic, payload, checksum(payload))
}

/// [`write_blob`] for a payload whose [`checksum`] is known.
fn write_checked(path: &Path, magic: [u8; 8], payload: &[u8], checksum: u64) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let temporary = dir.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name().and_then(|name| name.to_str()).unwrap_or("luma"),
        std::process::id(),
        TEMPORARY.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut file = std::fs::File::create(&temporary)?;
        let mut head = Vec::with_capacity(HEADER);
        head.extend_from_slice(&magic);
        head.extend_from_slice(&FORMAT.to_le_bytes());
        head.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        head.extend_from_slice(&checksum.to_le_bytes());
        file.write_all(&head)?;
        file.write_all(payload)?;
        file.flush()?;
        std::fs::rename(&temporary, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    written
}

/// How long the kernel directory of a code revision (see [`DiskCache::kernels`]) is kept after the last process that used it.
pub const KERNEL_DIR_MAX_AGE: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// Prefixes of the kernel files versions before [`DiskCache::kernels`] kept flat in the cache directory (all named by a code revision).
const FLAT_KERNEL_PREFIXES: [&str; 6] = ["cpu-", "cubin-", "cuptx-", "cumod-", "pick-", "ptx-"];

/// Marks `base/namespace` used (its modification time) and deletes the directories `base/{family}-k*` unused for `max_age`, and once per
/// `base` the flat kernel files of older versions (see [`DiskCache::kernels`]). Best effort: a failure leaves files for the next sweep.
fn sweep_kernels(base: &Path, family: &str, namespace: &str, max_age: Duration) {
    let own = base.join(namespace);
    // A file renamed into the directory touches it (and creates it).
    if write_blob(&own.join("used.bin"), *b"LUMAUSED", &[]).is_err() {
        return;
    }
    let prefix = format!("{family}-k");
    let marker = base.join("kernels-flat-swept");
    let flat = !marker.exists();
    let now = std::time::SystemTime::now();
    for entry in std::fs::read_dir(base).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_dir() {
            let stale = name.starts_with(&prefix)
                && name != namespace
                && entry.metadata().and_then(|m| m.modified()).is_ok_and(|modified| now.duration_since(modified).is_ok_and(|age| age > max_age));
            if stale {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        } else if flat && kind.is_file() && name.ends_with(".bin") && FLAT_KERNEL_PREFIXES.iter().any(|p| name.starts_with(p)) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    if flat {
        let _ = std::fs::write(marker, b"");
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A pipeline cache file as read: the whole file, which is the header and then the driver's data.
/// Kept in one piece so that a cache of tens of megabytes is read once, not copied to cut the
/// header off.
pub struct PipelineBlob(Vec<u8>);

impl PipelineBlob {
    /// The driver's cache data.
    pub fn data(&self) -> &[u8] {
        &self.0[HEADER..]
    }
}

/// One thing learned about a strategy on this device (see `explore` in `luma`): what the file of [`DiskCache::load_tuning`] holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuneRecord {
    /// 1 Cell (median of a full telemetry cell), 2 Verdict (a verified unit variant), 3 Win, 4 Loss, 5 Fail.
    pub kind: u8,
    /// Index of the strategy's operation family in `luma`'s family table.
    pub family: u8,
    /// Index of the strategy (the rival, for a Win, Loss or Fail) inside its family.
    pub strategy: u16,
    /// The packed shape class.
    pub shape: u64,
    /// Hash of the effective numerics policy.
    pub numerics: u64,
    /// The device's capability bits when the record was made; a record is applied only under the same bits.
    pub caps: u32,
    /// `source_revision` of the strategy's sources when the record was made.
    pub revision: u64,
    /// The unit variant key of a Verdict, else 0.
    pub variant: u64,
    /// Samples behind `median_ns` (a Cell's filled telemetry slots; 0 for a comparison).
    pub trials: u8,
    /// Median time of the strategy, nanoseconds.
    pub median_ns: f32,
    /// Median time of the strategy it was compared with.
    pub other_ns: f32,
    /// 1 when the record holds (a passed verdict, a same-bit-class win); for a comparison, the bit-class tier of the rival.
    pub ok: u8,
}

impl TuneRecord {
    fn same_subject(&self, other: &TuneRecord) -> bool {
        (self.kind, self.family, self.strategy, self.shape, self.numerics, self.caps, self.variant)
            == (other.kind, other.family, other.strategy, other.shape, other.numerics, other.caps, other.variant)
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.kind);
        out.push(self.family);
        out.extend_from_slice(&self.strategy.to_le_bytes());
        out.extend_from_slice(&self.shape.to_le_bytes());
        out.extend_from_slice(&self.numerics.to_le_bytes());
        out.extend_from_slice(&self.caps.to_le_bytes());
        out.extend_from_slice(&self.revision.to_le_bytes());
        out.extend_from_slice(&self.variant.to_le_bytes());
        out.push(self.trials);
        out.push(self.ok);
        out.extend_from_slice(&self.median_ns.to_le_bytes());
        out.extend_from_slice(&self.other_ns.to_le_bytes());
    }

    fn decode(b: &[u8; TUNE_RECORD]) -> Option<TuneRecord> {
        let u64_at = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"));
        let f32_at = |at: usize| f32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"));
        let record = TuneRecord {
            kind: b[0],
            family: b[1],
            strategy: u16::from_le_bytes([b[2], b[3]]),
            shape: u64_at(4),
            numerics: u64_at(12),
            caps: u32::from_le_bytes(b[20..24].try_into().expect("4 bytes")),
            revision: u64_at(24),
            variant: u64_at(32),
            trials: b[40],
            ok: b[41],
            median_ns: f32_at(42),
            other_ns: f32_at(46),
        };
        ((1..=5).contains(&record.kind) && record.median_ns.is_finite() && record.other_ns.is_finite()).then_some(record)
    }
}

/// A device's view of the cache directory.
pub struct DiskCache {
    /// The directory, `None` when caching is off.
    dir: Option<PathBuf>,
    /// Names the device and driver the cached data belong to.
    key: String,
    /// Hash of the pipeline blob last loaded or written, 0 if none.
    pipelines_hash: Mutex<u64>,
    /// The memory model of the device, shared by the contexts that open it.
    memory: OnceLock<Option<MemoryModel>>,
    /// Counts of this device's disk traffic, shared with the caches `kernels` derives.
    counts: Arc<DiskCounts>,
}

/// What a device's disk cache counted while counting was on (see [`DiskCache::set_counting`]).
#[derive(Debug, Default)]
pub struct DiskCounts {
    counting: std::sync::atomic::AtomicBool,
    blob_hits: AtomicU64,
    blob_misses: AtomicU64,
    kernels_loaded: AtomicU64,
    kernels_compiled: AtomicU64,
}

/// A snapshot of [`DiskCounts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskCountsSnapshot {
    /// Blobs asked for that were stored and valid.
    pub blob_hits: u64,
    /// Blobs asked for that were absent or invalid.
    pub blob_misses: u64,
    /// Kernels a backend made from stored binaries.
    pub kernels_loaded: u64,
    /// Kernels a backend compiled from source.
    pub kernels_compiled: u64,
}

impl DiskCounts {
    #[inline(always)]
    fn bump(&self, counter: &AtomicU64) {
        if self.counting.load(Ordering::Relaxed) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl std::fmt::Debug for DiskCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskCache").field("dir", &self.dir).field("key", &self.key).finish()
    }
}

impl DiskCache {
    /// Opens the cache of the device named by `key` in `dir` (`None`: caching is off).
    pub fn open(dir: Option<PathBuf>, key: String) -> Arc<DiskCache> {
        Arc::new(DiskCache { dir, key, pipelines_hash: Mutex::new(0), memory: OnceLock::new(), counts: Arc::default() })
    }

    /// The directory, `None` when caching is off.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The device key the files are named by.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The payload stored as `{stem}.bin` if valid and of this `magic`.
    pub fn load_blob(&self, stem: &str, magic: [u8; 8]) -> Option<Vec<u8>> {
        let blob = self.dir.as_ref().and_then(|dir| read_blob(&dir.join(format!("{stem}.bin")), magic));
        self.counts.bump(if blob.is_some() { &self.counts.blob_hits } else { &self.counts.blob_misses });
        blob
    }

    /// Switches the counting of blob loads and kernel builds on or off (it changes nothing else).
    pub fn set_counting(&self, on: bool) {
        self.counts.counting.store(on, Ordering::Relaxed);
    }

    /// Notes a kernel a backend made from stored binaries.
    #[inline]
    pub fn note_kernel_loaded(&self) {
        self.counts.bump(&self.counts.kernels_loaded);
    }

    /// Notes a kernel a backend compiled from source.
    #[inline]
    pub fn note_kernel_compiled(&self) {
        self.counts.bump(&self.counts.kernels_compiled);
    }

    /// What was counted so far.
    pub fn counts(&self) -> DiskCountsSnapshot {
        let c = &self.counts;
        DiskCountsSnapshot {
            blob_hits: c.blob_hits.load(Ordering::Relaxed),
            blob_misses: c.blob_misses.load(Ordering::Relaxed),
            kernels_loaded: c.kernels_loaded.load(Ordering::Relaxed),
            kernels_compiled: c.kernels_compiled.load(Ordering::Relaxed),
        }
    }

    /// Whether `{stem}.bin` exists (a stat: nothing is read).
    pub fn has_blob(&self, stem: &str) -> bool {
        self.dir.as_ref().is_some_and(|dir| dir.join(format!("{stem}.bin")).exists())
    }

    /// Atomically stores `payload` as `{stem}.bin`; whether it was written.
    pub fn store_blob(&self, stem: &str, magic: [u8; 8], payload: &[u8]) -> bool {
        let Some(dir) = &self.dir else { return false };
        match write_blob(&dir.join(format!("{stem}.bin")), magic, payload) {
            Ok(()) => true,
            Err(error) => {
                debug!("luma: writing cache file {stem} failed: {error}");
                false
            }
        }
    }

    /// The cache of the kernel binaries of the backend `family` (`"cuda"`, `"cpu"`) built by code of `revision`: the subdirectory
    /// `{family}-k{revision}` of this cache's directory (off where this one is off). A code revision names every kernel file anew, so the
    /// files of other revisions are dead weight: a directory per revision lets them go at once. Once per process and family a background
    /// sweep marks this revision's directory used and deletes the directories of the family's other revisions unused for
    /// [`KERNEL_DIR_MAX_AGE`] (another version of luma on the machine keeps its own), and, once per cache directory, the kernel files of
    /// versions that kept them flat in it (unreadable by this version: their names hold another revision). Nothing here reads the
    /// directory on the calling thread.
    pub fn kernels(&self, family: &str, revision: u64) -> Arc<DiskCache> {
        let namespace = format!("{family}-k{revision:016x}");
        let dir = self.dir.as_ref().map(|dir| dir.join(&namespace));
        if let Some(base) = self.dir.clone() {
            static SWEPT: Mutex<Vec<(PathBuf, String)>> = Mutex::new(Vec::new());
            let mut swept = lock(&SWEPT);
            if !swept.iter().any(|(b, f)| *b == base && f == family) {
                swept.push((base.clone(), family.to_owned()));
                let family = family.to_owned();
                let _ = std::thread::Builder::new().name("luma-cache-sweep".into()).spawn(move || sweep_kernels(&base, &family, &namespace, KERNEL_DIR_MAX_AGE));
            }
        }
        Arc::new(DiskCache { dir, key: self.key.clone(), pipelines_hash: Mutex::new(0), memory: OnceLock::new(), counts: Arc::clone(&self.counts) })
    }

    /// Deletes `{stem}.bin`.
    pub fn remove_blob(&self, stem: &str) {
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_file(dir.join(format!("{stem}.bin")));
        }
    }

    fn pipelines_stem(&self) -> String {
        format!("pipelines-{}", self.key)
    }

    /// The stored driver pipeline cache, if valid and not over [`MAX_PIPELINES`].
    pub fn load_pipelines(&self) -> Option<PipelineBlob> {
        let path = self.dir.as_ref()?.join(format!("{}.bin", self.pipelines_stem()));
        let (bytes, checksum) = read_checked(&path, PIPELINES_MAGIC, MAX_PIPELINES)?;
        *lock(&self.pipelines_hash) = checksum;
        Some(PipelineBlob(bytes))
    }

    /// Stores the driver pipeline cache if it changed since it was loaded or last stored; one
    /// over [`MAX_PIPELINES`] is dropped instead.
    pub fn store_pipelines(&self, data: &[u8]) {
        let Some(dir) = &self.dir else { return };
        let stem = self.pipelines_stem();
        if data.len() > MAX_PIPELINES {
            info!(
                "luma: the pipeline cache of {} MB is over the {} MB kept, and is dropped; the next process compiles its kernels again",
                data.len() >> 20,
                MAX_PIPELINES >> 20
            );
            self.remove_blob(&stem);
            return;
        }
        let hash = checksum(data);
        if hash == *lock(&self.pipelines_hash) {
            return;
        }
        match write_checked(&dir.join(format!("{stem}.bin")), PIPELINES_MAGIC, data, hash) {
            Ok(()) => *lock(&self.pipelines_hash) = hash,
            Err(error) => debug!("luma: writing cache file {stem} failed: {error}"),
        }
    }

    fn tuning_stem(&self) -> String {
        format!("tune-{}", self.key)
    }

    /// The tuning records stored for this device and driver; empty when there is no valid file (wrong magic, format or checksum).
    pub fn load_tuning(&self) -> Vec<TuneRecord> {
        let Some(bytes) = self.load_blob(&self.tuning_stem(), TUNE) else { return Vec::new() };
        bytes.as_chunks::<TUNE_RECORD>().0.iter().filter_map(TuneRecord::decode).collect()
    }

    /// Merges `records` into the stored ones (a record replaces the stored one for the same kind, family, strategy, shape, numerics,
    /// capabilities and variant) and writes the file atomically. Two processes racing lose at most one's new records.
    pub fn store_tuning(&self, records: &[TuneRecord]) {
        if self.dir.is_none() || records.is_empty() {
            return;
        }
        let mut merged: Vec<TuneRecord> = self.load_tuning().into_iter().filter(|old| !records.iter().any(|new| new.same_subject(old))).collect();
        merged.extend_from_slice(records);
        if merged.len() > TUNE_MAX_RECORDS {
            merged.drain(..merged.len() - TUNE_MAX_RECORDS);
        }
        let mut payload = Vec::with_capacity(merged.len() * TUNE_RECORD);
        for record in &merged {
            record.encode(&mut payload);
        }
        self.store_blob(&self.tuning_stem(), TUNE, &payload);
    }

    /// The cost model stored for this device and driver, if there is a valid one (see
    /// [`DiskCache::load_calibration`] for the memory model stored with it).
    pub fn load_cost(&self) -> Option<CostModel> {
        self.load_calibration().map(|(cost, _)| cost)
    }

    /// Stores a cost model measured for this device and driver, without a memory model.
    pub fn store_cost(&self, model: &CostModel) {
        self.store_calibration(model, None);
    }

    /// The cost model and the memory model stored for this device and driver, if there is a valid
    /// file.
    pub fn load_calibration(&self) -> Option<(CostModel, Option<MemoryModel>)> {
        let bytes = self.load_blob(&format!("cost-{}", self.key), COST)?;
        let (legacy, _) = split_fields(&bytes)?;
        let numbers: Vec<f64> = legacy.as_chunks::<8>().0.iter().map(|chunk| f64::from_le_bytes(*chunk)).collect();
        let [_retired, bandwidth_gbs, f32_ops_per_ns, df32_factor, f64_factor, l2_bytes, l2_gbs, shared_gbs, s2, s8, s32, gather, transpose, latency_ns, l2_exact, h2d, d2h, derate] = numbers[..] else { return None };
        let f64_factor = (!f64_factor.is_nan()).then_some(f64_factor);
        let sane = |x: f64| x.is_finite() && x > 0.0;
        // A model without memory numbers stores NaN in every one of them.
        let memory = if l2_gbs.is_nan() {
            None
        } else {
            let l2_bytes = (!l2_bytes.is_nan()).then_some(l2_bytes);
            let shared_gbs = (!shared_gbs.is_nan()).then_some(shared_gbs);
            let ok = sane(l2_gbs) && l2_bytes.is_none_or(sane) && shared_gbs.is_none_or(sane) && [s2, s8, s32, gather, transpose, latency_ns].into_iter().all(sane) && (l2_exact == 0.0 || l2_exact == 1.0);
            if !ok {
                return None;
            }
            // The transfer numbers are NaN for a device without lanes.
            let transfer = if h2d.is_nan() {
                None
            } else if sane(h2d) && sane(d2h) && (0.0..=1.0).contains(&derate) {
                Some(TransferModel::new(h2d, d2h, derate))
            } else {
                return None;
            };
            Some(MemoryModel::new(l2_bytes.map(|bytes| bytes as u64), l2_exact == 1.0, l2_gbs, shared_gbs, [s2, s8, s32], gather, transpose, latency_ns).with_transfer(transfer))
        };
        let model = CostModel::new(bandwidth_gbs, f32_ops_per_ns, df32_factor, f64_factor);
        (sane(bandwidth_gbs) && sane(f32_ops_per_ns) && sane(df32_factor) && f64_factor.is_none_or(sane)).then_some((model, memory))
    }

    /// Stores the cost model and the memory model measured for this device and driver (the first of the 18 numbers, once the launch cost, stays NaN: a reader skips it).
    pub fn store_calibration(&self, model: &CostModel, memory: Option<&MemoryModel>) {
        let mut numbers = vec![f64::NAN, model.bandwidth_gbs, model.f32_ops_per_ns, model.df32_factor, model.f64_factor.unwrap_or(f64::NAN)];
        match memory {
            Some(m) => numbers.extend([
                m.l2_bytes.map_or(f64::NAN, |bytes| bytes as f64),
                m.l2_gbs,
                m.shared_gbs.unwrap_or(f64::NAN),
                m.strided_factor[0],
                m.strided_factor[1],
                m.strided_factor[2],
                m.gather_factor,
                m.transpose_factor,
                m.latency_ns,
                f64::from(u8::from(m.l2_exact)),
                m.transfer.map_or(f64::NAN, |t| t.h2d_gbs),
                m.transfer.map_or(f64::NAN, |t| t.d2h_gbs),
                m.transfer.map_or(f64::NAN, |t| t.overlap_derate),
            ]),
            None => numbers.extend([f64::NAN; 13]),
        }
        let bytes: Vec<u8> = numbers.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.store_blob(&format!("cost-{}", self.key), COST, &bytes);
    }

    /// The keyed fields (FORMAT 3) stored after the cost and memory numbers of this device's calibration file: `(id, value)` pairs, in
    /// file order. Empty for a FORMAT 2 file, for a file that is not valid and where there is no cache. The ids and what they mean are
    /// in [`params::field`](super::params::field); a reader ignores ids it does not know.
    pub fn load_fields(&self) -> Vec<(u16, f64)> {
        let Some(bytes) = self.load_blob(&format!("cost-{}", self.key), COST) else { return Vec::new() };
        split_fields(&bytes).map_or_else(Vec::new, |(_, fields)| fields)
    }

    /// [`DiskCache::store_fields`] for one field.
    pub fn store_field(&self, id: u16, value: f64) -> bool {
        self.store_fields(&[(id, value)])
    }

    /// Stores each of `new` under its id in this device's calibration file, keeping everything else in it; whether the file was written.
    /// A field that already holds a positive number is never replaced (a measured field is not overwritten by a later, noisier run; a
    /// [`field::TRIED`](super::params::field::TRIED) marker or no entry is). Processes that store at the same time do not lose each
    /// other's fields: the file is read, extended and replaced (written aside, then renamed) while holding an advisory lock of its own.
    /// Nothing is written when there is no valid calibration file to extend (the fields belong to the numbers they were measured beside).
    pub fn store_fields(&self, new: &[(u16, f64)]) -> bool {
        let (Some(dir), stem) = (&self.dir, format!("cost-{}", self.key)) else { return false };
        let Some(_lock) = Lock::take(&dir.join(format!("{stem}.lock"))) else { return false };
        let Some(mut bytes) = self.load_blob(&stem, COST) else { return false };
        let Some((legacy, mut fields)) = split_fields(&bytes) else { return false };
        let mut changed = false;
        for &(id, value) in new {
            match fields.iter_mut().find(|(have, _)| *have == id) {
                Some(pair) if pair.1.is_finite() && pair.1 > 0.0 => {}
                Some(pair) => {
                    changed |= pair.1.to_bits() != value.to_bits();
                    pair.1 = value;
                }
                None => {
                    fields.push((id, value));
                    changed = true;
                }
            }
        }
        if !changed {
            return true;
        }
        bytes.truncate(legacy.len());
        for (id, value) in fields {
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.store_blob(&stem, COST, &bytes)
    }

    /// The memory model of this device as measured or loaded by the context that opened it first
    /// (the contexts of a device share this cache); `None` until one set it or where there is none.
    pub fn memory_model(&self) -> Option<MemoryModel> {
        self.memory.get().copied().flatten()
    }

    /// Records the memory model of this device for [`DiskCache::memory_model`]; the first call wins.
    pub fn set_memory_model(&self, memory: Option<MemoryModel>) {
        let _ = self.memory.set(memory);
    }

    /// Whether a calibration of this device and driver looked contended less than a day ago, so
    /// that it is not measured again yet.
    pub fn recently_contended(&self) -> bool {
        let Some(dir) = &self.dir else { return false };
        let path = dir.join(format!("contended-{}.bin", self.key));
        read_blob(&path, CONTENDED).is_some()
            && std::fs::metadata(&path).and_then(|meta| meta.modified()).ok().and_then(|at| at.elapsed().ok()).is_some_and(|age| age < CONTENDED_RETRY)
    }

    /// Notes that a calibration of this device and driver looked contended.
    pub fn note_contended(&self) {
        self.store_blob(&format!("contended-{}", self.key), CONTENDED, &[]);
    }

    /// Whether this device and driver were found to have a fused `fma`, if that was stored.
    pub fn load_fma(&self) -> Option<bool> {
        match self.load_blob(&format!("fma-{}", self.key), FMA)?[..] {
            [0] => Some(false),
            [1] => Some(true),
            _ => None,
        }
    }

    /// Stores whether this device and driver have a fused `fma`.
    pub fn store_fma(&self, fused: bool) {
        self.store_blob(&format!("fma-{}", self.key), FMA, &[u8::from(fused)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh empty directory under the system's temporary directory.
    fn scratch(name: &str) -> PathBuf {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!("luma-cache-unit-{name}-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn concurrent_writers_of_fields_lose_none() {
        let dir = scratch("fields-concurrent");
        let disk = Arc::new(DiskCache::open(Some(dir.clone()), "test-key".into()));
        disk.store_calibration(&CostModel::new(800.0, 20.0, 5.0, None), None);
        // Two caches over one directory stand for two processes: they share nothing but the files and the lock.
        let writers: Vec<_> = (0..2u16)
            .map(|w| {
                let disk = Arc::new(DiskCache::open(Some(dir.clone()), "test-key".into()));
                std::thread::spawn(move || {
                    for i in 0..50u16 {
                        assert!(disk.store_field(1 + w * 100 + i, f64::from(i) + 1.0));
                    }
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap();
        }
        let mut ids: Vec<u16> = disk.load_fields().iter().map(|f| f.0).collect();
        ids.sort_unstable();
        let expected: Vec<u16> = (0..2u16).flat_map(|w| (0..50u16).map(move |i| 1 + w * 100 + i)).collect();
        assert_eq!(ids, expected, "every field of both writers is in the file");
        assert!(disk.load_cost().is_some(), "the file is whole");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn blob_loads_and_kernel_builds_are_counted_only_while_counting() {
        let base = std::env::temp_dir().join(format!("luma-disk-counts-{}", std::process::id()));
        let disk = DiskCache::open(Some(base.clone()), "k".into());
        let kernels = disk.kernels("t", 1);
        assert!(disk.store_blob("a", PTX_MAGIC, b"x"));
        assert!(disk.load_blob("a", PTX_MAGIC).is_some());
        disk.note_kernel_compiled();
        assert_eq!(disk.counts(), DiskCountsSnapshot::default(), "off by default");
        disk.set_counting(true);
        assert!(disk.load_blob("a", PTX_MAGIC).is_some());
        assert!(kernels.load_blob("missing", PTX_MAGIC).is_none());
        kernels.note_kernel_loaded();
        disk.note_kernel_compiled();
        assert_eq!(disk.counts(), DiskCountsSnapshot { blob_hits: 1, blob_misses: 1, kernels_loaded: 1, kernels_compiled: 1 });
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn kernel_files_live_in_a_directory_per_revision_and_old_ones_go() {
        let base = scratch("kernels");
        std::fs::create_dir_all(&base).unwrap();
        let disk = DiskCache::open(Some(base.clone()), "k".into());
        // Flat files of an older version: kernels go, everything else stays.
        for name in ["cpu-0000000000000001.bin", "cubin-0000000000000002.bin", "cuptx-3.bin", "pick-4.bin", "ptx-5.bin"] {
            std::fs::write(base.join(name), b"old").unwrap();
        }
        assert!(disk.store_blob("cost-k", COST, b"calibration"));
        assert!(disk.store_blob("axm-0000000000000006", *b"LUMAAXM1", &[1]));
        // Another revision's directory, unused for long, and one used lately.
        let stale = base.join("cuda-k00000000000000aa");
        let recent = base.join("cuda-k00000000000000bb");
        let other_family = base.join("cpu-k00000000000000aa");
        for dir in [&stale, &recent, &other_family] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("cubin-1.bin"), b"x").unwrap();
        }
        let long_ago = std::time::SystemTime::now() - Duration::from_secs(40 * 24 * 60 * 60);
        for dir in [&stale, &other_family] {
            std::fs::File::open(dir).unwrap().set_modified(long_ago).unwrap();
        }

        // Where the files of a revision go (another directory: `kernels` starts a sweep of its own in the background).
        let elsewhere = scratch("kernels-path");
        let other = DiskCache::open(Some(elsewhere.clone()), "k".into());
        let kernels = other.kernels("cuda", 0xcc);
        assert!(kernels.store_blob("cubin-7", CUBIN_MAGIC, b"cubin"));
        assert_eq!(kernels.load_blob("cubin-7", CUBIN_MAGIC).as_deref(), Some(&b"cubin"[..]));
        assert!(elsewhere.join("cuda-k00000000000000cc").join("cubin-7.bin").exists());
        assert_eq!(other.load_blob("cubin-7", CUBIN_MAGIC), None, "kernel files are not in the base directory");
        let _ = std::fs::remove_dir_all(&elsewhere);
        std::fs::create_dir_all(base.join("cuda-k00000000000000cc")).unwrap();
        std::fs::write(base.join("cuda-k00000000000000cc").join("cubin-7.bin"), b"x").unwrap();

        sweep_kernels(&base, "cuda", "cuda-k00000000000000cc", KERNEL_DIR_MAX_AGE);
        assert!(!stale.exists(), "a revision unused for long goes");
        assert!(recent.exists(), "a revision used lately stays");
        assert!(other_family.exists(), "another backend's directories are its own sweep's");
        assert!(base.join("cuda-k00000000000000cc").join("cubin-7.bin").exists());
        for name in ["cpu-0000000000000001.bin", "cubin-0000000000000002.bin", "cuptx-3.bin", "pick-4.bin", "ptx-5.bin"] {
            assert!(!base.join(name).exists(), "{name}");
        }
        assert!(disk.load_blob("cost-k", COST).is_some());
        assert!(disk.load_blob("axm-0000000000000006", *b"LUMAAXM1").is_some());
        assert!(base.join("kernels-flat-swept").exists());
        // The flat sweep runs once per directory: later flat files (an older version still in use) are left alone.
        std::fs::write(base.join("cpu-0000000000000009.bin"), b"old").unwrap();
        sweep_kernels(&base, "cuda", "cuda-k00000000000000cc", KERNEL_DIR_MAX_AGE);
        assert!(base.join("cpu-0000000000000009.bin").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn kernels_of_a_cache_that_is_off_are_off() {
        let disk = DiskCache::open(None, "k".into());
        assert!(disk.kernels("cpu", 1).dir().is_none());
    }

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| pairs.iter().find(|(key, _)| *key == name).map(|(_, value)| OsString::from(value))
    }

    #[test]
    fn the_directory_follows_the_environment() {
        assert_eq!(resolve(env(&[("HOME", "/home/u")])), Some(PathBuf::from("/home/u/.cache/luma")));
        assert_eq!(resolve(env(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "/x")])), Some(PathBuf::from("/x/luma")));
        assert_eq!(resolve(env(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "relative")])), Some(PathBuf::from("/home/u/.cache/luma")));
        assert_eq!(resolve(env(&[("HOME", "/h"), ("XDG_CACHE_HOME", "/x"), ("LUMA_CACHE_DIR", "/d")])), Some(PathBuf::from("/d")));
        assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE_DIR", "/d"), ("LUMA_CACHE", "off")])), None);
        assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE", "0")])), None);
        assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE", "FALSE")])), None);
        assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE", "on")])), Some(PathBuf::from("/h/.cache/luma")));
        assert_eq!(resolve(env(&[])), None);
    }

    #[test]
    fn blobs_round_trip_and_damage_is_ignored() {
        let dir = scratch("blob");
        let path = dir.join("a.bin");
        assert_eq!(read_blob(&path, COST), None);
        write_blob(&path, COST, b"hello").unwrap();
        assert_eq!(read_blob(&path, COST).as_deref(), Some(&b"hello"[..]));
        assert_eq!(read_blob(&path, PIPELINES_MAGIC), None, "another magic");
        write_blob(&path, COST, b"second").unwrap();
        assert_eq!(read_blob(&path, COST).as_deref(), Some(&b"second"[..]), "replaced");
        let good = std::fs::read(&path).unwrap();
        for damaged in [good[..good.len() - 1].to_vec(), good[..HEADER - 1].to_vec(), Vec::new(), {
            let mut bytes = good.clone();
            *bytes.last_mut().unwrap() ^= 1;
            bytes
        }] {
            std::fs::write(&path, damaged).unwrap();
            assert_eq!(read_blob(&path, COST), None);
        }
        let leftovers = std::fs::read_dir(&dir).unwrap().filter(|entry| entry.as_ref().unwrap().file_name().to_string_lossy().ends_with(".tmp")).count();
        assert_eq!(leftovers, 0, "no temporary files remain");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_leave_a_valid_file() {
        let dir = scratch("race");
        let path = dir.join("race.bin");
        std::thread::scope(|scope| {
            for worker in 0..8u8 {
                let path = &path;
                scope.spawn(move || {
                    for round in 0..50u8 {
                        write_blob(path, PIPELINES_MAGIC, &vec![worker ^ round; 4096 + usize::from(round)]).unwrap();
                        if let Some(payload) = read_blob(path, PIPELINES_MAGIC) {
                            assert!(payload.windows(2).all(|pair| pair[0] == pair[1]), "a torn write was visible");
                        }
                    }
                });
            }
        });
        assert!(read_blob(&path, PIPELINES_MAGIC).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_contended_calibration_is_not_measured_again_for_a_day() {
        let dir = scratch("contended");
        let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
        assert!(!disk.recently_contended());
        disk.note_contended();
        assert!(disk.recently_contended());
        assert!(DiskCache::open(Some(dir.clone()), "test-key".into()).recently_contended(), "another process sees it");
        let file = dir.join("contended-test-key.bin");
        let old = std::time::SystemTime::now() - CONTENDED_RETRY - Duration::from_secs(60);
        std::fs::File::options().write(true).open(&file).unwrap().set_modified(old).unwrap();
        assert!(!disk.recently_contended(), "a day later it is measured again");
        assert!(!DiskCache::open(None, "test-key".into()).recently_contended(), "no directory, no note");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_tuning_file_round_trips_per_device() {
        let dir = scratch("tune");
        let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
        assert!(disk.load_tuning().is_empty());
        let win = TuneRecord { kind: 3, family: 7, strategy: 4, shape: 99, numerics: 5, caps: 3, revision: 11, variant: 0, trials: 8, median_ns: 100.5, other_ns: 140.0, ok: 1 };
        let cell = TuneRecord { kind: 1, strategy: 5, ..win };
        disk.store_tuning(&[win, cell]);
        assert_eq!(disk.load_tuning(), vec![win, cell]);
        // The same subject replaces, another is added.
        let newer = TuneRecord { revision: 12, median_ns: 90.0, ..win };
        let verdict = TuneRecord { kind: 2, variant: 77, ..win };
        disk.store_tuning(&[newer, verdict]);
        assert_eq!(disk.load_tuning(), vec![cell, newer, verdict]);
        assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_tuning().len(), 3, "a second open reads it");
        assert!(DiskCache::open(Some(dir.clone()), "other".into()).load_tuning().is_empty(), "another device");
        assert!(DiskCache::open(None, "test-key".into()).load_tuning().is_empty(), "no directory, no cache");
        let file = dir.join("tune-test-key.bin");
        write_blob(&file, *b"LUMATUN0", &[1u8; 100]).unwrap();
        assert!(disk.load_tuning().is_empty(), "another magic is ignored");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_cost_model_is_stored_per_device() {
        let dir = scratch("cost");
        let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
        assert_eq!(disk.load_cost(), None);
        let model = CostModel::new(123.0, 456.0, 7.0, None);
        disk.store_cost(&model);
        assert_eq!(disk.load_cost(), Some(model));
        assert_eq!(disk.load_calibration(), Some((model, None)));
        let with_f64 = model.with(|m| m.f64_factor = Some(9.0));
        disk.store_cost(&with_f64);
        let memory = MemoryModel::new(Some(6 << 20), true, 2000.0, Some(5000.0), [1.1, 1.9, 4.0], 7.5, 3.2, 180.0);
        disk.store_calibration(&with_f64, Some(&memory));
        assert_eq!(disk.load_calibration(), Some((with_f64, Some(memory))), "memory numbers round-trip");
        assert_eq!(disk.load_cost(), Some(with_f64));
        let unsized_memory = MemoryModel::new(Some(8 << 20), false, memory.l2_gbs, None, memory.strided_factor, memory.gather_factor, memory.transpose_factor, memory.latency_ns);
        disk.store_calibration(&with_f64, Some(&unsized_memory));
        assert_eq!(disk.load_calibration(), Some((with_f64, Some(unsized_memory))), "an inexact size round-trip");
        let no_size = MemoryModel::new(None, false, memory.l2_gbs, None, memory.strided_factor, memory.gather_factor, memory.transpose_factor, memory.latency_ns);
        disk.store_calibration(&with_f64, Some(&no_size));
        assert_eq!(disk.load_calibration(), Some((with_f64, Some(no_size))), "unknown sizes round-trip");
        let lanes = memory.with_transfer(Some(TransferModel::new(24.5, 25.5, 0.125)));
        disk.store_calibration(&with_f64, Some(&lanes));
        assert_eq!(disk.load_calibration(), Some((with_f64, Some(lanes))), "transfer numbers round-trip");
        disk.store_cost(&with_f64);
        assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_cost(), Some(with_f64), "a second open reads it");
        assert_eq!(DiskCache::open(None, "test-key".into()).load_cost(), None, "no directory, no cache");
        assert_eq!(DiskCache::open(Some(dir.clone()), "other".into()).load_cost(), None, "another device");
        let file = dir.join("cost-test-key.bin");
        write_blob(&file, *b"LUMACOS2", &[1u8; 40]).unwrap();
        assert_eq!(disk.load_cost(), None, "a LUMACOS2 file is ignored");
        write_blob(&file, *b"LUMACOS3", &[1u8; 120]).unwrap();
        assert_eq!(disk.load_cost(), None, "a LUMACOS3 file is ignored: it recalibrates once");
        std::fs::write(&file, b"garbage that is not a cost file at all").unwrap();
        assert_eq!(disk.load_cost(), None, "a corrupt file is ignored");
        write_blob(&file, COST, &[0u8; 120]).unwrap();
        assert_eq!(disk.load_cost(), None, "zeros are not a cost model");
        // FORMAT 3: keyed fields after the 18 legacy numbers; a FORMAT 2 file (just the 18) loads unchanged.
        disk.store_calibration(&with_f64, Some(&lanes));
        let legacy_bytes = read_blob(&file, COST).unwrap();
        assert_eq!(legacy_bytes.len(), COST_LEGACY);
        assert_eq!(disk.load_fields(), vec![], "a FORMAT 2 file has no fields");
        assert!(disk.store_field(2, 27_000.0));
        assert!(disk.store_field(5, 4096.0));
        assert!(disk.store_field(2, 30_000.0), "a second run is accepted");
        assert_eq!(disk.load_fields(), vec![(2, 27_000.0), (5, 4096.0)], "a measured field is not replaced by a later run");
        assert!(disk.store_field(7, -1.0));
        assert!(disk.store_field(7, 55.0), "a field that was only tried is replaced");
        assert_eq!(disk.load_fields(), vec![(2, 27_000.0), (5, 4096.0), (7, 55.0)]);
        assert_eq!(disk.load_calibration(), Some((with_f64, Some(lanes))), "the legacy numbers are untouched by fields");
        disk.store_calibration(&with_f64, Some(&lanes));
        assert!(disk.store_field(2, 27_000.0) && disk.store_field(5, 4096.0));
        let mut future = read_blob(&file, COST).unwrap();
        future.extend_from_slice(&900u16.to_le_bytes());
        future.extend_from_slice(&1.5f64.to_le_bytes());
        write_blob(&file, COST, &future).unwrap();
        assert_eq!(disk.load_fields().last(), Some(&(900, 1.5)), "unknown ids are kept in the file for their reader");
        assert_eq!(disk.load_cost(), Some(with_f64));
        write_blob(&file, COST, &[&legacy_bytes[..], &[7u8; 3]].concat()).unwrap();
        assert_eq!(disk.load_cost(), None, "a torn field is not a cost file");
        assert!(!disk.store_field(1, 1.0), "no valid file, nothing to extend");
        write_blob(&file, COST, &legacy_bytes).unwrap();
        disk.store_calibration(&with_f64, None);
        assert_eq!(disk.load_fields(), vec![], "a new calibration drops fields measured beside the old one");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipelines_are_stored_and_oversize_is_dropped() {
        let dir = scratch("pipelines");
        let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
        assert!(disk.load_pipelines().is_none());
        disk.store_pipelines(b"driver data");
        assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_pipelines().as_ref().map(PipelineBlob::data), Some(&b"driver data"[..]));
        std::fs::write(dir.join("pipelines-test-key.bin"), b"LUMAPIPE damaged").unwrap();
        assert!(disk.load_pipelines().is_none(), "a corrupt file is ignored");
        disk.store_pipelines(&vec![0u8; MAX_PIPELINES + 1]);
        assert!(!dir.join("pipelines-test-key.bin").exists(), "oversize cache removed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pipeline_cache_over_the_limit_is_not_loaded() {
        let dir = scratch("oversize");
        let path = dir.join("big.bin");
        write_blob(&path, PIPELINES_MAGIC, &vec![1u8; 1000]).unwrap();
        assert!(read_checked(&path, PIPELINES_MAGIC, 1000).is_some());
        assert!(read_checked(&path, PIPELINES_MAGIC, 999).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_checksum_sees_every_byte_and_the_length() {
        let data: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        let base = checksum(&data);
        for at in 0..data.len() {
            let mut damaged = data.clone();
            damaged[at] ^= 0x10;
            assert_ne!(checksum(&damaged), base, "byte {at}");
        }
        for len in 0..data.len() {
            assert_ne!(checksum(&data[..len]), base, "length {len}");
        }
        assert_ne!(checksum(&[0; 40]), checksum(&[0; 41]), "zeros of other lengths");
        assert_eq!(checksum(&data), base, "stable");
    }

    #[test]
    fn ptx_blobs_and_fma_round_trip() {
        let dir = scratch("ptx");
        let disk = DiskCache::open(Some(dir.clone()), "k".into());
        assert_eq!(disk.load_blob("ptx-0000000000000001", PTX_MAGIC), None);
        assert!(disk.store_blob("ptx-0000000000000001", PTX_MAGIC, b".version 8.0"));
        assert_eq!(disk.load_blob("ptx-0000000000000001", PTX_MAGIC).as_deref(), Some(&b".version 8.0"[..]));
        assert_eq!(disk.load_blob("ptx-0000000000000001", PIPELINES_MAGIC), None, "another magic");
        disk.remove_blob("ptx-0000000000000001");
        assert_eq!(disk.load_blob("ptx-0000000000000001", PTX_MAGIC), None);
        assert_eq!(disk.load_fma(), None);
        disk.store_fma(true);
        assert_eq!(disk.load_fma(), Some(true));
        disk.store_fma(false);
        assert_eq!(disk.load_fma(), Some(false));
        assert!(!DiskCache::open(None, "k".into()).store_blob("x", PTX_MAGIC, b"y"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
