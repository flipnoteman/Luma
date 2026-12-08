//! Aligned host buffers (`AlignedBuf`) and executable memory (`ExecBlob`).

use std::fmt;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::mem::MaybeUninit;
use std::ptr::NonNull;

use luma_core::{BackendError, NativeBuffer};

use crate::abi::WorkgroupFn;

use super::{BUF_ALIGN, HUGE_PAGE_MIN};

/// 64-byte-aligned, zero-initialised host buffer.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
    size: usize,
    /// Set for a buffer over memory it does not own ([`AlignedBuf::borrowed`]): what keeps it alive.
    keepalive: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

// SAFETY: the buffer is plain owned heap memory; synchronisation of contents is the caller's job.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("size", &self.size)
            .finish()
    }
}

impl NativeBuffer for AlignedBuf {}

impl AlignedBuf {
    pub fn new(size: u64) -> Option<Self> {
        let len = usize::try_from(size).ok()?;
        let alloc_bytes = len.max(BUF_ALIGN).checked_next_multiple_of(BUF_ALIGN)?;
        let layout = Layout::from_size_align(alloc_bytes, BUF_ALIGN).ok()?;
        // SAFETY: layout has non-zero size.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
        if alloc_bytes >= HUGE_PAGE_MIN {
            // SAFETY: the range is the live allocation just made.
            let region = unsafe {
                std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<MaybeUninit<u8>>(), alloc_bytes)
            };
            luma_core::hal::advise_huge_pages(region);
        }
        Some(Self {
            ptr,
            layout,
            size: len,
            keepalive: None,
        })
    }

    /// A buffer over `len` bytes at `ptr`, memory it does not own: `keepalive` holds it until the
    /// buffer is dropped. `None` unless `ptr` is 16-byte aligned (the kernels' packet loads).
    ///
    /// # Safety
    /// `ptr..ptr + len` must stay valid for reads (and writes, if a kernel writes it) while
    /// `keepalive` lives, and nothing else may write it while a launch reads it.
    pub unsafe fn borrowed(
        ptr: *mut u8,
        len: u64,
        keepalive: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<Self> {
        let size = usize::try_from(len).ok()?;
        if size == 0 || ptr.align_offset(16) != 0 {
            return None;
        }
        Some(Self {
            ptr: NonNull::new(ptr)?,
            layout: Layout::from_size_align(size, 1).ok()?,
            size,
            keepalive: Some(keepalive),
        })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// # Safety
    /// `len <= self.len()` and no concurrent writer may alias the range.
    pub unsafe fn as_slice(&self, len: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    /// # Safety
    /// `len <= self.len()` and the caller must guarantee exclusive access to the range.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice(&self, len: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    /// # Safety
    /// Same contract as [`Self::as_mut_slice`].
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_uninit_slice_mut(&self, len: usize) -> &mut [MaybeUninit<u8>] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<MaybeUninit<u8>>(), len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.keepalive.is_some() {
            return;
        }
        // SAFETY: allocated in `new` with this exact layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Machine code in an executable mapping.
pub struct ExecBlob {
    ptr: *mut u8,
    map_len: usize,
    bytes: Box<[u8]>,
}

// SAFETY: the mapping is immutable (read+execute) after construction.
unsafe impl Send for ExecBlob {}
unsafe impl Sync for ExecBlob {}

impl fmt::Debug for ExecBlob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecBlob")
            .field("len", &self.bytes.len())
            .finish()
    }
}

#[cfg(unix)]
fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if n > 0 { n as usize } else { 4096 }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, ty: u32, protect: u32) -> *mut c_void;
        pub fn VirtualProtect(addr: *mut c_void, size: usize, new: u32, old: *mut u32) -> i32;
        pub fn VirtualFree(addr: *mut c_void, size: usize, ty: u32) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn FlushInstructionCache(process: *mut c_void, addr: *const c_void, size: usize)
        -> i32;
    }
}

impl ExecBlob {
    pub fn new(code: &[u8]) -> Result<Self, BackendError> {
        if code.is_empty() {
            return Err(BackendError::ShaderCompile(
                "empty machine code blob".into(),
            ));
        }
        let ptr = Self::map_exec(code)?;
        let map_len = Self::map_len(code.len());
        Ok(Self {
            ptr,
            map_len,
            bytes: code.into(),
        })
    }

    #[cfg(unix)]
    fn map_len(code_len: usize) -> usize {
        code_len.max(4096).next_multiple_of(page_size())
    }

    #[cfg(windows)]
    fn map_len(code_len: usize) -> usize {
        code_len
    }

    #[cfg(unix)]
    fn map_exec(code: &[u8]) -> Result<*mut u8, BackendError> {
        let map_len = Self::map_len(code.len());
        // SAFETY: anonymous private mapping; arguments are valid.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(BackendError::ShaderCompile(format!(
                "mmap of {map_len} bytes for machine code failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `raw` maps `map_len >= code.len()` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), raw.cast::<u8>(), code.len()) };
        // SAFETY: `raw`/`map_len` describe the mapping created above.
        if unsafe { libc::mprotect(raw, map_len, libc::PROT_READ | libc::PROT_EXEC) } != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: unmapping our own mapping.
            unsafe { libc::munmap(raw, map_len) };
            return Err(BackendError::ShaderCompile(format!(
                "mprotect(RX) for machine code failed: {err}"
            )));
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn sys_icache_invalidate(start: *const std::ffi::c_void, len: usize);
            }
            // SAFETY: range lies within the mapping.
            unsafe { sys_icache_invalidate(raw, code.len()) };
        }
        #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn __clear_cache(start: *mut std::ffi::c_void, end: *mut std::ffi::c_void);
            }
            // SAFETY: range lies within the mapping.
            unsafe { __clear_cache(raw, raw.cast::<u8>().add(code.len()).cast()) };
        }
        Ok(raw.cast::<u8>())
    }

    #[cfg(windows)]
    fn map_exec(code: &[u8]) -> Result<*mut u8, BackendError> {
        use win::*;
        let fail = |what: &str| {
            BackendError::ShaderCompile(format!(
                "{what} for machine code failed: {}",
                std::io::Error::last_os_error()
            ))
        };
        // SAFETY: plain Win32 calls on a region we allocate and own.
        unsafe {
            let raw = VirtualAlloc(
                std::ptr::null_mut(),
                code.len(),
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if raw.is_null() {
                return Err(fail("VirtualAlloc"));
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), raw.cast::<u8>(), code.len());
            let mut old = 0u32;
            if VirtualProtect(raw, code.len(), PAGE_EXECUTE_READ, &mut old) == 0 {
                let err = fail("VirtualProtect");
                VirtualFree(raw, 0, MEM_RELEASE);
                return Err(err);
            }
            FlushInstructionCache(GetCurrentProcess(), raw, code.len());
            Ok(raw.cast::<u8>())
        }
    }

    pub fn as_fn(&self) -> WorkgroupFn {
        // SAFETY: the mapping holds a complete `extern "C" fn(*const WorkgroupCtx)` entry at offset 0.
        unsafe { std::mem::transmute::<*const u8, WorkgroupFn>(self.ptr) }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for ExecBlob {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: unmapping the mapping created in `new`.
        unsafe {
            libc::munmap(self.ptr.cast(), self.map_len);
        }
        #[cfg(windows)]
        // SAFETY: releasing the region allocated in `new`.
        unsafe {
            let _ = self.map_len;
            win::VirtualFree(self.ptr.cast(), 0, win::MEM_RELEASE);
        }
    }
}
