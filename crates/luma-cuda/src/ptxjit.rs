//! The driver's own PTX compiler (`libnvidia-ptxjitcompiler`, the library `cuModuleLoadData` compiles PTX with) through its
//! `nvPTXCompiler` interface: PTX to a whole-program cubin without the CUDA toolkit.
//!
//! `cuLink` compiles PTX as a relocatable object (`ptxas -c`) and links it. That mode allocates registers under the full calling
//! convention and schedules differently: the same PTX takes 56 registers of `cuLink` against the module load's 48 (nearest-neighbour
//! search, 3-D convolution, erode/dilate), and the warp shuffles become calls of out-of-line functions. The module load compiles
//! whole-program. This compiler makes the module load's cubin, so a cubin kept on disk runs as the load of the PTX does.

use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

use libloading::Library;

#[cfg(windows)]
const CANDIDATES: &[&str] = &["nvPTXJitCompiler.dll", "nvidia-ptxjitcompiler64.dll"];
#[cfg(not(windows))]
const CANDIDATES: &[&str] = &["libnvidia-ptxjitcompiler.so.1", "libnvidia-ptxjitcompiler.so"];

type Handle = *mut c_void;
type Res = c_int;

struct PtxJit {
    create: unsafe extern "C" fn(*mut Handle, usize, *const c_char) -> Res,
    compile: unsafe extern "C" fn(Handle, c_int, *const *const c_char) -> Res,
    size: unsafe extern "C" fn(Handle, *mut usize) -> Res,
    program: unsafe extern "C" fn(Handle, *mut c_void) -> Res,
    destroy: unsafe extern "C" fn(*mut Handle) -> Res,
    // Keeps the function pointers above valid; must outlive them.
    _lib: Library,
}

fn open() -> Option<PtxJit> {
    CANDIDATES.iter().find_map(|name| {
        // SAFETY: loading the driver's own compiler library runs its initialisers, as any driver load does.
        let lib = unsafe { Library::new(name) }.ok()?;
        macro_rules! sym {
            ($n:literal) => {
                // SAFETY: the symbol is declared with the documented `nvPTXCompiler` C signature.
                match unsafe { lib.get($n) } {
                    Ok(symbol) => *symbol,
                    Err(_) => {
                        // Never unloaded, as the handle that is kept: the exit handlers the library registered must stay valid.
                        std::mem::forget(lib);
                        return None;
                    }
                }
            };
        }
        Some(PtxJit {
            create: sym!(b"nvPTXCompilerCreate\0"),
            compile: sym!(b"nvPTXCompilerCompile\0"),
            size: sym!(b"nvPTXCompilerGetCompiledProgramSize\0"),
            program: sym!(b"nvPTXCompilerGetCompiledProgram\0"),
            destroy: sym!(b"nvPTXCompilerDestroy\0"),
            _lib: lib,
        })
    })
}

fn library() -> Option<&'static PtxJit> {
    static LIB: OnceLock<Option<PtxJit>> = OnceLock::new();
    LIB.get_or_init(open).as_ref()
}

/// The library unless `LUMA_DBG_NOPTXJIT` (a debugging aid: cuLink as before) turns it off; it is loaded all the same.
fn get() -> Option<&'static PtxJit> {
    static OFF: OnceLock<bool> = OnceLock::new();
    let lib = library();
    if *OFF.get_or_init(|| std::env::var_os("LUMA_DBG_NOPTXJIT").is_some()) { None } else { lib }
}

/// Loads the driver's PTX compiler library now, once, for the whole process (it is never unloaded). Called when the device opens, before any
/// compile: what the library registers with `atexit` is then older than the exit handlers of luma (see `jit::preload_compiler`).
pub(crate) fn preload() {
    let _ = library();
}

/// Whether the driver's PTX compiler is there ([`compile`] may still fail for one PTX).
pub(crate) fn available() -> bool {
    get().is_some()
}

/// The whole-program cubin of `ptx` (NUL terminator allowed) for `sm_<major><minor>`; `None` if the compiler is missing or refuses the PTX
/// (the caller then links it).
pub(crate) fn compile(ptx: &[u8], major: i32, minor: i32) -> Option<Vec<u8>> {
    let lib = get()?;
    let ptx = ptx.strip_suffix(&[0]).unwrap_or(ptx);
    let arch = std::ffi::CString::new(format!("--gpu-name=sm_{major}{minor}")).ok()?;
    let options = [arch.as_ptr()];
    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: `ptx` outlives the handle; the handle is destroyed below on every path after `create` succeeds.
    if unsafe { (lib.create)(&mut handle, ptx.len(), ptx.as_ptr().cast()) } != 0 {
        return None;
    }
    let out = (|| {
        // SAFETY: `handle` is live; `options` holds one NUL-terminated string.
        if unsafe { (lib.compile)(handle, 1, options.as_ptr()) } != 0 {
            return None;
        }
        let mut size = 0usize;
        // SAFETY: as above; the program is copied into a buffer of the size the compiler reports.
        if unsafe { (lib.size)(handle, &mut size) } != 0 || size == 0 {
            return None;
        }
        let mut cubin = vec![0u8; size];
        (unsafe { (lib.program)(handle, cubin.as_mut_ptr().cast()) } == 0).then_some(cubin)
    })();
    // SAFETY: created above.
    unsafe { (lib.destroy)(&mut handle) };
    out
}
