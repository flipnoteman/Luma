//! Matrix products on the `simdgroup_matrix` units of Apple GPUs (`Backend::compile_gemm`): the tile menus, the validation of a
//! [`GemmSpec`](luma_core::GemmSpec) and the MSL generator. Pure text, like [`crate::codegen`]; the runtime compiles it.

mod config;
mod emit;
mod hook;

pub use config::{Config, Elem, THREADS, TILES_F32, TILES_HALF};
pub use hook::Hook;

use luma_core::GemmSpec;
use luma_core::kir::KernelModule;

/// The MSL of the product `spec` and the threadgroup size it runs on; `hook` is the module of the spec's epilogue hook.
pub fn generate(spec: &GemmSpec, hook: Option<&KernelModule>) -> Result<(String, [u32; 3]), String> {
    let config = Config::of(spec).ok_or("the product is not one of the matrix units' kernels")?;
    if spec.hook.is_some() != hook.is_some() {
        return Err("a hooked product needs the hook's module, and only a hooked product takes one".into());
    }
    let hook = hook.map(|module| hook::lower(&luma_core::kir::optimize_for_target(module, false))).transpose()?;
    Ok((emit::emit(&config, hook.as_ref()), [THREADS, 1, 1]))
}
