//! Which backend a set of [`ContextOptions`] opens, as far as it is known before anything opens.

use luma_core::hal::{NullBackend, Persona};
use luma_core::{Backend, BackendKind};

use super::{ContextOptions, DeviceKind};

#[cfg(test)]
std::thread_local! {
    /// Whether the next persona backend this thread opens hooks the exact `f32` products (see [`super::Context::with_fma_hooks`]).
    static FMA_HOOKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The plan-only backend of `persona`.
pub(super) fn persona_backend(persona: Persona) -> Box<dyn Backend> {
    let spec = persona.spec();
    #[cfg(test)]
    let spec = luma_core::hal::NullSpec { gemm_fma_hooks: spec.gemm_fma_hooks || FMA_HOOKS.with(std::cell::Cell::get), ..spec };
    Box::new(NullBackend::new(spec))
}

#[cfg(test)]
impl super::Context {
    /// [`super::Context::with_options`] on a persona whose backend takes epilogue hooks on the exact `f32` products, which no persona does (a
    /// backend that does is Metal's).
    pub(crate) fn with_fma_hooks(options: ContextOptions) -> crate::error::Result<super::Context> {
        FMA_HOOKS.with(|hooks| hooks.set(true));
        let opened = super::Context::with_options(options);
        FMA_HOOKS.with(|hooks| hooks.set(false));
        opened
    }
}

impl ContextOptions {
    /// Whether these options open the native CPU backend: named (`LUMA_BACKEND=cpu`, a CPU persona) or implied (`LUMA_DEVICE=cpu` with the
    /// backend left to `Auto`), unlike an `Auto` that falls back to the CPU for lack of a GPU.
    pub(crate) fn opens_cpu(&self) -> bool {
        match self.persona {
            Some(persona) => persona.backend() == BackendKind::Cpu,
            None => self.backend == BackendKind::Cpu || (self.backend == BackendKind::Auto && self.device == DeviceKind::Cpu),
        }
    }
}
