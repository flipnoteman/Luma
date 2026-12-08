//! Which backend a set of [`ContextOptions`] opens, as far as it is known before anything opens.

use luma_core::BackendKind;

use super::{ContextOptions, DeviceKind};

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
