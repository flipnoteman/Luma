//! The host ISA the machine code is generated for: the Cranelift target (optimised and not), and the key that names it in disk-cache keys.

use super::*;

fn build_isa(speed: bool) -> Result<OwnedTargetIsa, BackendError> {
    let err = |e: &dyn std::fmt::Display| BackendError::ShaderCompile(e.to_string());
    let mut flags = settings::builder();
    flags
        .set("opt_level", if speed { "speed" } else { "none" })
        .map_err(|e| err(&e))?;
    flags.set("is_pic", "true").map_err(|e| err(&e))?;
    flags
        .set("enable_verifier", if speed { "true" } else { "false" })
        .map_err(|e| err(&e))?;
    let isa_builder =
        cranelift_native::builder().map_err(|e| BackendError::ShaderCompile(e.to_string()))?;
    isa_builder
        .finish(settings::Flags::new(flags))
        .map_err(|e| err(&e))
}

pub(super) static ISA_SPEED: LazyLock<Result<OwnedTargetIsa, BackendError>> =
    LazyLock::new(|| build_isa(true));
pub(super) static ISA_FAST: LazyLock<Result<OwnedTargetIsa, BackendError>> =
    LazyLock::new(|| build_isa(false));

static ISA_KEY: LazyLock<String> = LazyLock::new(|| match ISA_SPEED.as_ref() {
    Ok(isa) => {
        let feats: Vec<String> = isa
            .isa_flags()
            .iter()
            .map(|v| format!("{}={}", v.name, v.value_string()))
            .collect();
        format!(
            "rev5-{}-{}-{}",
            isa.triple(),
            cranelift_codegen::VERSION,
            feats.join(",")
        )
    }
    Err(e) => format!("unsupported-{e}"),
});

/// Stable description of the host ISA and codegen version, for disk-cache keys.
pub fn host_isa_key() -> String {
    ISA_KEY.clone()
}
