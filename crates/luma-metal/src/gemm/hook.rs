//! The epilogue hook of a product (`luma_core::HookId`): function 0 of its KIR module lowered by the MSL emitter, to be called where
//! the kernel stores an output.

use luma_core::kir::{KernelModule, ScalarTy};

use crate::codegen::emit;

/// The MSL of a hook and how to call it.
#[derive(Debug)]
pub struct Hook {
    /// The module's MSL up to the helper functions: the includes, the structs, `f0`.
    pub prefix: String,
    /// `(binding, parameter text)` of the extra operands `f0` reads; operand `e` is bound at `buffer(4 + e)`.
    pub operands: Vec<(u32, String)>,
    /// How many read-only operands the module declares (the launch binds them all).
    pub total_operands: u32,
    /// Names `f0` takes before `acc, row, col, n` and its scalars.
    pub context: Vec<String>,
    /// The scalars `f0` takes after the four fixed parameters.
    pub scalars: Vec<ScalarTy>,
}

/// The hook of `module` (already optimized for the target), `Err` if function 0 needs more than read-only storage operands.
pub fn lower(module: &KernelModule) -> Result<Hook, String> {
    let function = module.functions.first().ok_or("the hook module has no function")?;
    let mut scalars = Vec::new();
    for (name, ty) in function.params.iter().skip(4) {
        match ty.scalar() {
            Some(ty @ (ScalarTy::F32 | ScalarTy::U32 | ScalarTy::I32)) => scalars.push(ty),
            _ => return Err(format!("the hook's scalar `{name}` is not an f32, u32 or i32")),
        }
    }
    let msl = emit(module, None);
    let end = msl.source.find("[[max_total_threads_per_threadgroup(").ok_or("the hook's MSL has no entry point")?;
    let prefix = msl.source[..end].to_owned();
    let signature = prefix.find(" f0(").map(|at| at + 4).ok_or("the hook's MSL has no function 0")?;
    let close = signature + prefix[signature..].find(')').ok_or("the hook's MSL has an unfinished signature")?;
    let params: Vec<&str> = prefix[signature..close].split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
    let fixed = 4 + scalars.len();
    let context_len = params.len().checked_sub(fixed).ok_or("the hook's MSL lost a parameter")?;
    let mut operands = Vec::new();
    let mut context = Vec::new();
    for param in &params[..context_len] {
        let name = param.rsplit(|c: char| c.is_whitespace() || c == '*' || c == '&').next().unwrap_or(param);
        match name.strip_prefix('b').and_then(|n| n.parse::<u32>().ok()) {
            Some(binding) if module.bindings.get(binding as usize).is_some_and(|b| b.kind == luma_core::BindingKind::StorageRead) => {
                operands.push((binding, (*param).to_owned()));
            }
            _ if name == "luma" => {}
            _ => return Err(format!("the hook reads `{name}`, which a product does not bind")),
        }
        context.push(name.to_owned());
    }
    let total_operands = module.bindings.iter().filter(|b| b.kind == luma_core::BindingKind::StorageRead).count() as u32;
    Ok(Hook { prefix, operands, total_operands, context, scalars })
}
