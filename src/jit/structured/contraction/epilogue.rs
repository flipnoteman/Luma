//! Epilogues applied inside the product kernels.

use super::*;


// -- epilogues --

/// Whether the shader kernel that applies `applied` is built (W4): asking starts it compiling on the pool, and a kernel that is not
/// ready is not waited for: the product runs plain and the program as a pass of its own, as with a hook still compiling. The first
/// call of a site then costs what the plain product and the consumers cost, and the call that finds the kernel built switches to the
/// epilogue at the stores, for good: a first call that waited for the compile (about 4 ms on wgpu) was a first_ms 8 to 10 times that
/// of 0.5.2 (`attention/single` T2048). Kernels that fuse an operand are built where they launch.
/// A backend that compiles on the calling thread (`compiles_in_background`) has the kernel made on the pool, source and parse
/// included, and not asked of the kernel cache, which would build it here (wgpu: a first call of `ml/classic/logreg` built the kernel
/// of the epilogue at its first product, 1.5 ms, and ran the rest of the call on the route that kernel opens, which builds a chain
/// of kernels of its own).
pub(super) fn epilogue_ready(ctx: &Context, plan: &Plan, geom: Geometry, tri: bool, sides: &[MatmulSide; 2], applied: &Applied) -> bool {
    let sum = plan.slices > 1;
    if !sum && !matches!(sides, [MatmulSide::Ready(..), MatmulSide::Ready(..)]) {
        return true;
    }
    let ready = if crate::jit::compiles_in_background(ctx) {
        let kernel = if sum {
            ctx.builtin(Builtin::MatmulSumEpilogue { form: applied.form, layout: crate::matmul_sum::layout(ctx, geom.m * geom.n, plan.slices) }, "f32")
        } else {
            ctx.builtin(Builtin::matmul_epilogue(plan.tile, plan.aligned, plan.split, tri, applied.form), "f32")
        };
        // The unit tests of the kernels' epilogues want them applied at the first call (see `WAIT_FOR_EPILOGUE_KERNELS`).
        #[cfg(test)]
        if WAIT_FOR_EPILOGUE_KERNELS.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(core) = &kernel {
                while !core.raw.is_ready() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            return true;
        }
        kernel.as_ref().map_or(true, |core| core.raw.is_ready())
    } else {
        let kernel = if sum {
            ctx.jit().matmul_sum_epilogue_ahead(ctx, applied.form, crate::matmul_sum::layout(ctx, geom.m * geom.n, plan.slices))
        } else {
            ctx.jit().matmul_ahead(ctx, plan.tile, plan.aligned, plan.split, tri, applied.form)
        };
        #[cfg(test)]
        if WAIT_FOR_EPILOGUE_KERNELS.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        // A kernel that failed to build is asked for at the launch, which reports it.
        kernel.map_or(true, |core| core.is_some())
    };
    if ctx.jit().recording_decisions() {
        ctx.jit().note_decision(crate::profile::Decision::new("epilogue", std::panic::Location::caller(), crate::profile::DecisionSite::Epilogue, format!("epilogue kernel ready {ready} (slices {}, sides ready {})", plan.slices, matches!(sides, [MatmulSide::Ready(..), MatmulSide::Ready(..)]))));
    }
    ready
}

/// Tests only: whether [`epilogue_ready`] waits for the kernel to be built (the default of the unit tests) or falls back to the plain
/// product while it is not ready, as it does everywhere else.
#[cfg(test)]
pub(crate) static WAIT_FOR_EPILOGUE_KERNELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// An epilogue a launch applies at the stores of its kernel: the interned form that holds its structure (`ContractForm`), the storages
/// of its inputs in the order of the program, and the words of its scalars.
pub(super) struct Applied {
    pub(super) form: u32,
    pub(super) inputs: Vec<Arc<Storage>>,
    pub(super) scalars: Vec<u32>,
}

/// The longest epilogue the shader kernels apply at their stores: a longer one (a `gelu` after the bias is ten instructions with a
/// `tanh`) lengthens the store stage of the tile kernels more than its separate pass costs (wgpu, RTX 3090, `dense/gelu` 1024^3: 1.14 x
/// the separate pass), while the short ones (`relu(acc + bias)`) win 5 to 30 %.
pub(crate) const SHADER_EPILOGUE_INSTRS: usize = 6;

/// Whether the shader kernels can apply `program`: one stored value, and per element `f32` arithmetic of the operations the elementwise
/// kernels write inline (no helper functions, no bit operations), over `f32` inputs and scalars.
/// Whether one step of `kind` is an instruction the kernels take (see [`epilogue_fits`], which checks the whole program).
pub(crate) fn step_fits(kind: OpKind) -> bool {
    match kind {
        OpKind::Unary(op) => !op.needs_helper() && !op.is_bitwise(),
        OpKind::Binary(op) => !op.needs_helper() && !op.is_bitwise(),
        OpKind::Compare(_) | OpKind::Clamp | OpKind::Powf | OpKind::Select => true,
        _ => false,
    }
}

pub(crate) fn epilogue_fits(program: &EpiProgram, cap: usize) -> bool {
    use crate::jit::program::Instr;
    let f32_instr = |instr: &Instr| {
        let kind = match instr.op.kind {
            OpKind::Unary(op) => !op.needs_helper() && !op.is_bitwise(),
            OpKind::Binary(op) => !op.needs_helper() && !op.is_bitwise(),
            OpKind::Compare(_) | OpKind::Clamp | OpKind::Powf | OpKind::Select => true,
            _ => false,
        };
        let args_ok = instr.args.iter().enumerate().all(|(at, arg)| match arg {
            Ref::Unused => true,
            Ref::Sub(_) => false,
            _ => instr.op.operand_ty(at) == ElemTy::F32 || (at == 0 && matches!(instr.op.kind, OpKind::Select)),
        });
        kind && args_ok && instr.op.ty == ElemTy::F32
    };
    program.outputs.len() == 1
        && program.instrs.len() <= cap
        && program.uses_acc()
        && program.validate(0).is_ok()
        && program.instrs.iter().all(f32_instr)
        && program.instrs.get(program.outputs[0] as usize).is_some_and(|instr| instr.op.out_ty() == ElemTy::F32)
        && program.inputs.iter().all(|input| input.ty == ElemTy::F32)
        && program.scalars.iter().all(|scalar| scalar.ty == ElemTy::F32)
}

/// The epilogue of `view` as `plan` can apply it: at the stores of the product, or, split over K, in the kernel that sums the slices
/// ([`Builtin::MatmulSumEpilogue`]); the program is one the kernels take ([`epilogue_fits`]) and its inputs are evaluated arrays of the extent their map reads. `None` runs the product
/// plain, for the caller to apply the program as a separate pass.
pub(super) fn epilogue_of(view: &ContractionView<'_>, geom: Geometry) -> Result<Option<Applied>, Failure> {
    let Some(program) = view.epilogue else { return Ok(None) };
    if !epilogue_fits(program, view.lhs.context().tuning().force_chain.epilogue_cap(SHADER_EPILOGUE_INSTRS)) {
        return Ok(None);
    }
    let (m, n) = (u64::from(geom.m), u64::from(geom.n));
    let mut inputs = Vec::with_capacity(program.inputs.len());
    for input in &program.inputs {
        let storage = match &input.src {
            Src::Buffer(storage) => Arc::clone(storage),
            Src::Node(node) => match node.force() {
                Ok(storage) => Arc::clone(storage),
                Err(error) => return Err(Failure::Inherited(Arc::clone(error))),
            },
            Src::Scalar(_) => return Ok(None),
        };
        let needed = match input.map {
            EpiMap::Point => m * n,
            EpiMap::AlongRows => m,
            EpiMap::AlongCols => n,
            EpiMap::Scalar => 1,
        };
        if storage.segments() != 1 || (storage.len() as u64) < needed {
            return Ok(None);
        }
        inputs.push(storage);
    }
    let form = crate::jit::comprehension::lower::contract::intern_form(crate::jit::comprehension::lower::contract::ContractForm::with_epilogue(program.key()));
    let scalars = program.scalars.iter().map(|scalar| scalar.bits as u32).collect();
    Ok(Some(Applied { form, inputs, scalars }))
}
