//! Parsing and validating WGSL, reflecting its bindings and building the skeleton of the kernel module.

use naga::Handle;

use crate::kir::ir::*;
use crate::hal::{BackendError, BindingInfo, BindingKind, Features};

use super::{PRELUDE, VIEW_PRELUDE};
use super::ctx::Lowerer;

/// The bindings `module`'s entry point reaches (directly or through the functions it calls):
/// `(declared, None)` when it reaches all of them, `(declared, Some(mask))` otherwise.
pub fn used_bindings(module: &KernelModule) -> (usize, Option<Box<[bool]>>) {
    let declared = module.bindings.len();
    let reachable = module.reachable_functions();
    let mut mask = vec![false; declared];
    let mut mark = |b: u32| {
        if let Some(slot) = mask.get_mut(b as usize) {
            *slot = true;
        }
    };
    // A filtered or gathering fetch needs the sampler the kernel declares.
    let samplers: Vec<u32> = module.bindings.iter().enumerate().filter(|(_, b)| b.kind == BindingKind::Sampler).map(|(i, _)| i as u32).collect();
    let mut scan = |block: &[Stmt]| {
        walk_stmts(block, &mut |s| {
            match s {
                Stmt::Store { binding, .. } => mark(*binding),
                Stmt::Assign { dst, .. } => {
                    if let Some(b) = dst.storage_binding() {
                        mark(b);
                    }
                }
                Stmt::AtomicStore { target, .. } | Stmt::AtomicRmw { target, .. } | Stmt::AtomicCompareExchange { target, .. } => {
                    if let AtomicTarget::Storage { binding, .. } = target {
                        mark(*binding);
                    }
                }
                _ => {}
            }
            s.for_each_expr(&mut |e| {
                e.walk(&mut |x| match x {
                    Expr::Load { binding, .. }
                    | Expr::StorageRead { binding, .. }
                    | Expr::UniformRead { binding, .. }
                    | Expr::ArrayLength { binding }
                    | Expr::Texture { op: TextureOp::Load, binding, .. } => mark(*binding),
                    Expr::Texture { binding, .. } => {
                        mark(*binding);
                        samplers.iter().for_each(|&s| mark(s));
                    }
                    Expr::AtomicLoad { target: AtomicTarget::Storage { binding, .. }, .. } => mark(*binding),
                    _ => {}
                })
            });
        });
    };
    scan(&module.entry_body);
    for (f, live) in module.functions.iter().zip(&reachable) {
        if *live {
            scan(&f.body);
        }
    }
    let all = mask.iter().all(|&b| b);
    (declared, (!all).then(|| mask.into_boxed_slice()))
}

/// What naga may accept in a kernel: the shader features the device was opened with.
fn shader_capabilities(features: Features) -> naga::valid::Capabilities {
    use naga::valid::Capabilities as Caps;
    // `pack2x16float` / `unpack2x16float` (the half-float conversions) need no device feature on a GPU.
    let mut caps = Caps::SHADER_FLOAT16_IN_FLOAT32;
    if features.contains(Features::SUBGROUP) {
        caps |= Caps::SUBGROUP | Caps::SUBGROUP_BARRIER;
    }
    if features.contains(Features::SHADER_F16) {
        caps |= Caps::SHADER_FLOAT16;
    }
    if features.contains(Features::SHADER_F64) {
        caps |= Caps::FLOAT64;
    }
    if features.contains(Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        caps |= Caps::COOPERATIVE_MATRIX;
    }
    caps
}

pub(super) fn reflect_kind(module: &naga::Module, var: &naga::GlobalVariable) -> Option<BindingKind> {
    match var.space {
        naga::AddressSpace::Uniform => Some(BindingKind::Uniform),
        naga::AddressSpace::Storage { access } if access.contains(naga::StorageAccess::STORE) => Some(BindingKind::StorageReadWrite),
        naga::AddressSpace::Storage { .. } => Some(BindingKind::StorageRead),
        // `texture_2d<f32>` and `sampler`; every other handle type has no luma binding.
        naga::AddressSpace::Handle => match module.types[var.ty].inner {
            naga::TypeInner::Image {
                dim: naga::ImageDimension::D2,
                arrayed: false,
                class: naga::ImageClass::Sampled { kind: naga::ScalarKind::Float, multi: false },
            } => Some(BindingKind::Texture2d),
            naga::TypeInner::Sampler { comparison: false } => Some(BindingKind::Sampler),
            _ => None,
        },
        _ => None,
    }
}

/// Parses, validates, reflects and lowers `source`'s compute entry point `entry`.
///
/// Returns the validated naga module (for a backend that consumes naga directly), the lowered
/// [`KernelModule`], the reflected bindings the entry point uses (one per launch argument it
/// binds), the number of arguments a launch passes and, for trusted kernels that leave some
/// declared argument unread, the mask of those it reads.
///
/// A module that uses cooperative matrices (only possible when `features` has
/// [`Features::EXPERIMENTAL_COOPERATIVE_MATRIX`]) is not lowered: its [`KernelModule`] holds the
/// bindings and an empty body, for the backend that compiles the naga module itself.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn parse_wgsl(
    source: &str,
    entry: &str,
    requested_workgroup: Option<[u32; 3]>,
    features: Features,
    max_workgroup_size: [u32; 3],
    max_workgroup_invocations: u32,
    max_dynamic_uniforms: u32,
    trusted: bool,
) -> Result<(naga::Module, KernelModule, Vec<BindingInfo>, usize, Option<Box<[bool]>>), BackendError> {
    if !features.contains(Features::EXPERIMENTAL_COOPERATIVE_MATRIX) && source.contains("wgpu_cooperative_matrix") {
        return Err(BackendError::Unsupported("cooperative matrix requires the wgpu backend".into()));
    }
    let combined = if !trusted && source.contains("LumaView") {
        format!("{source}\n{PRELUDE}{VIEW_PRELUDE}")
    } else {
        format!("{source}\n{PRELUDE}")
    };
    let module = naga::front::wgsl::parse_str(&combined).map_err(|e| BackendError::ShaderCompile(e.emit_to_string(&combined)))?;

    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), shader_capabilities(features));
    let info = validator.validate(&module).map_err(|e| BackendError::ShaderCompile(e.emit_to_string(&combined)))?;

    let (entry_index, entry_point) = module
        .entry_points
        .iter()
        .enumerate()
        .find(|(_, ep)| ep.name == entry && ep.stage == naga::ShaderStage::Compute)
        .ok_or_else(|| {
            let available: Vec<&str> =
                module.entry_points.iter().filter(|ep| ep.stage == naga::ShaderStage::Compute).map(|ep| ep.name.as_str()).collect();
            BackendError::KernelEntryPoint(format!("No @compute entry point `{entry}`; compute entry points: {available:?}"))
        })?;

    // Bindings: group 0 belongs to luma, user resources must be in group 1 with binding
    // numbers 0..n. Only the globals the entry point uses count (directly or through the
    // functions it calls), so one module can hold several entry points with different bindings.
    let used = info.get_entry_point(entry_index);
    let mut user: Vec<(u32, BindingInfo, Handle<naga::GlobalVariable>)> = Vec::new();
    // The @group(1) variables the module declares, used or not.
    let mut declared: Vec<(u32, Handle<naga::GlobalVariable>)> = Vec::new();
    for (handle, var) in module.global_variables.iter() {
        let Some(rb) = var.binding else { continue };
        if trusted && rb.group == 1 {
            declared.push((rb.binding, handle));
        }
        if used[handle].is_empty() {
            continue;
        }
        let name = var.name.clone().unwrap_or_default();
        if rb.group == 0 {
            if name == "luma" && rb.binding == 0 {
                continue;
            }
            return Err(BackendError::KernelBinding(format!(
                "`{name}` is in @group(0), which luma reserves for the grid uniform; \
                 declare kernel arguments in @group(1)"
            )));
        }
        if rb.group != 1 {
            return Err(BackendError::KernelBinding(format!("`{name}` is in @group({}); kernel arguments must be in @group(1)", rb.group)));
        }
        let kind = reflect_kind(&module, var)
            .ok_or_else(|| BackendError::KernelBinding(format!("`{name}` is neither a storage buffer, a uniform, a `texture_2d<f32>` nor a `sampler`")))?;
        let inner = &module.types[var.ty].inner;
        let (element_stride, min_size) = match kind {
            BindingKind::Uniform => (None, inner.try_size(module.to_ctx())),
            _ => (
                match inner {
                    naga::TypeInner::Array { stride, .. } => Some(*stride),
                    _ => None,
                },
                None,
            ),
        };
        user.push((rb.binding, BindingInfo { name, kind, element_stride, min_size }, handle));
    }
    user.sort_by_key(|(binding, ..)| *binding);
    let (declared_count, used_mask, decl_order) = if trusted {
        // Luma's launches pass one argument per variable the source declares, numbered 0..n; the
        // kernel binds those the entry point reads.
        declared.sort_unstable_by_key(|(binding, _)| *binding);
        for (expected, (binding, _)) in declared.iter().enumerate() {
            if *binding != expected as u32 {
                return Err(BackendError::KernelBinding(format!(
                    "the @group(1) variables of `{entry}` must be numbered 0..n, but @binding({binding}) \
                     is where @binding({expected}) was expected"
                )));
            }
        }
        let mask: Box<[bool]> =
            (0..declared.len() as u32).map(|binding| user.iter().any(|(used, ..)| *used == binding)).collect();
        let all = mask.iter().all(|&bound| bound);
        let order: Vec<_> = declared.iter().map(|(_, h)| *h).collect();
        (declared.len(), (!all).then_some(mask), order)
    } else {
        for (expected, (binding, info, _)) in user.iter().enumerate() {
            if *binding != expected as u32 {
                return Err(BackendError::KernelBinding(format!(
                    "the @group(1) bindings used by entry point `{entry}` must be numbered 0..n in \
                     argument order, but `{}` is @binding({binding}) where @binding({expected}) \
                     was expected",
                    info.name
                )));
            }
        }
        (user.len(), None, user.iter().map(|(_, _, h)| *h).collect())
    };
    let infos: Vec<BindingInfo> = user.into_iter().map(|(_, info, _)| info).collect();

    if entry_point.workgroup_size_overrides.is_some() {
        return Err(BackendError::KernelWorkgroup("workgroup sizes that depend on `override` constants are not supported".into()));
    }
    let workgroup = entry_point.workgroup_size;
    if workgroup.contains(&0) {
        return Err(BackendError::KernelWorkgroup(format!("@workgroup_size{workgroup:?} has a zero dimension")));
    }
    if let Some(requested) = requested_workgroup
        && requested != workgroup
    {
        return Err(BackendError::KernelWorkgroup(format!(
            "requested {requested:?} but the shader declares @workgroup_size{workgroup:?}"
        )));
    }
    let invocations = workgroup.iter().fold(1u64, |total, &d| total.saturating_mul(u64::from(d)));
    if workgroup.iter().zip(max_workgroup_size).any(|(&d, max)| d > max) || invocations > u64::from(max_workgroup_invocations) {
        return Err(BackendError::KernelWorkgroup(format!(
            "{workgroup:?} exceeds the device limits (per dimension {max_workgroup_size:?}, \
             {max_workgroup_invocations} invocations in total)"
        )));
    }

    // The grid and every user uniform are bound at dynamic offsets into the uniform arena.
    let uniforms = infos.iter().filter(|b| b.kind == BindingKind::Uniform).count() as u32;
    if uniforms + 1 > max_dynamic_uniforms {
        return Err(BackendError::KernelBinding(format!(
            "{uniforms} uniform arguments exceed the device limit of {max_dynamic_uniforms_minus_one} dynamic uniform buffers \
             per kernel (one is used by luma's grid)",
            max_dynamic_uniforms_minus_one = max_dynamic_uniforms.saturating_sub(1)
        )));
    }

    let uses_coop = module.types.iter().any(|(_, t)| matches!(t.inner, naga::TypeInner::CooperativeMatrix { .. }));
    let mut kernel = if uses_coop {
        skeleton(entry, workgroup, &infos)
    } else {
        Lowerer::new(&module)?.lower(entry_index, used, &decl_order)?
    };
    kernel.workgroup_size = workgroup;
    kernel.uses_exact_f32 = module.functions.iter().any(|(_, f)| matches!(f.name.as_deref(), Some("luma_o" | "luma_bits")));
    kernel.relaxed_atomic_loads = module.functions.iter().any(|(_, f)| f.name.as_deref() == Some("luma_relaxed_atomic_loads"));
    for body in std::iter::once(&kernel.entry_body).chain(kernel.functions.iter().map(|f| &f.body)) {
        walk_stmts(body, &mut |stmt| {
            stmt.for_each_expr(&mut |expr| {
                expr.walk(&mut |node| {
                    if matches!(node, Expr::Cast { kind: CastKind::FloatToIntSat, .. }) {
                        kernel.uses_exact_f32 = true;
                    }
                });
            });
        });
    }
    Ok((module, kernel, infos, declared_count, used_mask))
}

/// A module of just bindings, for sources a backend compiles from their naga module.
fn skeleton(entry: &str, workgroup: [u32; 3], infos: &[BindingInfo]) -> KernelModule {
    KernelModule {
        label: entry.to_owned(),
        entry: entry.to_owned(),
        workgroup_size: workgroup,
        uses_exact_f32: false,
        relaxed_atomic_loads: false,
        structs: Vec::new(),
        bindings: infos
            .iter()
            .map(|i| BindingDecl {
                name: i.name.clone(),
                kind: i.kind,
                elem_ty: KirType::U32,
                is_unsized_array: i.element_stride.is_some(),
                element_stride: i.element_stride,
                min_size: i.min_size,
            })
            .collect(),
        shared: Vec::new(),
        privates: Vec::new(),
        functions: Vec::new(),
        entry_builtins: Vec::new(),
        entry_locals: Vec::new(),
        entry_body: Vec::new(),
    }
}
