//! What [`super::judge`] knows of the device besides the cost model.

use super::acquire::BuiltKernels;
use super::*;

/// The per-invocation work of the kernel of a key, where known (see [`super::JitState::invocation_ops`]).
pub(crate) type InvocationOps<'a> = dyn Fn(&FusedKey) -> Option<k3::InvOps> + 'a;

/// What the staging choice knows of the device besides the cost model: the L2 bandwidth (GB/s, from the memory model), the multiprocessors
/// (`None` where unknown), the parameters of the model that challenges the choice (`None`: the incumbent decides alone, see [`decide_stage`]),
/// the work each invocation of a kernel does of its own (see [`k3::InvOps`]): `None` for a kernel nothing was built or loaded for, and the kernels
/// this process compiled (see [`StageDevice::built`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct StageDevice<'a> {
    pub(crate) l2_gbs: Option<f64>,
    pub(crate) compute_units: Option<u32>,
    pub(crate) params: Option<DeviceParams>,
    pub(crate) invocation_ops: Option<&'a InvocationOps<'a>>,
    pub(crate) margin: f64, // what the model overrides the incumbent with: see `crate::jit::verify::margin`
    /// The kernels this process compiled, which acquiring costs nothing again (see [`super::acquire::BuiltKernels`]); `None` where the
    /// judgement is not asked to price acquisition.
    pub(crate) built: Option<&'a BuiltKernels<'a>>,
}
