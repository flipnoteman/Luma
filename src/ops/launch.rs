//! Launch geometry shared by the kernels of the library: folding a count of workgroups into a grid, and the lazy node of an operation.

use std::panic::Location;

use crate::array::Array;
use crate::context::{Context, RawArg};
use crate::error::{LumaError, Result};
use crate::gpu_type::GpuType;
use crate::jit::{self, Op, Src};
use crate::kernel::KernelCore;
use crate::shape::Shape;

use super::Outcome;

/// Splits `count` workgroups into a 2D grid within the per-dimension limit; shaders recombine
/// them as `x + y * num_workgroups.x`.
pub(crate) fn fold_workgroups(ctx: &Context, count: u32) -> Result<[u32; 3]> {
    let max = ctx.max_workgroups_per_dimension();
    let [x, y, _] = fold_grid(count, max);
    if y > max {
        return Err(LumaError::KernelGridTooLarge { workgroups: [x, y, 1], max });
    }
    Ok([x, y, 1])
}

/// The rows of the grid are as even as possible: filling the first dimension up to `max` would
/// launch a nearly empty second row for 65536 groups with the usual limit of 65535, and the
/// groups past the end that exit at once cost a measurable share of a bandwidth-bound kernel
/// (about 35 us of 340 for 2^24 elements). Fewer than `y` groups at the end are idle.
pub(crate) fn fold_grid(count: u32, max: u32) -> [u32; 3] {
    let groups = count.max(1);
    let y = groups.div_ceil(max.max(1));
    [groups.div_ceil(y), y, 1]
}

/// The workgroups of a launch with one invocation per element for `n` elements.
pub(crate) fn workgroups_1d(ctx: &Context, kernel: &KernelCore, n: u32) -> Result<[u32; 3]> {
    fold_workgroups(ctx, n.div_ceil(kernel.workgroup[0]))
}

/// Launches a kernel with one invocation per element for `n` elements (`luma.size.x = n`).
pub(crate) fn launch_1d(
    ctx: &Context,
    kernel: &KernelCore,
    n: u32,
    args: &[RawArg<'_>],
) -> Result<()> {
    ctx.launch(kernel, workgroups_1d(ctx, kernel, n)?, [n, 1, 1], args)
}

pub(crate) fn len_u32(len: usize) -> Result<u32> {
    // Array lengths were validated to fit u32 when the array was created.
    u32::try_from(len).map_err(|_| LumaError::InvalidShape(format!("{len} elements exceed u32")))
}

/// Records the lazy operation `op` on `args` as an array of `shape`. Nothing runs yet.
pub(crate) fn lazy<O: GpuType>(
    ctx: &Context,
    shape: Shape,
    op: Op,
    args: [Src; 3],
    name: &'static str,
    location: &'static Location<'static>,
) -> Outcome<Array<O>> {
    let node = jit::create(ctx, shape.len(), op, args, name, location)?;
    Ok(Array::from_node(ctx, shape, node))
}

/// The shape two operands of shapes `lhs` and `rhs` broadcast to: per axis the common extent, or
/// the other one where one side has extent 1. `None` if some axis has two different extents
/// other than 1.
pub(crate) fn broadcast_shape(lhs: Shape, rhs: Shape) -> Option<Shape> {
    let (l, r) = (lhs.dims(), rhs.dims());
    let mut out = l;
    for k in 0..4 {
        out[k] = match (l[k], r[k]) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => return None,
        };
    }
    Some(Shape::new(out))
}

#[cfg(test)]
mod tests {
    use super::fold_grid;

    #[test]
    fn folded_grids_cover_the_groups_without_a_nearly_empty_row() {
        let max = 65535u32;
        let counts = [0, 1, 2, 65534, 65535, 65536, 65537, 100_000, 131_070, 131_071, 131_072, 262_144, 1 << 20, 4_000_000, 65535 * 65535];
        for count in counts {
            let [x, y, z] = fold_grid(count, max);
            let groups = count.max(1);
            assert_eq!(z, 1);
            assert!(x >= 1 && y >= 1 && x <= max && y <= max, "{count}: {x}x{y}");
            let (grid, groups) = (u64::from(x) * u64::from(y), u64::from(groups));
            assert!(grid >= groups, "{count}: {x}x{y} does not cover");
            assert!(grid - groups < u64::from(y), "{count}: {x}x{y} leaves a nearly empty row");
        }
        assert_eq!(fold_grid(65536, max), [32768, 2, 1]);
        assert_eq!(fold_grid(65535, max), [65535, 1, 1]);
    }
}
