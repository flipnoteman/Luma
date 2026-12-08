//! `LUMA_FORCE` alternatives of the GEMM plan (`gemm-tile`, `gemm-split`, `gemm-route`): what `contraction::gemm_plan` and the fits of the
//! backend's own kernels ask. An alternative that does not fit a product is not forced on it.

use super::contraction::{fits_gemm_f32, fits_gemm_tf32, ragged_fits, tf32_here, view};
use super::strategy::{Residencies, StrategyId, Subject};
use crate::context::Context;
use crate::matmul::SLICE;
use crate::tuning::{GemmRoute, Tuning};

/// The forced tile, if it is in the backend's menu for the product.
#[inline(always)]
pub(super) fn tile(tuning: &Tuning, tiles: &[(u32, u32)]) -> Option<(u32, u32)> {
    tuning.force_gemm.tile.filter(|tile| tiles.contains(tile))
}

/// The forced split of K over `k`: `Some(None)` unsplit, `Some(Some((slices, kc)))` that many slices, `None` where nothing is forced or the
/// K is too short for that many slices or their partial sums do not fit `max_bytes`.
#[inline(always)]
pub(super) fn split(tuning: &Tuning, k: u32, out_bytes: u64, max_bytes: u64) -> Option<Option<(u32, u32)>> {
    let slices = tuning.force_gemm.split?;
    if slices == 1 {
        return Some(None);
    }
    let kc = k.div_ceil(slices).next_multiple_of(SLICE);
    let slices = k.div_ceil(kc);
    (slices >= 2 && u64::from(slices) * out_bytes <= max_bytes).then_some(Some((slices, kc)))
}

/// Whether the product has another route forced and that route fits it, which keeps `mine` out of the selection.
#[inline(always)]
pub(super) fn route_elsewhere(subject: &Subject<'_>, ctx: &Context, mine: GemmRoute) -> bool {
    match ctx.tuning().force_gemm.route {
        Some(forced) if forced != mine => forced_route_fits(subject, ctx, forced),
        _ => false,
    }
}

#[cold]
#[inline(never)]
fn forced_route_fits(subject: &Subject<'_>, ctx: &Context, forced: GemmRoute) -> bool {
    let Some(view) = view(subject) else { return false };
    let tf32 = tf32_here(view, ctx);
    let by = match (forced, tf32) {
        (GemmRoute::Aligned, true) => return fits_gemm_tf32(subject, ctx, &Residencies::DEVICE).is_some(),
        (GemmRoute::Aligned, false) => return fits_gemm_f32(subject, ctx, &Residencies::DEVICE).is_some(),
        (GemmRoute::Ragged, true) => StrategyId::GEMM_TF32_RAGGED,
        (GemmRoute::Ragged, false) => StrategyId::GEMM_F32_RAGGED,
        (GemmRoute::Padded, true) => StrategyId::GEMM_TF32_PADDED,
        (GemmRoute::Padded, false) => StrategyId::GEMM_F32_PADDED,
    };
    ragged_fits(subject, ctx, by).is_some()
}

#[cfg(test)]
mod tests {
    use super::super::contraction::gemm_plan;
    use crate::tuning::{GemmForce, Tuning};
    use luma_core::GemmUnit;

    #[test]
    fn a_forced_tile_and_split_replace_the_plan_where_they_fit() {
        const MENU: [(u32, u32); 3] = [(128, 128), (128, 64), (64, 64)];
        let with = |force: GemmForce, m, n, k| {
            let tuning = Tuning { force_gemm: force, ..Tuning::for_tests() };
            gemm_plan(m, n, k, &tuning, 4, &MENU, [false; 2], GemmUnit::Tf32, 65535, u64::MAX).unwrap()
        };
        let auto = with(GemmForce::NONE, 1024, 1024, 1024);
        assert_eq!((auto.tile.edges(), auto.slices), ((64, 64), 1));
        let tile = with(GemmForce { tile: Some((128, 128)), ..GemmForce::NONE }, 1024, 1024, 1024);
        assert_eq!((tile.tile.edges(), tile.groups), ((128, 128), [8, 8, 1]));
        // A tile outside the menu is not forced.
        assert_eq!(with(GemmForce { tile: Some((256, 256)), ..GemmForce::NONE }, 1024, 1024, 1024).tile.edges(), (64, 64));
        let split = with(GemmForce { split: Some(4), ..GemmForce::NONE }, 1024, 1024, 1024);
        assert_eq!((split.slices, split.kc, split.groups[2]), (4, 256, 4));
        assert_eq!(with(GemmForce { split: Some(1), ..GemmForce::NONE }, 128, 128, 1 << 20).slices, 1);
        assert!(with(GemmForce::NONE, 128, 128, 1 << 20).slices > 1);
    }
}
