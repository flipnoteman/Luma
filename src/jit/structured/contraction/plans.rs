//! Plans: slicing, tiles and windows.

use super::*;


// -- plans --

/// Output tiles below which a long K is split (see [`split_of`]); like [`SPLIT_GROUPS`] a count
/// for the 82 multiprocessors of an RTX 3090, raised for bigger devices ([`Tuning::scaled_up`]).
pub(super) const SPLIT_TILES: u32 = 128;
/// Shortest K that is split.
pub(super) const SPLIT_MIN_K: u32 = 4096;
/// Workgroups a split product aims for. The 4 tiles of a 64x64 product over 2^20 take 3.0 ms
/// with 256 (3 workgroups per multiprocessor of an RTX 3090, which cannot hide the latency of
/// the slices), 2.5 with 512, 2.3 with 1024, 2.27 with 2048. Raised in proportion to the
/// multiprocessors of bigger devices ([`Tuning::scaled_up`]), never lowered: unchanged on the
/// 3090, and on an RTX 3080 Laptop (48) 1024 groups beat the proportional 599 by 2.7 %.
pub(super) const SPLIT_GROUPS: u32 = 1024;
/// Smallest K a slice of a split product covers.
pub(super) const SPLIT_MIN_SLICE: u32 = 1024;
/// A product whose 128x128 output tiles number under half the compute units runs on 64x64 tiles ([`MatmulTile::T64`]): on an RTX 3090
/// (82) 512^3 (16 tiles) takes 0.067 ms against 0.107 and a 128x2048x2048 layer 0.70x, but 1024^3 (64 tiles) 0.241 against 0.194.
pub(super) const T64_MAX_TILES_DIVISOR: u32 = 2;

/// Most outputs of a product that runs as a skinny kernel when its `K` is at least
/// [`SKINNY_LONG_K`]: a 96x96 Gram matrix over 65536 samples takes 0.29 ms on an RTX 3090 against
/// 0.38 for the staged tiles, a 128x128 one 0.35 against 0.22.
pub(super) const SKINNY_MAX_OUTPUTS: u32 = 9216;
/// Most outputs for which a `K` of [`SKINNY_MIN_K`] is long enough (a 32x32 product is 2.5x
/// faster at 4096, 16 x 16 at 1M 2.4x; 64x64 over 16384 is 60% slower).
pub(super) const SKINNY_SMALL_OUTPUTS: u32 = 512;
/// Shortest K of the products with up to [`SKINNY_MAX_OUTPUTS`] outputs.
pub(super) const SKINNY_LONG_K: u32 = 65536;
/// Most outputs of one that reads its left operand along `K` (a matrix times a few vectors).
pub(super) const SKINNY_MAX_OUTPUTS_ALONG_K: u32 = 1 << 22;
/// Shortest K of a skinny product.
pub(super) const SKINNY_MIN_K: u32 = 2048;
/// Workgroups a skinny product aims for: one-hot 1M x 32 on an RTX 3090 takes 0.19 ms with 256 or
/// 1024, 0.18 with 512, 0.21 with 2048.
pub(super) const SKINNY_GROUPS: u32 = 512;
/// Smallest K a workgroup of a skinny product covers: a 64x64 product over 65536 takes 0.14 ms
/// with 256 and 0.11 with 128 or 64 (at most 512 workgroups of 256 each otherwise).
pub(super) const SKINNY_MIN_SLICE: u32 = 128;
/// Most accumulators an invocation of a skinny kernel holds.
pub(super) const SKINNY_ACCUMULATORS: u32 = 80;
/// Most `f32` of workgroup memory a skinny kernel's reduction across groups uses (16 KiB, the
/// smallest limit of the backends).
pub(super) const SKINNY_PART: u32 = 4096;
/// Tiles that read the same operand element from which a pending operand is evaluated first.
pub(super) const SKINNY_EVALUATE_READS: u32 = 8;
/// Tiles from which the staged tiles are preferred to a skinny kernel for a pending operand of several buffers (below
/// [`SKINNY_EVALUATE_READS`]). Kept: K4 replay 2.1x slower on logreg, 10 % faster on wgpu corr; see REPLAY-K4.
pub(super) const SKINNY_FUSED_READS: u32 = 4;

/// The slices a product of `tiles` output tiles over `k` is split into, and the elements of K
/// per slice (a multiple of the staged slice). Few tiles and a long K: about
/// [`SPLIT_GROUPS`] workgroups, each slice at least [`SPLIT_MIN_SLICE`] long. `None` if not split.
pub(super) fn split_of(tuning: &Tuning, tiles: u32, k: u32) -> Option<(u32, u32)> {
    if tiles >= tuning.scaled_up(SPLIT_TILES) || k < SPLIT_MIN_K {
        return None;
    }
    let wanted = tuning.scaled_up(SPLIT_GROUPS).div_ceil(tiles).min(k / SPLIT_MIN_SLICE);
    if wanted < 2 {
        return None;
    }
    let kc = k.div_ceil(wanted).next_multiple_of(SLICE);
    let slices = k.div_ceil(kc);
    (slices >= 2).then_some((slices, kc))
}

/// The skinny kernel of an `m x n` output and the workgroups that cover its tiles: the
/// invocation tile (at most [`SKINNY_ACCUMULATORS`] outputs, up to 10 rows by 8 columns) that
/// costs the least per `k`, counting a fused multiply-add as 1 and a load as 2, over all the lanes
/// of the workgroups.
///
/// A workgroup is 64 invocations, or the next power of two of the tiles if there are more (up to
/// 256); with fewer tiles than that the surplus invocations form groups that take the `k` in turn
/// (a power of two of them, so that the groups reduce pairwise). `along_k` is for a left operand
/// stored along `K`: neighbouring invocations then take neighbouring `k` (32 or 64 groups of a
/// workgroup), and the output tiles are as many workgroups as they need; the right operand is
/// then read along `K` too if it has at most 8 columns, which is all of them.
pub(super) fn skinny_tile(m: u32, n: u32, along_k: bool) -> Option<(MatmulTile, u32)> {
    let mut best: Option<((u32, u32), (MatmulTile, u32))> = None;
    let min_cols = if along_k { n } else { 1 };
    // Memory bound along `K`: a tile of at most 8 rows and 64 outputs, whose right operand's
    // columns weigh more (each is a load of its own, strided by the columns).
    let (max_rows, max_outputs) = if along_k { (8, 64) } else { (10, SKINNY_ACCUMULATORS) };
    for cols in min_cols..=n.min(8) {
        for rows in 1..=m.min(max_rows) {
            if rows * cols > max_outputs {
                continue;
            }
            let tiles = m.div_ceil(rows) * n.div_ceil(cols);
            let (width, groups) = if along_k {
                (64, if tiles >= 2 { 32 } else { 64 })
            } else {
                let width = tiles.next_power_of_two().max(64);
                if width > 256 {
                    continue;
                }
                (width, 1 << (width / tiles).ilog2())
            };
            let tile_groups = tiles.div_ceil(width / groups);
            if groups > 1 && rows * cols * width / 2 > SKINNY_PART {
                continue;
            }
            let loads = 2 * rows + if along_k && cols > 1 { 2 * cols * cols } else { 2 * cols };
            let cost = tile_groups * (width / groups) * (rows * cols + loads);
            let key = (cost, u32::MAX - rows * cols);
            if best.is_none_or(|(k, _)| key < k) {
                let tile = MatmulTile::Skinny { rows: rows as u8, cols: cols as u8, groups: groups as u8, width: width as u16, along_k };
                best = Some((key, (tile, tile_groups)));
            }
        }
    }
    best.map(|(_, tile)| tile)
}

/// Most rows of a skinny product of more than 8 columns: above, the staged tiles are faster (`Xᵀ R` of
/// 1M samples, 128 features and 20 classes on an RTX 3090: 0.78 ms tiled against 1.30 skinny; 128 x 32
/// 0.81 against 1.53; 64 x 20 1.15 tiled against 0.69 skinny, 64 x 64 2.26 against 1.53).
pub(super) const SKINNY_MAX_ROWS: u32 = 96;

/// The plan of a small output over a long K (a Gram matrix, one-hot labels times features, a
/// gradient `Xᵀ r`, a matrix times a few vectors) as a skinny kernel: `slices` of K, each its
/// own workgroups, about [`SKINNY_GROUPS`] workgroups in all, no slice shorter than
/// [`SKINNY_MIN_SLICE`]. `along_k`: the left operand is stored along `K` (see [`skinny_tile`]).
/// `None` if the product is not of that kind.
pub(super) fn skinny_plan(m: u32, n: u32, k: u32, along_k: bool, max_groups: u32, max_bytes: u64) -> Option<Plan> {
    let along_k = along_k && n <= 8;
    let outputs = u64::from(m) * u64::from(n);
    let few = if along_k {
        outputs <= u64::from(SKINNY_MAX_OUTPUTS_ALONG_K)
    } else {
        (outputs <= u64::from(SKINNY_SMALL_OUTPUTS) || (outputs <= u64::from(SKINNY_MAX_OUTPUTS) && k >= SKINNY_LONG_K)) && (m <= SKINNY_MAX_ROWS || n <= 8)
    };
    if m == 0 || n == 0 || k < SKINNY_MIN_K || !few {
        return None;
    }
    let (tile, tile_groups) = skinny_tile(m, n, along_k)?;
    let mut wanted = SKINNY_GROUPS.div_ceil(tile_groups).min(k / SKINNY_MIN_SLICE).clamp(1, max_groups);
    loop {
        let kc = k.div_ceil(wanted);
        let slices = k.div_ceil(kc);
        if wanted == 1 || u64::from(slices) * u64::from(m) * u64::from(n) * 4 <= max_bytes {
            if tile_groups > max_groups {
                return None;
            }
            return Some(Plan { tile, aligned: false, split: true, slices, kc, groups: [slices, tile_groups, 1] });
        }
        wanted /= 2;
    }
}

/// The plan of an `m x k` by `k x n` product. `along_k`: the left operand's elements along `K` are
/// neighbours in memory (not a transposed view). `max_groups` is the most workgroups per grid
/// dimension, `max_bytes` the most a buffer may hold (the split product's partial sums have to
/// fit one).
#[cfg(test)]
pub(super) fn plan(tuning: &Tuning, m: u32, n: u32, k: u32, along_k: bool, max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    if let Some(plan) = skinny_plan(m, n, k, along_k, max_groups, max_bytes) {
        return Ok(plan);
    }
    tiled_plan(tuning, m, n, k, max_groups, max_bytes)
}

/// [`plan`] with the staged tiles (never a skinny kernel).
pub(super) fn tiled_plan(tuning: &Tuning, m: u32, n: u32, k: u32, max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    tiled_plan_with(tuning, m, n, k, max_groups, max_bytes, true)
}

/// [`tiled_plan`], without the 64x64 tile if `small` is false (what runs while that kernel compiles, see `launch`).
pub(super) fn tiled_plan_with(tuning: &Tuning, m: u32, n: u32, k: u32, max_groups: u32, max_bytes: u64, small: bool) -> Result<Plan, LumaError> {
    let big = (m >= 128 && n >= 128).then(|| m.div_ceil(128).saturating_mul(n.div_ceil(128)));
    let tile = match (m >= 128, n >= 128) {
        // Fewer 128x128 tiles than the device has multiprocessors: 64x64 ones fill it (same fma chain per output, so the same bits).
        // A long K that splits fills the device with the 128x128 tiles' slices already (the 64x64 tile reads twice the operand per fma:
        // a 256x256 Gram matrix over 100000 samples took 1.4x longer on it, `datasci/table/cov_wide`).
        (true, true) if small && big.is_some_and(|tiles| tiles * T64_MAX_TILES_DIVISOR < tuning.compute_units.max(1) && split_of(tuning, tiles, k).is_none()) => MatmulTile::T64,
        (true, true) => MatmulTile::T128,
        (true, false) => MatmulTile::T128x32,
        (false, true) => MatmulTile::T32x128,
        (false, false) => MatmulTile::T32,
    };
    let (row_edge, col_edge) = tile.edges();
    let aligned = m.is_multiple_of(row_edge) && n.is_multiple_of(col_edge) && k.is_multiple_of(SLICE);
    let (columns, rows) = (n.div_ceil(col_edge), m.div_ceil(row_edge));
    let tiles = columns.saturating_mul(rows);
    let (slices, kc) = split_of(tuning, tiles, k)
        .filter(|&(slices, _)| u64::from(slices) * u64::from(m) * u64::from(n) * 4 <= max_bytes)
        .unwrap_or((1, k));
    // Row-major tile numbers (see `body`): the grid is `[columns, rows]` if that fits, else the
    // tiles are folded over it, the groups past the last tile exiting at once.
    let [x, y, _] = if columns <= max_groups && rows <= max_groups { [columns, rows, 1] } else { fold_grid(tiles, max_groups) };
    let groups = [x, y, slices];
    if groups.iter().any(|&count| count > max_groups) {
        return Err(LumaError::KernelGridTooLarge { workgroups: groups, max: max_groups });
    }
    Ok(Plan { tile, aligned, split: slices > 1, slices, kc, groups })
}

/// Output tile edges a native product chooses from, largest first (see [`native_plan`]).
pub(super) const NATIVE_EDGES: [u32; 3] = [128, 64, 32];
/// Output tiles per core a native product aims for: the cores take them as they free up.
pub(super) const NATIVE_TILES_PER_CORE: u32 = 2;
/// Smallest K a slice of a split native product covers.
pub(super) const NATIVE_SPLIT_SLICE: u32 = 1024;

/// The plan of an `m x k` by `k x n` product the backend multiplies as native code on `cores`
/// cores: the largest tile of [`NATIVE_EDGES`] that leaves [`NATIVE_TILES_PER_CORE`] tiles per
/// core, else the smallest; with fewer tiles than that and a long K, K is split over the third
/// grid dimension like [`split_of`] does (partial products summed by a second launch).
pub(super) fn native_plan(m: u32, n: u32, k: u32, cores: u32, transposed: [bool; 2], max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    let wanted = cores.max(1).saturating_mul(NATIVE_TILES_PER_CORE);
    let tiles_at = |edge: u32| m.div_ceil(edge).saturating_mul(n.div_ceil(edge));
    let edge = NATIVE_EDGES.into_iter().find(|&edge| tiles_at(edge) >= wanted).unwrap_or(NATIVE_EDGES[NATIVE_EDGES.len() - 1]);
    let (columns, rows) = (n.div_ceil(edge), m.div_ceil(edge));
    let tiles = columns.saturating_mul(rows);
    let split = (tiles < wanted && k >= 2 * NATIVE_SPLIT_SLICE).then(|| {
        let kc = k.div_ceil(wanted.div_ceil(tiles).min(k / NATIVE_SPLIT_SLICE)).next_multiple_of(SLICE);
        (k.div_ceil(kc), kc)
    });
    let (slices, kc) = split
        .filter(|&(slices, _)| slices >= 2 && u64::from(slices) * u64::from(m) * u64::from(n) * 4 <= max_bytes)
        .unwrap_or((1, k));
    let [x, y, _] = if columns <= max_groups && rows <= max_groups { [columns, rows, 1] } else { fold_grid(tiles, max_groups) };
    let groups = [x, y, slices];
    if groups.iter().any(|&count| count > max_groups) {
        return Err(LumaError::KernelGridTooLarge { workgroups: groups, max: max_groups });
    }
    Ok(Plan { tile: MatmulTile::Native { edge, lhs_t: transposed[0], rhs_t: transposed[1] }, aligned: false, split: slices > 1, slices, kc, groups })
}

/// Tiles per multiprocessor a tensor-core product aims for.
pub(crate) const GEMM_HALF_TILES_PER_SM: u32 = 4;
/// Smallest `M` and `K` of a product of the backend's own kernels (below it the tiles are mostly
/// padding), and of its `N`, except for a product of at most [`SMALL_N_MAX_M`] rows, whose few
/// columns (the classes of a classifier head) fill part of a 32-wide tile but still beat the
/// shader kernels, which launch two workgroups for them.
pub(super) const GEMM_MIN_EXTENT: usize = 32;
/// Smallest `N` of a product of at most [`SMALL_N_MAX_M`] rows.
pub(super) const SMALL_N_MIN: usize = 4;
/// Most rows of a product with `N` below [`GEMM_MIN_EXTENT`] that runs on the backend's own
/// kernels (more rows have enough tiles for the shader kernels' skinny and staged plans).
pub(super) const SMALL_N_MAX_M: usize = 4096;
/// Fewest rows of such a product: with 64 rows the extra launches (the padded operand) cost more than the shader kernels
/// (`train/sgd_small`, `adam_small` of the `ml` suite, batch 64, 11 % slower on an RTX 3080 Laptop).
pub(super) const SMALL_N_MIN_M: usize = 128;

/// The `M`, `N` and `K` of the product of `lhs` and `rhs` if the backend's aligned kernels take its
/// shapes: all multiples of 4 and at least [`GEMM_MIN_EXTENT`] (the extents are checked again by
/// [`run`]).
pub(super) fn aligned_shape(lhs: &Array<f32>, rhs: &Array<f32>) -> Option<[u32; 3]> {
    let (ld, rd) = (lhs.shape().dims(), rhs.shape().dims());
    let ok = |extent: usize, least: usize| u32::try_from(extent).ok().filter(|_| extent >= least && extent.is_multiple_of(4));
    if ld[0] != rd[1] || ld[2..].iter().chain(&rd[2..]).any(|&extent| extent != 1) {
        return None;
    }
    let few_columns = if (SMALL_N_MIN_M..=SMALL_N_MAX_M).contains(&ld[1]) { SMALL_N_MIN } else { GEMM_MIN_EXTENT };
    Some([ok(ld[1], GEMM_MIN_EXTENT)?, ok(rd[0], few_columns)?, ok(ld[0], GEMM_MIN_EXTENT)?])
}

/// Whether the backend's own kernels can take `array` as an operand: they read buffers (or the
/// transpose of one), so an operand that is an expression is evaluated first, once, which beats
/// fusing it into the old shader kernels (`relu(z) W` of 256 x 512 x 512 takes 85 us fused and 3 + 20
/// evaluated first on an RTX 3090) and lets its other readers use the buffer. Arrays split over
/// several buffers are left to the shader kernels.
pub(super) fn gemm_operand(ctx: &Context, array: &Array<f32>) -> bool {
    array.pending().is_none_or(|node| node.len() as u64 * 4 <= ctx.segment_bytes())
}

/// Output tiles below which a long K of an `f32` product of the backend's own kernels is split
/// (a count for the 82 multiprocessors of an RTX 3090, see [`Tuning::scaled_up`]), the workgroups
/// it aims for and the shortest slice. `32 x 4096 x 4096` (the weights of a small batch) takes
/// 0.16 ms split in 4 slices of 1024 by the shader kernels and 0.23 ms in 4 of 32 x 64 tiles;
/// `128 x 262144 x 128` 0.63 ms with 1024 workgroups, 1.4 with 124.
pub(super) const F32_SPLIT_TILES: u32 = 128;
pub(super) const F32_SPLIT_GROUPS: u32 = 1024;
/// Longest slice of K a split product of the backend's own kernels covers at least: an eighth of K
/// between [`GEMM_SPLIT_SLICE_MIN`] and `..._MAX` (measured on an RTX 3090 for `f32` / TF32: 256 x 512 x 12
/// 18.4 / 19.2 us unsplit, 9.2 in 4 slices of 128; 2048 x 2048 x 64 95 us unsplit, 70 in 8 slices of
/// 256, 83 in 16 of 128; 128 x 4096 x 4096 236 us in 8 slices of 512, 258 in 16 of 256; 64 x 8192 x 64
/// TF32 34 us unsplit, 10 in slices of 128; 256 x 784 x 512 28 / 28 us, 24 / 20 split).
pub(super) const GEMM_SPLIT_SLICE_DIV: u32 = 8;
pub(super) const GEMM_SPLIT_SLICE_MIN: u32 = 128;
pub(super) const F32_SPLIT_SLICE_MAX: u32 = 512;
pub(super) const GEMM_TF32_SPLIT_SLICE_MAX: u32 = 1024;
/// Shortest K that is split: 512 for a product of at most [`GEMM_SPLIT_FEW_TILES`] output tiles (a
/// few workgroups would idle most of the device and the fold of the slices is cheap against their
/// share of K), else 4096 (`f32`) / 2048 and slices of 1024 (TF32): a product of 32 to 128 tiles over
/// a K of 512 to 2048 is 5 to 40 % slower split (256 x 512 x 512 20 us unsplit, 24 split; 256 x 1024 x
/// 1024 TF32 35 us, 44 split).
pub(super) const GEMM_SPLIT_MIN_K: u32 = 512;
pub(super) const GEMM_SPLIT_FEW_TILES: u32 = 16;
pub(super) const F32_SPLIT_MIN_K: u32 = 4096;

/// The slices an `f32` product of `tiles` output tiles over `k` is split into and their length.
pub(super) fn f32_split(tuning: &Tuning, tiles: u32, k: u32, bytes: u64, max_bytes: u64) -> Option<(u32, u32)> {
    let min_k = if tiles <= tuning.scaled_up(GEMM_SPLIT_FEW_TILES) { GEMM_SPLIT_MIN_K } else { F32_SPLIT_MIN_K };
    if tiles >= tuning.scaled_up(F32_SPLIT_TILES) || k < min_k {
        return None;
    }
    let slice = (k / GEMM_SPLIT_SLICE_DIV).clamp(GEMM_SPLIT_SLICE_MIN, F32_SPLIT_SLICE_MAX);
    let wanted = tuning.scaled_up(F32_SPLIT_GROUPS).div_ceil(tiles).min(k / slice);
    if wanted < 2 {
        return None;
    }
    let kc = k.div_ceil(wanted).next_multiple_of(SLICE);
    let slices = k.div_ceil(kc);
    (slices >= 2 && u64::from(slices) * bytes <= max_bytes).then_some((slices, kc))
}

/// The rate of an `f32` kernel of `tile` (relative to the largest, at full occupancy) times the
/// share of the device `workgroups` of it fill and the share of its outputs that are not padding.
/// Measured on an RTX 3090 at 4096^3: 64 x 128 22.9 TFLOP/s, 128 x 64 and 64 x 64 21.8, 64 x 32 and
/// 32 x 64 16.5-17.3, 32 x 32 13.8 (an RTX 3080 Laptop: 9.3, 8.3-8.8, 6.0-6.7, 5.2); a workgroup is
/// 4 warps up to 128 x 64, else 2, and it takes about 8 resident warps per multiprocessor to keep
/// the multiply-add units busy (a 1024^3 product with 128 tiles of 64 x 128 runs at 18.5, with 256
/// of 64 x 64 at 16.8, with 256 of 32 x 32 at 12.5, with 64 of 64 x 128 at 6.5).
pub(super) fn f32_tile_rate(tile: (u32, u32), workgroups: u32, units: u32, useful: f64) -> f64 {
    let area = tile.0 * tile.1;
    if area >= 32768 {
        // 128 x 256: eight warps, one workgroup per multiprocessor, so the last round of workgroups counts whole (1.2 the rate of
        // 64 x 128 at 4096^3 once the lanes of a warp read 2-wavefront fragments: the best fit over 54 products on an RTX 3090 and an
        // RTX 3080 Laptop, where it was 1.15).
        let waves = f64::from(workgroups) / f64::from(units.max(1));
        return 1.2 * useful * waves / waves.ceil().max(1.0);
    }
    let (rate, warps) = match area {
        8192.. => (1.0, 4.0),
        4096.. => (0.95, 2.0),
        2048.. => (0.74, 2.0),
        _ => (0.6, 2.0),
    };
    rate * useful * (f64::from(workgroups) * warps / (f64::from(units.max(1)) * 8.0)).min(1.0)
}

/// Longest K over which a TF32 product takes the smallest tile unless the largest one fills [`TF32_SHORT_WAVES`] rounds of the device. Over
/// a short K a workgroup's time is mostly its pipeline's fill and its stores, and the 64 x 64 tile (four stages of 16, more workgroups a
/// multiprocessor) hides them better than four warps of 64 x 64 or the 88 KB stages of 128 x 64: an attention `Q K^T` of 2048 x 64 x 2048
/// runs in 31.7 us against 39.6 on 128 x 128 on an RTX 3090 (60.4 against 66.3 on an RTX 3080 Laptop), 16384 x 32 x 1024 in 85 against
/// 91 (193 against 203). Over many rounds the big tile is ahead again (8192 x 64 x 8192: 458 against 482 us on the 3090), and over a K of
/// 128 the laptop already runs it faster (2048 x 128 x 2048: 127 against 134 us).
pub(super) const TF32_SHORT_K: u32 = 64;
/// Rounds of the largest TF32 tile (two workgroups a multiprocessor) from which a short-K product keeps it (see [`TF32_SHORT_K`]).
pub(super) const TF32_SHORT_WAVES: u32 = 8;

/// The TF32 tiles (largest first) an `m x k` by `k x n` product picks from, for the kernel that copies its operands with `lanes` (`None`:
/// the 16-byte ones of the aligned kernel): all of them, except over a K of at most [`TF32_SHORT_K`] where the largest fills fewer than
/// [`TF32_SHORT_WAVES`] rounds of the device, which takes the smallest (and keeps the whole menu to [`gemm_plan`]'s rule otherwise); over
/// a longer K the one tile [`tf32_tile_time`] predicts the shortest among those with [`gemm_plan`]'s two tiles a multiprocessor (below
/// that the plan splits K into a second launch), as long as the smallest tile has them (else the plan takes it and splits K), and where
/// the 16-byte kernel's steps of 16 divide K. A forced
/// tile (`gemm-tile`) and tiles the model does not know leave the menu whole. Not a batch of products (see [`batched_tile`]): the batched
/// kernel runs short-K batches faster on 128 x 128 (`bhqd,bhkd->bhqk` of 64 products of 512 x 64 x 512: 110 against 118 us on 64 x 64 on
/// an RTX 3090, equal on an RTX 3080 Laptop).
pub(super) fn tf32_tiles<'t>(m: u32, n: u32, k: u32, tuning: &Tuning, tiles: &'t [(u32, u32)], lanes: Option<GemmLanes>) -> &'t [(u32, u32)] {
    let (Some(&(rows, cols)), Some(&(least_rows, least_cols))) = (tiles.first(), tiles.last()) else { return tiles };
    if gemm_force::tile(tuning, tiles).is_some() {
        return tiles;
    }
    let units = tuning.compute_units.max(1);
    let count = m.div_ceil(rows).saturating_mul(n.div_ceil(cols));
    if k <= TF32_SHORT_K {
        return if count < units.saturating_mul(2).saturating_mul(TF32_SHORT_WAVES) { &tiles[tiles.len() - 1..] } else { tiles };
    }
    // A K that the steps of 16 of the 16-byte kernel do not divide runs the 128 x 64 tile 20 % behind the 64 x 64 on narrow products
    // (100000 x 64 x 100: 110 against 90 us on an RTX 3090, 21 % on an RTX 3080 Laptop), which the model does not see: the old rule stays.
    if m.div_ceil(least_rows).saturating_mul(n.div_ceil(least_cols)) < units.saturating_mul(2) || (lanes.is_none() && !k.is_multiple_of(16)) {
        return tiles;
    }
    let scalar = lanes == Some(GemmLanes::Scalar);
    let mut best: Option<(usize, f64)> = None;
    for (at, &tile) in tiles.iter().enumerate() {
        // Fewer than two workgroups a multiprocessor makes the plan split K, a second launch (1001^3 ragged on the 3090: 5 % slower on
        // 128 x 128 split 2 than on the 64 x 64 it had; band_matmul_w9_dense 4096 x 512, first call 15 % slower).
        if m.div_ceil(tile.0).saturating_mul(n.div_ceil(tile.1)) < units.saturating_mul(2) {
            continue;
        }
        let Some(time) = tf32_tile_time(tile, scalar, [m, n, k], units) else { return tiles };
        if best.is_none_or(|(_, top)| time < top) {
            best = Some((at, time));
        }
    }
    best.map_or(tiles, |(at, _)| &tiles[at..=at])
}

/// Predicted time of the TF32 kernel of `tile` (`scalar`: the 4-byte lanes, else the 16-byte ones) over `[m, n, k]` on `units`
/// multiprocessors, in units of one k step of a 128 x 128 workgroup. The busiest multiprocessor runs `ceil(tiles / units)` workgroups,
/// `resident` of them at once in rounds; a round costs the workgroups' multiply-adds over `k` plus a pipeline fill of [`TF32_FILL_K`]
/// steps and the traffic of their operand panels ([`TF32_PANEL`] of a step for the 256 rows and columns of a 128 x 128 tile), and a last
/// round of fewer workgroups costs that share of it raised to [`TF32_PARTIAL_ROUND`]. `resident` follows the stages of the kernels
/// (`luma-cuda`'s `tensor::Config`): the 16-byte 128 x 128 runs two workgroups of two stages (41 KB), the 4-byte one a single workgroup of
/// three (57 KB); 128 x 64 and 64 x 128 two of three stages of 16 (44 KB), 64 x 64 two of four or, on 4-byte lanes, three of three. A
/// kernel's `rate` is its time per multiply-add relative to the 16-byte 128 x 128: the four-warp tiles' lanes of 4 bytes (copied element by
/// element) cost 14 % more, the big tile's 24 %.
///
/// Fitted over 120 products (60 on each of an RTX 3090 and an RTX 3080 Laptop: ragged and aligned sizes of 501 to 4097, short K down to
/// 128, a few layer shapes, each with every tile; `tools/tf32-grid.csv` has 9 narrow-N products more per device that the rule is checked
/// on): the geometric-mean regret of the pick against the best tile is 1.031 on the 3090 and 1.021 on the laptop over all 138, the
/// largest tile that gives two tiles a multiprocessor 1.073 and 1.028. `None` for a tile the kernels do not have.
fn tf32_tile_time(tile: (u32, u32), scalar: bool, [m, n, k]: [u32; 3], units: u32) -> Option<f64> {
    let (resident, rate) = match (tile, scalar) {
        ((128, 128), false) => (2, 1.0),
        ((128, 128), true) => (1, 1.24),
        ((128, 64) | (64, 128) | (64, 64), false) => (2, 0.9),
        ((128, 64) | (64, 128), true) => (2, 1.14),
        ((64, 64), true) => (3, 1.14),
        _ => return None,
    };
    let workgroups = m.div_ceil(tile.0).saturating_mul(n.div_ceil(tile.1));
    let busiest = workgroups.div_ceil(units);
    let (full, last) = (busiest / resident, busiest % resident);
    let rounds = f64::from(full) + if last > 0 { (f64::from(last) / f64::from(resident)).powf(TF32_PARTIAL_ROUND) } else { 0.0 };
    let (area, panel) = (f64::from(tile.0 * tile.1) / 16384.0, f64::from(tile.0 + tile.1) / 256.0);
    Some(rounds * f64::from(resident) * (area * rate * (f64::from(k) + TF32_FILL_K) + TF32_PANEL * panel * f64::from(k)))
}

/// Steps of K a round of TF32 workgroups takes besides its multiply-adds: the stages filling before the first, and the stores after the last.
const TF32_FILL_K: f64 = 150.0;
/// Time of the operand panels a workgroup reads, per step of K, for the 256 rows and columns of a 128 x 128 tile, as a share of that tile's
/// multiply-adds: the tiles with fewer panel rows per multiply-add win the larger products.
const TF32_PANEL: f64 = 0.55;
/// The exponent of the share of workgroups of a last round: a lone workgroup of two takes `0.5^0.8` = 0.57 of the round, not half.
const TF32_PARTIAL_ROUND: f64 = 0.8;

/// The factor of the predicted rate of `tile` over a K of `k` with which a plan compares it (see [`f32_tile_rate`]). The eight-warp
/// 128 x 256 tile: its pipeline (three stages of 16 where `B` runs along `n`, else four of 8) takes the time of about 40 of K (fitted over 54
/// products of both devices) before the multiply-adds run at full rate (the four-warp tiles' stages, and their several
/// workgroups a multiprocessor, hide theirs), so a short K loses to the four-warp tiles (4096 x 32 x 4096 in 107.5 us against 95.2 on
/// 64 x 128 on an RTX 3090, 225 against 211 on an RTX 3080 Laptop). It runs only where its rounds of `workgroups` (one a multiprocessor of
/// `units`) are at least [`F32_WIDE_ROUNDS_FULL`] full.
pub(super) fn f32_tile_fill(tile: (u32, u32), k: u32, workgroups: u32, units: u32) -> f64 {
    const FILL_K: f64 = 40.0;
    if tile.0 * tile.1 < 32768 {
        return 1.0;
    }
    let rounds = f64::from(workgroups) / f64::from(units.max(1));
    if rounds / rounds.ceil().max(1.0) < F32_WIDE_ROUNDS_FULL {
        return 0.0;
    }
    f64::from(k) / (f64::from(k) + FILL_K)
}

/// How full the rounds of the eight-warp `f32` tile must be (see [`f32_tile_fill`]). Its rate model counts a partial last round, and the
/// four-warp tiles run as fast where that round is less than about 80 % full (a product of 128 tiles on the 3090, 78 %: 2048^3, 8192 x
/// 512 x 2048 and 2048 x 2048 x 8192 within 1-3 % either way); from 85 % the eight-warp tile is ahead on both devices: 4096^3 on an RTX
/// 3090 (512 tiles, 89 %) 5.77 ms against 5.89, 3072^3 2.50 against 2.57, 2048^3 on an RTX 3080 Laptop (128 tiles of 48, 89 %) 1.66
/// against 1.85, 8192 x 512 x 2048 1.72 against 1.96.
pub(super) const F32_WIDE_ROUNDS_FULL: f64 = 0.85;

/// The plan of an `m x k` by `k x n` product on the backend's own kernels (tensor cores, or with
/// `exact` the ordinary cores) with one of `tiles` (largest first). Tensor-core tiles: the largest
/// that gives `half_per_sm` half tiles per multiprocessor, else the smallest; few tiles over a
/// long K split K (see [`native_plan`]). `f32` tiles: the one with the best rate, K split as
/// [`f32_split`] says (see [`f32_tile_rate`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_plan(m: u32, n: u32, k: u32, tuning: &Tuning, half_per_sm: u32, tiles: &[(u32, u32)], transposed: [bool; 2], unit: GemmUnit, max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    let exact = unit == GemmUnit::Fma;
    let units = tuning.compute_units;
    let wanted = units.max(1).saturating_mul(half_per_sm).div_ceil(2);
    let count = |&(rows, cols): &(u32, u32)| m.div_ceil(rows).saturating_mul(n.div_ceil(cols));
    let out_bytes = u64::from(m) * u64::from(n) * 4;
    let pick = || {
        if !exact {
            return tiles.iter().find(|tile| count(tile) >= wanted).or(tiles.last()).copied();
        }
        tiles
            .iter()
            .copied()
            .fold(None::<((u32, u32), f64)>, |best, tile| {
                let tile_count = count(&tile);
                let slices = f32_split(tuning, tile_count, k, out_bytes, max_bytes).map_or(1, |(slices, _)| slices);
                // The eight-warp tile is for products with many tiles: one it would split over K takes the four-warp tiles.
                if tile.0 * tile.1 >= 32768 && slices > 1 {
                    return best;
                }
                let useful = f64::from(m) * f64::from(n) / (f64::from(tile_count) * f64::from(tile.0 * tile.1));
                let rate = f32_tile_rate(tile, tile_count.saturating_mul(slices), units, useful) * f32_tile_fill(tile, k, tile_count.saturating_mul(slices), units);
                if best.is_none_or(|(_, top)| rate > top * 1.0001) { Some((tile, rate)) } else { best }
            })
            .map(|(tile, _)| tile)
    };
    let (rows, cols) = gemm_force::tile(tuning, tiles).or_else(pick).unwrap_or((128, 128));
    let (columns, row_tiles) = (n.div_ceil(cols), m.div_ceil(rows));
    let tile_count = columns.saturating_mul(row_tiles);
    let split = if let Some(forced) = gemm_force::split(tuning, k, out_bytes, max_bytes) { forced } else if exact {
        f32_split(tuning, tile_count, k, out_bytes, max_bytes)
    } else {
        let few = tile_count <= tuning.scaled_up(GEMM_SPLIT_FEW_TILES);
        let slice = if few { (k / GEMM_SPLIT_SLICE_DIV).clamp(GEMM_SPLIT_SLICE_MIN, GEMM_TF32_SPLIT_SLICE_MAX) } else { NATIVE_SPLIT_SLICE };
        let min_k = if few { GEMM_SPLIT_MIN_K } else { 2 * NATIVE_SPLIT_SLICE };
        (tile_count < wanted && k >= min_k)
            .then(|| {
                let kc = k.div_ceil(wanted.div_ceil(tile_count).min(k / slice)).next_multiple_of(SLICE);
                (k.div_ceil(kc), kc)
            })
            .filter(|&(slices, _)| slices >= 2 && u64::from(slices) * out_bytes <= max_bytes)
    };
    let (slices, kc) = split.unwrap_or((1, k));
    let groups = [columns, row_tiles, slices];
    if groups.iter().any(|&count| count > max_groups) {
        return Err(LumaError::KernelGridTooLarge { workgroups: groups, max: max_groups });
    }
    Ok(Plan { tile: MatmulTile::Gemm { rows, cols, lhs_t: transposed[0], rhs_t: transposed[1], exact }, aligned: false, split: slices > 1, slices, kc, groups })
}

/// A matrix operand that is a window of a stored matrix: the source buffer (or the expression that computes it), where the matrix
/// starts in it (`offset`, in elements), the leading dimension of the source (`ld`) and whether the buffer holds the transpose.
pub(crate) struct MatrixWindow {
    pub(crate) src: Src,
    pub(crate) offset: u32,
    pub(crate) ld: u32,
    pub(crate) transposed: bool,
}

/// The window of a stored matrix that `array` is, if it is one: a view of a buffer (or of a pending expression) that keeps the two
/// axes, in order or swapped, each stepping by one, with a start on each, so that a product reads the buffer through a leading
/// dimension and an offset instead of the view being copied (a block of a matrix, its transpose, a block of a block: the maps of
/// views compose). A full swap with no offset is the special case this replaced. Pure: nothing is evaluated.
pub(crate) fn matrix_window(array: &Array<f32>) -> Option<MatrixWindow> {
    let node = array.pending()?;
    let op = node.op();
    let OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) = op.kind else { return None };
    let unit = |from: u8| AxisMap { from, start: 0, step: 1 };
    // A reshape of a pending view is another handle on the same node (see `Array::reshape`): the node still has the shape it
    // was made with, so the window is the array's only if the shapes agree.
    if array.shape().dims().map(|extent| u32::try_from(extent).ok()) != map.out.map(Some) {
        return None;
    }
    if op.ty != ElemTy::F32 || map.axes[2] != unit(2) || map.axes[3] != unit(3) || map.src[2..] != [1, 1] || map.out[2..] != [1, 1] {
        return None;
    }
    // `axes[i]` is source axis `i`: it reads the output axis `from`.
    let [first, second] = [map.axes[0], map.axes[1]];
    let transposed = match (first.from, second.from) {
        (0, 1) => false,
        (1, 0) => true,
        _ => return None,
    };
    if first.step != 1 || second.step != 1 || first.start < 0 || second.start < 0 || node.failure().is_some() || node.is_looped() {
        return None;
    }
    let offset = u32::try_from(i64::from(first.start) + i64::from(map.src[0]) * i64::from(second.start)).ok()?;
    let [source, ..] = node.operands()?;
    matches!(source, Src::Buffer(_) | Src::Node(_)).then_some(MatrixWindow { src: source, offset, ld: map.src[0], transposed })
}

/// The operands of a product that is multiplied natively, with how each sits in its buffer: the native product reads buffers, so
/// the operands that are expressions (or the expressions a window reads) are evaluated first, together, sharing what they read; a
/// window of a stored matrix is read where it is, through its leading dimension and offset.
#[inline(always)]
pub(super) fn native_sides(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>) -> Outcome<([MatmulSide; 2], [Layout; 2])> {
    // A poisoned operand reports its own error.
    let windows = [matrix_window(lhs), matrix_window(rhs)];
    for (array, window) in [lhs, rhs].into_iter().zip(&windows) {
        match (window.as_ref().map(|window| &window.src), array.pending()) {
            (Some(Src::Node(node)), _) if node.is_pending() => array.context().jit().request(node),
            (Some(_), _) => {}
            (None, Some(node)) => array.context().jit().request(node),
            // A stored operand reports its own failure here (poisoned, or a value that fails to force); it is pinned below.
            (None, None) => drop(array.storage()?),
        }
    }
    if !ctx.same_as(rhs.context()) {
        return Err(LumaError::ContextMismatch.into());
    }
    ctx.jit().evaluate_requested();
    let [lhs_window, rhs_window] = windows;
    let (lhs_side, lhs_layout) = native_side(lhs, lhs_window)?;
    let (rhs_side, rhs_layout) = native_side(rhs, rhs_window)?;
    Ok(([lhs_side, rhs_side], [lhs_layout, rhs_layout]))
}

/// One operand of [`native_sides`], once what it reads is evaluated.
pub(super) fn native_side(array: &Array<f32>, window: Option<MatrixWindow>) -> Outcome<(MatmulSide, Layout)> {
    let (storage, layout) = match window {
        Some(MatrixWindow { src: Src::Buffer(storage), offset, ld, transposed }) => (storage, Layout { transposed, ld, off: offset }),
        Some(MatrixWindow { src: Src::Node(node), offset, ld, transposed }) => {
            (Arc::clone(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?), Layout { transposed, ld, off: offset })
        }
        _ => {
            let (pin, bytes) = array.ready()?;
            return Ok((MatmulSide::Ready(pin, bytes), Layout { transposed: false, ld: first_axis(array), off: 0 }));
        }
    };
    Ok((MatmulSide::Ready(storage.pin_single_read()?, storage.byte_len()), layout))
}

/// The side of the product `array` stands for: its expression if it is pending (so it may be
/// fused), else its buffer.
pub(super) fn side(ctx: &Context, array: &Array<f32>) -> Outcome<MatmulSide> {
    side_fusing(ctx, array, false, u32::MAX)
}

/// [`side`], where a product with an absorbed epilogue (`fuse`) is the expression it was, fused into the loads of the kernel: for an
/// operand the kernel reads once (the other side of the product is one tile wide), where recomputing it costs nothing and its buffer
/// would only be written and read back. A kernel that reads it many times takes the buffer the epilogue was applied into.
pub(super) fn side_fusing(ctx: &Context, array: &Array<f32>, fuse: bool, reads: u32) -> Outcome<MatmulSide> {
    match array.epilogue_chain(fuse, reads) {
        ChainRead::Fuse(chain) => {
            if chain.len() as u64 * 4 > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a matrix product of an array split over several buffers").into());
            }
            return Ok(MatmulSide::Pending(chain));
        }
        // The kernel reads the value the chain's product gives with the steps at its stores.
        ChainRead::Buffer => {
            let (pin, bytes) = array.ready()?;
            return Ok(MatmulSide::Ready(pin, bytes));
        }
        ChainRead::Absent => {}
    }
    match array.pending() {
        Some(node) => {
            if node.len() as u64 * 4 > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a matrix product of an array split over several buffers").into());
            }
            Ok(MatmulSide::Pending(Arc::clone(node)))
        }
        None => {
            let (pin, bytes) = array.ready()?;
            Ok(MatmulSide::Ready(pin, bytes))
        }
    }
}

/// The stable label of a plan, for the decision log.
pub(super) fn plan_label(plan: &Plan) -> String {
    let tile = match plan.tile {
        MatmulTile::T128 => "tiled 128x128".to_string(),
        MatmulTile::T128Half => "syrk tiled 128x128".to_string(),
        MatmulTile::T64 => "tiled 64x64".to_string(),
        MatmulTile::T128x32 => "tiled 128x32".to_string(),
        MatmulTile::T32x128 => "tiled 32x128".to_string(),
        MatmulTile::T32 => "tiled 32x32".to_string(),
        MatmulTile::Native { edge, .. } => format!("native {edge}"),
        MatmulTile::NativeHalf { edge, .. } => format!("syrk native {edge}"),
        MatmulTile::GemmHalf { rows, cols, exact, .. } => format!("syrk {rows}x{cols}{}", if exact { " exact" } else { "" }),
        MatmulTile::Gemm { rows, cols, exact, .. } => format!("gemm {rows}x{cols}{}", if exact { " exact" } else { "" }),
        MatmulTile::GemmRagged { rows, cols, exact, lanes, .. } => {
            format!("gemm {rows}x{cols}{} {}", if exact { " exact" } else { "" }, if lanes == GemmLanes::Scalar { "ragged" } else { "padded" })
        }
        MatmulTile::Skinny { rows, cols, groups, width, along_k } => format!("skinny {rows}x{cols} groups={groups} width={width}{}", if along_k { " along-k" } else { "" }),
    };
    format!("{tile} split={}{}", plan.slices, if plan.aligned { " aligned" } else { "" })
}
