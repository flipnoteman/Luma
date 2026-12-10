//! Tests of the contraction strategies.

use super::*;



#[test]
fn a_long_product_of_few_tiles_is_split_in_slices_of_whole_k_steps() {
    let t = Tuning::for_tests();
    // The Gram matrix of 64 features over 2^20 samples: 4 tiles of 32x32.
    let (slices, kc) = split_of(&t, 4, 1 << 20).unwrap();
    assert_eq!((slices, kc), (256, 4096));
    for k in [4096u32, 5000, 100_000, 1 << 20] {
        for tiles in [1u32, 4, 70, 127] {
            let Some((slices, kc)) = split_of(&t, tiles, k) else { continue };
            assert!(slices >= 2 && kc % SLICE == 0, "{tiles} tiles, k {k}");
            assert_eq!(slices, k.div_ceil(kc), "no empty slice");
        }
    }
    assert_eq!(split_of(&t, 128, 1 << 20), None);
    assert_eq!(split_of(&t, 4, 4095), None);
    assert_eq!(split_of(&t, 4, 4096), Some((4, 1024)));
}

#[test]
fn the_split_aims_for_a_device_full_of_workgroups() {
    // The reference device (82 multiprocessors) keeps the constants measured on it.
    let reference = Tuning { compute_units: 82, ..Tuning::for_tests() };
    assert_eq!(split_of(&reference, 4, 1 << 20), Some((256, 4096)));
    assert_eq!(split_of(&reference, 127, 1 << 20), Some((9, 116_512)));
    assert_eq!(split_of(&reference, 128, 1 << 20), None);
    // A smaller device keeps them (measured on an RTX 3080 Laptop, 48 multiprocessors).
    let laptop = Tuning { compute_units: 48, ..Tuning::for_tests() };
    assert_eq!(split_of(&laptop, 4, 1 << 20), Some((256, 4096)));
    assert_eq!(split_of(&laptop, 128, 1 << 20), None);
    // A bigger one more.
    let big = Tuning { compute_units: 128, ..Tuning::for_tests() };
    assert_eq!(split_of(&big, 4, 1 << 20).map(|s| s.0), Some(400));
    assert!(split_of(&big, 199, 1 << 20).is_some());
}

#[test]
fn the_plan_picks_the_tile_alignment_and_grid() {
    let t = Tuning::for_tests();
    let p = plan(&t, 1024, 2048, 1024, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.aligned, p.slices, p.groups), (MatmulTile::T128, true, 1, [16, 8, 1]));
    let p = plan(&t, 1000, 1000, 1000, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.aligned, p.groups), (MatmulTile::T128, false, [8, 8, 1]));
    // Few 128x128 tiles for the device: 64x64 ones.
    let p = plan(&t, 128, 2048, 2048, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.aligned, p.slices, p.groups), (MatmulTile::T64, true, 1, [32, 2, 1]));
    let p = plan(&t, 1024, 1024, 1024, false, 65535, u64::MAX).unwrap();
    assert_eq!(p.tile, MatmulTile::T128);
    // ... unless a long K splits: the slices of the 128x128 tiles fill the device.
    let p = plan(&t, 256, 256, 100_000, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.split), (MatmulTile::T128, true));
    let p = plan(&t, 64, 64, 1024, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.aligned, p.slices, p.groups), (MatmulTile::T32, true, 1, [2, 2, 1]));
    // Tall products stay on the rectangular tile; the grid folds once row tiles exceed it.
    let p = plan(&t, 1 << 22, 8, 16, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.groups), (MatmulTile::T128x32, [1, 1 << 15, 1]));
    let p = plan(&t, 8, 1 << 22, 16, false, 65535, u64::MAX).unwrap();
    assert_eq!((p.tile, p.groups), (MatmulTile::T32x128, [1 << 15, 1, 1]));
    let p = plan(&t, 1 << 22, 1 << 6, 16, false, 65535, u64::MAX).unwrap();
    assert_eq!(p.tile, MatmulTile::T128x32);
    let p = plan(&t, 1 << 22, 8, 16, false, 1 << 12, u64::MAX).unwrap();
    assert!(p.groups[0] * p.groups[1] >= 1 << 15);
    assert!(plan(&t, 1 << 22, 64, 16, false, 65535, u64::MAX).is_ok());
}

#[test]
fn a_small_output_over_a_long_k_is_a_skinny_product() {
    let skinny = |m, n, k, along_k, max_bytes| plan(&Tuning::for_tests(), m, n, k, along_k, 65535, max_bytes).unwrap();
    // One-hot labels times 32 features: 4 tiles of 10x8, 16 groups of them in a workgroup.
    let p = skinny(10, 32, 1_000_000, false, u64::MAX);
    assert_eq!(p.tile, MatmulTile::Skinny { rows: 10, cols: 8, groups: 16, width: 64, along_k: false });
    assert!(p.split && !p.aligned && p.groups[1] == 1 && p.groups[0] == p.slices && p.slices * p.kc >= 1_000_000);
    // A Gram matrix of 64 features: 64 tiles of 8x8, one group.
    let p = skinny(64, 64, 1 << 20, false, u64::MAX);
    assert_eq!(p.tile, MatmulTile::Skinny { rows: 8, cols: 8, groups: 1, width: 64, along_k: false });
    // A dot product: one tile, every invocation of the workgroup a group.
    let p = skinny(1, 1, 1 << 20, true, u64::MAX);
    assert_eq!(p.tile, MatmulTile::Skinny { rows: 1, cols: 1, groups: 64, width: 64, along_k: true });
    // Slices are whole `k` and none is empty.
    for (m, n, k) in [(10, 32, 100_003), (1, 1, 2048), (64, 64, 70_000), (33, 7, 1 << 20), (2000, 1, 70_001)] {
        for along_k in [false, true] {
            let p = skinny(m, n, k, along_k, u64::MAX);
            assert!(matches!(p.tile, MatmulTile::Skinny { .. }), "{m} {n} {k}");
            assert_eq!(p.slices, k.div_ceil(p.kc), "no empty slice");
            assert!(p.slices >= 1 && p.groups[0] == p.slices);
        }
    }
    // The partial sums must fit a buffer.
    assert_eq!(skinny(64, 64, 1 << 20, false, 1000).slices, 1);
    // A matrix times a vector reads the matrix along `K`: its row tiles are workgroups.
    let p = skinny(8192, 1, 8192, true, u64::MAX);
    assert!(matches!(p.tile, MatmulTile::Skinny { along_k: true, .. }));
    assert!(p.groups[1] > 1);
    // Not skinny: too short, or too many outputs.
    assert!(!matches!(skinny(10, 32, 1000, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    assert!(!matches!(skinny(256, 256, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    assert!(!matches!(skinny(64, 64, 16384, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    assert!(!matches!(skinny(128, 128, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    // More than 96 rows of more than 8 columns (a softmax gradient of 128 features and 20 classes) take the staged tiles.
    assert!(!matches!(skinny(128, 20, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    assert!(matches!(skinny(64, 20, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    assert!(matches!(skinny(128, 8, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
}

fn native(edge: u32) -> MatmulTile {
    MatmulTile::Native { edge, lhs_t: false, rhs_t: false }
}

#[test]
fn a_native_plan_keeps_the_cores_busy() {
    let plan = |m, n, k, cores| native_plan(m, n, k, cores, [false; 2], 65535, u64::MAX).unwrap();
    // The largest tile that leaves two tiles per core.
    let p = plan(4096, 4096, 4096, 32);
    assert_eq!((p.tile, p.slices, p.groups), (native(128), 1, [32, 32, 1]));
    let p = plan(512, 512, 512, 32);
    assert_eq!((p.tile, p.groups), (native(64), [8, 8, 1]));
    let p = plan(100, 100, 100, 32);
    assert_eq!((p.tile, p.slices, p.groups), (native(32), 1, [4, 4, 1]));
    // Few tiles and a long K: sliced, every slice a multiple of 16 that covers K.
    let p = plan(64, 64, 4099, 32);
    assert_eq!((p.tile, p.groups[..2].to_vec()), (native(32), vec![2, 2]));
    assert!(p.slices >= 2 && p.kc % SLICE == 0 && p.slices * p.kc >= 4099 && (p.slices - 1) * p.kc < 4099, "{p:?}");
    assert_eq!(plan(64, 64, 1 << 20, 1).slices, 1);
    // The partial sums must fit a buffer.
    assert_eq!(native_plan(64, 64, 1 << 20, 32, [false; 2], 65535, 1000).unwrap().slices, 1);
    // The transposed operands are the tile's.
    let p = native_plan(512, 512, 512, 32, [true, false], 65535, u64::MAX).unwrap();
    assert_eq!(p.tile, MatmulTile::Native { edge: 64, lhs_t: true, rhs_t: false });
    // Tall products fold over the grid.
    let p = native_plan(1 << 22, 8, 16, 32, [false; 2], 1 << 12, u64::MAX).unwrap();
    assert!(p.groups[0] <= 1 << 12 && p.groups[1] <= 1 << 12 && p.groups[0] * p.groups[1] >= 1 << 15, "{p:?}");
}

#[test]
fn a_tensor_plan_picks_the_largest_tile_that_fills_the_device() {
    const TILES: [(u32, u32); 4] = [(128, 128), (128, 64), (64, 128), (64, 64)];
    let plan = |m, n, k, transposed| gemm_plan(m, n, k, &Tuning::for_tests(), 4, &TILES, transposed, GemmUnit::Tf32, 65535, u64::MAX).unwrap();
    let tensor = |rows, cols| MatmulTile::Gemm { rows, cols, lhs_t: false, rhs_t: false, exact: false };
    // Two tiles per multiprocessor, the largest tile that gets them.
    let p = plan(4096, 4096, 4096, [false; 2]);
    assert_eq!((p.tile, p.slices, p.groups), (tensor(128, 128), 1, [32, 32, 1]));
    let p = plan(2048, 2048, 2048, [false; 2]);
    assert_eq!((p.tile, p.groups), (tensor(128, 128), [16, 16, 1]));
    let p = plan(1024, 1024, 1024, [false; 2]);
    assert_eq!((p.tile, p.groups), (tensor(64, 64), [16, 16, 1]));
    // Never fewer than the smallest tile: `[columns, rows, slices]`, with columns along `N`.
    let p = plan(256, 1024, 1024, [false; 2]);
    assert_eq!((p.tile, p.groups), (tensor(64, 64), [16, 4, 1]));
    // Few tiles and a long K: sliced in whole stages, every slice non-empty.
    let p = plan(64, 64, 1 << 20, [false; 2]);
    assert_eq!((p.tile, p.groups[..2].to_vec()), (tensor(64, 64), vec![1, 1]));
    assert!(p.slices >= 2 && p.kc % SLICE == 0 && p.slices * p.kc >= 1 << 20 && (p.slices - 1) * p.kc < 1 << 20, "{p:?}");
    // The partial sums must fit a buffer.
    assert_eq!(gemm_plan(64, 64, 1 << 20, &Tuning::for_tests(), 4, &TILES, [false; 2], GemmUnit::Tf32, 65535, 1000).unwrap().slices, 1);
    // The transposed operands are the tile's.
    let p = plan(4096, 4096, 4096, [true, false]);
    assert_eq!(p.tile, MatmulTile::Gemm { rows: 128, cols: 128, lhs_t: true, rhs_t: false, exact: false });
}

#[test]
fn an_f32_gemm_plan_picks_the_tile_with_the_best_predicted_rate() {
    const TILES: [(u32, u32); 6] = [(64, 128), (128, 64), (64, 64), (64, 32), (32, 64), (32, 32)];
    let plan = |m, n, k, units: u32| gemm_plan(m, n, k, &Tuning { compute_units: units, ..Tuning::for_tests() }, GEMM_HALF_TILES_PER_SM, &TILES, [false; 2], GemmUnit::Fma, 65535, u64::MAX).unwrap();
    let tile = |rows, cols| MatmulTile::Gemm { rows, cols, lhs_t: false, rhs_t: false, exact: true };
    assert_eq!(plan(4096, 4096, 4096, 82).tile, tile(64, 128));
    // 128 tiles of 64 x 128 fill 78 % of the device, 256 of 64 x 64 78 % at 95 % of the rate.
    let p = plan(1024, 1024, 1024, 82);
    assert_eq!((p.tile, p.groups), (tile(64, 128), [8, 16, 1]));
    // On 48 multiprocessors the same product gets the same tile; 256 x 1024 outputs take the smallest.
    assert_eq!(plan(1024, 1024, 1024, 48).tile, tile(64, 128));
    assert_eq!(plan(256, 1024, 1024, 82).tile, tile(32, 32));
    // Few output tiles over a K of 512 or more are split too (an attention `P V` of 2048 x 2048 x 64 takes 95 us unsplit, 70 in 8 slices of 256);
    // a short K over more tiles is not (256 x 1024 x 1024 has 256 tiles of 32 x 32).
    let p = plan(2048, 64, 2048, 82);
    assert_eq!((p.tile, p.slices), (tile(128, 64), 8));
    assert_eq!(plan(256, 1024, 1024, 82).slices, 1);
    assert_eq!(plan(256, 12, 512, 82).slices, 4);
    // Long K over few outputs splits to about a thousand workgroups, a few times the multiprocessors' worth.
    assert!(plan(64, 64, 1 << 20, 82).slices > 1);
    let p = plan(32, 4096, 4096, 82);
    assert!(p.slices >= 4 && p.groups.iter().product::<u32>() >= 256, "{p:?}");
    let p = plan(128, 128, 1 << 18, 82);
    assert!(p.groups.iter().product::<u32>() >= 900, "{p:?}");
    // The eight-warp 128 x 256 tile where its rounds of one workgroup per multiprocessor are at least 85 % full, the others elsewhere.
    const WITH_WIDE: [(u32, u32); 7] = [(128, 256), (64, 128), (128, 64), (64, 64), (64, 32), (32, 64), (32, 32)];
    let wide = |m, n, k, units: u32| gemm_plan(m, n, k, &Tuning { compute_units: units, ..Tuning::for_tests() }, GEMM_HALF_TILES_PER_SM, &WITH_WIDE, [false; 2], GemmUnit::Fma, 65535, u64::MAX).unwrap().tile;
    // 512 tiles are 6.24 rounds of the 3090 (89 % full) and 10.7 of the laptop.
    assert_eq!(wide(4096, 4096, 4096, 82), tile(128, 256));
    assert_eq!(wide(4096, 4096, 4096, 48), tile(128, 256));
    assert_eq!(wide(8192, 8192, 8192, 82), tile(128, 256));
    // 128 tiles are 1.56 rounds of the 3090 (78 %) and 2.67 of the laptop (89 %).
    assert_eq!(wide(2048, 2048, 2048, 82), tile(64, 128));
    assert_eq!(wide(2048, 2048, 2048, 48), tile(128, 256));
    assert_eq!(wide(1024, 1024, 1024, 48), tile(64, 128));
    assert_eq!(wide(256, 1024, 1024, 82), tile(32, 32));
    // Over a short K the four-warp tiles: the skinny products and an attention `Q K^T`, on both devices; the laptop takes the eight-warp tile
    // from a K of 256, the 3090 over 4096^2 from a K of about 1000, where the model is early (the eight-warp tile takes 1.50 ms against
    // 1.44 at 1024 and 2.90 against 2.86 at 2048 there, and is ahead from about 3000: 5.77 against 5.89 at 4096).
    for units in [82, 48] {
        assert_eq!(wide(4096, 4096, 32, units), tile(64, 128));
        assert_eq!(wide(16384, 1024, 32, units), tile(64, 128));
        assert_eq!(wide(2048, 2048, 64, units), tile(64, 128));
        assert_eq!(wide(4096, 4096, 128, units), tile(64, 128));
    }
    assert_eq!(wide(4096, 4096, 256, 48), tile(128, 256));
    assert_eq!(wide(4096, 4096, 512, 48), tile(128, 256));
    assert_eq!(wide(4096, 4096, 512, 82), tile(64, 128));
    assert_eq!(wide(4096, 4096, 4096, 82), tile(128, 256));
    assert_eq!(wide(8192, 8192, 64, 82), tile(64, 128));
}

#[test]
fn a_short_k_tf32_product_takes_the_smallest_tile_unless_the_largest_fills_many_rounds() {
    const TILES: [(u32, u32); 4] = [(128, 128), (128, 64), (64, 128), (64, 64)];
    let tile = |m, n, k, units: u32| {
        let tuning = Tuning { compute_units: units, ..Tuning::for_tests() };
        gemm_plan(m, n, k, &tuning, GEMM_HALF_TILES_PER_SM, tf32_tiles(m, n, k, &tuning, &TILES, None), [false; 2], GemmUnit::Tf32, 65535, u64::MAX).unwrap().tile.edges()
    };
    for units in [82, 48] {
        assert_eq!(tile(2048, 2048, 64, units), (64, 64));
        assert_eq!(tile(1024, 2048, 64, units), (64, 64));
        assert_eq!(tile(8192, 8192, 64, units), (128, 128));
        assert_eq!(tile(2048, 2048, 128, units), (128, 64));
        assert_eq!(tile(4096, 4096, 4096, units), (128, 128));
    }
    // 1024 tiles of 128 x 128 are 6 rounds of the 3090, 11 of the laptop.
    assert_eq!(tile(4096, 4096, 32, 82), (64, 64));
    assert_eq!(tile(4096, 4096, 32, 48), (128, 128));
}

#[test]
fn a_tf32_product_takes_the_tile_with_the_shortest_predicted_time() {
    const TILES: [(u32, u32); 4] = [(128, 128), (128, 64), (64, 128), (64, 64)];
    let tile = |m, n, k, units: u32, lanes| {
        let tuning = Tuning { compute_units: units, ..Tuning::for_tests() };
        match tf32_tiles(m, n, k, &tuning, &TILES, lanes) {
            [one] => *one,
            menu => panic!("{m}x{n}x{k} on {units}: {menu:?}"),
        }
    };
    let ragged = Some(GemmLanes::Scalar);
    // Ragged products on an RTX 3090 (82 multiprocessors), us of 128 x 128 | 128 x 64 | 64 x 128 | 64 x 64 in the grid of the plan:
    // 1001^3 is 64 tiles of 128 x 128, one round (88 | 89 | 92 | 98), but fewer than two workgroups a multiprocessor: the plan would split K
    // (a second launch, 5 % slower in the benchmark), so it keeps the 64 x 64; 1201^3 100, two rounds of which the second is mostly empty
    // (195 | 161 | 166 | 156); 1801^3 225 (434 | 459 | 475 | 499); 2001^3 256 (626 | 605 | 625 | 655).
    assert_eq!(tile(1001, 1001, 1001, 82, ragged), (64, 64));
    assert_eq!(tile(1201, 1201, 1201, 82, ragged), (64, 64));
    assert_eq!(tile(1801, 1801, 1801, 82, ragged), (128, 128));
    assert_eq!(tile(2001, 2001, 2001, 82, ragged), (128, 64));
    // Aligned: 1664^3 takes 374 | 317 | 313 | 345 (169 tiles of 128 x 128 are two rounds of two workgroups, the second with 5 of 164
    // places), 2048^3 603 | 528 | 549 | 603, and the big tile wins 4096^3 with 3.90 ms against 4.06 and 4.14.
    assert_eq!(tile(1664, 1664, 1664, 82, None), (128, 64));
    assert_eq!(tile(2048, 2048, 2048, 82, None), (128, 64));
    assert_eq!(tile(4096, 4096, 4096, 82, None), (128, 128));
    // An RTX 3080 Laptop (48): 1537^3 ragged takes 635 | 650 | 678 | 745, 2048^3 1168 | 1238 | 1185 | 1281, 4097^3 10.27 | 10.88 | 10.88 |
    // 12.09 ms.
    assert_eq!(tile(1537, 1537, 1537, 48, ragged), (128, 64));
    assert_eq!(tile(2048, 2048, 2048, 48, None), (128, 128));
    assert_eq!(tile(4097, 4097, 4097, 48, ragged), (128, 128));
    // Below two tiles of the smallest size a multiprocessor the plan takes the smallest tile and splits K.
    assert_eq!(tf32_tiles(512, 512, 4096, &Tuning::for_tests(), &TILES, None), &TILES);
    // A K that the steps of 16 do not divide leaves the menu to the plan (100000 x 64 x 100: 128 x 64 ran 21 % behind 64 x 64).
    assert_eq!(tf32_tiles(100_000, 64, 100, &Tuning::for_tests(), &TILES, None), &TILES);
    // A forced tile is the plan's to take.
    let forced = Tuning { force_gemm: crate::tuning::GemmForce { tile: Some((128, 64)), ..crate::tuning::GemmForce::NONE }, ..Tuning::for_tests() };
    assert_eq!(tf32_tiles(2001, 2001, 2001, &forced, &TILES, ragged), &TILES);
    // A menu with a tile the model does not know is left to the plan's own rule.
    assert_eq!(tf32_tiles(2001, 2001, 2001, &Tuning::for_tests(), &[(128, 128), (32, 32)], ragged).len(), 2);
}

// -- the table --

use crate::context::ContextOptions;
use crate::jit::structured::select::admit;
use luma_core::BackendKind;

fn cpu_with(cores: u32, forced: Option<&'static str>) -> Context {
    let options = ContextOptions::default().backend(BackendKind::Cpu).calibrate(false);
    let options = if let Some(forced) = forced { options.strategy(forced) } else { options };
    Context::with_tuning(options, |tuning| tuning.native_gemm = cores).unwrap()
}

/// The operands of an `m x k` by `k x n` product, stored or as views of the transposes of stored arrays.
fn operands(ctx: &Context, (m, n, k): (usize, usize, usize), transposed: [bool; 2]) -> [Array<f32>; 2] {
    let lhs = if transposed[0] { Array::<f32>::zeros_on(ctx, [m, k]).unwrap().transpose() } else { Array::<f32>::zeros_on(ctx, [k, m]).unwrap() };
    let rhs = if transposed[1] { Array::<f32>::zeros_on(ctx, [k, n]).unwrap().transpose() } else { Array::<f32>::zeros_on(ctx, [n, k]).unwrap() };
    [lhs, rhs]
}

#[track_caller]
fn selected(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, tf32: Tf32Request) -> StrategyId {
    let view = ContractionView { lhs, rhs, attrs: ContractionAttrs { tf32, half: false }, location: Location::caller(), epilogue: None };
    select::select(ctx, &Subject::Contraction(&view), &Residencies::DEVICE).expect("the staged tiles always fit").id
}

/// `matmul::run`'s branches as they were, for the shapes a CPU context reaches: the CPU's native product when it has cores, else
/// `plan` (a skinny kernel, or the staged tiles) with the demotion of a recomputed operand a skinny kernel would read often.
/// (The host path, the narrow-`N` padding and the backend's own tiles need a GPU context: their conditions are not reachable here.)
fn old_branch(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>) -> StrategyId {
    let (ld, rd) = (lhs.shape().dims(), rhs.shape().dims());
    let (k, m, n) = (ld[0] as u32, ld[1] as u32, rd[0] as u32);
    if ctx.tuning().native_gemm > 0 {
        return StrategyId::CONTRACTION_NATIVE_CPU;
    }
    let along_k = lhs.pending().is_none_or(|node| jit::stored_along_k(&MatmulSide::Pending(Arc::clone(node)), [k, m]));
    let plan = plan(ctx.tuning(), m, n, k, along_k, ctx.max_workgroups_per_dimension(), ctx.segment_bytes()).unwrap();
    if let MatmulTile::Skinny { rows, cols, .. } = plan.tile {
        let reads = [n.div_ceil(u32::from(cols)), m.div_ceil(u32::from(rows))];
        let costly = [lhs, rhs].into_iter().zip(reads).any(|(array, reads)| (SKINNY_FUSED_READS..SKINNY_EVALUATE_READS).contains(&reads) && array.pending().is_some_and(jit::is_recomputed));
        return if costly { StrategyId::CONTRACTION_TILED } else { StrategyId::CONTRACTION_SKINNY };
    }
    StrategyId::CONTRACTION_TILED
}

#[test]
fn the_table_is_well_formed() {
    let entries = super::super::strategy::table(FamilyTag::Contraction);
    assert!(entries.len() <= super::super::strategy::MAX_PER_FAMILY);
    for (at, strategy) in entries.iter().enumerate() {
        assert_eq!(usize::from(strategy.id.1), at, "{} sits at its id", strategy.name);
        assert_eq!(strategy.id.family(), FamilyTag::Contraction);
        assert!(strategy.lower.is_some());
        // The ragged and the padded kernels are the only ones ranked by cost, and the only ones that are not baselines.
        let cut = strategy.name.ends_with("-ragged") || strategy.name.ends_with("-padded");
        assert_eq!(strategy.baseline, !cut, "{}", strategy.name);
        assert_eq!(strategy.cost.is_some(), cut, "{}", strategy.name);
        assert_eq!(StrategyId::parse(FamilyTag::Contraction, strategy.name), Some(strategy.id));
        // Every entry is its own group, but a ragged and a padded kernel share one (and a bit class with the aligned kernel of their precision).
        let group = entries.iter().filter(|other| other.group == strategy.group).count();
        assert_eq!(group, if cut { 2 } else { 1 }, "{}", strategy.name);
    }
    let names: Vec<&str> = entries.iter().map(|strategy| strategy.name).collect();
    assert_eq!(names, ["host", "gemm-tf32", "gemm-tf32-ragged", "gemm-tf32-padded", "gemm-f32", "gemm-f32-ragged", "gemm-f32-padded", "native-cpu", "skinny", "tiled"]);
    let class = |name: &str| entries.iter().find(|strategy| strategy.name == name).unwrap().bits;
    assert_eq!(class("gemm-tf32"), class("gemm-tf32-ragged"));
    assert_eq!(class("gemm-tf32"), class("gemm-tf32-padded"));
    assert_eq!(class("gemm-f32"), class("gemm-f32-ragged"));
    assert_eq!(class("gemm-f32"), class("gemm-f32-padded"));
    assert_ne!(class("gemm-f32"), class("tiled"));
}

#[test]
fn each_strategy_fits_exactly_where_the_old_branch_ran() {
    let shapes = [(10, 32, 1 << 20), (10, 32, 4096), (64, 64, 1 << 20), (1, 1, 2048), (256, 256, 256), (100, 100, 100), (33, 7, 5000), (4096, 4, 64), (8192, 1, 8192), (128, 20, 1 << 20), (3, 5, 7), (2000, 1, 70_001)];
    for cores in [0, 8] {
        let ctx = cpu_with(cores, None);
        for shape in shapes {
            for transposed in [[false; 2], [true, false], [false, true], [true; 2]] {
                let [lhs, rhs] = operands(&ctx, shape, transposed);
                for tf32 in [Tf32Request::Default, Tf32Request::Exact, Tf32Request::Tf32] {
                    let expected = old_branch(&ctx, &lhs, &rhs);
                    assert_eq!(selected(&ctx, &lhs, &rhs, tf32), expected, "cores {cores} shape {shape:?} transposed {transposed:?} {tf32:?}");
                }
            }
        }
        // A CPU context has neither the host path nor the backend's own tiles: those strategies do not apply.
        let [lhs, rhs] = operands(&ctx, (64, 12, 64), [false; 2]);
        let view = ContractionView { lhs: &lhs, rhs: &rhs, attrs: ContractionAttrs { tf32: Tf32Request::Tf32, half: false }, location: Location::caller(), epilogue: None };
        for id in [StrategyId::CONTRACTION_HOST, StrategyId::GEMM_TF32, StrategyId::GEMM_TF32_RAGGED, StrategyId::GEMM_TF32_PADDED, StrategyId::GEMM_F32, StrategyId::GEMM_F32_RAGGED, StrategyId::GEMM_F32_PADDED] {
            let strategy = &CONTRACTION_STRATEGIES[usize::from(id.1)];
            assert!(admit(strategy, &Subject::Contraction(&view), &ctx, &Residencies::DEVICE).is_err(), "{}", strategy.name);
        }
    }
}

#[test]
fn a_skinny_plan_with_a_recomputed_operand_falls_to_tiled() {
    let ctx = cpu_with(0, None);
    // One-hot labels times features: 10 x 32 outputs over a long K are skinny tiles of 10 x 8, so the left operand is read 4 times.
    let (k, m, n) = (4096, 10, 32);
    let rhs = Array::<f32>::zeros_on(&ctx, [n, k]).unwrap();
    let stored = Array::<f32>::zeros_on(&ctx, [k, m]).unwrap();
    assert_eq!(selected(&ctx, &stored, &rhs, Tf32Request::Exact), StrategyId::CONTRACTION_SKINNY);
    // The same operand as an expression of two buffers is recomputed at every read.
    let other = Array::<f32>::zeros_on(&ctx, [k, m]).unwrap();
    let fused = &stored * &other;
    assert_eq!(selected(&ctx, &fused, &rhs, Tf32Request::Exact), StrategyId::CONTRACTION_TILED);
    assert_eq!(old_branch(&ctx, &fused, &rhs), StrategyId::CONTRACTION_TILED);
}

#[test]
fn forcing_each_strategy_with_luma_strategy_matches_the_default_where_the_bit_class_is_equal() {
    let values = |len: usize, seed: u32| -> Vec<f32> { (0..len).map(|i| (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8) % 2001) as f32 / 1000.0 - 1.0).collect() };
    let run_on = |ctx: &Context, (m, n, k): (usize, usize, usize)| {
        let a = Array::from_slice_on(ctx, &values(k * m, 1), [k, m]).unwrap();
        let b = Array::from_slice_on(ctx, &values(n * k, 2), [n, k]).unwrap();
        a.matmul_f32(&b).to_vec().unwrap()
    };
    let default = cpu_with(8, None);
    for shape in [(10, 32, 4096), (37, 41, 29), (64, 64, 3000)] {
        let reference = run_on(&default, shape);
        for name in ["contraction:native-cpu", "contraction:skinny", "contraction:tiled"] {
            let forced = cpu_with(8, Some(name));
            let got = run_on(&forced, shape);
            if name == "contraction:native-cpu" {
                assert_eq!(got, reference, "{name} {shape:?}: the default selection is this strategy: same bits");
            }
            let scale = reference.iter().fold(0.0f32, |top, v| top.max(v.abs())).max(1.0);
            assert!(got.iter().zip(&reference).all(|(a, b)| (a - b).abs() <= 1e-4 * scale), "{name} {shape:?}");
        }
    }
}

#[test]
fn check_reports_errors_in_the_old_order() {
    let first = cpu_with(0, None);
    let second = cpu_with(0, None);
    let attrs = ContractionAttrs { tf32: Tf32Request::Default, half: false };
    let check = |lhs: &Array<f32>, rhs: &Array<f32>| ContractionView { lhs, rhs, attrs, location: Location::caller(), epilogue: None }.check();
    let a = Array::<f32>::zeros_on(&first, [4, 3]).unwrap();
    let b = Array::<f32>::zeros_on(&first, [5, 4]).unwrap();
    assert!(matches!(check(&a, &b), Ok(Geometry { m: 3, n: 5, k: 4 })));
    // A shape mismatch, then a context mismatch before it, then a poisoned operand before both.
    let wrong = Array::<f32>::zeros_on(&first, [5, 6]).unwrap();
    assert!(matches!(check(&a, &wrong), Err(Failure::New(LumaError::ShapeMismatch { .. }))));
    let elsewhere = Array::<f32>::zeros_on(&second, [5, 6]).unwrap();
    assert!(matches!(check(&a, &elsewhere), Err(Failure::New(LumaError::ContextMismatch))));
    let poisoned = Array::<f32>::zeros_on(&second, [5, 6]).unwrap().matmul(&Array::zeros_on(&second, [9, 9]).unwrap());
    let Err(Failure::Inherited(error)) = check(&a, &poisoned) else { panic!("a poisoned operand reports its own error") };
    assert_eq!(error.to_string(), poisoned.error().unwrap().to_string());
    let Err(Failure::Inherited(_)) = check(&poisoned, &a) else { panic!("either operand") };
    // Extents past the third axis make no product.
    let cube = Array::<f32>::zeros_on(&first, [4, 4, 2]).unwrap();
    assert!(matches!(check(&cube, &a), Err(Failure::New(LumaError::ShapeMismatch { .. }))));
}
