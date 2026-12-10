//! Tensor-core matrix product: TF32 `mma.sync` kernels written as PTX (no NVVM: the driver's JIT
//! compiles the text).
//!
//! The kernel computes `C = A B` for the row-major `M x K` and `K x N` matrices of
//! [`GemmSpec`] (or their transposes, stored as `K x M` / `N x K`), operands rounded to TF32
//! (10 bits of mantissa) and accumulated in `f32`. One workgroup computes a `rows x cols` tile of
//! `C` and slices K in steps of the stage depth `bk` through a multi-stage `cp.async` pipeline of shared
//! memory, each warp multiplying its sub-tile with `mma.sync.aligned.m16n8k8`. The launch is
//! that of `Builtin::Matmul`: grid `[column tiles, row tiles, slices of K]`, uniform
//! `{m, n, k, kc, lda, ldb, a_off, b_off}` (see [`GemmSpec`]); the slice of grid layer `z` is written at
//! `z * m * n` of `c`. With [`luma_core::GemmLanes::Vec4`] `m`, `n`, `k`, the leading dimensions and the
//! offsets are multiples of 4 (16-byte `cp.async` rows); the other lanes cut the chunks across the edges
//! (see [`crate::gemm_copy::Mode`]).

use luma_core::GemmSpec;

use crate::gemm_copy::{self, Mode};
use crate::ptx::{Hook, Ptx};

/// The shape of a kernel: output tile, warps and pipeline depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub bm: u32,
    pub bn: u32,
    /// Warps along `M` and `N`.
    pub wm: u32,
    pub wn: u32,
    pub stages: u32,
    /// K elements staged per pipeline stage.
    pub bk: u32,
    pub lhs_t: bool,
    pub rhs_t: bool,
    /// Rows of tiles a group of consecutive workgroups covers (0: row-major order), so that the
    /// workgroups running together read the operand panels of a square of tiles.
    pub group: u32,
    /// How the copies guard the edges of the matrices.
    pub mode: Mode,
    /// A half-work product of a matrix with itself (square tiles): grid `[T (T + 1) / 2, 1, 1]`, workgroup `w` the tile `(ty, tx)`,
    /// `tx <= ty`, of `luma_core::triangle_tile`. The epilogue stores the lower triangle of the output as the full kernel computes it
    /// and its transpose above, so the output is bit-symmetric.
    pub half: bool,
    /// A batch of products in the third grid dimension (`GemmSpec::batched`).
    pub batched: bool,
    /// A product with a triangular operand (`GemmSpec::tri`): the kernel reads the word `tri` and cuts the range of K by it.
    pub tri: bool,
}

impl Config {
    /// The kernel of `spec`: its tile, layouts and lanes.
    pub(crate) fn of(spec: &GemmSpec) -> Config {
        // Four warps of 64 x 64 (128 x 128) or 64 x 32 / 32 x 32 outputs. Two stages of the big tile fit two workgroups in a
        // multiprocessor (41 KB each), which hides more latency than deeper stages: at 4096^3 3.87 ms on an RTX 3090 and 8.5 on an RTX
        // 3080 Laptop, against 4.45 / 10.2 with four stages (one workgroup). The copies of the 4-byte lanes (`Mode::Scalar`: 16 per thread
        // and stage of each operand) need the deeper pipeline of one workgroup a multiprocessor: 128 x 128 on three stages runs 1001^3 in
        // 89.5 us against 117.6, 2001^3 631 against 681 and 3001^3 1858 against 1965 on an RTX 3090 (212 / 218, 1253 / 1326, 3812 / 4003
        // on an RTX 3080 Laptop), and 4096^3 aligned 3.95 ms against 3.85, so only the ragged lanes take it.
        // 128 x 64 and 64 x 128 stage 16 `k` three times (44 KB, two workgroups per multiprocessor): over 128 x 128 / 64 x 128 /
        // 128 x 64 products of 1001 to 2048 (RTX 3090, then the laptop) 4-byte lanes run 11-15 % (10-15 %) faster than on three stages
        // of 32 (one workgroup of 88 KB), the 16-byte lanes 2-5 % (2-5 %); four stages of 16 (59 KB, one workgroup) and two (30 KB,
        // three) are slower. 64 x 64 keeps four stages of 16, two workgroups per multiprocessor (1024^3 0.094 ms against 0.106 with
        // three of 32 on an RTX 3090); on the 4-byte lanes it runs three of 16 (three workgroups), 3 % faster (geometric mean over 17
        // sizes between 501 and 4097, none slower than 0.4 %) on an RTX 3090, 5 % over 11 sizes on an RTX 3080 Laptop (1801^3 476 us
        // against 516, 2101^3 716 against 777 on the 3090).
        let (wm, wn) = (2, 2);
        let scalar = Mode::of(spec.lanes) == Mode::Scalar;
        let (stages, bk) = match spec.rows * spec.cols {
            16384.. if scalar => (3, 16),
            16384.. => (2, 16),
            8192.. => (3, 16),
            4096.. if scalar => (3, 16),
            _ => (4, 16),
        };
        Config { bm: spec.rows, bn: spec.cols, wm, wn, stages, bk, lhs_t: spec.lhs_transposed, rhs_t: spec.rhs_transposed, group: 8, mode: Mode::of(spec.lanes), half: spec.half, batched: spec.batched, tri: spec.tri }
    }

    pub(crate) fn threads(&self) -> u32 {
        self.wm * self.wn * 32
    }

    /// Floats per row of the staged `A` tile (`K` along rows) / of the transposed one, padded so that the fragment loads of a warp
    /// touch 32 different banks: along `k`, the 8 rows of 16 bytes an `ldmatrix` phase reads (stride 4 mod 32); transposed, the rows
    /// `tg` of a warp's word loads 8 banks apart (stride 8 mod 32).
    fn a_stride(&self) -> u32 {
        if self.lhs_t { self.bm + 8 } else { self.bk + 4 }
    }

    /// As [`Config::a_stride`]: along `k` (`B` transposed) for `ldmatrix`, along `n` for the `v4` / word loads of rows `tg`.
    fn b_stride(&self) -> u32 {
        if self.rhs_t { self.bk + 4 } else { self.bn + 8 }
    }

    /// The columns a thread's `B` fragments cover, as a group (the columns of a warp's tile permuted, see [`ptx_hooked`]): 4 (in
    /// halves of 32 columns), 2 or 1; 0 where the columns are not permuted: `B` transposed, or the stores that go element by element
    /// (guarded, or a half-work product's), which stay coalesced only in the natural order (a warp's store covers 8 consecutive columns
    /// of a row).
    fn n_group(&self) -> u32 {
        let nt = self.bn / self.wn / 8;
        if self.rhs_t || self.mode.guarded() || self.half { 0 } else if nt.is_multiple_of(4) { 4 } else { nt.min(2) }
    }

    /// The column of the output of fragment `j`, element `q` (0, 1) of a thread, from the thread's base column (see `ptx_hooked`).
    fn col_off(&self, j: u32, q: u32) -> u32 {
        match self.n_group() {
            4 => (j / 4) * 32 + 4 * q + j % 4,
            2 => 2 * q + j,
            1 => q,
            _ => 8 * j + q,
        }
    }

    fn a_bytes(&self) -> u32 {
        4 * self.a_stride() * if self.lhs_t { self.bk } else { self.bm }
    }

    fn b_bytes(&self) -> u32 {
        4 * self.b_stride() * if self.rhs_t { self.bn } else { self.bk }
    }

    fn stage_bytes(&self) -> u32 {
        self.a_bytes() + self.b_bytes()
    }

    /// Dynamic shared memory of a workgroup.
    pub(crate) fn shared_bytes(&self) -> u32 {
        self.stages * self.stage_bytes()
    }
}

/// The PTX of the kernel `main` for `config`.
pub(crate) fn ptx(config: &Config) -> String {
    ptx_hooked(config, None).expect("a product without a hook always generates")
}

/// [`ptx`] with the epilogue `hook` applied to every output before it is stored (after the whole K sum of the slice): the kernel then
/// takes the hook's operands as parameters `pe0..` between `pb` and `pu`, and its scalars as the words of `pu` after the eight of the
/// product. The hook is called on every accumulator, first, with `row` and `col` clamped into the matrix, and the stores follow
/// (guarded as before): a load of the hook never waits for a store. `Err` if the hook's text is not one the expander takes.
pub(crate) fn ptx_hooked(config: &Config, hook: Option<&Hook>) -> Result<String, String> {
    let Config { bm, bn, wm, wn, stages, bk, lhs_t, rhs_t, group, mode, half, batched, tri } = *config;
    let ng = config.n_group();
    assert!(!half || bm == bn, "a half-work product has square tiles");
    assert!(!half || hook.is_none(), "a half-work product takes no hook");
    let threads = config.threads();
    let (warp_rows, warp_cols) = (bm / wm, bn / wn);
    let (mt, nt) = (warp_rows / 16, warp_cols / 8);
    let (sa, sb) = (config.a_stride(), config.b_stride());
    let stage_bytes = config.stage_bytes();
    let a_bytes = config.a_bytes();
    // Chunks (16 bytes) of each operand's stage, and what a thread copies.
    let a_chunks = bm * bk / 4;
    let b_chunks = bn * bk / 4;
    assert!(a_chunks.is_multiple_of(threads) && b_chunks.is_multiple_of(threads));
    let (a_per, b_per) = (a_chunks / threads, b_chunks / threads);

    let mut w = Ptx { text: String::new() };
    w.text.push_str(".version 7.0\n.target sm_80\n.address_size 64\n\n");
    w.text.push_str(".extern .shared .align 16 .b8 smem[];\n\n");
    let operands = hook.map_or(0, |hook| hook.operands);
    let scalars = hook.map_or(0, |hook| hook.scalars);
    w.text.push_str(".visible .entry main(\n    .param .align 4 .b8 luma[16],\n    .param .u64 luma_indirect,\n    .param .u64 pc,\n    .param .u64 pa,\n    .param .u64 pb,\n");
    for e in 0..operands {
        w.text.push_str(&format!("    .param .u64 pe{e},\n"));
    }
    w.text.push_str(&format!("    .param .align 16 .b8 pu[{}]\n)\n", gemm_copy::UNIFORM_BYTES + 4 * scalars as usize));
    w.text.push_str(&format!(".maxntid {threads}, 1, 1\n{{\n"));
    w.text.push_str(
        "    .reg .pred %p<16>;\n    .reg .b32 %r<64>;\n    .reg .b64 %rd<64>;\n    .reg .f32 %f<2>;\n",
    );
    if hook.is_some() {
        // The hook's operands' addresses, its scalars, `m - 1` and `n - 1`, and the clamped row and column.
        w.text.push_str(&format!("    .reg .b64 %hp<{}>;\n    .reg .b32 %hs<{}>;\n    .reg .b32 %hm<2>;\n    .reg .b32 %hr, %hk, %hc;\n", operands.max(1), scalars.max(1)));
    }
    // Accumulators, fragments, per-thread copy state.
    w.text.push_str(&format!("    .reg .f32 %c<{}>;\n", mt * nt * 4));
    w.text.push_str(&format!("    .reg .b32 %fa<{}>;\n", mt * 4 * 2));
    w.text.push_str(&format!("    .reg .b32 %fb<{}>;\n", nt * 2 * 2));
    gemm_copy::declare_chunks(&mut w.text, "a", a_per);
    gemm_copy::declare_chunks(&mut w.text, "b", b_per);
    let scalar = mode == Mode::Scalar;
    let lanes = [
        gemm_copy::ElementLanes { x: "a", rows: if lhs_t { bk } else { bm }, len: if lhs_t { bm } else { bk }, k_contig: !lhs_t, stride: sa, region: 0, base: "%rd1", origin: "%r11", dim: "%r0", ld: "%r50", threads },
        gemm_copy::ElementLanes { x: "b", rows: if rhs_t { bn } else { bk }, len: if rhs_t { bk } else { bn }, k_contig: rhs_t, stride: sb, region: a_bytes, base: "%rd2", origin: "%r12", dim: "%r1", ld: "%r51", threads },
    ];
    if scalar {
        for lane in &lanes {
            lane.declare(&mut w.text);
        }
    }
    // r0 m, r1 n, r2 k, r3 kc, r4 tid, r5 lane, r6 warp, r7 gid, r8 tg, r9 wm_i, r10 wn_i
    // r11 bm0, r12 bn0, r13 kbeg, r14 klen, r15 ktiles, r16 kt, r17 rd_off, r18 wr_off, r19 kleft
    // r20 smem base, r21 pa (frag base), r22 pb, r23 a thread off, r24 b thread off
    // r50 lda, r51 ldb (elements), r52 a_off, r53 b_off
    w.text.push('\n');
    gemm_copy::load_uniform(&mut w, tri);
    if batched {
        gemm_copy::batch_offsets(&mut w);
    }
    p!(w, "mov.u32 %r4, %tid.x;");
    p!(w, "and.b32 %r5, %r4, 31;");
    p!(w, "shr.u32 %r6, %r4, 5;");
    p!(w, "shr.u32 %r7, %r5, 2;");
    p!(w, "and.b32 %r8, %r5, 3;");
    // Warp position: warp = wm_i * wn + wn_i.
    p!(w, "div.u32 %r9, %r6, {wn};");
    p!(w, "rem.u32 %r10, %r6, {wn};");
    if half {
        // Workgroup `w` is the tile `(ty, tx)` of the lower triangle of tiles: `ty = floor((sqrt(8 w + 1) - 1) / 2)` corrected in
        // integers, `tx = w - ty (ty + 1) / 2` (the float root is exact only below 2^24).
        p!(w, "mov.u32 %r27, %ctaid.x;");
        p!(w, "cvt.rn.f32.u32 %f0, %r27;");
        p!(w, "fma.rn.f32 %f0, %f0, 0f41000000, 0f3F800000;"); // 8 w + 1
        p!(w, "sqrt.rn.f32 %f0, %f0;");
        p!(w, "sub.f32 %f0, %f0, 0f3F800000;");
        p!(w, "mul.f32 %f0, %f0, 0f3F000000;");
        p!(w, "cvt.rzi.u32.f32 %r25, %f0;");
        p!(w, "add.u32 %r28, %r25, 1;");
        p!(w, "mul.lo.u32 %r29, %r25, %r28;");
        p!(w, "shr.u32 %r29, %r29, 1;"); // ty (ty + 1) / 2
        p!(w, "setp.gt.u32 %p14, %r29, %r27;");
        p!(w, "@%p14 sub.u32 %r25, %r25, 1;");
        p!(w, "add.u32 %r28, %r25, 1;");
        p!(w, "add.u32 %r30, %r25, 2;");
        p!(w, "mul.lo.u32 %r30, %r28, %r30;");
        p!(w, "shr.u32 %r30, %r30, 1;"); // (ty + 1) (ty + 2) / 2
        p!(w, "setp.le.u32 %p14, %r30, %r27;");
        p!(w, "@%p14 add.u32 %r25, %r25, 1;");
        p!(w, "add.u32 %r28, %r25, 1;");
        p!(w, "mul.lo.u32 %r29, %r25, %r28;");
        p!(w, "shr.u32 %r29, %r29, 1;");
        p!(w, "sub.u32 %r26, %r27, %r29;");
    } else if group == 0 {
        p!(w, "mov.u32 %r25, %ctaid.y;");
        p!(w, "mov.u32 %r26, %ctaid.x;");
    } else {
        // Tiles in groups of `group` rows: the workgroups numbered `x + y * columns` walk down a
        // group's rows first, so those running together cover a square of tiles.
        p!(w, "mov.u32 %r25, %ctaid.y;");
        p!(w, "mov.u32 %r26, %nctaid.x;");
        p!(w, "mov.u32 %r27, %ctaid.x;");
        p!(w, "mad.lo.u32 %r28, %r25, %r26, %r27;"); // linear tile
        p!(w, "mul.lo.u32 %r29, %r26, {group};"); // tiles in a group
        p!(w, "div.u32 %r30, %r28, %r29;");
        p!(w, "mul.lo.u32 %r31, %r30, {group};"); // first row of the group
        p!(w, "mov.u32 %r32, %nctaid.y;");
        p!(w, "sub.u32 %r32, %r32, %r31;");
        p!(w, "min.u32 %r32, %r32, {group};"); // rows in the group
        p!(w, "rem.u32 %r33, %r28, %r29;");
        p!(w, "rem.u32 %r34, %r33, %r32;");
        p!(w, "add.u32 %r25, %r31, %r34;"); // row
        p!(w, "div.u32 %r26, %r33, %r32;"); // column
    }
    p!(w, "mul.lo.u32 %r11, %r25, {bm};");
    p!(w, "mul.lo.u32 %r12, %r26, {bn};");
    gemm_copy::k_slice(&mut w, batched);
    gemm_copy::k_len(&mut w, bm, bn, tri);
    p!(w, "add.u32 %r15, %r14, {};", bk - 1);
    p!(w, "shr.u32 %r15, %r15, {};", bk.trailing_zeros());
    p!(w, "mov.u32 %r20, smem;");

    // Zero the accumulators.
    for i in 0..mt * nt * 4 {
        p!(w, "mov.f32 %c{i}, 0f00000000;");
    }

    if scalar {
        for lane in &lanes {
            lane.setup(&mut w);
        }
    }
    // Per-thread copy state. Chunk `c = tid + j * threads` of an operand tile.
    // Left operand: normal => tile rows are M (bm) with bk/4 chunks each; transposed => rows are K.
    // `%z`, the elements left in the row of a chunk that runs along `m` or `n`, is only read by the guarded lanes.
    for j in (0..a_per).filter(|_| !scalar) {
        p!(w, "add.u32 %r27, %r4, {};", j * threads);
        if !lhs_t {
            let cpr = bk / 4;
            p!(w, "shr.u32 %r28, %r27, {};", cpr.trailing_zeros()); // row (m)
            p!(w, "and.b32 %r29, %r27, {};", cpr - 1); // chunk in row
            p!(w, "shl.b32 %r29, %r29, 2;"); // k offset in tile
            p!(w, "mov.u32 %ka{j}, %r29;");
            // global: A + ((bm0 + row) * lda + kbeg + koff) * 4
            p!(w, "add.u32 %r30, %r11, %r28;");
            p!(w, "setp.lt.u32 %va{j}, %r30, %r0;");
            p!(w, "mad.lo.u32 %r31, %r30, %r50, %r13;");
            p!(w, "add.u32 %r31, %r31, %r29;");
            p!(w, "mul.wide.u32 %rd3, %r31, 4;");
            p!(w, "add.u64 %ga{j}, %rd1, %rd3;");
            // smem: (row * sa + koff) * 4
            p!(w, "mad.lo.u32 %r31, %r28, {sa}, %r29;");
            p!(w, "shl.b32 %da{j}, %r31, 2;");
        } else {
            let cpr = bm / 4;
            p!(w, "shr.u32 %r28, %r27, {};", cpr.trailing_zeros()); // row (k)
            p!(w, "and.b32 %r29, %r27, {};", cpr - 1);
            p!(w, "shl.b32 %r29, %r29, 2;"); // m offset in tile
            p!(w, "mov.u32 %ka{j}, %r28;");
            // global: A + ((kbeg + row) * lda + bm0 + moff) * 4
            p!(w, "add.u32 %r30, %r11, %r29;");
            p!(w, "setp.lt.u32 %va{j}, %r30, %r0;");
            if mode.guarded() {
                p!(w, "sub.s32 %za{j}, %r0, %r30;");
            }
            p!(w, "add.u32 %r31, %r13, %r28;");
            p!(w, "mad.lo.u32 %r31, %r31, %r50, %r30;");
            p!(w, "mul.wide.u32 %rd3, %r31, 4;");
            p!(w, "add.u64 %ga{j}, %rd1, %rd3;");
            p!(w, "mad.lo.u32 %r31, %r28, {sa}, %r29;");
            p!(w, "shl.b32 %da{j}, %r31, 2;");
        }
    }
    for j in (0..b_per).filter(|_| !scalar) {
        p!(w, "add.u32 %r27, %r4, {};", j * threads);
        if !rhs_t {
            // rows are K, bn/4 chunks each
            let cpr = bn / 4;
            p!(w, "shr.u32 %r28, %r27, {};", cpr.trailing_zeros());
            p!(w, "and.b32 %r29, %r27, {};", cpr - 1);
            p!(w, "shl.b32 %r29, %r29, 2;"); // n offset in tile
            p!(w, "mov.u32 %kb{j}, %r28;");
            p!(w, "add.u32 %r30, %r12, %r29;");
            p!(w, "setp.lt.u32 %vb{j}, %r30, %r1;");
            if mode.guarded() {
                p!(w, "sub.s32 %zb{j}, %r1, %r30;");
            }
            p!(w, "add.u32 %r31, %r13, %r28;");
            p!(w, "mad.lo.u32 %r31, %r31, %r51, %r30;");
            p!(w, "mul.wide.u32 %rd3, %r31, 4;");
            p!(w, "add.u64 %gb{j}, %rd2, %rd3;");
            p!(w, "mad.lo.u32 %r31, %r28, {sb}, %r29;");
            p!(w, "shl.b32 %db{j}, %r31, 2;");
        } else {
            // rows are N, bk/4 chunks each
            let cpr = bk / 4;
            p!(w, "shr.u32 %r28, %r27, {};", cpr.trailing_zeros());
            p!(w, "and.b32 %r29, %r27, {};", cpr - 1);
            p!(w, "shl.b32 %r29, %r29, 2;"); // k offset
            p!(w, "mov.u32 %kb{j}, %r29;");
            p!(w, "add.u32 %r30, %r12, %r28;");
            p!(w, "setp.lt.u32 %vb{j}, %r30, %r1;");
            p!(w, "mad.lo.u32 %r31, %r30, %r51, %r13;");
            p!(w, "add.u32 %r31, %r31, %r29;");
            p!(w, "mul.wide.u32 %rd3, %r31, 4;");
            p!(w, "add.u64 %gb{j}, %rd2, %rd3;");
            p!(w, "mad.lo.u32 %r31, %r28, {sb}, %r29;");
            p!(w, "shl.b32 %db{j}, %r31, 2;");
        }
    }
    // Bytes the global pointers advance per stage.
    if !lhs_t {
        p!(w, "mov.u64 %rd10, {};", bk * 4);
    } else {
        p!(w, "mul.wide.u32 %rd10, %r50, {};", bk * 4);
    }
    if !rhs_t {
        p!(w, "mul.wide.u32 %rd11, %r51, {};", bk * 4);
    } else {
        p!(w, "mov.u64 %rd11, {};", bk * 4);
    }

    // Fragment base offsets (bytes, within a stage).
    // A: element (m, k) of the warp tile row group, see the module docs.
    p!(w, "mul.lo.u32 %r23, %r9, {warp_rows};"); // warp row base
    // Read along `k` (`A`, or `B` transposed), the fragments load by `ldmatrix`: lane `l` gives the row address of its 8 x 8 (16-bit)
    // matrix `l / 8`, row `l % 8`, which for 32-bit elements is an 8 x 4 block, so that thread `(gid, tg)` receives element `(gid, tg)`
    // of each block: `A`'s blocks are rows 0..8 / 8..16 by `k` 0..4 / 4..8 (the fragment's four registers in order), `B`'s rows `n`
    // of fragment `j` by `k` 0..4, 4..8, then fragment `j + 1`. `%r37` holds `l % 8` and `%r38` `l / 8`.
    p!(w, "and.b32 %r37, %r5, 7;");
    p!(w, "shr.u32 %r38, %r5, 3;");
    if !lhs_t {
        // row = warp base + l % 8 + 8 (l / 8 % 2), k = 4 (l / 16)
        p!(w, "add.u32 %r23, %r23, %r37;");
        p!(w, "and.b32 %r39, %r38, 1;");
        p!(w, "mad.lo.u32 %r23, %r39, 8, %r23;");
        p!(w, "mul.lo.u32 %r23, %r23, {sa};");
        p!(w, "shr.u32 %r39, %r38, 1;");
        p!(w, "mad.lo.u32 %r23, %r39, 4, %r23;");
    } else {
        p!(w, "add.u32 %r23, %r23, %r7;"); // m = warp base + gid
        p!(w, "mad.lo.u32 %r23, %r8, {sa}, %r23;"); // + tg * sa
    }
    p!(w, "shl.b32 %r23, %r23, 2;");
    p!(w, "mul.lo.u32 %r24, %r10, {warp_cols};");
    if !rhs_t {
        // n = warp base + gid (permuted: + gid * the group, see `Config::n_group`)
        if ng > 1 {
            p!(w, "mad.lo.u32 %r24, %r7, {ng}, %r24;");
        } else {
            p!(w, "add.u32 %r24, %r24, %r7;");
        }
        p!(w, "mad.lo.u32 %r24, %r8, {sb}, %r24;");
    } else {
        // n = warp base + l % 8 + 8 (l / 16), k = 4 (l / 8 % 2)
        p!(w, "add.u32 %r24, %r24, %r37;");
        p!(w, "shr.u32 %r39, %r38, 1;");
        p!(w, "mad.lo.u32 %r24, %r39, 8, %r24;");
        p!(w, "mul.lo.u32 %r24, %r24, {sb};");
        p!(w, "and.b32 %r39, %r38, 1;");
        p!(w, "mad.lo.u32 %r24, %r39, 4, %r24;");
    }
    p!(w, "shl.b32 %r24, %r24, 2;");
    p!(w, "add.u32 %r24, %r24, {a_bytes};");

    // Issue the copies of tile `t`: into stage offset %r18 with `kleft` %r19 elements left.
    let issue = |w: &mut Ptx| {
        if scalar {
            for (lane, step) in lanes.iter().zip(["%rd10", "%rd11"]) {
                lane.issue(w, "%r19", step);
            }
        }
        for j in (0..a_per).filter(|_| !scalar) {
            p!(w, "add.u32 %r33, %r20, %r18;");
            p!(w, "add.u32 %r33, %r33, %da{j};");
            gemm_copy::copy_chunk(w, mode, !lhs_t, "a", j, "%r33", "%r19", "%rd10");
        }
        for j in (0..b_per).filter(|_| !scalar) {
            p!(w, "add.u32 %r33, %r20, %r18;");
            p!(w, "add.u32 %r33, %r33, %db{j};");
            p!(w, "add.u32 %r33, %r33, {a_bytes};");
            gemm_copy::copy_chunk(w, mode, rhs_t, "b", j, "%r33", "%r19", "%rd11");
        }
        p!(w, "sub.s32 %r19, %r19, {bk};");
        p!(w, "add.u32 %r18, %r18, {stage_bytes};");
        p!(w, "setp.ge.u32 %p2, %r18, {};", stages * stage_bytes);
        p!(w, "@%p2 mov.u32 %r18, 0;");
    };
    p!(w, "mov.u32 %r18, 0;");
    p!(w, "mov.s32 %r19, %r14;");
    for _ in 0..stages - 1 {
        issue(&mut w);
        p!(w, "cp.async.commit_group;");
    }
    p!(w, "mov.u32 %r17, 0;");
    p!(w, "mov.u32 %r16, 0;");
    // The fragments of a `k` step are loaded (and brought to TF32) one step ahead of the multiplications that use them, into the register
    // set `step % 2`; the last step of a stage waits for the next stage, crosses the barrier, and loads the first step of that stage while
    // its own multiplications run.
    let a_regs = mt * 4;
    let b_regs = nt * 2;
    let load_frags = |w: &mut Ptx, kk: u32, set: u32| {
        // Where `B` is read along `n`, the columns of a warp's tile are permuted (fragment `j`'s column `gid` is column `gid * group + j`,
        // see `Config::n_group`), so a thread's `B` elements of one `k` are adjacent (`v4`) and its outputs of a row are runs of 4 columns
        // (`Config::col_off`). Each `mma` sums the same `k` in the same slots whatever the layout, so the bits do not depend on it.
        let (fa, fb) = (set * a_regs, set * b_regs);
        for i in 0..mt {
            if !lhs_t {
                let off = (i * 16 * sa + kk * 8) * 4;
                p!(w, "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%r21+{off}];", fa + i * 4, fa + i * 4 + 1, fa + i * 4 + 2, fa + i * 4 + 3);
            } else {
                for (q, (dm, dk)) in [(0u32, 0u32), (8, 0), (0, 4), (8, 4)].into_iter().enumerate() {
                    let off = ((kk * 8 + dk) * sa + i * 16 + dm) * 4;
                    p!(w, "ld.shared.b32 %fa{}, [%r21+{off}];", fa + i * 4 + q as u32);
                }
            }
        }
        if !rhs_t {
            for q in 0..2u32 {
                let row = (kk * 8 + q * 4) * sb;
                match ng {
                    4 => {
                        for h in 0..nt / 4 {
                            let r = |e: u32| fb + (h * 4 + e) * 2 + q;
                            p!(w, "ld.shared.v4.b32 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [%r22+{}];", r(0), r(1), r(2), r(3), (row + h * 32) * 4);
                        }
                    }
                    2 => p!(w, "ld.shared.v2.b32 {{%fb{}, %fb{}}}, [%r22+{}];", fb + q, fb + 2 + q, row * 4),
                    1 => p!(w, "ld.shared.b32 %fb{}, [%r22+{}];", fb + q, row * 4),
                    _ => {
                        for j in 0..nt {
                            p!(w, "ld.shared.b32 %fb{}, [%r22+{}];", fb + j * 2 + q, (row + j * 8) * 4);
                        }
                    }
                }
            }
        } else {
            for j in (0..nt).step_by(2) {
                let off = (j * 8 * sb + kk * 8) * 4;
                if j + 1 < nt {
                    p!(w, "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [%r22+{off}];", fb + j * 2, fb + j * 2 + 1, fb + j * 2 + 2, fb + j * 2 + 3);
                } else {
                    p!(w, "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%fb{}, %fb{}}}, [%r22+{off}];", fb + j * 2, fb + j * 2 + 1);
                }
            }
        }
        // Bring the operands to TF32 (the tensor core drops the low 13 bits): multiplying by
        // `1 + 0.7 * 2^-11` before the truncation rounds to within 0.7 ulp, unbiased, with an RMS
        // error of 2.1e-4 (0.7 is the best factor; round to nearest has 2.0e-4, truncation 4.0e-4
        // and a bias of -3.4e-4). One multiplication per register, where adding half an ulp to
        // the bits (round to nearest) turns an infinity into a NaN and needs a guard that costs
        // 5 % of the product, and converting in shared memory exposes the latency of the copy.
        // Infinities and NaNs stay what they are; a magnitude within 3.4e-4 of the largest `f32`
        // overflows to an infinity.
        for reg in (0..a_regs).map(|i| format!("%fa{}", fa + i)).chain((0..b_regs).map(|j| format!("%fb{}", fb + j))) {
            p!(w, "mov.b32 %f0, {reg};");
            p!(w, "mul.f32 %f1, %f0, 0f3F800B33;");
            p!(w, "mov.b32 {reg}, %f1;");
        }
    };
    // The fragment bases of the stage at %r17.
    let bases = |w: &mut Ptx| {
        p!(w, "add.u32 %r21, %r20, %r17;");
        p!(w, "add.u32 %r21, %r21, %r23;");
        p!(w, "add.u32 %r22, %r20, %r17;");
        p!(w, "add.u32 %r22, %r22, %r24;");
    };
    // With three stages or more the barrier is crossed inside the last step of a stage, which leaves a stage's whole compute for the copy of
    // the stage after next; with two it stays at the top, where the copy of the next stage has the compute of the stage to arrive.
    let cross = stages >= 3;
    if cross {
        p!(w, "cp.async.wait_group {};", stages - 2);
        p!(w, "bar.sync 0;");
    }
    p!(w, "setp.ge.u32 %p3, %r16, %r15;");
    p!(w, "@%p3 bra DONE;");
    if cross {
        bases(&mut w);
        load_frags(&mut w, 0, 0);
    }
    w.text.push_str("LOOP:\n");
    if !cross {
        p!(w, "cp.async.wait_group {};", stages - 2);
        p!(w, "bar.sync 0;");
    }
    issue(&mut w);
    p!(w, "cp.async.commit_group;");
    if !cross {
        bases(&mut w);
        load_frags(&mut w, 0, 0);
    }
    let steps = bk / 8;
    for kk in 0..steps {
        if kk + 1 < steps {
            load_frags(&mut w, kk + 1, (kk + 1) % 2);
        } else if cross {
            // The stage read next has arrived, and every warp has loaded its last fragments of this one (which the next `issue` fills).
            p!(w, "cp.async.wait_group {};", stages - 2);
            p!(w, "bar.sync 0;");
            p!(w, "add.u32 %r17, %r17, {stage_bytes};");
            p!(w, "setp.ge.u32 %p2, %r17, {};", stages * stage_bytes);
            p!(w, "@%p2 mov.u32 %r17, 0;");
            bases(&mut w);
            load_frags(&mut w, 0, steps % 2);
        }
        let (fa, fb) = ((kk % 2) * a_regs, (kk % 2) * b_regs);
        for i in 0..mt {
            for j in 0..nt {
                let c = (i * nt + j) * 4;
                p!(
                    w,
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {{%c{}, %c{}, %c{}, %c{}}}, {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%fb{}, %fb{}}}, {{%c{}, %c{}, %c{}, %c{}}};",
                    c, c + 1, c + 2, c + 3, fa + i * 4, fa + i * 4 + 1, fa + i * 4 + 2, fa + i * 4 + 3, fb + j * 2, fb + j * 2 + 1, c, c + 1, c + 2, c + 3
                );
            }
        }
    }
    if !cross {
        p!(w, "add.u32 %r17, %r17, {stage_bytes};");
        p!(w, "setp.ge.u32 %p2, %r17, {};", stages * stage_bytes);
        p!(w, "@%p2 mov.u32 %r17, 0;");
    }
    p!(w, "add.u32 %r16, %r16, 1;");
    p!(w, "setp.lt.u32 %p3, %r16, %r15;");
    p!(w, "@%p3 bra LOOP;");
    w.text.push_str("DONE:\n");
    p!(w, "cp.async.wait_group 0;");

    // Epilogue: C[z * m * n + row * n + col].
    p!(w, "mov.u32 %r25, %ctaid.z;");
    p!(w, "mul.lo.u32 %r26, %r0, %r1;");
    p!(w, "mul.wide.u32 %rd4, %r26, %r25;"); // elements before the slice
    p!(w, "mul.lo.u32 %r27, %r9, {warp_rows};");
    p!(w, "add.u32 %r27, %r27, %r11;");
    p!(w, "add.u32 %r27, %r27, %r7;"); // row of fragment (0,0)
    p!(w, "mul.lo.u32 %r28, %r10, {warp_cols};");
    p!(w, "add.u32 %r28, %r28, %r12;");
    // The thread's base column: `2 tg` (`4 tg` / `8 tg` with columns permuted in groups of 2 / 4); fragment `j`, element `q` is
    // `Config::col_off(j, q)` from it.
    let tg_cols = match ng { 4 => 3, 2 => 2, _ => 1 };
    p!(w, "shl.b32 %r29, %r8, {tg_cols};");
    p!(w, "add.u32 %r28, %r28, %r29;"); // col of fragment (0,0)
    if let Some(hook) = hook {
        for e in 0..operands {
            p!(w, "ld.param.u64 %hp{e}, [pe{e}];");
        }
        for k in 0..scalars {
            p!(w, "ld.param.u32 %hs{k}, [pu+{}];", gemm_copy::UNIFORM_BYTES as u32 + 4 * k);
        }
        p!(w, "sub.u32 %hm0, %r0, 1;");
        p!(w, "sub.u32 %hm1, %r1, 1;");
        let mut site = 0u32;
        for i in 0..mt {
            for h in 0..2u32 {
                for j in 0..nt {
                    let c = (i * nt + j) * 4 + h * 2;
                    p!(w, "add.u32 %r30, %r27, {};", i * 16 + h * 8);
                    for q in 0..2u32 {
                        p!(w, "add.u32 %hc, %r28, {};", config.col_off(j, q));
                        let col = "%hc";
                        p!(w, "min.u32 %hr, %r30, %hm0;");
                        p!(w, "min.u32 %hk, {col}, %hm1;");
                        let acc = format!("%c{}", c + q);
                        let mut args: Vec<(String, u32)> = vec![(acc.clone(), 32), ("%hr".into(), 32), ("%hk".into(), 32), ("%r1".into(), 32)];
                        args.extend((0..scalars).map(|k| (format!("%hs{k}"), 32)));
                        args.extend((0..operands).map(|e| (format!("%hp{e}"), 64)));
                        w.text.push_str(&hook.expand(site, &args, &acc)?);
                        site += 1;
                    }
                }
            }
        }
    }
    if half {
        // Element by element: the elements of the lower triangle (of the matrix, so of a diagonal tile too) at `C[row * n + col]`,
        // and those below the diagonal, or any of an off-diagonal tile, also at `C[col * n + row]`. A diagonal tile's upper triangle
        // is never stored: the product of the tensor cores is not assumed to be symmetric inside a tile.
        p!(w, "setp.ne.u32 %p7, %r11, %r12;");
        for i in 0..mt {
            for h in 0..2u32 {
                p!(w, "add.u32 %r30, %r27, {};", i * 16 + h * 8);
                p!(w, "setp.lt.u32 %p4, %r30, %r0;");
                for j in 0..nt {
                    for e in 0..2u32 {
                        let c = (i * nt + j) * 4 + h * 2 + e;
                        p!(w, "add.u32 %r32, %r28, {};", config.col_off(j, e));
                        p!(w, "setp.lt.u32 %p5, %r32, %r1;");
                        p!(w, "and.pred %p5, %p5, %p4;");
                        p!(w, "setp.ge.u32 %p8, %r30, %r32;");
                        p!(w, "setp.gt.u32 %p9, %r30, %r32;");
                        p!(w, "or.pred %p8, %p8, %p7;");
                        p!(w, "or.pred %p9, %p9, %p7;");
                        p!(w, "and.pred %p8, %p8, %p5;");
                        p!(w, "and.pred %p9, %p9, %p5;");
                        p!(w, "mad.lo.u32 %r31, %r30, %r1, %r32;");
                        p!(w, "mad.lo.u32 %r33, %r32, %r1, %r30;");
                        p!(w, "mul.wide.u32 %rd5, %r31, 4;");
                        p!(w, "mul.wide.u32 %rd6, %r33, 4;");
                        p!(w, "add.u64 %rd5, %rd5, %rd0;");
                        p!(w, "add.u64 %rd6, %rd6, %rd0;");
                        p!(w, "@%p8 st.global.f32 [%rd5], %c{c};");
                        p!(w, "@%p9 st.global.f32 [%rd6], %c{c};");
                    }
                }
            }
        }
        p!(w, "ret;");
        w.text.push_str("}\n");
        return Ok(w.text);
    }
    if mode.guarded() {
        // Pairs are stored as `v2` only where `n` is even (the row starts 8-byte aligned).
        p!(w, "and.b32 %r35, %r1, 1;");
        p!(w, "setp.eq.u32 %p6, %r35, 0;");
    }
    for i in 0..mt {
        for h in 0..2u32 {
            let row = i * 16 + h * 8;
            p!(w, "add.u32 %r30, %r27, {row};");
            p!(w, "setp.lt.u32 %p4, %r30, %r0;");
            p!(w, "mad.lo.u32 %r31, %r30, %r1, %r28;");
            p!(w, "cvt.u64.u32 %rd5, %r31;");
            p!(w, "add.u64 %rd5, %rd5, %rd4;");
            p!(w, "shl.b64 %rd5, %rd5, 2;");
            p!(w, "add.u64 %rd5, %rd5, %rd0;");
            if ng > 0 {
                // Permuted columns: the thread's outputs of the row, by column from its base.
                let mut outs: Vec<(u32, u32)> = (0..nt).flat_map(|j| (0..2u32).map(move |q| (j, q))).map(|(j, q)| (config.col_off(j, q), (i * nt + j) * 4 + h * 2 + q)).collect();
                outs.sort_unstable();
                if mode.guarded() {
                    for &(off, c) in &outs {
                        p!(w, "add.u32 %r32, %r28, {off};");
                        p!(w, "setp.lt.u32 %p5, %r32, %r1;");
                        p!(w, "and.pred %p5, %p5, %p4;");
                        p!(w, "@%p5 st.global.f32 [%rd5+{}], %c{c};", off * 4);
                    }
                } else {
                    // `n` is a multiple of 4: a run of 4 (2) from an aligned column is inside or outside as a whole.
                    let run = if ng == 1 { 2 } else { 4 };
                    for chunk in outs.chunks(run) {
                        let off = chunk[0].0;
                        debug_assert!(off.is_multiple_of(run as u32) && chunk.iter().enumerate().all(|(e, &(o, _))| o == off + e as u32));
                        p!(w, "add.u32 %r32, %r28, {off};");
                        p!(w, "setp.lt.u32 %p5, %r32, %r1;");
                        p!(w, "and.pred %p5, %p5, %p4;");
                        let regs: Vec<String> = chunk.iter().map(|&(_, c)| format!("%c{c}")).collect();
                        p!(w, "@%p5 st.global.v{run}.f32 [%rd5+{}], {{{}}};", off * 4, regs.join(", "));
                    }
                }
                continue;
            }
            for j in 0..nt {
                p!(w, "add.u32 %r32, %r28, {};", j * 8);
                let c = (i * nt + j) * 4 + h * 2;
                if mode.guarded() {
                    gemm_copy::guarded_pair(&mut w, j * 32, c);
                } else {
                    p!(w, "setp.lt.u32 %p5, %r32, %r1;");
                    p!(w, "and.pred %p5, %p5, %p4;");
                    p!(w, "@%p5 st.global.v2.f32 [%rd5+{}], {{%c{}, %c{}}};", j * 32, c, c + 1);
                }
            }
        }
    }
    p!(w, "ret;");
    w.text.push_str("}\n");
    Ok(w.text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use luma_core::GemmUnit;

    #[test]
    fn every_tile_and_layout_generates_a_kernel() {
        for (rows, cols) in [(128, 128), (128, 64), (64, 128), (64, 64)] {
            for (lhs_transposed, rhs_transposed) in [(false, false), (true, false), (false, true), (true, true)] {
                for lanes in [luma_core::GemmLanes::Vec4, luma_core::GemmLanes::Vec4Tails, luma_core::GemmLanes::Scalar] {
                    let config = Config::of(&GemmSpec::new(rows, cols, lhs_transposed, rhs_transposed, GemmUnit::Tf32).with_lanes(lanes));
                    let text = ptx(&config);
                    assert!(text.contains(".entry main(") && text.trim_end().ends_with('}'));
                    let tri = ptx(&Config::of(&GemmSpec::new(rows, cols, lhs_transposed, rhs_transposed, GemmUnit::Tf32).with_lanes(lanes).with_tri(true)));
                    assert!(tri.contains("%r54") && !text.contains("%r54"), "{rows}x{cols}");
                    let batched = ptx(&Config::of(&GemmSpec::new(rows, cols, lhs_transposed, rhs_transposed, GemmUnit::Tf32).with_lanes(lanes).with_batched()));
                    assert!(batched.contains("[pu+36]") && batched.contains("mov.u32 %r13, 0;") && !text.contains("[pu+36]"));
                    assert_eq!(batched.matches("mma.sync").count(), text.matches("mma.sync").count(), "{rows}x{cols}");
                    if rows == cols {
                        let half = ptx(&Config::of(&GemmSpec::new(rows, cols, lhs_transposed, rhs_transposed, GemmUnit::Tf32).with_lanes(lanes).with_half()));
                        assert!(half.contains("sqrt.rn.f32") && half.contains("st.global.f32 [%rd6]") && half.trim_end().ends_with('}'), "{rows}x{cols}");
                        assert_eq!(half.matches("mma.sync").count(), text.matches("mma.sync").count(), "{rows}x{cols}");
                    }
                    let (warp_rows, warp_cols) = (rows / config.wm, cols / config.wn);
                    // One mma per fragment pair of each of the two k steps of a stage.
                    let expected = (warp_rows / 16) * (warp_cols / 8) * (config.bk / 8);
                    assert_eq!(text.matches("mma.sync").count() as u32, expected, "{rows}x{cols}");
                    assert!(config.shared_bytes() <= 99 * 1024, "{rows}x{cols}: {} bytes of shared memory", config.shared_bytes());
                    assert!(config.threads() <= 256);
                }
            }
        }
    }

    /// Whether the lanes of one shared-memory access (`(lane, first word)` for `width` words each) are free of bank conflicts: a warp's
    /// access of `width` words runs in `width` phases of `32 / width` consecutive lanes, each of which must touch distinct banks.
    fn conflict_free(width: u32, addr: impl Fn(u32) -> u32) -> bool {
        (0..width).all(|phase| {
            let lanes = 32 / width;
            let mut seen = std::collections::HashSet::new();
            (phase * lanes..(phase + 1) * lanes).all(|lane| (0..width).all(|e| seen.insert((addr(lane) + e) % 32)))
        })
    }

    #[test]
    fn fragment_loads_are_free_of_bank_conflicts() {
        for (rows, cols) in [(128, 256), (256, 128), (128, 128), (128, 64), (64, 128), (64, 64)] {
            for (lhs_t, rhs_t) in [(false, false), (true, false), (false, true), (true, true)] {
                for ((wm, wn, bk), lanes) in [(2, 2, 16), (2, 4, 16), (4, 2, 16), (2, 2, 32), (2, 1, 16)].into_iter().flat_map(|c| [luma_core::GemmLanes::Vec4, luma_core::GemmLanes::Scalar].map(|l| (c, l))) {
                    let config = Config { wm, wn, bk, ..Config::of(&GemmSpec::new(rows, cols, lhs_t, rhs_t, GemmUnit::Tf32).with_lanes(lanes)) };
                    let (sa, sb, nt) = (config.a_stride(), config.b_stride(), cols / wn / 8);
                    let (gid, tg) = (|lane: u32| lane / 4, |lane: u32| lane % 4);
                    let what = format!("{rows}x{cols} {lhs_t}/{rhs_t} warps {wm}x{wn} bk {bk}: strides {sa}, {sb}");
                    // Along `k`: `ldmatrix`, each phase of 8 lanes 8 rows of 16 bytes (A: rows `l % 8 + 8 (l / 8 % 2)`, `k` 4 (l / 16);
                    // B transposed: rows `l % 8 + 8 (l / 16)`, `k` 4 (l / 8 % 2)). Otherwise one row `tg` per lane quad.
                    let a_ok = if lhs_t { conflict_free(1, |l| tg(l) * sa + gid(l)) } else { conflict_free(4, |l| (l % 8 + 8 * (l / 8 % 2)) * sa + 4 * (l / 16)) };
                    assert!(a_ok, "A {what}");
                    let ok = match (rhs_t, config.n_group()) {
                        (true, _) => conflict_free(4, |l| (l % 8 + 8 * (l / 16)) * sb + 4 * (l / 8 % 2)),
                        (false, 0) => conflict_free(1, |l| tg(l) * sb + gid(l)),
                        (false, g) => conflict_free(g, |l| tg(l) * sb + g * gid(l)),
                    };
                    assert!(ok, "B {what} (group {})", config.n_group());
                    assert!(nt == 0 || config.n_group() <= 4);
                }
            }
        }
    }
}
