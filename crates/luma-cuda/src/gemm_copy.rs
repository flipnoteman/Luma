//! What the PTX matrix products ([`crate::tensor`], [`crate::sgemm`]) share: the copy of a chunk of four floats from global to shared
//! memory in each of the [`GemmLanes`], and the words of the eight-word uniform.
//!
//! A chunk is four consecutive elements of one row of an operand's tile. Its registers: `%k{x}{j}` the `k` of the chunk (its first one
//! if the chunk runs along `k`, its row's otherwise), `%v{x}{j}` whether its row (along `k`) or its first column is inside the matrix,
//! `%z{x}{j}` the elements of its row left from its first column (a chunk that runs along `m` or `n`), `%g{x}{j}` its global address.

use luma_core::GemmLanes;

use crate::ptx::Ptx;

/// The words of the uniform: `{m, n, k, kc, lda, ldb, a_off, b_off, tri, sa, sb, 0}` (`tri` is `TriangularK`'s word, see [`k_range`]; `sa`
/// and `sb` the batch strides of a batched product, see [`batch_offsets`]; the last is reserved). A launch that passes fewer words has the rest zero.
pub(crate) const UNIFORM_BYTES: usize = 48;

/// How the copies of a kernel guard the edges of the matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Mode {
    /// 16-byte copies of whole chunks: the extents are multiples of 4.
    Aligned,
    /// 16-byte copies, the chunks across an edge cut.
    Tails,
    /// 4-byte copies.
    Scalar,
}

impl Mode {
    pub(crate) fn of(lanes: GemmLanes) -> Mode {
        match lanes {
            GemmLanes::Vec4 => Mode::Aligned,
            GemmLanes::Vec4Tails => Mode::Tails,
            // A lane the kernels do not know is the one that takes any shape.
            _ => Mode::Scalar,
        }
    }

    /// Whether stores and the edges of the copies are guarded element by element.
    pub(crate) fn guarded(self) -> bool {
        self != Mode::Aligned
    }
}

/// The `cp.async` copies of the chunk `j` of operand `x` (`a` or `b`) to the shared address in `dst`, then the advance of its global
/// pointer by `step`. `kleft` is the register with the elements of K left in the slice; `k_contig` says the chunk runs along `k`.
/// Clobbers `%r32`, `%r36`, `%p12`, `%p13`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_chunk(w: &mut Ptx, mode: Mode, k_contig: bool, x: &str, j: u32, dst: &str, kleft: &str, step: &str) {
    match mode {
        Mode::Aligned => {
            p!(w, "setp.lt.s32 %p12, %k{x}{j}, {kleft};");
            p!(w, "and.pred %p12, %p12, %v{x}{j};");
            p!(w, "selp.b32 %r32, 16, 0, %p12;");
            p!(w, "cp.async.cg.shared.global [{dst}], [%g{x}{j}], 16, %r32;");
        }
        Mode::Tails => {
            if k_contig {
                p!(w, "sub.s32 %r36, {kleft}, %k{x}{j};");
                p!(w, "max.s32 %r36, %r36, 0;");
                p!(w, "min.s32 %r36, %r36, 4;");
                p!(w, "shl.b32 %r36, %r36, 2;");
                p!(w, "selp.b32 %r32, %r36, 0, %v{x}{j};");
            } else {
                p!(w, "setp.lt.s32 %p12, %k{x}{j}, {kleft};");
                p!(w, "max.s32 %r36, %z{x}{j}, 0;");
                p!(w, "min.s32 %r36, %r36, 4;");
                p!(w, "shl.b32 %r36, %r36, 2;");
                p!(w, "selp.b32 %r32, %r36, 0, %p12;");
            }
            p!(w, "cp.async.cg.shared.global [{dst}], [%g{x}{j}], 16, %r32;");
        }
        Mode::Scalar => {
            if k_contig {
                p!(w, "sub.s32 %r36, {kleft}, %k{x}{j};");
            } else {
                p!(w, "setp.lt.s32 %p13, %k{x}{j}, {kleft};");
            }
            for e in 0..4u32 {
                if k_contig {
                    p!(w, "setp.gt.s32 %p12, %r36, {e};");
                    p!(w, "and.pred %p12, %p12, %v{x}{j};");
                } else {
                    p!(w, "setp.gt.s32 %p12, %z{x}{j}, {e};");
                    p!(w, "and.pred %p12, %p12, %p13;");
                }
                p!(w, "selp.b32 %r32, 4, 0, %p12;");
                p!(w, "cp.async.ca.shared.global [{dst}+{}], [%g{x}{j}+{}], 4, %r32;", 4 * e, 4 * e);
            }
        }
    }
    p!(w, "add.u64 %g{x}{j}, %g{x}{j}, {step};");
}

/// [`copy_chunk`] for a kernel whose `%z{x}{j}` of a chunk that runs along `m` or `n` already holds the bytes of the chunk inside its row
/// (clamped to 0..=16, see [`row_bytes`]): the cut of a row is fixed for the whole product, so the `Tails` copy of such a chunk is the
/// aligned one's three instructions (`setp`, `selp`, `cp.async`) with that size in place of 16.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_chunk_hoisted(w: &mut Ptx, mode: Mode, k_contig: bool, x: &str, j: u32, dst: &str, kleft: &str, step: &str) {
    if mode == Mode::Tails && !k_contig {
        p!(w, "setp.lt.s32 %p12, %k{x}{j}, {kleft};");
        p!(w, "selp.b32 %r32, %z{x}{j}, 0, %p12;");
        p!(w, "cp.async.cg.shared.global [{dst}], [%g{x}{j}], 16, %r32;");
        p!(w, "add.u64 %g{x}{j}, %g{x}{j}, {step};");
    } else {
        copy_chunk(w, mode, k_contig, x, j, dst, kleft, step);
    }
}

/// Turns `%z{x}{j}` (elements of the row left from the chunk's first column) into the bytes of the chunk that are inside, 0..=16.
pub(crate) fn row_bytes(w: &mut Ptx, x: &str, j: u32) {
    p!(w, "max.s32 %z{x}{j}, %z{x}{j}, 0;");
    p!(w, "min.s32 %z{x}{j}, %z{x}{j}, 4;");
    p!(w, "shl.b32 %z{x}{j}, %z{x}{j}, 2;");
}

/// The 4-byte copies of one operand's tile in element-major order ([`Mode::Scalar`], any leading dimension and offset): copy `e` of a
/// thread is element `tid + e * threads` of the staged tile (`rows` rows of `len` elements, contiguous in memory along a row), so the
/// lanes of a warp copy consecutive elements of a row and each copy instruction reads whole sectors. The tile's rows run along `m`
/// / `n` with `k` along a row (`k_contig`), or along `k`.
pub(crate) struct ElementLanes {
    pub(crate) x: &'static str,
    pub(crate) rows: u32,
    pub(crate) len: u32,
    pub(crate) k_contig: bool,
    pub(crate) stride: u32,
    /// Byte offset of the operand's tile in a stage.
    pub(crate) region: u32,
    pub(crate) base: &'static str,
    pub(crate) origin: &'static str,
    pub(crate) dim: &'static str,
    pub(crate) ld: &'static str,
    pub(crate) threads: u32,
}

impl ElementLanes {
    /// Copies per thread and stage.
    fn count(&self) -> u32 {
        self.rows * self.len / self.threads
    }

    /// Copy `e`'s row and column in the tile, from the thread's first.
    fn at(&self, e: u32) -> (u32, u32) {
        if self.threads >= self.len { (e * (self.threads / self.len), 0) } else { (e / (self.len / self.threads), (e % (self.len / self.threads)) * self.threads) }
    }

    /// Registers: `%ge` the global address of the thread's first copy in the next stage, `%se` the bytes between the rows of two
    /// successive copies, `%de` the shared offset of the first copy, `%fe` the copies' room along `m` / `n` (rows or columns left in
    /// the matrix), `%oe` the thread's first `k` in a stage, `%ke` the room along `k` of the stage being issued.
    pub(crate) fn declare(&self, text: &mut String) {
        let x = self.x;
        text.push_str(&format!("    .reg .b64 %ge{x}, %se{x}, %pe{x};\n    .reg .b32 %de{x}, %fe{x}, %oe{x}, %ke{x};\n"));
    }

    /// The thread's state: its first element `(row0, col0) = (tid / len, tid % len)`. Needs `%r13` (first `k` of the slice). Clobbers
    /// `%r28..%r31`, `%rd3`.
    pub(crate) fn setup(&self, w: &mut Ptx) {
        let (x, len) = (self.x, self.len);
        p!(w, "shr.u32 %r28, %r4, {};", len.trailing_zeros()); // row0
        p!(w, "and.b32 %r29, %r4, {};", len - 1); // col0
        if self.k_contig {
            // Rows along `m` / `n`, `k` along a row.
            p!(w, "add.u32 %r30, {}, %r28;", self.origin);
            p!(w, "sub.s32 %fe{x}, {}, %r30;", self.dim);
            p!(w, "mov.u32 %oe{x}, %r29;");
            p!(w, "mad.lo.u32 %r31, %r30, {}, %r13;", self.ld);
            p!(w, "add.u32 %r31, %r31, %r29;");
        } else {
            p!(w, "add.u32 %r30, {}, %r29;", self.origin);
            p!(w, "sub.s32 %fe{x}, {}, %r30;", self.dim);
            p!(w, "mov.u32 %oe{x}, %r28;");
            p!(w, "add.u32 %r31, %r13, %r28;");
            p!(w, "mad.lo.u32 %r31, %r31, {}, %r30;", self.ld);
        }
        p!(w, "mul.wide.u32 %rd3, %r31, 4;");
        p!(w, "add.u64 %ge{x}, {}, %rd3;", self.base);
        p!(w, "mad.lo.u32 %r31, %r28, {}, %r29;", self.stride);
        p!(w, "shl.b32 %de{x}, %r31, 2;");
        let rows_per_step = if self.threads >= len { self.threads / len } else { 1 };
        p!(w, "mul.wide.u32 %se{x}, {}, {};", self.ld, 4 * rows_per_step);
    }

    /// The copies of the stage at shared offset `%r18` with `kleft` elements of K left, then the advance of the global address by
    /// `step` (a 64-bit register). Straight-line code (a branch around the guards would keep the scheduler from interleaving the
    /// copies with the multiply-adds that follow them, 12 % slower on an RTX 3090). Clobbers `%r32`, `%r33`, `%p12`, `%p13`.
    pub(crate) fn issue(&self, w: &mut Ptx, kleft: &str, step: &str) {
        let x = self.x;
        p!(w, "add.u32 %r33, %r20, %r18;");
        p!(w, "add.u32 %r33, %r33, %de{x};");
        p!(w, "sub.s32 %ke{x}, {kleft}, %oe{x};");
        p!(w, "mov.b64 %pe{x}, %ge{x};");
        // Where a thread's copies share their column (`threads >= len`), the check along it is one predicate for the stage, `%p13`.
        let shared_col = self.threads >= self.len;
        if shared_col {
            if self.k_contig {
                p!(w, "setp.gt.s32 %p13, %ke{x}, 0;");
            } else {
                p!(w, "setp.gt.s32 %p13, %fe{x}, 0;");
            }
        }
        let mut row_at = 0;
        for e in 0..self.count() {
            let (row, col) = self.at(e);
            if row != row_at {
                p!(w, "add.u64 %pe{x}, %pe{x}, %se{x};");
                row_at = row;
            }
            // Inside along `m` / `n` (fixed for the whole product) and along `k` (this stage).
            let (fixed, along_k) = if self.k_contig { (row, col) } else { (col, row) };
            if shared_col {
                let (reg, at) = if self.k_contig { ("fe", fixed) } else { ("ke", along_k) };
                p!(w, "setp.gt.and.s32 %p12, %{reg}{x}, {at}, %p13;");
            } else {
                p!(w, "setp.gt.s32 %p12, %fe{x}, {fixed};");
                p!(w, "setp.gt.and.s32 %p12, %ke{x}, {along_k}, %p12;");
            }
            p!(w, "selp.b32 %r32, 4, 0, %p12;");
            p!(w, "cp.async.ca.shared.global [%r33+{}], [%pe{x}+{}], 4, %r32;", self.region + 4 * (row * self.stride + col), 4 * col);
        }
        p!(w, "add.u64 %ge{x}, %ge{x}, {step};");
    }
}

/// Declares the registers of the chunks of an operand: `n` chunks of operand `x`.
pub(crate) fn declare_chunks(text: &mut String, x: &str, n: u32) {
    text.push_str(&format!("    .reg .b64 %g{x}<{n}>;\n    .reg .b32 %d{x}<{n}>;\n    .reg .b32 %k{x}<{n}>;\n    .reg .b32 %z{x}<{n}>;\n    .reg .pred %v{x}<{n}>;\n"));
}

/// Loads the uniform: `%r0..%r3` `m, n, k, kc`, `%r50..%r53` `lda, ldb, a_off, b_off`, and with `tri` `%r54` `tri`; the offsets are added to the pointers `%rd1` and
/// `%rd2` (clobbers `%rd3`).
pub(crate) fn load_uniform(w: &mut Ptx, tri: bool) {
    p!(w, "ld.param.u32 %r0, [pu];");
    p!(w, "ld.param.u32 %r1, [pu+4];");
    p!(w, "ld.param.u32 %r2, [pu+8];");
    p!(w, "ld.param.u32 %r3, [pu+12];");
    p!(w, "ld.param.u32 %r50, [pu+16];");
    p!(w, "ld.param.u32 %r51, [pu+20];");
    p!(w, "ld.param.u32 %r52, [pu+24];");
    p!(w, "ld.param.u32 %r53, [pu+28];");
    if tri {
        p!(w, "ld.param.u32 %r54, [pu+32];");
    }
    p!(w, "ld.param.u64 %rd0, [pc];");
    p!(w, "ld.param.u64 %rd1, [pa];");
    p!(w, "ld.param.u64 %rd2, [pb];");
    p!(w, "mul.wide.u32 %rd3, %r52, 4;");
    p!(w, "add.u64 %rd1, %rd1, %rd3;");
    p!(w, "mul.wide.u32 %rd3, %r53, 4;");
    p!(w, "add.u64 %rd2, %rd2, %rd3;");
}

/// The first `k` of the workgroup's slice in `%r13` and one past its last in `%r26`: grid layer `z` is slice `z` of `kc` elements
/// (`%r3`), or with `batched` (see [`batch_offsets`]) every layer covers the whole of K (`%r2`). Clobbers `%r25`.
pub(crate) fn k_slice(w: &mut Ptx, batched: bool) {
    if batched {
        p!(w, "mov.u32 %r13, 0;");
        p!(w, "mov.u32 %r26, %r2;");
    } else {
        p!(w, "mov.u32 %r25, %ctaid.z;");
        p!(w, "mul.lo.u32 %r13, %r25, %r3;");
        // klen = min(k, kbeg + kc) - kbeg
        p!(w, "add.u32 %r26, %r13, %r3;");
        p!(w, "min.u32 %r26, %r26, %r2;");
    }
}

/// A batched product (`GemmSpec::batched`): advances the pointers `%rd1` and `%rd2` to the matrices of grid layer `z`, `z * sa` and
/// `z * sb` elements on (`sa` and `sb` the uniform's words 9 and 10), in 64 bits. Clobbers `%r55..%r57` and `%rd3`.
pub(crate) fn batch_offsets(w: &mut Ptx) {
    p!(w, "ld.param.u32 %r55, [pu+36];");
    p!(w, "ld.param.u32 %r56, [pu+40];");
    p!(w, "mov.u32 %r57, %ctaid.z;");
    p!(w, "mul.wide.u32 %rd3, %r57, %r55;");
    p!(w, "shl.b64 %rd3, %rd3, 2;");
    p!(w, "add.u64 %rd1, %rd1, %rd3;");
    p!(w, "mul.wide.u32 %rd3, %r57, %r56;");
    p!(w, "shl.b64 %rd3, %rd3, 2;");
    p!(w, "add.u64 %rd2, %rd2, %rd3;");
}

/// [`k_range`] for a kernel of a product with a triangular operand (`tri`, which loaded `%r54`); else only the length of the slice, `%r14`
/// from `%r13` and `%r26`: the prologue of a plain product has no code for `TriangularK`.
pub(crate) fn k_len(w: &mut Ptx, bm: u32, bn: u32, tri: bool) {
    if tri {
        k_range(w, bm, bn);
    } else {
        p!(w, "sub.u32 %r14, %r26, %r13;");
    }
}

/// The range of K a workgroup covers: with `%r13` the first `k` of its slice and `%r26` one past its last on entry, `%r13` and
/// `%r14` (the length) on exit, cut to what the operand that is a triangle leaves non-zero for the tile `(%r11, %r12)` of edges `bm`
/// x `bn`: `tri` 1 (left operand lower: `k < bm0 + bm`), 2 (left upper: `k >= bm0`), 3 (right lower: `k >= bn0`), 4 (right
/// upper: `k < bn0 + bn`), 0 the whole range. The terms left out are products with zeros. Clobbers `%r27`, `%r28`, `%p15`.
pub(crate) fn k_range(w: &mut Ptx, bm: u32, bn: u32) {
    p!(w, "mov.u32 %r27, 0;");
    p!(w, "mov.u32 %r28, 4294967295;");
    p!(w, "setp.eq.u32 %p15, %r54, 1;");
    p!(w, "@%p15 add.u32 %r28, %r11, {bm};");
    p!(w, "setp.eq.u32 %p15, %r54, 2;");
    p!(w, "@%p15 mov.u32 %r27, %r11;");
    p!(w, "setp.eq.u32 %p15, %r54, 3;");
    p!(w, "@%p15 mov.u32 %r27, %r12;");
    p!(w, "setp.eq.u32 %p15, %r54, 4;");
    p!(w, "@%p15 add.u32 %r28, %r12, {bn};");
    p!(w, "max.u32 %r13, %r13, %r27;");
    p!(w, "min.u32 %r26, %r26, %r28;");
    p!(w, "max.u32 %r26, %r26, %r13;");
    p!(w, "sub.u32 %r14, %r26, %r13;");
}

/// The stores of the pair of accumulators `c0, c1` of one row (`%rd5` its address of column `col`, `%r32` the column, `%p4` whether the row
/// is inside) at byte `at`: `v2` where the pair is inside and the row's alignment allows it (`%p6` the output's `n` is even), else one
/// store each. Clobbers `%r36`, `%p5`, `%p7..%p11`.
pub(crate) fn guarded_pair(w: &mut Ptx, at: u32, c0: u32) {
    p!(w, "setp.lt.u32 %p5, %r32, %r1;");
    p!(w, "and.pred %p5, %p5, %p4;");
    p!(w, "add.u32 %r36, %r32, 1;");
    p!(w, "setp.lt.u32 %p7, %r36, %r1;");
    p!(w, "and.pred %p7, %p7, %p4;");
    p!(w, "and.pred %p8, %p7, %p6;");
    p!(w, "@%p8 st.global.v2.f32 [%rd5+{at}], {{%c{c0}, %c{}}};", c0 + 1);
    p!(w, "not.pred %p9, %p8;");
    p!(w, "and.pred %p10, %p5, %p9;");
    p!(w, "@%p10 st.global.f32 [%rd5+{at}], %c{c0};");
    p!(w, "and.pred %p11, %p7, %p9;");
    p!(w, "@%p11 st.global.f32 [%rd5+{}], %c{};", at + 4, c0 + 1);
}
