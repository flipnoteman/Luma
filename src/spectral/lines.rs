//! The passes of one transform over lines of a given length: the plan (`Lines`) and its recording (`run_lines`).

use crate::builtin::Builtin;
use crate::context::{Context, RawArg, Scratch};
use crate::dft_kernel::{DftPass, LoadKind, MAX_STAGES, Params, StoreKind, Table, WORKGROUP};
use crate::error::LumaError;
use crate::ops::fold_workgroups;

use super::{divisor_up_to, partition, radices_of, tile_elems};

/// A batch of transforms along the middle axis of `[outer][n][inner]` (the first array
/// dimension is the fastest, so `inner` is the product of the dimensions before the axis).
pub(crate) struct Lines<'a> {
    pub(crate) outer: u32,
    pub(crate) n: u32,
    pub(crate) inner: u32,
    pub(crate) src: (&'a luma_core::Buffer, u64),
    pub(crate) dst: (&'a luma_core::Buffer, u64),
    pub(crate) inverse: bool,
    pub(crate) scale: f32,
    pub(crate) load: LoadKind,
    pub(crate) load_table: Option<(&'a luma_core::Buffer, u64, Table)>,
    /// The line length of the input if it is not `n` (for a Hermitian load, the half
    /// spectrum's length).
    pub(crate) n_in: Option<u32>,
    /// Loads of positions from here on are zero.
    pub(crate) n_lim: Option<u32>,
    pub(crate) n_full: u32,
    pub(crate) store: StoreKind,
    pub(crate) store_table: Option<(&'a luma_core::Buffer, u64, Table)>,
    /// The line length of the output if it is not `n`: positions beyond are not written.
    pub(crate) n_out: Option<u32>,
    /// The last pass unpacks the half spectrum of a real signal of `2n` points (see
    /// [`DftPass::post`]); the output has `n + 1` values per line. Needs `inner == 1` and a
    /// last pass of at most half a tile.
    pub(crate) post: bool,
}

pub(super) fn too_large(n: usize) -> LumaError {
    LumaError::DimensionTooLarge { shape: [n, 1, 1, 1] }
}

/// Records the passes of the transform `job`.
pub(crate) fn run_lines(ctx: &Context, scratch: &mut Scratch<'_>, job: &Lines<'_>) -> Result<(), LumaError> {
    let (outer, n, inner) = (job.outer, job.n, job.inner);
    let total = u64::from(outer) * u64::from(n) * u64::from(inner);
    if total > u64::from(u32::MAX) / 2 || n >= 1 << 26 {
        return Err(too_large(total as usize));
    }
    let tile = tile_elems(ctx);
    let sizes = partition(n, tile, inner == 1 && !job.post);
    let passes = sizes.len();
    let line_bytes = total * 8;
    // The buffers the intermediate results go to, alternating; the output itself is one of them
    // when it is a plain complex array.
    let reuse_out = job.store == StoreKind::Complex && job.n_out.is_none() && !job.post;
    let temp_a = if passes > 1 { Some(scratch.take(line_bytes)?) } else { None };
    let temp_b = if passes > 2 && !reuse_out { Some(scratch.take(line_bytes)?) } else { None };
    let mut mids: Vec<(&luma_core::Buffer, u64)> = Vec::new();
    for i in 0..passes.saturating_sub(1) {
        // Pass `i`'s result, counted back from the last pass.
        let back = passes - 2 - i;
        let buffer = if back.is_multiple_of(2) {
            temp_a.as_ref().expect("temporary exists")
        } else if reuse_out {
            job.dst.0
        } else {
            temp_b.as_ref().expect("second temporary exists")
        };
        mids.push((buffer, line_bytes));
    }
    let mut low = inner;
    for (i, &d) in sizes.iter().enumerate() {
        let first = i == 0;
        let last = i + 1 == passes;
        let post = last && job.post;
        let mid = n / (low / inner) / d;
        let j = mid * low;
        let rows = outer * j;
        let cmax = (tile / d).max(1);
        let cols = if post {
            (cmax / 2 * 2).max(2)
        } else if j == 1 {
            cmax.min(outer)
        } else if low > 1 {
            divisor_up_to(low, cmax)
        } else {
            divisor_up_to(mid, cmax)
        };
        let mut radices = [0u8; MAX_STAGES];
        let list = radices_of(d);
        radices[..list.len()].copy_from_slice(&list);
        let in_os = if first && (job.n_in.is_some() || job.load == LoadKind::Hermitian) { job.n_in.unwrap_or(n) * inner } else { n * inner };
        let out_os = if post { (n + 1) * inner } else if last { job.n_out.unwrap_or(n) * inner } else { n * inner };
        let pass = DftPass {
            radices,
            stages: list.len() as u8,
            cols,
            in_fast: j > 1,
            out_fast: low > 1,
            twiddle: mid > 1,
            load: if first { job.load } else { LoadKind::Complex },
            load_table: if first { job.load_table.map_or(Table::None, |t| t.2) } else { Table::None },
            load_limit: first && job.n_lim.is_some(),
            store: if last { job.store } else { StoreKind::Complex },
            store_table: if last { job.store_table.map_or(Table::None, |t| t.2) } else { Table::None },
            store_limit: last && job.n_out.is_some(),
            post,
            unit_inner: inner == 1,
        };
        let out_rs = if low > 1 {
            1
        } else if mid > 1 {
            d
        } else {
            out_os
        };
        let prodh = low / 2 + 1;
        let tpo = prodh.div_ceil((cols / 2).max(1));
        let mut params = Params {
            tiles: if post { outer * tpo } else { rows.div_ceil(cols) },
            rows,
            j,
            low,
            mid,
            in_rs: if j == 1 { in_os } else { 1 },
            in_ds: j,
            in_os,
            out_rs,
            out_ds: if low > 1 { low } else { 1 },
            out_os,
            den: if post { 2 * n } else { d.checked_mul(mid).ok_or_else(|| too_large(n as usize))? },
            inner,
            prod: low / inner,
            n_in: job.n_in.unwrap_or(n),
            n_lim: job.n_lim.unwrap_or(n),
            n_out: job.n_out.unwrap_or(n),
            n_full: job.n_full,
            scale: if last { job.scale } else { 1.0 },
            cj: if job.inverse { -1.0 } else { 1.0 },
            mrs: u32::from(low == 1 && mid > 1),
            tpo,
            prodh,
            inv8: 0.0,
        };
        params.inv8 = (8.0 / f64::from(params.den)) as f32;
        let kernel = ctx.builtin(Builtin::Dft(pass), "f32")?;
        let src = if first { job.src } else { mids[i - 1] };
        let dst = if last { job.dst } else { mids[i] };
        let mut args = vec![RawArg::read(src.0, src.1), RawArg::write(dst.0, dst.1)];
        if let (true, Some((b, bytes, _))) = (first, job.load_table) {
            args.push(RawArg::read(b, bytes));
        }
        if let (true, Some((b, bytes, _))) = (last, job.store_table) {
            args.push(RawArg::read(b, bytes));
        }
        args.push(RawArg::Uniform(bytemuck::bytes_of(&params)));
        let groups = fold_workgroups(ctx, params.tiles)?;
        ctx.launch(&kernel, groups, [params.tiles.saturating_mul(WORKGROUP), 1, 1], &args)?;
        low *= d;
    }
    Ok(())
}
