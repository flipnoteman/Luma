//! Products of a `Sparse` matrix with a dense array: `matmul`/`matmul_t` and the row, long-row and merge-path kernels behind them.

use std::panic::Location;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use crate::array::Array;
use crate::error::{LumaError, Result};
use crate::jit::structured::boundary::{dim, OpaqueAttrs};
use crate::jit::structured::families::opaque as opaque_family;
use crate::jit::structured::opaque::opaque;
use crate::jit::structured::strategy::{
    Boundary,
    BoundaryAttrs,
    FamilyTag,
    first_candidate_in,
    note,
    Params,
    StrategyId,
};
use crate::search::Side;
use crate::shape::Shape;
use crate::view::concat;
use super::{
    CHUNK,
    failure,
    GRID_X,
    LONG_ROW,
    LongRows,
    RowParams,
    RowPlan,
    SHORT_ROWS,
    Sparse,
    SparseFormat,
    WORKGROUP,
};
use super::kernels::{
    LONG_ROWS,
    LONG_SUMS,
    merge_carry_source,
    merge_source,
    MERGE_TILE,
    SPMM_ROWS,
    SPMV_ROWS,
};

impl Sparse<f32> {
    // -- Products --

    /// The matrix product `A x` of this `rows x cols` matrix with a dense `x`: a vector (shape
    /// `[cols]`, result `[rows]`) or a matrix of `c` columns (shape `[c, cols]`, result
    /// `[c, rows]`); see [`Sparse::matmul_t`] for `A^T x`. A shape that is neither poisons the
    /// result with [`LumaError::ShapeMismatch`]. `x` may be a pending expression (it is gathered
    /// from inside the kernel). See the guide chapter "Sparse matrices" for how each format runs.
    ///
    /// A product whose output is not the compressed axis of the format (CSC `A x`, CSR `A^T x`,
    /// COO either way) scatters its products with atomic adds the first time. A second one
    /// converts the matrix to the compressed form its output wants (a CSR copy for `A x`, a CSC
    /// copy for `A^T x`, kept with the matrix until it is dropped, at the cost of one more copy
    /// of the entries) and runs from that: faster on rows with many entries and reproducible
    /// to the last bit.
    #[track_caller]
    pub fn matmul(&self, x: &Array<f32>) -> Array<f32> {
        self.product(x, false, "Sparse::matmul", Location::caller())
    }

    /// The product `A^T x` with the transpose of this matrix (no transposed copy is made):
    /// `x` is a vector of `rows` elements or a matrix of shape `[c, rows]`, the result has `cols`
    /// rows. Otherwise as [`Sparse::matmul`].
    #[track_caller]
    pub fn matmul_t(&self, x: &Array<f32>) -> Array<f32> {
        self.product(x, true, "Sparse::matmul_t", Location::caller())
    }

    fn product(&self, x: &Array<f32>, transposed: bool, op: &'static str, loc: &'static Location<'static>) -> Array<f32> {
        let (inner, outer) = if transposed { (self.rows, self.cols) } else { (self.cols, self.rows) };
        let xd = x.shape().dims();
        // A vector of `inner` elements, or `[c, inner]` columns.
        let (c, vector) = if xd[1..] == [1, 1, 1] && xd[0] == inner {
            (1, true)
        } else if xd[2..] == [1, 1] && xd[1] == inner {
            (xd[0], false)
        } else {
            let lhs = self.dense_shape().dims();
            let e = LumaError::ShapeMismatch { lhs, rhs: xd };
            return Array::poisoned(&self.ctx, Shape::from(outer), failure(op, loc, e));
        };
        let out_shape = if vector { Shape::from(outer) } else { Shape::new([c, outer, 1, 1]) };
        if let Some(p) = self.dense_poison(out_shape) {
            return p;
        }
        if !self.ctx.same_as(x.context()) {
            return Array::poisoned(&self.ctx, out_shape, failure(op, loc, LumaError::ContextMismatch));
        }
        let boundary = |native: bool, first_non_native: bool, tiles: bool, long: bool| {
            Boundary::new(
                FamilyTag::Opaque,
                op,
                loc,
                [dim(self.nnz), dim(outer), dim(c), 0],
                BoundaryAttrs::Opaque(OpaqueAttrs { nnz: self.nnz as u64, outer: outer as u64, native, first_non_native, columns: dim(c), tiles, long }),
            )
        };
        if self.nnz == 0 {
            let boundary = boundary(true, false, false, false);
            if let Some((chosen, params)) = first_candidate_in(opaque_family::EMPTY_STRATEGIES, &self.ctx, &boundary) {
                note(&self.ctx, &boundary, chosen, &params, &[]);
            }
            return Array::zeros_on(&self.ctx, out_shape).unwrap_or_else(|e| Array::poisoned(&self.ctx, out_shape, failure(op, loc, e)));
        }
        // The sum over a compressed pointer needs no atomics: CSR `A x`, CSC `A^T x`.
        let native = matches!((self.format, transposed), (SparseFormat::Csr, false) | (SparseFormat::Csc, true));
        // The first product of a non-native format scatters; the next ones convert to the native format once and select again.
        let first_non_native = !native && self.scattered.fetch_add(1, Ordering::Relaxed) == 0;
        if !native && !first_non_native {
            let form = if transposed { self.compressed(SparseFormat::Csc) } else { self.compressed(SparseFormat::Csr) };
            return form.product(x, transposed, op, loc);
        }
        let val = self.val.as_ref().expect("entries");
        if native {
            let minor = if self.format == SparseFormat::Csr { self.col.as_ref() } else { self.row.as_ref() };
            let (minor, ptr) = (minor.expect("entries"), self.ptr.as_ref().expect("compressed"));
            let plan = match self.row_plan(ptr, op, loc) {
                Ok(plan) => plan,
                Err(e) => return Array::poisoned(&self.ctx, out_shape, failure(op, loc, e)),
            };
            let boundary = boundary(true, false, plan.tiles.is_some(), plan.long.is_some());
            let (chosen, params) = first_candidate_in(opaque_family::NATIVE_STRATEGIES, &self.ctx, &boundary).expect("the row kernels always fit a native product");
            note(&self.ctx, &boundary, chosen, &params, &[]);
            let Params::Opaque(params) = params else { unreachable!("an opaque strategy carries OpaqueParams") };
            if let (StrategyId::OPAQUE_SPARSE_SPMV_MERGE, Some(tiles)) = (chosen, &plan.tiles) {
                return match self.merge_product((ptr, minor, val), tiles, &x.reshape(inner), outer) {
                    Ok(y) => y.reshape(out_shape),
                    Err(e) => Array::poisoned(&self.ctx, out_shape, failure(op, loc, e)),
                };
            }
            return match self.rows_kernels(plan, params.lanes_log, (ptr, minor, val), x, c, outer) {
                Ok(y) => y.reshape(out_shape),
                Err(e) => Array::poisoned(&self.ctx, out_shape, failure(op, loc, e)),
            };
        }
        let boundary = boundary(false, true, false, false);
        let (chosen, params) = first_candidate_in(opaque_family::SCATTER_STRATEGIES, &self.ctx, &boundary).expect("the scatter fits a first non-native product");
        note(&self.ctx, &boundary, chosen, &params, &[]);
        let (r, cc) = self.coords();
        let (gather, scatter) = if transposed { (r, cc) } else { (cc, r) };
        if c == 1 {
            return (val * x.reshape(inner).take(&gather)).group_sum(&scatter, outer).reshape(out_shape);
        }
        // `c` columns: the `c` values of an entry are adjacent in `x` and in the result, so an
        // entry's products are one `[c]` run of the product array, scattered with atomics.
        let nnz = self.nnz;
        let j = match Array::<u32>::range_on(&self.ctx, [c, nnz], 0) {
            Ok(j) => j,
            Err(e) => return Array::poisoned(&self.ctx, out_shape, failure(op, loc, e)),
        };
        let wide = |ids: &Array<u32>| ids.reshape([1, nnz]).broadcast_to([c, nnz]) * c as u32 + &j;
        let prod = val.reshape([1, nnz]).broadcast_to([c, nnz]) * x.take(&wide(&gather));
        prod.group_sum(&wide(&scatter), outer * c).reshape(out_shape)
    }

    /// This matrix in a compressed `format` (CSR or CSC), converted once and kept.
    fn compressed(&self, format: SparseFormat) -> &Sparse {
        if self.format == format {
            return self;
        }
        let slot = if format == SparseFormat::Csr { &self.as_csr } else { &self.as_csc };
        slot.get_or_init(|| Box::new(self.to_format(format)))
    }

    /// The row lengths of a compressed matrix (see [`RowPlan`]), read back at the first product.
    fn row_plan(&self, ptr: &Array<u32>, op: &'static str, loc: &'static Location<'static>) -> Result<RowPlan> {
        let plan = self.long.get_or_init(|| {
            opaque!(&self.ctx, SPARSE_ROW_PLAN, op, loc);
            let n = ptr.len() - 1;
            let len = ptr.slice(0, 1..=n) - ptr.slice(0, 0..n);
            let max_len = len.max().item().map_err(Arc::new)?;
            let mut long = None;
            if max_len > LONG_ROW
                && let Some(rows) = len.gt(LONG_ROW).nonzero().map_err(Arc::new)?
            {
                let ends = ((len.take(&rows) + (CHUNK - 1)) / CHUNK).cumsum(0).cache();
                let zero = Array::<u32>::zeros_on(&self.ctx, 1).map_err(Arc::new)?;
                let piece_ptr = concat(0, [&zero, &ends]).cache();
                let pieces = ends.slice(0, rows.len() - 1..rows.len()).item().map_err(Arc::new)? as usize;
                long = Some(LongRows { rows, piece_ptr, pieces });
            }
            let mut tiles = None;
            if max_len > SHORT_ROWS {
                let nb = self.nnz.div_ceil(MERGE_TILE as usize);
                let first = (Array::<u32>::range_on(&self.ctx, nb + 1, 0).map_err(Arc::new)? * MERGE_TILE).minimum(self.nnz as u32);
                tiles = Some(ptr.searchsorted(&first, Side::Left).cache());
            }
            Ok(RowPlan { long, tiles })
        });
        match plan {
            Ok(plan) => Ok(plan.clone()),
            Err(e) => Err(LumaError::clone(e)),
        }
    }

    /// `y = A x` for a compressed matrix by the tile kernel ([`merge_source`]) and its carry pass.
    fn merge_product(&self, (ptr, minor, val): (&Array<u32>, &Array<u32>, &Array<f32>), tiles: &Array<u32>, x: &Array<f32>, outer: usize) -> Result<Array<f32>> {
        use crate::array::Failure;
        use crate::context::{RawArg, Scratch};
        // The same buffers are bound twice, as scalars and as `vec4`s, which the typed kernel
        // arguments of `launch_raw` do not allow.
        let plain = |f: Failure| match f {
            Failure::New(e) => e,
            Failure::Inherited(e) => LumaError::clone(&e),
        };
        let ctx = &self.ctx;
        let nb = self.nnz.div_ceil(MERGE_TILE as usize);
        let y = Array::<f32>::alloc(ctx, Shape::from(outer))?;
        let y_storage = Arc::clone(y.storage().map_err(plain)?);
        let y_pin = y_storage.pin_single()?;
        let (ptr_pin, ptr_bytes) = ptr.ready().map_err(plain)?;
        let (minor_pin, minor_bytes) = minor.ready().map_err(plain)?;
        let (val_pin, val_bytes) = val.ready().map_err(plain)?;
        let (x_pin, x_bytes) = x.ready().map_err(plain)?;
        let (tiles_pin, tiles_bytes) = tiles.ready().map_err(plain)?;
        let mut scratch = Scratch::new(ctx);
        let sc_bytes = nb as u64 * 12;
        let sc = scratch.take(sc_bytes)?;
        let nbu = u32::try_from(nb).map_err(|_| LumaError::DimensionTooLarge { shape: [nb, 1, 1, 1] })?;
        // `Params` of the kernels: the entries, the rows, the tiles, the last index of `x`.
        let params = [self.nnz as u32, outer as u32, nbu, (x.len() - 1) as u32];
        let uniform = bytemuck::cast_slice::<u32, u8>(&params);
        let core = ctx.jit().scan_kernel(ctx, "sparse_spmv_tiles".into(), "sparse_spmv_tiles", merge_source)?;
        let args = [
            RawArg::read(ptr_pin.buffer(), ptr_bytes),
            RawArg::read(minor_pin.buffer(), minor_bytes),
            RawArg::read(val_pin.buffer(), val_bytes),
            RawArg::read(x_pin.buffer(), x_bytes),
            RawArg::read(tiles_pin.buffer(), tiles_bytes),
            RawArg::write(y_pin.buffer(), y.byte_len()),
            RawArg::write(&sc, sc_bytes),
            RawArg::Uniform(uniform),
            RawArg::read(minor_pin.buffer(), minor_bytes),
            RawArg::read(val_pin.buffer(), val_bytes),
        ];
        ctx.launch(&core, crate::ops::fold_workgroups(ctx, nbu)?, [nbu, 1, 1], &args)?;
        if nb > 1 {
            let core = ctx.jit().scan_kernel(ctx, "sparse_spmv_carry".into(), "sparse_spmv_carry", merge_carry_source)?;
            let args = [RawArg::write(y_pin.buffer(), y.byte_len()), RawArg::read(&sc, sc_bytes), RawArg::read(ptr_pin.buffer(), ptr_bytes), RawArg::Uniform(uniform)];
            ctx.launch(&core, crate::ops::fold_workgroups(ctx, nbu.div_ceil(128))?, [nbu, 1, 1], &args)?;
        }
        drop(scratch);
        Ok(y)
    }

    /// `Y = A X` for a compressed matrix (`ptr`, the `minor` index of every entry, `val`) and a
    /// vector or a dense `X` of shape `[c, inner]`, from the row kernels: rows of at most
    /// [`LONG_ROW`] entries by `2^k` lanes each (a vector: `2^k` the power of two nearest the
    /// mean row length, at most 32) or by one invocation per output element (columns: the `c`
    /// invocations of a row read the same entry and `c` adjacent elements of `X`, so the gather is
    /// coalesced), longer rows by a workgroup per row (and column). Sums are in entry order per
    /// lane, so the results are the same on every run.
    fn rows_kernels(&self, plan: RowPlan, lanes_log: u32, (ptr, minor, val): (&Array<u32>, &Array<u32>, &Array<f32>), x: &Array<f32>, c: usize, outer: usize) -> Result<Array<f32>> {
        let shape = if c == 1 { Shape::from(outer) } else { Shape::new([c, outer, 1, 1]) };
        shape.validate()?;
        let total = u32::try_from(shape.len()).map_err(|_| LumaError::DimensionTooLarge { shape: shape.dims() })?;
        let long = plan.long.clone();
        let mut y = Array::<f32>::alloc(&self.ctx, shape)?;
        let grid = |groups: usize| -> Result<[u32; 3]> {
            let groups = u32::try_from(groups).map_err(|_| LumaError::DimensionTooLarge { shape: [groups, 1, 1, 1] })?;
            Ok([groups.min(GRID_X), groups.div_ceil(GRID_X), 1])
        };
        if c == 1 {
            let kernel = self.ctx.kernel(SPMV_ROWS).label("sparse_spmv_rows").build()?;
            let params = RowParams { shape: lanes_log, total: outer as u32, cap: LONG_ROW, chunks: 1 };
            let groups = (outer << lanes_log).div_ceil(WORKGROUP as usize);
            kernel.launch_raw(grid(groups)?, crate::args![ptr, minor, val, x, &mut y, crate::kernel::uniform(&params)])?;
        } else {
            let kernel = self.ctx.kernel(SPMM_ROWS).label("sparse_spmm_rows").build()?;
            let params = RowParams { shape: c as u32, total, cap: LONG_ROW, chunks: 1 };
            let groups = (total as usize).div_ceil(WORKGROUP as usize);
            kernel.launch_raw(grid(groups)?, crate::args![ptr, minor, val, x, &mut y, crate::kernel::uniform(&params)])?;
        }
        if let Some(long) = long {
            let (m, workgroups) = (long.rows.len(), long.pieces * c);
            let mut part = Array::<f32>::alloc(&self.ctx, Shape::from(workgroups))?;
            let kernel = self.ctx.kernel(LONG_ROWS).label("sparse_long_rows").build()?;
            let params = RowParams { shape: c as u32, total: m as u32, cap: LONG_ROW, chunks: CHUNK };
            kernel.launch_raw(grid(workgroups)?, crate::args![ptr, minor, val, x, &mut part, &long.rows, &long.piece_ptr, crate::kernel::uniform(&params)])?;
            let sums = self.ctx.kernel(LONG_SUMS).label("sparse_long_sums").build()?;
            let params = RowParams { shape: c as u32, total: (m * c) as u32, cap: LONG_ROW, chunks: CHUNK };
            sums.launch([(m * c) as u32], crate::args![&part, &long.rows, &long.piece_ptr, &mut y, crate::kernel::uniform(&params)])?;
        }
        Ok(y)
    }
}
