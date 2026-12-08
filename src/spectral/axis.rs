//! Transforms of a whole array along one axis: complex, and the real forward/inverse with their packing stages.

use crate::builtin::Builtin;
use crate::context::{Context, RawArg, Scratch};
use crate::dft_kernel::{LoadKind, StoreKind, Table, WORKGROUP};
use crate::error::LumaError;
use crate::ops::fold_workgroups;

use super::{is_smooth, partition, Site, tile_elems};
use super::lines::{Lines, run_lines, too_large};

// ---------------------------------------------------------------------------------------------
// Transforms of whole arrays.
// ---------------------------------------------------------------------------------------------

/// The geometry of a transform along `axis` of an array of dimensions `dims`.
pub(super) fn geometry(dims: [usize; 4], axis: usize) -> Result<(u32, u32, u32), LumaError> {
    let to = |v: usize| u32::try_from(v).map_err(|_| too_large(v));
    Ok((to(dims[axis + 1..].iter().product())?, to(dims[axis])?, to(dims[..axis].iter().product())?))
}

pub(super) fn bytes_of(dims: [usize; 4]) -> u64 {
    dims.iter().product::<usize>() as u64 * 8
}

/// The smallest power of two of at least `n`.
fn pow2_at_least(n: u32) -> Result<u32, LumaError> {
    n.checked_next_power_of_two().filter(|&m| m < 1 << 28).ok_or_else(|| too_large(n as usize))
}

/// The input and output of a transform along one axis.
pub(crate) struct AxisIo<'a> {
    pub(crate) src: (&'a luma_core::Buffer, u64),
    pub(crate) dst: (&'a luma_core::Buffer, u64),
    pub(crate) load: LoadKind,
    pub(crate) store: StoreKind,
    /// `n_in` / `n_out` of [`Lines`]: line lengths of the input and output that are not `n`.
    pub(crate) n_in: Option<u32>,
    pub(crate) n_out: Option<u32>,
    pub(crate) n_full: u32,
    pub(crate) store_table: Option<(&'a luma_core::Buffer, u64, Table)>,
    pub(crate) load_table: Option<(&'a luma_core::Buffer, u64, Table)>,
}

/// Records the transform of `n` points along the middle axis of `[outer][n][inner]`, by the
/// direct passes if the length factors into small primes and by Bluestein's algorithm otherwise.
pub(crate) fn run_axis(
    ctx: &Context,
    scratch: &mut Scratch<'_>,
    (outer, n, inner): (u32, u32, u32),
    inverse: bool,
    scale: f32,
    io: &AxisIo<'_>,
    site: Site,
) -> Result<(), LumaError> {
    if is_smooth(n) {
        site.note(ctx, "spectral::stockham");
        return run_lines(
            ctx,
            scratch,
            &Lines {
                outer,
                n,
                inner,
                src: io.src,
                dst: io.dst,
                inverse,
                scale,
                load: io.load,
                load_table: io.load_table,
                n_in: io.n_in,
                n_lim: None,
                n_full: io.n_full,
                store: io.store,
                store_table: io.store_table,
                n_out: io.n_out,
                post: false,
            },
        );
    }
    // Bluestein: X[k] = w[k] sum_j (x[j] w[j]) conj(w)[k - j], a circular convolution of
    // length m >= 2n - 1.
    if io.load == LoadKind::RealPair || io.store == StoreKind::RealPair || io.store_table.is_some() || io.load_table.is_some() {
        return Err(LumaError::InvalidShape("internal: Bluestein with packed or tabled ends".into()));
    }
    site.note(ctx, "spectral::bluestein");
    let tables = chirp_tables(ctx, n, inverse)?;
    let (m, chirp, b_hat) = (tables.m, &tables.chirp, &tables.b_hat);
    let size_bytes = |len: u32| u64::from(outer) * u64::from(len) * u64::from(inner) * 8;
    // Spectrum of the weighted, zero-padded signal times the chirp's.
    let spectrum = scratch.take(size_bytes(m))?;
    run_lines(
        ctx,
        scratch,
        &Lines {
            outer,
            n: m,
            inner,
            src: io.src,
            dst: (&spectrum, size_bytes(m)),
            inverse: false,
            scale: 1.0,
            load: io.load,
            load_table: Some((chirp, u64::from(n) * 8, Table::Line)),
            n_in: Some(io.n_in.unwrap_or(n)),
            n_lim: Some(n),
            n_full: io.n_full,
            store: StoreKind::Complex,
            store_table: Some((b_hat, u64::from(m) * 8, Table::Line)),
            n_out: None,
            post: false,
        },
    )?;
    run_lines(
        ctx,
        scratch,
        &Lines {
            outer,
            n: m,
            inner,
            src: (&spectrum, size_bytes(m)),
            dst: io.dst,
            inverse: true,
            scale: scale / m as f32,
            load: LoadKind::Complex,
            load_table: None,
            n_in: None,
            n_lim: None,
            n_full: 0,
            store: io.store,
            store_table: Some((chirp, u64::from(n) * 8, Table::Line)),
            n_out: Some(io.n_out.unwrap_or(n)),
            post: false,
        },
    )
}

/// The tables of Bluestein's algorithm for one length and direction, kept by the context: the
/// chirp `w[j] = e^(+-i pi j^2 / n)` and the spectrum, of the padded length `m`, of `conj(w)`.
#[derive(Debug)]
pub(crate) struct ChirpTables {
    m: u32,
    chirp: luma_core::Buffer,
    b_hat: luma_core::Buffer,
}

/// The tables for `n` points (built and recorded on first use).
fn chirp_tables(ctx: &Context, n: u32, inverse: bool) -> Result<std::sync::Arc<ChirpTables>, LumaError> {
    if let Some(found) = ctx.chirps().lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(n, inverse)) {
        return Ok(found.clone());
    }
    let m = pow2_at_least(2 * n - 1)?;
    let chirp = ctx.alloc_buffer(u64::from(n) * 8, crate::context::STORAGE_USAGE)?;
    let b_hat = ctx.alloc_buffer(u64::from(m) * 8, crate::context::STORAGE_USAGE)?;
    let mut scratch = Scratch::new(ctx);
    let padded = scratch.take(u64::from(m) * 8)?;
    let params = [n, m, (if inverse { 1.0f32 } else { -1.0 }).to_bits(), 0];
    let kernel = ctx.builtin(Builtin::Chirp, "f32")?;
    let groups = fold_workgroups(ctx, m.div_ceil(WORKGROUP))?;
    ctx.launch(
        &kernel,
        groups,
        [m, 1, 1],
        &[RawArg::write(&chirp, u64::from(n) * 8), RawArg::write(&padded, u64::from(m) * 8), RawArg::Uniform(bytemuck::bytes_of(&params))],
    )?;
    run_lines(
        ctx,
        &mut scratch,
        &Lines {
            outer: 1,
            n: m,
            inner: 1,
            src: (&padded, u64::from(m) * 8),
            dst: (&b_hat, u64::from(m) * 8),
            inverse: false,
            scale: 1.0,
            load: LoadKind::Complex,
            load_table: None,
            n_in: None,
            n_lim: None,
            n_full: 0,
            store: StoreKind::Complex,
            store_table: None,
            n_out: None,
            post: false,
        },
    )?;
    let tables = std::sync::Arc::new(ChirpTables { m, chirp, b_hat });
    let mut cache = ctx.chirps().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if cache.len() >= 16 {
        cache.clear();
    }
    cache.insert((n, inverse), tables.clone());
    Ok(tables)
}

pub(super) fn check_axis(axis: usize) -> Result<(), LumaError> {
    if axis >= 4 {
        return Err(LumaError::InvalidShape(format!("FFT axis {axis} is not below 4")));
    }
    Ok(())
}

/// Launches the real-transform packing kernel over `total` outputs.
fn launch_real_stage(
    ctx: &Context,
    forward: bool,
    (outer, h, inner): (u32, u32, u32),
    scale: f32,
    src: (&luma_core::Buffer, u64),
    dst: (&luma_core::Buffer, u64),
    table: Option<(&luma_core::Buffer, u64)>,
) -> Result<(), LumaError> {
    let total = u64::from(outer) * u64::from(h / 2 + 1) * u64::from(inner);
    let total = u32::try_from(total).map_err(|_| too_large(total as usize))?;
    let params = [outer, h, inner, scale.to_bits()];
    let kernel = ctx.builtin(Builtin::RealStage(forward, table.is_some()), "f32")?;
    let groups = fold_workgroups(ctx, total.div_ceil(WORKGROUP))?;
    let mut args = vec![RawArg::read(src.0, src.1), RawArg::write(dst.0, dst.1)];
    if let Some((b, bytes)) = table {
        args.push(RawArg::read(b, bytes));
    }
    args.push(RawArg::Uniform(bytemuck::bytes_of(&params)));
    ctx.launch(&kernel, groups, [total, 1, 1], &args)
}

/// The transform of real values along `axis` of `dims` into the half spectrum (`n / 2 + 1`
/// values), scaled by `factor`.
#[allow(clippy::too_many_arguments)]
pub(super) fn real_forward(
    ctx: &Context,
    scratch: &mut Scratch<'_>,
    dims: [usize; 4],
    axis: usize,
    factor: f32,
    src: (&luma_core::Buffer, u64),
    dst: (&luma_core::Buffer, u64),
    site: Site,
) -> Result<(), LumaError> {
    let (outer, n, inner) = geometry(dims, axis)?;
    if n % 2 == 0 && is_smooth(n / 2) {
        // The even and odd samples as one complex signal of half the length; the packing step
        // separates their spectra.
        let h = n / 2;
        let sizes = partition(h, tile_elems(ctx), false);
        if inner == 1 && sizes.len() >= 2 && sizes.last().is_some_and(|&d| 2 * d <= tile_elems(ctx)) {
            // The last pass unpacks the spectrum in workgroup memory.
            site.note(ctx, "spectral::real_fwd_fused");
            return run_lines(
                ctx,
                scratch,
                &Lines {
                    outer,
                    n: h,
                    inner,
                    src,
                    dst,
                    inverse: false,
                    scale: factor,
                    load: LoadKind::RealPair,
                    load_table: None,
                    n_in: None,
                    n_lim: None,
                    n_full: 0,
                    store: StoreKind::Complex,
                    store_table: None,
                    n_out: None,
                    post: true,
                },
            );
        }
        site.note(ctx, "spectral::real_fwd_staged");
        let bytes = u64::from(outer) * u64::from(h) * u64::from(inner) * 8;
        let z = scratch.take(bytes)?;
        run_lines(
            ctx,
            scratch,
            &Lines {
                outer,
                n: h,
                inner,
                src,
                dst: (&z, bytes),
                inverse: false,
                scale: 1.0,
                load: LoadKind::RealPair,
                load_table: None,
                n_in: None,
                n_lim: None,
                n_full: 0,
                store: StoreKind::Complex,
                store_table: None,
                n_out: None,
                post: false,
            },
        )?;
        return launch_real_stage(ctx, true, (outer, h, inner), factor, (&z, bytes), dst, None);
    }
    site.note(ctx, "spectral::real_fwd_direct");
    let io = AxisIo { src, dst, load: LoadKind::Real, store: StoreKind::Complex, n_in: None, n_out: Some(n / 2 + 1), n_full: 0, store_table: None, load_table: None };
    run_axis(ctx, scratch, (outer, n, inner), false, factor, &io, site)
}

/// The inverse of [`real_forward`]: `n` real values from the half spectrum along `axis` of
/// `dims` (the dimensions of the output), scaled by `factor`.
#[allow(clippy::too_many_arguments)]
pub(super) fn real_inverse(
    ctx: &Context,
    scratch: &mut Scratch<'_>,
    dims: [usize; 4],
    axis: usize,
    factor: f32,
    src: (&luma_core::Buffer, u64),
    dst: (&luma_core::Buffer, u64),
    product: Option<(&luma_core::Buffer, u64)>,
    site: Site,
) -> Result<(), LumaError> {
    let (outer, n, inner) = geometry(dims, axis)?;
    let k = n / 2 + 1;
    if product.is_some() && !(n % 2 == 0 && is_smooth(n / 2)) {
        return Err(LumaError::InvalidShape("internal: a spectrum product needs an even smooth length".into()));
    }
    if n % 2 == 0 && is_smooth(n / 2) {
        let h = n / 2;
        if inner == 1 {
            // The first pass packs the half spectrum as it loads it.
            site.note(ctx, "spectral::real_inv_fused");
            return run_lines(
                ctx,
                scratch,
                &Lines {
                    outer,
                    n: h,
                    inner,
                    src,
                    dst,
                    inverse: true,
                    scale: factor,
                    load: LoadKind::HalfSpectrum,
                    load_table: product.map(|(b, bytes)| (b, bytes, Table::Slab)),
                    n_in: Some(h + 1),
                    n_lim: None,
                    n_full: 0,
                    store: StoreKind::RealPair,
                    store_table: None,
                    n_out: None,
                    post: false,
                },
            );
        }
        site.note(ctx, "spectral::real_inv_staged");
        let bytes = u64::from(outer) * u64::from(h) * u64::from(inner) * 8;
        let z = scratch.take(bytes)?;
        launch_real_stage(ctx, false, (outer, h, inner), 1.0, src, (&z, bytes), product)?;
        return run_lines(
            ctx,
            scratch,
            &Lines {
                outer,
                n: h,
                inner,
                src: (&z, bytes),
                dst,
                inverse: true,
                scale: factor,
                load: LoadKind::Complex,
                load_table: None,
                n_in: None,
                n_lim: None,
                n_full: 0,
                store: StoreKind::RealPair,
                store_table: None,
                n_out: None,
                post: false,
            },
        );
    }
    site.note(ctx, "spectral::real_inv_direct");
    let io = AxisIo { src, dst, load: LoadKind::Hermitian, store: StoreKind::Real, n_in: Some(k), n_out: None, n_full: n, store_table: None, load_table: None };
    run_axis(ctx, scratch, (outer, n, inner), true, factor, &io, site)
}
