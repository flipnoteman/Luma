//! Host evaluation of small matrix products (through the platform's `sgemm` where there is one).

use crate::array::{Array, Storage};
use crate::context::Context;
use crate::gpu_type::ElemLayout;
use crate::jit::structured::contraction::{matrix_window, MatrixWindow};
use crate::jit::{AxisMap, Edge, ElemTy, OpKind, ShiftKind, Src};
use std::sync::Arc;
use crate::shape::Shape;

use super::{Eval, host_ok, MAX_HOST_ELEMS, Words};
use super::eval::Opnd;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(target_os = "macos")]
const ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const TRANS: i32 = 112;

/// `c = op(a) op(b)` for row-major `m x k` and `k x n` operands (stored transposed if `ta` / `tb`), read through the leading
/// dimensions `lda` / `ldb` of the matrices they are windows of.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn sgemm(a: &[f32], lda: usize, ta: bool, b: &[f32], ldb: usize, tb: bool, c: &mut [f32], m: usize, n: usize, k: usize) {
    // SAFETY: the callers check that the operands hold the `m x k` and `k x n` windows (`Side::fits`) and `c` holds `m * n`
    // floats; the leading dimensions are those of the storage orders.
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            if ta { TRANS } else { NO_TRANS },
            if tb { TRANS } else { NO_TRANS },
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn sgemm(a: &[f32], lda: usize, ta: bool, b: &[f32], ldb: usize, tb: bool, c: &mut [f32], m: usize, n: usize, k: usize) {
    let at = |i: usize, l: usize| if ta { a[l * lda + i] } else { a[i * lda + l] };
    let bt = |l: usize, j: usize| if tb { b[j * ldb + l] } else { b[l * ldb + j] };
    c.fill(0.0);
    for row in 0..m {
        let out = &mut c[row * n..(row + 1) * n];
        for kk in 0..k {
            let av = at(row, kk);
            for (j, o) in out.iter_mut().enumerate() {
                *o += av * bt(kk, j);
            }
        }
    }
}

/// Whether the host's `sgemm` is the platform's matrix unit (Accelerate on Apple Silicon: AMX), which the dispatch to it prices as such.
pub(crate) const FAST_SGEMM: bool = cfg!(target_os = "macos");

/// A matrix operand that stays where it is stored: the buffer, where the matrix starts in it (`off`), its leading dimension and
/// whether the buffer holds the transpose.
struct Side {
    storage: Arc<Storage>,
    off: usize,
    ld: usize,
    trans: bool,
}

impl Side {
    /// The operand `array` of `rows x cols` as it is stored (a buffer, or a window of one that is evaluated), never evaluating anything.
    fn of(array: &Array<f32>, rows: usize, cols: usize) -> Option<Side> {
        let plain = |storage: &Arc<Storage>| (storage.len() == rows * cols).then(|| Side { storage: Arc::clone(storage), off: 0, ld: cols, trans: false });
        let side = if let Some(node) = array.pending() {
            match matrix_window(array) {
                Some(MatrixWindow { src: Src::Buffer(storage), offset, ld, transposed }) => Side { storage, off: offset as usize, ld: ld as usize, trans: transposed },
                Some(MatrixWindow { src: Src::Node(source), offset, ld, transposed }) => {
                    Side { storage: Arc::clone(source.evaluated()?), off: offset as usize, ld: ld as usize, trans: transposed }
                }
                _ => plain(node.evaluated()?)?,
            }
        } else if array.structured().is_some() {
            return None;
        } else {
            plain(array.storage_if_valid()?)?
        };
        (side.storage.layout() == ElemLayout::plain(4) && side.fits(rows, cols)).then_some(side)
    }

    /// Whether the `rows x cols` matrix (as the product reads it) lies inside the buffer.
    fn fits(&self, rows: usize, cols: usize) -> bool {
        let (r, c) = if self.trans { (cols, rows) } else { (rows, cols) };
        r > 0 && c > 0 && self.ld >= c && (r - 1).checked_mul(self.ld).and_then(|v| v.checked_add(self.off + c)).is_some_and(|end| end <= self.storage.len())
    }

    /// The floats from the start of the matrix.
    fn floats<'b>(&self, bytes: &'b [u8]) -> Option<&'b [f32]> {
        let floats: &'b [f32] = bytemuck::try_cast_slice(bytes.get(..self.storage.len() * 4)?).ok()?;
        floats.get(self.off..)
    }
}

/// Calls `f` with the floats of both operands, borrowed in place while they are idle: the buffers are locked in the order of their
/// ids (the same one once).
fn borrow<R>(a: &Side, b: &Side, f: impl FnOnce(&[f32], &[f32]) -> R) -> Option<R> {
    if a.storage.id() == b.storage.id() {
        return a.storage.with_host_bytes(|bytes| Some(f(a.floats(bytes)?, b.floats(bytes)?))).flatten();
    }
    let (first, second, swapped) = if a.storage.id() < b.storage.id() { (a, b, false) } else { (b, a, true) };
    first.storage.with_host_bytes(|x| {
        second.storage.with_host_bytes(|y| {
            let (x, y) = (first.floats(x)?, second.floats(y)?);
            Some(if swapped { f(y, x) } else { f(x, y) })
        })?
    })?
}

/// The operands of `lhs` (`m x k`) times `rhs` (`k x n`) when both are buffers (or windows of buffers) the host reads in place now.
fn in_place(lhs: &Array<f32>, rhs: &Array<f32>, m: usize, n: usize, k: usize) -> Option<[Side; 2]> {
    let sides = [Side::of(lhs, m, k)?, Side::of(rhs, k, n)?];
    borrow(&sides[0], &sides[1], |_, _| ())?;
    Some(sides)
}

/// The words of the array a pending 2-D transpose reads, if `array` is one.
fn transposed_source(ev: &mut Eval<'_>, array: &Array<f32>) -> Option<Words> {
    let node = array.pending()?;
    let op = node.op();
    let OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) = op.kind else { return None };
    let unit = |from: u8| AxisMap { from, start: 0, step: 1 };
    // A reshape of a pending view shares its node, which keeps the shape it was made with.
    let swaps = op.ty == ElemTy::F32
        && array.shape().dims().map(|extent| u32::try_from(extent).ok()) == map.out.map(Some)
        && map.axes[0] == unit(1)
        && map.axes[1] == unit(0)
        && map.axes[2] == unit(2)
        && map.axes[3] == unit(3)
        && map.src[0] == map.out[1]
        && map.src[1] == map.out[0]
        && map.src[2..] == [1, 1]
        && map.out[2..] == [1, 1];
    if !swaps || node.len() > MAX_HOST_ELEMS || node.failure().is_some() || node.is_looped() {
        return None;
    }
    let args = node.operands()?;
    match ev.src(&args[0], node.len())? {
        Opnd::Arr(words) => Some(words),
        Opnd::Scalar(_) => None,
    }
}

/// `lhs` (`m x k`) times `rhs` (`k x n`), row-major, on the host, when both are buffers (or windows of buffers) the host reads where they
/// are now: nothing is evaluated or copied.
pub(crate) fn try_matmul_in_place(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, m: usize, n: usize, k: usize) -> Option<Array<f32>> {
    if !host_ok(ctx) || lhs.error().is_some() || rhs.error().is_some() {
        return None;
    }
    let [a, b] = in_place(lhs, rhs, m, n, k)?;
    let mut ran = false;
    let storage = Storage::alloc_host(ctx, m * n, ElemLayout::plain(4), |dst| {
        if let Ok(c) = bytemuck::try_cast_slice_mut::<u8, f32>(dst) {
            ran = borrow(&a, &b, |x, y| sgemm(x, a.ld, a.trans, y, b.ld, b.trans, c, m, n, k)).is_some();
        }
    })
    .ok()?;
    ran.then(|| Array::from_storage(ctx, Shape::from([n, m, 1, 1]), storage))
}

/// [`try_matmul_in_place`], else with the operands evaluated and copied on the host; a transposed operand of another kind is read
/// from the array it transposes and handed to the product as transposed.
pub(crate) fn try_matmul(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, m: usize, n: usize, k: usize) -> Option<Array<f32>> {
    if !host_ok(ctx) || lhs.error().is_some() || rhs.error().is_some() {
        return None;
    }
    if let Some(out) = try_matmul_in_place(ctx, lhs, rhs, m, n, k) {
        return Some(out);
    }
    let mut ev = Eval::new(ctx);
    let mut operand = |array: &Array<f32>| match transposed_source(&mut ev, array) {
        Some(words) => Some((words, true)),
        None => ev.array(array).map(|words| (words, false)),
    };
    let (a, ta) = operand(lhs)?;
    let (b, tb) = operand(rhs)?;
    if a.len() != m * k || b.len() != k * n {
        return None;
    }
    let (a, b): (&[f32], &[f32]) = (bytemuck::cast_slice(&a[..]), bytemuck::cast_slice(&b[..]));
    let (lda, ldb) = (if ta { m } else { k }, if tb { k } else { n });
    let storage = Storage::alloc_host(ctx, m * n, ElemLayout::plain(4), |dst| match bytemuck::try_cast_slice_mut::<u8, f32>(dst) {
        Ok(c) => sgemm(a, lda, ta, b, ldb, tb, c, m, n, k),
        Err(_) => {
            let mut c = vec![0.0f32; m * n];
            sgemm(a, lda, ta, b, ldb, tb, &mut c, m, n, k);
            dst.copy_from_slice(bytemuck::cast_slice(&c));
        }
    })
    .ok()?;
    Some(Array::from_storage(ctx, Shape::from([n, m, 1, 1]), storage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::DecisionSite;

    /// `[k, m]` by `[n, k]`, row-major, in `f64`.
    fn reference(a: &[f32], b: &[f32], (m, n, k): (usize, usize, usize)) -> Vec<f32> {
        (0..m * n).map(|at| (0..k).map(|l| f64::from(a[(at / n) * k + l]) * f64::from(b[l * n + at % n])).sum::<f64>() as f32).collect()
    }

    fn data(len: usize, salt: usize) -> Vec<f32> {
        (0..len).map(|i| (((i * 37 + salt * 11) % 101) as f32 - 50.0) / 64.0).collect()
    }

    fn close(got: &[f32], want: &[f32], k: usize) {
        assert_eq!(got.len(), want.len());
        let tolerance = 1e-5 * k as f32;
        for (at, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tolerance * w.abs().max(1.0), "element {at}: {g} against {w}");
        }
    }

    /// Where the product of two evaluated `[side, side]` matrices ran, and its values.
    fn product(ctx: &Context, side: usize) -> (String, Vec<f32>, Vec<f32>) {
        let (ha, hb) = (data(side * side, 1), data(side * side, 2));
        let a = Array::from_slice_on(ctx, &ha, [side, side]).unwrap();
        let b = Array::from_slice_on(ctx, &hb, [side, side]).unwrap();
        a.eval().unwrap();
        ctx.sync().unwrap();
        ctx.record_decisions(true);
        let c = a.matmul(&b);
        let got = c.to_vec().unwrap();
        let plans: Vec<_> = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::MatmulPlan).collect();
        assert_eq!(plans.len(), 1, "{plans:?}");
        (plans[0].chosen.to_string(), got, reference(&ha, &hb, (side, side, side)))
    }

    /// The matrix unit takes the products an idle unified-memory device would otherwise launch for, reading the operands in place.
    fn matrix_unit() -> Option<Context> {
        // The matrix unit's results differ from the device's in the last bits: the numerics must allow a host placement.
        let numerics = crate::Numerics::default().with_reduced(crate::Reduced::HOST_PLACEMENT, true);
        let ctx = Context::with_options(crate::ContextOptions::from_env().numerics(numerics)).ok()?;
        (FAST_SGEMM && ctx.can_run_on_host()).then_some(ctx)
    }

    #[test]
    fn an_idle_product_runs_on_the_matrix_unit_in_place() {
        let Some(ctx) = matrix_unit() else { return };
        let (chosen, got, want) = product(&ctx, 256);
        assert_eq!(chosen, "host");
        close(&got, &want, 256);
    }

    #[test]
    fn a_product_above_the_matrix_unit_cap_stays_on_the_device() {
        let Some(ctx) = matrix_unit() else { return };
        let (chosen, got, want) = product(&ctx, 1024);
        assert_ne!(chosen, "host");
        close(&got, &want, 1024);
    }

    #[test]
    fn a_product_queued_behind_device_work_stays_on_the_device() {
        let Some(ctx) = matrix_unit() else { return };
        let big = Array::from_slice_on(&ctx, &data(4096 * 4096, 3), [4096, 4096]).unwrap();
        big.eval().unwrap();
        let (ha, hb) = (data(256 * 256, 1), data(256 * 256, 2));
        let a = Array::from_slice_on(&ctx, &ha, [256, 256]).unwrap();
        let b = Array::from_slice_on(&ctx, &hb, [256, 256]).unwrap();
        a.eval().unwrap();
        b.eval().unwrap();
        ctx.sync().unwrap();
        let queued = big.matmul(&big);
        queued.eval().unwrap();
        ctx.flush().unwrap();
        if !ctx.hal().gpu_busy() {
            return;
        }
        ctx.record_decisions(true);
        let c = a.matmul(&b);
        c.eval().unwrap();
        let plans: Vec<_> = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::MatmulPlan).collect();
        assert!(plans.iter().all(|d| d.chosen != "host"), "{plans:?}");
        close(&c.to_vec().unwrap(), &reference(&ha, &hb, (256, 256, 256)), 256);
    }

    #[test]
    fn a_block_of_a_stored_matrix_is_read_where_it_is() {
        let Some(ctx) = matrix_unit() else { return };
        let (rows, cols, m, n, k) = (300usize, 320usize, 200usize, 180usize, 160usize);
        let (ha, hb) = (data(rows * cols, 4), data(k * 400, 5));
        let a = Array::from_slice_on(&ctx, &ha, [cols, rows]).unwrap();
        let b = Array::from_slice_on(&ctx, &hb, [400, k]).unwrap();
        a.eval().unwrap();
        b.eval().unwrap();
        ctx.sync().unwrap();
        let (lhs, rhs) = (a.slice(0, 7..7 + k).slice(1, 11..11 + m), b.slice(0, 20..20 + n));
        let block = |h: &[f32], ld: usize, r0: usize, c0: usize, r: usize, c: usize| -> Vec<f32> { (0..r * c).map(|at| h[(r0 + at / c) * ld + c0 + at % c]).collect() };
        let want = reference(&block(&ha, cols, 11, 7, m, k), &block(&hb, 400, 0, 20, k, n), (m, n, k));
        let got = try_matmul_in_place(&ctx, &lhs, &rhs, m, n, k).expect("the host takes the product");
        close(&got.to_vec().unwrap(), &want, k);
    }

    #[test]
    fn a_transposed_operand_is_read_where_it_is() {
        let Some(ctx) = matrix_unit() else { return };
        let (m, n, k) = (192usize, 224usize, 160usize);
        let (ha, hb) = (data(k * m, 6), data(n * k, 7));
        let a = Array::from_slice_on(&ctx, &ha, [m, k]).unwrap();
        let b = Array::from_slice_on(&ctx, &hb, [k, n]).unwrap();
        a.eval().unwrap();
        b.eval().unwrap();
        ctx.sync().unwrap();
        let (lhs, rhs) = (a.transpose(), b.transpose());
        let at = |h: &[f32], rows: usize, cols: usize| -> Vec<f32> { (0..rows * cols).map(|i| h[(i % cols) * rows + i / cols]).collect() };
        let want = reference(&at(&ha, m, k), &at(&hb, k, n), (m, n, k));
        let got = try_matmul_in_place(&ctx, &lhs, &rhs, m, n, k).expect("the host takes the product");
        close(&got.to_vec().unwrap(), &want, k);
    }

    /// Where each of `calls` products at one call site ran (`true`: on the host), the result of each read back or fed to a device kernel.
    fn routes(ctx: &Context, calls: usize, read_back: bool) -> Vec<bool> {
        let (m, n, k) = (1024usize, 512usize, 64usize);
        let a = Array::from_slice_on(ctx, &data(k * m, 8), [k, m]).unwrap();
        let b = Array::from_slice_on(ctx, &data(n * k, 9), [n, k]).unwrap();
        a.eval().unwrap();
        b.eval().unwrap();
        ctx.sync().unwrap();
        ctx.record_decisions(true);
        let mut routes = Vec::new();
        for _ in 0..calls {
            let c = a.matmul(&b);
            if read_back {
                c.to_vec().unwrap();
            } else {
                // More elements than the host's elementwise route takes: a device kernel binds the product's buffer.
                (&c * 2.0).eval().unwrap();
            }
            ctx.sync().unwrap();
            let plans: Vec<_> = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::MatmulPlan).collect();
            assert_eq!(plans.len(), 1, "{plans:?}");
            routes.push(plans[0].chosen == "host");
        }
        routes
    }

    #[test]
    fn a_product_whose_results_feed_device_kernels_leaves_the_host() {
        let Some(ctx) = matrix_unit() else { return };
        let routes = routes(&ctx, 5, false);
        assert!(routes[0], "{routes:?}");
        assert!(!routes[3] && !routes[4], "{routes:?}");
    }

    #[test]
    fn a_product_that_is_read_back_stays_on_the_host() {
        let Some(ctx) = matrix_unit() else { return };
        assert_eq!(routes(&ctx, 5, true), [true; 5]);
    }
}
