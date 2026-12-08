//! Host evaluation of small matrix products (through the platform's `sgemm` where there is one).

use crate::array::{Array, Storage};
use crate::context::Context;
use crate::gpu_type::ElemLayout;
use crate::jit::{AxisMap, Edge, ElemTy, OpKind, ShiftKind};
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

/// `c = op(a) op(b)` for row-major `m x k` and `k x n` operands (stored transposed if `ta` / `tb`).
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn sgemm(a: &[f32], ta: bool, b: &[f32], tb: bool, c: &mut [f32], m: usize, n: usize, k: usize) {
    let (lda, ldb) = (if ta { m } else { k }, if tb { k } else { n });
    // SAFETY: the operands hold `m * k`, `k * n` and `m * n` floats (checked by the caller) and
    // the leading dimensions are those of their storage orders.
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
fn sgemm(a: &[f32], ta: bool, b: &[f32], tb: bool, c: &mut [f32], m: usize, n: usize, k: usize) {
    let transposed = |x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        // `x` is `cols x rows` row-major; the result is `rows x cols` row-major.
        let mut out = vec![0.0; x.len()];
        for r in 0..rows {
            for q in 0..cols {
                out[r * cols + q] = x[q * rows + r];
            }
        }
        out
    };
    let (a_rm, b_rm);
    let a = if ta { a_rm = transposed(a, m, k); &a_rm[..] } else { a };
    let b = if tb { b_rm = transposed(b, k, n); &b_rm[..] } else { b };
    c.fill(0.0);
    for row in 0..m {
        let out = &mut c[row * n..(row + 1) * n];
        for kk in 0..k {
            let av = a[row * k + kk];
            for (o, &bv) in out.iter_mut().zip(&b[kk * n..(kk + 1) * n]) {
                *o += av * bv;
            }
        }
    }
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

/// `lhs` (`m x k`) times `rhs` (`k x n`), row-major, on the host. A transposed operand is read
/// from the array it transposes and handed to the product as transposed.
pub(crate) fn try_matmul(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, m: usize, n: usize, k: usize) -> Option<Array<f32>> {
    if !host_ok(ctx) || lhs.error().is_some() || rhs.error().is_some() {
        return None;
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
    let storage = Storage::alloc_host(ctx, m * n, ElemLayout::plain(4), |dst| match bytemuck::try_cast_slice_mut::<u8, f32>(dst) {
        Ok(c) => sgemm(a, ta, b, tb, c, m, n, k),
        Err(_) => {
            let mut c = vec![0.0f32; m * n];
            sgemm(a, ta, b, tb, &mut c, m, n, k);
            dst.copy_from_slice(bytemuck::cast_slice(&c));
        }
    })
    .ok()?;
    Some(Array::from_storage(ctx, Shape::from([n, m, 1, 1]), storage))
}
