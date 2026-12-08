//! The methods of arrays behind the scans and reductions along an axis: tracing the operator, the geometry of the lines and the arg reductions.

use std::panic::Location;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use crate::array::{Array, Failure};
use crate::builtin::{ReduceList, ReduceOp, MAX_REDUCTIONS};
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::gpu_type::{ElemLayout, ScalarType};
use crate::jit::{operator_source, ElemTy, Operator};
use crate::ops::Outcome;
use crate::reduce::Reduction;
use crate::shape::Shape;

use super::{Bound, Cells, Input, Lines};
use super::api::add;

/// The traced operator `+` of every element type (see [`Array::sum_operator`]).
type SumOperators = Mutex<Vec<(&'static str, Arc<Operator>)>>;

/// The operator of a scan: an elementwise closure of two arguments.
pub(crate) type ScanOp<'a, T> = dyn Fn(&Array<T>, &Array<T>) -> Array<T> + 'a;

fn not_elementwise() -> Failure {
    LumaError::InvalidShape("the scan operator must be an elementwise expression of its two arguments".into()).into()
}

impl<T: ScalarType> Array<T> {
    /// `op` traced on two one-element placeholders as a WGSL function.
    pub(crate) fn trace_operator(&self, op: &ScanOp<'_, T>) -> Outcome<Operator> {
        Self::trace_operator_on(self.context(), op)
    }

    /// [`Array::trace_operator`] on the context `ctx`.
    pub(crate) fn trace_operator_on(ctx: &Context, op: &ScanOp<'_, T>) -> Outcome<Operator> {
        let a = Array::<T>::alloc(ctx, Shape::from(1usize))?;
        let b = Array::<T>::alloc(ctx, Shape::from(1usize))?;
        let r = op(&a, &b);
        r.src()?;
        match r.pending() {
            Some(node) if r.len() == 1 => operator_source(node, a.storage()?, b.storage()?)?.ok_or_else(not_elementwise),
            _ => Err(not_elementwise()),
        }
    }

    /// `+` as an [`Operator`], traced on the first call for the element type: the trace allocates
    /// two arrays and builds, flattens and prints an expression, which takes a few microseconds
    /// of a `cumsum` that a bandwidth-bound kernel of 0.17 ms leaves idle. The operator is
    /// the same text on every device, and the one returned lives as long as the process.
    fn sum_operator(&self) -> Outcome<Arc<Operator>> {
        static SUMS: LazyLock<SumOperators> = LazyLock::new(Mutex::default);
        let ty = T::wgsl_type();
        let known = SUMS.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(known, _)| *known == ty).map(|(_, op)| Arc::clone(op));
        if let Some(op) = known {
            return Ok(op);
        }
        let op = Arc::new(self.trace_operator(&add)?);
        SUMS.lock().unwrap_or_else(PoisonError::into_inner).push((ty, Arc::clone(&op)));
        Ok(op)
    }

    /// Runs the scan of `op` along `axis`; `sum` if `op` is `+` (see [`Array::sum_operator`]).
    fn run_scan(&self, axis: usize, op: &ScanOp<'_, T>, sum: bool) -> Outcome<Array<T>> {
        let ctx = self.context();
        if ElemTy::of::<T>()?.layout() != ElemLayout::plain(4) {
            self.ready()?;
            return Err(LumaError::Unsupported(format!("scans and reductions along an axis are not available for {} arrays", ElemTy::of::<T>()?.display())).into());
        }
        let shape = self.shape();
        if axis >= 4 {
            return Err(LumaError::InvalidShape(format!("axis {axis} of shape {shape}")).into());
        }
        let operator = if sum { self.sum_operator()? } else { Arc::new(self.trace_operator(op)?) };
        let out = Array::<T>::alloc(ctx, shape)?;
        let out_storage = Arc::clone(out.storage()?);
        let out_pin = out_storage.pin_single()?;
        let (n, stride, lines) = self.line_geometry(axis)?;
        let mut run = Lines::new(ctx, &operator, T::wgsl_type());
        run.shared = sum;
        // The sum of a pending operand computes it in the scan's own kernels (a mask or a cast feeding a `cumsum` is never written);
        // any other operator needs the operand in a buffer.
        let ready;
        let input = match self.pending() {
            Some(node) if sum => Input::Pending(node),
            _ => {
                let (pin, bytes) = self.ready()?;
                ready = pin;
                Input::Buffer(Bound { buffer: ready.buffer(), bytes })
            }
        };
        let target = Bound { buffer: out_pin.buffer(), bytes: out.byte_len() };
        run.scan_input(input, n, stride, lines, target)?;
        drop(run);
        crate::jit::check_finite(ctx, &out_storage, ElemTy::of::<T>()?)?;
        Ok(out)
    }

    /// The extent of `axis`, the distance of the cells of a line and the number of lines.
    fn line_geometry(&self, axis: usize) -> Outcome<(u32, u32, u32)> {
        let dims = self.shape().dims();
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Failure::from(LumaError::DimensionTooLarge { shape: dims }));
        let stride: usize = dims[..axis].iter().product();
        Ok((to_u32(dims[axis])?, to_u32(stride)?, to_u32(self.len() / dims[axis])?))
    }

    /// Runs the reductions `ops` along `axis`: one array per op. A pending operand is computed
    /// inside the first pass unless it cannot be (see [`jit::axis_reduce`]).
    pub(crate) fn run_axis_reduce(&self, axis: usize, ops: ReduceList) -> Outcome<Vec<Array<T>>> {
        let ctx = self.context();
        if self.is_wide() {
            return Err(self.too_wide().into());
        }
        let ty = ElemTy::of::<T>()?;
        if ty.layout() != ElemLayout::plain(4) {
            return Err(LumaError::Unsupported(format!("scans and reductions along an axis are not available for {} arrays", ty.display())).into());
        }
        let shape = self.shape();
        if axis >= 4 {
            return Err(LumaError::InvalidShape(format!("axis {axis} of shape {shape}")).into());
        }
        let mut out_dims = shape.dims();
        out_dims[axis] = 1;
        if ctx.can_run_on_host() && self.len() <= crate::host::MAX_HOST_ELEMS && self.error().is_none() {
            let (n, stride, lines) = self.line_geometry(axis)?;
            if let Some(outs) = crate::host::try_axis_reduce(self, [n, stride, lines], out_dims, ops) {
                return Ok(outs);
            }
        }
        let outs = ops.as_slice().iter().map(|_| Array::<T>::alloc(ctx, Shape::from(out_dims))).collect::<Result<Vec<_>>>()?;
        let storages = outs.iter().map(|out| out.storage().map(Arc::clone)).collect::<std::result::Result<Vec<_>, _>>()?;
        let pins = storages.iter().map(|storage| storage.pin_single()).collect::<Result<Vec<_>>>()?;
        let (n, stride, lines) = self.line_geometry(axis)?;
        let ready;
        let input = match self.pending() {
            Some(node) if !self.reduction_reads_buffer() => Input::Pending(node),
            _ => {
                let (pin, bytes) = self.ready()?;
                ready = pin;
                Input::Buffer(Bound { buffer: ready.buffer(), bytes })
            }
        };
        let targets: Vec<Bound<'_>> = pins.iter().zip(&outs).map(|(pin, out)| Bound { buffer: pin.buffer(), bytes: out.byte_len() }).collect();
        let operator = Operator { source: String::new(), scalar_tys: Vec::new(), scalars: Vec::new(), extremum: false };
        let mut run = Lines::new(ctx, &operator, T::wgsl_type());
        run.reduce(input, Cells { n, stride, lines }, ops, false, &targets)?;
        drop(run);
        for storage in &storages {
            crate::jit::check_finite(ctx, storage, ty)?;
        }
        Ok(outs)
    }

    /// Runs the arg reduction `op` over the lines `cells` of this array into an array of `out_dims`.
    /// A pending operand is computed inside the first pass unless it cannot be (see
    /// [`jit::axis_reduce`]).
    fn run_arg_reduce(&self, cells: Cells, out_dims: [usize; 4], op: ReduceOp, name: &str) -> Outcome<Array<u32>> {
        let ctx = self.context();
        let ty = ElemTy::of::<T>()?;
        if ty.layout() != ElemLayout::plain(4) {
            return Err(LumaError::Unsupported(format!("{name} is not available for {} arrays", ty.display())).into());
        }
        if ctx.can_run_on_host()
            && self.len() <= crate::host::MAX_HOST_ELEMS
            && self.error().is_none()
            && let Some(out) = crate::host::try_arg_reduce(self, [cells.n, cells.stride, cells.lines], out_dims, op)
        {
            return Ok(out);
        }
        let out = Array::<u32>::alloc(ctx, Shape::from(out_dims))?;
        let storage = Arc::clone(out.storage()?);
        let pin = storage.pin_single()?;
        let ready;
        let input = match self.pending() {
            Some(node) => Input::Pending(node),
            None => {
                let (pin, bytes) = self.ready()?;
                ready = pin;
                Input::Buffer(Bound { buffer: ready.buffer(), bytes })
            }
        };
        let target = Bound { buffer: pin.buffer(), bytes: out.byte_len() };
        let operator = Operator { source: String::new(), scalar_tys: Vec::new(), scalars: Vec::new(), extremum: false };
        let mut run = Lines::new(ctx, &operator, T::wgsl_type());
        run.reduce(input, cells, ReduceList::new(&[op]), false, &[target])?;
        Ok(out)
    }

    /// The arg reduction `op` along `axis` (`None`: of the whole array in flat order).
    pub(super) fn arg_lines(&self, axis: Option<usize>, op: ReduceOp, name: &'static str, location: &'static Location<'static>) -> Array<u32> {
        let mut dims = self.shape().dims();
        let result = match axis {
            Some(_) if self.is_wide() => Err(self.too_wide().into()),
            Some(axis) if axis >= 4 => Err(LumaError::InvalidShape(format!("axis {axis} of shape {}", self.shape())).into()),
            Some(axis) => {
                dims[axis] = 1;
                self.line_geometry(axis).and_then(|(n, stride, lines)| self.run_arg_reduce(Cells { n, stride, lines }, dims, op, name))
            }
            None => {
                dims = [1; 4];
                u32::try_from(self.len())
                    .map_err(|_| Failure::from(LumaError::DimensionTooLarge { shape: self.shape().dims() }))
                    .and_then(|n| self.run_arg_reduce(Cells { n, stride: 1, lines: 1 }, dims, op, name))
            }
        };
        Array::resolve(self.context(), Shape::from(dims), result, name, location)
    }

    #[track_caller]
    pub(super) fn scan_axis(&self, axis: usize, op: &ScanOp<'_, T>, sum: bool, name: &'static str, location: &'static Location<'static>) -> Array<T> {
        let result = self.run_scan(axis, op, sum);
        Array::resolve(self.context(), self.shape(), result, name, location)
    }

    /// `reduce_axis` for the caller `name` at `location`.
    pub(super) fn reduce_lines<const N: usize>(&self, axis: usize, ops: [Reduction; N], name: &'static str, location: &'static Location<'static>) -> [Array<T>; N] {
        let mut dims = self.shape().dims();
        if axis < 4 {
            dims[axis] = 1;
        }
        let shape = Shape::from(dims);
        // A large operand that reads an evaluated buffer through a transpose is evaluated first under `Numerics::algebraic` (W4-R4R5c).
        if N == 1
            && self.context().numerics_ref().reformulate
            && ops[0].op() == ReduceOp::Sum
            && self.pending().is_some()
            && let Some(this) = (self as &dyn std::any::Any).downcast_ref::<Array<f32>>()
        {
            crate::jit::rules::stage_for_reduce(this, location);
        }
        // Left pending where they can be, so that the reductions of one operand (or of expressions that share work) that a program makes
        // one after another are recorded in one kernel when they are used (see `jit::multireduce`).
        if (1..=MAX_REDUCTIONS).contains(&N)
            && axis < 4
            && !self.is_wide()
            && !self.is_empty()
            && let Ok((n, stride, lines)) = self.line_geometry(axis)
            && let Some(arrays) = self.defer_axis(&ops.map(Reduction::op), crate::reduce::AxisGeom { n, stride, lines }, shape, name, location)
        {
            let mut arrays = arrays.into_iter();
            return std::array::from_fn(|_| arrays.next().expect("one array per reduction"));
        }
        let result = if (1..=MAX_REDUCTIONS).contains(&N) {
            self.run_axis_reduce(axis, ReduceList::new(&ops.map(Reduction::op)))
        } else {
            Err(LumaError::InvalidShape(format!("{N} reductions along an axis: one to {MAX_REDUCTIONS} are computed together")).into())
        };
        let (done, failure) = match result {
            Ok(done) => (done, None),
            Err(failure) => (Vec::new(), Some(failure)),
        };
        let mut done = done.into_iter();
        std::array::from_fn(|_| {
            let result = match (done.next(), &failure) {
                (Some(array), _) => Ok(array),
                (None, Some(Failure::New(error))) => Err(Failure::New(error.clone())),
                (None, Some(Failure::Inherited(error))) => Err(Failure::Inherited(Arc::clone(error))),
                (None, None) => unreachable!("a reduction without an array or a failure"),
            };
            Array::resolve(self.context(), shape, result, name, location)
        })
    }
}
