//! The public sorting methods of `Array`: `sort`, `argsort`, `sort_by_key` and `sort_axis`.

use crate::array::{Array, Failure, Storage};
use crate::context::RawArg;
use crate::error::LumaError;
use crate::gpu_type::{ElemLayout, ScalarType};
use crate::jit::structured::boundary::{dim, SortAttrs, SortPayload, SortStage};
use crate::jit::structured::strategy::{
    Boundary,
    BoundaryAttrs,
    FamilyTag,
    first_candidate,
    note,
    StrategyId,
};
use crate::ops::Outcome;
use crate::segsort::{LineJob, LineSort};
use crate::shape::Shape;
use std::panic::Location;
use std::sync::Arc;
use super::{KeyTransform, SortKey};
use super::radix::{host_candidate, Keys, Payload, radix_sort, Sorted, Spec};

impl<T: SortKey> Array<T> {
    /// The elements in ascending order, with the shape of this array (flat order; for one
    /// dimension per axis see [`Array::sort_axis`]). The sort is stable and runs as a radix sort
    /// over the bits of the key, a few kernels per 8 bits. A pending expression is not evaluated
    /// first: the kernels of the first pass compute the keys themselves (unless it reads
    /// circular shifts of other expressions). The result is recorded, not waited for.
    ///
    /// Floats order as their bits do after the usual total-order transform: `-inf < .. < -0.0 <
    /// +0.0 < .. < +inf < NaN`, so NaNs come last, and the sign of a NaN is not kept. Arrays
    /// split over several buffers fail with [`LumaError::Chunked`].
    #[track_caller]
    pub fn sort(&self) -> Array<T> {
        self.sorted(false, Location::caller())
    }

    /// The elements in descending order, the exact reverse of [`Array::sort`] by key: equal keys
    /// keep their input order (so `+0.0` comes before `-0.0`), NaNs come first.
    #[track_caller]
    pub fn sort_descending(&self) -> Array<T> {
        self.sorted(true, Location::caller())
    }

    /// The flat indices of the elements in ascending order, with the shape of this array: a
    /// stable sort, so equal elements keep their input order. Order of floats as for
    /// [`Array::sort`].
    #[track_caller]
    pub fn argsort(&self) -> Array<u32> {
        self.argsorted(false, "argsort", Location::caller())
    }

    /// The flat indices of the elements in descending order; ties in input order, as in
    /// [`Array::sort_descending`].
    #[track_caller]
    pub fn argsort_descending(&self) -> Array<u32> {
        self.argsorted(true, "argsort_descending", Location::caller())
    }

    /// Sorts every line along `axis` independently (axis 0 varies fastest), keeping the shape.
    /// Order of floats as for [`Array::sort`].
    ///
    /// Sorts everything by value carrying each element's index, then sorts that stably by the line
    /// of the index (see `sort_lines`), and for an axis that is not the fastest moves the lines
    /// back to their place by a tiled transpose. NaNs come out as the positive quiet NaN.
    #[track_caller]
    pub fn sort_axis(&self, axis: usize) -> Array<T> {
        let location = Location::caller();
        let result = self.run_sort_axis(axis);
        Array::resolve(self.context(), self.shape(), result, "sort_axis", location)
    }

    fn sorted(&self, descending: bool, location: &'static Location<'static>) -> Array<T> {
        let name = if descending { "sort_descending" } else { "sort" };
        Array::resolve(self.context(), self.shape(), self.run_sort(descending), name, location)
    }

    fn argsorted(&self, descending: bool, name: &'static str, location: &'static Location<'static>) -> Array<u32> {
        let result = self.run_argsort(descending).map(|storage| Array::from_storage(self.context(), self.shape(), storage));
        Array::resolve(self.context(), self.shape(), result, name, location)
    }

    fn run_sort(&self, descending: bool) -> Outcome<Array<T>> {
        let ctx = self.context();
        if self.len() <= 1 {
            self.storage()?;
            return Ok(self.clone());
        }
        if let Some((boundary, params)) = host_candidate(ctx, "sort", Location::caller(), self.len(), self.error().is_some())
            && let Some(sorted) = crate::host::try_sort(self, descending)
        {
            note(ctx, &boundary, StrategyId::SORT_HOST, &params, &[]);
            return Ok(sorted);
        }
        let spec = Spec { transform: T::TRANSFORM, descending, key_bits: 32, want_keys: true };
        let sorted = self.radix(Payload::None, spec)?;
        Ok(Array::from_storage(ctx, self.shape(), sorted.keys.expect("keys were asked for")))
    }

    /// Sorts the elements as `u32` words by `spec`, carrying `payload`: a lazy array is not
    /// evaluated first, its first pass computes the keys (see [`Keys::Pending`]).
    fn radix(&self, payload: Payload<'_>, spec: Spec) -> Outcome<Sorted> {
        let ctx = self.context();
        let sorted = match self.pending() {
            Some(node) => radix_sort(ctx, Keys::Pending(node), payload, spec)?,
            None => radix_sort(ctx, Keys::Ready(self.storage()?), payload, spec)?,
        };
        Ok(sorted)
    }

    /// The storage of the flat indices of the sorted elements.
    fn run_argsort(&self, descending: bool) -> Outcome<Arc<Storage>> {
        let ctx = self.context();
        if self.len() <= 1 {
            self.storage()?;
            return Ok(Array::<u32>::zeros_on(ctx, self.len())?.storage()?.clone());
        }
        if let Some((boundary, params)) = host_candidate(ctx, "argsort", Location::caller(), self.len(), self.error().is_some())
            && let Some(storage) = crate::host::try_argsort(self, descending)
        {
            note(ctx, &boundary, StrategyId::SORT_HOST, &params, &[]);
            return Ok(storage);
        }
        let spec = Spec { transform: T::TRANSFORM, descending, key_bits: 32, want_keys: false };
        let sorted = self.radix(Payload::Index, spec)?;
        Ok(sorted.payload.expect("the payload was asked for"))
    }

    /// The sorted elements and the flat indices that order them (one stable sort).
    pub(crate) fn sort_with_indices(&self) -> crate::error::Result<(Array<T>, Array<u32>)> {
        self.run_sort_with_indices().map_err(Failure::into_error)
    }

    fn run_sort_with_indices(&self) -> Outcome<(Array<T>, Array<u32>)> {
        let ctx = self.context();
        if self.len() <= 1 {
            self.storage()?;
            return Ok((self.clone(), Array::<u32>::zeros_on(ctx, self.shape())?));
        }
        if let Some((boundary, params)) = host_candidate(ctx, "sort_with_indices", Location::caller(), self.len(), self.error().is_some())
            && let Some(pair) = crate::host::try_sort_with_indices(self)
        {
            note(ctx, &boundary, StrategyId::SORT_HOST, &params, &[]);
            return Ok(pair);
        }
        let spec = Spec { transform: T::TRANSFORM, descending: false, key_bits: 32, want_keys: true };
        let sorted = self.radix(Payload::Index, spec)?;
        let keys = Array::from_storage(ctx, self.shape(), sorted.keys.expect("keys were asked for"));
        let perm = Array::from_storage(ctx, self.shape(), sorted.payload.expect("the payload was asked for"));
        Ok((keys, perm))
    }

    /// Every line along `axis` sorted, the lines one after the other: a flat array of `len`
    /// elements in which line `l` (`l = s + o * stride`, `s` below and `o` above the axis) is
    /// elements `l * n ..` `(l + 1) * n`, ascending. `axis` must be below 4 and the extent
    /// along it above 1.
    ///
    /// One stable sort of everything by value, carrying the flat input index, then a stable sort of
    /// that by the line of the index (a few bits, so one to three passes), carrying the values:
    /// the second sort groups the lines and keeps each in order, and nothing is gathered or
    /// scattered with a stride.
    pub(crate) fn sort_lines(&self, axis: usize) -> Outcome<Array<T>> {
        let ctx = self.context();
        let dims = self.shape().dims();
        let (len, n) = (self.len(), dims[axis]);
        let lines = len / n;
        let flat = self.reshape(len);
        if lines == 1 {
            return flat.run_sort(false);
        }
        let stride: usize = dims[..axis].iter().product();
        let (keys, perm) = flat.run_sort_with_indices()?;
        let (stride, n, lines32) = (stride as u32, n as u32, lines as u32);
        // The line of every element in the order of the sort by value.
        let line = (&perm % stride) + (&perm / (stride * n)) * stride;
        let bits = u32::BITS - (lines32 - 1).leading_zeros();
        let spec = Spec { transform: KeyTransform::Identity, descending: false, key_bits: bits, want_keys: false };
        let by_line = line.radix(Payload::Buffer(keys.storage()?), spec)?;
        Ok(Array::from_storage(ctx, Shape::from(len), by_line.payload.expect("the payload was asked for")))
    }

    /// Every line of `n` (at most [`crate::segsort::max_line`]) elements `stride` apart sorted in
    /// place of its own, by one kernel (see [`crate::segsort`]).
    fn sort_short_lines(&self, stride: usize, n: usize) -> Outcome<Array<T>> {
        let ctx = self.context();
        let len = self.len();
        let too_large = || LumaError::DimensionTooLarge { shape: self.shape().dims() };
        let job = LineJob { n: n as u32, stride: u32::try_from(stride).map_err(|_| too_large())?, lines: u32::try_from(len / n).map_err(|_| too_large())? };
        u32::try_from(len).map_err(|_| too_large())?;
        let bytes = len as u64 * 4;
        let input = self.storage()?.pin_single()?;
        let out = Arc::new(Storage::new(ctx, len, ElemLayout::plain(4)));
        let out_pin = out.pin_single()?;
        LineSort::new(T::TRANSFORM, job.n, job.stride).launch(ctx, job, RawArg::write(out_pin.buffer(), bytes), RawArg::read(input.buffer(), bytes))?;
        drop((input, out_pin));
        Ok(Array::from_storage(ctx, self.shape(), out))
    }

    /// Sorts the elements of this array (the keys) in ascending order and moves the elements of
    /// `values`, which has the same shape, along with them: `(keys, values)` sorted, flat order
    /// (for one dimension per axis see [`Array::sort_by_key_axis`]). Stable: equal keys keep
    /// their input order, so their values do too. Order of floats as for [`Array::sort`]
    /// (`-inf < .. < -0.0 < +0.0 < .. < +inf < NaN`; the sign and payload of a NaN key are not
    /// kept).
    ///
    /// `values` may have any element type. A `u32`, `i32` or `f32` array travels through the
    /// radix passes with its keys (one pass moves both); other types are gathered by the
    /// permutation of an [`Array::argsort`]. A pending `self` is not evaluated first, as for
    /// [`Array::sort`]; `values` is evaluated. Errors (different shapes or contexts, an array
    /// split over several buffers) poison both results.
    #[track_caller]
    pub fn sort_by_key<V: ScalarType>(&self, values: &Array<V>) -> (Array<T>, Array<V>) {
        self.sorted_by_key(values, false, "sort_by_key", Location::caller())
    }

    /// [`Array::sort_by_key`] with the keys in descending order, the exact reverse by key: equal
    /// keys keep their input order, NaNs come first.
    #[track_caller]
    pub fn sort_by_key_descending<V: ScalarType>(&self, values: &Array<V>) -> (Array<T>, Array<V>) {
        self.sorted_by_key(values, true, "sort_by_key_descending", Location::caller())
    }

    /// [`Array::sort_by_key`] for every line along `axis` independently (axis 0 varies fastest):
    /// the keys of each line in ascending order and the values of `values` (the same shape)
    /// carried along, keeping the shape.
    #[track_caller]
    pub fn sort_by_key_axis<V: ScalarType>(&self, axis: usize, values: &Array<V>) -> (Array<T>, Array<V>) {
        let location = Location::caller();
        let result = self.run_sort_by_key_axis(axis, values, false);
        self.resolve_pair(values, result, "sort_by_key_axis", location)
    }

    /// [`Array::sort_by_key_axis`] with every line in descending key order (as
    /// [`Array::sort_by_key_descending`]).
    #[track_caller]
    pub fn sort_by_key_axis_descending<V: ScalarType>(&self, axis: usize, values: &Array<V>) -> (Array<T>, Array<V>) {
        let location = Location::caller();
        let result = self.run_sort_by_key_axis(axis, values, true);
        self.resolve_pair(values, result, "sort_by_key_axis_descending", location)
    }

    fn sorted_by_key<V: ScalarType>(&self, values: &Array<V>, descending: bool, name: &'static str, location: &'static Location<'static>) -> (Array<T>, Array<V>) {
        let result = self.run_sort_by_key(values, descending);
        self.resolve_pair(values, result, name, location)
    }

    /// The two arrays of a pair result, or both poisoned.
    fn resolve_pair<V: ScalarType>(&self, values: &Array<V>, result: Outcome<(Array<T>, Array<V>)>, op: &'static str, location: &'static Location<'static>) -> (Array<T>, Array<V>) {
        match result {
            Ok(pair) => pair,
            Err(failure) => {
                let error = match failure {
                    Failure::Inherited(error) => error,
                    Failure::New(error) => Arc::new(LumaError::Op { op, location, source: Arc::new(error) }),
                };
                let ctx = self.context();
                (Array::poisoned(ctx, self.shape(), Arc::clone(&error)), Array::poisoned(ctx, values.shape(), error))
            }
        }
    }

    fn check_pair<V: ScalarType>(&self, values: &Array<V>) -> Outcome<()> {
        if !self.context().same_as(values.context()) {
            return Err(LumaError::ContextMismatch.into());
        }
        if self.shape() != values.shape() {
            return Err(LumaError::ShapeMismatch { lhs: self.shape().dims(), rhs: values.shape().dims() }.into());
        }
        Ok(())
    }

    fn run_sort_by_key<V: ScalarType>(&self, values: &Array<V>, descending: bool) -> Outcome<(Array<T>, Array<V>)> {
        self.run_sort_by_key_bits(values, descending, 32)
    }

    /// [`Array::sort_by_key`] of keys that differ only in their low `key_bits` bits (as transformed
    /// for the sort: for `u32` the key itself): one radix pass fewer per 8 bits that are known to
    /// be zero in every key. The sparse conversions know their indices are below the dimension.
    pub(crate) fn sort_by_key_bits<V: ScalarType>(&self, values: &Array<V>, key_bits: u32) -> (Array<T>, Array<V>) {
        let result = self.run_sort_by_key_bits(values, false, key_bits);
        self.resolve_pair(values, result, "sort_by_key", Location::caller())
    }

    fn run_sort_by_key_bits<V: ScalarType>(&self, values: &Array<V>, descending: bool, key_bits: u32) -> Outcome<(Array<T>, Array<V>)> {
        let ctx = self.context();
        self.check_pair(values)?;
        if self.len() <= 1 {
            self.storage()?;
            values.storage()?;
            return Ok((self.clone(), values.clone()));
        }
        let boundary = Boundary::new(
            FamilyTag::Sort,
            "sort_by_key",
            Location::caller(),
            [dim(self.len()), 1, 1, 0],
            BoundaryAttrs::Sort(SortAttrs { stage: SortStage::ByKey, payload: SortPayload::Buffer, errored: false, value4: V::LAYOUT == ElemLayout::plain(4), key_bits: key_bits.clamp(1, 32) as u8, len: self.len() as u64 }),
        );
        let (chosen, params) = first_candidate(ctx, &boundary).expect("the permutation sort always fits");
        note(ctx, &boundary, chosen, &params, &[]);
        if chosen == StrategyId::SORT_BY_KEY_PAYLOAD {
            let spec = Spec { transform: T::TRANSFORM, descending, key_bits, want_keys: true };
            let sorted = self.radix(Payload::Buffer(values.storage()?), spec)?;
            let keys = Array::from_storage(ctx, self.shape(), sorted.keys.expect("keys were asked for"));
            let moved = Array::from_storage(ctx, self.shape(), sorted.payload.expect("the payload was asked for"));
            return Ok((keys, moved));
        }
        let (keys, perm) = if descending {
            let perm = Array::<u32>::from_storage(ctx, self.shape(), self.run_argsort(true)?);
            (self.take(&perm), perm)
        } else {
            self.run_sort_with_indices()?
        };
        Ok((keys, values.take(&perm)))
    }

    fn run_sort_by_key_axis<V: ScalarType>(&self, axis: usize, values: &Array<V>, descending: bool) -> Outcome<(Array<T>, Array<V>)> {
        let ctx = self.context();
        let shape = self.shape();
        let dims = shape.dims();
        if axis >= 4 {
            return Err(LumaError::InvalidShape(format!("axis {axis} of shape {shape}")).into());
        }
        self.check_pair(values)?;
        let n = dims[axis];
        if n == 1 {
            self.storage()?;
            values.storage()?;
            return Ok((self.clone(), values.clone()));
        }
        let len = self.len();
        let flat = self.reshape(len);
        let flat_values = values.reshape(len);
        let boundary = Boundary::new(
            FamilyTag::Sort,
            "sort_by_key_axis",
            Location::caller(),
            [dim(n), dim(len / n), dim(len / n), 0],
            BoundaryAttrs::Sort(SortAttrs { stage: SortStage::ByKeyAxis, payload: SortPayload::None, errored: false, value4: false, key_bits: 32, len: len as u64 }),
        );
        // One line is the flat by-key sort, which selects for itself.
        let Some((chosen, params)) = first_candidate(ctx, &boundary) else {
            let (keys, moved) = flat.run_sort_by_key(&flat_values, descending)?;
            return Ok((keys.reshape(shape), moved.reshape(shape)));
        };
        note(ctx, &boundary, chosen, &params, &[]);
        // Sort everything by key carrying the flat index, then sort that stably by the line of
        // the index carrying the index again (see `sort_lines`): the result is, line by line, the
        // input positions in key order; keys and values are gathered from them.
        let stride: usize = dims[..axis].iter().product();
        let lines = len / n;
        let perm = Array::<u32>::from_storage(ctx, Shape::from(len), flat.run_argsort(descending)?);
        let (stride32, n32, lines32) = (stride as u32, n as u32, lines as u32);
        let line = (&perm % stride32) + (&perm / (stride32 * n32)) * stride32;
        let bits = u32::BITS - (lines32 - 1).leading_zeros();
        let spec = Spec { transform: KeyTransform::Identity, descending: false, key_bits: bits, want_keys: false };
        let by_line = line.radix(Payload::Buffer(perm.storage()?), spec)?;
        let order = Array::<u32>::from_storage(ctx, Shape::from(len), by_line.payload.expect("the payload was asked for"));
        let (keys, moved) = (flat.take(&order), flat_values.take(&order));
        if stride == 1 {
            return Ok((keys.reshape(shape), moved.reshape(shape)));
        }
        let outer = len / (n * stride);
        let untranspose = |a: Array<T>| a.reshape([n, stride, outer]).swap_axes(0, 1).reshape(shape);
        let keys = untranspose(keys);
        keys.request().map_err(Failure::New)?;
        let moved = moved.reshape([n, stride, outer]).swap_axes(0, 1).reshape(shape);
        moved.request().map_err(Failure::New)?;
        Ok((keys, moved))
    }

    fn run_sort_axis(&self, axis: usize) -> Outcome<Array<T>> {
        let shape = self.shape();
        let dims = shape.dims();
        if axis >= 4 {
            return Err(LumaError::InvalidShape(format!("axis {axis} of shape {shape}")).into());
        }
        self.storage()?;
        let n = dims[axis];
        if n == 1 {
            return Ok(self.clone());
        }
        let stride: usize = dims[..axis].iter().product();
        let boundary = Boundary::new(
            FamilyTag::Sort,
            "sort_axis",
            Location::caller(),
            [dim(n), dim(stride), dim(self.len() / n), 0],
            BoundaryAttrs::Sort(SortAttrs { stage: SortStage::Axis, payload: SortPayload::None, errored: false, value4: false, key_bits: 32, len: self.len() as u64 }),
        );
        let (chosen, params) = first_candidate(self.context(), &boundary).expect("a sort along an axis always fits");
        note(self.context(), &boundary, chosen, &params, &[]);
        if chosen == StrategyId::SORT_LINES {
            return self.sort_short_lines(stride, n);
        }
        let sorted = self.sort_lines(axis)?;
        if stride == 1 {
            return Ok(sorted.reshape(shape));
        }
        // Line `s + o * stride` is `[n]` at `o * stride * n + s * n`: per `o` a matrix of
        // `stride` rows of `n` that goes to `n` rows of `stride`, a tiled transpose.
        let outer = self.len() / (n * stride);
        let sorted = sorted.reshape([n, stride, outer]).swap_axes(0, 1).reshape(shape);
        sorted.request().map_err(Failure::New)?;
        Ok(sorted)
    }
}
