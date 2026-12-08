//! Reductions, scans and writes of `HostArray`.

use super::{BinOp, ErrKind, HostArray, RedOp, Res, Rhs, ScanOp, Ty};
use super::scalar::{apply_bin, coords, flat, len_of, spread, store, strides};

impl HostArray {
    // -- Reductions --

    fn fold(&self, op: RedOp, values: &[f64]) -> f64 {
        // Sums of `f32` are accumulated in `f64` and rounded once: the tolerances cover the order.
        if op == RedOp::Sum && self.ty == Ty::F32 {
            return store(self.ty, values.iter().sum::<f64>());
        }
        let bin = match op {
            RedOp::Sum => BinOp::Add,
            RedOp::Min => BinOp::Minimum,
            RedOp::Max => BinOp::Maximum,
        };
        values[1..].iter().fold(values[0], |acc, &v| apply_bin(self.ty, bin, acc, v))
    }

    pub fn reduce(&self, op: RedOp) -> HostArray {
        HostArray::new([1, 1, 1, 1], self.ty, vec![self.fold(op, &self.data())])
    }

    /// The number of non-zero elements of a mask, as a one-element `u32` array.
    pub fn count(&self) -> HostArray {
        HostArray::new([1, 1, 1, 1], Ty::U32, vec![self.data().iter().sum()])
    }

    pub fn sum_where(&self, mask: &HostArray) -> Res<HostArray> {
        let selected = mask.select(Rhs::Array(self), Rhs::Val(0.0), self.ty)?;
        Ok(selected.reduce(RedOp::Sum))
    }

    /// The elements of each line along `axis`, in order, with the position of their first.
    fn lines(&self, axis: usize) -> Vec<(usize, Vec<usize>)> {
        let mut out = Vec::new();
        let s = strides(self.dims);
        for i in 0..self.len() {
            if coords(i, self.dims)[axis] == 0 {
                out.push((i, (0..self.dims[axis]).map(|k| i + k * s[axis]).collect()));
            }
        }
        out
    }

    pub fn scan(&self, axis: usize, op: ScanOp) -> HostArray {
        let data = self.data();
        let mut out = vec![0.0; data.len()];
        let bin = match op {
            ScanOp::CumSum => BinOp::Add,
            ScanOp::ScanMax => BinOp::Maximum,
            ScanOp::ScanMin => BinOp::Minimum,
        };
        for (_, line) in self.lines(axis) {
            let mut acc = data[line[0]];
            out[line[0]] = acc;
            for &i in &line[1..] {
                acc = apply_bin(self.ty, bin, acc, data[i]);
                out[i] = acc;
            }
        }
        HostArray::new(self.dims, self.ty, out)
    }

    pub fn reduce_axis(&self, axis: usize, op: RedOp) -> HostArray {
        let data = self.data();
        let mut dims = self.dims;
        dims[axis] = 1;
        let mut out = vec![0.0; len_of(dims)];
        for (first, line) in self.lines(axis) {
            let values: Vec<f64> = line.iter().map(|&i| data[i]).collect();
            out[flat(coords(first, self.dims), dims)] = self.fold(op, &values);
        }
        HostArray::new(dims, self.ty, out)
    }
}

impl HostArray {
    // -- Writes --

    fn values_of(&self, rhs: Rhs<'_>) -> Res<Vec<f64>> {
        match rhs {
            Rhs::Val(v) => Ok(vec![store(self.ty, v); self.len()]),
            Rhs::Array(o) if o.dims == self.dims => Ok(o.data()),
            Rhs::Array(_) => Err(ErrKind::ShapeMismatch),
        }
    }

    /// Writes `rhs` into the array this region is of (this one itself if it is no region), and
    /// makes this one show `rhs`; a read-only view fails.
    pub fn assign(&self, rhs: Rhs<'_>) -> Res<()> {
        if self.read_only {
            return Err(ErrKind::InvalidShape);
        }
        let values = self.values_of(rhs)?;
        if let Some((base, map)) = &self.view {
            let mut base = base.borrow_mut();
            for (o, &v) in values.iter().enumerate() {
                let at: [usize; 4] = map.source(coords(o, self.dims)).map(|c| c as usize);
                base.data[flat(at, map.src)] = v;
            }
        }
        self.cell.borrow_mut().data = values;
        Ok(())
    }

    /// `self[idx[i]] = values[i]` for the `idx[i] < len`; `values` has the shape of `idx`.
    pub fn put(&self, idx: &HostArray, values: Rhs<'_>) -> Res<()> {
        if self.read_only || self.view.is_some() {
            return Err(ErrKind::InvalidShape);
        }
        let values = match values {
            Rhs::Val(v) => vec![store(self.ty, v); idx.len()],
            Rhs::Array(o) if o.dims == idx.dims => o.data(),
            Rhs::Array(_) => return Err(ErrKind::ShapeMismatch),
        };
        let mut cell = self.cell.borrow_mut();
        for (i, v) in idx.data().into_iter().zip(values) {
            if (i as usize) < cell.data.len() {
                cell.data[i as usize] = v;
            }
        }
        Ok(())
    }

    /// Replaces the elements (for every handle on the data); a read-only view fails.
    pub fn write(&self, values: &[f64]) -> Res<()> {
        if self.read_only {
            return Err(ErrKind::InvalidShape);
        }
        if values.len() != self.len() {
            return Err(ErrKind::LengthMismatch);
        }
        self.cell.borrow_mut().data = values.iter().map(|&v| store(self.ty, v)).collect();
        Ok(())
    }

    /// `self = self op rhs` on the shared data; the right-hand side is repeated along its extents
    /// of 1 up to the shape of `self`, which does not grow. A read-only view fails.
    pub fn compound(&self, op: BinOp, rhs: Rhs<'_>) -> Res<()> {
        if self.read_only {
            return Err(ErrKind::InvalidShape);
        }
        let b = match rhs {
            Rhs::Val(v) => vec![v; self.len()],
            Rhs::Array(o) => spread(&o.data(), o.dims, self.dims).ok_or(ErrKind::ShapeMismatch)?,
        };
        let data = self.data().into_iter().zip(b).map(|(a, b)| apply_bin(self.ty, op, a, store(self.ty, b))).collect();
        self.cell.borrow_mut().data = data;
        Ok(())
    }
}
