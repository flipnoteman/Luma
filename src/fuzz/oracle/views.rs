//! Views of `HostArray`: slices, flips, permutations, padding, shifts, stacking and concatenation.

use std::rc::Rc;

use super::{Axis, Class, Dims, Edge, ErrKind, HostArray, Res, Ty, ViewMap};
use super::scalar::{coords, flat, len_of, mirror, wrap};

impl HostArray {
    // -- Views --

    /// The values of `self` read through `map`; `edge` says what coordinates outside read.
    fn gather(&self, map: &ViewMap, edge: Edge) -> Vec<f64> {
        let src = self.data();
        (0..len_of(map.out))
            .map(|o| {
                let raw = map.source(coords(o, map.out));
                let mut at = [0usize; 4];
                for a in 0..4 {
                    let (c, n) = (raw[a], map.src[a] as i64);
                    let inside = (0..n).contains(&c);
                    let c = match edge {
                        Edge::None => {
                            assert!(inside, "view reads outside of its source");
                            c
                        }
                        Edge::Fill(v) => {
                            if !(0..4).all(|b| (0..map.src[b] as i64).contains(&raw[b])) {
                                return v;
                            }
                            c
                        }
                        Edge::Clamp => c.clamp(0, n - 1),
                        Edge::Mirror => mirror(c, n),
                        Edge::Wrap => wrap(c, n),
                    };
                    at[a] = c as usize;
                }
                src[flat(at, map.src)]
            })
            .collect()
    }

    /// The array `self` reads through `map`, holding the values now. Without an edge rule it is a
    /// slice, flip or transpose, which is read-only like luma's.
    fn read_through(&self, map: ViewMap, edge: Edge) -> HostArray {
        let data = self.gather(&map, edge);
        let mut out = HostArray::new(map.out, self.ty, data);
        out.read_only = edge == Edge::None;
        out
    }

    /// The region of `self` through `map` that writes through (`slice_mut`, `flip_mut`,
    /// `transpose_mut`, and the refinements of a region); a read-only `self` has none.
    fn write_through(&self, map: ViewMap) -> Res<HostArray> {
        if self.read_only {
            return Err(ErrKind::InvalidShape);
        }
        let mut out = HostArray::new(map.out, self.ty, self.gather(&map, Edge::None));
        out.view = Some(match &self.view {
            Some((base, inner)) => (Rc::clone(base), inner.then(&map)),
            None => (Rc::clone(&self.cell), map),
        });
        Ok(out)
    }

    fn slice_map(&self, axis: usize, lo: usize, hi: usize) -> Res<ViewMap> {
        if axis >= 4 || lo >= hi || hi > self.dims[axis] {
            return Err(ErrKind::InvalidShape);
        }
        let mut map = ViewMap::identity(self.dims);
        map.out[axis] = hi - lo;
        map.axes[axis].start = lo as i64;
        Ok(map)
    }

    fn flip_map(&self, axis: usize) -> Res<ViewMap> {
        if axis >= 4 {
            return Err(ErrKind::InvalidShape);
        }
        let mut map = ViewMap::identity(self.dims);
        map.axes[axis] = Axis { from: axis, start: self.dims[axis] as i64 - 1, step: -1 };
        Ok(map)
    }

    /// Axis `k` of the result is axis `perm[k]` of the source.
    fn permute_map(&self, perm: [usize; 4]) -> ViewMap {
        let d = self.dims;
        let mut map = ViewMap::identity(d);
        map.out = std::array::from_fn(|k| d[perm[k]]);
        for (k, &p) in perm.iter().enumerate() {
            map.axes[p].from = k;
        }
        map
    }

    pub fn slice(&self, axis: usize, lo: usize, hi: usize) -> Res<HostArray> {
        Ok(self.read_through(self.slice_map(axis, lo, hi)?, Edge::None))
    }

    pub fn flip(&self, axis: usize) -> Res<HostArray> {
        Ok(self.read_through(self.flip_map(axis)?, Edge::None))
    }

    pub fn transpose(&self) -> HostArray {
        self.permute([1, 0, 2, 3])
    }

    pub fn permute(&self, perm: [usize; 4]) -> HostArray {
        self.read_through(self.permute_map(perm), Edge::None)
    }

    /// `slice` that writes through (`slice_mut`, or `slice` of a writable region).
    pub fn slice_mut(&self, axis: usize, lo: usize, hi: usize) -> Res<HostArray> {
        self.write_through(self.slice_map(axis, lo, hi)?)
    }

    /// `flip` that writes through.
    pub fn flip_mut(&self, axis: usize) -> Res<HostArray> {
        self.write_through(self.flip_map(axis)?)
    }

    /// `transpose` that writes through.
    pub fn transpose_mut(&self) -> Res<HostArray> {
        self.permute_mut([1, 0, 2, 3])
    }

    /// `permute` that writes through.
    pub fn permute_mut(&self, perm: [usize; 4]) -> Res<HostArray> {
        self.write_through(self.permute_map(perm))
    }

    /// `widths[k]` cells before and after along axis `k`.
    pub fn pad(&self, widths: &[(usize, usize)], mode: crate::PadMode) -> HostArray {
        let mut map = ViewMap::identity(self.dims);
        for (k, &(before, after)) in widths.iter().enumerate() {
            map.out[k] += before + after;
            map.axes[k].start = -(before as i64);
        }
        let edge = match mode {
            crate::PadMode::Edge => Edge::Clamp,
            crate::PadMode::Mirror => Edge::Mirror,
            crate::PadMode::Wrap => Edge::Wrap,
            crate::PadMode::Zero => Edge::Fill(0.0),
        };
        self.read_through(map, edge)
    }

    /// Element `i` moves to `i + offsets` on every axis; cells nothing moves into follow `edge`.
    pub fn shift(&self, offsets: &[isize], edge: Edge) -> HostArray {
        let mut map = ViewMap::identity(self.dims);
        for (a, &off) in offsets.iter().enumerate() {
            map.axes[a].start = -(off as i64);
        }
        self.read_through(map, edge)
    }

    /// Gathers `self[min(idx[i], len - 1)]` with the shape of `idx`.
    pub fn take(&self, idx: &HostArray) -> HostArray {
        let data = self.data();
        let out = idx.data().into_iter().map(|i| data[(i as usize).min(data.len() - 1)]).collect();
        HostArray::new(idx.dims, self.ty, out)
    }

    /// The parts joined along a new axis inserted at `axis` (`dims[3]` of every part is 1).
    pub fn stack(axis: usize, parts: &[&HostArray]) -> Res<HostArray> {
        let first = parts[0];
        if axis >= 4 || first.dims[3] != 1 {
            return Err(ErrKind::InvalidShape);
        }
        if parts[1..].iter().any(|part| part.dims != first.dims) {
            return Err(ErrKind::ShapeMismatch);
        }
        let mut dims = first.dims;
        dims.copy_within(axis..3, axis + 1);
        dims[axis] = parts.len();
        let mut data = vec![0.0; len_of(dims)];
        for (k, part) in parts.iter().enumerate() {
            for (i, v) in part.data().into_iter().enumerate() {
                let mut c = [0; 4];
                let from = coords(i, part.dims);
                c[..axis].copy_from_slice(&from[..axis]);
                c[axis] = k;
                c[axis + 1..].copy_from_slice(&from[axis..3]);
                data[flat(c, dims)] = v;
            }
        }
        Ok(HostArray::new(dims, first.ty, data))
    }

    /// The same data (shared, like `cache`) with other dimensions of as many elements, and no
    /// region of another array; the reshape of a read-only view is read-only.
    pub fn reshaped(&self, dims: Dims) -> HostArray {
        assert_eq!(len_of(dims), self.len());
        HostArray { dims, view: None, ..self.clone() }
    }

    /// `1` where the element is of class `class`, else `0`, as a mask.
    pub fn classify(&self, class: Class) -> HostArray {
        let data = self.data().into_iter().map(|v| f64::from(u32::from(match class {
            Class::Finite => v.is_finite(),
            Class::Nan => v.is_nan(),
            Class::Inf => v.is_infinite(),
        }))).collect();
        HostArray::new(self.dims, Ty::Bool, data)
    }

    pub fn concat(axis: usize, parts: &[&HostArray]) -> Res<HostArray> {
        let first = parts[0];
        if axis >= 4 {
            return Err(ErrKind::InvalidShape);
        }
        let mut dims = first.dims;
        for part in &parts[1..] {
            if (0..4).any(|a| a != axis && part.dims[a] != dims[a]) {
                return Err(ErrKind::ShapeMismatch);
            }
            dims[axis] += part.dims[axis];
        }
        let mut data = vec![0.0; len_of(dims)];
        let mut offset = 0;
        for part in parts {
            let values = part.data();
            for (i, v) in values.into_iter().enumerate() {
                let mut c = coords(i, part.dims);
                c[axis] += offset;
                data[flat(c, dims)] = v;
            }
            offset += part.dims[axis];
        }
        Ok(HostArray::new(dims, first.ty, data))
    }
}
