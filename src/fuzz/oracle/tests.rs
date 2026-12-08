//! Tests of the oracle.

use super::*;
use crate::PadMode;

fn line(values: &[f64]) -> HostArray {
    HostArray::new([values.len(), 1, 1, 1], Ty::F32, values.to_vec())
}

fn grid(w: usize, h: usize) -> HostArray {
    HostArray::new([w, h, 1, 1], Ty::F32, (0..w * h).map(|i| i as f64).collect())
}

#[test]
fn pad_modes_follow_the_documented_boundary_rules() {
    let a = line(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(a.pad(&[(2, 2)], PadMode::Edge).data(), [1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0]);
    // `-1` reads 0, `-2` reads 1, `n` reads `n - 1`, `n + 1` reads `n - 2`.
    assert_eq!(a.pad(&[(2, 2)], PadMode::Mirror).data(), [2.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 3.0]);
    assert_eq!(a.pad(&[(2, 1)], PadMode::Wrap).data(), [3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0]);
    assert_eq!(a.pad(&[(1, 2)], PadMode::Zero).data(), [0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    // The second axis of a grid.
    let g = grid(2, 2);
    assert_eq!(g.pad(&[(0, 0), (1, 0)], PadMode::Edge).data(), [0.0, 1.0, 0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn shifts() {
    let a = line(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(a.shift(&[1], Edge::Wrap).data(), [4.0, 1.0, 2.0, 3.0]);
    assert_eq!(a.shift(&[-1], Edge::Wrap).data(), [2.0, 3.0, 4.0, 1.0]);
    assert_eq!(a.shift(&[1], Edge::Fill(9.0)).data(), [9.0, 1.0, 2.0, 3.0]);
    assert_eq!(a.shift(&[-1], Edge::Clamp).data(), [2.0, 3.0, 4.0, 4.0]);
    assert_eq!(a.shift(&[2], Edge::Mirror).data(), [2.0, 1.0, 1.0, 2.0]);
    // A 2-D shift moves along both axes.
    let g = grid(3, 2);
    assert_eq!(g.shift(&[1, 1], Edge::Wrap).data(), [5.0, 3.0, 4.0, 2.0, 0.0, 1.0]);
}

#[test]
fn views_compose_and_transpose_swaps_the_first_axes() {
    let g = grid(3, 2);
    assert_eq!(g.transpose().dims, [2, 3, 1, 1]);
    assert_eq!(g.transpose().data(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert_eq!(g.flip(0).unwrap().data(), [2.0, 1.0, 0.0, 5.0, 4.0, 3.0]);
    let s = g.slice(0, 1, 3).unwrap().flip(0).unwrap();
    assert_eq!(s.data(), [2.0, 1.0, 5.0, 4.0]);
    assert!(g.slice(0, 2, 4).is_err());
}

#[test]
fn assign_through_a_slice_of_a_clone_reaches_every_handle_but_not_older_arrays() {
    let a = line(&[1.0, 2.0, 3.0, 4.0]);
    let b = a.clone();
    let old = a.binary(BinOp::Mul, Rhs::Val(1.0), false).unwrap();
    let earlier = a.slice(0, 0, 2).unwrap();
    let v = b.slice_mut(0, 1, 3).unwrap().flip_mut(0).unwrap();
    v.assign(Rhs::Array(&line(&[10.0, 20.0]))).unwrap();
    assert_eq!(a.data(), [1.0, 20.0, 10.0, 4.0]);
    assert_eq!(b.data(), [1.0, 20.0, 10.0, 4.0]);
    assert_eq!(v.data(), [10.0, 20.0]);
    assert_eq!(old.data(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(earlier.data(), [1.0, 2.0]);
    // A second write through the same view lands on the same cells.
    v.assign(Rhs::Val(7.0)).unwrap();
    assert_eq!(a.data(), [1.0, 7.0, 7.0, 4.0]);
    // Not through an expression.
    let t = a.binary(BinOp::Add, Rhs::Val(1.0), false).unwrap();
    t.assign(Rhs::Val(0.0)).unwrap();
    assert_eq!(a.data(), [1.0, 7.0, 7.0, 4.0]);
    assert_eq!(t.data(), [0.0; 4]);
}

#[test]
fn put_skips_indices_past_the_end() {
    let x = line(&[0.0; 5]);
    let idx = HostArray::new([3, 1, 1, 1], Ty::U32, vec![4.0, 1.0, 9.0]);
    x.put(&idx, Rhs::Array(&line(&[1.0, 2.0, 3.0]))).unwrap();
    assert_eq!(x.data(), [0.0, 2.0, 0.0, 0.0, 1.0]);
    assert_eq!(x.slice(0, 0, 2).unwrap().put(&idx, Rhs::Val(1.0)), Err(ErrKind::InvalidShape));
}

#[test]
fn read_only_views_reject_every_write_and_every_region_of_them() {
    let a = line(&[1.0, 2.0, 3.0, 4.0]);
    let v = a.slice(0, 0, 2).unwrap();
    let idx = HostArray::new([1, 1, 1, 1], Ty::U32, vec![0.0]);
    assert_eq!(v.assign(Rhs::Val(0.0)), Err(ErrKind::InvalidShape));
    assert_eq!(v.put(&idx, Rhs::Val(0.0)), Err(ErrKind::InvalidShape));
    assert_eq!(v.write(&[5.0, 6.0]), Err(ErrKind::InvalidShape));
    assert_eq!(v.compound(BinOp::Add, Rhs::Val(1.0)), Err(ErrKind::InvalidShape));
    assert_eq!(v.slice_mut(0, 0, 1).err(), Some(ErrKind::InvalidShape));
    assert_eq!(v.flip_mut(0).err(), Some(ErrKind::InvalidShape));
    assert_eq!(v.transpose_mut().err(), Some(ErrKind::InvalidShape));
    // A clone and a reshape of one are read-only too; a cache and a copy are writable.
    assert_eq!(v.clone().write(&[5.0, 6.0]), Err(ErrKind::InvalidShape));
    assert_eq!(v.reshaped([1, 2, 1, 1]).assign(Rhs::Val(0.0)), Err(ErrKind::InvalidShape));
    v.cached().write(&[5.0, 6.0]).unwrap();
    assert_eq!(v.data(), [5.0, 6.0]);
    v.copied().write(&[7.0, 8.0]).unwrap();
    assert_eq!(v.data(), [5.0, 6.0]);
    assert_eq!(a.data(), [1.0, 2.0, 3.0, 4.0]);
    // The array itself has writable regions, which compose.
    a.slice_mut(0, 1, 4).unwrap().flip_mut(0).unwrap().assign(Rhs::Array(&line(&[9.0, 8.0, 7.0]))).unwrap();
    assert_eq!(a.data(), [1.0, 7.0, 8.0, 9.0]);
}

#[test]
fn scans_and_axis_reductions() {
    let g = grid(3, 2);
    assert_eq!(g.scan(0, ScanOp::CumSum).data(), [0.0, 1.0, 3.0, 3.0, 7.0, 12.0]);
    assert_eq!(g.scan(1, ScanOp::CumSum).data(), [0.0, 1.0, 2.0, 3.0, 5.0, 7.0]);
    assert_eq!(g.scan(0, ScanOp::ScanMax).data(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(g.reduce_axis(1, RedOp::Sum).data(), [3.0, 5.0, 7.0]);
    assert_eq!(g.reduce_axis(0, RedOp::Max).dims, [1, 2, 1, 1]);
    assert_eq!(g.reduce_axis(0, RedOp::Max).data(), [2.0, 5.0]);
    assert_eq!(g.reduce(RedOp::Min).data(), [0.0]);
}

#[test]
fn broadcast_select_take_concat_and_integer_wraparound() {
    let a = line(&[1.0, 2.0, 3.0]);
    let one = line(&[10.0]);
    assert_eq!(a.binary(BinOp::Add, Rhs::Array(&one), false).unwrap().data(), [11.0, 12.0, 13.0]);
    assert_eq!(one.binary(BinOp::Sub, Rhs::Array(&a), false).unwrap().data(), [9.0, 8.0, 7.0]);
    assert_eq!(a.binary(BinOp::Sub, Rhs::Val(10.0), true).unwrap().data(), [9.0, 8.0, 7.0]);
    assert_eq!(a.binary(BinOp::Add, Rhs::Array(&line(&[1.0, 2.0])), false).err(), Some(ErrKind::ShapeMismatch));
    let m = a.compare(CmpOp::Gt, Rhs::Val(1.5)).unwrap();
    assert_eq!(m.data(), [0.0, 1.0, 1.0]);
    assert_eq!(m.select(Rhs::Array(&a), Rhs::Val(-1.0), Ty::F32).unwrap().data(), [-1.0, 2.0, 3.0]);
    let idx = HostArray::new([4, 1, 1, 1], Ty::U32, vec![2.0, 0.0, 7.0, 1.0]);
    assert_eq!(a.take(&idx).data(), [3.0, 1.0, 3.0, 2.0]);
    assert_eq!(HostArray::concat(0, &[&a, &one]).unwrap().data(), [1.0, 2.0, 3.0, 10.0]);
    let u = HostArray::new([1, 1, 1, 1], Ty::U32, vec![0.0]);
    assert_eq!(u.binary(BinOp::Sub, Rhs::Val(1.0), false).unwrap().data(), [f64::from(u32::MAX)]);
}

#[test]
fn operations_broadcast_per_axis_over_extents_of_one() {
    let col = HostArray::new([3, 1, 1, 1], Ty::F32, vec![1.0, 2.0, 3.0]);
    let row = HostArray::new([1, 2, 1, 1], Ty::F32, vec![10.0, 20.0]);
    let outer = col.binary(BinOp::Mul, Rhs::Array(&row), false).unwrap();
    assert_eq!(outer.dims, [3, 2, 1, 1]);
    assert_eq!(outer.data(), [10.0, 20.0, 30.0, 20.0, 40.0, 60.0]);
    assert_eq!(col.compare(CmpOp::Lt, Rhs::Array(&row)).unwrap().data(), [1.0; 6]);
    let g = grid(3, 2);
    assert_eq!(g.binary(BinOp::Add, Rhs::Array(&row), false).unwrap().data(), [10.0, 11.0, 12.0, 23.0, 24.0, 25.0]);
    assert_eq!(g.binary(BinOp::Add, Rhs::Array(&line(&[1.0, 2.0])), false).err(), Some(ErrKind::ShapeMismatch));
    // `select` repeats a branch along its extents of 1.
    let mask = g.compare(CmpOp::Gt, Rhs::Val(2.5)).unwrap();
    let picked = mask.select(Rhs::Array(&col), Rhs::Array(&row), Ty::F32).unwrap();
    assert_eq!(picked.data(), [10.0, 10.0, 10.0, 1.0, 2.0, 3.0]);
    assert_eq!(mask.select(Rhs::Array(&line(&[1.0, 2.0])), Rhs::Val(0.0), Ty::F32).err(), Some(ErrKind::ShapeMismatch));
    // `+=` keeps the shape of the target: the right-hand side repeats, a smaller target never grows.
    g.compound(BinOp::Add, Rhs::Array(&col)).unwrap();
    assert_eq!(g.data(), [1.0, 3.0, 5.0, 4.0, 6.0, 8.0]);
    let two = HostArray::new([1, 1, 1, 1], Ty::F32, vec![2.0]);
    g.compound(BinOp::Mul, Rhs::Array(&two)).unwrap();
    assert_eq!(g.data(), [2.0, 6.0, 10.0, 8.0, 12.0, 16.0]);
    assert_eq!(two.compound(BinOp::Add, Rhs::Array(&col)), Err(ErrKind::ShapeMismatch));
    assert_eq!(two.data(), [2.0]);
}
