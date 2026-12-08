//! The scalar semantics of the oracle (one `f64` per element) and the elementwise methods of `HostArray`.

use super::{BinOp, CmpOp, Dims, ErrKind, HostArray, Res, Rhs, Ty, UnOp};

pub fn len_of(dims: Dims) -> usize {
    dims.iter().product()
}

pub(super) fn strides(dims: Dims) -> [usize; 4] {
    [1, dims[0], dims[0] * dims[1], dims[0] * dims[1] * dims[2]]
}

pub(super) fn coords(i: usize, dims: Dims) -> [usize; 4] {
    let s = strides(dims);
    std::array::from_fn(|a| (i / s[a]) % dims[a])
}

pub(super) fn flat(c: [usize; 4], dims: Dims) -> usize {
    let s = strides(dims);
    (0..4).map(|a| c[a] * s[a]).sum()
}

/// The shape two operands of shapes `a` and `b` broadcast to: per axis the common extent, or the
/// other one where one side has extent 1; `None` if an axis has two extents that differ from 1.
fn broadcast_dims(a: Dims, b: Dims) -> Option<Dims> {
    let mut out = a;
    for k in 0..4 {
        out[k] = match (a[k], b[k]) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

/// `data` of an array of shape `from` read at every cell of shape `to`, repeating along the axes
/// where `from` has extent 1; `None` unless every extent of `from` is `to`'s or 1.
pub(super) fn spread(data: &[f64], from: Dims, to: Dims) -> Option<Vec<f64>> {
    if (0..4).any(|k| from[k] != to[k] && from[k] != 1) {
        return None;
    }
    Some(
        (0..len_of(to))
            .map(|i| {
                let mut c = coords(i, to);
                for k in 0..4 {
                    if from[k] == 1 {
                        c[k] = 0;
                    }
                }
                data[flat(c, from)]
            })
            .collect(),
    )
}

/// `v` as a value of `ty` (what a store of that type does to it).
pub fn store(ty: Ty, v: f64) -> f64 {
    match ty {
        Ty::F32 => f64::from(v as f32),
        Ty::U32 => f64::from(v as i64 as u32),
        Ty::I32 => f64::from(v as i32),
        Ty::Bool => f64::from(u8::from(v != 0.0)),
        Ty::Df32 => v,
    }
}

pub(super) fn mirror(c: i64, n: i64) -> i64 {
    let a = if c < 0 { -c - 1 } else { c };
    let b = if a >= n { 2 * n - 1 - a } else { a };
    b.clamp(0, n - 1)
}

pub(super) fn wrap(c: i64, n: i64) -> i64 {
    c.rem_euclid(n)
}

fn sign32(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub fn apply_bin(ty: Ty, op: BinOp, a: f64, b: f64) -> f64 {
    match ty {
        Ty::F32 => {
            let (a, b) = (a as f32, b as f32);
            f64::from(match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => a / b,
                BinOp::Minimum => a.min(b),
                BinOp::Maximum => a.max(b),
                BinOp::Atan2 => a.atan2(b),
                BinOp::Hypot => a.hypot(b),
                BinOp::Copysign => a.copysign(b),
                BinOp::Rem => unreachable!("rem of floats"),
                op if op.bitwise() => unreachable!("bitwise {op:?} of floats"),
                _ => unreachable!(),
            })
        }
        Ty::U32 => {
            let (a, b) = (a as u32, b as u32);
            f64::from(match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                BinOp::Div => a.checked_div(b).unwrap_or(0),
                BinOp::Rem => a.checked_rem(b).unwrap_or(0),
                BinOp::Minimum => a.min(b),
                BinOp::Maximum => a.max(b),
                BinOp::BitAnd => a & b,
                BinOp::BitOr => a | b,
                BinOp::BitXor => a ^ b,
                BinOp::Shl => a.wrapping_shl(b & 31),
                BinOp::Shr => a.wrapping_shr(b & 31),
                BinOp::Rotl => a.rotate_left(b & 31),
                _ => unreachable!("math on integers"),
            })
        }
        Ty::I32 => {
            let (a, b) = (a as i32, b as i32);
            f64::from(match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                // WGSL: `x / 0 = x`, `i32::MIN / -1 = i32::MIN`, `x % 0 = 0`, `i32::MIN % -1 = 0`
                // (measured on the RTX 3090 and llvmpipe).
                BinOp::Div => if b == 0 { a } else { a.wrapping_div(b) },
                BinOp::Rem => if b == 0 { 0 } else { a.wrapping_rem(b) },
                BinOp::Minimum => a.min(b),
                BinOp::Maximum => a.max(b),
                BinOp::BitAnd => a & b,
                BinOp::BitOr => a | b,
                BinOp::BitXor => a ^ b,
                BinOp::Shl => a.wrapping_shl(b as u32 & 31),
                BinOp::Shr => a.wrapping_shr(b as u32 & 31),
                _ => unreachable!("{op:?} on i32"),
            })
        }
        Ty::Bool => {
            let (a, b) = (a as u32, b as u32);
            f64::from(match op {
                BinOp::BitAnd => a & b,
                BinOp::BitOr => a | b,
                BinOp::BitXor => a ^ b,
                BinOp::Minimum => a.min(b),
                BinOp::Maximum => a.max(b),
                _ => unreachable!("{op:?} on masks"),
            })
        }
        Ty::Df32 => match op {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Div => a / b,
            BinOp::Minimum => a.min(b),
            BinOp::Maximum => a.max(b),
            _ => unreachable!("math on double-floats"),
        },
    }
}

pub fn apply_un(ty: Ty, op: UnOp, a: f64) -> f64 {
    match (ty, op) {
        (_, UnOp::ToDf32) => a,
        (_, UnOp::ToF32) => f64::from(a as f32),
        // The GPU saturates at the largest `f32` below the range (`4294967040`, `2147483520`).
        (Ty::F32, UnOp::ToU32) => f64::from((a as f32 as u32).min(4_294_967_040)),
        (Ty::F32, UnOp::ToI32) => f64::from((a as f32 as i32).min(2_147_483_520)),
        (Ty::I32, UnOp::ToU32) => f64::from(a as i32 as u32),
        (Ty::U32, UnOp::ToI32) => f64::from(a as u32 as i32),
        (Ty::Bool, UnOp::ToU32) => a,
        (Ty::F32, op) => {
            let x = a as f32;
            f64::from(match op {
                UnOp::Neg => -x,
                UnOp::Abs => x.abs(),
                UnOp::Floor => x.floor(),
                UnOp::Ceil => x.ceil(),
                UnOp::Trunc => x.trunc(),
                UnOp::Round => x.round_ties_even(),
                UnOp::Log1p => x.ln_1p(),
                UnOp::Expm1 => x.exp_m1(),
                UnOp::Sign => sign32(x),
                UnOp::Sqrt => x.sqrt(),
                UnOp::Exp => x.exp(),
                UnOp::Ln => x.ln(),
                UnOp::Sin => x.sin(),
                UnOp::Cos => x.cos(),
                UnOp::Tan => x.tan(),
                UnOp::Tanh => x.tanh(),
                UnOp::Clamp { lo, hi } => x.max(lo).min(hi),
                UnOp::Powf(e) => x.powf(e),
                UnOp::ToDf32 | UnOp::ToF32 | UnOp::ToU32 | UnOp::ToI32 | UnOp::Not => unreachable!(),
            })
        }
        (Ty::Df32, UnOp::Neg) => -a,
        (Ty::Df32, UnOp::Abs) => a.abs(),
        (Ty::Df32, UnOp::Sqrt) => a.sqrt(),
        (Ty::Df32, UnOp::Exp) => a.exp(),
        (Ty::Df32, UnOp::Ln) => a.ln(),
        (Ty::Df32, UnOp::Tanh) => a.tanh(),
        (Ty::Df32, UnOp::Log1p) => a.ln_1p(),
        (Ty::Df32, UnOp::Expm1) => a.exp_m1(),
        (Ty::Df32, UnOp::Powf(e)) => a.powf(f64::from(e)),
        (Ty::U32, UnOp::Not) => f64::from(!(a as u32)),
        (Ty::I32, UnOp::Not) => f64::from(!(a as i32)),
        (Ty::I32, UnOp::Neg) => f64::from((a as i32).wrapping_neg()),
        (Ty::I32, UnOp::Abs) => f64::from((a as i32).wrapping_abs()),
        (Ty::I32, UnOp::Sign) => f64::from((a as i32).signum()),
        (Ty::Bool, UnOp::Not) => f64::from(a as u32 ^ 1),
        (ty, op) => unreachable!("{op:?} on {ty:?}"),
    }
}

fn apply_cmp(op: CmpOp, a: f64, b: f64) -> f64 {
    let r = match op {
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
        CmpOp::Equal => a == b,
        CmpOp::NotEqual => a != b,
    };
    f64::from(u8::from(r))
}

impl HostArray {
    // -- Elementwise --

    pub fn unary(&self, op: UnOp) -> HostArray {
        let ty = match op {
            UnOp::ToDf32 => Ty::Df32,
            UnOp::ToF32 => Ty::F32,
            UnOp::ToU32 => Ty::U32,
            UnOp::ToI32 => Ty::I32,
            _ => self.ty,
        };
        let data = self.data().into_iter().map(|v| apply_un(self.ty, op, v)).collect();
        HostArray::new(self.dims, ty, data)
    }

    /// The two operands of `self op rhs` as vectors of the result's shape: along every axis the
    /// extents are equal or one of them is 1, and that operand is repeated.
    fn operands(&self, rhs: Rhs<'_>) -> Res<(Dims, Vec<f64>, Vec<f64>)> {
        match rhs {
            Rhs::Val(v) => Ok((self.dims, self.data(), vec![v; self.len()])),
            Rhs::Array(o) => {
                let dims = broadcast_dims(self.dims, o.dims).ok_or(ErrKind::ShapeMismatch)?;
                let a = spread(&self.data(), self.dims, dims).ok_or(ErrKind::ShapeMismatch)?;
                let b = spread(&o.data(), o.dims, dims).ok_or(ErrKind::ShapeMismatch)?;
                Ok((dims, a, b))
            }
        }
    }

    /// `self op rhs`, or `rhs op self` if `scalar_left`.
    pub fn binary(&self, op: BinOp, rhs: Rhs<'_>, scalar_left: bool) -> Res<HostArray> {
        let (dims, a, b) = self.operands(rhs)?;
        let data = a
            .into_iter()
            .zip(b)
            .map(|(a, b)| if scalar_left { apply_bin(self.ty, op, b, a) } else { apply_bin(self.ty, op, a, b) })
            .collect();
        Ok(HostArray::new(dims, self.ty, data))
    }

    pub fn compare(&self, op: CmpOp, rhs: Rhs<'_>) -> Res<HostArray> {
        let (dims, a, b) = self.operands(rhs)?;
        let data = a.into_iter().zip(b).map(|(a, b)| apply_cmp(op, a, b)).collect();
        Ok(HostArray::new(dims, Ty::Bool, data))
    }

    /// `mask != 0 ? a : b` with the shape of the mask; a branch is a value or an array whose
    /// extents are the mask's or 1 (repeated along those axes).
    pub fn select(&self, a: Rhs<'_>, b: Rhs<'_>, ty: Ty) -> Res<HostArray> {
        let n = self.len();
        let branch = |rhs: Rhs<'_>| -> Res<Vec<f64>> {
            match rhs {
                Rhs::Val(v) => Ok(vec![v; n]),
                Rhs::Array(o) => spread(&o.data(), o.dims, self.dims).ok_or(ErrKind::ShapeMismatch),
            }
        };
        let (a, b) = (branch(a)?, branch(b)?);
        let data = self.data().into_iter().zip(a.into_iter().zip(b)).map(|(m, (a, b))| if m != 0.0 { a } else { b }).collect();
        Ok(HostArray::new(self.dims, ty, data))
    }
}
