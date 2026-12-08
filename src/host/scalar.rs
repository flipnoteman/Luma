//! Scalar semantics of the host interpreter: unary, binary, comparison, classification and casts on 32-bit words.

use crate::builtin::{BinOp, Class, CmpOp, UnOp};
use crate::jit::ElemTy;

pub(super) fn f(x: u32) -> f32 {
    f32::from_bits(x)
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

/// `op` of the element `x` of type `ty` (one `expr_for` accepts).
pub(super) fn unary(op: UnOp, ty: ElemTy, x: u32) -> u32 {
    match ty {
        ElemTy::F32 => {
            let v = f(x);
            let r = match op {
                UnOp::Neg => -v,
                UnOp::Sqrt => v.sqrt(),
                UnOp::Exp => v.exp(),
                UnOp::Ln => v.ln(),
                UnOp::Abs => v.abs(),
                UnOp::Sin => v.sin(),
                UnOp::Cos => v.cos(),
                UnOp::Tan => v.tan(),
                UnOp::Tanh => v.tanh(),
                UnOp::Sign => sign32(v),
                UnOp::Floor => v.floor(),
                UnOp::Ceil => v.ceil(),
                UnOp::Trunc => v.trunc(),
                UnOp::Round => v.round_ties_even(),
                UnOp::Log1p => v.ln_1p(),
                UnOp::Expm1 => v.exp_m1(),
                UnOp::Asin => v.asin(),
                UnOp::Acos => v.acos(),
                UnOp::Atan => v.atan(),
                UnOp::Sinh => v.sinh(),
                UnOp::Cosh => v.cosh(),
                UnOp::Asinh => v.asinh(),
                UnOp::Acosh => v.acosh(),
                UnOp::Atanh => v.atanh(),
                UnOp::Exp2 => v.exp2(),
                UnOp::Log2 => v.log2(),
                UnOp::Log10 => v.log2() * std::f32::consts::LOG10_2,
                UnOp::Rsqrt => 1.0 / v.sqrt(),
                UnOp::Sigmoid => 1.0 / (1.0 + (-v).exp()),
                _ => v,
            };
            r.to_bits()
        }
        ElemTy::U32 => match op {
            UnOp::BitNot => !x,
            UnOp::Shl(k) => x << (u32::from(k) & 31),
            UnOp::Shr(k) => x >> (u32::from(k) & 31),
            UnOp::Rotl(k) => x.rotate_left(u32::from(k) & 31),
            _ => x,
        },
        ElemTy::I32 => {
            let v = x as i32;
            (match op {
                UnOp::Neg => v.wrapping_neg(),
                UnOp::Abs => v.wrapping_abs(),
                UnOp::Sign => v.signum(),
                UnOp::BitNot => !v,
                UnOp::Shl(k) => v << (u32::from(k) & 31),
                UnOp::Shr(k) => v >> (u32::from(k) & 31),
                _ => v,
            }) as u32
        }
        _ => match op {
            UnOp::BitNot => x ^ 1,
            _ => x,
        },
    }
}

/// `op` of `x` and `y` of type `ty` (one `expr_for` accepts); integer division by zero gives the
/// dividend and the remainder 0, as the kernels do.
pub(super) fn binary(op: BinOp, ty: ElemTy, x: u32, y: u32) -> u32 {
    match ty {
        ElemTy::F32 => {
            let (a, b) = (f(x), f(y));
            let r = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => a / b,
                BinOp::Rem => a % b,
                BinOp::Min => a.min(b),
                BinOp::Max => a.max(b),
                BinOp::Atan2 => a.atan2(b),
                BinOp::Hypot => a.hypot(b),
                BinOp::Copysign => f32::from_bits((x & 0x7fff_ffff) | (y & 0x8000_0000)),
                _ => a,
            };
            r.to_bits()
        }
        ElemTy::U32 => match op {
            BinOp::Add => x.wrapping_add(y),
            BinOp::Sub => x.wrapping_sub(y),
            BinOp::Mul => x.wrapping_mul(y),
            BinOp::Div => x.checked_div(y).unwrap_or(x),
            BinOp::Rem => x.checked_rem(y).unwrap_or(0),
            BinOp::Min => x.min(y),
            BinOp::Max => x.max(y),
            BinOp::BitAnd => x & y,
            BinOp::BitOr => x | y,
            BinOp::BitXor => x ^ y,
            BinOp::Shl => x << (y & 31),
            BinOp::Shr => x >> (y & 31),
            BinOp::Rotl => x.rotate_left(y & 31),
            _ => x,
        },
        ElemTy::I32 => {
            let (a, b) = (x as i32, y as i32);
            (match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                BinOp::Div => if b == 0 { a } else { a.wrapping_div(b) },
                BinOp::Rem => if b == 0 { 0 } else { a.wrapping_rem(b) },
                BinOp::Min => a.min(b),
                BinOp::Max => a.max(b),
                BinOp::BitAnd => a & b,
                BinOp::BitOr => a | b,
                BinOp::BitXor => a ^ b,
                BinOp::Shl => a << (y & 31),
                BinOp::Shr => a >> (y & 31),
                _ => a,
            }) as u32
        }
        _ => match op {
            BinOp::BitAnd | BinOp::Min => x & y,
            BinOp::BitOr | BinOp::Max => x | y,
            BinOp::BitXor => x ^ y,
            _ => x,
        },
    }
}

pub(super) fn compare(op: CmpOp, ty: ElemTy, x: u32, y: u32) -> u32 {
    use std::cmp::Ordering;
    let order = match ty {
        ElemTy::F32 => f(x).partial_cmp(&f(y)),
        ElemTy::I32 => Some((x as i32).cmp(&(y as i32))),
        _ => Some(x.cmp(&y)),
    };
    u32::from(match (op, order) {
        (CmpOp::Ne, None) => true,
        (_, None) => false,
        (CmpOp::Lt, Some(o)) => o == Ordering::Less,
        (CmpOp::Le, Some(o)) => o != Ordering::Greater,
        (CmpOp::Gt, Some(o)) => o == Ordering::Greater,
        (CmpOp::Ge, Some(o)) => o != Ordering::Less,
        (CmpOp::Eq, Some(o)) => o == Ordering::Equal,
        (CmpOp::Ne, Some(o)) => o != Ordering::Equal,
    })
}

pub(super) fn classify(class: Class, x: u32) -> u32 {
    let magnitude = x & 0x7fff_ffff;
    u32::from(match class {
        Class::Finite => magnitude < 0x7f80_0000,
        Class::Nan => magnitude > 0x7f80_0000,
        Class::Inf => magnitude == 0x7f80_0000,
    })
}

/// The conversion from `from` to `to`, `None` for one no kernel performs.
pub(super) fn cast_fn(from: ElemTy, to: ElemTy) -> Option<fn(u32) -> u32> {
    let convert: fn(u32) -> u32 = match (from, to) {
        (a, b) if a == b => |x| x,
        (ElemTy::U32, ElemTy::F32) => |x| (x as f32).to_bits(),
        (ElemTy::I32, ElemTy::F32) => |x| (x as i32 as f32).to_bits(),
        (ElemTy::Bool, ElemTy::F32) => |x| (x as f32).to_bits(),
        (ElemTy::F32, ElemTy::U32) => |x| {
            let v = f(x);
            if v.is_nan() { 0 } else { v.clamp(0.0, 4_294_967_040.0) as u32 }
        },
        (ElemTy::F32, ElemTy::I32) => |x| {
            let v = f(x);
            if v.is_nan() { 0 } else { v.clamp(-2_147_483_648.0, 2_147_483_520.0) as i32 as u32 }
        },
        (ElemTy::U32 | ElemTy::Bool, ElemTy::I32) | (ElemTy::I32 | ElemTy::Bool, ElemTy::U32) => |x| x,
        _ => return None,
    };
    Some(convert)
}
