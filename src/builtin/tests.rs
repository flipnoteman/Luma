//! Tests of the operator tables.

use crate::jit::ElemTy;
use crate::jit::structured::epilogue::EpiId;

use super::*;

#[test]
fn bitwise_operations_only_exist_for_u32() {
    let bitwise = [BinOp::BitAnd, BinOp::BitOr, BinOp::BitXor, BinOp::Shl, BinOp::Shr, BinOp::Rotl];
    for op in bitwise {
        assert!(op.expr_for(ElemTy::U32).is_some(), "{op:?}");
        for ty in [ElemTy::F32, ElemTy::F64, ElemTy::Df32] {
            assert!(op.expr_for(ty).is_none(), "{op:?} on {ty:?}");
        }
    }
    for op in [UnOp::BitNot, UnOp::Shl(3), UnOp::Shr(31), UnOp::Rotl(0)] {
        assert!(op.expr_for(ElemTy::U32).is_some());
        for ty in [ElemTy::F32, ElemTy::F64, ElemTy::Df32] {
            assert!(op.expr_for(ty).is_none(), "{op:?} on {ty:?}");
        }
    }
    assert_eq!(UnOp::Rotl(5).expr(), "((x << 5u) | (x >> 27u))");
    assert_eq!(UnOp::Rotl(0).expr(), "x");
    assert_eq!(UnOp::by_constant(BinOp::Shr, 33), Some(UnOp::Shr(1)));
    // There is no negation of an unsigned integer.
    assert!(UnOp::Neg.expr_for(ElemTy::U32).is_none());
    // `i32` has the integer operations only: no float math, no rotations.
    for op in [UnOp::Sqrt, UnOp::Exp, UnOp::Floor, UnOp::Rotl(3)] {
        assert!(op.expr_for(ElemTy::I32).is_none(), "{op:?}");
    }
    assert!(BinOp::Rotl.expr_for(ElemTy::I32).is_none());
    assert!(BinOp::Atan2.expr_for(ElemTy::I32).is_none());
    assert!(UnOp::Neg.expr_for(ElemTy::I32).is_some());
}

/// Every reduction kernel (first, later and single-pass passes) is valid WGSL, with subgroup
/// operations and without.
#[test]
fn reduction_kernels_validate() {
    let sqrt = {
        use crate::jit::structured::epilogue::{EpiProgram, StepOperand};
        EpiId::of(Some(&EpiProgram::step(crate::jit::OpKind::Unary(UnOp::Sqrt), StepOperand::None)))
    };
    let lists = [
        ReduceList::new(&[ReduceOp::Sum]),
        ReduceList::new(&[ReduceOp::Min]),
        ReduceList::new(&[ReduceOp::Max]),
        ReduceList::new(&[ReduceOp::SumSquares]).with_epilogue(sqrt),
        ReduceList::new(&[ReduceOp::Sum, ReduceOp::Min, ReduceOp::Max, ReduceOp::SumSquares]),
        ReduceList::new(&[ReduceOp::Prod]),
        ReduceList::new(&[ReduceOp::Sum, ReduceOp::Prod, ReduceOp::Max]),
    ];
    for subgroups in [false, true] {
        let tuning = Tuning { subgroups, ..Tuning::for_tests() };
        let features = if subgroups { luma_core::Features::SUBGROUP } else { luma_core::Features::empty() };
        for ty in ["f32", "u32", "i32", "vec4<f32>", "df32"] {
            for list in lists {
                let list = if ty == "f32" { list } else { list.with_epilogue(EpiId::default()) };
                let kernels = [
                    ("first", reduce(ty, list, false, &tuning)),
                    ("single-pass", reduce(ty, list.single_pass(), false, &tuning)),
                    ("later", reduce(ty, list.rest(), true, &tuning)),
                ];
                for (what, wgsl) in kernels {
                    luma_core::kir::parse_wgsl(&wgsl, "main", None, features, [256; 3], 256, 64, true)
                        .unwrap_or_else(|error| panic!("{what} {ty} {list:?} (subgroups {subgroups}): {error}\n{wgsl}"));
                }
            }
        }
    }
}
