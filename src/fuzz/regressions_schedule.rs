//! Shrunk failures of the fuzzer in the schedules of arrays of several segments, as literal programs (see `regressions.rs`).

use super::generator::{Config, LoopKind::*, Program, Stmt::*, ViewOp::*};
use super::oracle::Ty::*;
use super::run;

fn check(program: Program) {
    if let Err(failure) = run(&program) {
        panic!("{failure}\n{program:?}");
    }
}

/// A producer that a schedule recomputes over the halo of its consumer (here the far strip of a circular shift: the first elements read
/// the last) reads, outside the slab, what an earlier step of the stage writes slab by slab: `copy(r)` ran for the strip before `r`
/// had its last slab, and the first elements of the shift read the zeros of `r`'s buffer. Needs `r` split in segments (`chunk_bytes`)
/// and slabs shorter than the array (`slab_bytes`); the unused slice keeps `r` a step of its own, apart from the copy.
#[test]
fn shifted_copy_of_an_array_the_stage_writes_reads_the_far_strip_before_it_is_written() {
    check(Program {
        config: Config { chunk_bytes: Some(1024), slab_bytes: Some(256), staging: false, ..Config::default_engine() },
        math: false,
        stmts: vec![
            Range { dims: [300, 1, 1, 1], axis: 0, ty: F32 },
            View { src: 0, view: Slice { axis: 0, lo: 0, hi: 8 } },
            Loop { kind: PerStepEval, steps: 1, states: vec![0], body: vec![View { src: 2, view: ShiftCirc { offs: vec![3] } }], next: vec![3] },
        ],
    });
}
