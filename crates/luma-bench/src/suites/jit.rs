//! The `jit` suite: the costs of Luma's lazy-fusion JIT and its recording machinery rather than
//! the throughput of one kernel: compiling kernels (cold and cached), launch latency, fusion of
//! long and wide expressions, time loops (eager, traced and replayed, compiled), the memory of a
//! recorded step, host readback and threads sharing a context.

mod common;
mod compile;
mod ext;
mod explore;
mod fuse;
mod fusion;
mod hostexec;
mod hoststep;
mod launch;
mod launchcost;
mod loops;
mod matmul_build;
mod memory;
mod readback;
mod slab;
mod reduce_build;
mod reduce_force;
mod split;
mod threads;
mod trace;

use std::time::Instant;

use crate::harness::Harness;

type Group = fn(&mut Harness);

pub fn run(h: &mut Harness) {
    // A slice, not a fixed-length array: branches that each add a group no longer collide on the length.
    let groups: &[(&str, Group)] = &[
        ("compile", compile::run),
        ("launch", launch::run),
        ("launchcost", launchcost::run),
        ("hoststep", hoststep::run),
        ("hostexec", hostexec::run),
        ("matmul_build", matmul_build::run),
        ("reduce_build", reduce_build::run),
        ("reduce_force", reduce_force::run),
        ("loop", loops::run),
        ("fusion", fusion::run),
        ("fuse", fuse::run),
        ("trace", trace::run),
        ("memory", memory::run),
        ("readback", readback::run),
        ("slab", slab::run),
        ("threads", threads::run),
        ("split", split::run),
        ("ext", ext::run),
        ("explore", explore::run),
        ("fusion_f64", fusion::run_f64),
    ];
    let start = Instant::now();
    for &(name, group) in groups {
        let t = Instant::now();
        group(h);
        println!("-- jit/{name}: {:.1} s", t.elapsed().as_secs_f64());
    }
    println!("-- jit: {:.1} s", start.elapsed().as_secs_f64());
}
