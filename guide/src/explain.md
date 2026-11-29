# Explaining a computation: `explain()`

`explain()` shows how luma laid a computation out on the hardware, like SQL `EXPLAIN ANALYZE`: the kernels it launched, where
fusion was cut and why, the strategy it chose at each library operation and the candidates it rejected, how data moved,
the estimated time against the measured time, and a table of suggestions.

```rust,no_run
use luma::*;

let ctx = Context::new()?;
let x = Array::<f32>::full_on(&ctx, 1 << 20, 2.0)?;

// An array: evaluate it and report how.
let report = (&x * 3.0 + 1.0).sqrt().explain()?;
println!("{report}");

// A closure: report on everything it leaves pending, and get its result back.
let (sum, report) = ctx.explain(|| (&x * 2.0).sum().item())?;
println!("sum = {}\n{report:#}", sum?);
# Ok::<(), luma::LumaError>(())
```

`explain` is the `ANALYZE` form: the computation runs. There is no plan-only form.

## Reading the report

```text
explain: <device> (cuda)   numerics default (tf32 matmul)   wall W ms   gpu G ms   timestamps: yes

  #  kernel                          est       measured  bound    of peak   op       where
  1  Fused(Mul) f32                  e1 us     m1 us     memory   NN% bw    mul      src/model.rs:41
  2  Gemm tf32 128x128 native        e2 us     m2 us     compute  NN% flop  matmul   src/model.rs:42

cuts:    (none)
choices: matmul  src/model.rs:42  MatmulPlan  gemm 128x128 split=1   [est e2 us]
           rejected: tiled 128x64 split=1 (est x us); skinny (shape)
residency: resident R B (+0), uploaded 0 B, readback 4 B, evicted 0
suggestions:
  1. TransposeCopy  src/model.rs:42  a transposed operand is copied (N MB) before `matmul` ...
```

- **kernels** are in launch order. `est` is the cost model's estimate (`{:#}` also says where it came from: `roofline`, the
  strategy's own cost function, or `telemetry`, the mean of earlier measurements, which is often close to `measured` by
  construction). `bound` is the term of the roofline that dominates; `of peak` is the achieved bandwidth or arithmetic rate over
  the model's. `op` and `where` are the operation of yours that caused the launch (`?` where the planner could not tell).
- **cuts** are where an expression was cut into several kernels, and the reason ([`SplitReason`](crate::SplitReason)).
- **choices** are every other decision the planner logged: the strategy of a product, reduction, sort or solve, inlining,
  staging, schedules and slabs of streamed arrays, rewrite rules. `{:#}` lists every rejected candidate with its estimate or the
  reason it did not apply (`caps`, `numerics`, `shape`, ...).
- **residency** is how the memory of the context changed, and what moved between the device and the host.
- **suggestions**, largest estimated gain first:

| Kind | What it says |
| --- | --- |
| `TransposeCopy` | a transposed expression is copied before a product; `matmul_nt`/`matmul_tn` read a stored operand in place |
| `ForbiddenRewrite` | a rewrite the numerics policy forbids (`sum(a·b)`, `trace(a·b)`, chain order, ...) would be this much faster under `Numerics::algebraic()` |
| `PolicyBlocked` | the policy excludes a faster strategy (TF32 under `Numerics::strict()`) |
| `ShapeCliff` | a dimension that is not a multiple of 4 sends a product through a padded copy |
| `LaunchBound` | many small kernels whose launches dominate: batch, trace with `trace`/`compile`, or raise the fusion limit |
| `ModelOff` | the cost model was off by more than 3x for a large kernel; selection on this shape may be off (`LUMA_CALIBRATE=1`) |

A suggestion is shown if its estimated gain is at least 10 us and 5% of the GPU time; `ForbiddenRewrite` is always shown, because
it is a policy you set.

## What explain changes while it runs

- Launches are timed one by one, as in [`Context::profile`], so the wall time is longer than the run without it. `explain` inside
  `profile` (or the other way) is an error.
- The plan cache and trace following sit out, so that every selection is seen; they work again afterwards. A compiled callable
  that replays recorded launches shows its kernels and timings but no decisions.
- Products and reductions stay lazy, so that the rewrite rules can see `sum(a·b)` before the product is formed. The kernels that
  run are the ones that would have run (rules the policy forbids are never applied); the results are bit-identical.
- Without GPU timestamps (`ctx.profiling_supported() == false`) `explain` still works: the report has no measured columns.
- Outside `explain` none of this costs anything.

The result types are plain structs and enums (no `serde`): [`Explain`](crate::Explain), [`KernelExplain`](crate::KernelExplain),
[`CutExplain`](crate::CutExplain), [`ChoiceExplain`](crate::ChoiceExplain), [`ResidencyExplain`](crate::ResidencyExplain) and
[`Suggestion`](crate::Suggestion). The raw log is [`Context::take_decisions`](crate::Context::take_decisions).
