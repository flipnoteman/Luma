# Memory: device, host and file tiers

Luma keeps an array in the cheapest place that holds it. There are three tiers:

| Tier | Holds | Limited by |
| --- | --- | --- |
| Device | the arrays a kernel is using or has used lately | `ContextOptions::memory_budget` (default: 80% of the device's memory where the backend reports it) |
| Host | arrays moved off the device, and copies kept of arrays that came back | `ContextOptions::host_budget` (default: half of the available host memory, at most half of the cgroup limit) |
| File | arrays opened with `Array::open` / `Array::create`, whose data is a byte range of a file | the disk |

Nothing in your program names a tier. An array bigger than the device budget, or a set of arrays that
together exceed it, works: the context moves parts of arrays between the tiers as kernels need them. The
rest of this chapter says how, and how to see it.

## Budgets

```rust
use luma::*;

let ctx = Context::with_options(
    ContextOptions::default()
        .memory_budget(64 << 20)        // keep at most 64 MiB of array data on the device
        .host_budget(Some(256 << 20))   // and at most 256 MiB of host copies
        .chunk_bytes(1 << 20),          // split arrays into buffers of at most 1 MiB
)?;
assert_eq!(ctx.memory_stats().budget_bytes, Some(64 << 20));
# Ok::<(), luma::LumaError>(())
```

* `memory_budget` (`LUMA_MEMORY_BUDGET`) is the bytes of array data the context keeps on the device. It
  counts the buffers in use: array data, what recordings and loops keep, and scratch. Idle buffers in the
  pool are not counted (see `pooled_bytes` below). Without a budget, data moves to host memory only when
  the device reports that it is full. On the CPU backend there is no default budget.
* `host_budget` (`LUMA_HOST_BUDGET`) limits the host memory for the parts moved off the device and for the
  copies kept of parts that were brought back. Over it, the kept copies are dropped first. Arrays that exist
  only in host memory stay, with a warning once.
* `chunk_bytes` is the largest buffer an array is split into: a power of two from 1024 up to the largest
  bindable size. By default it is that largest size, or less when a budget is set, so that several pieces of
  an array fit in the budget. An array bigger than one buffer is split into several *segments*, one buffer
  each. Arrays of several segments cannot be passed to custom kernels.

[Environment variables](environment.md) lists the variables and the options they set.

## Eviction

When a kernel needs room, the pager evicts segments that no pending kernel needs. What it does depends on
what it knows about the segment:

* **Clean drop.** A segment the host or a file already holds a valid copy of moves nothing: the device
  buffer is dropped. A segment of a file-backed array that was not written is dropped like this (the file is
  the copy). A segment that came back from host memory and was only read since keeps its host copy, so
  evicting it again is free.
* **Recompute.** A cheap elementwise result of arrays that stay on the device (at least 16 KiB, in one
  buffer) is dropped and recomputed at its next use. That costs a kernel instead of a transfer. Its inputs
  are kept alive for it, and writing to one of them computes the result first.
* **Readback.** Anything else is read back to host memory, or written back to its file if it is a
  file-backed segment that was changed.

When the segment is needed again it is uploaded (from host memory), read from its file, or recomputed.
A warning is logged once the first time an array moves to host memory, because that is usually a sign that the budget
is too small for the program.

## Seeing what the context did

`Context::memory_stats()` returns a [`MemoryStats`](https://docs.rs/luma/latest/luma/struct.MemoryStats.html):

| Field | Meaning |
| --- | --- |
| `resident_bytes` | bytes of device buffers in use; this is what the budget counts |
| `pooled_bytes` | bytes of idle buffers kept for reuse; `Context::trim()` returns them to the device |
| `spilled_bytes` | bytes of array data moved from the device to host memory so far |
| `budget_bytes` | the budget, `None` if there is none |

The sizes are those of the device buffers, which can be larger than the data (buffers are sized in
eighth-octave classes, so at most 12.5% padding). What the driver keeps besides them (the device context,
compiled kernels, a captured graph's internals) is in neither count.

`Context::paging_stats()` returns a [`PagingStats`](https://docs.rs/luma/latest/luma/struct.PagingStats.html),
the counters of the pager:

| Field | Meaning |
| --- | --- |
| `device_free_bytes` | free device memory as the device reports it (everything on it, not only this context's); `None` on wgpu and the CPU |
| `host_copy_bytes` | bytes of host copies kept of segments that are on the device |
| `clean_evictions` | evictions that moved nothing because a valid copy was kept |
| `readback_evictions` | evictions that read the buffer back |
| `recompute_evictions` | evictions that moved nothing and read nothing: the segment is recomputed at its next use |
| `lineage_pinned_bytes` | bytes of arrays that segments evicted by recompute keep alive as inputs; a value that stays high is a leak to look at |
| `uploaded_bytes` | bytes of segments brought back from host memory to the device |
| `recomputed_bytes` | bytes of recompute-evicted segments that are on the device again |
| `io_read_bytes` | bytes read from files into segments of file-backed arrays |
| `io_written_bytes` | bytes written back to files, at eviction, `flush` and drop |
| `home_drops` | buffers of file-backed segments dropped because the file holds their data |
| `home_writebacks` | write-backs of changed file-backed segments to their files |
| `file_resident_bytes` | bytes of device buffers that file-backed segments hold now |
| `readahead_peak_bytes` | the most bytes of file reads under way ahead of the kernels that need them (read-ahead is bounded by an eighth of the host budget) |
| `writeback_peak_bytes` | the most bytes of host staging memory background write-backs held at once |

A counter that grows while the program runs is the cost of a budget that is too small. A quick check:

```rust
use luma::*;

let ctx = Context::with_options(ContextOptions::default().memory_budget(1 << 20))?;
let before = ctx.memory_stats();
let x = Array::<f32>::full_on(&ctx, 1 << 16, 1.0)?;     // 256 KiB
assert_eq!(x.sum().item()?, 65536.0);
let after = ctx.memory_stats();
assert!(after.resident_bytes >= before.resident_bytes);
assert_eq!(after.budget_bytes, Some(1 << 20));

let paging = ctx.paging_stats();                        // all zero while everything fits
assert_eq!(paging.readback_evictions, 0);
assert_eq!(paging.io_read_bytes, 0);
# Ok::<(), luma::LumaError>(())
```

`Context::explain` also reports the memory movement of a computation ([Explaining a computation](explain.md)).
For the transfers that happen at your calls (`from_slice`, `to_vec`, `write`) see
[Transfers](performance.md#transfers) in the performance guide.

## Streamed execution

A kernel over an array of several segments does not need the whole array on the device. Luma records
such kernels and runs them segment by segment: each segment is brought to the device once for a whole
chain of kernels, instead of once per kernel, and intermediate results that only the chain reads get no
buffer of their own. A program like `((&x * 2.0 + 1.0).sqrt()).sum()` over a 1 GiB array under a 512 MiB
budget reads each segment once. Each segment is further cut into *slabs* where the kernels in the chain
need less than a segment at a time (arrays of different element sizes, for example). The pager reads the next
segments ahead while the current one runs, and writes changed segments of file-backed arrays back in the
background. A read of an array through a shift, a whole buffer or data-dependent indices (a gather) of
something the chain wrote ends the chain: the chain runs before it.

The segment length follows from the budget (an eighth of it) and `chunk_bytes`.

**Reductions are canonical.** A float reduction over an array of several segments (`sum`, `mean`, `norm`,
`var`, `reduce`) combines *canonical blocks* of at most 8192 elements through a fixed binary tree. The tree
is a function of the data and the block size only, so the result does not depend on the slab size, the slab
order or how much memory is free. It does depend on the segment length (which the budget sets) and so on whether the
array is one segment or several. Integer reductions and single-segment reductions are unchanged. See
[Reductions and scans](reductions.md) for the reductions themselves and [Precision](precision.md#reproducibility)
for what is reproducible.

```rust
use luma::*;

// 64 KiB of data in segments of 4 KiB: the sum streams through 16 segments.
let ctx = Context::with_options(ContextOptions::default().chunk_bytes(4096))?;
let x = Array::<f32>::full_on(&ctx, 1 << 14, 0.5)?;
assert_eq!((&x * 2.0).sum().item()?, 16384.0);
assert_eq!((&x + 1.0).max().item()?, 1.5);
# Ok::<(), luma::LumaError>(())
```

## Host placement

On a discrete GPU, a program over arrays that were moved to host memory would normally upload them,
run, and read the result back. Luma also opens an auxiliary CPU context for the fused elementwise
programs: it runs them over the host-resident data in place, without copying it, when the cost model
says that is cheaper than the transfer (it prices the transfer both ways, the CPU's launch cost and
its memory bandwidth, and keeps a hysteresis of 10% so the choice does not flip). A step runs on the
host only when every input is host-resident.

Which programs may run there depends on the numerics ([Precision](precision.md#numerics-the-one-control)).
Under the default numerics only programs whose result is bit-identical wherever it is computed run on
the host: IEEE `+ - / sqrt`, `min`, `max`, `abs`, rounding, comparisons, `select`, casts, integer and bit
operations, with no float multiply that feeds an add. The `host` modifier (in `algebraic` and `fast`,
`LUMA_NUMERICS=...+host`) also lets programs whose CPU result may differ in the last bits run there:
library math, float sums, products, scans. Over host-resident data this is 1.0 to 1.8 times faster than
upload-and-run at 16 to 256 MiB, and 3 to 10 times faster when the result is read back (measured on an
RTX 3090 and an RTX 3080 Laptop).

`Context::explain` shows where a step ran and why ([Explaining a computation](explain.md)).

## File-backed arrays

The third tier is a file. An array opened with `Array::open` has no device or host copy until a kernel
needs a segment; evicting an unchanged segment moves nothing. The data never has to fit in device or host
memory, and the same streamed execution applies. See [File-backed arrays](files.md).
