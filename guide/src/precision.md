# Precision

`f32` is the default and what GPUs are built for. When a result needs more digits (a residual
that falls below `1e-7`, a long time integration, a sum of a billion terms), Luma has two wider
types and compensated reductions:

| Type | Bits | Where it runs | Cost |
| --- | --- | --- | --- |
| `f32` | 24 of mantissa | everywhere | 1 |
| `Df32` | about 48 | everywhere (computed with `f32` arithmetic) | about 27 to 44 `f32` operations per add or multiply on the GPUs measured, about 2 on CPU |
| `f64` | 53 | devices with `SHADER_F64` (CUDA, `cpu`, some Vulkan GPUs) | 11 to 41 `f32` operations on the GPUs measured, about 1 on CPU |

Both wide types take 8 bytes per element. Pick the narrowest that gives the accuracy you need,
and use wide types only where it matters: the cost model weighs `Df32` and `f64` arithmetic by
the factors it measured ([Performance](performance.md#the-cost-model)).

## `f64`

`Array<f64>` exists on every context, but only works on devices that have 64-bit shader floats
(`luma::Features::SHADER_F64`: CUDA, the native `cpu` backend, and some Vulkan GPUs). Without it every `f64` operation is
poisoned with [`LumaError::Unsupported`](https://docs.rs/luma/latest/luma/enum.LumaError.html).
Check first:

```rust
use luma::*;

let ctx = Context::new()?;
let x = Array::from_slice_on(&ctx, &[2.0f32, 3.0], 2)?;

if ctx.features().contains(luma::Features::SHADER_F64) {
    let r = x.to_f64().sqrt();
    let got = r.to_vec()?;
    assert!((got[0] - 2.0f64.sqrt()).abs() < 1e-15);
} else {
    // Every f64 operation is refused, with a clear error.
    let err = x.to_f64().to_vec().unwrap_err();
    assert!(matches!(err.root(), LumaError::Unsupported(_)));
}
# Ok::<(), luma::LumaError>(())
```

`f64` arrays have `+ - * /` and `%`, `sqrt`, `abs`, `sign`, `floor`, `ceil`, `trunc`, `round`,
`minimum`, `maximum`, `clamp`, comparisons, `select`, views, reductions (`sum`, `min`, `max`,
`prod`, `mean`, `var`, `std`) and generators such as `range`. The transcendental functions (`exp`,
`ln`, `sin`, `cos`, `tan`, `tanh`, `log1p`, `expm1`, `asin` and the other inverse and hyperbolic
functions, `log2`, `log10`, `cbrt`, `erf`, `erfc`, `lgamma`, `tgamma`, `powf`, `root`, `atan2`,
`hypot`, `copysign`) run on the CUDA backend (libdevice) and the CPU backend (libm); on wgpu they
fail with `Unsupported` when recorded. Use `Df32` when you need a wide type on every device, or
cast down to `f32` for the function.

## `Df32`

A `Df32` is the unevaluated sum `hi + lo` of two `f32`, with `|lo|` at most half an ulp of `hi`.
Together they carry about 48 bits of mantissa (a relative error near `2^-46`; division and `sqrt`
are accurate to about `2^-45`), and the arithmetic uses `f32` operations only, so it runs on every device.

```rust
use luma::*;

// Plain f32 loses the 1.0 in (1e8 + 1) - 1e8; a double-float keeps it.
let a = Array::<f32>::full(8, 1.0e8)?.to_df32();
let one = Array::<f32>::full(8, 1.0)?.to_df32();
let kept = ((&a + &one) - &a).to_f32();
assert!(kept.to_vec()?.iter().all(|&v| v == 1.0));

// Df32 values are built from f64 on the host; `hi` and `lo` hold the 48 bits.
let x = Array::from_slice(&[Df32::from(1.0 + 1e-12)], 1)?;
let tiny = (&x - Df32::from(1.0f32)).to_f32().item()?;
assert!((f64::from(tiny) - ((1.0 + 1e-12) - 1.0)).abs() < 1e-18);
# Ok::<(), luma::LumaError>(())
```

`Array<Df32>` has `+ - * /`, `sqrt`, `abs`, comparisons, `minimum`, `maximum`, `select`, views,
`assign`, and reductions (`sum`, `min`, `max`; `item()` gives a `Df32`). It also has `exp`, `ln`,
`tanh`, `log1p`, `expm1` and `powf` (below). It has no trigonometry: cast to `f32` and back around such a call.
Scalars may be `Df32` values; a Rust `f32` literal in a `Df32` expression is not converted for you
(write `Df32::from(1.0f32)` or build the array with `to_df32()`).

**Functions.** `exp`, `ln`, `tanh`, `log1p`, `expm1` and `powf(Df32)` are built from `Df32` arithmetic and fuse like
it. Their relative error is below `2^-43` (`1e-13`; at most `4.3e-14` measured against `f64` on the
RTX 3090 and on llvmpipe): `exp` on `[-55, 80]`, `ln` from `1e-24` to `1e30` (and near 1, where the
error is relative to the result), `tanh` on `[-30, 30]` (also near 0), `log1p` and `expm1` (also near 0: a series in the argument
rather than `ln(1 + x)`), and `x^1.5` or `x^0.7` for
`x` in `[1, 3000]`. `powf` splits the exponent of `x` exactly, so its error does not grow with
`y ln x`. Where a `Df32` is below about `1e-25` its low word is under the smallest normal `f32`
and loses bits, which limits every function there: `exp` of an argument under `-55` has an absolute
error of about `1e-38` (a relative error of that over the result), and a result below `2^-126` is `0`. Out of range `exp` is
infinity above `88.72` and `0` below `-87.33`, `tanh` is `+-1` from `|x| > 20`, and `ln` and `powf`
follow `f32` (`ln(0)` is `-inf`, `ln` and `powf` of a negative base are `NaN`, `x^0` is `1`, zero
and infinite bases give the `pow` results). `f64` arrays have functions of their own, see above.

```rust
use luma::*;

let t = Array::from_slice(&[Df32::from(300.0), Df32::from(2000.0)], 2)?;
// Sutherland-type T^1.5 and an SST blending function, kept in Df32.
let power = t.powf(Df32::from(1.5)).to_vec()?;
assert!((power[0].to_f64() / 300f64.powf(1.5) - 1.0).abs() < 1e-13);
let blend = (&t * Df32::from(0.001)).tanh().to_vec()?;
assert!((blend[1].to_f64() / 2f64.tanh() - 1.0).abs() < 1e-13);
let back = (t.ln()).exp().to_vec()?;
assert!((back[1].to_f64() / 2000.0 - 1.0).abs() < 1e-13);
# Ok::<(), luma::LumaError>(())
```

**Cost.** One `Df32` add or multiply costs `df32_factor` `f32` operations: 27 on the RTX 3090
and 44 on the integrated GPU the model was measured on, 2.3 on CPU. The
[`CostModel`](https://docs.rs/luma/latest/luma/struct.CostModel.html) of the device records the
measured factor and the fusion decisions use it. A higher factor makes recomputing a `Df32` expression at several offsets more expensive in the
model's estimate, which weighs it against staging and materialising it
([Performance](performance.md#the-cost-model)).

**Fused multiply-add.** The product of two `Df32` takes the rounding error of the `f32` product from
`fma`. Where the device's `fma` is a real fused multiply-add (checked by a small kernel when a
device first opens) this is cheaper than splitting both factors (Dekker splitting takes about ten times as many
operations for the error of the product). `LUMA_DF_FMA`
and `ContextOptions::df_fma` force either way; the results are the same, only the speed differs.

## Numerics: the one control

A context has one numerics policy, [`Numerics`](https://docs.rs/luma/latest/luma/struct.Numerics.html).
It says which departures from exact `f32` semantics (IEEE `f32` operations, no TF32, no fast math)
the context may make. Set it with `ContextOptions::numerics(..)` or `LUMA_NUMERICS`, read it with
`Context::numerics()`. It is fixed when the context opens. The rest of this chapter's switches
(TF32 products, fast math, half-precision matrix units, host placement) are parts of it.

### Presets

| Preset | Allows |
| --- | --- |
| `Numerics::strict()` | nothing: exact `f32`, no TF32, no rewrite that changes a bit |
| `Numerics::default()` | TF32 `matmul` where the device has tensor cores, `f16` / `bf16` products on matrix units (`matrix-accumulate`); every rewrite is bit-exact |
| `Numerics::algebraic()` | the default, and the rewrites that change rounding (`reassociate`), compute something equal in another way (`reformulate`) or are exact only for finite inputs (`exact-finite`); host placement (`host`) |
| `Numerics::fast()` | `algebraic`, and fast math: the cheaper `Df32` addition (`fast-math`) |

`LUMA_NUMERICS` takes a preset, then modifiers: `strict`, `default+tf32-linalg`,
`algebraic-tf32-matmul`. The preset may be left out (`+tf32-linalg` is `default+tf32-linalg`).
`Numerics::parse` reads the same text and `Display` writes it back.

| Modifier | Effect | In a preset |
| --- | --- | --- |
| `tf32-matmul` | `matmul` runs in TF32 on tensor cores | default, algebraic, fast |
| `tf32-linalg` | the update products of the factorisations run in TF32 (below) | none |
| `matrix-accumulate` | `f16` / `bf16` products on the half-precision matrix units: exact products, `f32` accumulation in the hardware's order, one rounding to the array's type | default, algebraic, fast |
| `f16-matmul` | the `f32` operands of a product are rounded to `f16` (11 significant bits, a magnitude over 65504 becomes infinite) and multiplied on the half-precision matrix units | none |
| `bf16-matmul` | as `f16-matmul` with `bf16` (8 significant bits, the range of `f32`), CUDA only; where both are on, `f16` is used | none |
| `fast-math` | the cheaper `Df32` addition and subtraction ([Fast math](#fast-math)) | fast |
| `host` | a program over host-resident data may run on the CPU although its result may differ from the device's in the last bits ([Memory](memory.md#host-placement)) | algebraic, fast |
| `reassociate`, `reformulate`, `exact-finite` | the three rewrite flags below | algebraic, fast |

A modifier is `+name` or `-name` and they apply in order: `default-tf32-matmul` is `default` with
TF32 off. `strict` is `default-tf32-matmul-matrix-accumulate`.

```rust
use luma::*;

assert_eq!(Numerics::parse("fast")?, Numerics::fast());
let n = Numerics::parse("strict+tf32-linalg")?;
assert!(n.tf32_linalg() && !n.tf32_matmul() && !n.fast_math());
assert_eq!(n.to_string(), "strict+tf32-linalg");

let ctx = Context::with_options(ContextOptions::default().numerics(Numerics::algebraic()))?;
assert_eq!(ctx.numerics(), Numerics::algebraic());
assert!(ctx.numerics().host_placement());
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Rule classes

Luma simplifies expressions with rewrite rules. Each rule has a class, measured against exact `f32`
semantics, whatever the context's reduced-precision features are:

| Class | The rewritten expression differs from the original | Runs when |
| --- | --- | --- |
| Exact | never (`x * 1`, `-(-x)`, `min(x, x)`) | always |
| ExactFinite | on infinity or NaN only (`x - x`, `x == x`, `x + (-y)`) | `exact-finite` |
| Reassociating | in rounding (`(x * a) * b` folds its constants, `x / c` becomes `x * (1 / c)`, `powf(x, 2)` becomes `x * x`); float sums may change their order | `reassociate` |
| Reformulating | at a signed zero, an infinity or NaN (`x + 0`, `x * 0`, `x / x`) | `reformulate` |

Custom operations declare their own class (`NumericsClass`: Exact, Reassociating or Reduced) and a
strategy is only chosen when the context allows it. With `algebraic` a few rules on matrix products
also run: `a * identity` is `a`, a product with a diagonal matrix is a scaled product, `sum(a * b)`
is a sum of the operands and a vector product, and a chain `(a * b) * v` is multiplied in the cheapest
order ([Matrices, statistics and grouping](data.md)). To let those rules see a product before it is
computed, a product is launched when its value is used, not at the call.

### Matrix products

`matmul` on a CUDA device with tensor cores (compute capability 8.0 and up) runs in TF32 by
default: the operands are rounded to a 10-bit mantissa (the exponent keeps `f32`'s 8 bits) and the
products are accumulated in `f32`, so each entry is within 1.5e-3 of the sum of the absolute
values of its terms of the `f32` product (the precision of PyTorch's `allow_tf32`). The shape does not
matter on CUDA: products whose sizes are not multiples of 4 run on native kernels with masked tails.
Other backends compute the `f32` product, and `matmul_batched` is always `f32`. Where the digits matter:

* `a.matmul_f32(&b)` is the exact `f32` product of one call (fused multiply-adds over `k` in a
  fixed order, so results are reproducible);
* `Numerics::strict()` (`LUMA_NUMERICS=strict`) makes every `matmul` of a context
  that product, and `a.matmul_tf32(&b)` forces TF32 whatever the context says.

The dense factorisations and solves ([Dense linear algebra](linear-algebra.md)) do not follow the
context setting: their update products are `matmul_f32`. Only the update products of Cholesky and
the blocked triangular solves can take tensor cores, with `LUMA_NUMERICS=default+tf32-linalg`
(off by default). Accumulators' `Covariance` also forms its products in
`f32`, never TF32 ([Incremental accumulation](accumulators.md)).

For a solve that needs more digits than one `f32` factorisation gives, `Array::solve_refined(&b)`
(and `solve_spd_refined`, `solve_refined_to`) refines it per call, with compensated residuals, and
returns the achieved error and whether it converged. It does not depend on the context's numerics
([Refined solves](linear-algebra.md#refined-solves)).

`f16` and `bf16` arrays ([Half-precision floats](half.md)) take the half-precision matrix units
under `matrix-accumulate` (CUDA tensor cores from compute capability 8.0, cooperative matrices on
Vulkan for `f16` on NVIDIA GPUs). The operands are not rounded further, the unit accumulates in
`f32` and the result is rounded once to the array's type. `Numerics::strict()` widens the operands
and runs the `f32` kernels. `f16-matmul` and `bf16-matmul` go further and round `f32` operands to
the half type so that an `f32` product runs on those units: faster, and the error is that of the
rounding of the operands.

### Reproducibility

The same `Numerics` on the same device and the same Luma version gives the same bits for
the operations that do not reorder floats. Across devices:

* elementwise `+ - * /`, `sqrt`, `min`, `max`, `abs`, rounding, comparisons, casts and integer
  operations are the same on every device; `sin`, `exp` and the other library functions may differ
  in the last bits;
* `matmul_f32` and `strict` products are a chain of fused multiply-adds in a fixed order per entry;
* TF32 and matrix-unit products depend on the hardware: a CUDA device with tensor cores and a device
  without them give different bits under `default`;
* float sums and other reductions combine in a tree whose shape is a function of the data (and, for
  arrays of several buffers, of a block size of at most 8192 elements), not of the device's free
  memory or of how the array was streamed ([Memory](memory.md#streamed-execution)).

For results that must agree across devices to a stated bound, use `strict` and compare with a
tolerance, or the compensated sums below.

## Casts

```rust
use luma::*;

let x = Array::from_slice(&[0.1f32, 0.2], 2)?;
let d = x.to_df32();               // exact, `lo` is zero
let back = d.to_f32();             // rounds
assert_eq!(back.to_vec()?, vec![0.1, 0.2]);
# Ok::<(), luma::LumaError>(())
```

| From | To | Methods |
| --- | --- | --- |
| `f32` | `f64`, `Df32` | `to_f64()` (needs `SHADER_F64`), `to_df32()` |
| `f64` | `f32`, `Df32` | `to_f32()`, `to_df32()` |
| `Df32` | `f32`, `f64` | `to_f32()`, `to_f64()` (needs `SHADER_F64`) |

Casts are lazy and fuse; they are exact where the target type holds the value. Constants and
generators are `f32`: `Array::<f32>::linspace(..).to_df32()` has only `f32` precision, so for a
wide initial condition build the host data in `f64` and upload with `Df32::from(f64)`.

## Compensated sums

A plain `f32` sum, even with Luma's tree order, has an error that grows with the length. For
residual norms and regression tests use the compensated forms, which accumulate in `Df32` and round
to `f32` at the end:

```rust
use luma::*;

let x = Array::<f32>::full(1 << 20, 0.1)?;
let exact = f64::from(0.1f32) * (1 << 20) as f64;
let sum = x.sum_compensated().item()?;      // the exact sum rounded to f32
assert!((f64::from(sum) - exact).abs() < 0.01);

let norm = x.norm_compensated().item()?;    // squares accumulated in Df32, too
assert!((f64::from(norm) - (exact * f64::from(0.1f32)).sqrt()).abs() < 1e-3);
# Ok::<(), luma::LumaError>(())
```

They read the array once and cost several times the plain sum's arithmetic. The order of the reduction tree can change the bits below `f32`
precision, so the result is the correctly rounded sum except where the terms cancel almost
completely. To keep the extra bits, reduce a `Df32` array yourself: `x.to_df32().sum()`.

## Non-finite values

`f32`, `f64` and `Df32` arrays have lazy `bool` arrays `is_finite()`, `is_nan()` and `is_inf()`.
They test the bits of the exponent, so they do not depend on how the device compares NaN (a shader
compiler may assume NaN does not exist and fold `x != x`). They fuse like any elementwise
operation:

```rust
use luma::*;

let x = Array::from_slice(&[1.0f32, f32::INFINITY, f32::NAN, -2.0], 4)?;
assert_eq!(x.is_finite().to_u32().to_vec()?, vec![1, 0, 0, 1]);
assert_eq!(x.is_nan().to_u32().to_vec()?, vec![0, 0, 1, 0]);
assert_eq!(x.is_inf().to_u32().to_vec()?, vec![0, 1, 0, 0]);

// Sanitise in one fused kernel.
let clean = select(&x.is_finite(), &x, 0.0);
assert_eq!(clean.to_vec()?, vec![1.0, 0.0, 0.0, -2.0]);
# Ok::<(), luma::LumaError>(())
```

To find where a NaN starts, open the context in debug mode with `check_finite`: every evaluated
`f32` and `Df32` array is checked (`f64` is not) and the first operation whose result holds a NaN
or Inf fails with
`LumaError::NonFinite`, naming its source line. It waits for the GPU after every array; for
debugging only.

```rust
use luma::*;

let ctx = Context::with_options(ContextOptions::default().check_finite(true))?;
let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0], 2)?;
let y = &x / 0.0;
let err = y.to_vec().unwrap_err();
assert!(matches!(err.root(), LumaError::NonFinite));   // the message names this line
# Ok::<(), luma::LumaError>(())
```

## Fast math

By default Luma rewrites expressions only where the result is bit-identical (`x * 1`, `-(-x)`,
`min(x, x)`, `abs(abs(x))`, `select` with two equal branches, `x * 0` on integers, ...). `Numerics::fast()`
(`LUMA_NUMERICS=fast`) and `Numerics::algebraic()` also allow rewrites that change values, which can make a kernel
shorter. The rows below are the rewrites of the three flags (`exact-finite`, `reassociate`,
`reformulate`), which both presets set; the last row is the `fast-math` modifier, which only `fast` adds:

| Rewrite | Changes |
| --- | --- |
| `x + 0` becomes `x` | `-0.0 + 0.0` is `0.0`, the rewrite keeps `-0.0` |
| `x * 0` becomes `0`, `x - x` becomes `0` | wrong for NaN and infinity |
| `x / x` becomes `1` | wrong for 0, NaN and infinity |
| `x <= x`, `x >= x`, `x == x` become true; `x != x` false | wrong for NaN |
| `(x * a) * b` and `(x + a) + b` combine their constants (`f32` and `f64` only) | different rounding |
| `x / a` for a constant `a` becomes `x * (1 / a)` (`f32` and `f64` only) | different rounding |
| `powf(x, e)` with `e` of 1, 2 or 0.5 becomes `x`, `x * x`, `sqrt(x)` | different rounding |
| `fir` with more than 256 taps runs as an FFT convolution or as blocks of taps, whichever is faster for its length, taps and batch (the default has fixed limits: the FFT from 384 taps for fewer than 16 signals) | different rounding |
| `Df32` adds and subtracts use the cheaper algorithm | the relative error grows with the cancellation (below `2^-47` of the larger operand, instead of `2^-46` of the result); reductions are excepted |

```rust
use luma::*;

let ctx = Context::with_options(ContextOptions::default().numerics(Numerics::fast()))?;
let x = Array::from_slice_on(&ctx, &[0.0f32, f32::INFINITY, 3.0], 3)?;
assert_eq!((&x / &x).to_vec()?, vec![1.0, 1.0, 1.0]);   // x / x is 1, NaNs ignored
assert_eq!((&x * 0.0).to_vec()?, vec![0.0, 0.0, 0.0]);
# Ok::<(), luma::LumaError>(())
```

Do not turn it on if you rely on NaN or infinity propagating, or on the exact bits of a
reassociated expression. With it off (the default), a rewrite that would change any bit is not
applied.
