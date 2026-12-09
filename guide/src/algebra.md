# Contractions and matrix structure

This chapter covers `einsum`, `trace`, matrices built from their diagonals, and the algebraic
rewrites that run under the [`Numerics`](precision.md) presets.

## Contractions written as subscripts: `einsum`

`luma::einsum(spec, &[&a, &b, ..])` contracts any number of operands from a NumPy-style spec. Subscripts list the axes of an
operand **slowest first**, the way a matrix is written: the `[K, M]` array below is `"mk"` (`M` rows of `K` elements), so the
product of the example is `einsum("mk,kn->mn", &[&a, &b])`, and its transpose is `"mk,kn->nm"`. Without `->` the output is the
labels that appear once, alphabetically. A label that is in no later operand and not in the output is summed; a label repeated
inside one operand takes the diagonal (`"ii->i"`, `"ii"` is `a.trace()`). `...`, a repeated output label and arrays of more than
four axes are errors, and so is a spec with an unknown label or the wrong number of operands (the result is poisoned).

```rust
use luma::*;

let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])?;
let b = Array::from_slice(&[1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], [2, 3])?;
assert_eq!(einsum("mk,kn->mn", &[&a, &b]).to_vec()?, a.matmul(&b).to_vec()?);
assert_eq!(einsum("mk,mk->", &[&a, &a]).to_vec()?, [91.0]); // the squared Frobenius norm
assert_eq!(einsum("mk->m", &[&a]).to_vec()?, [6.0, 15.0]);
assert_eq!(a.trace().shape(), Shape::from([1]));
# Ok::<(), luma::LumaError>(())
```

Operands are contracted pairwise from the left. Each pair runs as the first of three lowerings that fits: `matmul` or
`matmul_batched` (one contracted label, at most one free label per operand and two batch labels), a generic comprehension for
anything else (Hadamard and outer products, several contracted labels, three batch labels), and, if the generic lowering cannot run
the pair, a copy followed by one `matmul_batched`. No valid spec is refused, but only the first tier is as fast as `matmul`. The sum
of a pair runs over its contracted labels in the order they are written, the first label slowest. A pair that is not one matrix
product switches from the generic lowering to copy-then-`matmul` once it has 4M multiply-adds on CUDA (about 130M on wgpu and
Metal, 4M for a matrix-vector product there, always on the CPU).

### Path search

Under `Numerics::reassociate` (`algebraic()` and `fast()`) the order of the pairs is searched instead of taken from the left. The
search is exhaustive up to four operands, a subset search up to eight, greedy above; the cost of an order is its flops plus its
bytes at the device's bandwidth plus a launch cost. The result is remembered per spec, shapes and numerics, and differs from the
left-to-right one by rounding only.

```rust
use luma::*;

let ctx = Context::with_options(ContextOptions::default().numerics(Numerics::algebraic()))?;
// (a b) c is 3 x 3 x 3 + 3 x 3 x 40 multiply-adds; a (b c) is 3 x 40 x 40 + 3 x 3 x 40.
let a = Array::<f32>::full_on(&ctx, [3, 3], 1.0)?;
let b = Array::<f32>::full_on(&ctx, [3, 3], 1.0)?;
let c = Array::<f32>::full_on(&ctx, [40, 3], 1.0)?;
let got = einsum("ab,bc,cd->ad", &[&a, &b, &c]).to_vec()?;
assert!(got.iter().all(|&v| (v - 9.0).abs() < 1e-4));
# Ok::<(), luma::LumaError>(())
```

## Trace

`Array::trace()` sums the diagonal of each matrix (axes 0 and 1; axes 2 and 3 are batches). The result has shape
`[1, 1, b2, b3]`: `[1]` for one matrix. `einsum("ii", &[&a])` is the same value.

```rust
use luma::*;

let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2])?;
assert_eq!(a.trace().to_vec()?, [5.0]);
assert_eq!(einsum("ii", &[&a]).to_vec()?, [5.0]);
# Ok::<(), luma::LumaError>(())
```

## Matrices from their diagonals

`Array::from_diagonals(&[(offset, &values), ..])` builds a square matrix from `(offset, values)` pairs: the values of the diagonal
`offset` (above the main one for a positive offset, as in `diag_matrix`) as a column of `n - |offset|` elements, the same `n` for
every pair. Everything else is zero, and equal offsets add up. The matrix is lazy and carries the property that it is banded.
Exact constructions record what they are on the array's handle (identity, diagonal, permutation, triangular with a unit diagonal,
band, symmetric), also on evaluated results: `cholesky()` is lower triangular, and `matmul_tn(&x, &x)` is symmetric. The
routes below read those properties; a matrix read from memory has none, and anything in doubt runs the dense path.

`solve_banded(&b)` solves `A X = B` for a matrix with a band. It is an explicit request, so it needs no numerics policy, and it
does not pivot across rows: `A` must be diagonally dominant or positive definite for the result to be accurate. Use `solve` for
anything else. A tridiagonal or bidiagonal `A` of a single matrix runs the tridiagonal line solver, `O(n)` per right-hand side
column. A band of 2 to 8 diagonals runs a block-tridiagonal solver (`O(n b^3)`). A wider band, a batch, or a band not narrower
than about `n / sqrt(3)` runs the dense solve. A matrix that carries no band poisons the result. `solve` itself never routes a band.

```rust
use luma::*;

let n = 5;
let diag = Array::<f32>::full(n, 4.0)?;
let off = Array::<f32>::full(n - 1, 1.0)?;
let a = Array::from_diagonals(&[(0, &diag), (1, &off), (-1, &off)]);
let b = a.matmul(&Array::<f32>::full([1, n], 1.0)?);   // A * ones
let x = a.solve_banded(&b).to_vec()?;
assert!(x.iter().all(|&v| (v - 1.0).abs() < 1e-5));
# Ok::<(), luma::LumaError>(())
```

The automatic routes are rewrites, listed in the next section; each is a `Rewrite` decision in the decision log
([Explaining a computation](explain.md)).

## Which rewrites run at which numerics

Every rewrite belongs to a class, measured against exact `f32` semantics. The flags of `Numerics` switch the classes on;
[Precision](precision.md) describes the presets.

| Class | Flag | The rewrite changes | Examples |
| --- | --- | --- | --- |
| Exact | always on | nothing | `x * 1`, `-(-x)`; `diag(a b)` as the exact n² form |
| ExactFinite | `exact_finite` | nothing for finite inputs (infinities, NaN differ) | `x - x`, `x == x`; `matmul` of a banded matrix as shifted, scaled copies; `matmul` and `solve` of a permutation as row gathers; `solve` of a diagonal matrix as a division |
| Reassociating | `reassociate` | the rounding | the order of an `einsum`; `(s a) b` as `s (a b)`; `x / c` as `x * (1 / c)`; a `fir` of 257 taps or more as an FFT convolution or as blocks of taps, whichever is faster |
| Reformulating | `reformulate` | signed zeros, infinities, NaN | `a I` as `a`; `a diag(v)` as `a ⊙ v`; `sum(a b)` as two sums and a vector product; the order of `(a b) v`; `solve` and `det` of a triangle as `solve_triangular` and the product of the diagonal; `x + 0`, `x * 0`, `x / x` |

`Numerics::default()` and `strict()` turn the three flags off, so the dense path runs and no bit changes (the exact rewrites
still run, `diag(a b)` and the product with `K = 1` among them). `algebraic()` turns all three on, and `fast()` is `algebraic()`
plus fast math. Under those numerics a product is lazy (it is recorded when its value is used, not at the call), so the rules can
find it before it runs. Which rule fired is in the decision log.

```rust
use luma::*;

let ctx = Context::with_options(ContextOptions::default().numerics(Numerics::algebraic()))?;
let a = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], [2, 2])?;
let eye = Array::<f32>::identity_on(&ctx, [2, 2])?;
assert_eq!(a.matmul(&eye).to_vec()?, a.to_vec()?);   // a I is a
# Ok::<(), luma::LumaError>(())
```
