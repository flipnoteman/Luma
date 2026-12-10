//! The built-in operations, expressed as kernels that run on the same engine as custom kernels:
//! the simple ones (fills, the non-finite test, the spatial convolution, the gate of
//! `iterate_until`) are built directly as Kernel IR modules, the others are generated WGSL.
//!
//! Elementwise operations on arrays are not kernels of their own: they are recorded lazily and
//! fused into generated kernels, see [`crate::jit`]. What is left here are the
//! fills, the reduction passes over partial results, and the convolution and FFT
//! passes (generated here and in [`crate::fft`]). Every kernel declares its arguments as the
//! bindings of its module (`@group(1)` in WGSL text) and uses the `luma` grid of the prelude.

mod binop;
mod conv;
mod df;
mod modules;
mod reduce;
mod reduce_list;
mod special;
#[cfg(test)]
mod tests;
mod tridiagonal;
mod unop;

pub(crate) use self::unop::{UnOp, narrow_expr};
pub(crate) use self::special::{complex_library, special_helpers};
pub(crate) use self::binop::{BinOp, Class, CmpOp, Part, class_operand};
pub(crate) use self::reduce_list::{GATE_BINDINGS, GATE_STOPPED, GateId, MAX_ACCS, MAX_REDUCTIONS, ReduceList, ReduceOp};
pub(crate) use self::reduce::{ReduceElem, reduce_main};
pub(crate) use self::df::{DF_MATH_LIBRARY, df_library};
pub(crate) use self::conv::conv_tile;
#[cfg(test)]
pub(crate) use self::tridiagonal::ThomasPlan;
pub(crate) use self::tridiagonal::{UNROLLED_BLOCK, thomas_lines_per_group, thomas_plan, thomas_scratch_floats, thomas_workgroups, tridiagonal_body};

use std::borrow::Cow;

use luma_core::kir::KernelModule;
use luma_core::LineSolveSpec;

use crate::tuning::Tuning;

use self::reduce::{reduce, reduce_bits};
use self::conv::conv1d_tiled;
use self::tridiagonal::tridiagonal;
use self::modules::{conv1d_module, fill_bits_module, fill_module, non_finite_module, until_gate_module};

/// Workgroup size of the reduction kernels.
pub(crate) const REDUCE_WORKGROUP: u32 = 256;
/// Largest stride the tiled convolution handles; larger ones run one output per invocation.
pub(crate) const CONV_MAX_STRIDE: u32 = 4;

/// `template` with its operand identifiers `x` and `y` replaced by `a` and `b`.
pub(crate) fn substitute(template: &str, a: &str, b: &str) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        match word.as_str() {
            "x" => out.push_str(a),
            "y" => out.push_str(b),
            other => out.push_str(other),
        }
        word.clear();
    };
    for c in template.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// One built-in kernel. Together with the element type's WGSL name this is the cache key of the
/// kernel in the context.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Builtin {
    /// `out[i] = s`; arguments: out, uniform scalar.
    Fill,
    /// Fills the words of a bit-packed `bool` array (see `ElemLayout::PACKED`): every word is
    /// all ones if `s` is 1, else 0, but for the unused bits of the last word, which stay 0;
    /// arguments: out, uniform `{s, len}` (`len` elements, `luma.size.x` the words).
    FillBits,
    /// The first pass of a reduction of a bit-packed `bool` array over its words (see
    /// [`reduce_bits`]); arguments: out, the words, uniform `{n, len}` (`n` words holding `len`
    /// elements). Element type `"u32"`; the one op of the list is the count of true elements
    /// (`Sum`), whether any (`Max`) or all (`Min`) are.
    ReduceBits(ReduceList),
    /// One reduction pass for each op of the list (segmented: over the partial results of an
    /// earlier pass); see [`reduce`]. Arguments: out, a, uniform `{n}`.
    Reduce(ReduceList, bool),
    /// Direct convolution, one output per invocation; any stride.
    Conv1d,
    /// Direct convolution with a stride of up to [`CONV_MAX_STRIDE`] (first field), tiled with
    /// the given outputs per invocation at stride 1 (second); [`conv_tile`] outputs per
    /// workgroup.
    Conv1dTiled(u32, u32),
    /// One pass of the FFT convolution, see [`crate::fft`].
    Fft(crate::fft::FftPass),
    /// One pass of a public FFT, see [`crate::dft_kernel`].
    Dft(crate::dft_kernel::DftPass),
    /// The packing step of a real FFT (`true`: unpack a spectrum after the forward transform; the second flag: multiply the spectrum by a table first, inverse only),
    /// see [`crate::spectral`].
    RealStage(bool, bool),
    /// The chirp tables of Bluestein's algorithm, see [`crate::spectral`].
    Chirp,
    /// The convergence gate between the steps of `iterate_until`; arguments: the residual, the
    /// state `[done, count]`, the indirect arguments of the next step, their template, uniform
    /// `{tol, step, words}`.
    UntilGate,
    /// Block Thomas solves; see [`tridiagonal`]. `block` is the block size (1 = scalar), `starts`
    /// whether every line begins at its own cell, `workgroup` the invocations per workgroup,
    /// `twisted` whether two invocations solve a line (see [`thomas_plan`], [`thomas_workgroups`];
    /// only up to [`UNROLLED_BLOCK`]).
    Tridiagonal { block: u8, starts: bool, workgroup: u8, twisted: bool },
    /// Cyclic-reduction solves, one workgroup per line; see [`crate::cyclic`]. `block` and
    /// `starts` as for [`Builtin::Tridiagonal`], `workgroup` the invocations per workgroup, rows
    /// that are a multiple of `1 << shift` live in workgroup memory (`shared_rows` of them), the
    /// others in a scratch buffer.
    CyclicTridiagonal { block: u8, starts: bool, workgroup: u16, shift: u8, shared_rows: u32 },
    /// Line solves on parts that are all buffers (the fused ones are kernels of
    /// `jit::program::Tail::Solve`); see [`crate::solve`].
    SolveParts(crate::solve::SolveSpec),
    /// `out[i] = 1` where word `i` of `a` is a NaN or an infinity (as `f32` bits), else 0;
    /// arguments: out, a. Element type `"u32"`. See `jit::check_finite`.
    NonFinite,
    /// A kernel of a radix sort pass reading its keys from a buffer; see [`crate::sort`].
    /// Element type `"u32"`. `first` passes read the user's keys.
    Radix { pass: crate::sort::RadixPass, first: bool },
    /// Sorts the lines of an array along an axis in workgroup memory; see [`crate::segsort`].
    /// Arguments: out, src, uniform `{n, stride, lines, tiles, tpo}`. Element type `"u32"`.
    SortLines(crate::segsort::LineSort),
    /// Tiled matrix product of the operands (buffers) `a` and `b`; see [`crate::matmul`].
    /// Arguments: out, a, b, uniform `{m, n, k, kc}`. `split` slices K over the third grid
    /// dimension and writes every slice's partial product after the previous one.
    Matmul { tile: crate::matmul::MatmulTile, aligned: bool, split: bool },
    /// [`Builtin::Matmul`] of the shader tiles with a fifth word `tri` after `kc` that cuts the range of K (`TriangularK`); a variant of its own so
    /// that the plain kernel's key, label and text stay what they were.
    MatmulTri { tile: crate::matmul::MatmulTile, aligned: bool, split: bool },
    /// [`Builtin::Matmul`] that applies an epilogue at its stores (W3-U4 §B): `form` is the interned form that holds it
    /// (`matmul::ContractForm`). Arguments: out, `a`, `b`, the epilogue's inputs, the uniform `{m, n, k, kc}` and its scalars.
    MatmulEpilogue { tile: crate::matmul::MatmulTile, aligned: bool, split: bool, form: u32 },
    /// [`Builtin::MatmulEpilogue`] with the word `tri` (see [`Builtin::MatmulTri`]).
    MatmulEpilogueTri { tile: crate::matmul::MatmulTile, aligned: bool, split: bool, form: u32 },
    /// [`Builtin::Matmul`] of a batch of products, product `z` in grid layer `z` (the `T64` and `T128` tiles, never split): the
    /// products too big for [`Builtin::Bmm`] in one launch. Arguments: out, a, b, uniform `{m, n, k, kc, nb, sa, sb, sc}` (`sa`, `sb`,
    /// `sc` the elements between the matrices of `a`, `b` and `out`; 0 shares an operand).
    MatmulBatch { tile: crate::matmul::MatmulTile, aligned: bool },
    /// Tiled products of a batch of matrices in one launch; see [`crate::bmm`]. Arguments: out, a,
    /// b, uniform `{m, n, k, matrices, a_stride, b_stride, _, _}`.
    Bmm(crate::bmm::Bmm),
    /// `out[i] = Σ_z part[z * size + i]` for `p.s` slices `z`: the sum of the partial products of
    /// a split [`Builtin::Matmul`]. Arguments: out, part, uniform `{s}`; `luma.size.x` is the
    /// elements of `out`.
    MatmulSum(crate::matmul_sum::Layout),
    /// [`Builtin::MatmulSum`] that applies an epilogue to every sum (W3-U4 B2): `form` is the interned form that holds it. Arguments:
    /// out, part, the epilogue's inputs, uniform `{s, m, n}` and its scalars; `luma.size.x` is the elements of `out`.
    MatmulSumEpilogue { form: u32, layout: crate::matmul_sum::Layout },
    /// Counts the set bits of every tile of a bit-packed mask; see [`crate::filter`]. Arguments:
    /// counts, mask, uniform `{len, nwords, tiles}`. Element type `"u32"`.
    FilterCount,
    /// Writes the selected elements (`words` `u32` per element) or, with `index`, their indices;
    /// see [`crate::filter`]. Arguments: out, src (unless `index`), mask, scanned tile counts,
    /// uniform `{len, nwords, tiles}`. Element type `"u32"`.
    FilterScatter { words: u8, index: bool },
    /// Moves 32 x 32 tiles of a materialized axis permutation of one array through workgroup
    /// memory; see `jit::transpose`. Arguments: out, src, uniform `Params`. Element type `"u32"`
    /// (any 4-byte element) or `"vec2<f32>"` (`Df32`).
    Transpose,
    /// A windowed image kernel (convolution, rank and morphological filters, bilateral, Sobel,
    /// gradient); see [`crate::image`]. The element type is the window's.
    Window(crate::image::Window),
    /// A colour-space conversion of image planes; see [`crate::image`]. Element type `"f32"`.
    Color(crate::image::ColorKernel),
    /// `unwrap` (im2col); see [`crate::image`]. Element type `"f32"`.
    Unwrap,
    /// `wrap` (col2im); see [`crate::image`]. Element type `"f32"`.
    Wrap,
    /// One pass of the summed-area table; see `image::sat`. Element type `"f32"`, `"i32"` or `"u32"`.
    Sat(crate::image::SatPass),
    /// A kernel of the feature detectors and image analysis of [`crate::vision`]. The element type
    /// is the image's.
    Vision(crate::vision::Kernel),
}

/// The kernel a [`Builtin`] runs: built directly as a Kernel IR module, or as WGSL text.
#[allow(clippy::large_enum_variant)]
pub(crate) enum BuiltinKernel {
    Module(KernelModule),
    Wgsl(Cow<'static, str>),
}

impl Builtin {
    /// The shader product kernel of `tile`, with the word `tri` where `tri`.
    pub(crate) fn matmul(tile: crate::matmul::MatmulTile, aligned: bool, split: bool, tri: bool) -> Builtin {
        if tri { Builtin::MatmulTri { tile, aligned, split } } else { Builtin::Matmul { tile, aligned, split } }
    }

    /// [`Builtin::matmul`] with the epilogue of the interned form `form`.
    pub(crate) fn matmul_epilogue(tile: crate::matmul::MatmulTile, aligned: bool, split: bool, tri: bool, form: u32) -> Builtin {
        if tri { Builtin::MatmulEpilogueTri { tile, aligned, split, form } } else { Builtin::MatmulEpilogue { tile, aligned, split, form } }
    }

    /// The line solve a backend may run natively instead of this kernel's shader (see
    /// [`LineSolveSpec`]), if this is one: the Thomas solves, on stacked blocks or on parts that
    /// are all buffers.
    pub(crate) fn line_solve(self) -> Option<LineSolveSpec> {
        match self {
            Builtin::Tridiagonal { block, starts, workgroup, twisted } => {
                Some(LineSolveSpec { block, systems: 1, parts: false, starts, lines_per_group: thomas_lines_per_group(workgroup, twisted) })
            }
            Builtin::SolveParts(spec) => match spec.algo {
                crate::solve::Algo::Thomas { workgroup, twisted, .. } if spec.fused == [0; 4] => {
                    Some(LineSolveSpec { block: spec.block, systems: spec.systems, parts: true, starts: spec.starts, lines_per_group: thomas_lines_per_group(workgroup, twisted) })
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// This kernel for elements of type `ty` (`"f32"` or `"u32"`), with the parameters `tuning`
    /// gives for the GPU.
    pub(crate) fn kernel(self, ty: &str, tuning: &Tuning) -> BuiltinKernel {
        let wg = tuning.elementwise_workgroup;
        let wgsl = |source: String| BuiltinKernel::Wgsl(source.into());
        match self {
            Builtin::Fill => BuiltinKernel::Module(fill_module(ty, wg)),
            Builtin::FillBits => BuiltinKernel::Module(fill_bits_module(wg)),
            Builtin::ReduceBits(ops) => wgsl(reduce_bits(ops, tuning)),
            Builtin::Reduce(ops, segmented) => wgsl(reduce(ty, ops, segmented, tuning)),
            Builtin::Conv1d => BuiltinKernel::Module(conv1d_module()),
            Builtin::Conv1dTiled(stride, per_thread) => wgsl(conv1d_tiled(stride, per_thread, tuning.conv_workgroup)),
            Builtin::Fft(pass) => wgsl(crate::fft::source(pass)),
            Builtin::Dft(pass) => wgsl(crate::dft_kernel::source(&pass)),
            Builtin::RealStage(forward, table) => wgsl(crate::spectral::real_stage_source(forward, table)),
            Builtin::Chirp => wgsl(crate::spectral::chirp_source()),
            Builtin::UntilGate => BuiltinKernel::Module(until_gate_module()),
            Builtin::Tridiagonal { block, starts, workgroup, twisted } => wgsl(tridiagonal(block as u32, starts, u32::from(workgroup), twisted)),
            Builtin::CyclicTridiagonal { block, starts, workgroup, shift, shared_rows } => {
                wgsl(crate::cyclic::source(u32::from(block), starts, u32::from(workgroup), u32::from(shift), shared_rows))
            }
            Builtin::SolveParts(spec) => wgsl(spec.source()),
            Builtin::Radix { pass, first } => wgsl(crate::sort::source(pass, first)),
            Builtin::SortLines(sort) => wgsl(sort.source()),
            Builtin::Matmul { tile, aligned, split } => wgsl(crate::matmul::builtin_source(tile, aligned, split, false)),
            Builtin::MatmulTri { tile, aligned, split } => wgsl(crate::matmul::builtin_source(tile, aligned, split, true)),
            Builtin::MatmulEpilogue { tile, aligned, split, form } => wgsl(crate::matmul::builtin_epilogue_source(tile, aligned, split, false, form)),
            Builtin::MatmulEpilogueTri { tile, aligned, split, form } => wgsl(crate::matmul::builtin_epilogue_source(tile, aligned, split, true, form)),
            Builtin::Bmm(kernel) => wgsl(crate::bmm::source(kernel)),
            Builtin::MatmulBatch { tile, aligned } => wgsl(crate::matmul::batch_source(tile, aligned)),
            Builtin::MatmulSum(layout) => BuiltinKernel::Module(crate::matmul_sum::module(layout)),
            Builtin::MatmulSumEpilogue { form, layout } => wgsl(crate::matmul_sum::epilogue_source(form, layout)),
            Builtin::FilterCount => wgsl(crate::filter::count_source()),
            Builtin::FilterScatter { words, index } => wgsl(crate::filter::scatter_source(words, index)),
            Builtin::Transpose => wgsl(crate::jit::transpose::source(ty)),
            Builtin::Window(window) => wgsl(crate::image::window_source(&window)),
            Builtin::Color(op) => wgsl(crate::image::color_source(op)),
            Builtin::Unwrap => wgsl(crate::image::unwrap_source()),
            Builtin::Wrap => wgsl(crate::image::wrap_source()),
            Builtin::Sat(pass) => wgsl(crate::image::sat_source(pass, ty)),
            Builtin::Vision(kernel) => wgsl(crate::vision::source(kernel)),
            Builtin::NonFinite => BuiltinKernel::Module(non_finite_module(wg)),
        }
    }
}
