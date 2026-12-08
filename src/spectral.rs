//! Fast Fourier transforms of any length along any axis: [`Array::fft`] and friends.
//!
//! A transform is a few passes of the kernels in [`crate::dft_kernel`], each applying the DFT of
//! a factor of the length to tiles in workgroup memory (see there for the algorithm). Lengths
//! whose prime factors are all at most [`MAX_RADIX`] are transformed directly, the others with
//! Bluestein's algorithm (a circular convolution of a power-of-two length, itself made of the
//! same passes). Real transforms of even length are half-size complex transforms with a
//! pass that unpacks (or packs) the spectrum.

use std::panic::Location;

use crate::jit::structured::boundary::note_light;
use crate::jit::structured::strategy::FamilyTag;

mod api;
mod axis;
mod lines;
mod run;
mod source;

pub(crate) use self::axis::ChirpTables;
pub(crate) use self::source::{chirp_source, real_stage_source};

/// The public op a transform serves and where it was written, for the `SpectralPlan` Decisions.
#[derive(Clone, Copy)]
pub(crate) struct Site {
    op: &'static str,
    location: &'static Location<'static>,
}

impl Site {
    #[inline(always)]
    fn note(self, ctx: &Context, label: &'static str) {
        note_light(ctx, FamilyTag::Spectral, self.op, self.location, label);
    }
}

use crate::context::Context;
use crate::dft_kernel::MAX_RADIX;

/// How a transform is scaled.
///
/// The default of every method that does not take one is [`FftNorm::Backward`], the convention
/// of NumPy, FFTW and ArrayFire's `ifft`: forward transforms are not scaled and inverse
/// transforms are divided by the length.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum FftNorm {
    /// The forward transform is unscaled, the inverse is divided by the number of points.
    #[default]
    Backward,
    /// Both directions are divided by the square root of the number of points: the transform is
    /// unitary.
    Ortho,
    /// The forward transform is divided by the number of points, the inverse is unscaled.
    Forward,
    /// Neither direction is scaled: an inverse transform of a forward one gives the signal times
    /// the number of points.
    None,
    /// Every transform is multiplied by this factor (once, however many axes it has).
    Scale(f32),
}

impl FftNorm {
    /// The factor of a transform of `n` points in the given direction.
    fn factor(self, n: usize, inverse: bool) -> f32 {
        let n = n as f64;
        (match self {
            FftNorm::Backward => {
                if inverse {
                    1.0 / n
                } else {
                    1.0
                }
            }
            FftNorm::Forward => {
                if inverse {
                    1.0
                } else {
                    1.0 / n
                }
            }
            FftNorm::Ortho => 1.0 / n.sqrt(),
            FftNorm::None => 1.0,
            FftNorm::Scale(s) => f64::from(s),
        }) as f32
    }
}

/// How an FFT convolution fits its output to the inputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ConvMode {
    /// The output has the shape of the signal (the middle of the full convolution).
    #[default]
    Same,
    /// The full linear convolution: every dimension is `signal + kernel - 1` long.
    Full,
}

/// The elements of workgroup memory a pass may use as its tile (a power of two).
fn tile_elems(ctx: &Context) -> u32 {
    let bytes = u64::from(ctx.info().limits.max_workgroup_storage_bytes);
    [4096u32, 2048, 1024, 512, 256]
        .into_iter()
        .find(|&t| (u64::from(t) + u64::from(t / 16) + 2) * 8 <= bytes)
        .unwrap_or(256)
}

fn prime_factors(mut n: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut p = 2;
    while p * p <= n {
        while n.is_multiple_of(p) {
            out.push(p);
            n /= p;
        }
        p += 1;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

/// Whether `n` is a product of primes the passes have a butterfly for.
fn is_smooth(n: u32) -> bool {
    prime_factors(n).iter().all(|&p| p <= MAX_RADIX)
}

/// The radices of a pass of `d` points: the power of two as radices of at most 16 (evenly), then
/// every other prime on its own; the largest first.
fn radices_of(d: u32) -> Vec<u8> {
    let factors = prime_factors(d);
    let twos = factors.iter().filter(|&&p| p == 2).count() as u32;
    let mut radices: Vec<u8> = factors.iter().filter(|&&p| p != 2).map(|&p| p as u8).collect();
    if twos > 0 {
        let parts = twos.div_ceil(4);
        for i in 0..parts {
            let bits = twos / parts + u32::from(i < twos % parts);
            radices.push(1u8 << bits);
        }
    }
    radices.sort_unstable_by(|a, b| b.cmp(a));
    radices
}

/// The sizes of the passes of an `n`-point transform: as few as the tile allows, balanced, the
/// largest first. `contiguous`: the lines are contiguous in memory (`inner` 1), so a single pass
/// over a whole line that fits a tile reads and writes it in full sectors.
fn partition(n: u32, tile: u32, contiguous: bool) -> Vec<u32> {
    if n == 1 {
        return vec![1];
    }
    if contiguous && n <= tile {
        return vec![n];
    }
    let mut factors = prime_factors(n);
    factors.sort_unstable_by(|a, b| b.cmp(a));
    let min_passes = ((f64::from(n).ln() / f64::from(tile).ln()).ceil() as usize).max(1);
    let mut best: Option<(f64, Vec<u32>)> = None;
    for passes in min_passes..=min_passes + 1 {
        let mut bins = vec![1u32; passes];
        let mut fits = true;
        for &f in &factors {
            let bin = bins.iter_mut().min_by_key(|b| **b).expect("at least one pass");
            *bin = bin.saturating_mul(f);
            fits &= *bin <= tile;
        }
        if !fits {
            continue;
        }
        bins.retain(|&b| b > 1);
        // Bytes moved: a pass of `d` points keeps `tile / d` columns, whose runs of 8 bytes each
        // should fill a 32-byte sector.
        let cost: f64 = bins.iter().map(|&d| 1.0 / (f64::from((tile / d).max(1)) * 8.0 / 32.0).min(1.0)).sum();
        if best.as_ref().is_none_or(|(c, _)| cost < *c) {
            bins.sort_unstable_by(|a, b| b.cmp(a));
            best = Some((cost, bins));
        }
    }
    best.map(|(_, bins)| bins).unwrap_or_else(|| vec![n])
}

/// The largest divisor of `n` that is at most `max`.
fn divisor_up_to(n: u32, max: u32) -> u32 {
    (1..=max.min(n)).rev().find(|&d| n.is_multiple_of(d)).unwrap_or(1)
}
