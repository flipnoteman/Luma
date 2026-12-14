//! The Metal matrix products on shapes, leading dimensions and offsets that are not multiples of anything: every lane against an `f64`
//! host reference, the lanes against each other (bit for bit), and NaNs in every element the product must not read; then the half-work,
//! triangular, batched and rounded-operand variants.

#![cfg(target_vendor = "apple")]
#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::time::{Duration, Instant};

use luma_core::hal::verify::{f32_to_bf16, f32_to_f16};
use luma_core::{Backend, BindingInfo, BindingKind, BufferUsage, CompiledKernel, Dispatch, GemmLanes, GemmOut, GemmSpec, GemmUnit, RawArg};

const ACC_BOUND: f64 = 16.0 / 16_777_216.0;
const ORIENTATIONS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// A row-major matrix of `rows x cols` in a buffer of `ld` columns from element `off`, NaN everywhere the matrix is not.
#[derive(Clone)]
struct Stored {
    data: Vec<f32>,
    ld: usize,
    off: usize,
}

fn stored(rng: &mut Rng, rows: usize, cols: usize, ld: usize, off: usize) -> Stored {
    let mut data = vec![f32::NAN; off + rows * ld + 3];
    for r in 0..rows {
        for c in 0..cols {
            data[off + r * ld + c] = rng.next();
        }
    }
    Stored { data, ld, off }
}

impl Stored {
    fn at(&self, r: usize, c: usize) -> f32 {
        self.data[self.off + r * self.ld + c]
    }
}

fn bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn backend() -> Option<Box<dyn Backend>> {
    match luma_metal::open() {
        Ok(backend) if backend.gemm_ragged() => Some(backend),
        Ok(_) => {
            println!("SKIPPED: the device has no ragged matrix products");
            None
        }
        Err(error) => {
            println!("SKIPPED: no Metal device ({error})");
            None
        }
    }
}

fn kernel(backend: &dyn Backend, spec: &GemmSpec) -> CompiledKernel {
    let raw = backend.compile_gemm(spec, None).expect("the backend plans the product");
    let start = Instant::now();
    while !raw.is_ready() {
        assert!(start.elapsed() < Duration::from_secs(60), "the kernel never finished compiling");
        std::thread::sleep(Duration::from_millis(1));
    }
    let binding = |name: &str, kind| BindingInfo { name: name.into(), kind, element_stride: None, min_size: None };
    let bindings = vec![
        binding("c", BindingKind::StorageReadWrite),
        binding("a", BindingKind::StorageRead),
        binding("b", BindingKind::StorageRead),
        BindingInfo { min_size: Some(32), ..binding("u", BindingKind::Uniform) },
    ];
    CompiledKernel::new("gemm".into(), raw, bindings, 4, None, [1, 1, 1])
}

/// The words of the uniform after the eight of the layout, for the products that take them.
struct Extra {
    tri: Option<u32>,
    strides: Option<(usize, usize)>,
}

type Cache = HashMap<GemmSpec, CompiledKernel>;

/// One launch of `spec`: `layers` grid layers (slices of K of `kc`, or batches) of the product `A B`; the operands as stored.
fn launch_with(backend: &dyn Backend, cache: &mut Cache, spec: &GemmSpec, (m, n, k): (usize, usize, usize), kc: usize, layers: usize, extra: &Extra, a: &Stored, b: &Stored) -> Vec<f32> {
    let max = u64::MAX;
    let a_buf = backend.alloc_filled(&bytes(&a.data), max).expect("a");
    let b_buf = backend.alloc_filled(&bytes(&b.data), max).expect("b");
    let c_buf = backend.create_buffer((layers * m * n * 4) as u64, BufferUsage::STORAGE, false).expect("c");
    let mut words = vec![m, n, k, kc, a.ld, b.ld, a.off, b.off];
    if let Some(tri) = extra.tri {
        words.push(tri as usize);
    }
    if let Some((sa, sb)) = extra.strides {
        words.resize(9, 0);
        words.extend([sa, sb, 0]);
    }
    let uniform: Vec<u8> = words.iter().flat_map(|&w| (w as u32).to_le_bytes()).collect();
    let rows = if spec.half { (m.div_ceil(spec.rows as usize) * (m.div_ceil(spec.rows as usize) + 1) / 2) as u32 } else { m.div_ceil(spec.rows as usize) as u32 };
    let grid = if spec.half { [rows, 1, 1] } else { [n.div_ceil(spec.cols as usize) as u32, rows, layers as u32] };
    let args = [RawArg::write(&c_buf, c_buf.size()), RawArg::read(&a_buf, a_buf.size()), RawArg::read(&b_buf, b_buf.size()), RawArg::Uniform(&uniform)];
    let compiled = cache.entry(*spec).or_insert_with(|| kernel(backend, spec));
    backend.record_launch(compiled, Dispatch::Direct(grid), [grid[0] * spec.cols, grid[1] * spec.rows, grid[2]], &args).expect("the launch is recorded");
    backend.sync(Duration::ZERO).expect("the launch ran");
    let mut out = vec![MaybeUninit::<u8>::uninit(); layers * m * n * 4];
    backend.read_into(&c_buf, &mut out, false, Duration::ZERO).expect("the result");
    // SAFETY: `read_into` filled every byte.
    out.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(c.map(|byte| unsafe { byte.assume_init() }))).collect()
}

/// The slices of the product `A B` (`m x k` by `k x n`) of `kc` elements of K.
fn launch(backend: &dyn Backend, cache: &mut Cache, spec: &GemmSpec, dims: (usize, usize, usize), kc: usize, a: &Stored, b: &Stored) -> Vec<f32> {
    let slices = dims.2.div_ceil(kc).max(1);
    launch_with(backend, cache, spec, dims, kc, slices, &Extra { tri: None, strides: None }, a, b)
}

/// `f64` reference of one slice of K (`ks`) of the product of the operands as `round` reads them, and the sum of the magnitudes.
fn product(i: usize, j: usize, ks: std::ops::Range<usize>, lhs_t: bool, rhs_t: bool, a: &Stored, b: &Stored, round: fn(f32) -> f32) -> (f64, f64) {
    let (mut exact, mut mag) = (0f64, 0f64);
    for q in ks {
        let x = f64::from(round(if lhs_t { a.at(q, i) } else { a.at(i, q) }));
        let y = f64::from(round(if rhs_t { b.at(j, q) } else { b.at(q, j) }));
        exact += x * y;
        mag += (x * y).abs();
    }
    (exact, mag)
}

fn exact(x: f32) -> f32 {
    x
}

fn round_f16(x: f32) -> f32 {
    luma_core::hal::verify::f16_to_f32(f32_to_f16(x))
}

fn round_bf16(x: f32) -> f32 {
    luma_core::hal::verify::bf16_to_f32(f32_to_bf16(x))
}

/// Every output of every slice of `got` within `bound` of the reference (relative to the sum of magnitudes).
fn close(label: &str, dims: (usize, usize, usize), kc: usize, orient: (bool, bool), a: &Stored, b: &Stored, got: &[f32], round: fn(f32) -> f32, bound: f64) {
    let (m, n, k) = dims;
    let slices = k.div_ceil(kc).max(1);
    for z in 0..slices {
        for i in 0..m {
            for j in 0..n {
                let (want, mag) = product(i, j, z * kc..k.min((z + 1) * kc), orient.0, orient.1, a, b, round);
                let value = f64::from(got[z * m * n + i * n + j]);
                assert!((value - want).abs() <= bound * mag + 1e-30, "{label}: slice {z} ({i}, {j}) of {m}x{n}x{k}: {value} against {want}");
            }
        }
    }
}

fn up(x: usize) -> usize {
    x.next_multiple_of(4)
}

fn same_bits(x: &[f32], y: &[f32]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
}

#[test]
fn every_lane_matches_the_reference_on_ragged_shapes_leading_dimensions_and_offsets() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut cache = HashMap::new();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let shapes = [(1, 1, 1), (3, 5, 7), (17, 33, 31), (100, 31, 129), (65, 64, 33), (31, 130, 17), (129, 70, 200)];
    let tiles: Vec<(u32, u32)> = backend.gemm_tiles(GemmUnit::Fma).to_vec();
    for &(m, n, k) in &shapes {
        for (lhs_t, rhs_t) in ORIENTATIONS {
            let (a_rows, a_cols) = if lhs_t { (k, m) } else { (m, k) };
            let (b_rows, b_cols) = if rhs_t { (n, k) } else { (k, n) };
            // Scalar takes any leading dimension and offset; the 16-byte lanes need multiples of 4.
            let odd_a = stored(&mut rng, a_rows, a_cols, a_cols + 3, 5);
            let odd_b = stored(&mut rng, b_rows, b_cols, b_cols + 1, 3);
            let even_a = stored(&mut rng, a_rows, a_cols, up(a_cols) + 4, 8);
            let even_b = stored(&mut rng, b_rows, b_cols, up(b_cols), 4);
            for (index, &(rows, cols)) in tiles.iter().enumerate() {
                if m * n * k > 50_000 && index % 2 == 1 {
                    continue;
                }
                let spec = GemmSpec::new(rows, cols, lhs_t, rhs_t, GemmUnit::Fma);
                for kc in [k, 32usize.min(k)] {
                    let dims = (m, n, k);
                    let scalar = launch(backend, &mut cache, &spec.with_lanes(GemmLanes::Scalar), dims, kc, &odd_a, &odd_b);
                    let tails = launch(backend, &mut cache, &spec.with_lanes(GemmLanes::Vec4Tails), dims, kc, &even_a, &even_b);
                    let scalar_even = launch(backend, &mut cache, &spec.with_lanes(GemmLanes::Scalar), dims, kc, &even_a, &even_b);
                    let label = format!("{rows}x{cols} kc={kc} lhs_t={lhs_t} rhs_t={rhs_t}");
                    close(&format!("scalar, odd ld: {label}"), dims, kc, (lhs_t, rhs_t), &odd_a, &odd_b, &scalar, exact, ACC_BOUND);
                    close(&format!("tails: {label}"), dims, kc, (lhs_t, rhs_t), &even_a, &even_b, &tails, exact, ACC_BOUND);
                    assert!(same_bits(&tails, &scalar_even), "tails and scalar differ: {label} {m}x{n}x{k}");
                    if m % 4 == 0 && n % 4 == 0 && k % 4 == 0 {
                        let vec4 = launch(backend, &mut cache, &spec, dims, kc, &even_a, &even_b);
                        assert!(same_bits(&vec4, &scalar_even), "vec4 and scalar differ: {label} {m}x{n}x{k}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_rounded_operand_and_half_units_match_the_reference_over_rounded_operands() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut cache = HashMap::new();
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let shapes = [(5, 9, 11), (33, 31, 70), (100, 65, 129)];
    for unit in [GemmUnit::F16Operands, GemmUnit::Bf16Operands] {
        let round = if unit == GemmUnit::F16Operands { round_f16 } else { round_bf16 };
        for &(m, n, k) in &shapes {
            for (lhs_t, rhs_t) in ORIENTATIONS {
                let (a_rows, a_cols) = if lhs_t { (k, m) } else { (m, k) };
                let (b_rows, b_cols) = if rhs_t { (n, k) } else { (k, n) };
                let a = stored(&mut rng, a_rows, a_cols, up(a_cols) + 4, 8);
                let b = stored(&mut rng, b_rows, b_cols, up(b_cols), 4);
                for &(rows, cols) in backend.gemm_tiles(unit) {
                    for lanes in [GemmLanes::Vec4Tails, GemmLanes::Scalar] {
                        for kc in [k, 32usize.min(k)] {
                            let spec = GemmSpec::new(rows, cols, lhs_t, rhs_t, unit).with_lanes(lanes);
                            let got = launch(backend, &mut cache, &spec, (m, n, k), kc, &a, &b);
                            close(&format!("{spec:?} kc={kc}"), (m, n, k), kc, (lhs_t, rhs_t), &a, &b, &got, round, ACC_BOUND);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_half_work_product_is_the_lower_triangle_of_the_full_one_and_bit_symmetric() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut cache = HashMap::new();
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (size, k) in [(5, 9), (33, 40), (70, 33), (130, 65)] {
        for lanes in [GemmLanes::Vec4Tails, GemmLanes::Scalar] {
            for &(rows, cols) in backend.gemm_tiles(GemmUnit::Fma).iter().filter(|(r, c)| r == c) {
                // `x^T x` of a `k x size` matrix: the left operand is its transpose, the right one it itself.
                let x = stored(&mut rng, k, size, up(size) + 4, 8);
                let spec = GemmSpec::new(rows, cols, true, false, GemmUnit::Fma).with_lanes(lanes);
                let full = launch_with(backend, &mut cache, &spec, (size, size, k), k, 1, &Extra { tri: None, strides: None }, &x, &x);
                let half = launch_with(backend, &mut cache, &spec.with_half(), (size, size, k), k, 1, &Extra { tri: None, strides: None }, &x, &x);
                for i in 0..size {
                    for j in 0..size {
                        assert_eq!(half[i * size + j].to_bits(), half[j * size + i].to_bits(), "{rows}x{cols} {lanes:?} size {size}: ({i}, {j}) is not symmetric");
                        let low = full[i.max(j) * size + i.min(j)];
                        assert_eq!(half[i * size + j].to_bits(), low.to_bits(), "{rows}x{cols} {lanes:?} size {size}: ({i}, {j}) differs from the full product");
                    }
                }
            }
        }
    }
}

/// A triangular operand: the entries the product reads are the matrix's, the ones the kernel is promised to skip are NaN.
#[test]
fn a_triangular_operand_cuts_the_range_of_k_and_never_reads_past_it() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut cache = HashMap::new();
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let (m, n, k) = (150usize, 140usize, 150usize);
    for &(rows, cols) in backend.gemm_tiles(GemmUnit::Fma) {
        let (bm, bn) = (rows as usize, cols as usize);
        for (lhs_t, rhs_t) in ORIENTATIONS {
            for code in 1..=4u32 {
                let (a_rows, a_cols) = if lhs_t { (k, m) } else { (m, k) };
                let (b_rows, b_cols) = if rhs_t { (n, k) } else { (k, n) };
                let mut a = stored(&mut rng, a_rows, a_cols, up(a_cols), 4);
                let mut b = stored(&mut rng, b_rows, b_cols, up(b_cols) + 4, 8);
                // The logical element (i, q) of A and (q, j) of B.
                let a_at = |i: usize, q: usize| if lhs_t { a.off + q * a.ld + i } else { a.off + i * a.ld + q };
                let b_at = |q: usize, j: usize| if rhs_t { b.off + j * b.ld + q } else { b.off + q * b.ld + j };
                let mut edits = Vec::new();
                for q in 0..k {
                    for i in 0..m {
                        let (zero, skipped) = match code {
                            1 => (q > i, q >= (i / bm + 1) * bm),
                            2 => (q < i, q < (i / bm) * bm),
                            _ => (false, false),
                        };
                        if code <= 2 && (zero || skipped) {
                            edits.push((true, a_at(i, q), if skipped { f32::NAN } else { 0.0 }));
                        }
                    }
                    for j in 0..n {
                        let (zero, skipped) = match code {
                            3 => (q < j, q < (j / bn) * bn),
                            4 => (q > j, q >= (j / bn + 1) * bn),
                            _ => (false, false),
                        };
                        if code >= 3 && (zero || skipped) {
                            edits.push((false, b_at(q, j), if skipped { f32::NAN } else { 0.0 }));
                        }
                    }
                }
                // The reference sees zeros where the kernel is promised not to read.
                let (mut ref_a, mut ref_b) = (a.clone(), b.clone());
                for (left, at, value) in edits {
                    let (store, reference) = if left { (&mut a, &mut ref_a) } else { (&mut b, &mut ref_b) };
                    store.data[at] = value;
                    reference.data[at] = 0.0;
                }
                let spec = GemmSpec::new(rows, cols, lhs_t, rhs_t, GemmUnit::Fma).with_lanes(GemmLanes::Vec4Tails).with_tri(true);
                let got = launch_with(backend, &mut cache, &spec, (m, n, k), k, 1, &Extra { tri: Some(code), strides: None }, &a, &b);
                close(&format!("{rows}x{cols} lhs_t={lhs_t} rhs_t={rhs_t} tri={code}"), (m, n, k), k, (lhs_t, rhs_t), &ref_a, &ref_b, &got, exact, ACC_BOUND);
            }
        }
    }
}

#[test]
fn a_batch_of_products_is_each_product_alone() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut cache = HashMap::new();
    let mut rng = Rng(0x0F1E_2D3C_4B5A_6978);
    let (m, n, k, batches) = (37usize, 41usize, 29usize, 3usize);
    for &(rows, cols) in &backend.gemm_tiles(GemmUnit::Fma)[..2] {
        for (lhs_t, rhs_t) in ORIENTATIONS {
            for (share_a, share_b) in [(false, false), (true, false), (false, true)] {
                let (a_rows, a_cols) = if lhs_t { (k, m) } else { (m, k) };
                let (b_rows, b_cols) = if rhs_t { (n, k) } else { (k, n) };
                let (a_ld, b_ld) = (up(a_cols) + 4, up(b_cols));
                let (a_size, b_size) = (a_rows * a_ld, b_rows * b_ld);
                let (sa, sb) = (if share_a { 0 } else { a_size + 4 }, if share_b { 0 } else { b_size + 4 });
                let mut a = stored(&mut rng, 0, 0, a_ld, 8);
                let mut b = stored(&mut rng, 0, 0, b_ld, 4);
                let mut singles = Vec::new();
                for z in 0..batches {
                    let one_a = stored(&mut rng, a_rows, a_cols, a_ld, 8);
                    let one_b = stored(&mut rng, b_rows, b_cols, b_ld, 4);
                    if z == 0 || sa != 0 {
                        a.data.resize(8 + z * sa + one_a.data.len() - 8, f32::NAN);
                        a.data[8 + z * sa..8 + z * sa + one_a.data.len() - 8].copy_from_slice(&one_a.data[8..]);
                    }
                    if z == 0 || sb != 0 {
                        b.data.resize(4 + z * sb + one_b.data.len() - 4, f32::NAN);
                        b.data[4 + z * sb..4 + z * sb + one_b.data.len() - 4].copy_from_slice(&one_b.data[4..]);
                    }
                    singles.push((if sa == 0 { a.clone() } else { one_a }, if sb == 0 { b.clone() } else { one_b }));
                }
                let spec = GemmSpec::new(rows, cols, lhs_t, rhs_t, GemmUnit::Fma).with_lanes(GemmLanes::Vec4Tails).with_batched();
                let got = launch_with(backend, &mut cache, &spec, (m, n, k), k, batches, &Extra { tri: None, strides: Some((sa, sb)) }, &a, &b);
                for (z, (one_a, one_b)) in singles.iter().enumerate() {
                    close(&format!("{rows}x{cols} lhs_t={lhs_t} rhs_t={rhs_t} batch {z} shares {share_a} {share_b}"), (m, n, k), k, (lhs_t, rhs_t), one_a, one_b, &got[z * m * n..(z + 1) * m * n], exact, ACC_BOUND);
                }
            }
        }
    }
}

#[test]
fn a_half_output_is_the_rounded_f32_product() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut rng = Rng(0xA5A5_5A5A_1357_9BDF);
    let (m, n, k) = (45usize, 38usize, 50usize);
    for (unit, out, round) in [(GemmUnit::Fma, GemmOut::F16, exact as fn(f32) -> f32), (GemmUnit::Fma, GemmOut::Bf16, exact)] {
        let a = stored(&mut rng, m, k, up(k) + 4, 8);
        let b = stored(&mut rng, k, n, up(n), 4);
        let spec = GemmSpec::new(64, 64, false, false, unit).with_lanes(GemmLanes::Vec4Tails).with_out(out);
        let raw = kernel(backend, &spec);
        let max = u64::MAX;
        let a_buf = backend.alloc_filled(&bytes(&a.data), max).unwrap();
        let b_buf = backend.alloc_filled(&bytes(&b.data), max).unwrap();
        let c_buf = backend.create_buffer((m * n * 2) as u64, BufferUsage::STORAGE, false).unwrap();
        let words: Vec<u8> = [m, n, k, k, a.ld, b.ld, a.off, b.off].iter().flat_map(|&w| (w as u32).to_le_bytes()).collect();
        let args = [RawArg::write(&c_buf, c_buf.size()), RawArg::read(&a_buf, a_buf.size()), RawArg::read(&b_buf, b_buf.size()), RawArg::Uniform(&words)];
        backend.record_launch(&raw, Dispatch::Direct([1, 1, 1]), [64, 64, 1], &args).unwrap();
        backend.sync(Duration::ZERO).unwrap();
        let mut bits = vec![MaybeUninit::<u8>::uninit(); m * n * 2];
        backend.read_into(&c_buf, &mut bits, false, Duration::ZERO).unwrap();
        // SAFETY: `read_into` filled every byte.
        let bits: Vec<u16> = bits.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(c.map(|byte| unsafe { byte.assume_init() }))).collect();
        for i in 0..m {
            for j in 0..n {
                let (want, mag) = product(i, j, 0..k, false, false, &a, &b, round);
                let value = if out == GemmOut::F16 { f64::from(luma_core::hal::verify::f16_to_f32(bits[i * n + j])) } else { f64::from(luma_core::hal::verify::bf16_to_f32(bits[i * n + j])) };
                let eps = if out == GemmOut::F16 { 4.9e-4 } else { 3.91e-3 };
                assert!((value - want).abs() <= ACC_BOUND * mag + eps * want.abs() * 1.01 + 3e-8, "{out:?} ({i}, {j}): {value} against {want}");
            }
        }
    }
}

/// The classes of IEEE specials: a subnormal times an infinity is an infinity, zero times infinity a NaN, and a NaN spreads. The units
/// flush a subnormal operand, so the kernel stages it as the smallest normal of its sign (never as zero, which would make a NaN of the first).
#[test]
fn subnormals_infinities_and_nans_propagate_as_in_ieee() {
    let Some(backend) = backend() else { return };
    let backend = &*backend;
    let mut cache = HashMap::new();
    let (m, n, k) = (8usize, 8usize, 8usize);
    let (rows, cols) = backend.gemm_tiles(GemmUnit::Fma)[0];
    let spec = GemmSpec::new(rows, cols, false, false, GemmUnit::Fma).with_lanes(GemmLanes::Scalar);
    let mut a = Stored { data: vec![1.0; m * k], ld: k, off: 0 };
    let mut b = Stored { data: vec![1.0; k * n], ld: n, off: 0 };
    // Row 0: a subnormal against an infinity (column 0); row 1: zero against it; row 2: a NaN; row 3: an infinity against a zero (column 1);
    // row 4: a subnormal against 1e30 (column 3) with nothing else in the sum.
    a.data[0] = 1.0e-40;
    a.data[k] = 0.0;
    a.data[2 * k] = f32::NAN;
    a.data[3 * k] = f32::INFINITY;
    a.data[4 * k..5 * k].fill(0.0);
    a.data[4 * k] = 1.0e-40;
    b.data[0] = f32::INFINITY;
    b.data[1] = 0.0;
    b.data[3] = 1.0e30;
    a.data[5 * k..6 * k].fill(0.0);
    a.data[5 * k + 1] = 1.0e30;
    b.data[n + 4] = 1.0e-40;
    let got = launch(backend, &mut cache, &spec, (m, n, k), k, &a, &b);
    assert!(got[5 * n + 4] > 0.0 && got[5 * n + 4] < 1.0e-7);
    assert!(got[4 * n + 3] > 0.0 && got[4 * n + 3] < 1.0e-7, "a subnormal operand is neither lost nor grown past the smallest normal");
    assert_eq!(got[0], f32::INFINITY, "a subnormal times an infinity");
    assert!(got[n].is_nan(), "zero times an infinity");
    assert!(got[2 * n].is_nan() && got[2 * n + 5].is_nan(), "a NaN spreads along its row");
    assert!(got[3 * n + 1].is_nan(), "an infinity times zero");
}
