//! What a matrix-product kernel is made of: the tile menus and the checks that decide which [`GemmSpec`]s the generator takes.

use luma_core::{GemmLanes, GemmOut, GemmSpec, GemmUnit};

/// Output tiles (rows, columns) of the exact `f32` units, largest first; four SIMD-groups of 32 threads each.
pub const TILES_F32: &[(u32, u32)] = &[(64, 64), (64, 32), (32, 64), (32, 32)];

/// Output tiles of the half-operand units.
pub const TILES_HALF: &[(u32, u32)] = &[(64, 64), (64, 32), (32, 64)];

/// Threads of a threadgroup: four SIMD-groups.
pub const THREADS: u32 = 128;

/// The matrix element type a buffer or a staged tile holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F32,
    F16,
    Bf16,
}

impl Elem {
    /// The MSL name of the type.
    pub fn msl(self) -> &'static str {
        match self {
            Elem::F32 => "float",
            Elem::F16 => "half",
            Elem::Bf16 => "bfloat",
        }
    }

    /// Whether the type needs `bfloat` (MSL 3.1, Apple GPU family 8 and later).
    pub fn is_bf16(self) -> bool {
        self == Elem::Bf16
    }
}

/// A validated [`GemmSpec`] with the derived shape of its kernel.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub spec: GemmSpec,
    pub bm: u32,
    pub bn: u32,
    /// Elements of K staged per step.
    pub bk: u32,
    /// SIMD-groups along the rows and the columns of the tile.
    pub sg_rows: u32,
    pub sg_cols: u32,
    /// The element type of the operand buffers.
    pub global: Elem,
    /// The element type the tiles are staged (and multiplied) in.
    pub stage: Elem,
    /// The element type of the output buffer.
    pub out: Elem,
}

impl Config {
    /// The kernel shape of `spec`, `None` for a spec this generator does not take.
    pub fn of(spec: &GemmSpec) -> Option<Config> {
        let (global, stage, tiles, bk) = match spec.unit {
            GemmUnit::Fma => (Elem::F32, Elem::F32, TILES_F32, if (spec.rows, spec.cols) == (32, 32) { 32 } else { 16 }),
            GemmUnit::F16 => (Elem::F16, Elem::F16, TILES_HALF, 32),
            GemmUnit::Bf16 => (Elem::Bf16, Elem::Bf16, TILES_HALF, 32),
            GemmUnit::F16Operands => (Elem::F32, Elem::F16, TILES_HALF, 32),
            GemmUnit::Bf16Operands => (Elem::F32, Elem::Bf16, TILES_HALF, 32),
            _ => return None,
        };
        if !tiles.contains(&(spec.rows, spec.cols)) {
            return None;
        }
        let fma = spec.unit == GemmUnit::Fma;
        if (spec.batched && (!fma || spec.half || spec.hook.is_some()))
            || (spec.half && (!fma || spec.rows != spec.cols || spec.out != GemmOut::F32 || spec.hook.is_some() || spec.tri))
            || (spec.hook.is_some() && (!fma || spec.out != GemmOut::F32))
        {
            return None;
        }
        let out = match spec.out {
            GemmOut::F32 => Elem::F32,
            GemmOut::F16 => Elem::F16,
            GemmOut::Bf16 => Elem::Bf16,
            #[allow(unreachable_patterns, reason = "GemmOut is non_exhaustive")]
            _ => return None,
        };
        let (sg_rows, sg_cols) = match spec.rows.cmp(&spec.cols) {
            std::cmp::Ordering::Greater => (4, 1),
            std::cmp::Ordering::Less => (1, 4),
            std::cmp::Ordering::Equal => (2, 2),
        };
        Some(Config { spec: *spec, bm: spec.rows, bn: spec.cols, bk, sg_rows, sg_cols, global, stage, out })
    }

    /// Whether the kernel needs `bfloat`.
    pub fn needs_bf16(&self) -> bool {
        self.global.is_bf16() || self.stage.is_bf16() || self.out.is_bf16()
    }

    /// Elements a thread copies per vector load: four, or one on the scalar lanes.
    pub fn width(&self) -> u32 {
        if self.spec.lanes == GemmLanes::Scalar { 1 } else { 4 }
    }

    /// Fragments (8 x 8) a SIMD-group covers along the rows and the columns of the tile.
    pub fn frags(&self) -> (u32, u32) {
        (self.bm / self.sg_rows / 8, self.bn / self.sg_cols / 8)
    }

    /// Words of the uniform every launch of the kernel passes at least.
    pub fn uniform_words(&self) -> u32 {
        if self.spec.hook.is_some() {
            12
        } else if self.spec.batched {
            11
        } else if self.spec.tri {
            9
        } else {
            8
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menus_hold_to_the_staging_budget() {
        for unit in [GemmUnit::Fma, GemmUnit::F16, GemmUnit::Bf16, GemmUnit::F16Operands, GemmUnit::Bf16Operands] {
            let tiles = if unit == GemmUnit::Fma { TILES_F32 } else { TILES_HALF };
            for &(rows, cols) in tiles {
                let config = Config::of(&GemmSpec::new(rows, cols, false, false, unit)).expect("a tile of the menu");
                let bytes = (config.bm + config.bn) * config.bk * if unit == GemmUnit::Fma { 4 } else { 2 };
                assert!(bytes <= 8192, "{unit:?} {rows}x{cols}: {bytes} bytes");
                let (fm, fn_) = config.frags();
                assert_eq!(fm * 8 * config.sg_rows, rows);
                assert_eq!(fn_ * 8 * config.sg_cols, cols);
            }
        }
    }

    #[test]
    fn what_the_generator_does_not_take_is_refused() {
        let plain = GemmSpec::new(64, 64, false, false, GemmUnit::Fma);
        assert!(Config::of(&plain).is_some());
        assert!(Config::of(&GemmSpec::new(128, 128, false, false, GemmUnit::Fma)).is_none());
        assert!(Config::of(&GemmSpec::new(64, 64, false, false, GemmUnit::Tf32)).is_none());
        assert!(Config::of(&GemmSpec::new(64, 32, false, false, GemmUnit::Fma).with_half()).is_none());
        assert!(Config::of(&GemmSpec::new(64, 64, false, false, GemmUnit::F16).with_batched()).is_none());
        assert!(Config::of(&plain.with_half().with_batched()).is_none());
    }
}
