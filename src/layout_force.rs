//! `LUMA_FORCE` alternatives of the layout decisions (wave 5b-4, K6): the reduce, scan, scatter, convolution and banded-solve
//! thresholds that choose between kernel layouts. Each class moves one decision to the alternative it names, so that the replay
//! (`tools/w5k6.py`, `examples/w5k6_rows.rs`) times every alternative of a row with the same binary. `None` is the decision's own
//! choice. A value that a kernel cannot run (a short-line tile wider than workgroup memory) is clamped by the site that reads it.

/// How a blocked strided pass walks its lines (`scan-strided`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum StridedForce {
    /// One invocation walks a whole line (the `Seq` scan, an unblocked `Fold`).
    Seq,
    /// Blocks of this many cells (clamped to the line).
    Block(u32),
}

/// The forced layout alternatives; see [`LayoutForce::apply`] for the classes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) struct LayoutForce {
    /// Longest contiguous line of the short-line scan (`SHORT_LINE`, 255).
    pub(crate) scan_short: Option<u32>,
    /// Fewest lines of the subgroup-per-line scan, unscaled (`WARP_MIN_LINES`, scaled to the device).
    pub(crate) scan_warp: Option<u32>,
    /// Whether the decoupled look-back scan may run (it also needs the device's ordering of memory).
    pub(crate) scan_lookback: Option<bool>,
    /// Elements of a line from which the look-back scan computes a pending operand in its own kernel (`LOOKBACK_FUSED_FROM`, 2^20).
    pub(crate) scan_lookback_fused: Option<u32>,
    /// The walk of a strided line.
    pub(crate) scan_strided: Option<StridedForce>,
    /// Invocations of a workgroup of the short-line pass (32 or 64).
    pub(crate) scan_rows: Option<u32>,
    /// Longest contiguous line a reduction handles a group of lines per workgroup (`SHORT_LINE`).
    pub(crate) reduce_short: Option<u32>,
    /// Workgroups of a private atomic scatter, unscaled (`PRIVATE_GROUPS`).
    pub(crate) private_groups: Option<u32>,
    /// `PRIVATE_RATIO`: elements per bin from which a private scatter is worth its merge.
    pub(crate) scatter_ratio: Option<u32>,
    /// Longest line the line-sort kernel takes (`segsort::max_line`: 2048 on a GPU, 256 on the CPU; 0: the radix route only).
    pub(crate) sort_lines: Option<u32>,
    /// Shortest filter that takes the FFT (`FIR_FFT_MIN`).
    pub(crate) fir_fft: Option<u32>,
    /// Batch from which blocks of taps beat one FFT a signal (`FIR_FFT_MAX_BATCH`).
    pub(crate) fir_batch: Option<u32>,
    /// `Some(true)`: the overlap-save blocks of an FFT convolution wherever a block size exists; `Some(false)`: one transform.
    pub(crate) fft_blocked: Option<bool>,
    /// `Some(true)`: a banded solve runs the line solver wherever it can; `Some(false)`: the dense solve.
    pub(crate) banded_solve: Option<bool>,
    /// `Some(true)`: a banded product is a sum of shifts wherever the terms fit one kernel; `Some(false)`: the GEMM.
    pub(crate) banded_shifts: Option<bool>,
    /// `Some(true)`: a store over host-resident inputs the host may run runs on the host (the aux CPU context); `Some(false)`: on the device. The
    /// numerics and budget refusals still hold (K9, `placement`).
    pub(crate) place_host: Option<bool>,
    /// `Some(true)`: every store output the pager can recompute is evicted by recomputing it, whatever its size or cost; `Some(false)`: by reading it
    /// back (K9, `lineage`).
    pub(crate) lineage_recompute: Option<bool>,
    /// Dispatches up to which a submit is held back while the GPU is busy (`SUBMIT_HOLD`, 16; K11).
    pub(crate) submit_hold: Option<u32>,
}

impl LayoutForce {
    pub(crate) const NONE: LayoutForce = LayoutForce {
        scan_short: None,
        scan_warp: None,
        scan_lookback: None,
        scan_lookback_fused: None,
        scan_strided: None,
        scan_rows: None,
        reduce_short: None,
        private_groups: None,
        scatter_ratio: None,
        sort_lines: None,
        fir_fft: None,
        fir_batch: None,
        fft_blocked: None,
        banded_solve: None,
        banded_shifts: None,
        place_host: None,
        lineage_recompute: None,
        submit_hold: None,
    };

    /// Applies one `class:alternative` of `LUMA_FORCE`. `None`: not a class of this module. The classes:
    /// - `scan-short:<n>` (longest contiguous line of the short-line scan), `scan-warp:<lines>|off` (fewest lines of the subgroup scan),
    ///   `scan-lookback:on|off`, `scan-lookback-fused:<n>`, `scan-strided:seq|<cells>`, `scan-rows:32|64`;
    /// - `reduce-short:<n>` (longest contiguous line a reduction handles a group of lines per workgroup);
    /// - `private-groups:<n>`, `scatter-ratio:<n>`, `sort-lines:<n>`;
    /// - `fir-fft:<k>`, `fir-batch:<b>`, `fft:single|blocked`;
    /// - `banded-solve:line|dense`, `banded-matmul:shifts|dense`;
    /// - `place:host|device`, `lineage:recompute|transfer` (K9), `submit-hold:<n>` (K11).
    ///
    /// Every class takes `auto` for the decision's own choice.
    pub(crate) fn apply(&mut self, class: &str, alternative: &str) -> Option<Result<(), String>> {
        let auto = alternative == "auto";
        let bad = |what: &str| Err(format!("LUMA_FORCE: `{class}:{alternative}` is not {what}"));
        // A count: `auto` clears it, a positive number sets it.
        let count = |slot: &mut Option<u32>, positive: bool| -> Result<(), String> {
            if auto {
                *slot = None;
                return Ok(());
            }
            match alternative.parse::<u32>() {
                Ok(n) if n > 0 || !positive => {
                    *slot = Some(n);
                    Ok(())
                }
                _ => Err(format!("LUMA_FORCE: `{class}:{alternative}` is not `auto` or a {}number", if positive { "positive " } else { "" })),
            }
        };
        let choice = |slot: &mut Option<bool>, yes: &str, no: &str| -> Result<(), String> {
            *slot = match alternative {
                "auto" => None,
                a if a == yes => Some(true),
                a if a == no => Some(false),
                _ => return Err(format!("LUMA_FORCE: `{class}:{alternative}` is not `auto`, `{yes}` or `{no}`")),
            };
            Ok(())
        };
        Some(match class {
            "scan-short" => count(&mut self.scan_short, false),
            "scan-warp" if alternative == "off" => {
                self.scan_warp = Some(u32::MAX);
                Ok(())
            }
            "scan-warp" => count(&mut self.scan_warp, false),
            "scan-lookback" => choice(&mut self.scan_lookback, "on", "off"),
            "scan-lookback-fused" => count(&mut self.scan_lookback_fused, false),
            "scan-strided" => match alternative {
                "auto" => {
                    self.scan_strided = None;
                    Ok(())
                }
                "seq" => {
                    self.scan_strided = Some(StridedForce::Seq);
                    Ok(())
                }
                cells => match cells.parse::<u32>() {
                    Ok(n) if n > 0 => {
                        self.scan_strided = Some(StridedForce::Block(n));
                        Ok(())
                    }
                    _ => bad("`auto`, `seq` or a number of cells"),
                },
            },
            "scan-rows" => match alternative {
                "auto" | "32" | "64" => {
                    self.scan_rows = alternative.parse().ok();
                    Ok(())
                }
                _ => bad("`auto`, `32` or `64`"),
            },
            "reduce-short" => count(&mut self.reduce_short, false),
            "private-groups" => count(&mut self.private_groups, true),
            "scatter-ratio" => count(&mut self.scatter_ratio, true),
            "sort-lines" => count(&mut self.sort_lines, false),
            "fir-fft" => count(&mut self.fir_fft, false),
            "fir-batch" => count(&mut self.fir_batch, false),
            "fft" => choice(&mut self.fft_blocked, "blocked", "single"),
            "banded-solve" => choice(&mut self.banded_solve, "line", "dense"),
            "banded-matmul" => choice(&mut self.banded_shifts, "shifts", "dense"),
            "place" => choice(&mut self.place_host, "host", "device"),
            "lineage" => choice(&mut self.lineage_recompute, "recompute", "transfer"),
            "submit-hold" => count(&mut self.submit_hold, false),
            _ => return None,
        })
    }
}

/// The class names [`LayoutForce::apply`] knows, for the error text of `LUMA_FORCE`.
pub(crate) const CLASSES: &str = "scan-short:<n>, scan-warp:<lines>|off, scan-lookback:on|off, scan-lookback-fused:<n>, scan-strided:seq|<cells>, scan-rows:32|64, reduce-short:<n>, private-groups:<n>, scatter-ratio:<n>, sort-lines:<n>, fir-fft:<k>, fir-batch:<b>, fft:single|blocked, banded-solve:line|dense, banded-matmul:shifts|dense, place:host|device, lineage:recompute|transfer, submit-hold:<n> (auto for each)";

#[cfg(test)]
mod tests {
    use super::{LayoutForce, StridedForce};

    #[test]
    fn classes_set_their_decision_and_auto_clears_it() {
        let mut force = LayoutForce::NONE;
        for (class, alternative) in [("scan-short", "64"), ("scan-warp", "off"), ("scan-strided", "seq"), ("fft", "blocked"), ("banded-matmul", "dense"), ("scan-rows", "32"), ("place", "host"), ("lineage", "transfer"), ("submit-hold", "0")] {
            force.apply(class, alternative).expect("a class of this module").expect("a valid alternative");
        }
        assert_eq!((force.scan_short, force.scan_warp, force.scan_strided), (Some(64), Some(u32::MAX), Some(StridedForce::Seq)));
        assert_eq!((force.fft_blocked, force.banded_shifts, force.scan_rows), (Some(true), Some(false), Some(32)));
        assert_eq!((force.place_host, force.lineage_recompute, force.submit_hold), (Some(true), Some(false), Some(0)));
        force.apply("scan-strided", "128").unwrap().unwrap();
        assert_eq!(force.scan_strided, Some(StridedForce::Block(128)));
        for class in ["scan-short", "scan-warp", "scan-strided", "fft", "banded-matmul", "scan-rows", "place", "lineage", "submit-hold"] {
            force.apply(class, "auto").unwrap().unwrap();
        }
        assert_eq!(force, LayoutForce::NONE);
    }

    #[test]
    fn unknown_classes_pass_through_and_bad_values_are_errors() {
        let mut force = LayoutForce::NONE;
        assert!(force.apply("gemm-tile", "64x64").is_none());
        assert!(force.apply("scan-rows", "48").unwrap().is_err());
        assert!(force.apply("scan-short", "many").unwrap().is_err());
        assert!(force.apply("private-groups", "0").unwrap().is_err());
        assert!(force.apply("fft", "both").unwrap().is_err());
    }
}
