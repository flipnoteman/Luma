//! `LUMA_FORCE` alternatives of the fusion-cut decisions (wave 5b-5, K4): whether a pending expression that a shift, a view, a
//! skinny product or several expressions read is computed again by each reader or evaluated first and read as a buffer, and the
//! constants those rules compare with. Each class moves one decision to the alternative it names, so that the replay
//! (`tools/w5k4.py`, `examples/w5k4_rows.rs`) times every alternative of a row with the same binary. `None` is the decision's own
//! choice. An alternative that is not a valid plan (a recomputed expression above the node limits) is not forced on it.

/// The forced cut alternatives; see [`CutForce::apply`] for the classes. A cut is `Some(true)`: each reader computes the expression itself
/// (it is fused into the readers' kernels), `Some(false)`: the expression is evaluated first and the readers load the buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) struct CutForce {
    /// A shift (of a pending expression) that the stencil staging does not take (JM1, JM2): `recompute:fuse` skips the cost test,
    /// `recompute:store` evaluates the expression whenever it is shifted.
    pub(crate) recompute: Option<bool>,
    /// A view of a pending expression that fits one buffer (`recompute_viewed`).
    pub(crate) view: Option<bool>,
    /// An expression that readers outside the program being flattened read too (JM3, `worth_storing_over`).
    pub(crate) share: Option<bool>,
    /// `MAX_LAZY_READS` (JM2): lazy reads a node accepts however cheap its expression is.
    pub(crate) lazy_reads: Option<u32>,
    /// `ALWAYS_STORED_NODES` (JM3): nodes from which a shared expression is stored whatever the time says.
    pub(crate) always_stored: Option<u32>,
    /// `MAX_AVERAGE_WEIGHT` (JM4): f32 operations an operation of an expression weighs at most, on average.
    pub(crate) avg_weight: Option<u32>,
    /// `INPUT_READ` (IN8): f32 operation units that a skipped read of an input is worth to a branch.
    pub(crate) input_read: Option<u32>,
    /// `SKINNY_EVALUATE_READS` (CT25): tiles that read an operand element from which the operand is evaluated first.
    pub(crate) skinny_evaluate: Option<u32>,
    /// `SKINNY_FUSED_READS` (CT25): tiles from which a fused operand of several buffers makes the skinny kernel decline.
    pub(crate) skinny_fused: Option<u32>,
}

impl CutForce {
    pub(crate) const NONE: CutForce = CutForce {
        recompute: None,
        view: None,
        share: None,
        lazy_reads: None,
        always_stored: None,
        avg_weight: None,
        input_read: None,
        skinny_evaluate: None,
        skinny_fused: None,
    };

    /// Applies one `class:alternative` of `LUMA_FORCE`. `None`: not a class of this module. The classes:
    /// - `recompute:fuse|store`, `view:fuse|store`, `share:fuse|store`: the cut of a shifted read, of a view, of an expression with
    ///   readers outside the program;
    /// - `max-recomputed:<nodes>` (the node limit of a lazily recomputed expression, `Tuning::max_recomputed`, set where the classes are applied),
    ///   `lazy-reads:<n>`, `always-stored:<nodes>`, `avg-weight:<ops>`, `input-read:<units>`: the constants of those rules;
    /// - `skinny-evaluate:<tiles>`, `skinny-fused:<tiles>`: the read counts of the skinny product's operand rule.
    ///
    /// Every class takes `auto` for the decision's own choice.
    pub(crate) fn apply(&mut self, class: &str, alternative: &str) -> Option<Result<(), String>> {
        let auto = alternative == "auto";
        let count = |slot: &mut Option<u32>| -> Result<(), String> {
            if auto {
                *slot = None;
                return Ok(());
            }
            match alternative.parse::<u32>() {
                Ok(n) => {
                    *slot = Some(n);
                    Ok(())
                }
                Err(_) => Err(format!("LUMA_FORCE: `{class}:{alternative}` is not `auto` or a number")),
            }
        };
        let cut = |slot: &mut Option<bool>| -> Result<(), String> {
            *slot = match alternative {
                "auto" => None,
                "fuse" => Some(true),
                "store" => Some(false),
                _ => return Err(format!("LUMA_FORCE: `{class}:{alternative}` is not `auto`, `fuse` or `store`")),
            };
            Ok(())
        };
        Some(match class {
            "recompute" => cut(&mut self.recompute),
            "view" => cut(&mut self.view),
            "share" => cut(&mut self.share),
            "lazy-reads" => count(&mut self.lazy_reads),
            "always-stored" => count(&mut self.always_stored),
            "avg-weight" => count(&mut self.avg_weight),
            "input-read" => count(&mut self.input_read),
            "skinny-evaluate" => count(&mut self.skinny_evaluate),
            "skinny-fused" => count(&mut self.skinny_fused),
            _ => return None,
        })
    }
}

/// The class names [`CutForce::apply`] knows, for the error text of `LUMA_FORCE`.
pub(crate) const CLASSES: &str = "recompute:fuse|store, view:fuse|store, share:fuse|store, max-recomputed:<nodes>, lazy-reads:<n>, always-stored:<nodes>, avg-weight:<ops>, input-read:<units>, skinny-evaluate:<tiles>, skinny-fused:<tiles> (auto for each)";

#[cfg(test)]
mod tests {
    use super::CutForce;

    #[test]
    fn classes_set_their_decision_and_auto_clears_it() {
        let mut force = CutForce::NONE;
        for (class, alternative) in [("recompute", "store"), ("share", "fuse"), ("lazy-reads", "3"), ("skinny-evaluate", "16")] {
            force.apply(class, alternative).expect("a class of this module").expect("a valid alternative");
        }
        assert_eq!((force.recompute, force.share, force.lazy_reads, force.skinny_evaluate), (Some(false), Some(true), Some(3), Some(16)));
        for class in ["recompute", "share", "lazy-reads", "skinny-evaluate"] {
            force.apply(class, "auto").unwrap().unwrap();
        }
        assert_eq!(force, CutForce::NONE);
    }

    #[test]
    fn unknown_classes_pass_through_and_bad_values_are_errors() {
        let mut force = CutForce::NONE;
        assert!(force.apply("gemm-tile", "64x64").is_none());
        assert!(force.apply("recompute", "both").unwrap().is_err());
        assert!(force.apply("lazy-reads", "many").unwrap().is_err());
    }
}
