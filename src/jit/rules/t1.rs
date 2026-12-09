//! Tier 1 for comprehensions: the rules that rewrite one form when it is made (07 §3.1), from nothing but the form.
//!
//! The table is empty in production in this part: rules 1, 3, 5 and 12 of 07 §3.2 are R4's. What is here is the hook and its
//! safety net: a rewrite is taken only if the new form is well formed and lowerable, keeps the result type and the output shape,
//! and reads nothing the old one did not (a debug assertion).

use std::panic::Location;

use super::registry::{RuleInfo, Rid};
use super::registry::RuleId;
#[cfg(debug_assertions)]
use super::scope::same_src;
use crate::context::Context;
use crate::jit::comprehension::lower::{lowers, output_dims};
#[cfg(debug_assertions)]
use crate::jit::comprehension::DimKind;
use crate::jit::comprehension::{Comprehension, OpTag, Origin};
#[cfg(debug_assertions)]
use crate::jit::Src;
use crate::numerics::Numerics;
use crate::profile::{Decision, DecisionSite, Verdict};

/// A rule of tier 1 for comprehensions: a pure function of one form (its maps, body and combiner), no walk of the node graph.
/// `inline_sources` of R1 is the way to see through views.
pub(crate) struct T1Rule {
    pub(crate) info: &'static RuleInfo,
    pub(crate) apply: fn(&Comprehension, &Numerics) -> Option<Comprehension>,
}

/// The rules of the library: the index algebra of W3-R4R5 (rules 1, 3, 11, 5, 6a; 6b changes the output shape and is called by
/// `diag`; 12 waits for W3-U4).
pub(crate) static T1_RULES: &[T1Rule] = &super::index::INDEX_RULES;

/// Rounds of the hook, as many as `create` makes.
const ROUNDS: usize = 4;

/// The form after the rules of [`T1_RULES`] that the context allows, at most [`ROUNDS`] rewrites. With no rule allowed (always, in
/// this part) this is one load and a branch.
#[inline]
#[track_caller]
pub(crate) fn t1(form: Comprehension, ctx: &Context) -> Comprehension {
    // The rules of the library match a form of two operands (a product) or a reduce dim of one element: nothing else pays for the loop.
    if !ctx.jit().rules.t1_now() || (form.inputs.len() != 2 && !form.space.iter().any(|dim| dim.extent == 1 && dim.is_reduce())) {
        return form;
    }
    run(form, ctx, T1_RULES, ctx.numerics_ref(), Location::caller())
}

/// [`t1`] over the rules `rules` (the engine's tests give their own).
pub(super) fn run(mut form: Comprehension, ctx: &Context, rules: &[T1Rule], numerics: &Numerics, location: &'static Location<'static>) -> Comprehension {
    for _ in 0..ROUNDS {
        let Some((rule, new)) = first(&form, rules, numerics, ctx, location) else { break };
        check_rewrite(&form, &new);
        form = new;
        form.origin = Origin::Rewritten(rule.info.id);
    }
    form
}

/// Whether the product `origin` made runs in TF32: asked for, or by the numerics on a device with tensor cores. A rule that replaces such a
/// product by `f32` arithmetic would change its result by the rounding of the operands, and then whether the rule fires (the site's mode, an
/// `explain` that keeps products unforced) would change the answer: the product keeps its kernel.
pub(crate) fn runs_in_tf32(origin: &Origin, ctx: &Context) -> bool {
    match origin {
        Origin::Api(OpTag::Matmul { tf32: Some(request) }) => *request,
        Origin::Api(OpTag::Matmul { tf32: None }) => ctx.numerics().tf32_matmul() && ctx.caps().contains(crate::caps::Caps::TF32),
        _ => false,
    }
}

/// The first rule that makes a valid, lowerable form, in table order; the ones that made an invalid one are noted.
fn first<'a>(form: &Comprehension, rules: &'a [T1Rule], numerics: &Numerics, ctx: &Context, location: &'static Location<'static>) -> Option<(&'a T1Rule, Comprehension)> {
    let mut rejected: Vec<(&'static str, &'static str)> = Vec::new();
    let mut found = None;
    for rule in rules {
        if !rule.info.allowed(numerics) {
            continue;
        }
        if rule.info.id == RuleId(Rid::ContractK1 as u16) && runs_in_tf32(&form.origin, ctx) {
            continue;
        }
        let Some(mut new) = (rule.apply)(form, numerics) else { continue };
        new.origin = Origin::Rewritten(rule.info.id);
        if new.validate().is_err() {
            debug_assert!(false, "{}: a rewrite made an invalid form: {:?}", rule.info.name, new.validate());
            rejected.push((rule.info.name, "invalid"));
        } else if !lowers(&new) {
            rejected.push((rule.info.name, "not lowerable"));
        } else {
            found = Some((rule, new));
            break;
        }
    }
    if found.is_none() && ctx.jit().explaining() {
        shadow(form, rules, numerics, ctx, location);
    }
    if ctx.jit().recording_decisions() && (found.is_some() || !rejected.is_empty()) {
        let chosen = found.as_ref().map_or("none", |(rule, _)| rule.info.name);
        let mut decision = Decision::new("comprehension", location, DecisionSite::Rewrite, chosen);
        for (name, why) in rejected {
            decision = decision.candidate(name, Verdict::Rejected(why));
        }
        ctx.jit().note_decision(decision);
    }
    found
}

/// The recording-only shadow pass of `explain`: the first rule the numerics policy forbids that matches `form` is not applied, but
/// logged as a hint with the speed-up it would give (the estimate of the form before over after).
#[cold]
#[inline(never)]
fn shadow(form: &Comprehension, rules: &[T1Rule], numerics: &Numerics, ctx: &Context, location: &'static Location<'static>) {
    let models = super::measure::Models::of(ctx);
    for rule in rules {
        if rule.info.allowed(numerics) {
            continue;
        }
        let Some(new) = (rule.apply)(form, numerics) else { continue };
        if new.validate().is_err() || !lowers(&new) {
            continue;
        }
        let (before, after) = (super::measure::estimate(form, &models), super::measure::estimate(&new, &models));
        if after <= 0.0 || before <= after {
            continue;
        }
        let decision = Decision::new("comprehension", location, DecisionSite::Rewrite, "none")
            .candidate(rule.info.name, Verdict::Rejected("numerics"))
            .estimate(before)
            .hint(luma_core::Hint::ForbiddenRewrite { rule: rule.info.name, class: super::t2::rule_class(rule.info.class), factor: before / after });
        ctx.jit().note_decision(decision);
        return;
    }
}

/// A rewrite never changes the result type or the output shape, and never reads a source the original did not (so no new reader
/// has to be registered). Debug builds assert both.
pub(super) fn check_rewrite(old: &Comprehension, new: &Comprehension) {
    debug_assert_eq!(old.ty, new.ty, "a rewrite changed the result type");
    debug_assert_eq!(output_dims(old), output_dims(new), "a rewrite changed the output shape");
    #[cfg(debug_assertions)]
    {
        let sources = |form: &Comprehension| -> Vec<Src> {
            let mut all: Vec<Src> = form.inputs.iter().map(|access| access.src.clone()).collect();
            all.extend(form.inputs.iter().filter_map(|access| access.indirect.as_ref().map(|indirect| indirect.index.clone())));
            all.extend(form.space.iter().filter_map(|dim| match &dim.kind {
                DimKind::Segmented { offsets, .. } => Some((**offsets).clone()),
                _ => None,
            }));
            all
        };
        let mut had = sources(old);
        // An expression the old form read is looked through: what it reads is read by the new one (a view composed into a map,
        // rule 1; the vector of a `diag_matrix`, rule 6a).
        let mut at = 0;
        while at < had.len() && had.len() < 64 {
            if let Src::Node(node) = &had[at]
                && node.is_pending()
                && node.deferred_value().is_none()
                && let Some(operands) = node.operands()
            {
                had.extend(operands.into_iter().filter(|src| !matches!(src, Src::Scalar(_))));
            }
            at += 1;
        }
        for src in sources(new) {
            debug_assert!(had.iter().any(|have| same_src(have, &src)), "a rewrite reads a source the original did not");
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = (old, new);
}

/// The id a rule of the tests gets (see [`RuleId::TEST_BASE`]).
#[cfg(test)]
pub(crate) fn test_id(n: u16) -> RuleId {
    RuleId(RuleId::TEST_BASE + n)
}
