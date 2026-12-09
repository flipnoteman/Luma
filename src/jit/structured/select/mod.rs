//! `select`: which strategy of a family runs a subject, and `execute`, which runs it.
//!
//! 1. **Override.** `LUMA_STRATEGY=<family>:<id>[,..]` names the one strategy of a family that runs where it fits.
//! 2. **Filter**, in table order: capabilities, numerics, `fits`. The variant gate (below) applies to the strategy that ranks first.
//! 3. **One candidate left:** returned without calling `cost`.
//! 4. **Rank** a block of entries that share a `group` by cost when every member has one, else keep table order. A measured cost
//!    (see `telemetry`) reorders the members of one `BitClass` among the places that class holds, never across classes.
//! 5. The ranking is cached per context (`JitState::selections`); `fits` always runs (it makes the exact parameters).
//! 6. **Background compile and budget.** A non-baseline strategy is not taken while a kernel of its `warm` is compiling or its
//!    family is over `Tuning::variant_budget`: the call falls back **only to a candidate of the same `BitClass`**; with none, it
//!    blocks on the compile (the same call must not return different bits early and late in a process).

use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use super::strategy::{table, FamilyTag, NumClass, Params, Residencies, Strategy, StrategyId, Subject, FAMILY_COUNT};
use crate::context::Context;
use crate::error::LumaError;
use crate::gpu::hash::FxHasher;
use crate::gpu::lock;
use crate::numerics::Numerics;

mod cache;
mod execute;
mod fits;
mod product;
mod selection;
#[cfg(test)]
mod tests;
mod variants;

pub(crate) use cache::{CacheMode, SelState};
#[cfg(test)]
pub(crate) use cache::{cacheable, last_was_hit};
pub(crate) use execute::execute;
#[cfg(test)]
pub(crate) use execute::execute_in;
pub(crate) use fits::first_fit_boundary;
#[cfg(test)]
pub(crate) use fits::first_fit_live;
#[cfg(test)]
pub(crate) use selection::{ranking, select};
pub(crate) use selection::select_in;
pub(crate) use variants::{gate, Variants};

// -- Override --

/// `LUMA_STRATEGY`: the strategy forced per family, parsed once when the context opens.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct StrategyOverride([Option<StrategyId>; FAMILY_COUNT]);

impl StrategyOverride {
    /// `family:id[,family:id...]`; an unknown family or id is an error.
    pub(crate) fn parse(text: &str) -> Result<StrategyOverride, LumaError> {
        let mut forced = StrategyOverride::default();
        for item in text.split(',').map(str::trim).filter(|item| !item.is_empty()) {
            let (family, name) = item.split_once(':').ok_or_else(|| LumaError::InvalidOption(format!("LUMA_STRATEGY: {item:?} is not <family>:<strategy>")))?;
            // `ext:<op>/<strategy>` names a custom op, which the context's registry holds (see `crate::ext`).
            if family.trim() == "ext" {
                continue;
            }
            let family = FamilyTag::parse(family.trim()).ok_or_else(|| LumaError::InvalidOption(format!("LUMA_STRATEGY: unknown family {:?} (known: reduce, sort, scan, scatter, contraction, line_solve, factor, generic)", family.trim())))?;
            if table(family).is_empty() {
                return Err(LumaError::InvalidOption(format!("LUMA_STRATEGY: {}: family not ported (it records its Decision only)", family.name())));
            }
            let id = StrategyId::parse(family, name.trim()).ok_or_else(|| {
                let known: Vec<&str> = table(family).iter().map(|strategy| strategy.name).collect();
                LumaError::InvalidOption(format!("LUMA_STRATEGY: unknown {} strategy {:?} (known: {})", family.name(), name.trim(), known.join(", ")))
            })?;
            forced.0[family.index()] = Some(id);
        }
        Ok(forced)
    }

    #[inline]
    pub(crate) fn of(&self, family: FamilyTag) -> Option<StrategyId> {
        self.0[family.index()]
    }
}

/// Warns once per strategy that a forced strategy did not fit.
pub(super) fn warn_forced(id: StrategyId) {
    static WARNED: Mutex<Vec<StrategyId>> = Mutex::new(Vec::new());
    let mut warned = lock(&WARNED);
    if !warned.contains(&id) {
        warned.push(id);
        log::warn!("luma: LUMA_STRATEGY forces {}:{}, which does not fit this operation; the default selection runs", id.family().name(), id.name());
    }
}

// -- Admission --

/// Why a strategy was left out of a selection (the texts of `Verdict::Rejected`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Skip {
    None,
    Caps,
    Numerics,
    Shape,
    Compiling,
    Budget,
    Declined,
    ForcedNoFit,
    NotForced,
}

impl Skip {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Skip::None => "",
            Skip::Caps => "caps",
            Skip::Numerics => "numerics",
            Skip::Shape => "shape",
            Skip::Compiling => "compiling",
            Skip::Budget => "variant budget",
            Skip::Declined => "declined",
            Skip::ForcedNoFit => "forced strategy does not fit",
            Skip::NotForced => "not the forced strategy",
        }
    }
}

fn numerics_allowed(class: NumClass, policy: &Numerics) -> bool {
    match class {
        NumClass::Exact => true,
        NumClass::Reassociating => policy.reassociate,
        NumClass::Reduced(features) => policy.reduced.contains(features),
    }
}

/// The parameters of `strategy` for `subject` if it applies: capabilities, numerics and `fits`.
#[inline]
pub(crate) fn admit(strategy: &Strategy, subject: &Subject<'_>, ctx: &Context, res: &Residencies) -> Result<Params, Skip> {
    if !ctx.caps().contains(strategy.needs) {
        return Err(Skip::Caps);
    }
    if strategy.numerics != NumClass::Exact && !numerics_allowed(strategy.numerics, &ctx.numerics()) && !subject.requests_reduced() {
        return Err(Skip::Numerics);
    }
    (strategy.fits)(subject, ctx, res).ok_or(Skip::Shape)
}

pub(crate) fn signature(subject: &Subject<'_>) -> u64 {
    let mut hasher = FxHasher::default();
    match subject {
        Subject::Comp(reduced) => reduced.signature(&mut hasher),
        Subject::Contraction(view) => view.attrs.hash(&mut hasher),
        Subject::Form(form, _) => form.structure_hash().hash(&mut hasher),
        Subject::Boundary(boundary) => {
            boundary.op.hash(&mut hasher);
            boundary.attrs.hash(&mut hasher);
        }
    }
    hasher.finish()
}
