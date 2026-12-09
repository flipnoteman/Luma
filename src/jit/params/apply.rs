//! Applying the parameterisation to a fused key: scalars, tiles and staged reads.

use std::sync::Arc;

use crate::context::Context;

use super::{Builder, Parameterized, ViewSpec};
use super::super::{Gen, inline, Op, OpKind, ShiftKind};
use super::super::codegen::TileSlots;
use super::super::inline::{Inlined, Lowered, StagedGroup, StagedPrograms};
use super::super::program::{FusedKey, Instr, shape_of, Tail};
use super::super::staging::StagingSlots;

/// Whether `key` has a view, gather or scatter to move into the uniform.
fn has_numbers(key: &FusedKey) -> bool {
    matches!(
        key.tail,
        Tail::StoreMapped(_)
            | Tail::Scatter { .. }
            | Tail::ScatterAdd { private: false, .. }
            | Tail::Stack { block: 2.., .. }
    ) || key
        .instrs
        .iter()
        .chain(key.subs.iter().flatten())
        .any(|instr| {
            matches!(
                instr.op.kind,
                OpKind::Shift(
                    ShiftKind::View { .. } | ShiftKind::Take { .. } | ShiftKind::Dims { .. }
                ) | OpKind::Generate(Gen::RangeConst { .. })
            )
        })
}

/// Rewrites `key` (and `lowered`, its lowering if it has one) to read its views, gathers and
/// scatter from the uniform, appending their numbers to the slots `scalars` fills.
pub(in super::super) fn apply(key: &mut FusedKey, lowered: Option<&Inlined>, scalars: &mut Vec<u32>) {
    if !has_numbers(key) {
        return;
    }
    let mut builder = Builder::new(&key.scalar_tys, scalars);
    let rewritten = (|| {
        let (instrs, subs, inlined);
        let tail = builder.tail(key.tail)?;
        match lowered {
            None => {
                instrs = builder.program(&key.instrs)?;
                subs = key.subs.iter().map(|sub| builder.program(sub)).collect::<Option<Vec<_>>>()?;
                inlined = None;
            }
            Some(lowered) => {
                // The generated code reads the lowering only: the views of the programs it came
                // from get no slots, so that the key says nothing about their numbers.
                let mut unused = Builder::new(&[], &[]);
                instrs = unused.program(&key.instrs)?;
                subs = key.subs.iter().map(|sub| unused.program(sub)).collect::<Option<Vec<_>>>()?;
                inlined = Some(builder.inlined(lowered)?);
            }
        }
        Some((instrs, subs, tail, inlined))
    })();
    let Some((instrs, subs, tail, inlined)) = rewritten else { return };
    let slots = builder.tys.len() > key.scalar_tys.len();
    key.shape = shape_of(&instrs, &subs);
    key.instrs = Arc::new(instrs);
    key.subs = Arc::new(subs);
    key.tail = tail;
    key.scalar_tys = builder.tys;
    *scalars = builder.words;
    key.params = Some(Arc::new(Parameterized {
        lowered: inlined.map(Lowered::Plain),
        slots,
    }));
}

/// Rewrites the tiling of `key` (see [`Tile`]) to read the extents of its array from the uniform,
/// appending them to the slots `scalars` fills.
pub(in super::super) fn apply_tile(key: &mut FusedKey, scalars: &mut Vec<u32>) {
    let Some(tile) = &mut key.tile else { return };
    if tile.slots.is_some() {
        return;
    }
    let mut builder = Builder::new(&key.scalar_tys, scalars);
    let (w, h) = tile.dims;
    let base = builder.word(w);
    builder.word(h);
    builder.word(w.div_ceil(tile.tile.0));
    tile.slots = Some(TileSlots { base, one_d: h == 1, small: tile.fits() });
    // The shifts read through the tile are the offsets of the tile; the extents they carry are
    // not read.
    let canonical = |instrs: &[Instr], offsets: &[Option<(i32, i32)>]| -> Vec<Instr> {
        instrs
            .iter()
            .zip(offsets)
            .map(|(instr, offset)| match (instr.op.kind, offset) {
                (OpKind::Shift(ShiftKind::Dims { .. }), Some(_)) => Instr { op: Op::new(OpKind::Shift(ShiftKind::Dims { dims: [1; 4], shifts: [0; 4] }), instr.op.ty), args: instr.args },
                _ => instr.clone(),
            })
            .collect()
    };
    let instrs = canonical(&key.instrs, &tile.offsets[0]);
    let subs: Vec<Vec<Instr>> = key.subs.iter().zip(&tile.offsets[1..]).map(|(sub, offsets)| canonical(sub, offsets)).collect();
    key.shape = shape_of(&instrs, &subs);
    key.instrs = Arc::new(instrs);
    key.subs = Arc::new(subs);
    key.scalar_tys = builder.tys;
    *scalars = builder.words;
    key.params = Some(Arc::new(Parameterized {
        lowered: None,
        slots: true,
    }));
}

/// Rewrites the staging of `key` (see [`Staging`](super::staging::Staging)) to read the extents of
/// its array and of its staged sub-programs from the uniform, appending them to the slots
/// `scalars` fills, and its views as [`apply`] does. The key keeps the lowering of its programs
/// (see [`Parameterized::lowered`]), whose staged reads carry the offsets they are made at. A key
/// that cannot be lowered or has too many views stays as it is.
pub(in super::super) fn apply_staging(ctx: &Context, key: &mut FusedKey, scalars: &mut Vec<u32>) {
    let Some(mut staging) = key.staging.clone() else {
        return;
    };
    if staging.slots.is_some() {
        return;
    }
    let Some(mut programs) = inline::lower_staged(key, &staging, usize::MAX, &ctx.cost_model(), inline::input_read(ctx.tuning()))
    else {
        return;
    };
    #[cfg(debug_assertions)]
    {
        let inputs = key.input_tys.len();
        let checked = super::super::program::validate(key, inputs, key.scalar_tys.len()).and_then(|()| {
            programs
                .bodies()
                .try_for_each(|body| inline::validate_inlined(body, inputs, true))
        });
        if let Err(message) = checked {
            panic!("invalid fused program: {message}\n{key:?}");
        }
    }
    // The offsets of the staged reads are in the views, which are about to lose them.
    programs.main.staged_reads = programs.main.staged_offsets(&staging);
    for group in &mut programs.groups {
        group.body.staged_reads = group.body.staged_offsets(&staging);
    }
    let mut builder = Builder::new(&key.scalar_tys, scalars);
    let [w, h] = staging.dims;
    let base = builder.word(w);
    builder.word(h);
    builder.word(w.div_ceil(staging.tile[0]));
    for entry in &staging.subs {
        builder.word(entry.dims[0]);
        builder.word(entry.dims[1]);
    }
    let rewritten = (|| {
        let main = builder.inlined(&programs.main)?;
        let groups = programs
            .groups
            .iter()
            .map(|group| {
                Some(StagedGroup {
                    members: group.members.clone(),
                    values: group.values.clone(),
                    body: builder.inlined(&group.body)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        // The generated code reads the lowering only: the views of the programs it came from get
        // no slots, so that the key says nothing about their numbers.
        let mut unused = Builder::new(&[], &[]);
        let instrs = unused.program(&key.instrs)?;
        let subs = key
            .subs
            .iter()
            .map(|sub| unused.program(sub))
            .collect::<Option<Vec<_>>>()?;
        Some((StagedPrograms { main, groups }, instrs, subs))
    })();
    let Some((programs, instrs, subs)) = rewritten else {
        return;
    };
    staging.slots = Some(StagingSlots { base });
    key.shape = shape_of(&instrs, &subs);
    key.instrs = Arc::new(instrs);
    key.subs = Arc::new(subs);
    key.staging = Some(staging);
    key.scalar_tys = builder.tys;
    *scalars = builder.words;
    key.params = Some(Arc::new(Parameterized {
        lowered: Some(Lowered::Staged(programs)),
        slots: true,
    }));
}

/// The distinct views a rewritten key's generated code calls, by id: those of the contexts and
/// instructions of `lowered` (the programs of one kernel), or of the key's programs if there is
/// none.
pub(in super::super) fn views_used(key: &FusedKey, lowered: &[&Inlined]) -> Vec<(u16, ViewSpec)> {
    let mut found: Vec<(u16, ViewSpec)> = Vec::new();
    let mut note = |kind: ShiftKind| {
        if let ShiftKind::ParamView { id, spec } = kind
            && !found.iter().any(|&(known, _)| known == id)
        {
            found.push((id, spec));
        }
    };
    if lowered.is_empty() {
        for instr in key.instrs.iter().chain(key.subs.iter().flatten()) {
            if let OpKind::Shift(kind) = instr.op.kind {
                note(kind);
            }
        }
    }
    for inlined in lowered {
        inlined.ctxs.iter().for_each(|ctx| note(ctx.kind));
        inlined.instrs.iter().for_each(|flat| {
            if let OpKind::Shift(kind) = flat.op.kind {
                note(kind);
            }
        });
    }
    if let Tail::ParamStoreMapped { id, spec } = key.tail {
        note(ShiftKind::ParamView { id, spec });
    }
    found
}
