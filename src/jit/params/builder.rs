//! `Builder`: turns a fused key's views into slots of the parameter block.

use super::{
    AxisSlots,
    AxisSpec,
    Builder,
    DimsAxis,
    divisor_words,
    DivRemSpec,
    is_wide,
    MAX_START_DELTA,
    range_axis,
    RangeKind,
    StepSpec,
    UNUSED_AXIS,
    ViewAxisWords,
    ViewSpec,
};
use super::super::{Edge, ElemTy, Gen, Op, OpKind, ShiftKind, ViewMap};
use super::super::inline::{Ctx, Flat, Inlined};
use super::super::program::{Instr, Tail};

impl Builder {
    pub(super) fn new(tys: &[ElemTy], words: &[u32]) -> Builder {
        Builder {
            tys: tys.to_vec(),
            words: words.to_vec(),
            views: Vec::new(),
            view_dims: Vec::new(),
            takes: Vec::new(),
            dims: Vec::new(),
            divisors: Vec::new(),
            shared: Vec::new(),
            view_axis: Vec::new(),
        }
    }

    /// The number of the view dimensions `dims` (see [`ViewSpec::out_dims`]).
    fn view_dims(&mut self, dims: [u32; 4]) -> u16 {
        let n = self.view_dims.iter().position(|&known| known == dims).unwrap_or_else(|| {
            self.view_dims.push(dims);
            self.view_dims.len() - 1
        });
        n as u16
    }

    pub(super) fn word(&mut self, value: u32) -> u32 {
        let slot = self.tys.len() as u32;
        self.tys.push(ElemTy::U32);
        self.words.push(value);
        slot
    }

    /// The slot of a word of `value` that views and shifts of the kernel with the same one share
    /// (a shift or a mask): the same slot makes the same expressions for the shader compiler to
    /// compute once.
    fn shared(&mut self, value: u32) -> u32 {
        if let Some(&(_, slot)) = self.shared.iter().find(|&&(known, _)| known == value) {
            return slot;
        }
        let slot = self.word(value);
        self.shared.push((value, slot));
        slot
    }

    /// The words of the division by `d` (see [`divisor_words`]).
    fn divisor(&mut self, d: u32) -> u32 {
        if let Some(&(_, slot)) = self.divisors.iter().find(|&&(known, _)| known == d) {
            return slot;
        }
        let slot = self.tys.len() as u32;
        for word in divisor_words(d) {
            self.word(word);
        }
        self.divisors.push((d, slot));
        slot
    }

    /// The shared words of axis `axis` of the views over sources numbered `src_dims`.
    fn view_axis_words(&mut self, src_dims: u16, axis: u8) -> &mut ViewAxisWords {
        let at = match self.view_axis.iter().position(|&(dims, a, _)| dims == src_dims && a == axis) {
            Some(at) => at,
            None => {
                self.view_axis.push((src_dims, axis, ViewAxisWords::default()));
                self.view_axis.len() - 1
            }
        };
        &mut self.view_axis[at].2
    }

    fn view(&mut self, map: ViewMap, edge: Edge) -> Option<(u16, ViewSpec)> {
        if let Some(&(_, _, id, spec)) = self.views.iter().find(|&&(known, kind, ..)| known == map && kind == edge) {
            return Some((id, spec));
        }
        let id = u16::try_from(self.views.len()).ok()?;
        let mut out_stride = [1u64; 4];
        let mut src_stride = [1u64; 4];
        for d in 1..4 {
            out_stride[d] = out_stride[d - 1] * u64::from(map.out[d - 1]);
            src_stride[d] = src_stride[d - 1] * u64::from(map.src[d - 1]);
        }
        let mut axes = [UNUSED_AXIS; 4];
        let src_dims = self.view_dims(map.src);
        let wide = is_wide(map.out.iter().map(|&d| u64::from(d)).product());
        for a in 0..4 {
            let axis = map.axes[a];
            let from = axis.from as usize;
            let (first, last) = map.ends(a);
            let size = i64::from(map.src[a]);
            let inside = (0..size).contains(&first) && (0..size).contains(&last);
            let checked = edge != Edge::None && !inside;
            let stride_out = out_stride[from] as u32;
            let dim_out = map.out[from];
            let top_out = (from + 1..4).all(|d| map.out[d] == 1);
            let out_div = if stride_out <= 1 {
                DivRemSpec::None
            } else if stride_out.is_power_of_two() {
                DivRemSpec::Pow2
            } else {
                DivRemSpec::Runtime { wide }
            };
            let out_rem = if top_out || dim_out <= 1 {
                DivRemSpec::None
            } else if dim_out.is_power_of_two() {
                DivRemSpec::Pow2
            } else {
                DivRemSpec::Runtime { wide }
            };
            let spec = AxisSpec {
                active: map.src[a] > 1,
                out_unit: dim_out == 1,
                from: axis.from,
                out_div,
                out_rem,
                src_fastest: src_stride[a] == 1,
                step: match axis.step {
                    0 => StepSpec::Zero,
                    1 => StepSpec::PosOne,
                    -1 => StepSpec::NegOne,
                    _ => StepSpec::Runtime,
                },
                checked,
                wrap_mask: checked && edge == Edge::Wrap && map.src[a].is_power_of_two(),
                start_delta: 0,
                slots: AxisSlots::default(),
            };
            if !(spec.active || (edge == Edge::Fill && spec.checked)) {
                continue;
            }
            let mut slots = AxisSlots::default();
            let start_delta;
            if !spec.out_unit && spec.step != StepSpec::Zero {
                slots.div = match spec.out_div {
                    DivRemSpec::None => 0,
                    DivRemSpec::Pow2 => self.shared(stride_out.trailing_zeros()),
                    DivRemSpec::Runtime { .. } => self.divisor(stride_out),
                };
                slots.rem = match spec.out_rem {
                    DivRemSpec::None => 0,
                    DivRemSpec::Pow2 => self.shared(dim_out - 1),
                    DivRemSpec::Runtime { .. } => self.divisor(dim_out),
                };
                if spec.step == StepSpec::Runtime {
                    slots.step = self.word(axis.step as u32);
                }
            }
            let base = self.view_axis_words(src_dims, a as u8).start;
            let delta = base.map(|(_, value)| i64::from(axis.start) - i64::from(value)).filter(|d| d.abs() <= MAX_START_DELTA);
            (slots.start, start_delta) = match (base, delta) {
                (Some((slot, _)), Some(delta)) => (slot, delta as i8),
                _ => {
                    let slot = self.word(axis.start as u32);
                    if base.is_none() {
                        self.view_axis_words(src_dims, a as u8).start = Some((slot, axis.start));
                    }
                    (slot, 0)
                }
            };
            if spec.checked {
                let value = if spec.wrap_mask { map.src[a] - 1 } else { map.src[a] };
                slots.size = match self.view_axis_words(src_dims, a as u8).size.iter().find(|&&(mask, _)| mask == spec.wrap_mask) {
                    Some(&(_, slot)) => slot,
                    None => {
                        let slot = self.word(value);
                        self.view_axis_words(src_dims, a as u8).size.push((spec.wrap_mask, slot));
                        slot
                    }
                };
            }
            if spec.active && !spec.src_fastest {
                slots.stride = match self.view_axis_words(src_dims, a as u8).stride {
                    Some(slot) => slot,
                    None => {
                        let slot = self.word(src_stride[a] as u32);
                        self.view_axis_words(src_dims, a as u8).stride = Some(slot);
                        slot
                    }
                };
            }
            axes[a] = AxisSpec { slots, start_delta, ..spec };
        }
        let out_dims = self.view_dims(map.out);
        let spec = ViewSpec { edge, axes, out_dims, src_dims };
        self.views.push((map, edge, id, spec));
        Some((id, spec))
    }

    fn take(&mut self, len: u32) -> u32 {
        if let Some(&(_, slot)) = self.takes.iter().find(|&&(known, _)| known == len) {
            return slot;
        }
        let slot = self.word(len.saturating_sub(1));
        self.takes.push((len, slot));
        slot
    }

    /// The shift of an array of `dims` by `shifts` circularly along every axis, its numbers in the
    /// uniform.
    fn dims(&mut self, dims: [u32; 4], shifts: [u32; 4]) -> ShiftKind {
        if let Some(&(.., kind)) = self.dims.iter().find(|&&(known, by, _)| known == dims && by == shifts) {
            return kind;
        }
        let mut axes = [DimsAxis { used: false, stride: DivRemSpec::None, rem: DivRemSpec::None, shifted: false, slots: [0; 3] }; 4];
        let mut stride = 1u32;
        let last = (0..4).rev().find(|&a| dims[a] > 1);
        let wide = is_wide(dims.iter().map(|&d| u64::from(d)).product());
        let class = |d: u32| if d.is_power_of_two() { DivRemSpec::Pow2 } else { DivRemSpec::Runtime { wide } };
        for a in 0..4 {
            if dims[a] > 1 {
                let mut axis = DimsAxis {
                    used: true,
                    stride: if stride == 1 { DivRemSpec::None } else { class(stride) },
                    rem: if last.is_some_and(|last| a < last) { class(dims[a]) } else { DivRemSpec::None },
                    shifted: shifts[a] != 0,
                    slots: [0; 3],
                };
                axis.slots[0] = match axis.stride {
                    DivRemSpec::None => 0,
                    DivRemSpec::Pow2 => self.shared(stride.trailing_zeros()),
                    DivRemSpec::Runtime { .. } => self.divisor(stride),
                };
                axis.slots[1] = match (axis.rem, axis.shifted) {
                    (DivRemSpec::None, false) => 0,
                    (DivRemSpec::Pow2, _) => self.shared(dims[a] - 1),
                    (DivRemSpec::Runtime { .. }, _) => self.divisor(dims[a]),
                    (DivRemSpec::None, true) => self.word(dims[a]),
                };
                if axis.shifted {
                    axis.slots[2] = self.word(shifts[a]);
                }
                axes[a] = axis;
            }
            stride = stride.wrapping_mul(dims[a]);
        }
        let kind = ShiftKind::ParamDims { axes };
        self.dims.push((dims, shifts, kind));
        kind
    }

    fn kind(&mut self, kind: ShiftKind) -> Option<ShiftKind> {
        Some(match kind {
            ShiftKind::Dims { dims, shifts } => self.dims(dims, shifts),
            ShiftKind::View { map, edge } => {
                let (id, spec) = self.view(map, edge)?;
                ShiftKind::ParamView { id, spec }
            }
            ShiftKind::Take { len } => ShiftKind::ParamTake { max_slot: self.take(len) },
            other => other,
        })
    }

    /// The generator that reads its numbers from the uniform instead of keeping them in the key.
    fn range(&mut self, stride: u32, size: u32, wide: bool) -> Gen {
        match (stride, size) {
            (_, 0 | 1) => Gen::ParamRange { kind: RangeKind::Zero, wide, stride: 0, size: 0, axis: None },
            (0 | 1, _) => Gen::ParamRange { kind: RangeKind::Mod, wide, stride: 0, size: self.divisor(size), axis: None },
            _ => {
                let stride = self.divisor(stride);
                Gen::ParamRange { kind: RangeKind::DivMod, wide, stride, size: self.divisor(size), axis: None }
            }
        }
    }

    fn op(&mut self, op: Op) -> Option<Op> {
        match op.kind {
            OpKind::Shift(kind) => Some(Op::new(OpKind::Shift(self.kind(kind)?), op.ty)),
            OpKind::Generate(Gen::RangeConst { stride, size, wide }) => Some(Op::new(OpKind::Generate(self.range(stride, size, wide)), op.ty)),
            _ => Some(op),
        }
    }

    /// The op of a lowered instruction. Its view is the context's (`child`), which the generated
    /// code indexes through, except for the test whether a [`Edge::Fill`] read lies inside the
    /// source; any other view an instruction names is not read, and when the context is the
    /// composition of views (or none) it is not even the view the code applies. It gets no slots
    /// then, and the key no numbers: a uniform no code reads has no binding.
    fn flat_op(&mut self, op: Op) -> Option<Op> {
        match op.kind {
            OpKind::Shift(ShiftKind::View { edge, .. }) if edge != Edge::Fill => Some(Op::new(OpKind::Shift(ShiftKind::Linear), op.ty)),
            OpKind::Shift(ShiftKind::Dims { .. }) => Some(Op::new(OpKind::Shift(ShiftKind::Linear), op.ty)),
            _ => self.op(op),
        }
    }

    pub(super) fn program(&mut self, instrs: &[Instr]) -> Option<Vec<Instr>> {
        instrs.iter().map(|instr| Some(Instr { op: self.op(instr.op)?, args: instr.args })).collect()
    }

    pub(super) fn tail(&mut self, tail: Tail) -> Option<Tail> {
        Some(match tail {
            Tail::StoreMapped(map) => {
                let (id, spec) = self.view(map, Edge::None)?;
                Tail::ParamStoreMapped { id, spec }
            }
            Tail::Scatter { len } => Tail::ParamScatter {
                len_slot: self.word(len),
            },
            Tail::Stack {
                total,
                first,
                block,
            } if block > 1 => {
                let (div, div_slot, block_slot) = if block.is_power_of_two() {
                    (
                        DivRemSpec::Pow2,
                        self.shared(block.trailing_zeros()),
                        self.word(block),
                    )
                } else {
                    // The first word of a divisor is the divisor itself; the index may be any `u32`.
                    let slot = self.divisor(block);
                    (DivRemSpec::Runtime { wide: true }, slot, slot)
                };
                Tail::ParamStack {
                    total,
                    first,
                    block_slot,
                    div,
                    div_slot,
                }
            }
            Tail::ScatterAdd {
                len,
                op,
                private: false,
                ..
            } => Tail::ScatterAdd {
                len: 0,
                op,
                private: false,
                len_slot: Some(self.word(len)),
            },
            other => other,
        })
    }

    pub(super) fn inlined(&mut self, inlined: &Inlined) -> Option<Inlined> {
        let ctxs = inlined
            .ctxs
            .iter()
            .map(|ctx| Some(Ctx { parent: ctx.parent, kind: self.kind(ctx.kind)?, args: ctx.args }))
            .collect::<Option<Vec<_>>>()?;
        let instrs = inlined
            .instrs
            .iter()
            .map(|flat| {
                let mut op = self.flat_op(flat.op)?;
                // A range computed in a view context whose source has its stride and extent along
                // an axis is that coordinate of the context's index, which the lowering has.
                if let (OpKind::Generate(Gen::RangeConst { stride, size, .. }), OpKind::Generate(Gen::ParamRange { axis, .. })) = (flat.op.kind, &mut op.kind)
                    && flat.at != 0
                    && let Some(Ctx { kind: ShiftKind::View { map, .. }, .. }) = inlined.ctxs.get(flat.at as usize)
                {
                    *axis = range_axis(map.src, stride, size);
                }
                Some(Flat { op, args: flat.args, at: flat.at, child: flat.child })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Inlined {
            ctxs,
            instrs,
            main: inlined.main.clone(),
            region: inlined.region.clone(),
            branch: inlined.branch.clone(),
            group: inlined.group.clone(),
            ops: inlined.ops,
            staged_reads: inlined.staged_reads.clone(),
        })
    }
}
