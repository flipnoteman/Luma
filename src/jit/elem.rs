//! Element types, operations and operands of the lazy graph.

use super::*;


/// Element type of a lazy operation's operands and results.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ElemTy {
    F32,
    U32,
    I32,
    /// A `bool`: a `u32` holding 0 or 1 in registers, one bit of a `u32` word in buffers (see
    /// `ElemLayout::PACKED`); the accessors `kirgen::Lower::load_in` / `kirgen::Lower::store` and the
    /// packed store of `kirgen::Build::packed` are where the layout is known.
    Bool,
    /// 8- and 16-bit integers: a `u32` (unsigned) or `i32` (signed) register holding the value
    /// (zero- or sign-extended, always in the range of the type), 4 or 2 elements to a `u32`
    /// word in buffers (`ElemLayout::BYTE`, `ElemLayout::HALF`). The arithmetic wraps: every
    /// operation that can leave the range narrows its result again (`kirgen::Lower::narrow`),
    /// and the accessors `kirgen::Lower::load_in` / `kirgen::Lower::store` and the word-wise
    /// store of `kirgen::Build::plain_words` are where the layout is known.
    U8,
    I8,
    U16,
    I16,
    /// Half-precision floats: [`half::f16`] and [`half::bf16`]. An `f32` register holding a value
    /// that is always exactly representable in the type (every operation computes in `f32` and
    /// rounds its result to the type again, to nearest even: `kirgen::Lower::round`), two
    /// elements to a `u32` word in buffers (`ElemLayout::HALF`, the bits of the host slice). The
    /// accessors `kirgen::Lower::load_in` / `kirgen::Lower::store` convert at the buffer.
    F16,
    BF16,
    /// 64-bit float (needs `luma_core::Features::SHADER_F64`).
    F64,
    /// Double-float: a `vec2<f32>` `(hi, lo)` with library arithmetic (see `builtin::df_library`).
    Df32,
    /// Complex single precision: a `vec2<f32>` `(re, im)` with the arithmetic of
    /// `builtin::complex_library`.
    C32,
}

impl ElemTy {
    /// The element type of the built-in arithmetic, if `T` is one. The one table that maps Rust
    /// types to `ElemTy`.
    pub(crate) fn try_of<T: 'static>() -> Option<ElemTy> {
        use std::any::TypeId;
        let id = TypeId::of::<T>();
        if id == TypeId::of::<f32>() {
            Some(ElemTy::F32)
        } else if id == TypeId::of::<u32>() {
            Some(ElemTy::U32)
        } else if id == TypeId::of::<i32>() {
            Some(ElemTy::I32)
        } else if id == TypeId::of::<bool>() {
            Some(ElemTy::Bool)
        } else if id == TypeId::of::<u8>() {
            Some(ElemTy::U8)
        } else if id == TypeId::of::<i8>() {
            Some(ElemTy::I8)
        } else if id == TypeId::of::<u16>() {
            Some(ElemTy::U16)
        } else if id == TypeId::of::<i16>() {
            Some(ElemTy::I16)
        } else if id == TypeId::of::<half::f16>() {
            Some(ElemTy::F16)
        } else if id == TypeId::of::<half::bf16>() {
            Some(ElemTy::BF16)
        } else if id == TypeId::of::<f64>() {
            Some(ElemTy::F64)
        } else if id == TypeId::of::<crate::gpu_type::Df32>() {
            Some(ElemTy::Df32)
        } else if id == TypeId::of::<crate::complex::C32>() {
            Some(ElemTy::C32)
        } else {
            None
        }
    }

    pub(crate) fn of<T: ScalarType>() -> std::result::Result<ElemTy, LumaError> {
        Self::try_of::<T>().ok_or_else(|| LumaError::InvalidShape(format!("Unsupported element type {}", T::wgsl_type())))
    }

    pub(crate) fn wgsl(self) -> &'static str {
        match self {
            ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 => "f32",
            ElemTy::U32 | ElemTy::Bool | ElemTy::U8 | ElemTy::U16 => "u32",
            ElemTy::I32 | ElemTy::I8 | ElemTy::I16 => "i32",
            ElemTy::F64 => "f64",
            ElemTy::Df32 | ElemTy::C32 => "vec2<f32>",
        }
    }

    /// Whether this is a half-precision float (see [`ElemTy::F16`]).
    pub(crate) fn is_half(self) -> bool {
        matches!(self, ElemTy::F16 | ElemTy::BF16)
    }

    /// Whether this is an 8-bit or 16-bit integer.
    pub(crate) fn is_small_int(self) -> bool {
        matches!(self, ElemTy::U8 | ElemTy::I8 | ElemTy::U16 | ElemTy::I16)
    }

    /// Whether elements of this type are narrower than a word: the 8-bit and 16-bit integers
    /// and the half-precision floats, which share words in buffers. Only the integers narrow
    /// their results ([`ElemTy::is_small_int`]); a float half never goes through the sign
    /// extension of [`ElemTy::is_small_signed`].
    pub(crate) fn is_small(self) -> bool {
        self.is_small_int() || self.is_half()
    }

    /// The type the arithmetic on elements of this type is done in: `F32` for the halves.
    pub(crate) fn compute(self) -> ElemTy {
        if self.is_half() { ElemTy::F32 } else { self }
    }

    /// Whether elements of this type share words in buffers: the bits of a `bool`, the small integers.
    pub(crate) fn is_packed(self) -> bool {
        self == ElemTy::Bool || self.is_small()
    }

    /// Bits of a small integer (0 for any other type).
    pub(crate) fn small_bits(self) -> u32 {
        match self {
            ElemTy::U8 | ElemTy::I8 => 8,
            ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => 16,
            _ => 0,
        }
    }

    /// `log2` of the small integers to a word: 2 for bytes, 1 for halves.
    pub(crate) fn small_shift(self) -> u32 {
        match self.small_bits() {
            8 => 2,
            16 => 1,
            _ => 0,
        }
    }

    /// Whether this is a signed small integer.
    pub(crate) fn is_small_signed(self) -> bool {
        matches!(self, ElemTy::I8 | ElemTy::I16)
    }

    /// How elements of this type sit in a buffer; it sets the elements per segment of an array
    /// (see `ElemLayout::stride`) and the bytes of a buffer (`ElemLayout::bytes`).
    pub(crate) fn layout(self) -> ElemLayout {
        match self {
            ElemTy::F32 | ElemTy::U32 | ElemTy::I32 => ElemLayout::plain(4),
            ElemTy::Bool => ElemLayout::PACKED,
            ElemTy::U8 | ElemTy::I8 => ElemLayout::BYTE,
            ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => ElemLayout::HALF,
            ElemTy::F64 | ElemTy::Df32 | ElemTy::C32 => ElemLayout::plain(8),
        }
    }

    /// `layout().stride()`: the bytes that set the elements per segment.
    pub(crate) fn stride(self) -> u64 {
        self.layout().stride() as u64
    }

    /// Bytes of memory traffic per element, for the cost model: 1/8 for a bit.
    pub(crate) fn traffic(self) -> f64 {
        match self {
            ElemTy::Bool => 0.125,
            ElemTy::U8 | ElemTy::I8 => 1.0,
            ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => 2.0,
            other => other.layout().stride() as f64,
        }
    }

    /// How many `f32` uniform slots a scalar of this type takes (see `Flattener::operand`).
    pub(crate) fn slots(self) -> usize {
        match self {
            ElemTy::F32 | ElemTy::U32 | ElemTy::I32 | ElemTy::Bool | ElemTy::U8 | ElemTy::I8 | ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => 1,
            ElemTy::Df32 | ElemTy::C32 => 2,
            ElemTy::F64 => 3,
        }
    }

    /// The name users know the type by, for error messages.
    pub(crate) fn display(self) -> &'static str {
        match self {
            ElemTy::F32 => "f32",
            ElemTy::U32 => "u32",
            ElemTy::I32 => "i32",
            ElemTy::Bool => "bool",
            ElemTy::U8 => "u8",
            ElemTy::I8 => "i8",
            ElemTy::U16 => "u16",
            ElemTy::I16 => "i16",
            ElemTy::F16 => "f16",
            ElemTy::BF16 => "bf16",
            ElemTy::F64 => "f64",
            ElemTy::Df32 => "Df32",
            ElemTy::C32 => "C32",
        }
    }
}

/// What a node computes per element.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum OpKind {
    Unary(UnOp),
    Binary(BinOp),
    /// Comparison; the result is a [`ElemTy::Bool`].
    Compare(CmpOp),
    /// Whether the floating-point operand is finite, infinite or `NaN`; the result is a [`ElemTy::Bool`].
    Classify(Class),
    /// `pow(x, exponent)`; operands: x, exponent (a scalar).
    Powf,
    /// `clamp(x, lo, hi)`; operands: x, lo, hi (scalars).
    Clamp,
    /// A real quantity of a complex operand (see [`Part`]); the result is an [`ElemTy::F32`].
    Part(Part),
    /// `complex(re, im)`; operands: re, im (of type `F32`; the op's type); the result is a [`ElemTy::C32`].
    Make,
    /// `cond != 0 ? a : b`; operands: condition (a `bool`, or any `u32` word: non-zero is true), a, b.
    Select,
    /// Circular shift of a materialized array; operand 0 is its buffer (see [`ShiftKind`]).
    Shift(ShiftKind),
    /// Converts operand 0 (of the op's type) to the given type.
    Cast(ElemTy),
    /// A value computed from the element's index alone; no array operands (see [`Gen`]).
    Generate(Gen),
    /// A function registered by `Context::elementwise_fn` (see [`calls`]): `arity` scalar operands of the op's type, the
    /// result of the same type.
    Call {
        /// The function's id in the process-wide table of [`calls`].
        id: u32,
        /// Operands: 1 to 3.
        arity: u8,
    },
}

/// What a [`OpKind::Generate`] computes for element `i` (its index in the whole array).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Gen {
    /// Threefry-2x32-20 of counter `(i, 0)` under the key in operands 0 and 1: the first word.
    Bits,
    /// The top 24 bits of [`Gen::Bits`] scaled into `[0, 1)`.
    Uniform,
    /// Box-Muller on both Threefry words.
    Normal,
    /// The flat element index `i` itself (`range` along the sole active axis).
    Index,
    /// `(i >> shift) & mask` for power-of-two `stride` and `size`; operands: shift, mask.
    RangePow2,
    /// `(i / stride) % size` for other strides and sizes. The numbers are in the key, so a
    /// kernel that keeps this kind (a staged one, see `params`) works on constants. `wide`: the
    /// array has `2^23` elements or more (see `params::DivRemSpec`).
    RangeConst { stride: u32, size: u32, wide: bool },
    /// [`Gen::RangeConst`] with its numbers in the uniform: the [words of the
    /// divisors](params::divisor_words) of `stride` and `size` start at those slots (see
    /// `params::RangeKind` for the ones that are used). `axis`: in a lowered program, the axis of
    /// the source of the view of the context the range is computed in that has this stride and
    /// extent, so that the range is the context's coordinate along it.
    ParamRange { kind: params::RangeKind, wide: bool, stride: u32, size: u32, axis: Option<u8> },
    /// `start + i * step`; operands: start, step.
    Linspace,
}

/// Which element a shift reads for element `i`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ShiftKind {
    /// `(i - s) mod n` over the flat array; `s` (in `0..n`) is the scalar operand 1 and `n` (the
    /// array length) the scalar operand 2.
    Linear,
    /// Every dimension of an array of `dims` shifted circularly by `shifts` (each in
    /// `0..dim`). The numbers are in the key, so a kernel that keeps this kind (a staged one, see
    /// `params`) works on constants.
    Dims { dims: [u32; 4], shifts: [u32; 4] },
    /// A [`ViewMap`] of the source with `edge` handling coordinates outside it. Operand 1 is
    /// the fill value of [`Edge::Fill`].
    View { map: ViewMap, edge: Edge },
    /// Element `i` reads element `min(indices[i], len - 1)` of the flat source of `len`
    /// elements; operand 1 is the `u32` index array.
    Take { len: u32 },
    /// [`ShiftKind::View`] with its numbers in the uniform (see `params`); `id` names the view
    /// among those of the kernel.
    ParamView { id: u16, spec: params::ViewSpec },
    /// [`ShiftKind::Take`] with `len - 1` in uniform slot `max_slot`.
    ParamTake { max_slot: u32 },
    /// [`ShiftKind::Dims`] with its numbers in the uniform (see `params::DimsAxis`).
    ParamDims { axes: [params::DimsAxis; 4] },
}

/// One source axis of a view: source coordinate `start + step * o`, `o` = output coordinate along `from`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct AxisMap {
    pub(crate) from: u8,
    pub(crate) start: i32,
    pub(crate) step: i32,
}

/// Reads an array of dims `src` as an array of dims `out`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ViewMap {
    pub(crate) src: [u32; 4],
    pub(crate) out: [u32; 4],
    pub(crate) axes: [AxisMap; 4],
}

impl std::hash::Hash for ViewMap {
    /// Nine words instead of the thirty-odd a field-by-field hash writes (every write waits for
    /// the one before it, and a view is made for nearly every other operation).
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let pair = |a: u32, b: u32| u64::from(a) | u64::from(b) << 32;
        state.write_u64(pair(self.src[0], self.src[1]));
        state.write_u64(pair(self.src[2], self.src[3]));
        state.write_u64(pair(self.out[0], self.out[1]));
        state.write_u64(pair(self.out[2], self.out[3]));
        for axis in &self.axes {
            state.write_u64(pair(axis.start as u32, axis.step as u32));
        }
        let from = self.axes.iter().fold(0u32, |word, axis| word << 8 | u32::from(axis.from));
        state.write_u32(from);
    }
}

/// What a view reads where the source coordinate leaves `0..src[axis]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Edge {
    /// Never out of range (checked when the view is built).
    None,
    /// The value of scalar operand 1.
    Fill,
    /// The nearest element.
    Clamp,
    /// Symmetric about the boundary face: `-1 -> 0`, `-2 -> 1`, `n -> n - 1`.
    Mirror,
    /// Circular.
    Wrap,
}

impl ViewMap {
    /// The view that reads an array of `dims` as itself.
    pub(crate) fn identity(dims: [u32; 4]) -> ViewMap {
        let mut axes = [AxisMap { from: 0, start: 0, step: 1 }; 4];
        for (a, axis) in axes.iter_mut().enumerate() {
            axis.from = a as u8;
        }
        ViewMap { src: dims, out: dims, axes }
    }

    /// Elements of the output.
    pub(crate) fn out_len(&self) -> usize {
        self.out.iter().map(|&d| d as usize).product()
    }

    /// The source coordinates `start` and `start + step * (out - 1)` of axis `a`, unclipped.
    pub(crate) fn ends(&self, a: usize) -> (i64, i64) {
        let axis = self.axes[a];
        let first = i64::from(axis.start);
        let last = first + i64::from(axis.step) * (i64::from(self.out[axis.from as usize]) - 1);
        (first, last)
    }

    /// Whether every coordinate read lies inside the source.
    pub(crate) fn in_range(&self) -> bool {
        (0..4).all(|a| {
            let (first, last) = self.ends(a);
            let n = i64::from(self.src[a]);
            (0..n).contains(&first) && (0..n).contains(&last)
        })
    }

    /// Whether distinct output elements read distinct source elements.
    pub(crate) fn is_injective(&self) -> bool {
        let mut seen = [false; 4];
        for axis in &self.axes {
            match seen.get_mut(axis.from as usize) {
                Some(slot) if !*slot && axis.step != 0 => *slot = true,
                _ => return false,
            }
        }
        self.in_range()
    }

    /// `outer` applied to the output of this view (`outer.src == self.out`).
    pub(crate) fn then(&self, outer: &ViewMap) -> ViewMap {
        let mut axes = self.axes;
        for axis in &mut axes {
            let b = axis.from as usize;
            let o = outer.axes[b];
            let (start, step) = (i64::from(axis.start), i64::from(axis.step));
            *axis = AxisMap {
                from: o.from,
                start: (start + step * i64::from(o.start)) as i32,
                step: (step * i64::from(o.step)) as i32,
            };
        }
        ViewMap { src: self.src, out: outer.out, axes }
    }

    /// Per source axis the inclusive range of coordinates read.
    pub(crate) fn src_box(&self, edge: Edge) -> [(u32, u32); 4] {
        self.src_box_in(edge, self.out.map(|d| (0, d.saturating_sub(1))))
    }

    /// [`ViewMap::src_box`] for the output coordinates in `region` (inclusive, per output axis) only.
    /// A superset of what is read where the edge folds coordinates back in.
    pub(crate) fn src_box_in(&self, edge: Edge, region: [(u32, u32); 4]) -> [(u32, u32); 4] {
        let mut out = [(0, 0); 4];
        for (a, slot) in out.iter_mut().enumerate() {
            let axis = self.axes[a];
            let (o_lo, o_hi) = region[axis.from as usize];
            let first = i64::from(axis.start) + i64::from(axis.step) * i64::from(o_lo);
            let last = i64::from(axis.start) + i64::from(axis.step) * i64::from(o_hi);
            let (lo, hi) = (first.min(last), first.max(last));
            let n = i64::from(self.src[a]);
            let top = n.max(1) - 1;
            let (lo, hi) = match edge {
                Edge::None => (lo, hi),
                Edge::Clamp | Edge::Fill => (lo.clamp(0, top), hi.clamp(0, top)),
                Edge::Mirror | Edge::Wrap if lo >= 0 && hi < n => (lo, hi),
                Edge::Mirror | Edge::Wrap => (0, top),
            };
            *slot = (lo.clamp(0, top) as u32, hi.clamp(0, top) as u32);
        }
        out
    }

    /// Whether every extent, offset and step fits the `i32` arithmetic of the generated index math.
    pub(crate) fn fits(&self) -> bool {
        let limit = i64::from(i32::MAX);
        let dims_ok = self.src.iter().chain(&self.out).all(|&d| i64::from(d) <= limit);
        dims_ok
            && self.axes.iter().all(|axis| {
                let span = i64::from(axis.step) * i64::from(self.out[axis.from as usize]);
                i64::from(axis.start).abs() <= limit && span.abs() <= limit && (i64::from(axis.start) + span).abs() <= limit
            })
    }
}

impl OpKind {
    pub(crate) fn arity(&self) -> usize {
        match self {
            OpKind::Unary(_) | OpKind::Cast(_) | OpKind::Classify(_) | OpKind::Part(_) | OpKind::Shift(ShiftKind::Dims { .. } | ShiftKind::ParamDims { .. } | ShiftKind::View { edge: Edge::None | Edge::Clamp | Edge::Mirror | Edge::Wrap, .. }) => 1,
            OpKind::Shift(ShiftKind::ParamView { spec, .. }) if spec.edge != Edge::Fill => 1,
            OpKind::Binary(_)
            | OpKind::Compare(_)
            | OpKind::Make
            | OpKind::Powf
            | OpKind::Shift(ShiftKind::View { edge: Edge::Fill, .. } | ShiftKind::ParamView { .. } | ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }) => 2,
            OpKind::Shift(ShiftKind::Linear) | OpKind::Clamp | OpKind::Select => 3,
            OpKind::Generate(Gen::Index | Gen::RangeConst { .. } | Gen::ParamRange { .. }) => 0,
            OpKind::Generate(_) => 2,
            OpKind::Call { arity, .. } => *arity as usize,
        }
    }
}

/// An operation together with the element type of its operands.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct Op {
    /// A hash of `kind` and `ty`, made once: operations are hashed for every node, program
    /// and kernel lookup, and a view makes a long list of words to hash. (First, with the
    /// type, so that comparing and hashing operations reads one cache line.)
    pub(super) fingerprint: u64,
    pub(crate) ty: ElemTy,
    pub(crate) kind: OpKind,
}

impl PartialEq for Op {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint && self.ty == other.ty && self.kind == other.kind
    }
}

impl Eq for Op {}

impl std::hash::Hash for Op {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.fingerprint);
    }
}

impl Op {
    pub(crate) fn new(kind: OpKind, ty: ElemTy) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = FxHasher::default();
        kind.hash(&mut hasher);
        ty.hash(&mut hasher);
        Op { kind, ty, fingerprint: hasher.finish() }
    }

    pub(crate) fn out_ty(&self) -> ElemTy {
        match self.kind {
            OpKind::Compare(_) | OpKind::Classify(_) => ElemTy::Bool,
            OpKind::Part(_) => ElemTy::F32,
            OpKind::Make => ElemTy::C32,
            OpKind::Cast(to) => to,
            _ => self.ty,
        }
    }

    /// Whether the value of this operation, computed in `f32`, is rounded to its half-precision
    /// element type (to nearest even) before anything reads it: every operation that can give a
    /// value the type does not hold. Not the ones whose result is one of their operands or an
    /// integer no larger than them (negation, absolute value, minimum, maximum, selection, the
    /// roundings to integers, ...), nor a cast that keeps the type.
    pub(crate) fn rounds_half(&self) -> bool {
        if !self.out_ty().is_half() {
            return false;
        }
        match self.kind {
            OpKind::Unary(op) => !matches!(
                op,
                UnOp::Neg | UnOp::Abs | UnOp::Id | UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Round | UnOp::Sign | UnOp::Conj
            ),
            OpKind::Binary(op) => !matches!(op, BinOp::Min | BinOp::Max | BinOp::Copysign),
            OpKind::Select | OpKind::Clamp | OpKind::Shift(_) => false,
            OpKind::Cast(to) => self.ty != to,
            _ => true,
        }
    }

    /// The element type operand `index` must have.
    pub(crate) fn operand_ty(&self, index: usize) -> ElemTy {
        match (&self.kind, index) {
            (OpKind::Shift(ShiftKind::View { .. } | ShiftKind::ParamView { .. }), 1) => self.ty,
            (OpKind::Select, 0) => ElemTy::Bool,
            (OpKind::Shift(ShiftKind::Linear), 1 | 2) | (OpKind::Shift(_), 1) => ElemTy::U32,
            (OpKind::Generate(Gen::Bits | Gen::Uniform | Gen::Normal | Gen::RangePow2), _) => ElemTy::U32,
            _ => self.ty,
        }
    }
}

/// A scalar operand: a uniform of the fused kernel, never part of its cache key. `bits` is the
/// value's bit pattern: the low 32 bits for a 4-byte type, `f64::to_bits` for `F64`, `hi` in the
/// low and `lo` in the high word for `Df32`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scalar {
    pub(crate) ty: ElemTy,
    pub(crate) bits: u64,
}

impl Scalar {
    pub(crate) fn f32(value: f32) -> Self {
        Scalar { ty: ElemTy::F32, bits: u64::from(value.to_bits()) }
    }

    pub(crate) fn u32(value: u32) -> Self {
        Scalar { ty: ElemTy::U32, bits: u64::from(value) }
    }

    pub(crate) fn of<T: ScalarType>(value: T) -> std::result::Result<Self, LumaError> {
        let ty = ElemTy::of::<T>()?;
        let bits = match ty.slots() {
            1 => {
                let word = bytemuck::pod_read_unaligned::<u32>(bytemuck::bytes_of(&value.into_repr()));
                match ty {
                    // The register of a half holds the value widened to `f32`.
                    ElemTy::F16 => u64::from(half::f16::from_bits(word as u16).to_f32().to_bits()),
                    ElemTy::BF16 => u64::from(half::bf16::from_bits(word as u16).to_f32().to_bits()),
                    _ => u64::from(word),
                }
            }
            _ => bytemuck::pod_read_unaligned::<u64>(bytemuck::bytes_of(&value.into_repr())),
        };
        // The register of a signed small integer holds the sign-extended value.
        let bits = if ty.is_small_signed() {
            let up = 32 - ty.small_bits();
            u64::from((((bits as u32) << up) as i32 >> up) as u32)
        } else {
            bits
        };
        Ok(Scalar { ty, bits })
    }

    /// The `f32` uniform slots (as bit patterns) this scalar occupies in a program: one for a
    /// 4-byte type, three for `F64` (`a + b + c` adds up to the value), two for `Df32` and `C32`.
    pub(crate) fn words(self) -> [u32; 3] {
        match self.ty {
            ElemTy::F32 | ElemTy::U32 | ElemTy::I32 | ElemTy::Bool | ElemTy::U8 | ElemTy::I8 | ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => [self.bits as u32, 0, 0],
            ElemTy::Df32 | ElemTy::C32 => [self.bits as u32, (self.bits >> 32) as u32, 0],
            ElemTy::F64 => {
                let v = f64::from_bits(self.bits);
                let a = v as f32;
                let r = v - f64::from(a);
                let b = r as f32;
                let c = (r - f64::from(b)) as f32;
                [a.to_bits(), b.to_bits(), c.to_bits()]
            }
        }
    }
}

/// An operand of a node.
#[derive(Clone, Debug)]
pub(crate) enum Src {
    /// A materialized array.
    Buffer(Arc<Storage>),
    /// A pending (or just evaluated) expression.
    Node(Arc<Node>),
    Scalar(Scalar),
}

impl Src {
    /// Filler for the operand slots an operation does not use.
    pub(crate) fn unused() -> Self {
        Src::Scalar(Scalar { ty: ElemTy::U32, bits: 0 })
    }
}

/// Up to three operands; slots beyond the operation's arity are [`Src::unused`].
pub(crate) type Args = [Src; 3];
