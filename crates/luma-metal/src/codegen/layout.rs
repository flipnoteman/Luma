//! The MSL types of KIR types: layouts, padding, struct declarations and the type of an expression.

use std::fmt::Write as _;

use luma_core::kir::*;

use super::Em;
use super::helpers::{scalar_name, vec_name};

impl<'a> Em<'a> {
    // ---- types -------------------------------------------------------------------------------

    fn has_bool(&self, t: &KirType) -> bool {
        match t {
            KirType::Scalar(ScalarTy::Bool) | KirType::Vec { elem: ScalarTy::Bool, .. } => true,
            KirType::Array { elem, .. } => self.has_bool(elem),
            KirType::Struct(i) => self.m.structs[*i as usize].fields.iter().any(|f| self.has_bool(&f.ty)),
            _ => false,
        }
    }

    /// `(size, align)` of the MSL type [`Self::ty`] prints.
    fn msl_layout(&self, t: &KirType, packed: bool) -> (u32, u32) {
        match t {
            KirType::Scalar(ScalarTy::Bool) => (1, 1),
            KirType::Scalar(s) | KirType::Atomic(s) => (s.size_bytes(), s.align_bytes()),
            KirType::Vec { elem, lanes } => {
                let e = if *elem == ScalarTy::Bool { 1 } else { elem.size_bytes() };
                let n = u32::from(*lanes);
                if packed && n == 3 {
                    (e * 3, e)
                } else if n == 3 {
                    (e * 4, e * 4)
                } else {
                    (e * n, e * n)
                }
            }
            KirType::Array { elem, len, stride } => {
                let (s, a) = self.msl_layout(elem, false);
                let natural = s.next_multiple_of(a);
                (len * if *stride > natural && !self.has_bool(elem) { *stride } else { natural }, a)
            }
            KirType::Struct(i) => {
                let s = &self.m.structs[*i as usize];
                (s.size, s.align)
            }
        }
    }

    /// Bytes of padding to append to each element so the array stride is `stride`.
    pub(super) fn stride_pad(&self, elem: &KirType, stride: u32) -> Option<u32> {
        if self.has_bool(elem) {
            return None;
        }
        let (s, a) = self.msl_layout(elem, false);
        (stride > s.next_multiple_of(a)).then(|| stride - s)
    }

    pub(super) fn elem_str(&mut self, elem: &KirType, stride: u32) -> String {
        let e = self.ty(elem, false);
        match self.stride_pad(elem, stride) {
            Some(p) => {
                self.strided = true;
                format!("_LumaStrided<{e}, {p}>")
            }
            None => e,
        }
    }

    pub(super) fn ty(&mut self, t: &KirType, packed: bool) -> String {
        match t {
            KirType::Scalar(s) => scalar_name(*s).to_owned(),
            KirType::Vec { elem, lanes } => {
                if packed && *lanes == 3 && *elem != ScalarTy::Bool {
                    format!("packed_{}", vec_name(*elem, 3))
                } else {
                    vec_name(*elem, *lanes)
                }
            }
            KirType::Array { elem, len, stride } => {
                let e = self.elem_str(elem, *stride);
                format!("array<{e}, {len}>")
            }
            KirType::Struct(i) => format!("S{i}"),
            KirType::Atomic(ScalarTy::I32) => "atomic_int".into(),
            KirType::Atomic(_) => "atomic_uint".into(),
        }
    }

    pub(super) fn zero(&mut self, t: &KirType) -> String {
        match t {
            KirType::Scalar(ScalarTy::Bool) => "false".into(),
            KirType::Vec { elem: ScalarTy::Bool, .. } => format!("{}(false)", self.ty(t, false)),
            KirType::Scalar(_) | KirType::Vec { .. } => format!("{}(0)", self.ty(t, false)),
            _ => format!("{}{{}}", self.ty(t, false)),
        }
    }

    pub(super) fn natural_stride(&self, t: &KirType) -> u32 {
        let (s, a) = self.msl_layout(t, false);
        s.next_multiple_of(a)
    }

    pub(super) fn struct_text(&mut self, i: usize, out: &mut String) {
        let m = self.m;
        let st = &m.structs[i];
        let mut s = format!("struct alignas({}) S{i} {{\n", st.align.max(1));
        let mut cursor = 0u32;
        let mut pads = 0;
        for (j, f) in st.fields.iter().enumerate() {
            if f.offset > cursor {
                let _ = writeln!(s, "    uchar _pad{pads}[{}];", f.offset - cursor);
                pads += 1;
                cursor = f.offset;
            }
            let t = self.ty(&f.ty, true);
            let _ = writeln!(s, "    {t} m{j};");
            cursor += self.msl_layout(&f.ty, true).0;
        }
        if st.size > cursor {
            let _ = writeln!(s, "    uchar _pad{pads}[{}];", st.size - cursor);
        }
        s.push_str("};\n");
        if !st.fields.iter().any(|f| self.has_bool(&f.ty)) {
            let _ = writeln!(s, "static_assert(sizeof(S{i}) == {}, \"S{i} layout\");", st.size);
        }
        out.push_str(&s);
    }

    /// Struct constructor helper used to lower `Compose` of a struct.
    pub(super) fn struct_ctor(&mut self, i: u32) -> String {
        let name = format!("_luma_mk{i}");
        let key = format!("mk_{i:06}");
        if !self.helpers.contains_key(&key) {
            let m = self.m;
            let st = &m.structs[i as usize];
            let mut params = Vec::new();
            let mut body = String::new();
            for (j, f) in st.fields.iter().enumerate() {
                let t = self.ty(&f.ty, false);
                params.push(format!("{t} v{j}"));
                let _ = write!(body, " r.m{j} = v{j};");
            }
            let text = format!("static inline __attribute__((always_inline)) S{i} {name}({}) {{ S{i} r{{}};{body} return r; }}\n", params.join(", "));
            self.helpers.insert(key, text);
        }
        name
    }

    // ---- type inference ----------------------------------------------------------------------

    pub(super) fn ety(&self, e: &Expr) -> KirType {
        match e {
            Expr::LitBool(_) => KirType::BOOL,
            Expr::LitU32(_) | Expr::GridSize(_) | Expr::ArrayLength { .. } => KirType::U32,
            Expr::LitI32(_) => KirType::I32,
            Expr::LitF16(_) => KirType::Scalar(ScalarTy::F16),
            Expr::LitF32(_) => KirType::F32,
            Expr::LitF64(_) => KirType::Scalar(ScalarTy::F64),
            Expr::ZeroVal(t) => t.clone(),
            Expr::Local(l) => self.locals.get(l.0 as usize).map(|l| l.1.clone()).unwrap_or(KirType::F32),
            Expr::FnParam(i) => self.params.get(*i as usize).map(|p| p.1.clone()).unwrap_or(KirType::F32),
            Expr::Private(i) => self.m.privates[*i as usize].ty.clone(),
            Expr::UniformRead { ty, .. }
            | Expr::Load { ty, .. }
            | Expr::StorageRead { ty, .. }
            | Expr::SharedLoad { ty, .. }
            | Expr::SharedRead { ty, .. }
            | Expr::Access { ty, .. }
            | Expr::Swizzle { ty, .. }
            | Expr::Compose { ty, .. }
            | Expr::Unary { ty, .. }
            | Expr::Binary { ty, .. }
            | Expr::Ternary { ty, .. }
            | Expr::Subgroup { ty, .. } => ty.clone(),
            Expr::Splat { elem, lanes, .. } => KirType::Vec { elem: *elem, lanes: *lanes },
            Expr::Cast { dst_ty, .. } => dst_ty.clone(),
            Expr::Call { ty, .. } => ty.clone().unwrap_or(KirType::U32),
            Expr::AtomicLoad { ty, .. } => KirType::Scalar(*ty),
            Expr::Texture { .. } => KirType::Vec { elem: ScalarTy::F32, lanes: 4 },
        }
    }

}
