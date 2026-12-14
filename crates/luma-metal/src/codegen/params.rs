//! The parameters of the entry and of the helper functions: bindings, shared memory and the context they are handed.

use luma_core::BindingKind;
use luma_core::kir::*;

use super::Em;

impl<'a> Em<'a> {
    // ---- bindings and context ----------------------------------------------------------------

    pub(super) fn binding_space(&self, b: u32) -> &'static str {
        match self.m.bindings[b as usize].kind {
            BindingKind::Uniform => "constant",
            BindingKind::StorageRead => "const device",
            BindingKind::StorageReadWrite => "device",
            BindingKind::Texture2d | BindingKind::Sampler => unreachable!("textures and samplers take no address space"),
        }
    }

    pub(super) fn binding_elem(&mut self, b: u32) -> String {
        let d = &self.m.bindings[b as usize];
        let (elem, unsized_, stride) = (d.elem_ty.clone(), d.is_unsized_array, d.element_stride);
        if unsized_ {
            let s = stride.unwrap_or_else(|| self.natural_stride(&elem));
            self.elem_str(&elem, s)
        } else {
            self.ty(&elem, false)
        }
    }

    pub(super) fn binding_param(&mut self, b: u32) -> String {
        match self.m.bindings[b as usize].kind {
            BindingKind::Texture2d => return format!("texture2d<float, access::sample> b{b}"),
            BindingKind::Sampler => return format!("sampler b{b}"),
            _ => {}
        }
        let space = self.binding_space(b);
        let e = self.binding_elem(b);
        let d = &self.m.bindings[b as usize];
        if d.is_unsized_array {
            let restrict = if matches!(d.elem_ty, KirType::Atomic(_)) { "" } else { " __restrict" };
            format!("{space} {e}*{restrict} b{b}")
        } else {
            format!("{space} {e}& b{b}")
        }
    }

    pub(super) fn active(&self) -> Vec<u32> {
        (0..self.rank.len() as u32).filter(|b| self.rank[*b as usize].is_some()).collect()
    }

    fn shared_param(&mut self, s: u32) -> String {
        let d = &self.m.shared[s as usize];
        let (elem, len) = (d.elem_ty.clone(), d.len);
        let t = self.ty(&elem, false);
        if len.is_some() { format!("threadgroup {t}* s{s}") } else { format!("threadgroup {t}& s{s}") }
    }

    pub(super) fn ctx_params(&mut self, fn_idx: usize) -> Vec<String> {
        let r = self.res[fn_idx].clone();
        let mut v = Vec::new();
        if r.grid {
            v.push("constant LumaGrid& luma".to_owned());
        }
        for b in self.active() {
            if r.binds.contains(&b) {
                v.push(self.binding_param(b));
            }
        }
        if r.lens && !self.lens.is_empty() {
            v.push("constant uint* _ll".to_owned());
        }
        for &s in &r.shared {
            v.push(self.shared_param(s));
        }
        if r.privs && !self.m.privates.is_empty() {
            v.push("thread _LumaPriv& _pv".to_owned());
        }
        v
    }

    pub(super) fn ctx_args(&self, fn_idx: usize) -> Vec<String> {
        let r = &self.res[fn_idx];
        let mut v = Vec::new();
        if r.grid {
            v.push("luma".to_owned());
        }
        for b in self.active() {
            if r.binds.contains(&b) {
                v.push(format!("b{b}"));
            }
        }
        if r.lens && !self.lens.is_empty() {
            v.push("_ll".to_owned());
        }
        for s in &r.shared {
            v.push(format!("s{s}"));
        }
        if r.privs && !self.m.privates.is_empty() {
            v.push("_pv".to_owned());
        }
        v
    }

}
