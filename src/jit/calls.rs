//! The functions of `Context::elementwise_fn`: a process-wide table of WGSL scalar functions that [`OpKind::Call`] names by id.
//!
//! The id is a hash of (name, source), so two contexts (or processes) that register the same function share it, and two programs that call
//! different functions never share a kernel (the id is part of the [`Op`](super::Op), which every key hashes). The source of every
//! function a kernel calls is appended to the kernel's helper library, in id order, so that the kernel text (and with it the
//! on-disk kernel cache key) is deterministic.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use super::{Instr, OpKind};
use crate::error::{LumaError, Result};
use crate::gpu::hash::FxMap;

/// The table holds at most this many functions.
const MAX_FUNCTIONS: usize = u16::MAX as usize;

/// What the cost model charges one call, in f32 operations: about a mid-sized special function.
pub(crate) const DEFAULT_WEIGHT: f32 = 4.0;

/// A registered function.
pub(crate) struct FnDef {
    /// The function's name in `source`.
    pub(crate) name: String,
    /// WGSL: the function and its helpers, all named `name` or `name_*`.
    pub(crate) source: String,
    /// Operands: 1 to 3.
    pub(crate) arity: u8,
    /// The cost model's weight of one call, as `f32` bits.
    weight: AtomicU32,
}

impl FnDef {
    /// The weight of one call in the cost model (f32 operations).
    pub(crate) fn weight(&self) -> f32 {
        f32::from_bits(self.weight.load(Ordering::Relaxed))
    }

    pub(crate) fn set_weight(&self, weight: f32) {
        self.weight.store(weight.to_bits(), Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Table {
    defs: FxMap<u32, Arc<FnDef>>,
}

fn table() -> &'static RwLock<Table> {
    static TABLE: OnceLock<RwLock<Table>> = OnceLock::new();
    TABLE.get_or_init(RwLock::default)
}

/// The id of the function `name` defined by `source` (the same id for the same pair, in every process), registering it first if need be.
/// The id is a hash of the pair, probed upward past another function that has it: the name of a marker of the structural index is a hash of
/// keys that hold ids, so an id that stood for another function in an earlier process would name its kernel.
pub(crate) fn register(name: &str, source: &str, arity: u8) -> Result<u32> {
    let hash = crate::gpu::hash::content_id(&(name, source));
    let start = (hash ^ hash >> 32) as u32;
    let found = |defs: &FxMap<u32, Arc<FnDef>>| {
        (start..=start.wrapping_add(8)).find_map(|id| match defs.get(&id) {
            Some(def) if def.name == name && def.source == source => Some(Ok(id)),
            Some(_) => None,
            None => Some(Err(id)),
        })
    };
    if let Some(Ok(id)) = found(&table().read().unwrap_or_else(PoisonError::into_inner).defs) {
        return Ok(id);
    }
    let mut table = table().write().unwrap_or_else(PoisonError::into_inner);
    let id = match found(&table.defs) {
        Some(Ok(id)) => return Ok(id),
        Some(Err(id)) => id,
        None => return Err(LumaError::InvalidShape("too many elementwise functions share one id".into())),
    };
    if table.defs.len() >= MAX_FUNCTIONS {
        return Err(LumaError::InvalidShape("too many elementwise functions".into()));
    }
    table.defs.insert(id, Arc::new(FnDef { name: name.to_owned(), source: source.to_owned(), arity, weight: AtomicU32::new(DEFAULT_WEIGHT.to_bits()) }));
    Ok(id)
}

/// The function `id`, which `register` returned.
pub(crate) fn def(id: u32) -> Arc<FnDef> {
    Arc::clone(&table().read().unwrap_or_else(PoisonError::into_inner).defs[&id])
}

/// The name of function `id` in the generated code.
pub(crate) fn fn_name(id: u32) -> String {
    def(id).name.clone()
}

/// The source of every function the instructions of `programs` call, once each, in id order.
pub(super) fn helpers<'a>(programs: impl IntoIterator<Item = &'a [Instr]>) -> String {
    let ids: BTreeSet<u32> = programs
        .into_iter()
        .flatten()
        .filter_map(|instr| match instr.op.kind {
            OpKind::Call { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    let mut text = String::new();
    for id in ids {
        text.push_str(&def(id).source);
        text.push('\n');
    }
    text
}
