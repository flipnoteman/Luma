//! WGSL front end: parses and validates user (or luma) WGSL with naga, reflects its bindings the
//! way a kernel launch needs them, and lowers the entry point and everything it calls to a
//! [`KernelModule`](super::ir::KernelModule).

mod ctx;
mod expr;
mod math;
mod module;
mod place;
mod reflect;
mod stmt;

pub use self::reflect::{parse_wgsl, used_bindings};

use crate::hal::BackendError;

/// WGSL appended to every kernel. Declarations are order independent in WGSL, so appending (not
/// prepending) keeps the line numbers of compile errors identical to the user's source and
/// leaves `enable` directives first.
pub const PRELUDE: &str = "
struct LumaGrid { size: vec3<u32>, _pad: u32 }
@group(0) @binding(0) var<uniform> luma: LumaGrid;
fn luma_idx2(i: u32, j: u32) -> u32 { return i + j * luma.size.x; }
fn luma_idx3(i: u32, j: u32, k: u32) -> u32 { return i + luma.size.x * (j + luma.size.y * k); }
";

/// Appended after [`PRELUDE`] to untrusted sources that mention `LumaView`.
pub const VIEW_PRELUDE: &str = "
struct LumaView { offset: u32, len: u32, _pad: vec2<u32>, stride: vec4<i32>, dims: vec4<u32> }
fn luma_view_idx2(v: LumaView, i: u32, j: u32) -> u32 {
    return u32(i32(v.offset) + v.stride.x * i32(i) + v.stride.y * i32(j));
}
fn luma_view_idx3(v: LumaView, i: u32, j: u32, k: u32) -> u32 {
    return u32(i32(v.offset) + v.stride.x * i32(i) + v.stride.y * i32(j) + v.stride.z * i32(k));
}
fn luma_view_idx4(v: LumaView, c: vec4<u32>) -> u32 {
    let d = vec4<i32>(c) * v.stride;
    return u32(i32(v.offset) + d.x + d.y + d.z + d.w);
}
fn luma_view_idx(v: LumaView, i: u32) -> u32 {
    let c0 = i % v.dims.x;
    let r0 = i / v.dims.x;
    let c1 = r0 % v.dims.y;
    let r1 = r0 / v.dims.y;
    let c2 = r1 % v.dims.z;
    let c3 = r1 / v.dims.z;
    return luma_view_idx4(v, vec4<u32>(c0, c1, c2, c3));
}
";

type R<T> = Result<T, BackendError>;

fn unsupported<T>(what: impl Into<String>) -> R<T> {
    Err(BackendError::Unsupported(what.into()))
}
