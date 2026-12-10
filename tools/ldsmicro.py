#!/usr/bin/env python3
"""Shared-memory wavefronts of `ld.shared.v4.f32` for lane->address patterns (run under ncu)."""
import ctypes, itertools, sys, struct

PTX = """
.version 7.0
.target sm_80
.address_size 64
.visible .entry k(.param .u64 tbl, .param .u64 out)
{
  .reg .b32 %r<8>; .reg .b64 %rd<8>; .reg .f32 %f<8>; .reg .pred %p<2>;
  .shared .align 16 .b8 sm[8192];
  mov.u32 %r0, %tid.x;
  ld.param.u64 %rd0, [tbl];
  ld.param.u64 %rd1, [out];
  mul.wide.u32 %rd2, %r0, 4;
  add.u64 %rd3, %rd0, %rd2;
  ld.global.u32 %r1, [%rd3];
  mov.u32 %r2, sm;
  add.u32 %r1, %r1, %r2;
  mov.f32 %f4, 0f00000000;
  mov.u32 %r3, 0;
L:
  ld.volatile.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r1];
  add.f32 %f4, %f4, %f0;
  add.u32 %r3, %r3, 1;
  setp.lt.u32 %p0, %r3, 1000;
  @%p0 bra L;
  add.u64 %rd4, %rd1, %rd2;
  st.global.f32 [%rd4], %f4;
  ret;
}
"""

cu = ctypes.CDLL("libcuda.so.1")
cu.cuInit(0)
dev = ctypes.c_int(); cu.cuDeviceGet(ctypes.byref(dev), 0)
ctx = ctypes.c_void_p(); cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev); cu.cuCtxSetCurrent(ctx)
mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), PTX.encode() + b"\0"); assert r == 0, r
fn = ctypes.c_void_p(); assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"k") == 0
tbl = ctypes.c_uint64(); out = ctypes.c_uint64()
cu.cuMemAlloc_v2(ctypes.byref(tbl), 128); cu.cuMemAlloc_v2(ctypes.byref(out), 128)


NAMES = []


def launch(addrs, name):
    data = struct.pack("32I", *addrs)
    cu.cuMemcpyHtoD_v2(tbl, data, 128)
    a = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(tbl), ctypes.c_void_p), ctypes.cast(ctypes.byref(out), ctypes.c_void_p))
    r = cu.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, a, None)
    assert r == 0, r
    cu.cuCtxSynchronize()
    NAMES.append(name)


# every assignment of 3 lane bits to the "A" index (8 distinct 16-byte words) and the other 2 to the "B" index (4 words)
patterns = []
for abits in itertools.permutations(range(5), 3):
    bbits = [b for b in range(5) if b not in abits]
    for bperm in itertools.permutations(bbits):
        def a_idx(l, abits=abits): return sum(((l >> b) & 1) << i for i, b in enumerate(abits))
        def b_idx(l, bperm=bperm): return sum(((l >> b) & 1) << i for i, b in enumerate(bperm))
        patterns.append((f"A{''.join(map(str, abits))}B{''.join(map(str, bperm))}", a_idx, b_idx))
# extra: broadcast, all distinct, plain
launch([0] * 32, "broadcast")
launch([16 * l for l in range(32)], "distinct32")
for name, a_idx, b_idx in patterns:
    launch([16 * a_idx(l) for l in range(32)], "typeA_" + name)
    launch([16 * b_idx(l) for l in range(32)], "typeB_" + name)

import os
os.makedirs("out", exist_ok=True)
open("out/lds_names.txt", "w").write("\n".join(NAMES) + "\n")
