// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Exact F32 fallback for `gemm_f16_16k.wgsl`, launched indirectly only when a workgroup detects
// an activation outside finite binary16 range (`|a| >= 65520`, +/-inf, NaN). Kept in a separate
// module so the fallback loop does not inflate register usage in the hot `gemm_f16_16k` shader.

@group(0) @binding(3) var<storage, read> wf16_u2: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> ovf_bits: array<atomic<u32>>;

var<workgroup> hit: u32;

fn claim_wg(wg: vec3<u32>, nwg: vec3<u32>, lid: u32) -> bool {
  if (lid == 0u) {
    let idx = wg.y * nwg.x + wg.x;
    let mask = 1u << (idx & 31u);
    let prev = atomicAnd(&ovf_bits[idx >> 5u], ~mask);
    hit = select(0u, 1u, (prev & mask) != 0u);
  }
  workgroupBarrier();
  return hit != 0u;
}
