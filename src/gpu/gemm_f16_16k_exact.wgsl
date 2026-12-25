// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Exact F32 fallback for `gemm_f16_16k.wgsl`, launched indirectly only when a workgroup detects
// an activation outside finite binary16 range (`|a| >= 65520`, +/-inf, NaN). Kept in a separate
// module so the fallback loop does not inflate register usage in the hot `gemm_f16_16k` shader.

@group(0) @binding(3) var<storage, read> w2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wf16_u2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wf32: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> scales_u32: array<u32>;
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

@compute @workgroup_size(128)
fn exact_q8(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (!claim_wg(wg, nwg, lid)) {
    return;
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let col0 = wg.x * 64u + tx * 4u;
  let k4 = p.k >> 2u;
  let k8 = p.k >> 3u;
  let ks = p.k >> 5u;
  for (var ri = 0u; ri < 8u; ri++) {
    let row = m0 + ty + ri * 8u;
    if (row >= p.m) {
      continue;
    }
    let row_off = row * (p.n + p.dual);
    let a_off = row * k4;
    for (var ci = 0u; ci < 4u; ci++) {
      let col = col0 + ci;
      if (col < p.n) {
        var sum = 0.0;
        for (var q = 0u; q < k4; q++) {
          let wb = w2[col * k8 + (q >> 1u)];
          let word = select(wb.x, wb.y, (q & 1u) != 0u);
          let s_idx = col * ks + (q >> 3u);
          let sp = unpack2x16float(scales_u32[s_idx >> 1u]);
          let s = select(sp.x, sp.y, (s_idx & 1u) != 0u);
          sum += dot(half4(a4[a_off + q]), half4(vec4<f32>(unpack4xI8(word)) * s));
        }
        epilogue(row_off, col, sum);
      }
    }
  }
}

@compute @workgroup_size(128)
fn exact_f16(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (p.k == 0u) {
    let _unused = scales_u32[0];
    return;
  }
  if (!claim_wg(wg, nwg, lid)) {
    return;
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let col0 = wg.x * 64u + tx * 4u;
  let k4 = p.k >> 2u;
  for (var ri = 0u; ri < 8u; ri++) {
    let row = m0 + ty + ri * 8u;
    if (row >= p.m) {
      continue;
    }
    let row_off = row * (p.n + p.dual);
    let a_off = row * k4;
    for (var ci = 0u; ci < 4u; ci++) {
      let col = col0 + ci;
      if (col < p.n) {
        let w_off = col * k4;
        var sum = 0.0;
        for (var q = 0u; q < k4; q++) {
          let w = wf16_u2[w_off + q];
          sum += dot(half4(a4[a_off + q]), vec4(unpack2x16float(w.x), unpack2x16float(w.y)));
        }
        epilogue(row_off, col, sum);
      }
    }
  }
}

@compute @workgroup_size(128)
fn exact_f32(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (p.k == 0u) {
    let _unused = scales_u32[0];
    return;
  }
  if (!claim_wg(wg, nwg, lid)) {
    return;
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let col0 = wg.x * 64u + tx * 4u;
  let k4 = p.k >> 2u;
  for (var ri = 0u; ri < 8u; ri++) {
    let row = m0 + ty + ri * 8u;
    if (row >= p.m) {
      continue;
    }
    let row_off = row * (p.n + p.dual);
    let a_off = row * k4;
    for (var ci = 0u; ci < 4u; ci++) {
      let col = col0 + ci;
      if (col < p.n) {
        let w_off = col * k4;
        var sum = 0.0;
        for (var q = 0u; q < k4; q++) {
          sum += dot(half4(a4[a_off + q]), half4(wf32[w_off + q]));
        }
        epilogue(row_off, col, sum);
      }
    }
  }
}
