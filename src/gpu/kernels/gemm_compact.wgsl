// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section gemm_f16_16k_tile
// Compact portable GEMM tile helpers on GPUs with shader-f16 and small workgroup memory
// (< 24 KiB, e.g. PowerVR BXM-8-256: 16 KiB shared, 128-lane wavefronts). Single-buffered K=8
// tiles in 2 KiB `vec4<f16>` LDS (+ 4 B overflow flag) with 128 threads.

var<workgroup> at: array<vec4<f16>, 128>;
var<workgroup> wt: array<vec4<f16>, 128>;
var<workgroup> a_ovf: atomic<u32>;

struct Acc {
  c0: vec4<f32>,
  c1: vec4<f32>,
  c2: vec4<f32>,
  c3: vec4<f32>,
  c4: vec4<f32>,
  c5: vec4<f32>,
  c6: vec4<f32>,
  c7: vec4<f32>,
}

fn mac_k8(tx: u32, ty: u32, init: Acc) -> Acc {
  var c0 = init.c0;
  var c1 = init.c1;
  var c2 = init.c2;
  var c3 = init.c3;
  var c4 = init.c4;
  var c5 = init.c5;
  var c6 = init.c6;
  var c7 = init.c7;
  for (var q = 0u; q < 2u; q++) {
    let wb_i = q * 64u + tx * 4u;
    let r0 = vec4<f32>(wt[wb_i]);
    let r1 = vec4<f32>(wt[wb_i + 1u]);
    let r2 = vec4<f32>(wt[wb_i + 2u]);
    let r3 = vec4<f32>(wt[wb_i + 3u]);
    let b0 = vec4(r0.x, r1.x, r2.x, r3.x);
    let b1 = vec4(r0.y, r1.y, r2.y, r3.y);
    let b2 = vec4(r0.z, r1.z, r2.z, r3.z);
    let b3 = vec4(r0.w, r1.w, r2.w, r3.w);
    let ao = ty * 2u + q;
    let a0 = vec4<f32>(at[ao]);
    c0 = fma(vec4(a0.x), b0, c0); c0 = fma(vec4(a0.y), b1, c0); c0 = fma(vec4(a0.z), b2, c0); c0 = fma(vec4(a0.w), b3, c0);
    let a1 = vec4<f32>(at[ao + 16u]);
    c1 = fma(vec4(a1.x), b0, c1); c1 = fma(vec4(a1.y), b1, c1); c1 = fma(vec4(a1.z), b2, c1); c1 = fma(vec4(a1.w), b3, c1);
    let a2 = vec4<f32>(at[ao + 32u]);
    c2 = fma(vec4(a2.x), b0, c2); c2 = fma(vec4(a2.y), b1, c2); c2 = fma(vec4(a2.z), b2, c2); c2 = fma(vec4(a2.w), b3, c2);
    let a3 = vec4<f32>(at[ao + 48u]);
    c3 = fma(vec4(a3.x), b0, c3); c3 = fma(vec4(a3.y), b1, c3); c3 = fma(vec4(a3.z), b2, c3); c3 = fma(vec4(a3.w), b3, c3);
    let a4v = vec4<f32>(at[ao + 64u]);
    c4 = fma(vec4(a4v.x), b0, c4); c4 = fma(vec4(a4v.y), b1, c4); c4 = fma(vec4(a4v.z), b2, c4); c4 = fma(vec4(a4v.w), b3, c4);
    let a5 = vec4<f32>(at[ao + 80u]);
    c5 = fma(vec4(a5.x), b0, c5); c5 = fma(vec4(a5.y), b1, c5); c5 = fma(vec4(a5.z), b2, c5); c5 = fma(vec4(a5.w), b3, c5);
    let a6 = vec4<f32>(at[ao + 96u]);
    c6 = fma(vec4(a6.x), b0, c6); c6 = fma(vec4(a6.y), b1, c6); c6 = fma(vec4(a6.z), b2, c6); c6 = fma(vec4(a6.w), b3, c6);
    let a7 = vec4<f32>(at[ao + 112u]);
    c7 = fma(vec4(a7.x), b0, c7); c7 = fma(vec4(a7.y), b1, c7); c7 = fma(vec4(a7.z), b2, c7); c7 = fma(vec4(a7.w), b3, c7);
  }
  return Acc(c0, c1, c2, c3, c4, c5, c6, c7);
}

fn store_tile(m0: u32, col0: u32, ty: u32, acc: Acc) {
  let r = m0 + ty;
  store_row_strided(r, col0, 1u, acc.c0);
  store_row_strided(r + 8u, col0, 1u, acc.c1);
  store_row_strided(r + 16u, col0, 1u, acc.c2);
  store_row_strided(r + 24u, col0, 1u, acc.c3);
  store_row_strided(r + 32u, col0, 1u, acc.c4);
  store_row_strided(r + 40u, col0, 1u, acc.c5);
  store_row_strided(r + 48u, col0, 1u, acc.c6);
  store_row_strided(r + 56u, col0, 1u, acc.c7);
}

fn max_abs_bits(v: vec4<f32>, cur: u32) -> u32 {
  let b = bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu);
  return max(cur, max(max(b.x, b.y), max(b.z, b.w)));
}

fn mark_ovf(wg: vec3<u32>, nwg: vec3<u32>, lid: u32, max_bits: u32) -> bool {
  if (max_bits >= 0x477ff000u) {
    atomicStore(&a_ovf, 1u);
  }
  workgroupBarrier();
  if (atomicLoad(&a_ovf) != 0u) {
    if (lid == 0u) {
      let idx = wg.y * nwg.x + wg.x;
      atomicOr(&ovf_bits[idx >> 5u], 1u << (idx & 31u));
      atomicStore(&ovf_ind[0], nwg.x);
      atomicStore(&ovf_ind[1], nwg.y);
      atomicStore(&ovf_ind[2], 1u);
    }
    return true;
  }
  return false;
}

// @section gemm_f16_16k_exact_tile
// Shared workgroup claim helper for compact indirect exact F32 fallback kernels.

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

// @section gemm_f16_16k_q8
// Compact 16 KiB LDS F16-staged Q8_0 GEMM with indirect exact overflow recording.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let ks = p.k >> 5u;
  if (ks == 0u) {
    return;
  }
  if (lid == 0u) {
    atomicStore(&a_ovf, 0u);
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let n0 = wg.x * 64u;
  let k4 = p.k >> 2u;
  let k8 = p.k >> 3u;
  let ar = lid >> 1u;
  let ak = lid & 1u;
  let r = m0 + ar;
  let a_off = r * k4 + ak;
  let w_off = (n0 + ar) * k8;
  let s_off = (n0 + ar) * ks;
  var acc: Acc;
  var sp_raw = 0u;
  var max_bits = 0u;
  for (var blk = 0u; blk < ks; blk++) {
    let s_idx = s_off + blk;
    if ((s_idx & 1u) == 0u || blk == 0u) {
      sp_raw = scales_u32[s_idx >> 1u];
    }
    let sv = scale_from_pair(sp_raw, s_idx);
    for (var sub = 0u; sub < 4u; sub++) {
      let nk = blk * 8u + sub * 2u;
      var av = vec4<f32>(0.0);
      if (r < p.m) {
        av = a4[a_off + nk];
      }
      max_bits = max_abs_bits(av, max_bits);
      at[ar * 2u + ak] = vec4<f16>(av);
      let wb = w2[w_off + blk * 4u + sub];
      let word = select(wb.x, wb.y, ak != 0u);
      wt[ak * 64u + ar] = vec4<f16>(dequant_i8x4(word, sv));
      workgroupBarrier();
      acc = mac_k8(tx, ty, acc);
      workgroupBarrier();
    }
  }
  if (mark_ovf(wg, nwg, lid, max_bits)) {
    return;
  }
  store_tile(m0, n0 + tx * 4u, ty, acc);
}

// @section gemm_f16_16k_dense
// Compact 16 KiB LDS F16-staged dense (F16/F32) GEMM parameterized by `load_w_f16`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let steps = p.k >> 3u;
  if (steps == 0u) {
    let _unused = scales_u32[0];
    return;
  }
  if (lid == 0u) {
    atomicStore(&a_ovf, 0u);
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let n0 = wg.x * 64u;
  let k4 = p.k >> 2u;
  let ar = lid >> 1u;
  let ak = lid & 1u;
  let r = m0 + ar;
  let a_off = r * k4 + ak;
  let w_off = (n0 + ar) * k4 + ak;
  var acc: Acc;
  var max_bits = 0u;
  for (var st = 0u; st < steps; st++) {
    let nk = st * 2u;
    var av = vec4<f32>(0.0);
    if (r < p.m) {
      av = a4[a_off + nk];
    }
    max_bits = max_abs_bits(av, max_bits);
    at[ar * 2u + ak] = vec4<f16>(av);
    wt[ak * 64u + ar] = load_w_f16(w_off + nk);
    workgroupBarrier();
    acc = mac_k8(tx, ty, acc);
    workgroupBarrier();
  }
  if (mark_ovf(wg, nwg, lid, max_bits)) {
    return;
  }
  store_tile(m0, n0 + tx * 4u, ty, acc);
}

// @section gemm_f16_16k_exact_q8
// Indirect exact F32 fallback for compact Q8_0 GEMM.

@compute @workgroup_size(WG)
fn main(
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
          sum += dot(half4(a4[a_off + q]), half4(q8_dequant_at(col, q)));
        }
        epilogue(row_off, col, sum);
      }
    }
  }
}

// @section gemm_f16_16k_exact_dense
// Indirect exact F32 fallback for compact dense (F16/F32) GEMM parameterized by `load_w_exact`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (p.k == 0u) {
    let _unused = scales_u32[0];
  } else if (claim_wg(wg, nwg, lid)) {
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
            sum += dot(half4(a4[a_off + q]), load_w_exact(w_off + q));
          }
          epilogue(row_off, col, sum);
        }
      }
    }
  }
}

// @section compact_reset
// Resets the indirect dispatch args after a compact overflow exact pass.

@compute @workgroup_size(WG)
fn main() {
  if (ind[2] != 0u) { ind[0] = 0u; ind[1] = 0u; ind[2] = 0u; }
}
