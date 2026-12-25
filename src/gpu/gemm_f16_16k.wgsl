// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Compact portable GEMM on GPUs with shader-f16 and small workgroup memory (< 24 KiB, e.g.
// PowerVR BXM-8-256: 16 KiB shared, 128-lane wavefronts). Single-buffered K=8 tiles in 2 KiB
// `vec4<f16>` LDS (+ 4 B overflow flag) with 128 threads (8 rows x 4 cols each), paired activation
// staging (`at[ar * 2 + ak]`), and in-register 4x4 weight transpose into F32 outer-product
// accumulators. F16 weights load as `vec2<u32>` + `unpack2x16float` to avoid slow 16-bit SSBO
// loads on mobile drivers. Overflow (`|a| >= 65520`, +/-inf, NaN) is detected on IEEE-754 f32 bits
// because drivers like PowerVR saturate `vec4<f16>(65520.0)` to finite `65504.0`; overflowing
// workgroups skip writing `c` and record themselves for `gemm_f16_16k_exact.wgsl` via indirect
// dispatch so the exact loop never inflates register usage here.
enable f16;

override ROWS: u32 = 64u;

struct Params {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
  alpha: f32,
  dual: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> a4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> w2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wf16_u2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wf32: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> ovf_ind: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> ovf_bits: array<atomic<u32>>;

var<workgroup> at: array<vec4<f16>, 128>;
var<workgroup> wt: array<vec4<f16>, 128>;
var<workgroup> a_ovf: atomic<u32>;

fn gelu(x: f32) -> f32 {
  let z = abs(0.70710678118654752440 * x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * e);
}

fn swish_r(v: f32) -> f32 {
  let u = 0.683202862739563 * v - 0.31602001190185547;
  return u / (1.0 + exp(-u)) - 0.012898006476461887 * v + 0.133248575988922;
}

fn swish_l(v: f32) -> f32 {
  let u = 0.639521598815918 * v - 2.087040662765503;
  return u / (1.0 + exp(-u)) - 0.021007252857089043 * v + 0.2303316444158554;
}

fn store_one(i: u32, v: f32) {
  switch p.mode {
    case 1u: { c[i] = v / (1.0 + exp(-v)); }
    case 2u: { c[i] = max(v, 0.0); }
    case 3u: { c[i] += p.alpha * v; }
    case 4u: { c[i] = gelu(v); }
    case 5u: { c[i] += gelu(v); }
    case 6u: { c[i] = tanh(clamp(v, -10.0, 10.0)); }
    case 7u: { c[i] = swish_r(v); }
    case 8u: { c[i] = swish_l(v); }
    default: { c[i] = v; }
  }
}

fn epilogue(row_offset: u32, n: u32, acc: f32) {
  if (n >= p.n) {
    return;
  }
  let i = row_offset + n;
  store_one(i, acc + bias[n]);
  if (n < p.dual) {
    c[i + p.n] = acc + bias[p.n + n];
  }
}

fn store_row(m: u32, col0: u32, acc: vec4<f32>) {
  if (m < p.m) {
    let row_offset = m * (p.n + p.dual);
    epilogue(row_offset, col0, acc.x);
    epilogue(row_offset, col0 + 1u, acc.y);
    epilogue(row_offset, col0 + 2u, acc.z);
    epilogue(row_offset, col0 + 3u, acc.w);
  }
}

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
  store_row(r, col0, acc.c0);
  store_row(r + 8u, col0, acc.c1);
  store_row(r + 16u, col0, acc.c2);
  store_row(r + 24u, col0, acc.c3);
  store_row(r + 32u, col0, acc.c4);
  store_row(r + 40u, col0, acc.c5);
  store_row(r + 48u, col0, acc.c6);
  store_row(r + 56u, col0, acc.c7);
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

@compute @workgroup_size(128)
fn gemm_q8(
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
    let sp = unpack2x16float(sp_raw);
    let sv = select(sp.x, sp.y, (s_idx & 1u) != 0u);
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
      wt[ak * 64u + ar] = vec4<f16>(vec4<f32>(unpack4xI8(word)) * sv);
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

@compute @workgroup_size(128)
fn gemm_w_f16(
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
    let w = wf16_u2[w_off + nk];
    wt[ak * 64u + ar] = vec4<f16>(vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)));
    workgroupBarrier();
    acc = mac_k8(tx, ty, acc);
    workgroupBarrier();
  }
  if (mark_ovf(wg, nwg, lid, max_bits)) {
    return;
  }
  store_tile(m0, n0 + tx * 4u, ty, acc);
}

@compute @workgroup_size(128)
fn gemm_w_f32(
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
    wt[ak * 64u + ar] = vec4<f16>(wf32[w_off + nk]);
    workgroupBarrier();
    acc = mac_k8(tx, ty, acc);
    workgroupBarrier();
  }
  if (mark_ovf(wg, nwg, lid, max_bits)) {
    return;
  }
  store_tile(m0, n0 + tx * 4u, ty, acc);
}
