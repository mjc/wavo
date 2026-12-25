// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Exact F32 fallback for `gemm_f16_16k.wgsl`, launched indirectly only when a workgroup detects
// an activation outside finite binary16 range (`|a| >= 65520`, +/-inf, NaN). Kept in a separate
// module so the fallback loop does not inflate register usage in the hot `gemm_f16_16k` shader.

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
@group(0) @binding(5) var<storage, read_write> ovf_bits: array<atomic<u32>>;

var<workgroup> hit: u32;

fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

fn half4(v: vec4<f32>) -> vec4<f32> {
  return vec4(to_half(v.x), to_half(v.y), to_half(v.z), to_half(v.w));
}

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
