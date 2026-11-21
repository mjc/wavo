// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable GEMM on GPUs with shader-f16 (without cooperative matrices).
enable f16;

override WTYPE: u32;
override ROWS: u32 = 64u;

struct Params {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
  alpha: f32,
  dual: u32,
  offset: u32,
  src_k: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> a4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<u32>;
@group(0) @binding(4) var<storage, read> scales: array<u32>;

var<workgroup> at: array<vec4<f16>, 576>;
var<workgroup> wt: array<vec4<f16>, 512>;

fn gelu(x: f32) -> f32 {
  let z = abs(0.70710678118654752440 * x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * e);
}

fn store_one(i: u32, v: f32) {
  switch p.mode {
    case 1u: { c[i] = v / (1.0 + exp(-v)); }
    case 2u: { c[i] = max(v, 0.0); }
    case 3u: { c[i] += p.alpha * v; }
    case 4u: { c[i] = gelu(v); }
    case 5u: { c[i] += gelu(v); }
    case 6u: { c[i] = tanh(clamp(v, -10.0, 10.0)); }
    default: { c[i] = v; }
  }
}

fn epilogue(m: u32, n: u32, acc: f32) {
  if (n >= p.n) {
    return;
  }
  let i = m * (p.n + p.dual) + n;
  store_one(i, acc + bias[n]);
  if (n < p.dual) {
    c[i + p.n] = acc + bias[p.n + n];
  }
}

fn store_strided(m: u32, n0: u32, acc: vec4<f32>) {
  if (m < p.m) {
    epilogue(m, n0, acc.x);
    epilogue(m, n0 + 16u, acc.y);
    epilogue(m, n0 + 32u, acc.z);
    epilogue(m, n0 + 48u, acc.w);
  }
}

struct Q4Fetch {
  a0: vec4<f16>,
  a1: vec4<f16>,
  w_bits: u32,
  dm: vec2<f32>,
}

fn q4_fetch(m0: u32, n0: u32, k0: u32, lid: u32) -> Q4Fetch {
  var f: Q4Fetch;
  let r = m0 + lid / 8u;
  let k = k0 + 4u * (lid % 8u);
  if (r < p.m) {
    f.a0 = vec4<f16>(a4[(r * p.k + k) / 4u]);
  }
  if (ROWS == 64u && r + 32u < p.m) {
    f.a1 = vec4<f16>(a4[((r + 32u) * p.k + k) / 4u]);
  }
  let n = n0 + lid / 4u;
  if (n < p.n) {
    let x = n * p.k + k0 + 8u * (lid % 4u);
    f.w_bits = w[x >> 3u];
    let si = (x >> 5u) << 1u;
    f.dm = vec2(bitcast<f32>(scales[si]), bitcast<f32>(scales[si + 1u]));
  }
  return f;
}

fn acc4(acc: f32, a: vec4<f16>, b: vec4<f16>) -> f32 {
  var s = acc;
  s = fma(f32(a.x), f32(b.x), fma(f32(a.y), f32(b.y), s));
  s = fma(f32(a.z), f32(b.z), fma(f32(a.w), f32(b.w), s));
  return s;
}

fn acc4_row(acc: vec4<f32>, a: vec4<f16>, b0: vec4<f16>, b1: vec4<f16>, b2: vec4<f16>, b3: vec4<f16>) -> vec4<f32> {
  return vec4(acc4(acc.x, a, b0), acc4(acc.y, a, b1), acc4(acc.z, a, b2), acc4(acc.w, a, b3));
}

@compute @workgroup_size(256)
fn gemm_q4k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * 64u;
  let m0 = wg.y * ROWS;
  let tx = lid % 16u;
  let ty = lid / 16u;
  var c0: vec4<f32>;
  var c1: vec4<f32>;
  var c2: vec4<f32>;
  var c3: vec4<f32>;
  let ar = lid / 8u;
  let ak = lid % 8u;
  let col = lid / 4u;
  let kw = lid % 4u;
  var f = q4_fetch(m0, n0, 0u, lid);
  for (var k0 = 0u; k0 < p.k; k0 += 32u) {
    at[ar * 9u + ak] = f.a0;
    if (ROWS == 64u) {
      at[(ar + 32u) * 9u + ak] = f.a1;
    }
    let b = f.w_bits;
    let lo = vec4(f32(b & 15u), f32((b >> 4u) & 15u), f32((b >> 8u) & 15u), f32((b >> 12u) & 15u)) * f.dm.x - f.dm.y;
    let hi = vec4(f32((b >> 16u) & 15u), f32((b >> 20u) & 15u), f32((b >> 24u) & 15u), f32((b >> 28u) & 15u)) * f.dm.x - f.dm.y;
    wt[(2u * kw) * 64u + col] = vec4<f16>(lo);
    wt[(2u * kw + 1u) * 64u + col] = vec4<f16>(hi);
    if (k0 + 32u < p.k) {
      f = q4_fetch(m0, n0, k0 + 32u, lid);
    }
    workgroupBarrier();
    for (var kq = 0u; kq < 8u; kq++) {
      let a0 = at[ty * 9u + kq];
      let a1 = at[(ty + 16u) * 9u + kq];
      let b0 = wt[kq * 64u + tx];
      let b1 = wt[kq * 64u + tx + 16u];
      let b2 = wt[kq * 64u + tx + 32u];
      let b3 = wt[kq * 64u + tx + 48u];
      c0 = acc4_row(c0, a0, b0, b1, b2, b3);
      c1 = acc4_row(c1, a1, b0, b1, b2, b3);
      if (ROWS == 64u) {
        let a2 = at[(ty + 32u) * 9u + kq];
        let a3 = at[(ty + 48u) * 9u + kq];
        c2 = acc4_row(c2, a2, b0, b1, b2, b3);
        c3 = acc4_row(c3, a3, b0, b1, b2, b3);
      }
    }
    workgroupBarrier();
  }
  store_strided(m0 + ty, n0 + tx, c0);
  store_strided(m0 + ty + 16u, n0 + tx, c1);
  if (ROWS == 64u) {
    store_strided(m0 + ty + 32u, n0 + tx, c2);
    store_strided(m0 + ty + 48u, n0 + tx, c3);
  }
}
