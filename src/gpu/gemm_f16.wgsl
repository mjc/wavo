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
  split: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> a4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<u32>;
@group(0) @binding(4) var<storage, read> scales: array<vec2<f32>>;

var<workgroup> at: array<vec4<f16>, 576>;
var<workgroup> wt: array<vec4<f16>, 512>;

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

fn store_strided(m: u32, n0: u32, acc: vec4<f32>) {
  if (m < p.m) {
    let row_offset = m * (p.n + p.dual);
    epilogue(row_offset, n0, acc.x);
    epilogue(row_offset, n0 + 16u, acc.y);
    epilogue(row_offset, n0 + 32u, acc.z);
    epilogue(row_offset, n0 + 48u, acc.w);
  }
}

struct Q4Fetch {
  a0: vec4<f16>,
  a1: vec4<f16>,
  w_bits: u32,
  dm: vec2<f32>,
}

fn q4_fetch(r: u32, n: u32, a_idx0: u32, a_idx1: u32, w_idx: u32, s_idx: u32) -> Q4Fetch {
  var f: Q4Fetch;
  if (r < p.m) {
    f.a0 = vec4<f16>(a4[a_idx0]);
  }
  if (ROWS == 64u && r + 32u < p.m) {
    f.a1 = vec4<f16>(a4[a_idx1]);
  }
  if (n < p.n) {
    f.w_bits = w[w_idx];
    f.dm = scales[s_idx];
  }
  return f;
}

@compute @workgroup_size(256)
fn gemm_q4k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * 64u;
  let m0 = wg.y * ROWS;
  let m_off = select(0u, p.m, p.split > 0u && n0 >= p.split);
  let tx = lid % 16u;
  let ty = lid / 16u;
  var c0: vec4<f32>;
  var c1: vec4<f32>;
  var c2: vec4<f32>;
  var c3: vec4<f32>;
  let ar = lid / 8u;
  let ak = lid % 8u;
  let r = m0 + ar;
  let a_row0 = (r + m_off) * (p.k >> 2u) + ak;
  let a_row1 = (r + m_off + 32u) * (p.k >> 2u) + ak;

  let col = lid / 4u;
  let kw = lid % 4u;
  let n = n0 + col;
  let w_base = n * (p.k >> 3u) + kw;
  let s_base = n * (p.k >> 5u);

  var f = q4_fetch(r, n, a_row0, a_row1, w_base, s_base);
  let total_steps = p.k >> 5u;
  let at_row = ty * 9u;
  for (var k_step = 0u; k_step < total_steps; k_step++) {
    at[ar * 9u + ak] = f.a0;
    if (ROWS == 64u) {
      at[(ar + 32u) * 9u + ak] = f.a1;
    }
    let b = f.w_bits;
    let lo = vec4(f32(b & 15u), f32((b >> 4u) & 15u), f32((b >> 8u) & 15u), f32((b >> 12u) & 15u)) * f.dm.x - f.dm.y;
    let hi = vec4(f32((b >> 16u) & 15u), f32((b >> 20u) & 15u), f32((b >> 24u) & 15u), f32((b >> 28u) & 15u)) * f.dm.x - f.dm.y;
    wt[(2u * kw) * 64u + col] = vec4<f16>(lo);
    wt[(2u * kw + 1u) * 64u + col] = vec4<f16>(hi);
    let next_step = k_step + 1u;
    if (next_step < total_steps) {
      f = q4_fetch(
        r, n,
        a_row0 + (next_step << 3u),
        a_row1 + (next_step << 3u),
        w_base + (next_step << 2u),
        s_base + next_step,
      );
    }
    workgroupBarrier();
    for (var kq = 0u; kq < 8u; kq++) {
      let a_k = at_row + kq;
      let a0 = vec4<f32>(at[a_k]);
      let a1 = vec4<f32>(at[a_k + 144u]);
      var a2: vec4<f32>;
      var a3: vec4<f32>;
      if (ROWS == 64u) {
        a2 = vec4<f32>(at[a_k + 288u]);
        a3 = vec4<f32>(at[a_k + 432u]);
      }

      let w_k = kq * 64u + tx;
      let b0 = vec4<f32>(wt[w_k]);
      let b1 = vec4<f32>(wt[w_k + 16u]);
      let b2 = vec4<f32>(wt[w_k + 32u]);
      let b3 = vec4<f32>(wt[w_k + 48u]);

      c0.x += dot(a0, b0);
      c1.x += dot(a1, b0);
      if (ROWS == 64u) {
        c2.x += dot(a2, b0);
        c3.x += dot(a3, b0);
      }

      c0.y += dot(a0, b1);
      c1.y += dot(a1, b1);
      if (ROWS == 64u) {
        c2.y += dot(a2, b1);
        c3.y += dot(a3, b1);
      }

      c0.z += dot(a0, b2);
      c1.z += dot(a1, b2);
      if (ROWS == 64u) {
        c2.z += dot(a2, b2);
        c3.z += dot(a3, b2);
      }

      c0.w += dot(a0, b3);
      c1.w += dot(a1, b3);
      if (ROWS == 64u) {
        c2.w += dot(a2, b3);
        c3.w += dot(a3, b3);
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
