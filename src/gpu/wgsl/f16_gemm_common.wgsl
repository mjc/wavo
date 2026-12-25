// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared params, core bindings, and epilogue for gemm_f16*.wgsl.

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
@group(0) @binding(3) var<storage, read> wf32: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> scales_u32: array<u32>;

fn scale_from_pair(sp_raw: u32, s_idx: u32) -> f32 {
  let sp = unpack2x16float(sp_raw);
  return select(sp.x, sp.y, (s_idx & 1u) != 0u);
}

fn q8_scale(s_idx: u32) -> f32 {
  return scale_from_pair(scales_u32[s_idx >> 1u], s_idx);
}

fn dequant_i8x4(word: u32, s: f32) -> vec4<f32> {
  return vec4<f32>(unpack4xI8(word)) * s;
}

fn unpack_f16x4(w: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

fn q8_dequant_at(col: u32, q: u32) -> vec4<f32> {
  let wb = w2[col * (p.k >> 3u) + (q >> 1u)];
  let word = select(wb.x, wb.y, (q & 1u) != 0u);
  let s_idx = col * (p.k >> 5u) + (q >> 3u);
  return dequant_i8x4(word, q8_scale(s_idx));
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

fn store_row_strided(m: u32, col0: u32, step: u32, acc: vec4<f32>) {
  if (m < p.m) {
    let row_offset = m * (p.n + p.dual);
    epilogue(row_offset, col0, acc.x);
    epilogue(row_offset, col0 + step, acc.y);
    epilogue(row_offset, col0 + 2u * step, acc.z);
    epilogue(row_offset, col0 + 3u * step, acc.w);
  }
}
