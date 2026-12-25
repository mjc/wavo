// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared core bindings and helpers for gemm_f16*.wgsl.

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

fn q8_dequant_at(col: u32, q: u32) -> vec4<f32> {
  let wb = w2[col * (p.k >> 3u) + (q >> 1u)];
  let word = select(wb.x, wb.y, (q & 1u) != 0u);
  let s_idx = col * (p.k >> 5u) + (q >> 3u);
  return dequant_i8x4(word, q8_scale(s_idx));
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
