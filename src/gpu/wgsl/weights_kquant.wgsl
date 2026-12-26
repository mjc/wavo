// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// 256-weight K-quant `w`-indexed loaders: Q4_K, Q5_K, and Q6_K (direct bit-mask/shift parity).

fn q4k_codes4(x: u32) -> vec4<f32> {
  let p = q4k_u8x8(w[x >> 3u]);
  return vec4<f32>(unpack4xU8(select(p.x, p.y, (x & 4u) != 0u)));
}

fn q4k_4(x: u32) -> vec4<f32> {
  let s = q4k_q5k_dm(x);
  return q4k_codes4(x) * s.x - s.y;
}

fn q6k_4(x: u32) -> vec4<f32> {
  let block = x >> 8u;
  let local = x & 255u;
  let base_w = block * 48u;
  let qh = w[base_w + 32u + (local >> 4u)] >> ((local & 8u) >> 1u);
  let p = q6k_u8x8(w[base_w + (local >> 3u)], qh);
  let c = select(p.x, p.y, (local & 4u) != 0u);
  return (vec4<f32>(unpack4xU8(c)) - 32.0) * q6k_scale(x);
}

fn q5k_4(x: u32) -> vec4<f32> {
  let block = x >> 8u;
  let local = x & 255u;
  let base_w = block * 40u;
  let qh = w[base_w + 32u + (local >> 5u)] >> ((local >> 2u) & 6u);
  let p = q5k_u8x8(w[base_w + (local >> 3u)], qh);
  let c = select(p.x, p.y, (local & 4u) != 0u);
  let s = q4k_q5k_dm(x);
  return vec4<f32>(unpack4xU8(c)) * s.x - s.y;
}
