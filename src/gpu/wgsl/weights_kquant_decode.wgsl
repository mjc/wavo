// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Pure arithmetic and `scales`-only K-quant decoders: Q4_K, Q5_K, and Q6_K (no `w` binding).

fn q4k_u8x8(raw: u32) -> vec2<u32> {
  return vec2<u32>(raw & 0x0f0f0f0fu, (raw >> 4u) & 0x0f0f0f0fu);
}

fn q5k_u8x8(raw: u32, qh: u32) -> vec2<u32> {
  let lo = q4k_u8x8(raw);
  return vec2<u32>(
    lo.x | ((qh & 0x01010101u) << 4u),
    lo.y | ((qh & 0x02020202u) << 3u),
  );
}

fn q6k_u8x8(raw: u32, qh: u32) -> vec2<u32> {
  let lo = q4k_u8x8(raw);
  return vec2<u32>(
    lo.x | ((qh << 4u) & 0x30303030u),
    lo.y | ((qh << 2u) & 0x30303030u),
  );
}

fn q4k_u8x16(w0: u32, w1: u32) -> vec4<u32> {
  return vec4<u32>(q4k_u8x8(w0), q4k_u8x8(w1));
}

fn q5k_u8x16(w0: u32, w1: u32, qh: u32) -> vec4<u32> {
  let lo = q5k_u8x8(w0, qh);
  let hi = q4k_u8x8(w1);
  return vec4<u32>(
    lo,
    hi.x | ((qh & 0x04040404u) << 2u),
    hi.y | ((qh & 0x08080808u) << 1u),
  );
}

fn q6k_u8x16(w0: u32, w1: u32, qh: u32) -> vec4<u32> {
  let lo = q6k_u8x8(w0, qh);
  let hi = q4k_u8x8(w1);
  return vec4<u32>(
    lo,
    hi.x | (qh & 0x30303030u),
    hi.y | ((qh >> 2u) & 0x30303030u),
  );
}

fn q4k_q5k_dm_at(sb: u32, s_off: u32, s_sh: u32) -> vec2<f32> {
  let hd = unpack2x16float(scales[sb]);
  let si = sb + s_off;
  let scale = (scales[si + 1u] >> s_sh) & 255u;
  let min = (scales[si + 3u] >> s_sh) & 255u;
  return vec2(hd.x * f32(scale), hd.y * f32(min));
}

fn q4k_q5k_dm(x: u32) -> vec2<f32> {
  let sub = (x >> 5u) & 7u;
  return q4k_q5k_dm_at((x >> 8u) * 5u, sub >> 2u, (sub & 3u) * 8u);
}

fn q6k_scale_at(sb: u32, g_off: u32, g_sh: u32) -> f32 {
  let d = unpack2x16float(scales[sb]).x;
  let sc = f32(unpack4xI8(scales[sb + g_off] >> g_sh).x);
  return d * sc;
}

fn q6k_scale(x: u32) -> f32 {
  let g = ((x >> 4u) & 15u) + 2u;
  return q6k_scale_at((x >> 8u) * 5u, g >> 2u, (g & 3u) * 8u);
}
