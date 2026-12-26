// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section weights_dense
// Shared dense/scalar weight helpers (`scale`, `src_stride`, `lane`) for F32/F16/Q8_0 and block32.

fn scale(block: u32) -> f32 {
  let s = unpack2x16float(scales[block / 2u]);
  return select(s.x, s.y, (block & 1u) == 1u);
}

fn src_stride() -> u32 {
  return select(p.k, p.src_k, p.src_k != 0u);
}

fn lane(v: vec4<f32>, x: u32) -> f32 {
  switch x & 3u {
    case 0u: { return v.x; }
    case 1u: { return v.y; }
    case 2u: { return v.z; }
    default: { return v.w; }
  }
}

// @section weights_block32_decode
// Pure arithmetic and `scales`-only decoders for 32-weight blocks (no `w` binding).

fn codes4(g: u32) -> vec4<f32> {
  return vec4(f32(g & 31u), f32((g >> 5u) & 31u), f32((g >> 10u) & 31u), f32((g >> 15u) & 31u));
}

fn nibbles4(bits: u32) -> vec4<f32> {
  return vec4(f32(bits & 15u), f32((bits >> 4u) & 15u), f32((bits >> 8u) & 15u), f32((bits >> 12u) & 15u));
}

fn dm(block: u32) -> vec2<f32> {
  return unpack2x16float(scales[block]);
}

// @section weights_block32
// 32-weight block quantized decoders: Q5_0, Q4_0, Q4_1, and Q5_1.

fn q5_word(x: u32) -> u32 {
  let block = x / 32u;
  let group = (x % 32u) / 4u;
  let bit = group * 20u;
  let byte = block * 24u + (bit >> 3u);
  let i = byte >> 2u;
  let s = (byte & 3u) * 8u;
  var word = w[i];
  if (s != 0u) {
    word = (word >> s) | (w[i + 1u] << (32u - s));
  }
  return word >> (bit & 7u);
}

fn q5_codes4(x: u32) -> vec4<f32> {
  return codes4(q5_word(x));
}

fn q5_4(x: u32) -> vec4<f32> {
  return (q5_codes4(x) - 16.0) * scale(x / 32u);
}

fn q4_codes4(x: u32) -> vec4<f32> {
  let block = x / 32u;
  let local = x % 32u;
  let word = w[block * 4u + local / 8u];
  return nibbles4((word >> ((local % 8u) * 4u)) & 0xFFFFu);
}

fn q4_4(x: u32) -> vec4<f32> {
  return (q4_codes4(x) - 8.0) * scale(x / 32u);
}

fn q41_4(x: u32) -> vec4<f32> {
  let s = dm(x / 32u);
  return q4_codes4(x) * s.x + s.y;
}

fn q51_4(x: u32) -> vec4<f32> {
  let s = dm(x / 32u);
  return q5_codes4(x) * s.x + s.y;
}

// Four weights of a 32-wide block of Q5_0, Q4_0, Q4_1 or Q5_1.
fn block32_4(x: u32) -> vec4<f32> {
  switch WTYPE {
    case 3u: { return q5_4(x); }
    case 4u: { return q4_4(x); }
    case 5u: { return q41_4(x); }
    default: { return q51_4(x); }
  }
}

// Four weights at `row`, `col` of a Q4 or Q5 matrix. A stored row shorter than `k` passes its
// width as `src_k`: the row's blocks use it as their stride, and columns from there on are zero.
// `src_k` is explicit because a caller that already applied the stride (embed) passes 0.
fn block32_at(row: u32, col: u32, src_k: u32) -> vec4<f32> {
  if (src_k == 0u) {
    return block32_4(row * p.k + col);
  }
  let e = row * src_k + col;
  return vec4<f32>(
    select(0.0, lane(block32_4(e & ~3u), e), col < src_k),
    select(0.0, lane(block32_4((e + 1u) & ~3u), e + 1u), col + 1u < src_k),
    select(0.0, lane(block32_4((e + 2u) & ~3u), e + 2u), col + 2u < src_k),
    select(0.0, lane(block32_4((e + 3u) & ~3u), e + 3u), col + 3u < src_k),
  );
}

// @section weights_kquant_decode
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

// @section weights_kquant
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

// @section weights
// Unified packed weight dispatcher over `weights_block32.wgsl` and `weights_kquant.wgsl`.

// Four weights at `row`, `col` of a packed matrix: Q4 and Q5 through block32_at, the k-quants
// whole, since a k-quant block spans 256 weights and a row is never padded.
fn packed_at(row: u32, col: u32, src_k: u32) -> vec4<f32> {
  let x = row * p.k + col;
  switch WTYPE {
    case 7u: { return q4k_4(x); }
    case 8u: { return q6k_4(x); }
    case 9u: { return q5k_4(x); }
    default: { return block32_at(row, col, src_k); }
  }
}
