// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Block layout helpers and f32 decoders for GGUF tensor types.

use half::f16;

/// Codes 0..31 from a Q5 high-bit word and the sixteen low nibbles that follow it.
fn q5_codes_from(qh_qs: &[u8]) -> [u8; 32] {
  let qh = u32::from_le_bytes([qh_qs[0], qh_qs[1], qh_qs[2], qh_qs[3]]);
  let mut codes = [0u8; 32];
  for j in 0..16 {
    let byte = qh_qs[4 + j];
    codes[j] = (byte & 0x0f) | (((qh >> j) & 1) << 4) as u8;
    codes[j + 16] = (byte >> 4) | (((qh >> (j + 16)) & 1) << 4) as u8;
  }
  codes
}

/// Codes 0..31 of one ggml Q5_0 block, in weight order. The block is an f16 scale, four high-bit
/// bytes, then sixteen low nibbles.
pub(crate) fn q5_codes(block: &[u8; 22]) -> [u8; 32] {
  q5_codes_from(&block[2..])
}

/// Codes 0..31 of one ggml Q5_1 block. The block is an f16 scale, an f16 minimum, then the same
/// high bits and low nibbles as Q5_0.
pub(crate) fn q5_1_codes(block: &[u8; 24]) -> [u8; 32] {
  q5_codes_from(&block[4..])
}

/// `codes` packed little-endian, five bits each, then four zero bytes. A group of four starts at
/// bit `group * 20`, and the padding keeps that group's load inside the 24 bytes.
fn pack5(codes: [u8; 32]) -> [u8; 24] {
  let mut out = [0u8; 24];
  let mut acc = 0u64;
  let mut bits = 0;
  let mut at = 0;
  for code in codes {
    acc |= u64::from(code) << bits;
    bits += 5;
    while bits >= 8 {
      out[at] = acc as u8;
      acc >>= 8;
      bits -= 8;
      at += 1;
    }
  }
  out
}

/// The Q5_0 block's codes in the packed layout `pack5` describes.
pub(crate) fn q5_packed(block: &[u8; 22]) -> [u8; 24] {
  pack5(q5_codes(block))
}

/// The Q5_1 block's codes in the same packed layout.
pub(crate) fn q5_1_packed(block: &[u8; 24]) -> [u8; 24] {
  pack5(q5_1_codes(block))
}

/// Nibbles of one Q4 block, in weight order. `qs` stores weight `j` in the low nibble and weight
/// `j + 16` in the high nibble.
pub(crate) fn q4_codes(qs: &[u8; 16]) -> [u8; 32] {
  let mut codes = [0u8; 32];
  for j in 0..16 {
    codes[j] = qs[j] & 0x0f;
    codes[j + 16] = qs[j] >> 4;
  }
  codes
}

/// `qs` repacked so weight `i` is the nibble at bit `i * 4`. Sixteen bytes, no padding.
pub(crate) fn q4_packed(qs: &[u8; 16]) -> [u8; 16] {
  let mut out = [0u8; 16];
  for (i, code) in q4_codes(qs).into_iter().enumerate() {
    out[i / 2] |= code << ((i % 2) * 4);
  }
  out
}

/// Q4_0 codes in the `q4_packed` layout. The block is an f16 scale, then the nibbles.
pub(crate) fn q4_0_packed(block: &[u8; 18]) -> [u8; 16] {
  let qs: &[u8; 16] = block[2..].try_into().unwrap();
  q4_packed(qs)
}

/// Q4_1 codes in the `q4_packed` layout. The block is an f16 scale, an f16 minimum, then the
/// nibbles.
pub(crate) fn q4_1_packed(block: &[u8; 20]) -> [u8; 16] {
  let qs: &[u8; 16] = block[4..].try_into().unwrap();
  q4_packed(qs)
}

/// 6-bit scale and minimum of sub-block `j` (0..8) from a Q4_K block's 12 scale bytes.
pub(crate) fn scale_min_k4(scales: &[u8; 12], j: usize) -> (u8, u8) {
  if j < 4 {
    (scales[j] & 63, scales[j + 4] & 63)
  } else {
    let scale = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
    let min = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    (scale, min)
  }
}

/// Codes 0..15 of one Q4_K block, in weight order. Each 32 bytes hold one group of 32 in the low
/// nibbles and the next group in the high nibbles.
pub(crate) fn q4k_codes(qs: &[u8; 128]) -> [u8; 256] {
  let mut codes = [0u8; 256];
  for j in (0..256).step_by(64) {
    for l in 0..32 {
      let byte = qs[j / 2 + l];
      codes[j + l] = byte & 0x0f;
      codes[j + l + 32] = byte >> 4;
    }
  }
  codes
}

/// Q4_K nibbles in weight order, 128 bytes per 256 weights.
pub(crate) fn q4k_packed(block: &[u8; 144]) -> [u8; 128] {
  let qs: &[u8; 128] = block[16..].try_into().unwrap();
  let codes = q4k_codes(qs);
  let mut out = [0u8; 128];
  for (i, code) in codes.into_iter().enumerate() {
    out[i / 2] |= code << ((i % 2) * 4);
  }
  out
}

/// Signed codes −32..31 of one Q6_K block, in weight order. `ql` holds the low 4 bits, `qh` the
/// high 2 bits. For half `ip` and lane `il`, the four weights are `128·ip + il + {0,32,64,96}`.
pub(crate) fn q6k_codes(block: &[u8; 210]) -> [i8; 256] {
  let mut codes = [0i8; 256];
  for ip in 0..2 {
    for il in 0..32 {
      let ql0 = block[64 * ip + il];
      let ql32 = block[64 * ip + 32 + il];
      let qh = block[128 + 32 * ip + il];
      let at = 128 * ip + il;
      codes[at] = ((ql0 & 0x0f) | ((qh & 3) << 4)) as i8 - 32;
      codes[at + 32] = ((ql32 & 0x0f) | (((qh >> 2) & 3) << 4)) as i8 - 32;
      codes[at + 64] = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) as i8 - 32;
      codes[at + 96] = ((ql32 >> 4) | (((qh >> 6) & 3) << 4)) as i8 - 32;
    }
  }
  codes
}

/// Q6_K codes in weight order as i8, already minus 32. 256 bytes per block.
#[cfg(test)]
pub(crate) fn q6k_packed(block: &[u8; 210]) -> [u8; 256] {
  q6k_codes(block).map(|c| c as u8)
}

/// Codes 0..31 of one Q5_K block, in weight order. Each group of 64 stores 32 low nibbles beside
/// the next 32 in the high nibbles. `qh[l]` holds the fifth bit of weight `l` in each group of 32.
pub(crate) fn q5k_codes(block: &[u8; 176]) -> [u8; 256] {
  let qh = &block[16..48];
  let qs = &block[48..];
  let mut codes = [0u8; 256];
  for g in 0..8 {
    for l in 0..32 {
      let byte = qs[32 * (g / 2) + l];
      let nibble = if g % 2 == 0 { byte & 0x0f } else { byte >> 4 };
      codes[g * 32 + l] = nibble + 16 * ((qh[l] >> g) & 1);
    }
  }
  codes
}

/// Packs 256 low 4-bit nibbles into 128 bytes so each `u32` word holds 8 weights: byte `b`
/// holds weight `b` in its low nibble and weight `b + 4` in its high nibble, letting the GPU
/// unpack two consecutive `vec4`s with `unpack4xU8(w & 0x0f0f0f0f)` and `(w >> 4) & 0x0f0f0f0f`.
fn pack_low4_interleaved(codes: &[u8; 256], out: &mut [u8]) {
  for g in 0..32 {
    for b in 0..4 {
      let lo = codes[8 * g + b] & 0x0f;
      let hi = codes[8 * g + 4 + b] & 0x0f;
      out[4 * g + b] = lo | (hi << 4);
    }
  }
}

/// Q4_K low nibbles in interleaved 8-weight word order (`pack_low4_interleaved`), 128 bytes.
pub(crate) fn q4k_packed_gpu(block: &[u8; 144]) -> [u8; 128] {
  let qs: &[u8; 128] = block[16..].try_into().unwrap();
  let codes = q4k_codes(qs);
  let mut out = [0u8; 128];
  pack_low4_interleaved(&codes, &mut out);
  out
}

/// Packs the upper bits (`bits` = 1 for Q5_K, 2 for Q6_K) of 256 codes into a planar tail:
/// each `u32` covers `32 / bits` weights, with byte `b` holding weights `4 * g + b`.
fn pack_high_plane(codes: &[u8; 256], out: &mut [u8], bits: usize) {
  let per_word = 32 / bits;
  let groups = 8 / bits;
  let mask = (1u8 << bits) - 1;
  for sub in 0..(256 / per_word) {
    for b in 0..4 {
      let mut byte = 0u8;
      for g in 0..groups {
        byte |= ((codes[per_word * sub + 4 * g + b] >> 4) & mask) << (g * bits);
      }
      out[4 * sub + b] = byte;
    }
  }
}

/// Q5_K codes packed planar for the GPU: 128 bytes of interleaved low nibbles, then 32 bytes of
/// high bits (one `u32` per 32 weights: byte `b`, bit `g` holds weight `4 * g + b`).
pub(crate) fn q5k_packed_gpu(block: &[u8; 176]) -> [u8; 160] {
  let codes = q5k_codes(block);
  let mut out = [0u8; 160];
  pack_low4_interleaved(&codes, &mut out[..128]);
  pack_high_plane(&codes, &mut out[128..], 1);
  out
}

/// Q6_K unsigned codes (`code + 32`, 0..63) packed planar for the GPU: 128 bytes of interleaved
/// low nibbles, then 64 bytes of high 2-bit crumbs (one `u32` per 16 weights: byte `b`, bits
/// `2 * g .. 2 * g + 2` hold weight `4 * g + b`).
pub(crate) fn q6k_packed_gpu(block: &[u8; 210]) -> [u8; 192] {
  let codes = q6k_codes(block).map(|c| (c + 32) as u8);
  let mut out = [0u8; 192];
  pack_low4_interleaved(&codes, &mut out[..128]);
  pack_high_plane(&codes, &mut out[128..], 2);
  out
}

/// Superblock f16 scale and minimum, then the eight decoded scales and eight decoded minimums.
/// Shared by Q4_K and Q5_K, whose first 16 bytes match.
pub(crate) fn q4k_q5k_scales(first16: &[u8; 16]) -> [u8; 20] {
  let mut out = [0u8; 20];
  out[..4].copy_from_slice(&first16[..4]);
  let scales: &[u8; 12] = first16[4..16].try_into().unwrap();
  for j in 0..8 {
    let (scale, min) = scale_min_k4(scales, j);
    out[4 + j] = scale;
    out[12 + j] = min;
  }
  out
}

/// Superblock f16 scale and minimum, then the eight decoded scales and eight decoded minimums.
/// The first 16 bytes match a Q4_K block.
#[cfg(test)]
pub(crate) fn q5k_scales(block: &[u8; 176]) -> [u8; 20] {
  q4k_q5k_scales(block[..16].try_into().unwrap())
}

/// `(d · scale, dmin · min)` for each group of 32 in one Q4_K block.
pub(crate) fn q4k_group_dm(block: &[u8; 144]) -> [(f32, f32); 8] {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let min = f16::from_le_bytes([block[2], block[3]]).to_f32();
  let scales: &[u8; 12] = block[4..16].try_into().unwrap();
  std::array::from_fn(|j| {
    let (scale, m) = scale_min_k4(scales, j);
    (d * scale as f32, min * m as f32)
  })
}

/// [`q4k_group_dm`] as little-endian f32 pairs, 8 bytes per group, group order.
#[cfg(test)]
pub(crate) fn q4k_dm_bytes(block: &[u8; 144]) -> [u8; 64] {
  let mut out = [0u8; 64];
  for (j, (d, m)) in q4k_group_dm(block).into_iter().enumerate() {
    out[8 * j..8 * j + 4].copy_from_slice(&d.to_le_bytes());
    out[8 * j + 4..8 * j + 8].copy_from_slice(&m.to_le_bytes());
  }
  out
}

/// f16 superblock scale, then the sixteen i8 scales, then two zero bytes.
pub(crate) fn q6k_scales(block: &[u8; 210]) -> [u8; 20] {
  let mut out = [0u8; 20];
  out[..2].copy_from_slice(&block[208..210]);
  out[2..18].copy_from_slice(&block[192..208]);
  out
}

/// One F32 block: a little-endian f32.
pub(super) fn decode_f32(block: &[u8], out: &mut [f32]) {
  out[0] = f32::from_le_bytes(block.try_into().unwrap());
}

/// One F16 block: a little-endian f16.
pub(super) fn decode_f16(block: &[u8], out: &mut [f32]) {
  out[0] = f16::from_le_bytes(block.try_into().unwrap()).to_f32();
}

/// One BF16 block: the high 16 bits of an f32.
pub(super) fn decode_bf16(block: &[u8], out: &mut [f32]) {
  out[0] = f32::from_bits((u16::from_le_bytes(block.try_into().unwrap()) as u32) << 16);
}

pub(super) fn decode_q8_0(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  for (o, &q) in out.iter_mut().zip(&block[2..]) {
    *o = q as i8 as f32 * d;
  }
}

pub(super) fn decode_q5_0(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  for (o, c) in out.iter_mut().zip(q5_codes(block.try_into().unwrap())) {
    *o = (c as i32 - 16) as f32 * d;
  }
}

pub(super) fn decode_q4_0(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let qs: &[u8; 16] = block[2..].try_into().unwrap();
  for (o, c) in out.iter_mut().zip(q4_codes(qs)) {
    *o = (c as i32 - 8) as f32 * d;
  }
}

pub(super) fn decode_q4_1(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
  let qs: &[u8; 16] = block[4..].try_into().unwrap();
  for (o, c) in out.iter_mut().zip(q4_codes(qs)) {
    *o = c as f32 * d + m;
  }
}

pub(super) fn decode_q5_1(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
  for (o, c) in out.iter_mut().zip(q5_1_codes(block.try_into().unwrap())) {
    *o = c as f32 * d + m;
  }
}

pub(super) fn decode_q4_k(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let min = f16::from_le_bytes([block[2], block[3]]).to_f32();
  let scales: &[u8; 12] = block[4..16].try_into().unwrap();
  let qs: &[u8; 128] = block[16..].try_into().unwrap();
  let codes = q4k_codes(qs);
  for j in 0..8 {
    let (scale, m) = scale_min_k4(scales, j);
    let (d1, m1) = (d * scale as f32, min * m as f32);
    for l in 0..32 {
      out[j * 32 + l] = d1 * codes[j * 32 + l] as f32 - m1;
    }
  }
}

pub(super) fn decode_q5_k(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let min = f16::from_le_bytes([block[2], block[3]]).to_f32();
  let scales: &[u8; 12] = block[4..16].try_into().unwrap();
  let codes = q5k_codes(block.try_into().unwrap());
  for j in 0..8 {
    let (scale, m) = scale_min_k4(scales, j);
    let (d1, m1) = (d * scale as f32, min * m as f32);
    for l in 0..32 {
      out[j * 32 + l] = d1 * codes[j * 32 + l] as f32 - m1;
    }
  }
}

pub(super) fn decode_q6_k(block: &[u8], out: &mut [f32]) {
  let d = f16::from_le_bytes([block[208], block[209]]).to_f32();
  let scales: &[u8; 16] = block[192..208].try_into().unwrap();
  let codes = q6k_codes(block.try_into().unwrap());
  for i in 0..256 {
    out[i] = d * scales[i / 16] as i8 as f32 * codes[i] as f32;
  }
}
