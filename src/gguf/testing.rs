// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Test-only quantizers, GGUF rewriters, and in-memory GGUF builders.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::f16;

use super::{Gguf, Info, Parse, Reader, Type, Value, ggml_id, scale_min_k4};
use crate::error::{Result, bail};

/// Eight 6-bit scales and eight 6-bit minimums packed into the 12 byte Q4_K scale field.
pub(crate) fn pack_scales_k4(scale: &[u8; 8], min: &[u8; 8]) -> [u8; 12] {
  let mut s = [0u8; 12];
  for j in 0..8 {
    if j < 4 {
      s[j] = scale[j];
      s[j + 4] = min[j];
    } else {
      s[j + 4] = (scale[j] & 0x0f) | ((min[j] & 0x0f) << 4);
      s[j - 4] |= (scale[j] >> 4) << 6;
      s[j] |= (min[j] >> 4) << 6;
    }
  }
  s
}

pub(super) fn pack_qs_k4(codes: &[u8; 256]) -> [u8; 128] {
  let mut qs = [0u8; 128];
  for j in (0..256).step_by(64) {
    for l in 0..32 {
      qs[j / 2 + l] = (codes[j + l] & 0x0f) | (codes[j + l + 32] << 4);
    }
  }
  qs
}

/// Superblock f16 scale and minimum, then the eight decoded scales and eight decoded minimums.
pub(super) fn q4k_scales(block: &[u8; 144]) -> [u8; 20] {
  let mut out = [0u8; 20];
  out[..4].copy_from_slice(&block[..4]);
  let scales: &[u8; 12] = block[4..16].try_into().unwrap();
  for j in 0..8 {
    let (scale, min) = scale_min_k4(scales, j);
    out[4 + j] = scale;
    out[12 + j] = min;
  }
  out
}

/// One Q5_K block in ggml's file layout, for tests. `codes` are 0..31 in weight order.
pub(crate) fn q5k_block(
  d: f32,
  dmin: f32,
  scale: &[u8; 8],
  min: &[u8; 8],
  codes: &[u8; 256],
) -> [u8; 176] {
  let mut block = [0u8; 176];
  block[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
  block[2..4].copy_from_slice(&f16::from_f32(dmin).to_le_bytes());
  block[4..16].copy_from_slice(&pack_scales_k4(scale, min));
  for g in 0..8 {
    for l in 0..32 {
      let code = codes[g * 32 + l];
      let qi = 32 * (g / 2) + l;
      if g % 2 == 0 {
        block[48 + qi] |= code & 0x0f;
      } else {
        block[48 + qi] |= (code & 0x0f) << 4;
      }
      block[16 + l] |= ((code >> 4) & 1) << g;
    }
  }
  block
}

/// Largest-magnitude element of a block, the first one when two tie.
fn first_max_abs(block: &[f32; 32]) -> f32 {
  let mut max = block[0];
  for &x in &block[1..] {
    if x.abs() > max.abs() {
      max = x;
    }
  }
  max
}

/// ggml's symmetric quantizer: scale is `max / -half` (Q4_0 uses 8, Q5_0 uses 16), and a code is
/// `trunc(x / scale + half + 0.5)` clipped to the code range.
fn symmetric_codes(block: &[f32; 32], half: f32) -> (f32, [u8; 32]) {
  let d = first_max_abs(block) / -half;
  let id = if d == 0.0 { 0.0 } else { 1.0 / d };
  let mut codes = [0u8; 32];
  for (code, &x) in codes.iter_mut().zip(block) {
    *code = (x * id + half + 0.5).trunc().clamp(0.0, half * 2.0 - 1.0) as u8;
  }
  (d, codes)
}

/// ggml's affine quantizer: scale is `(max - min) / steps` and the minimum is stored beside it.
/// A code is `trunc((x - min) / scale + 0.5)` clipped to `0..=steps`.
fn affine_codes(block: &[f32; 32], steps: f32) -> (f32, f32, [u8; 32]) {
  let (mut min, mut max) = (block[0], block[0]);
  for &x in &block[1..] {
    if x < min {
      min = x;
    }
    if x > max {
      max = x;
    }
  }
  let d = (max - min) / steps;
  let id = if d == 0.0 { 0.0 } else { 1.0 / d };
  let mut codes = [0u8; 32];
  for (code, &x) in codes.iter_mut().zip(block) {
    *code = ((x - min) * id + 0.5).trunc().clamp(0.0, steps) as u8;
  }
  (d, min, codes)
}

/// Low nibble of code `j` beside the low nibble of code `j + 16`.
fn nibble_pairs(codes: &[u8; 32]) -> [u8; 16] {
  let mut qs = [0u8; 16];
  for j in 0..16 {
    qs[j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
  }
  qs
}

/// High bit of each Q5 code, packed little-endian, and the low nibbles.
fn q5_file_bits(codes: &[u8; 32]) -> (u32, [u8; 16]) {
  let mut qh = 0u32;
  for j in 0..16 {
    qh |= ((codes[j] >> 4) as u32) << j;
    qh |= ((codes[j + 16] >> 4) as u32) << (j + 16);
  }
  (qh, nibble_pairs(codes))
}

/// ggml Q4_0 over `w`, whose length is a multiple of 32. The scale is stored as f16.
pub(crate) fn quantize_q4_0(w: &[f32]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(32));
  let mut out = Vec::with_capacity(w.len() / 32 * 18);
  for block in w.as_chunks::<32>().0 {
    let (d, codes) = symmetric_codes(block, 8.0);
    out.extend(f16::from_f32(d).to_le_bytes());
    out.extend(nibble_pairs(&codes));
  }
  out
}

/// ggml Q4_1 over `w`, whose length is a multiple of 32. The scale and the minimum are stored as
/// f16.
pub(crate) fn quantize_q4_1(w: &[f32]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(32));
  let mut out = Vec::with_capacity(w.len() / 32 * 20);
  for block in w.as_chunks::<32>().0 {
    let (d, min, codes) = affine_codes(block, 15.0);
    out.extend(f16::from_f32(d).to_le_bytes());
    out.extend(f16::from_f32(min).to_le_bytes());
    out.extend(nibble_pairs(&codes));
  }
  out
}

/// ggml Q5_0 over `w`, whose length is a multiple of 32. The scale is the largest-magnitude
/// element divided by −16 (the first one on a tie), stored as f16.
pub(crate) fn quantize_q5_0(w: &[f32]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(32));
  let mut out = Vec::with_capacity(w.len() / 32 * 22);
  for block in w.as_chunks::<32>().0 {
    let (d, codes) = symmetric_codes(block, 16.0);
    let (qh, qs) = q5_file_bits(&codes);
    out.extend(f16::from_f32(d).to_le_bytes());
    out.extend(qh.to_le_bytes());
    out.extend(qs);
  }
  out
}

/// ggml Q5_1 over `w`, whose length is a multiple of 32. The scale and the minimum are stored as
/// f16.
pub(crate) fn quantize_q5_1(w: &[f32]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(32));
  let mut out = Vec::with_capacity(w.len() / 32 * 24);
  for block in w.as_chunks::<32>().0 {
    let (d, min, codes) = affine_codes(block, 31.0);
    let (qh, qs) = q5_file_bits(&codes);
    out.extend(f16::from_f32(d).to_le_bytes());
    out.extend(f16::from_f32(min).to_le_bytes());
    out.extend(qh.to_le_bytes());
    out.extend(qs);
  }
  out
}

/// ggml Q4_K over `w`, whose length is a multiple of 256. Each group of 32 is an affine 4-bit
/// grid whose scale and minimum are then quantized to 6 bits against the largest in the block of
/// 256. A positive group minimum is pulled down to 0, so the stored minimum stays non-negative.
pub(crate) fn quantize_q4_k(w: &[f32]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(256));
  let mut out = Vec::with_capacity(w.len() / 256 * 144);
  for block in w.as_chunks::<256>().0 {
    let mut group_scale = [0f32; 8];
    let mut group_min = [0f32; 8];
    for j in 0..8 {
      let (scale, stored, _) = rtn_group(&block[j * 32..j * 32 + 32]);
      group_scale[j] = scale;
      group_min[j] = stored;
    }
    out.extend(pack_q4k(&group_scale, &group_min, block));
  }
  out
}

/// Q4_K with a per-input-channel importance. `channel_w` has one non-negative weight per column
/// of a row (`w.len() / row` rows). A group of 32 keeps the min/max grid, then tries nearby code
/// scales and keeps the one with the smaller weighted squared error. The 6-bit superblock scales
/// are the same as [`quantize_q4_k`].
pub(crate) fn quantize_q4_k_weighted(w: &[f32], row: usize, channel_w: &[f32]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(256) && row.is_multiple_of(32));
  debug_assert_eq!(channel_w.len(), row);
  let mut out = Vec::with_capacity(w.len() / 256 * 144);
  for (b, block) in w.as_chunks::<256>().0.iter().enumerate() {
    let origin = b * 256;
    let mut group_scale = [0f32; 8];
    let mut group_min = [0f32; 8];
    for j in 0..8 {
      let mut xs = [0f32; 32];
      let mut ws = [0f32; 32];
      for l in 0..32 {
        let i = origin + j * 32 + l;
        xs[l] = block[j * 32 + l];
        ws[l] = channel_w[i % row];
      }
      let (scale, stored, _) = weighted_group(&xs, &ws);
      group_scale[j] = scale;
      group_min[j] = stored;
    }
    out.extend(pack_q4k(&group_scale, &group_min, block));
  }
  out
}

/// Q4_K after a group-wise Hessian update along each row. `hinv` is the inverse of the damped
/// input Gram matrix, row-major, `row * row`. Each group of 32 is quantized with the round-to-
/// nearest grid. The remaining columns of that row move by `Hinv` so the update cancels that
/// group's error in the least-squares sense. Columns already visited stay as they were. A diagonal
/// `hinv` leaves the weights unchanged, so the bytes match [`quantize_q4_k`].
pub(crate) fn quantize_q4_k_gptq(w: &[f32], row: usize, hinv: &[f64]) -> Vec<u8> {
  debug_assert!(w.len().is_multiple_of(row) && row.is_multiple_of(32));
  debug_assert_eq!(hinv.len(), row * row);
  let mut data: Vec<f64> = w.iter().map(|&v| v as f64).collect();
  let rows = w.len() / row;
  for r in 0..rows {
    let values = &mut data[r * row..(r + 1) * row];
    for g in 0..row / 32 {
      let i0 = g * 32;
      let mut block = [0f32; 32];
      for t in 0..32 {
        block[t] = values[i0 + t] as f32;
      }
      let (scale, stored, _) = rtn_group(&block);
      let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
      let mut delta = [0f64; 32];
      for t in 0..32 {
        let code = if scale == 0.0 {
          0
        } else {
          ((values[i0 + t] as f32 + stored) * inv + 0.5).trunc().clamp(0.0, 15.0) as u8
        };
        let rec = code as f64 * scale as f64 - stored as f64;
        let pivot = hinv[(i0 + t) * row + i0 + t];
        let d = if pivot.abs() < 1e-18 { 0.0 } else { (values[i0 + t] - rec) / pivot };
        delta[t] = d;
        if d != 0.0 {
          let hrow = &hinv[(i0 + t) * row + i0 + t + 1..(i0 + t) * row + i0 + 32];
          for (slot, &h) in values[i0 + t + 1..i0 + 32].iter_mut().zip(hrow) {
            *slot -= d * h;
          }
        }
      }
      for t in 0..32 {
        let d = delta[t];
        if d == 0.0 {
          continue;
        }
        let hrow = &hinv[(i0 + t) * row + i0 + 32..(i0 + t) * row + row];
        for (slot, &h) in values[i0 + 32..].iter_mut().zip(hrow) {
          *slot -= d * h;
        }
      }
    }
  }
  quantize_q4_k(&data.iter().map(|&v| v as f32).collect::<Vec<_>>())
}

/// Round-to-nearest group: scale `(max - min) / 15`, stored minimum `-min` (0 when `min > 0`).
fn rtn_group(sub: &[f32]) -> (f32, f32, [u8; 32]) {
  let (mut min, mut max) = (sub[0], sub[0]);
  for &x in &sub[1..] {
    if x < min {
      min = x;
    }
    if x > max {
      max = x;
    }
  }
  if min > 0.0 {
    min = 0.0;
  }
  let scale = if max == min { 0.0 } else { (max - min) / 15.0 };
  let stored = -min;
  let mut codes = [0u8; 32];
  if scale != 0.0 {
    let id = 1.0 / scale;
    for (code, &x) in codes.iter_mut().zip(sub) {
      *code = ((x + stored) * id + 0.5).trunc().clamp(0.0, 15.0) as u8;
    }
  }
  (scale, stored, codes)
}

/// Weighted squared error over candidate scales. The code assignment still uses the group's
/// min and max; the weights choose the scale and the minimum among those candidates.
fn weighted_group(x: &[f32; 32], w: &[f32; 32]) -> (f32, f32, [u8; 32]) {
  let (scale, stored, codes) = rtn_group(x);
  let min = -stored;
  let max = x.iter().copied().fold(x[0], f32::max);
  if max == min {
    return (scale, stored, codes);
  }
  let mut best_scale = scale;
  let mut best_min = min;
  let mut best_codes = codes;
  let mut best_err = f64::MAX;
  let mut consider = |iscale: f32| {
    let mut codes = [0u8; 32];
    let (mut sum_w, mut sum_x, mut sum_l, mut sum_l2, mut sum_xl) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..32 {
      // Half up, so the min/max scale assigns the same codes as round-to-nearest.
      let l = (iscale * (x[i] - min) + 0.5).trunc().clamp(0.0, 15.0);
      codes[i] = l as u8;
      let wi = w[i].max(0.0) as f64;
      let li = l as f64;
      sum_w += wi;
      sum_x += wi * x[i] as f64;
      sum_l += wi * li;
      sum_l2 += wi * li * li;
      sum_xl += wi * li * x[i] as f64;
    }
    let det = sum_w * sum_l2 - sum_l * sum_l;
    let (scale, signed) = if det > 1e-12 {
      let mut scale = (sum_w * sum_xl - sum_x * sum_l) / det;
      let mut signed = (sum_l2 * sum_x - sum_l * sum_xl) / det;
      if signed > 0.0 {
        signed = 0.0;
        scale = if sum_l2 > 0.0 { sum_xl / sum_l2 } else { 0.0 };
      }
      (scale.max(0.0), signed)
    } else {
      (best_scale as f64, best_min as f64)
    };
    let mut err = 0.0;
    for i in 0..32 {
      let diff = scale * codes[i] as f64 + signed - x[i] as f64;
      err += w[i].max(0.0) as f64 * diff * diff;
    }
    if err < best_err {
      best_err = err;
      best_scale = scale as f32;
      best_min = signed as f32;
      best_codes = codes;
    }
  };
  let span = max - min;
  consider(15.0 / span);
  for step in 0..=20 {
    consider((-1.0 + 0.1 * step as f32 + 15.0) / span);
  }
  (best_scale, -best_min, best_codes)
}

/// One Q4_K block from the eight group scales and stored minimums.
fn pack_q4k(group_scale: &[f32; 8], group_min: &[f32; 8], block: &[f32; 256]) -> [u8; 144] {
  let max_scale = group_scale.iter().copied().fold(0.0, f32::max);
  let max_min = group_min.iter().copied().fold(0.0, f32::max);
  let d = f16::from_f32(if max_scale > 0.0 { max_scale / 63.0 } else { 0.0 });
  let dmin = f16::from_f32(if max_min > 0.0 { max_min / 63.0 } else { 0.0 });
  let (d_s, m_s) = (d.to_f32(), dmin.to_f32());
  let q6 = |x: f32| (x + 0.5).trunc().clamp(0.0, 63.0) as u8;
  let mut scale = [0u8; 8];
  let mut min = [0u8; 8];
  for j in 0..8 {
    scale[j] = if d_s == 0.0 { 0 } else { q6(group_scale[j] / d_s) };
    min[j] = if m_s == 0.0 { 0 } else { q6(group_min[j] / m_s) };
  }
  let mut codes = [0u8; 256];
  for j in 0..8 {
    let dq = d_s * scale[j] as f32;
    if dq == 0.0 {
      continue;
    }
    let dm = m_s * min[j] as f32;
    let id = 1.0 / dq;
    for l in 0..32 {
      let x = block[j * 32 + l];
      codes[j * 32 + l] = ((x + dm) * id + 0.5).trunc().clamp(0.0, 15.0) as u8;
    }
  }
  let mut out = [0u8; 144];
  out[..2].copy_from_slice(&d.to_le_bytes());
  out[2..4].copy_from_slice(&dmin.to_le_bytes());
  out[4..16].copy_from_slice(&pack_scales_k4(&scale, &min));
  out[16..].copy_from_slice(&pack_qs_k4(&codes));
  out
}

/// Q8_0 tensors rewritten as Q5_0 by [`write_q5_0`].
pub(crate) struct Q5Write {
  /// Tensors whose row length is a multiple of 32.
  pub converted: usize,
  /// Weights in those tensors.
  pub elements: usize,
  /// Bytes of the source file.
  pub src_bytes: u64,
  /// Bytes of the written file.
  pub dst_bytes: u64,
}

/// Q8_0 tensors rewritten by [`write_q4_k`].
pub(crate) struct Q4Write {
  /// Tensors stored as Q4_K.
  pub q4: usize,
  /// Weights in those tensors.
  pub q4_elements: usize,
  /// Tensors stored as Q5_0.
  pub q5: usize,
  /// Weights in those tensors.
  pub q5_elements: usize,
  /// Bytes of the source file.
  pub src_bytes: u64,
  /// Bytes of the written file.
  pub dst_bytes: u64,
}

/// Writes `src` to `dst`, re-quantizing each Q8_0 tensor to Q5_0 when its row length
/// (`len / dims.last()`) is a multiple of 32. The codes are round-to-nearest on the dequantized
/// Q8_0 values. Other tensors are copied. Metadata is copied; a `general.file_type` of 7 (mostly
/// Q8_0) becomes 8 (mostly Q5_0).
pub(crate) fn write_q5_0(src: &Path, dst: &Path) -> Result<Q5Write> {
  let wrote = rewrite(
    src,
    dst,
    |_, dims| {
      let row = row_len(dims);
      (row >= 32 && row.is_multiple_of(32)).then_some(Type::Q5_0)
    },
    |_, _, w| quantize_q4_k(w),
    Label::Q5,
  )?;
  Ok(Q5Write {
    converted: wrote.converted,
    elements: wrote.elements,
    src_bytes: wrote.src_bytes,
    dst_bytes: wrote.dst_bytes,
  })
}

/// Writes `src` to `dst`. A Q8_0 tensor whose row length is a multiple of 32 becomes Q4_K when
/// it holds a multiple of 256 weights and `q5` returns false. It becomes Q5_0 when `q5` returns
/// true, and when the count is not a multiple of 256. Blocks cover the flat tensor. The
/// contiguous axis does not have to be a multiple of 256. The codes are round-to-nearest on the
/// dequantized Q8_0 values. Other tensors are copied. A `general.file_type` of 7 becomes 14 when
/// every converted tensor is Q4_K, and 15 when any is Q5_0.
pub(crate) fn write_q4_k(src: &Path, dst: &Path, q5: impl Fn(&str) -> bool) -> Result<Q4Write> {
  write_q4_k_with(src, dst, q5, |_, _, w| quantize_q4_k(w))
}

/// [`write_q4_k`], with `quantize` producing the Q4_K bytes of one tensor. `row` is that tensor's
/// row length. The type choice is unchanged: Q4_K when the tensor holds a multiple of 256 weights
/// and `q5` returns false, otherwise Q5_0.
pub(crate) fn write_q4_k_with(
  src: &Path,
  dst: &Path,
  q5: impl Fn(&str) -> bool,
  quantize: impl Fn(&str, usize, &[f32]) -> Vec<u8>,
) -> Result<Q4Write> {
  let wrote = rewrite(
    src,
    dst,
    |name, dims| {
      let row = row_len(dims);
      if row < 32 || !row.is_multiple_of(32) {
        return None;
      }
      let n = dims.iter().product::<usize>();
      if q5(name) || !n.is_multiple_of(256) { Some(Type::Q5_0) } else { Some(Type::Q4_K) }
    },
    quantize,
    Label::Q4,
  )?;
  Ok(Q4Write {
    q4: wrote.q4,
    q4_elements: wrote.q4_elements,
    q5: wrote.q5,
    q5_elements: wrote.q5_elements,
    src_bytes: wrote.src_bytes,
    dst_bytes: wrote.dst_bytes,
  })
}

fn row_len(dims: &[usize]) -> usize {
  let n = dims.iter().product::<usize>();
  match dims.last() {
    Some(&d) if d > 0 => n / d,
    _ => 0,
  }
}

/// What a `general.file_type` of 7 is rewritten to.
enum Label {
  /// Mostly Q5_0, file type 8.
  Q5,
  /// Mostly Q4_K. File type 14 when every converted tensor is Q4_K, 15 when any is Q5_0.
  Q4,
}

struct Rewritten {
  converted: usize,
  elements: usize,
  q4: usize,
  q4_elements: usize,
  q5: usize,
  q5_elements: usize,
  src_bytes: u64,
  dst_bytes: u64,
}

/// Copies `src` to `dst`. `pick` chooses a new type for each Q8_0 tensor, or `None` to copy it.
fn rewrite(
  src: &Path,
  dst: &Path,
  pick: impl Fn(&str, &[usize]) -> Option<Type>,
  quantize_q4: impl Fn(&str, usize, &[f32]) -> Vec<u8>,
  label: Label,
) -> Result<Rewritten> {
  use std::io::Write;

  let src_bytes = std::fs::metadata(src)?.len();
  let g = Gguf::open(src)?;
  let align = match g.value("general.alignment") {
    Ok((_, Value::Int(a))) if a > 0 => a as usize,
    _ => 32,
  };

  let mut r = Reader { bytes: &g.head, pos: 0, len: src_bytes };
  if r.take(4).map_err(Parse::into_error)? != b"GGUF" {
    bail!("not a GGUF file");
  }
  let version = r.u32().map_err(Parse::into_error)?;
  if version != 3 {
    bail!("unsupported GGUF version {version}");
  }
  let n_tensors = r.u64().map_err(Parse::into_error)? as usize;
  let n_meta = r.u64().map_err(Parse::into_error)? as usize;
  let mut file_type = None;
  for _ in 0..n_meta {
    let n = r.u64().map_err(Parse::into_error)?;
    let key = std::str::from_utf8(r.take(n).map_err(Parse::into_error)?).unwrap_or("");
    let ty = r.u32().map_err(Parse::into_error)?;
    if key == "general.file_type" && (ty == 4 || ty == 5 || ty == 10 || ty == 11) {
      file_type = Some((r.pos, ty));
    }
    r.skip(ty).map_err(Parse::into_error)?;
  }
  let meta_end = r.pos;

  let mut converted = 0;
  let mut elements = 0;
  let mut q4 = 0;
  let mut q4_elements = 0;
  let mut q5 = 0;
  let mut q5_elements = 0;
  let mut tensors = Vec::with_capacity(n_tensors);
  for _ in 0..n_tensors {
    let name = r.string().map_err(Parse::into_error)?;
    let n_dims = r.u32().map_err(Parse::into_error)? as usize;
    let dims = (0..n_dims)
      .map(|_| r.u64().map(|d| d as usize).map_err(Parse::into_error))
      .collect::<Result<Vec<_>>>()?;
    let id = r.u32().map_err(Parse::into_error)?;
    let Some(ty) = Type::from_ggml(id) else { bail!("tensor {name}: unsupported ggml type {id}") };
    _ = r.u64().map_err(Parse::into_error)?;
    let n = dims.iter().product::<usize>();
    let row = row_len(&dims);
    let tensor = g.tensor(&name, &dims)?;
    let dest = if ty == Type::Q8_0 { pick(&name, &dims) } else { None };
    let (ty, bytes) = if let Some(dest) = dest {
      let values = tensor.to_f32()?;
      let row_ok = row >= 32 && row.is_multiple_of(32);
      let bytes = match dest {
        Type::Q5_0 if row_ok => {
          q5 += 1;
          q5_elements += n;
          quantize_q5_0(&values)
        }
        Type::Q4_K if row_ok && n.is_multiple_of(256) => {
          q4 += 1;
          q4_elements += n;
          quantize_q4(&name, row, &values)
        }
        other => bail!("tensor {name}: {n} weights cannot be stored as {other:?}"),
      };
      converted += 1;
      elements += n;
      (dest, bytes)
    } else {
      let Some(len) = ty.bytes(&dims) else {
        bail!("tensor {name}: invalid size for {dims:?} {ty:?}");
      };
      let mut bytes = vec![0u8; len];
      if !bytes.is_empty() {
        tensor.read(bytes.len(), |off, piece| {
          bytes[off..off + piece.len()].copy_from_slice(piece);
        })?;
      }
      (ty, bytes)
    };
    if ty.bytes(&dims) != Some(bytes.len()) {
      bail!("tensor {name}: {} bytes for {n} {ty:?} weights", bytes.len());
    }
    tensors.push((name, dims, ty, bytes));
  }

  let mut offset = 0usize;
  let placed: Vec<_> = tensors
    .into_iter()
    .map(|(name, dims, ty, bytes)| {
      offset = offset.next_multiple_of(align);
      let at = offset;
      offset += bytes.len();
      (name, dims, ty, at, bytes)
    })
    .collect();

  let mut header = g.head[..meta_end].to_vec();
  let replacement = match label {
    Label::Q5 => Some(8u64),
    Label::Q4 if q5 > 0 => Some(15),
    Label::Q4 if q4 > 0 => Some(14),
    Label::Q4 => None,
  };
  if let Some(id) = replacement
    && let Some((pos, ty)) = file_type
  {
    let width = if ty == 10 || ty == 11 { 8 } else { 4 };
    let cur = if width == 8 {
      u64::from_le_bytes(header[pos..pos + 8].try_into().unwrap())
    } else {
      u32::from_le_bytes(header[pos..pos + 4].try_into().unwrap()) as u64
    };
    if cur == 7 {
      header[pos..pos + width].copy_from_slice(&id.to_le_bytes()[..width]);
    }
  }
  for (name, dims, ty, at, _) in &placed {
    let name = name.as_bytes();
    header.extend((name.len() as u64).to_le_bytes());
    header.extend(name);
    header.extend((dims.len() as u32).to_le_bytes());
    for d in dims {
      header.extend((*d as u64).to_le_bytes());
    }
    header.extend(ggml_id(*ty).to_le_bytes());
    header.extend((*at as u64).to_le_bytes());
  }
  header.resize(header.len().next_multiple_of(align), 0);

  let mut file = std::io::BufWriter::new(File::create(dst)?);
  file.write_all(&header)?;
  let mut cursor = 0usize;
  for (_, _, _, at, bytes) in &placed {
    if *at > cursor {
      file.write_all(&vec![0u8; at - cursor])?;
    }
    file.write_all(bytes)?;
    cursor = at + bytes.len();
  }
  file.flush()?;
  Ok(Rewritten {
    converted,
    elements,
    q4,
    q4_elements,
    q5,
    q5_elements,
    src_bytes,
    dst_bytes: (header.len() + cursor) as u64,
  })
}

/// A metadata value for [`Gguf::with_meta`] in tests.
#[derive(Clone, Debug)]
pub(crate) enum TestValue {
  U32(u32),
  F32(f32),
  Str(&'static str),
  ArrI32(Vec<i32>),
  ArrStr(Vec<&'static str>),
}

impl TestValue {
  fn type_id(&self) -> u32 {
    match self {
      Self::U32(_) => 4,
      Self::F32(_) => 6,
      Self::Str(_) => 8,
      Self::ArrI32(_) | Self::ArrStr(_) => 9,
    }
  }

  fn write(&self, out: &mut Vec<u8>) {
    match self {
      Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
      Self::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
      Self::Str(s) => write_str(out, s),
      Self::ArrI32(items) => {
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for v in items {
          out.extend_from_slice(&v.to_le_bytes());
        }
      }
      Self::ArrStr(items) => {
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
          write_str(out, s);
        }
      }
    }
  }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
  out.extend_from_slice(&(s.len() as u64).to_le_bytes());
  out.extend_from_slice(s.as_bytes());
}

impl Gguf {
  /// An in-memory file holding only metadata `(key, value)` entries, for tests of the readers
  /// that do not touch tensor data.
  pub(crate) fn with_meta(meta: &[(&str, TestValue)]) -> Self {
    let mut head = Vec::new();
    let mut map = HashMap::new();
    for (key, value) in meta {
      write_str(&mut head, key);
      let ty = value.type_id();
      head.extend_from_slice(&ty.to_le_bytes());
      let pos = head.len();
      value.write(&mut head);
      map.insert((*key).to_string(), (ty, pos));
    }
    Self { file: None, head, meta: map, tensors: HashMap::new(), data: 0 }
  }

  /// An in-memory file holding `(name, ggml dims, type, data)` tensors, for tests.
  pub(crate) fn with_tensors(tensors: &[(&str, &[usize], Type, &[u8])]) -> Self {
    let mut head = Vec::new();
    let mut infos = HashMap::new();
    for &(name, dims, ty, data) in tensors {
      let (offset, size) = (head.len(), data.len());
      infos.insert(name.to_string(), Info { dims: dims.to_vec(), ty: Ok(ty), offset, size });
      head.extend_from_slice(data);
    }
    Self { file: None, head, meta: HashMap::new(), tensors: infos, data: 0 }
  }
}
