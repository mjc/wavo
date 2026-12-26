// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Weight storage, packing and uploads for linear and convolution layers.

#[cfg(all(test, feature = "hub"))]
use std::sync::PoisonError;
use std::sync::atomic::Ordering;

#[cfg(all(test, feature = "hub"))]
use super::WeightBytes;
use super::formats::{self, PackedWeight, WeightClass};
use super::{Buffer, GemmWeight, Gpu};
use crate::error::{Error, Result, bail};
use crate::gguf::{Tensor, Type};

/// Uploaded weights of a [`Linear`] layer, pairing packed data with its required block scales.
pub(super) enum LinearWeight {
  F32(Buffer),
  F16(Buffer),
  Q8_0 {
    data: Buffer,
    scales: Buffer,
  },
  /// A packed quantized type: its packed format, weight data and block scales.
  Quant {
    kind: PackedWeight,
    data: Buffer,
    scales: Buffer,
  },
}

impl LinearWeight {
  pub(super) const fn kind(&self) -> GemmWeight {
    match self {
      Self::F32(_) => GemmWeight::F32,
      Self::F16(_) => GemmWeight::F16,
      Self::Q8_0 { .. } => GemmWeight::Q8_0,
      Self::Quant { kind, .. } => kind.gemm_weight(),
    }
  }

  pub(super) const fn buffer(&self) -> &Buffer {
    match self {
      Self::F32(b) | Self::F16(b) | Self::Q8_0 { data: b, .. } | Self::Quant { data: b, .. } => b,
    }
  }

  pub(super) const fn scales(&self) -> Option<&Buffer> {
    match self {
      Self::Q8_0 { scales, .. } | Self::Quant { scales, .. } => Some(scales),
      Self::F32(_) | Self::F16(_) => None,
    }
  }
}

/// A linear layer `y = x·Wᵀ + b` with `W` row-major `[n][k]`, kept in its GGUF type. Q8_0 is
/// int8 data (4 per u32) plus one f16 scale per 32 weights. Q5_0 and Q5_1 are 5-bit codes in
/// weight order, 24 bytes per 32. Q4_0 and Q4_1 are nibbles in weight order, 16 bytes per 32.
/// Q4_K is interleaved 8-weight nibble words (`byte b` = weights `b` low, `b + 4` high; 128 bytes
/// per 256), plus a 20-byte scale record (f16 scale, f16 minimum, eight decoded scales and eight
/// minimums). Q6_K is planar unsigned 6-bit codes (`code + 32`: 128 bytes of interleaved nibbles,
/// 64 bytes of high 2-bit crumbs, 192 bytes per 256), plus an f16 superblock scale and sixteen i8
/// scales (20 bytes). Q5_K is planar 5-bit codes 0..31 (128 bytes of interleaved nibbles, 32 bytes
/// of high bits, 160 bytes per 256), plus the 20-byte scale record.
/// The file's 5-bit codes are expanded at upload.
/// Q8_0, Q5_0 and Q4_0 share one f16 scale per block. Q4_1 and Q5_1 store an f16 minimum beside it.
pub struct Linear {
  /// Rows of `W`, padded to a multiple of 64 for the tile reads.
  pub(super) n: usize,
  /// Output columns: the rows of `W` when a multiple of 32, else `n`.
  pub(super) cols: usize,
  /// GEMM inner size: the stored row rounded up to a multiple of 32.
  pub(super) k: usize,
  /// Stored Q4 or Q5 row width when it is shorter than `k`. 0 when the stored row is already
  /// `k` wide.
  pub(super) src_k: usize,
  /// Outputs written a second time after the `cols` others, with their own bias.
  pub(super) dual: usize,
  /// Whether every weight in `W` is guaranteed finite within binary16 range (`|w| <= 65504`).
  pub(super) fits_f16: bool,
  pub(super) weight: LinearWeight,
  pub(super) bias: Buffer,
}

impl Linear {
  /// Output columns: the rows of `W` (padded to a multiple of 64 unless a multiple of 32), and
  /// the dual outputs.
  pub fn width(&self) -> usize {
    self.cols + self.dual
  }
}

/// One contiguous same-type slice of a split [`StackedLinear`] projection.
pub(crate) struct LinearSlice {
  pub(super) linear: Linear,
  pub(super) col_off: usize,
  pub(super) cols: usize,
}

/// One or more consecutive same-type [`Linear`] projections stacked into a single output width.
/// Single-type models store [`Self::Single`] (zero extra dispatch or scratch); mixed-type
/// `Q4_K_M` models store [`Self::Split`], keeping each tensor in its original GGUF quantization
/// without re-quantizing or inflating.
pub(crate) enum StackedLinear {
  Single(Linear),
  Split { parts: Vec<LinearSlice>, total: usize, scratch_width: usize },
}

impl StackedLinear {
  /// Output width of the stacked projection.
  pub(crate) fn width(&self) -> usize {
    match self {
      Self::Single(l) => l.width(),
      Self::Split { total, .. } => *total,
    }
  }

  /// Required scratch width per row when split (`0` when single).
  pub(crate) fn scratch_width(&self) -> usize {
    match self {
      Self::Single(_) => 0,
      Self::Split { scratch_width, .. } => *scratch_width,
    }
  }
}

/// Per-channel weights and biases: a LayerNorm's gain and bias, a per-channel affine `x·w + b`, or
/// a depthwise conv's taps and bias.
pub struct Channels {
  pub(super) w: Buffer,
  pub(super) b: Buffer,
}

/// The norm after the Conformer conv module's depthwise conv.
#[derive(Clone, Copy, PartialEq)]
pub enum ConvNorm {
  LayerNorm,
  /// `x·g + b`: BatchNorm folded at load.
  Affine,
}

#[derive(Clone, Copy)]
pub enum Epilogue {
  Bias,
  Silu,
  Relu,
  /// `c += alpha · (a·Wᵀ + b)`
  Residual(f32),
  Gelu,
  /// `c += GELU(a·Wᵀ + b)`
  GeluResidual,
  Tanh,
  /// GigaAM Zapformer's SwishR: `silu(0.6832·v − 0.3160) − 0.01290·v + 0.1332`.
  SwishR,
  /// GigaAM Zapformer's SwishL (its ConvNeXt block): `silu(0.6395·v − 2.0870) − 0.02101·v +
  /// 0.2303`.
  SwishL,
}

impl Epilogue {
  /// Shared MSL epilogue mode constant names and integer values.
  pub(in crate::gpu) const MSL_MODES: [(&'static str, u32); 9] = [
    ("EPI_BIAS", 0),
    ("EPI_SILU", 1),
    ("EPI_RELU", 2),
    ("EPI_RESIDUAL", 3),
    ("EPI_GELU", 4),
    ("EPI_GELU_RESIDUAL", 5),
    ("EPI_TANH", 6),
    ("EPI_SWISH_R", 7),
    ("EPI_SWISH_L", 8),
  ];

  /// The kernels' mode and alpha.
  pub(super) fn params(self) -> [u32; 2] {
    let mode = |i: usize| Self::MSL_MODES[i].1;
    match self {
      Epilogue::Bias => [mode(0), 0],
      Epilogue::Silu => [mode(1), 0],
      Epilogue::Relu => [mode(2), 0],
      Epilogue::Residual(alpha) => [mode(3), alpha.to_bits()],
      Epilogue::Gelu => [mode(4), 0],
      Epilogue::GeluResidual => [mode(5), 0],
      Epilogue::Tanh => [mode(6), 0],
      Epilogue::SwishR => [mode(7), 0],
      Epilogue::SwishL => [mode(8), 0],
    }
  }
}

impl Gpu {
  /// A weight buffer of `size` bytes whose first `len` the caller writes through `Fill::slice`,
  /// then hands to `filled`; the rest stays zero.
  fn fill(&self, size: usize, len: usize) -> Result<Fill> {
    let staged = !self.weights.contains(wgpu::BufferUsages::MAP_WRITE);
    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: size.max(4).next_multiple_of(4) as u64,
      usage: self.weights,
      mapped_at_creation: !staged,
    });
    if !staged {
      let view = View::Mapped(buffer.get_mapped_range_mut(..)?);
      return Ok(Fill { buffer, view });
    }
    // A copy is 4-byte aligned: the bytes past `len` up to that are zeros.
    let aligned = len.max(1).next_multiple_of(4);
    let size = wgpu::BufferSize::new(aligned as u64).unwrap();
    let mut view = (self.queue.write_buffer_with(&buffer, 0, size))
      .ok_or_else(|| Error::Gpu(format!("staging {aligned} bytes for a weight buffer failed")))?;
    view.slice(len..).copy_from_slice(&[0; 3][..aligned - len]);
    Ok(Fill { buffer, view: View::Staged(view) })
  }

  /// The buffer of a `fill` once written. Without unified memory wgpu copies the staging buffer
  /// into it with the next submission, so every 16 MB of them are submitted right away: the
  /// copies run while the rest of the model loads, and at most the last 16 MB in the first call.
  fn filled(&self, f: Fill) -> Buffer {
    let Fill { buffer, view } = f;
    match view {
      View::Mapped(view) => {
        drop(view);
        buffer.unmap();
      }
      View::Staged(view) => {
        let len = view.len() as u64;
        drop(view);
        if self.pending.fetch_add(len, Ordering::Relaxed) + len >= 16 << 20 {
          self.pending.store(0, Ordering::Relaxed);
          self.queue.submit([]);
        }
      }
    }
    buffer
  }

  pub fn upload(&self, data: &[f32]) -> Result<Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let mut f = self.fill(bytes.len(), bytes.len())?;
    f.slice(0..bytes.len()).copy_from_slice(bytes);
    Ok(self.filled(f))
  }

  /// Uploads weights `[.., n_i]` of one type and inner size, stacked along n, with the bias of
  /// the stacked rows, or zeros when `bias` is empty. The GEMM computes 64 outputs at a time, so
  /// the rows are padded with zeros to a multiple of 64. Outputs past the rows are not written
  /// when the rows are a multiple of 32 (d 288), else they are `epilogue(0)` up to the padding. A
  /// bias with `dual` more values has the first `dual` outputs written again after the others
  /// with those biases (one q with two position biases).
  pub fn linear(&self, weights: &[Tensor], bias: &[f32]) -> Result<Linear> {
    self.upload_linear(weights, bias, false)
  }

  /// Like [`linear`](Self::linear), zero-padding `k` up to a multiple of 32 for models whose
  /// inner dimension is not 32-aligned.
  pub(crate) fn linear_padded(&self, weights: &[Tensor], bias: &[f32]) -> Result<Linear> {
    self.upload_linear(weights, bias, true)
  }

  /// Uploads biasless `[k, rows_i]` weights, grouping consecutive tensors of the same GGUF type
  /// so mixed-type `Q4_K_M` projections stay packed in their original types.
  pub(crate) fn linear_grouped(&self, weights: &[Tensor]) -> Result<StackedLinear> {
    if weights.is_empty() {
      bail!("linear_grouped needs at least one tensor");
    }
    let k = weights[0].len() / weights[0].dims.last().unwrap();
    let mut parts = Vec::new();
    let mut col = 0usize;
    let mut i = 0usize;
    while i < weights.len() {
      let ty = weights[i].ty;
      let mut j = i + 1;
      while j < weights.len() && weights[j].ty == ty {
        j += 1;
      }
      let run = &weights[i..j];
      let run_rows: usize = run.iter().map(|t| *t.dims.last().unwrap()).sum();
      if run.iter().any(|t| t.len() / t.dims.last().unwrap() != k) {
        bail!("stacked weights differ in shape");
      }
      let linear = self.upload_linear(run, &[], false)?;
      parts.push(LinearSlice { linear, col_off: col, cols: run_rows });
      col += run_rows;
      i = j;
    }
    if parts.len() == 1 {
      return Ok(StackedLinear::Single(parts.pop().unwrap().linear));
    }
    let scratch_width = parts.iter().map(|p| p.linear.width()).max().unwrap_or(0);
    Ok(StackedLinear::Split { parts, total: col, scratch_width })
  }

  /// Uploads two biasless `[k, rows]` weights row-interleaved as `[a_0, b_0, a_1, b_1, ...]` so a
  /// fused SwiGLU matvec reads each paired `up`/`gate` row contiguously.
  pub fn linear_interleaved(&self, a: &Tensor, b: &Tensor) -> Result<Linear> {
    let k = a.len() / a.dims.last().unwrap();
    let half_rows = *a.dims.last().unwrap();
    let k_b = b.len() / b.dims.last().unwrap();
    if a.ty != b.ty || k != k_b || *b.dims.last().unwrap() != half_rows {
      bail!("interleaved weights differ in type or shape");
    }
    if !k.is_multiple_of(32) {
      bail!("linear layer {k}→{}: needs k % 32 == 0", 2 * half_rows);
    }
    let rows = 2 * half_rows;
    let n = rows.next_multiple_of(64);
    let cols = if rows.is_multiple_of(32) { rows } else { n };
    let mut fits_f16 = true;
    let weight = match formats::classify(a.ty) {
      WeightClass::BF16 => bail!("interleaved weights: BF16 is not supported"),
      WeightClass::F32 | WeightClass::F16 => {
        let width = if a.ty == Type::F32 { 4 } else { 2 };
        let row_bytes = k * width;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let mut f = self.fill(n * row_bytes, rows * row_bytes)?;
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            if a.ty == Type::F32 {
              let max_bits = piece
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, &x| m.max(u32::from_le_bytes(x) & 0x7fff_ffff));
              fits_f16 &= max_bits <= F32_MAX_F16_BITS;
            }
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst = (2 * (base_row + j) + side) * row_bytes;
              f.slice(dst..dst + row_bytes).copy_from_slice(row_data);
            }
          })?;
        }
        let buf = self.filled(f);
        if a.ty == Type::F32 { LinearWeight::F32(buf) } else { LinearWeight::F16(buf) }
      }
      WeightClass::Q8_0 => {
        let bpr = k / 32;
        let row_bytes = bpr * 34;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let (mut dv, mut sv) = (self.fill(n * k, rows * k)?, self.fill(n * k / 16, rows * k / 16)?);
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst_block = (2 * (base_row + j) + side) * bpr;
              let blocks = row_data.as_chunks::<34>().0;
              let d = dv.slice(dst_block * 32..(dst_block + bpr) * 32).into_chunks::<32>().0;
              d.write_iter(blocks.iter().map(|q| <[u8; 32]>::try_from(&q[2..]).unwrap()));
              let s = sv.slice(dst_block * 2..(dst_block + bpr) * 2).into_chunks::<2>().0;
              let mut max_scale = 0u16;
              s.write_iter(blocks.iter().map(|q| {
                let factor = [q[0], q[1]];
                max_scale = max_scale.max(q8_scale_abs(factor));
                factor
              }));
              fits_f16 &= max_scale <= Q8_MAX_F16_SCALE;
            }
          })?;
        }
        LinearWeight::Q8_0 { data: self.filled(dv), scales: self.filled(sv) }
      }
      WeightClass::Packed(spec) => {
        let (elems, in_b, d_b, s_b, kind) =
          (spec.elems, spec.file_bytes, spec.data_bytes, spec.scale_bytes, spec.gemm);
        if !k.is_multiple_of(elems) {
          bail!("linear layer {k}→{rows}: {:?} needs a multiple of {elems} weights", spec.ty);
        }
        let bpr = k / elems;
        let row_bytes = bpr * in_b;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let (mut dv, mut sv) = (
          self.fill(n * bpr * d_b, rows * bpr * d_b)?,
          self.fill(n * bpr * s_b, rows * bpr * s_b)?,
        );
        let (mut data, mut scale) =
          ([0u8; formats::MAX_DATA_BYTES], [0u8; formats::MAX_SCALE_BYTES]);
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst_block = (2 * (base_row + j) + side) * bpr;
              let mut d_dst = dv.slice(dst_block * d_b..(dst_block + bpr) * d_b);
              let mut s_dst = sv.slice(dst_block * s_b..(dst_block + bpr) * s_b);
              for (bi, blk) in row_data.chunks_exact(in_b).enumerate() {
                let mut d_out = d_dst.slice(bi * d_b..(bi + 1) * d_b);
                let mut s_out = s_dst.slice(bi * s_b..(bi + 1) * s_b);
                fits_f16 &= (spec.pack)(blk, &mut data[..d_b], &mut scale[..s_b]);
                d_out.copy_from_slice(&data[..d_b]);
                s_out.copy_from_slice(&scale[..s_b]);
              }
            }
          })?;
        }
        LinearWeight::Quant { kind, data: self.filled(dv), scales: self.filled(sv) }
      }
    };
    self.mark_fast_gemm_used(weight.kind());
    Ok(Linear {
      n,
      cols,
      k,
      src_k: 0,
      dual: 0,
      fits_f16,
      weight,
      bias: self.upload(&vec![0.0; n])?,
    })
  }

  /// A conv1d weight `[kernel, ch, out]` as a linear layer over the columns of `Pass::im2col`,
  /// whose rows are padded with zeros to a multiple of 32, the GEMM's k step. F32, F16, and Q8_0
  /// rows gain those zero columns in F32 (an 80-mel conv: 240 → 256), which is exact as the GEMM
  /// rounds W to f16 either way. Q4 and Q5 stay packed: the GEMM reads the file's blocks and
  /// treats the extra columns as zero. A Q4 or Q5 row whose flat length is not a whole number of
  /// blocks is rejected.
  pub fn conv(&self, weight: Tensor, bias: &[f32]) -> Result<Linear> {
    self.upload_linear(&[weight], bias, true)
  }

  fn upload_linear(&self, weights: &[Tensor], bias: &[f32], pad: bool) -> Result<Linear> {
    let w0 = &weights[0];
    let k = w0.len() / w0.dims.last().unwrap();
    let rows = weights.iter().map(|w| w.dims.last().unwrap()).sum::<usize>();
    if weights.iter().any(|w| w.ty != w0.ty || w.len() / w.dims.last().unwrap() != k) {
      bail!("stacked weights differ in type or shape");
    }
    if !pad && !k.is_multiple_of(32) {
      bail!("linear layer {k}→{rows}: needs k % 32 == 0");
    }
    // Buffers start zeroed, so the padding rows are only left unwritten.
    let n = rows.next_multiple_of(64);
    let cols = if rows.is_multiple_of(32) { rows } else { n };
    let kp = k.next_multiple_of(32);
    // Q4 and Q5 conv rows stay in file order. `src_k` is that width; the GEMM's `k` stays `kp`.
    let class = formats::classify(w0.ty);
    let packed = matches!(class, WeightClass::Packed(spec) if spec.elems == 32);
    // The file is streamed in pieces of 8192 Q8_0 blocks straight into the mapped buffers.
    const PIECE: usize = 34 << 13;
    let src_k = if kp != k && packed { k } else { 0 };
    if src_k != 0 && !(rows * k).is_multiple_of(32) {
      bail!("quantized conv {k}×{rows} is not a whole number of blocks");
    }
    // One spare block so a scalar lane can read the 4-wide word that holds the last codes.
    let tail = usize::from(src_k != 0);
    let mut fits_f16 = true;
    let weight = match class {
      _ if kp != k && src_k == 0 => {
        let mut padded = vec![0f32; rows * kp];
        let w = weights.iter().map(Tensor::to_f32).collect::<Result<Vec<_>>>()?;
        for (row, w) in padded.chunks_mut(kp).zip(w.iter().flat_map(|w| w.chunks(k))) {
          fits_f16 &= w.iter().all(|&x| f32_fits_f16(x));
          row[..k].copy_from_slice(w);
        }
        let mut f = self.fill(n * kp * 4, rows * kp * 4)?;
        f.slice(0..rows * kp * 4).copy_from_slice(bytemuck::cast_slice(&padded));
        LinearWeight::F32(self.filled(f))
      }
      WeightClass::F32 | WeightClass::F16 => {
        let width = if w0.ty == Type::F32 { 4 } else { 2 };
        let mut f = self.fill(n * k * width, rows * k * width)?;
        let mut at = 0;
        for w in weights {
          w.read(PIECE, |i, piece| {
            if w0.ty == Type::F32 {
              let max_bits = piece
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, &b| m.max(u32::from_le_bytes(b) & 0x7fff_ffff));
              fits_f16 &= max_bits <= F32_MAX_F16_BITS;
            }
            f.slice(at + i..at + i + piece.len()).copy_from_slice(piece);
          })?;
          at += w.len() * width;
        }
        let buf = self.filled(f);
        if w0.ty == Type::F32 { LinearWeight::F32(buf) } else { LinearWeight::F16(buf) }
      }
      WeightClass::Q8_0 => {
        let (mut dv, mut sv) = (self.fill(n * k, rows * k)?, self.fill(n * k / 16, rows * k / 16)?);
        let mut block = 0;
        for w in weights {
          w.read(PIECE, |i, piece| {
            // Each block's scale and data go straight into the mappings.
            let blocks = piece.as_chunks::<34>().0;
            let (a, b) = (block + i / 34, block + i / 34 + blocks.len());
            let d = dv.slice(a * 32..b * 32).into_chunks::<32>().0;
            d.write_iter(blocks.iter().map(|q| <[u8; 32]>::try_from(&q[2..]).unwrap()));
            let s = sv.slice(a * 2..b * 2).into_chunks::<2>().0;
            let mut max_scale = 0u16;
            s.write_iter(blocks.iter().map(|q| {
              let factor = [q[0], q[1]];
              max_scale = max_scale.max(q8_scale_abs(factor));
              factor
            }));
            fits_f16 &= max_scale <= Q8_MAX_F16_SCALE;
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Q8_0 { data: self.filled(dv), scales: self.filled(sv) }
      }
      WeightClass::Packed(spec) => {
        let (elems, in_b, d_b, s_b) =
          (spec.elems, spec.file_bytes, spec.data_bytes, spec.scale_bytes);
        if elems == 256 && weights.iter().any(|w| !w.len().is_multiple_of(elems)) {
          bail!("linear layer {k}→{rows}: {:?} needs a multiple of {elems} weights", spec.ty);
        }
        // One file block unpacks to one data block and one scale/metadata block.
        let blocks = |rows: usize| rows * k / elems;
        let (mut dv, mut sv) = (
          self.fill(blocks(n) * d_b + tail * d_b, blocks(rows) * d_b)?,
          self.fill(blocks(n) * s_b + tail * s_b, blocks(rows) * s_b)?,
        );
        let (mut data, mut scale) =
          ([0u8; formats::MAX_DATA_BYTES], [0u8; formats::MAX_SCALE_BYTES]);
        let mut block = 0;
        for w in weights {
          w.read(in_b << 13, |i, piece| {
            let first = block + i / in_b;
            for (bi, blk) in piece.chunks_exact(in_b).enumerate() {
              let dst = first + bi;
              let mut d_out = dv.slice(dst * d_b..(dst + 1) * d_b);
              let mut s_out = sv.slice(dst * s_b..(dst + 1) * s_b);
              fits_f16 &= (spec.pack)(blk, &mut data[..d_b], &mut scale[..s_b]);
              d_out.copy_from_slice(&data[..d_b]);
              s_out.copy_from_slice(&scale[..s_b]);
            }
          })?;
          block += w.len() / elems;
        }
        LinearWeight::Quant { kind: spec.gemm, data: self.filled(dv), scales: self.filled(sv) }
      }
      WeightClass::BF16 => {
        // Stored as the high 16 bits of f32: widen to F32 once at load.
        let mut f = self.fill(n * k * 4, rows * k * 4)?;
        let mut at = 0;
        for w in weights {
          let v = w.to_f32()?;
          fits_f16 &= v.iter().all(|&x| f32_fits_f16(x));
          let bytes: &[u8] = bytemuck::cast_slice(&v);
          f.slice(at * 4..(at + v.len()) * 4).copy_from_slice(bytes);
          at += v.len();
        }
        LinearWeight::F32(self.filled(f))
      }
    };
    let dual = bias.len().saturating_sub(rows);
    if !bias.is_empty() && bias.len() < rows || dual > rows {
      bail!("linear layer {k}→{rows}: bias has {} values", bias.len());
    }
    let (own, second) = bias.split_at(bias.len() - dual);
    let mut padded = vec![0.0; n.max(cols + dual)];
    padded[..own.len()].copy_from_slice(own);
    padded[cols..cols + dual].copy_from_slice(second);
    let bias = self.upload(&padded)?;
    #[cfg(all(test, feature = "hub"))]
    self.note_weights(rows, n, k, weight.kind() as usize, weight.buffer(), weight.scales());
    self.mark_fast_gemm_used(weight.kind());
    Ok(Linear { n, cols, k: kp, src_k, dual, fits_f16, weight, bias })
  }

  #[cfg(all(test, feature = "hub"))]
  fn note_weights(
    &self,
    rows: usize,
    n: usize,
    k: usize,
    ty: usize,
    weight: &Buffer,
    scales: Option<&Buffer>,
  ) {
    let Some(slot) = &self.packed else { return };
    slot.lock().unwrap_or_else(PoisonError::into_inner).push(WeightBytes {
      rows,
      n,
      k,
      ty,
      weight: weight.size(),
      scales: scales.map_or(0, Buffer::size),
    });
  }

  /// The linear uploads recorded for this device, then forgotten.
  #[cfg(all(test, feature = "hub"))]
  pub(crate) fn weight_bytes(&self) -> Vec<WeightBytes> {
    let Some(slot) = &self.packed else { return Vec::new() };
    std::mem::take(&mut slot.lock().unwrap_or_else(PoisonError::into_inner))
  }

  pub fn channels(&self, w: &[f32], b: &[f32]) -> Result<Channels> {
    Ok(Channels { w: self.upload(w)?, b: self.upload(b)? })
  }
}

/// A weight buffer being written (see `Gpu::fill`).
struct Fill {
  buffer: Buffer,
  view: View,
}

/// The buffer's own mapping on unified memory, else a staging buffer for wgpu to copy from. That
/// one isn't zeroed before it is written, unlike the staging buffer of one mapped at creation.
enum View {
  Mapped(wgpu::BufferViewMut),
  Staged(wgpu::QueueWriteBufferView),
}

impl Fill {
  fn slice(&mut self, range: std::ops::Range<usize>) -> wgpu::WriteOnly<'_, [u8]> {
    match &mut self.view {
      View::Mapped(v) => v.slice(range),
      View::Staged(v) => v.slice(range),
    }
  }
}

/// Bit pattern of `65504.0f32` (binary16's largest finite value); unsigned magnitude comparison
/// also rejects `±Inf` and `NaN`.
const F32_MAX_F16_BITS: u32 = 0x477f_e000;

/// Magnitude bit pattern of `511.75f16` (`65504 / 128`), the largest Q8_0 block scale whose
/// dequantized weights (`q * scale`, `q` in `-128..=127`) are guaranteed to fit binary16.
pub(super) const Q8_MAX_F16_SCALE: u16 = 0x5fff;

/// Whether `x` is finite and within binary16's exact finite range (`|x| <= 65504`).
#[inline]
pub(super) const fn f32_fits_f16(x: f32) -> bool {
  (x.to_bits() & 0x7fff_ffff) <= F32_MAX_F16_BITS
}

/// Unsigned magnitude bits of a little-endian binary16 Q8_0 block scale.
#[inline]
pub(super) const fn q8_scale_abs(scale_le: [u8; 2]) -> u16 {
  u16::from_le_bytes(scale_le) & 0x7fff
}
