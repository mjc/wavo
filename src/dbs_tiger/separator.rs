// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Weight-shared recurrent TIGER separator for DBS-TIGER-DnR:
//! - For `iter == 0`: `h = mixture`.
//! - For `iter >= 1`: `h = concat_block(mixture + x)` (depthwise `Conv2d(D, D, 1, groups=D)` +
//!   `PReLU(1)`).
//! - Each iteration runs weight-shared `freq_path` then `frame_path`, each structured as:
//!   `UConvBlock` -> `MultiHeadSelfAttention2D` -> `LayerNorm((D, 1), eps=1e-5)` + residual.
//! - `UConvBlock` (`D=132, H=256, depth=5`) preserves the upstream `last_layer` indexing quirk:
//!   when `i == depth - 2` (`i = 3`), the second argument is `fused[i - 1]` (`fused[2]`), NOT
//!   `fused[4]`.

use super::router::sigmoid;
use crate::cpu::gemm::{Linear, NR, gemm, panels_into, product};
use crate::cpu::ops::{group_norm, layer_norm_eps, softmax_row};
use crate::gpu::Epilogue;

/// `GlobLN(C) = GroupNorm(1, C, eps=1e-8)`.
pub struct GlobLn {
  pub weight: Vec<f32>,
  pub bias: Vec<f32>,
}

impl GlobLn {
  /// Applies single-group normalization in place over `[spatial, C]`.
  #[inline]
  pub fn apply(&self, x: &mut [f32]) {
    if !x.is_empty() {
      group_norm(x, (&self.weight, &self.bias), 1e-8);
    }
  }
}

/// Depthwise 1D convolution over `[len, channels]` with symmetric zero padding.
pub struct DwConv1d {
  pub channels: usize,
  pub kernel: usize,
  pub stride: usize,
  pub pad: usize,
  pub weight: Vec<f32>, // [channels, kernel]
  pub bias: Vec<f32>,   // [channels]
}

impl DwConv1d {
  /// Runs depthwise 1D convolution, returning `(output, out_len)`.
  pub fn forward(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
    let c = self.channels;
    if len == 0 {
      return (Vec::new(), 0);
    }
    let out_len = (len + 2 * self.pad - self.kernel) / self.stride + 1;
    let mut out = vec![0.0f32; out_len * c];
    for lo in 0..out_len {
      let base = lo * self.stride;
      let dst = &mut out[lo * c..][..c];
      dst.copy_from_slice(&self.bias);
      for k in 0..self.kernel {
        let li = (base + k) as isize - self.pad as isize;
        if li < 0 || li >= len as isize {
          continue;
        }
        let src = &x[li as usize * c..][..c];
        for (ch, dv) in dst.iter_mut().enumerate() {
          *dv += self.weight[ch * self.kernel + k] * src[ch];
        }
      }
    }
    (out, out_len)
  }
}

/// Depthwise `Conv1d` + `GlobLN(C)`.
pub struct DwConvNorm {
  pub conv: DwConv1d,
  pub norm: GlobLn,
}

impl DwConvNorm {
  pub fn forward(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
    let (mut y, out_len) = self.conv.forward(x, len);
    self.norm.apply(&mut y);
    (y, out_len)
  }
}

/// Gated multi-scale fusion block (`InjectionMultiSum`): `local * sigmoid(gate(g)) + val(g)`.
pub struct InjectionMultiSum {
  pub local: DwConvNorm,
  pub gate: DwConvNorm,
  pub val: DwConvNorm,
}

impl InjectionMultiSum {
  /// Fuses `local` (`[local_len, C]`) with `global` (`[global_len, C]`), resizing `global`
  /// features via nearest-neighbor interpolation to `local_len`.
  pub fn forward(
    &self,
    local: &[f32],
    local_len: usize,
    global: &[f32],
    global_len: usize,
  ) -> Vec<f32> {
    let c = self.local.conv.channels;
    let (mut loc, _) = self.local.forward(local, local_len);
    let (g_gate, _) = self.gate.forward(global, global_len);
    let (g_val, _) = self.val.forward(global, global_len);

    for i in 0..local_len {
      let src_i = nearest_index(i, local_len, global_len);
      let l_row = &mut loc[i * c..][..c];
      let gg_row = &g_gate[src_i * c..][..c];
      let gv_row = &g_val[src_i * c..][..c];
      for ((lv, &gg), &gv) in l_row.iter_mut().zip(gg_row).zip(gv_row) {
        *lv = *lv * sigmoid(gg) + gv;
      }
    }
    loc
  }
}

/// Multi-scale `UConvBlock` operating over sequences `[len, D]` with hidden width `H`.
pub struct UConvBlock {
  pub dim: usize,
  pub hidden: usize,
  pub depth: usize,
  pub proj_in: Linear,
  pub in_norm: GlobLn,
  pub in_prelu: f32,
  pub spp: Vec<DwConvNorm>,         // len = depth
  pub fuse: Vec<InjectionMultiSum>, // len = depth
  pub last: Vec<InjectionMultiSum>, // len = depth - 1
  pub proj_out: Linear,
  pub out_norm: GlobLn,
}

impl UConvBlock {
  /// Applies `UConvBlock` to a single sequence `[len, dim]` with residual connection.
  pub fn forward_seq(&self, x: &[f32], len: usize) -> Vec<f32> {
    let d = self.dim;
    let h = self.hidden;
    if len == 0 {
      return Vec::new();
    }

    let mut proj = vec![0.0f32; len * h];
    gemm(x, &self.proj_in, &mut proj, len, Epilogue::Bias);
    self.in_norm.apply(&mut proj);
    prelu_inplace(&mut proj, self.in_prelu);

    // Bottom-up downsampling pyramid.
    let mut spp_outs: Vec<(Vec<f32>, usize)> = Vec::with_capacity(self.depth);
    let mut cur = proj;
    let mut cur_len = len;
    for level in &self.spp {
      let (out, next_len) = level.forward(&cur, cur_len);
      spp_outs.push((out.clone(), next_len));
      cur = out;
      cur_len = next_len;
    }

    // Fuse each pyramid level with its coarser neighbor (nearest resize).
    let mut fused: Vec<(Vec<f32>, usize)> = Vec::with_capacity(self.depth);
    for i in 0..self.depth {
      let (ref loc, loc_len) = spp_outs[i];
      let (glob, glob_len) = if i + 1 < self.depth { &spp_outs[i + 1] } else { &spp_outs[i] };
      let f_i = self.fuse[i].forward(loc, loc_len, glob, *glob_len);
      fused.push((f_i, loc_len));
    }

    let decoded = self.decode_last_layers(&fused);
    let mut out = vec![0.0f32; len * d];
    gemm(&decoded, &self.proj_out, &mut out, len, Epilogue::Bias);
    self.out_norm.apply(&mut out);
    for (ov, &xv) in out.iter_mut().zip(x) {
      *ov += xv;
    }
    out
  }

  /// Runs `last_layer` from `i = depth - 2` down to `0`.
  ///
  /// QUIRK (verified against upstream `JusperLee/DBS-TIGER-DnR` @ `22da7d4cd3`): when
  /// `i == depth - 2` (`i = 3` for `depth = 5`), the second argument is `fused[i - 1]`
  /// (`fused[2]`), NOT `fused[depth - 1]` (`fused[4]`).
  pub(crate) fn decode_last_layers(&self, fused: &[(Vec<f32>, usize)]) -> Vec<f32> {
    let mut acc = Vec::new();
    let mut acc_len = 0usize;
    for i in (0..self.depth - 1).rev() {
      let (ref loc, loc_len) = fused[i];
      if i == self.depth - 2 {
        let (ref quirk_src, quirk_len) = fused[i - 1];
        acc = self.last[i].forward(loc, loc_len, quirk_src, quirk_len);
      } else {
        acc = self.last[i].forward(loc, loc_len, &acc, acc_len);
      }
      acc_len = loc_len;
    }
    acc
  }
}

/// One head of `MultiHeadSelfAttention2D`.
pub struct AttentionHead2d {
  pub q: Linear, // D -> hid_chan
  pub k: Linear, // D -> hid_chan
  pub v: Linear, // D -> v_head
}

/// `MultiHeadSelfAttention2D` with flattened `q/k` (`hid_chan * other`) and `v` (`v_head * other`)
/// computed via CPU GEMM (`panels_into` + `product`) and `softmax_row`.
pub struct Mhsa2d {
  pub dim: usize,
  pub n_head: usize,
  pub hid_chan: usize,
  pub v_head: usize,
  pub in_norm_w: Vec<f32>,
  pub in_norm_b: Vec<f32>,
  pub heads: Vec<AttentionHead2d>,
  pub out_proj: Linear, // D -> D
  pub out_prelu: f32,
}

impl Mhsa2d {
  /// Runs 2D self-attention over `seq_len` positions, each flattening `other_len` elements.
  ///
  /// Input and output are laid out as `[seq_len, other_len, dim]`.
  pub fn forward(&self, x: &[f32], seq_len: usize, other_len: usize) -> Vec<f32> {
    let d = self.dim;
    let total = seq_len * other_len;
    if total == 0 {
      return Vec::new();
    }

    let mut normed = vec![0.0f32; total * d];
    layer_norm_eps(x, (&self.in_norm_w, &self.in_norm_b), &mut normed, None, 1e-5);

    let qk_dim = self.hid_chan * other_len;
    let v_dim = self.v_head * other_len;
    let scale = 1.0 / (qk_dim as f32).sqrt();
    let scores_ld = seq_len.next_multiple_of(NR);
    let ctx_ld = v_dim.next_multiple_of(NR);

    let mut q_buf = vec![0.0f32; seq_len * qk_dim];
    let mut k_buf = vec![0.0f32; seq_len * qk_dim];
    let mut v_buf = vec![0.0f32; seq_len * v_dim];
    let mut k_panels = vec![0.0f32; seq_len.div_ceil(NR) * qk_dim * NR];
    let mut v_panels = vec![0.0f32; v_dim.div_ceil(NR) * seq_len * NR];
    let mut scores = vec![0.0f32; seq_len * scores_ld];
    let mut ctx = vec![0.0f32; seq_len * ctx_ld];
    let mut concat = vec![0.0f32; total * d];

    for (h_idx, head) in self.heads.iter().enumerate() {
      gemm(&normed, &head.q, &mut q_buf, total, Epilogue::Bias);
      gemm(&normed, &head.k, &mut k_buf, total, Epilogue::Bias);
      gemm(&normed, &head.v, &mut v_buf, total, Epilogue::Bias);

      // Q @ K^T: Q is [seq, qk_dim], K is [seq, qk_dim] packed as columns of K^T.
      panels_into(&k_buf, qk_dim, seq_len, qk_dim, qk_dim, false, &mut k_panels);
      product(&q_buf, qk_dim, seq_len, &k_panels, qk_dim, &mut scores, scores_ld);

      for s in 0..seq_len {
        let row = &mut scores[s * scores_ld..][..seq_len];
        softmax_row(row, scale);
      }

      // scores @ V: scores is [seq, seq], V is [seq, v_dim].
      panels_into(&v_buf, v_dim, v_dim, seq_len, seq_len, true, &mut v_panels);
      product(&scores, scores_ld, seq_len, &v_panels, seq_len, &mut ctx, ctx_ld);

      // Unpack head output [seq, other, v_head] into concat [seq, other, n_head * v_head].
      let ch_off = h_idx * self.v_head;
      for s in 0..seq_len {
        let ctx_row = &ctx[s * ctx_ld..][..v_dim];
        for o in 0..other_len {
          let src = &ctx_row[o * self.v_head..][..self.v_head];
          let dst = &mut concat[(s * other_len + o) * d + ch_off..][..self.v_head];
          dst.copy_from_slice(src);
        }
      }
    }

    let mut out = vec![0.0f32; total * d];
    gemm(&concat, &self.out_proj, &mut out, total, Epilogue::Bias);
    prelu_inplace(&mut out, self.out_prelu);
    out
  }
}

/// One recurrent path (`freq_path` or `frame_path`):
/// `UConvBlock` -> `MultiHeadSelfAttention2D` -> `LayerNorm((D, 1), eps=1e-5)` + residual.
pub struct SeparatorPath {
  pub uconv: UConvBlock,
  pub attn: Mhsa2d,
  pub norm_w: Vec<f32>,
  pub norm_b: Vec<f32>,
}

impl SeparatorPath {
  /// Runs over `[seq_len, other_len, dim]`, applying `UConvBlock` along `seq_len` for each
  /// `other_len` slice, then `Mhsa2d` across `seq_len`, then `LayerNorm(dim, eps=1e-5)` + residual.
  pub fn forward(&self, x: &[f32], seq_len: usize, other_len: usize) -> Vec<f32> {
    let d = self.uconv.dim;
    let total = seq_len * other_len;
    if total == 0 {
      return Vec::new();
    }

    // Gather each `o in 0..other_len` sequence along `seq_len` into UConvBlock.
    let mut uconv_out = vec![0.0f32; total * d];
    let mut seq_buf = vec![0.0f32; seq_len * d];
    for o in 0..other_len {
      for s in 0..seq_len {
        let src = &x[(s * other_len + o) * d..][..d];
        seq_buf[s * d..][..d].copy_from_slice(src);
      }
      let y = self.uconv.forward_seq(&seq_buf, seq_len);
      for s in 0..seq_len {
        let dst = &mut uconv_out[(s * other_len + o) * d..][..d];
        dst.copy_from_slice(&y[s * d..][..d]);
      }
    }

    let attn_out = self.attn.forward(&uconv_out, seq_len, other_len);
    let mut out = vec![0.0f32; total * d];
    layer_norm_eps(&attn_out, (&self.norm_w, &self.norm_b), &mut out, None, 1e-5);
    for (ov, &xv) in out.iter_mut().zip(x) {
      *ov += xv;
    }
    out
  }
}

/// Depthwise `Conv2d(D, D, 1, groups=D, bias=true) + PReLU(1)` mixing `mixture + x`.
pub struct ConcatBlock {
  pub weight: Vec<f32>, // [D]
  pub bias: Vec<f32>,   // [D]
  pub prelu: f32,
}

impl ConcatBlock {
  pub fn forward(&self, mixture: &[f32], x: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for ((dst_row, m_row), x_row) in
      out.chunks_exact_mut(dim).zip(mixture.chunks_exact(dim)).zip(x.chunks_exact(dim))
    {
      for c in 0..dim {
        let v = self.weight[c] * (m_row[c] + x_row[c]) + self.bias[c];
        dst_row[c] = if v >= 0.0 { v } else { self.prelu * v };
      }
    }
    out
  }
}

/// Weight-shared `n_iter` recurrent dual-path separator.
pub struct Separator {
  pub dim: usize,
  pub n_iter: usize,
  pub concat: ConcatBlock,
  pub freq_path: SeparatorPath,
  pub frame_path: SeparatorPath,
}

impl Separator {
  /// Separates mixture token features `[n_bands, n_frames, dim]`.
  pub fn forward(&self, mixture: &[f32], n_bands: usize, n_frames: usize) -> Vec<f32> {
    let d = self.dim;
    let mut x = mixture.to_vec();
    let mut frame_major = vec![0.0f32; x.len()];

    for iter in 0..self.n_iter {
      let h = if iter == 0 { x } else { self.concat.forward(mixture, &x, d) };

      // freq_path expects [B, T, D] (seq_len = B, other_len = T).
      let after_freq = self.freq_path.forward(&h, n_bands, n_frames);

      // Transpose [B, T, D] -> [T, B, D] for frame_path (seq_len = T, other_len = B).
      transpose_btd(&after_freq, n_bands, n_frames, d, &mut frame_major);
      let after_frame = self.frame_path.forward(&frame_major, n_frames, n_bands);

      // Transpose [T, B, D] -> [B, T, D].
      x = vec![0.0f32; after_frame.len()];
      transpose_btd(&after_frame, n_frames, n_bands, d, &mut x);
    }
    x
  }
}

#[inline]
fn nearest_index(dst_i: usize, dst_len: usize, src_len: usize) -> usize {
  if src_len <= 1 || dst_len == 0 {
    return 0;
  }
  ((dst_i * src_len) / dst_len).min(src_len - 1)
}

#[inline]
pub(super) fn prelu_inplace(x: &mut [f32], alpha: f32) {
  for v in x {
    if *v < 0.0 {
      *v *= alpha;
    }
  }
}

fn transpose_btd(src: &[f32], d0: usize, d1: usize, c: usize, dst: &mut [f32]) {
  for i in 0..d0 {
    for j in 0..d1 {
      let s = &src[(i * d1 + j) * c..][..c];
      let d = &mut dst[(j * d0 + i) * c..][..c];
      d.copy_from_slice(s);
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::Gguf;
  use crate::gguf::tests::Builder;

  fn dummy_linear(k: usize, n: usize, fill: f32) -> Linear {
    let mut bytes = Vec::with_capacity(k * n * 4);
    for _ in 0..(k * n) {
      bytes.extend_from_slice(&fill.to_le_bytes());
    }
    let raw = Builder::default().raw("w", &[k, n], 0, bytes).build();
    let dir = std::env::temp_dir();
    let path = dir.join(format!("wavo-dbs-test-lin-{}-{}-{}.gguf", std::process::id(), k, n));
    std::fs::write(&path, raw).unwrap();
    let g = Gguf::open(&path).unwrap();
    let t = g.tensor("w", &[k, n]).unwrap();
    let lin = Linear::new(&[t], vec![0.0; n]).unwrap();
    let _ = std::fs::remove_file(&path);
    lin
  }

  fn dummy_dw(c: usize, k: usize, w_val: f32) -> DwConvNorm {
    DwConvNorm {
      conv: DwConv1d {
        channels: c,
        kernel: k,
        stride: 1,
        pad: k / 2,
        weight: vec![w_val; c * k],
        bias: vec![0.0; c],
      },
      norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
    }
  }

  fn dummy_ims(c: usize, w_val: f32) -> InjectionMultiSum {
    InjectionMultiSum {
      local: dummy_dw(c, 1, w_val),
      gate: dummy_dw(c, 1, w_val),
      val: dummy_dw(c, 1, w_val),
    }
  }

  #[test]
  fn uconv_last_layer_uses_fused_i_minus_1_quirk() {
    let c = 4;
    let depth = 5;
    let block = UConvBlock {
      dim: c,
      hidden: c,
      depth,
      proj_in: dummy_linear(c, c, 0.1),
      in_norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
      in_prelu: 0.25,
      spp: (0..depth).map(|_| dummy_dw(c, 5, 0.2)).collect(),
      fuse: (0..depth).map(|_| dummy_ims(c, 0.5)).collect(),
      last: (0..depth - 1).map(|_| dummy_ims(c, 0.7)).collect(),
      proj_out: dummy_linear(c, c, 0.1),
      out_norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
    };

    let base_fused: Vec<(Vec<f32>, usize)> = (0..depth)
      .map(|i| {
        let len = (16usize >> i).max(1);
        let data: Vec<f32> = (0..len * c).map(|k| (i * 10 + k) as f32 * 0.05 - 0.3).collect();
        (data, len)
      })
      .collect();

    let ref_out = block.decode_last_layers(&base_fused);

    // Perturbing fused[4] MUST have zero effect because i = 3 reads fused[2].
    let mut perturb_4 = base_fused.clone();
    for (k, v) in perturb_4[4].0.iter_mut().enumerate() {
      *v += if k % 2 == 0 { 123.0 } else { -77.0 };
    }
    let out_p4 = block.decode_last_layers(&perturb_4);
    assert_eq!(ref_out, out_p4, "fused[4] must be ignored due to fused[i-1] quirk");

    // Perturbing fused[2] with a non-uniform signal (since GlobLN is shift-invariant) MUST change
    // the output.
    let mut perturb_2 = base_fused;
    for (k, v) in perturb_2[2].0.iter_mut().enumerate() {
      *v += if k % 2 == 0 { 5.0 } else { -5.0 };
    }
    let out_p2 = block.decode_last_layers(&perturb_2);
    let diff = ref_out.iter().zip(&out_p2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-4, "fused[2] perturbation must change last_layer output (diff={diff})");
  }
}
