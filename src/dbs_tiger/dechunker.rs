// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! DBS-TIGER-DnR dechunker (`JusperLee/DBS-TIGER-DnR`):
//! For each coarse region:
//! 1. Probability-guided recursive smoothing along the region's tokens using `token_probs` and
//!    `token_mask`.
//! 2. Gather from chunk tokens `[n_chunks, T, D]` to `[T, F_r, D]` (confidence path is identity
//!    in forward).
//! 3. One `freq_refine_block`: depthwise `k=(3, 1)` conv along frequency (no bias) + `PReLU(1)` +
//!    pointwise `1x1` + residual + `GlobLN(D)`.
//! 4. Tiled `mask_net` (`TILE_F = 64` bins): `PReLU(1) -> Conv1d(D -> 2*D, 1) -> PReLU(1) ->
//!    Conv1d(2*D -> 4*S, 1, groups=S)`.
//! 5. Gated complex mask (`raw * sigmoid(gate)`) with exact mixture consistency (`sum_s m_s = 1 +
//!    0j`).

use super::router::{RegionPartition, sigmoid};
use super::separator::{GlobLn, prelu_inplace};
use super::stft::Spectrogram;
use crate::cpu::gemm::{Linear, gemm};
use crate::gpu::Epilogue;

/// Frequency tile width for `mask_net` to bound intermediate memory.
pub const MASK_TILE_F: usize = 64;
/// Number of output stems (`[music, sfx, speech]`).
pub const NUM_SOURCES: usize = 3;

/// `freq_refine_block` parameters (depthwise `k=(3, 1)`, no bias + `PReLU` + pointwise `1x1` +
/// `GlobLN`).
pub struct FreqRefineBlock {
  pub dim: usize,
  pub dw_weight: Vec<f32>, // [D, 3]
  pub prelu: f32,
  pub pw: Linear, // D -> D
  pub norm: GlobLn,
}

impl FreqRefineBlock {
  /// Applies the refinement block over `[t_len, f_r, dim]` with kernel size 3 along frequency.
  pub fn forward(&self, x: &[f32], t_len: usize, f_r: usize) -> Vec<f32> {
    let d = self.dim;
    if t_len == 0 || f_r == 0 {
      return Vec::new();
    }
    let mut dw = vec![0.0f32; t_len * f_r * d];
    for t in 0..t_len {
      for f in 0..f_r {
        let dst = &mut dw[(t * f_r + f) * d..][..d];
        for k in 0..3usize {
          let fi = f as isize + k as isize - 1;
          if fi < 0 || fi >= f_r as isize {
            continue;
          }
          let src = &x[(t * f_r + fi as usize) * d..][..d];
          for ch in 0..d {
            dst[ch] += self.dw_weight[ch * 3 + k] * src[ch];
          }
        }
      }
    }
    prelu_inplace(&mut dw, self.prelu);

    let mut out = vec![0.0f32; t_len * f_r * d];
    gemm(&dw, &self.pw, &mut out, t_len * f_r, Epilogue::Bias);
    for (ov, &xv) in out.iter_mut().zip(x) {
      *ov += xv;
    }
    self.norm.apply(&mut out);
    out
  }
}

/// Per-region `FreqDechunker` + mask head.
pub struct RegionDechunker {
  pub refine: FreqRefineBlock,
  pub mask_prelu1: f32,
  pub mask_conv1: Linear, // D -> 2*D
  pub mask_prelu2: f32,
  /// Grouped `Conv1d(2*D -> 4*S, 1, groups=S)`, stored as `S` separate `(2*D/S) -> 4` linears.
  pub mask_conv2: Vec<Linear>,
}

/// All per-region dechunkers.
pub struct Dechunker {
  pub dim: usize,
  pub num_sources: usize,
  pub regions: Vec<RegionDechunker>,
}

impl Dechunker {
  /// Reconstructs per-stem complex spectrograms `[music, sfx, speech]` with exact mixture
  /// consistency (`sum_s m_s = 1 + 0j`).
  pub fn forward(
    &self,
    tokens: &[f32],
    partitions: &[RegionPartition],
    mix_spec: &Spectrogram,
  ) -> [Spectrogram; NUM_SOURCES] {
    assert_eq!(self.num_sources, NUM_SOURCES);
    assert_eq!(self.regions.len(), partitions.len());
    let t_len = mix_spec.n_frames;
    let n_bins = mix_spec.n_bins;
    let d = self.dim;

    let mut stems = [
      Spectrogram::zeros(t_len, n_bins),
      Spectrogram::zeros(t_len, n_bins),
      Spectrogram::zeros(t_len, n_bins),
    ];
    if t_len == 0 {
      return stems;
    }

    let mut chunk_off = 0usize;
    let group_in = (2 * d) / NUM_SOURCES;

    for (dechunk, part) in self.regions.iter().zip(partitions) {
      let n_chunks = part.n_chunks;
      let f_r = part.f_end - part.f_start;
      let region_toks = &tokens[chunk_off * t_len * d..][..n_chunks * t_len * d];
      chunk_off += n_chunks;

      // 1. Probability-guided recursive smoothing along the region's chunks.
      let mut smoothed = vec![0.0f32; n_chunks * t_len * d];
      if n_chunks > 0 {
        smoothed[..t_len * d].copy_from_slice(&region_toks[..t_len * d]);
      }
      for s in 1..n_chunks {
        if !part.token_mask[s] {
          continue;
        }
        let p = part.token_probs[s];
        let one_minus_p = 1.0 - p;
        let prev_off = (s - 1) * t_len * d;
        let cur_off = s * t_len * d;
        for i in 0..t_len * d {
          smoothed[cur_off + i] =
            p * region_toks[cur_off + i] + one_minus_p * smoothed[prev_off + i];
        }
      }

      // 2. Gather chunks back to [t_len, f_r, d].
      let mut gathered = vec![0.0f32; t_len * f_r * d];
      for t in 0..t_len {
        for (f, &seg) in part.segment_of_bin.iter().enumerate() {
          let src = &smoothed[(seg * t_len + t) * d..][..d];
          let dst = &mut gathered[(t * f_r + f) * d..][..d];
          dst.copy_from_slice(src);
        }
      }

      // 3. One freq_refine_block over [t_len, f_r, d].
      let refined = dechunk.refine.forward(&gathered, t_len, f_r);

      // 4. Tiled mask_net (64 frequency bins per tile).
      let mut f0 = 0usize;
      let mut tile_in = Vec::new();
      let mut tile_h = Vec::new();
      let mut group_in_buf = Vec::new();
      let mut group_out_buf = Vec::new();

      while f0 < f_r {
        let f_len = MASK_TILE_F.min(f_r - f0);
        let rows = t_len * f_len;
        tile_in.resize(rows * d, 0.0);
        for t in 0..t_len {
          let src = &refined[(t * f_r + f0) * d..][..f_len * d];
          tile_in[t * f_len * d..][..f_len * d].copy_from_slice(src);
        }
        prelu_inplace(&mut tile_in, dechunk.mask_prelu1);

        tile_h.resize(rows * 2 * d, 0.0);
        gemm(&tile_in, &dechunk.mask_conv1, &mut tile_h, rows, Epilogue::Bias);
        prelu_inplace(&mut tile_h, dechunk.mask_prelu2);

        // Grouped Conv1d(2*D -> 12, 1, groups=3): evaluate each stem's group linear.
        group_in_buf.resize(rows * group_in, 0.0);
        group_out_buf.resize(rows * 4, 0.0);
        let mut raw_masks = [[0.0f32; 2]; NUM_SOURCES];
        let mut all_stem_masks = vec![[0.0f32; 2]; rows * NUM_SOURCES];

        for s in 0..NUM_SOURCES {
          let g_off = s * group_in;
          for r in 0..rows {
            group_in_buf[r * group_in..][..group_in]
              .copy_from_slice(&tile_h[r * 2 * d + g_off..][..group_in]);
          }
          gemm(&group_in_buf, &dechunk.mask_conv2[s], &mut group_out_buf, rows, Epilogue::Bias);
          for r in 0..rows {
            let g = &group_out_buf[r * 4..][..4];
            // Gated complex mask matching upstream FreqDechunker:
            // params[..., source, re/im, raw/gate] -> raw * sigmoid(gate).
            let m_re = g[0] * sigmoid(g[1]);
            let m_im = g[2] * sigmoid(g[3]);
            all_stem_masks[r * NUM_SOURCES + s] = [m_re, m_im];
          }
        }

        // 5. Mixture consistency (sum_s m_s = 1 + 0j) and complex mask application.
        for t in 0..t_len {
          for lf in 0..f_len {
            let r = t * f_len + lf;
            let mut sum_re = 0.0f32;
            let mut sum_im = 0.0f32;
            for s in 0..NUM_SOURCES {
              raw_masks[s] = all_stem_masks[r * NUM_SOURCES + s];
              sum_re += raw_masks[s][0];
              sum_im += raw_masks[s][1];
            }
            let corr_re = (1.0 - sum_re) * (1.0 / NUM_SOURCES as f32);
            let corr_im = -sum_im * (1.0 / NUM_SOURCES as f32);

            let spec_idx = t * n_bins + part.f_start + f0 + lf;
            let xr = mix_spec.re[spec_idx];
            let xi = mix_spec.im[spec_idx];
            for (s, m) in raw_masks.iter().enumerate() {
              let mr = m[0] + corr_re;
              let mi = m[1] + corr_im;
              stems[s].re[spec_idx] = mr * xr - mi * xi;
              stems[s].im[spec_idx] = mr * xi + mi * xr;
            }
          }
        }

        f0 += f_len;
      }
    }

    stems
  }
}
