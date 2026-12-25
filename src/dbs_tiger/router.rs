// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Dynamic Band Splitting router for DBS-TIGER-DnR:
//! - `SharedChunkRouterBackbone`: folded `Conv2d(2->32, 3x3, s=(1,2), p=1)` + ReLU, folded
//!   `Conv2d(32->64, 3x3, s=(1,2), p=1)` + ReLU, `Conv2d(64->132, 1x1)`, optional energy feature
//!   `Linear(3->33)` + ReLU, and 1-layer BiLSTM (`input=165, hidden=66` per dir) keeping
//!   `[h_fwd_last, h_bwd_last]` (`132`).
//! - `SharedBandSimilarityProjection`: `feat = router_feat + band_embedding[band_id]`, L2-norm
//!   `W_q(feat)` and `W_k(feat)`, `0.5 * (1 - dot(q[f], k[f-1]))` scaled by `1 +
//!   sigmoid(energy_strength) * sigmoid(mean|delta_energy|)` clamped to `<= 1.0`, bin 0 = `1.0`.
//! - `PhysicsChunker`: `term_time`, `term_phase` (unbiased std with `correction=1`, wrapped to
//!   `[-pi, pi)`), `term_peak` (relu discrete Laplacian with replicate pad), `logits[0] = 10.0`,
//!   hard top-K (bin 0 forced + top `K - 1` of `1..`), `GroupNorm(1, 2, eps=1e-8)` +
//!   `Conv2d(2->132, 1x1)`, and segment softmax pooling.

use std::f32::consts::{PI, TAU};

use super::stft::Spectrogram;
use crate::cpu::gemm::{Linear, gemm, gemv};
use crate::cpu::ops::{group_norm, softmax_row};
use crate::gpu::Epilogue;

pub const ROUTER_C1: usize = 32;
pub const ROUTER_C2: usize = 64;
pub const ENERGY_HIDDEN: usize = 33;
pub const LSTM_HIDDEN: usize = 66;
pub const LSTM_INPUT: usize = 132 + ENERGY_HIDDEN; // 165

/// One coarse frequency region `[f_start, f_end)`.
#[derive(Debug, Clone, Copy)]
pub struct RegionSpec {
  pub f_start: usize,
  pub f_end: usize,
  pub use_energy: bool,
}

impl RegionSpec {
  #[inline]
  pub const fn width(&self) -> usize {
    self.f_end - self.f_start
  }
}

/// 2D convolution parameters stored in PyTorch `[out_ch, in_ch, kh, kw]` row-major order.
pub struct Conv2d {
  pub out_ch: usize,
  pub in_ch: usize,
  pub kh: usize,
  pub kw: usize,
  pub stride_t: usize,
  pub stride_f: usize,
  pub pad_t: usize,
  pub pad_f: usize,
  pub weight: Vec<f32>,
  pub bias: Vec<f32>,
}

impl Conv2d {
  /// Runs 2D convolution over `[t_in, f_in, in_ch]` into `[t_out, f_out, out_ch]`.
  pub fn forward(
    &self,
    x: &[f32],
    t_in: usize,
    f_in: usize,
    relu: bool,
  ) -> (Vec<f32>, usize, usize) {
    let t_out = (t_in + 2 * self.pad_t - self.kh) / self.stride_t + 1;
    let f_out = (f_in + 2 * self.pad_f - self.kw) / self.stride_f + 1;
    let mut out = vec![0.0f32; t_out * f_out * self.out_ch];
    let k_area = self.kh * self.kw;

    for to in 0..t_out {
      let t_base = to * self.stride_t;
      for fo in 0..f_out {
        let f_base = fo * self.stride_f;
        let out_row = &mut out[(to * f_out + fo) * self.out_ch..][..self.out_ch];
        for (co, dst) in out_row.iter_mut().enumerate() {
          let mut acc = self.bias[co];
          let w_co = &self.weight[co * self.in_ch * k_area..];
          for kh in 0..self.kh {
            let ti = (t_base + kh) as isize - self.pad_t as isize;
            if ti < 0 || ti >= t_in as isize {
              continue;
            }
            let ti = ti as usize;
            for kw in 0..self.kw {
              let fi = (f_base + kw) as isize - self.pad_f as isize;
              if fi < 0 || fi >= f_in as isize {
                continue;
              }
              let fi = fi as usize;
              let x_row = &x[(ti * f_in + fi) * self.in_ch..][..self.in_ch];
              let k_idx = kh * self.kw + kw;
              for (ci, &xv) in x_row.iter().enumerate() {
                acc += w_co[ci * k_area + k_idx] * xv;
              }
            }
          }
          *dst = if relu { acc.max(0.0) } else { acc };
        }
      }
    }
    (out, t_out, f_out)
  }
}

/// Single-direction LSTM layer with PyTorch gate order `(i, f, g, o)` and merged `bias_ih +
/// bias_hh`.
pub struct LstmDir {
  pub input_size: usize,
  pub hidden_size: usize,
  pub w_ih: Linear,
  pub w_hh: Linear,
}

impl LstmDir {
  /// Runs sequence `[seq_len, input_size]` forward (or reversed if `reverse`), returning final `h`.
  pub fn forward_last(&self, seq: &[f32], seq_len: usize, reverse: bool) -> Vec<f32> {
    let h_dim = self.hidden_size;
    let gates_dim = 4 * h_dim;
    let mut h = vec![0.0f32; h_dim];
    let mut c = vec![0.0f32; h_dim];
    let mut gi = vec![0.0f32; gates_dim];
    let mut gh = vec![0.0f32; gates_dim];

    for step in 0..seq_len {
      let t = if reverse { seq_len - 1 - step } else { step };
      let x_t = &seq[t * self.input_size..][..self.input_size];
      gemv(x_t, &self.w_ih, &mut gi, Epilogue::Bias);
      gemv(&h, &self.w_hh, &mut gh, Epilogue::Bias);
      for k in 0..h_dim {
        let i_g = sigmoid(gi[k] + gh[k]);
        let f_g = sigmoid(gi[h_dim + k] + gh[h_dim + k]);
        let g_g = (gi[2 * h_dim + k] + gh[2 * h_dim + k]).tanh();
        let o_g = sigmoid(gi[3 * h_dim + k] + gh[3 * h_dim + k]);
        let nc = f_g * c[k] + i_g * g_g;
        c[k] = nc;
        h[k] = o_g * nc.tanh();
      }
    }
    h
  }
}

/// Complete DBS chunk router weights.
pub struct Router {
  pub embed_dim: usize,
  pub max_chunks: usize,
  pub regions: Vec<RegionSpec>,
  pub conv1: Conv2d,
  pub conv2: Conv2d,
  pub conv3: Linear,
  pub energy_proj: Linear,
  pub lstm_fwd: LstmDir,
  pub lstm_bwd: LstmDir,
  pub band_emb: Vec<f32>, // [n_regions, embed_dim]
  pub sim_q: Linear,
  pub sim_k: Linear,
  pub energy_strength: f32,
  pub chunker_gn_w: Vec<f32>, // [2]
  pub chunker_gn_b: Vec<f32>, // [2]
  pub chunker_proj: Linear,   // 2 -> embed_dim
  pub logit_weight: [f32; 4], // [sim, time, phase, peak]
  pub logit_bias: f32,
}

/// Partition metadata for one coarse region, used by the dechunker to gather back to `F_r`.
#[derive(Debug, Clone)]
pub struct RegionPartition {
  pub region_idx: usize,
  pub f_start: usize,
  pub f_end: usize,
  /// Number of chunks produced for this region (`<= max_chunks`).
  pub n_chunks: usize,
  /// Sorted boundary indices inside `0..F_r`, starting with `0`.
  pub boundaries: Vec<usize>,
  /// Segment index in `0..n_chunks` for each local frequency bin `0..F_r`.
  pub segment_of_bin: Vec<usize>,
  /// Softmax pooling weights per local frequency bin (summing to 1 within each segment).
  pub pool_weights: Vec<f32>,
}

/// Output of routing all coarse regions.
#[derive(Debug, Clone)]
pub struct RouterOutput {
  /// Packed band tokens of shape `[total_chunks, n_frames, embed_dim]`.
  pub tokens: Vec<f32>,
  pub total_chunks: usize,
  pub partitions: Vec<RegionPartition>,
}

impl Router {
  /// Runs the router over the full `[n_frames, n_bins]` spectrogram, returning packed chunk tokens
  /// `[B, T, D]` and per-region partitions.
  pub fn forward(&self, spec: &Spectrogram) -> RouterOutput {
    let t_len = spec.n_frames;
    let d = self.embed_dim;
    let mut all_tokens = Vec::new();
    let mut partitions = Vec::with_capacity(self.regions.len());
    let mut total_chunks = 0usize;

    for (r_idx, &region) in self.regions.iter().enumerate() {
      let f_r = region.width();
      let mut re_r = vec![0.0f32; t_len * f_r];
      let mut im_r = vec![0.0f32; t_len * f_r];
      let mut mag_r = vec![0.0f32; t_len * f_r];
      let mut phase_r = vec![0.0f32; t_len * f_r];
      let mut ri_r = vec![0.0f32; t_len * f_r * 2];

      for t in 0..t_len {
        let src_off = t * spec.n_bins + region.f_start;
        let dst_off = t * f_r;
        for f in 0..f_r {
          let rv = spec.re[src_off + f];
          let iv = spec.im[src_off + f];
          re_r[dst_off + f] = rv;
          im_r[dst_off + f] = iv;
          mag_r[dst_off + f] = rv.hypot(iv);
          phase_r[dst_off + f] = iv.atan2(rv);
          ri_r[(dst_off + f) * 2] = rv;
          ri_r[(dst_off + f) * 2 + 1] = iv;
        }
      }

      // 1. SharedChunkRouterBackbone.
      let router_feat = self.run_backbone(&ri_r, &mag_r, t_len, f_r, region.use_energy);

      // 2. SharedBandSimilarityProjection (adjacent bins within region).
      let sim_dist = self.similarity_projection(&router_feat, r_idx, &mag_r, t_len, f_r);

      // 3. PhysicsChunker terms.
      let term_time = physics_term_time(&mag_r, t_len, f_r);
      let term_phase = physics_term_phase(&phase_r, t_len, f_r);
      let term_peak = physics_term_peak(&mag_r, t_len, f_r);

      let mut logits = vec![0.0f32; f_r];
      for f in 0..f_r {
        logits[f] = self.logit_weight[0] * sim_dist[f]
          + self.logit_weight[1] * term_time[f]
          + self.logit_weight[2] * term_phase[f]
          + self.logit_weight[3] * term_peak[f]
          + self.logit_bias;
      }
      logits[0] = 10.0;
      let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();

      // Hard top-K: force bin 0, take top (K - 1) from 1..f_r, then sort ascending.
      let k = self.max_chunks.min(f_r);
      let boundaries = select_top_k_boundaries(&probs, k);
      let n_chunks = boundaries.len();

      let mut segment_of_bin = vec![0usize; f_r];
      let mut pool_weights = vec![0.0f32; f_r];
      for s in 0..n_chunks {
        let start = boundaries[s];
        let end = if s + 1 < n_chunks { boundaries[s + 1] } else { f_r };
        let seg_slice = &mut pool_weights[start..end];
        seg_slice.copy_from_slice(&logits[start..end]);
        softmax_row(seg_slice, 1.0);
        for bin in &mut segment_of_bin[start..end] {
          *bin = s;
        }
      }

      // GroupNorm(1, 2, eps=1e-8) + Conv2d(2 -> embed_dim, 1x1).
      group_norm(&mut ri_r, (&self.chunker_gn_w, &self.chunker_gn_b), 1e-8);
      let mut emb = vec![0.0f32; t_len * f_r * d];
      gemm(&ri_r, &self.chunker_proj, &mut emb, t_len * f_r, Epilogue::Bias);

      // Segment softmax pool -> [n_chunks, t_len, d].
      let mut region_tokens = vec![0.0f32; n_chunks * t_len * d];
      for s in 0..n_chunks {
        let start = boundaries[s];
        let end = if s + 1 < n_chunks { boundaries[s + 1] } else { f_r };
        for t in 0..t_len {
          let dst = &mut region_tokens[(s * t_len + t) * d..][..d];
          for f in start..end {
            let w = pool_weights[f];
            let src = &emb[(t * f_r + f) * d..][..d];
            for (dv, &sv) in dst.iter_mut().zip(src) {
              *dv += w * sv;
            }
          }
        }
      }

      all_tokens.extend_from_slice(&region_tokens);
      total_chunks += n_chunks;
      partitions.push(RegionPartition {
        region_idx: r_idx,
        f_start: region.f_start,
        f_end: region.f_end,
        n_chunks,
        boundaries,
        segment_of_bin,
        pool_weights,
      });
    }

    RouterOutput { tokens: all_tokens, total_chunks, partitions }
  }

  /// Runs the folded 2D CNN, optional per-frame energy MLP, and BiLSTM over time, returning
  /// `[h_fwd_last, h_bwd_last]` of length `embed_dim` (`132`).
  fn run_backbone(
    &self,
    ri: &[f32],
    mag: &[f32],
    t_len: usize,
    f_r: usize,
    use_energy: bool,
  ) -> Vec<f32> {
    let d = self.embed_dim;
    if t_len == 0 || f_r == 0 {
      return vec![0.0f32; d];
    }

    let (c1, t1, f1) = self.conv1.forward(ri, t_len, f_r, true);
    let (c2, t2, f2) = self.conv2.forward(&c1, t1, f1, true);
    let mut c3 = vec![0.0f32; t2 * f2 * d];
    gemm(&c2, &self.conv3, &mut c3, t2 * f2, Epilogue::Bias);

    // Mean-pool over downsampled frequency dimension -> [t2, d].
    let inv_f2 = 1.0 / f2 as f32;
    let mut lstm_in = vec![0.0f32; t2 * (d + ENERGY_HIDDEN)];
    let mut e_out = [0.0f32; ENERGY_HIDDEN];
    for t in 0..t2 {
      let row_in = &mut lstm_in[t * (d + ENERGY_HIDDEN)..][..d + ENERGY_HIDDEN];
      for f in 0..f2 {
        let src = &c3[(t * f2 + f) * d..][..d];
        for (dst, &sv) in row_in[..d].iter_mut().zip(src) {
          *dst += sv;
        }
      }
      for dst in &mut row_in[..d] {
        *dst *= inv_f2;
      }

      if use_energy {
        let mag_t = &mag[t.min(t_len - 1) * f_r..][..f_r];
        let stats = energy_stats(mag_t);
        gemv(&stats, &self.energy_proj, &mut e_out, Epilogue::Bias);
        for (dst, &ev) in row_in[d..].iter_mut().zip(&e_out) {
          *dst = ev.max(0.0);
        }
      }
    }

    let h_fwd = self.lstm_fwd.forward_last(&lstm_in, t2, false);
    let h_bwd = self.lstm_bwd.forward_last(&lstm_in, t2, true);
    let mut out = Vec::with_capacity(d);
    out.extend_from_slice(&h_fwd);
    out.extend_from_slice(&h_bwd);
    out
  }

  /// `SharedBandSimilarityProjection`: `0.5 * (1 - dot(q[f], k[f-1]))` scaled by
  /// `1 + sigmoid(energy_strength) * sigmoid(mean|delta_energy|)` clamped to `<= 1.0`, bin 0 = `1`.
  fn similarity_projection(
    &self,
    router_feat: &[f32],
    band_id: usize,
    mag: &[f32],
    t_len: usize,
    f_r: usize,
  ) -> Vec<f32> {
    let d = self.embed_dim;
    let emb = &self.band_emb[band_id * d..][..d];
    let mut feat = vec![0.0f32; d];
    for ((dst, &rv), &ev) in feat.iter_mut().zip(router_feat).zip(emb) {
      *dst = rv + ev;
    }

    let mut q = vec![0.0f32; d];
    let mut k = vec![0.0f32; d];
    gemv(&feat, &self.sim_q, &mut q, Epilogue::Bias);
    gemv(&feat, &self.sim_k, &mut k, Epilogue::Bias);
    l2_normalize_inplace(&mut q);
    l2_normalize_inplace(&mut k);

    let base_dist = 0.5 * (1.0 - dot_f32(&q, &k));
    let strength = sigmoid(self.energy_strength);

    let mut out = vec![1.0f32; f_r];
    if t_len == 0 {
      return out;
    }
    let inv_t = 1.0 / t_len as f32;
    for (f, dst) in out.iter_mut().enumerate().skip(1) {
      let mut mean_delta = 0.0f32;
      for t in 0..t_len {
        let row = &mag[t * f_r..][..f_r];
        mean_delta += (row[f] - row[f - 1]).abs();
      }
      mean_delta *= inv_t;
      let scale = 1.0 + strength * sigmoid(mean_delta);
      *dst = (base_dist * scale).min(1.0);
    }
    out
  }
}

/// `[log1p(mean), log1p(max / max(mean, 1e-6)), log1p(std_ddof0 / max(mean, 1e-6))]`.
pub fn energy_stats(mag: &[f32]) -> [f32; 3] {
  if mag.is_empty() {
    return [0.0; 3];
  }
  let n = mag.len() as f32;
  let mean = mag.iter().copied().sum::<f32>() / n;
  let max_val = mag.iter().copied().fold(0.0f32, f32::max);
  let var = mag.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
  let std_pop = var.sqrt();
  let denom = mean.max(1e-6);
  [mean.ln_1p(), (max_val / denom).ln_1p(), (std_pop / denom).ln_1p()]
}

/// `term_time[f] = 1 - cos_sim(centered_mag[:, f], centered_mag[:, f-1])`.
pub fn physics_term_time(mag: &[f32], t_len: usize, f_r: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; f_r];
  if t_len == 0 || f_r <= 1 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let mut means = vec![0.0f32; f_r];
  for t in 0..t_len {
    let row = &mag[t * f_r..][..f_r];
    for (m, &v) in means.iter_mut().zip(row) {
      *m += v;
    }
  }
  for m in &mut means {
    *m *= inv_t;
  }

  for (f, dst) in out.iter_mut().enumerate().skip(1) {
    let (mut num, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    let (ma, mb) = (means[f], means[f - 1]);
    for t in 0..t_len {
      let row = &mag[t * f_r..][..f_r];
      let a = row[f] - ma;
      let b = row[f - 1] - mb;
      num += a * b;
      na += a * a;
      nb += b * b;
    }
    let denom = (na * nb).sqrt().max(1e-8);
    *dst = 1.0 - (num / denom).clamp(-1.0, 1.0);
  }
  out
}

/// Wraps an angle in radians into `[-pi, pi)`.
#[inline]
pub fn wrap_to_pi(x: f32) -> f32 {
  (x + PI).rem_euclid(TAU) - PI
}

/// `term_phase[f]` = unbiased sample std (`correction=1`, denominator `T - 1`) of wrapped phase
/// differences `wrap_to_pi(phase[t, f] - phase[t, f-1])`.
pub fn physics_term_phase(phase: &[f32], t_len: usize, f_r: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; f_r];
  if t_len <= 1 || f_r <= 1 {
    return out;
  }
  let mut diffs = vec![0.0f32; t_len];
  let inv_t = 1.0 / t_len as f32;
  let inv_tm1 = 1.0 / (t_len - 1) as f32;
  for (f, dst) in out.iter_mut().enumerate().skip(1) {
    let mut sum = 0.0f32;
    for (t, d) in diffs.iter_mut().enumerate() {
      let row = &phase[t * f_r..][..f_r];
      let v = wrap_to_pi(row[f] - row[f - 1]);
      *d = v;
      sum += v;
    }
    let mean = sum * inv_t;
    let var = diffs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_tm1;
    *dst = var.sqrt();
  }
  out
}

/// `term_peak[f] = relu(2 * m[f] - m[f-1] - m[f+1])` with replicate padding at boundaries.
pub fn physics_term_peak(mag: &[f32], t_len: usize, f_r: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; f_r];
  if t_len == 0 || f_r == 0 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let mut m = vec![0.0f32; f_r];
  for t in 0..t_len {
    let row = &mag[t * f_r..][..f_r];
    for (dst, &v) in m.iter_mut().zip(row) {
      *dst += v;
    }
  }
  for v in &mut m {
    *v *= inv_t;
  }
  for f in 0..f_r {
    let left = if f == 0 { m[0] } else { m[f - 1] };
    let right = if f + 1 == f_r { m[f_r - 1] } else { m[f + 1] };
    out[f] = (2.0 * m[f] - left - right).max(0.0);
  }
  out
}

/// Hard top-K boundary selection: forces bin 0, picks top `k - 1` bins from `1..probs.len()`
/// (breaking ties by smaller bin index), then returns sorted ascending indices.
pub fn select_top_k_boundaries(probs: &[f32], k: usize) -> Vec<usize> {
  let f_r = probs.len();
  if f_r == 0 || k == 0 {
    return Vec::new();
  }
  let take = k.min(f_r);
  if take == 1 {
    return vec![0];
  }
  let mut candidates: Vec<usize> = (1..f_r).collect();
  candidates.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
  candidates.truncate(take - 1);
  candidates.push(0);
  candidates.sort_unstable();
  candidates
}

#[inline]
pub(super) fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + (-x).exp())
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
  crate::cpu::dot(a, b)
}

#[inline]
fn l2_normalize_inplace(x: &mut [f32]) {
  let norm = x.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
  let inv = 1.0 / norm;
  for v in x {
    *v *= inv;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn phase_std_uses_bessel_correction_and_wrapping() {
    // 4 frames, 2 bins: wrapped diffs should be [0.1, -0.1, 0.2, -0.2]
    // even when raw differences jump across +-pi.
    let phase = vec![
      0.0,
      0.1,
      PI - 0.05,
      -PI + 0.05, // diff = -2*pi + 0.1 -> wraps to +0.1
      -PI + 0.05,
      PI - 0.05, // diff = 2*pi - 0.1 -> wraps to -0.1
      0.0,
      0.2,
    ];
    let term = physics_term_phase(&phase, 4, 2);
    assert_eq!(term[0], 0.0);

    // diffs = [0.1, 0.1, -0.1, 0.2], mean = 0.075
    let diffs = [0.1f32, 0.1, -0.1, 0.2];
    let mean = diffs.iter().sum::<f32>() / 4.0;
    let ss: f32 = diffs.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let std_unbiased = (ss / 3.0).sqrt();
    let std_pop = (ss / 4.0).sqrt();
    assert!((term[1] - std_unbiased).abs() < 1e-6, "got {}, want {std_unbiased}", term[1]);
    assert!((term[1] - std_pop).abs() > 1e-2, "must differ from correction=0");
  }

  #[test]
  fn energy_stats_uses_population_std() {
    let mag = [1.0f32, 3.0, 5.0, 7.0]; // mean=4, max=7, var_pop=5, std_pop=sqrt(5)
    let got = energy_stats(&mag);
    let want = [4.0f32.ln_1p(), (7.0f32 / 4.0).ln_1p(), (5.0f32.sqrt() / 4.0).ln_1p()];
    for i in 0..3 {
      assert!((got[i] - want[i]).abs() < 1e-6);
    }
  }

  #[test]
  fn top_k_always_forces_bin_zero_and_sorts() {
    let probs = [0.01f32, 0.9, 0.2, 0.95, 0.5, 0.8];
    let b = select_top_k_boundaries(&probs, 4);
    assert_eq!(b, vec![0, 1, 3, 5]);
  }
}
