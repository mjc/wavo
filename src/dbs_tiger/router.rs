// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Dynamic Band Splitting router for DBS-TIGER-DnR (`JusperLee/DBS-TIGER-DnR`):
//! - `SharedChunkRouterBackbone`: folded `Conv2d(2->32, 3x3, s=(1,2), p=1)` + ReLU, folded
//!   `Conv2d(32->64, 3x3, s=(1,2), p=1)` + ReLU, `Conv2d(64->132, 1x1)` yielding `[F, T2, D]`,
//!   optional per-bin energy feature `Linear(3->33)` + ReLU broadcast across `T2`, and 1-layer
//!   BiLSTM (`input=165, hidden=66` per dir) run per frequency bin keeping `[h_fwd, h_bwd]` (`132`).
//! - `SharedBandSimilarityProjection`: `feat[f] = router_feat[f] + band_embedding[band_id]`,
//!   L2-norm `W_q(feat)` and `W_k(feat)` (no bias), `0.5 * (1 - dot(q[f], k[f-1]))`, gated by
//!   `1 + sigmoid(energy_strength) * sigmoid(mean|delta_energy|)` clamped to `<= 1.0`, bin 0 = `1`.
//! - Per-region `PhysicsChunker`: `term_time`, `term_phase` (unbiased std, wrapped to `[-pi, pi)`),
//!   `term_peak`, `alpha * term_time + beta * term_phase + gamma * term_peak + residual_scale * sim
//!   + bias[f]`, `logits[0] = 10.0`, hard top-K (bin 0 forced + top `K - 1` of `1..`),
//!   `GroupNorm(1, 2, eps=1e-8)` + `Conv2d(2->132, 1x1)`, confidence-weighted `chunk_attn` pooling,
//!   and per-token `token_probs` for the dechunker's recursive smoothing.

use std::f32::consts::{PI, TAU};

use super::stft::Spectrogram;
use crate::cpu::gemm::{Linear, gemm, gemv};
use crate::cpu::ops::{group_norm, softmax_row};
use crate::gpu::Epilogue;

pub const ENERGY_HIDDEN: usize = 33;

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
  pub stride_f: usize,
  pub stride_t: usize,
  pub pad_f: usize,
  pub pad_t: usize,
  pub weight: Vec<f32>,
  pub bias: Vec<f32>,
}

impl Conv2d {
  /// Runs 2D convolution over `[f_in, t_in, in_ch]` into `[f_out, t_out, out_ch]`.
  pub fn forward(
    &self,
    x: &[f32],
    f_in: usize,
    t_in: usize,
    relu: bool,
  ) -> (Vec<f32>, usize, usize) {
    let f_out = (f_in + 2 * self.pad_f - self.kh) / self.stride_f + 1;
    let t_out = (t_in + 2 * self.pad_t - self.kw) / self.stride_t + 1;
    let mut out = vec![0.0f32; f_out * t_out * self.out_ch];
    let k_area = self.kh * self.kw;

    for fo in 0..f_out {
      let f_base = fo * self.stride_f;
      for to in 0..t_out {
        let t_base = to * self.stride_t;
        let out_row = &mut out[(fo * t_out + to) * self.out_ch..][..self.out_ch];
        for (co, dst) in out_row.iter_mut().enumerate() {
          let mut acc = self.bias[co];
          let w_co = &self.weight[co * self.in_ch * k_area..];
          for kh in 0..self.kh {
            let fi = (f_base + kh) as isize - self.pad_f as isize;
            if fi < 0 || fi >= f_in as isize {
              continue;
            }
            let fi = fi as usize;
            for kw in 0..self.kw {
              let ti = (t_base + kw) as isize - self.pad_t as isize;
              if ti < 0 || ti >= t_in as isize {
                continue;
              }
              let ti = ti as usize;
              let x_row = &x[(fi * t_in + ti) * self.in_ch..][..self.in_ch];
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
    (out, f_out, t_out)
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

/// Per-region `PhysicsChunker` parameters.
pub struct RegionChunker {
  pub alpha: f32,
  pub beta: f32,
  pub gamma: f32,
  pub residual_scale: f32,
  pub boundary_pool_gain: f32,
  pub interior_pool_gain: f32,
  pub bias: Vec<f32>, // [F_r]
  pub gn_w: Vec<f32>, // [2]
  pub gn_b: Vec<f32>, // [2]
  pub proj: Linear,   // 2 -> embed_dim
  pub attn0: Linear,  // embed_dim -> embed_dim / 2
  pub attn2: Linear,  // embed_dim / 2 -> 1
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
  pub chunkers: Vec<RegionChunker>,
}

/// Partition metadata for one coarse region, used by the dechunker to gather back to `F_r`.
#[derive(Debug, Clone)]
pub struct RegionPartition {
  pub f_start: usize,
  pub f_end: usize,
  /// Number of chunks produced for this region (`<= max_chunks`).
  pub n_chunks: usize,
  /// Segment index in `0..n_chunks` for each local frequency bin `0..F_r`.
  pub segment_of_bin: Vec<usize>,
  /// Per-token smoothing probability (`0.5 * (boundary_p + conf_mean)`).
  pub token_probs: Vec<f32>,
  /// Validity mask for each token slot.
  pub token_mask: Vec<bool>,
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

    for (r_idx, (&region, chunker)) in self.regions.iter().zip(&self.chunkers).enumerate() {
      let f_r = region.width();
      // Layout `[f_r, t_len, 2]` (matches PyTorch `[1, 2, F_r, T]` with stride=(1, 2) on T).
      let mut ri_ft = vec![0.0f32; f_r * t_len * 2];
      let mut mag_ft = vec![0.0f32; f_r * t_len];
      let mut mag_phys_ft = vec![0.0f32; f_r * t_len];
      let mut phase_ft = vec![0.0f32; f_r * t_len];

      for f in 0..f_r {
        for t in 0..t_len {
          let idx = t * spec.n_bins + region.f_start + f;
          let rv = spec.re[idx];
          let iv = spec.im[idx];
          let ft = f * t_len + t;
          ri_ft[ft * 2] = rv;
          ri_ft[ft * 2 + 1] = iv;
          let m = rv.hypot(iv);
          mag_ft[ft] = m;
          mag_phys_ft[ft] = m + 1e-6;
          phase_ft[ft] = iv.atan2(rv);
        }
      }

      let energies =
        if region.use_energy { Some(compute_region_energy(&mag_ft, f_r, t_len)) } else { None };

      // 1. SharedChunkRouterBackbone -> [f_r, d].
      let router_feat = self.run_backbone(&ri_ft, energies.as_deref(), f_r, t_len);

      // 2. SharedBandSimilarityProjection -> [f_r].
      let sim = self.similarity_projection(&router_feat, r_idx, energies.as_deref(), f_r);

      // 3. PhysicsChunker terms (match upstream PhysicsChunker.physics_features).
      let term_time = physics_term_time(&mag_phys_ft, f_r, t_len);
      let term_phase = physics_term_phase(&phase_ft, f_r, t_len);
      let term_peak = physics_term_peak(&mag_phys_ft, f_r, t_len);

      let mut logits = vec![0.0f32; f_r];
      for f in 0..f_r {
        logits[f] = chunker.alpha * term_time[f]
          + chunker.beta * term_phase[f]
          + chunker.gamma * term_peak[f]
          + chunker.residual_scale * sim[f]
          + chunker.bias[f];
      }
      logits[0] = 10.0;
      let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();

      let k = self.max_chunks.min(f_r);
      let boundaries = select_top_k_boundaries(&probs, k);
      let n_chunks = boundaries.len();

      let mut is_boundary = vec![false; f_r];
      for &b in &boundaries {
        is_boundary[b] = true;
      }

      let mut segment_of_bin = vec![0usize; f_r];
      for s in 0..n_chunks {
        let start = boundaries[s];
        let end = if s + 1 < n_chunks { boundaries[s + 1] } else { f_r };
        for bin in &mut segment_of_bin[start..end] {
          *bin = s;
        }
      }

      // Per-region encoder_proj: GroupNorm(1, 2, eps=1e-8) + Conv2d(2 -> D, 1x1).
      group_norm(&mut ri_ft, (&chunker.gn_w, &chunker.gn_b), 1e-8);
      let mut feat_ft = vec![0.0f32; f_r * t_len * d];
      gemm(&ri_ft, &chunker.proj, &mut feat_ft, f_r * t_len, Epilogue::Bias);

      // chunk_attn(mean_t(features)) + log(pool_weights).
      let inv_t = if t_len > 0 { 1.0 / t_len as f32 } else { 0.0 };
      let b_gain = sigmoid(chunker.boundary_pool_gain);
      let i_gain = sigmoid(chunker.interior_pool_gain);
      let attn_h = chunker.attn0.n;
      let mut mean_f = vec![0.0f32; d];
      let mut h_buf = vec![0.0f32; attn_h];
      let mut out_1 = [0.0f32; 1];
      let mut scores = vec![0.0f32; f_r];
      for f in 0..f_r {
        mean_f.fill(0.0);
        for t in 0..t_len {
          let src = &feat_ft[(f * t_len + t) * d..][..d];
          for (mv, &sv) in mean_f.iter_mut().zip(src) {
            *mv += sv;
          }
        }
        for mv in &mut mean_f {
          *mv *= inv_t;
        }
        gemv(&mean_f, &chunker.attn0, &mut h_buf, Epilogue::Bias);
        for hv in &mut h_buf {
          *hv = hv.tanh();
        }
        gemv(&h_buf, &chunker.attn2, &mut out_1, Epilogue::Bias);
        let p = probs[f];
        let pw = 1.0 + if is_boundary[f] { b_gain * p } else { i_gain * p };
        scores[f] = out_1[0] + pw.max(1e-6).ln();
      }

      // Segment softmax pool -> [n_chunks, t_len, d], plus token_probs / token_mask.
      let mut region_tokens = vec![0.0f32; n_chunks * t_len * d];
      let mut token_probs = vec![0.0f32; n_chunks];
      let mut token_mask = vec![false; n_chunks];
      let mut seg_weights = Vec::new();
      for s in 0..n_chunks {
        let start = boundaries[s];
        let end = if s + 1 < n_chunks { boundaries[s + 1] } else { f_r };
        if end <= start {
          continue;
        }
        seg_weights.resize(end - start, 0.0);
        seg_weights.copy_from_slice(&scores[start..end]);
        softmax_row(&mut seg_weights, 1.0);

        let mut conf_sum = 0.0f32;
        for (offset, f) in (start..end).enumerate() {
          let w = seg_weights[offset];
          conf_sum += if is_boundary[f] { probs[f] } else { 1.0 - probs[f] };
          for t in 0..t_len {
            let src = &feat_ft[(f * t_len + t) * d..][..d];
            let dst = &mut region_tokens[(s * t_len + t) * d..][..d];
            for (dv, &sv) in dst.iter_mut().zip(src) {
              *dv += w * sv;
            }
          }
        }
        let conf_mean = conf_sum / (end - start) as f32;
        let boundary_p = probs[start];
        token_probs[s] = 0.5 * (boundary_p + conf_mean);
        token_mask[s] = true;
      }

      all_tokens.extend_from_slice(&region_tokens);
      total_chunks += n_chunks;
      partitions.push(RegionPartition {
        f_start: region.f_start,
        f_end: region.f_end,
        n_chunks,
        segment_of_bin,
        token_probs,
        token_mask,
      });
    }

    RouterOutput { tokens: all_tokens, total_chunks, partitions }
  }

  /// Runs the folded 2D CNN (`stride=(1, 2)` along time), optional per-bin energy MLP, and
  /// per-bin BiLSTM over time, returning `[f_r, embed_dim]`.
  fn run_backbone(
    &self,
    ri_ft: &[f32],
    energies: Option<&[[f32; 3]]>,
    f_r: usize,
    t_len: usize,
  ) -> Vec<f32> {
    let d = self.embed_dim;
    if t_len == 0 || f_r == 0 {
      return vec![0.0f32; f_r * d];
    }

    let (c1, f1, t1) = self.conv1.forward(ri_ft, f_r, t_len, true);
    let (c2, f2, t2) = self.conv2.forward(&c1, f1, t1, true);
    debug_assert_eq!(f2, f_r);
    let mut c3 = vec![0.0f32; f2 * t2 * d];
    gemm(&c2, &self.conv3, &mut c3, f2 * t2, Epilogue::Bias);

    let in_dim = d + ENERGY_HIDDEN;
    let mut seq = vec![0.0f32; t2 * in_dim];
    let mut e_out = [0.0f32; ENERGY_HIDDEN];
    let mut out = vec![0.0f32; f_r * d];

    for f in 0..f_r {
      if let Some(en) = energies {
        gemv(&en[f], &self.energy_proj, &mut e_out, Epilogue::Bias);
        for ev in &mut e_out {
          *ev = ev.max(0.0);
        }
      } else {
        e_out.fill(0.0);
      }
      for t in 0..t2 {
        let row = &mut seq[t * in_dim..][..in_dim];
        row[..d].copy_from_slice(&c3[(f * t2 + t) * d..][..d]);
        row[d..].copy_from_slice(&e_out);
      }
      let h_fwd = self.lstm_fwd.forward_last(&seq, t2, false);
      let h_bwd = self.lstm_bwd.forward_last(&seq, t2, true);
      let dst = &mut out[f * d..][..d];
      let half = d / 2;
      dst[..half].copy_from_slice(&h_fwd);
      dst[half..].copy_from_slice(&h_bwd);
    }
    out
  }

  /// `SharedBandSimilarityProjection`: `0.5 * (1 - dot(q[f], k[f-1]))` gated by energy delta.
  fn similarity_projection(
    &self,
    router_feat: &[f32],
    band_id: usize,
    energies: Option<&[[f32; 3]]>,
    f_r: usize,
  ) -> Vec<f32> {
    let d = self.embed_dim;
    let emb = &self.band_emb[band_id * d..][..d];
    let mut feat = vec![0.0f32; f_r * d];
    for f in 0..f_r {
      let src = &router_feat[f * d..][..d];
      let dst = &mut feat[f * d..][..d];
      for ((dv, &rv), &ev) in dst.iter_mut().zip(src).zip(emb) {
        *dv = rv + ev;
      }
    }

    let mut q = vec![0.0f32; f_r * d];
    let mut k = vec![0.0f32; f_r * d];
    gemm(&feat, &self.sim_q, &mut q, f_r, Epilogue::Bias);
    gemm(&feat, &self.sim_k, &mut k, f_r, Epilogue::Bias);
    for f in 0..f_r {
      l2_normalize_inplace(&mut q[f * d..][..d], 1e-12);
      l2_normalize_inplace(&mut k[f * d..][..d], 1e-12);
    }

    let strength = sigmoid(self.energy_strength);
    let mut out = vec![1.0f32; f_r];
    for (f, dst) in out.iter_mut().enumerate().skip(1) {
      let mut score = 0.5 * (1.0 - dot_f32(&q[f * d..][..d], &k[(f - 1) * d..][..d]));
      if let Some(en) = energies {
        let delta = ((en[f][0] - en[f - 1][0]).abs()
          + (en[f][1] - en[f - 1][1]).abs()
          + (en[f][2] - en[f - 1][2]).abs())
          * (1.0 / 3.0);
        score = (score * (1.0 + strength * sigmoid(delta))).min(1.0);
      }
      *dst = score;
    }
    out
  }
}

/// Computes `[log1p(mean), log1p(max / max(mean, 1e-6)), log1p(std_ddof0 / max(mean, 1e-6))]`
/// for each frequency bin across time (`mag_ft` laid out `[f_r, t_len]`).
fn compute_region_energy(mag_ft: &[f32], f_r: usize, t_len: usize) -> Vec<[f32; 3]> {
  (0..f_r).map(|f| energy_stats(&mag_ft[f * t_len..][..t_len])).collect()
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

/// `term_time[f] = 1 - dot(norm(centered_mag[f]), norm(centered_mag[f-1]))`, bin 0 = `1.0`.
pub fn physics_term_time(mag_ft: &[f32], f_r: usize, t_len: usize) -> Vec<f32> {
  let mut out = vec![1.0f32; f_r];
  if t_len == 0 || f_r <= 1 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let mut normed = vec![0.0f32; f_r * t_len];
  for f in 0..f_r {
    let src = &mag_ft[f * t_len..][..t_len];
    let mean = src.iter().copied().sum::<f32>() * inv_t;
    let dst = &mut normed[f * t_len..][..t_len];
    for (dv, &sv) in dst.iter_mut().zip(src) {
      *dv = sv - mean;
    }
    l2_normalize_inplace(dst, 1e-12);
  }
  for (f, dst) in out.iter_mut().enumerate().skip(1) {
    *dst = 1.0 - dot_f32(&normed[(f - 1) * t_len..][..t_len], &normed[f * t_len..][..t_len]);
  }
  out
}

/// Wraps an angle in radians into `[-pi, pi)`.
#[inline]
pub fn wrap_to_pi(x: f32) -> f32 {
  (x + PI).rem_euclid(TAU) - PI
}

/// `term_phase[f]` = unbiased sample std (`correction=1`) of wrapped phase differences
/// `wrap_to_pi(phase[f, t] - phase[f-1, t])`, bin 0 = `1.0`.
pub fn physics_term_phase(phase_ft: &[f32], f_r: usize, t_len: usize) -> Vec<f32> {
  let mut out = vec![1.0f32; f_r];
  if t_len <= 1 || f_r <= 1 {
    return out;
  }
  let mut diffs = vec![0.0f32; t_len];
  let inv_t = 1.0 / t_len as f32;
  let inv_tm1 = 1.0 / (t_len - 1) as f32;
  for (f, dst) in out.iter_mut().enumerate().skip(1) {
    let prev = &phase_ft[(f - 1) * t_len..][..t_len];
    let cur = &phase_ft[f * t_len..][..t_len];
    let mut sum = 0.0f32;
    for t in 0..t_len {
      let v = wrap_to_pi(cur[t] - prev[t]);
      diffs[t] = v;
      sum += v;
    }
    let mean = sum * inv_t;
    let var = diffs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_tm1;
    *dst = var.sqrt();
  }
  out
}

/// `term_peak[f] = relu(2 * m[f] - m[f-1] - m[f+1])` with replicate padding at boundaries.
pub fn physics_term_peak(mag_ft: &[f32], f_r: usize, t_len: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; f_r];
  if t_len == 0 || f_r == 0 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let m: Vec<f32> =
    (0..f_r).map(|f| mag_ft[f * t_len..][..t_len].iter().copied().sum::<f32>() * inv_t).collect();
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
fn l2_normalize_inplace(x: &mut [f32], eps: f32) {
  let norm = x.iter().map(|&v| v * v).sum::<f32>().sqrt().max(eps);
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
    // 2 bins x 4 frames (`[f_r, t_len]`): wrapped diffs = [0.1, 0.1, -0.1, 0.2]
    let phase_ft = vec![
      0.0,
      PI - 0.05,
      -PI + 0.05,
      0.0, // bin 0
      0.1,
      -PI + 0.05,
      PI - 0.05,
      0.2, // bin 1
    ];
    let term = physics_term_phase(&phase_ft, 2, 4);
    assert_eq!(term[0], 1.0);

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
