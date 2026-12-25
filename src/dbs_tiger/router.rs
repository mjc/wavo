// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Dynamic Band Splitting router for DBS-TIGER-DnR (`JusperLee/DBS-TIGER-DnR`):
//! - `SharedChunkRouterBackbone`: folded `Conv2d(2->32, 3x3, s=(1,2), p=1)` + ReLU, folded
//!   `Conv2d(32->64, 3x3, s=(1,2), p=1)` + ReLU, `Conv2d(64->132, 1x1)` yielding `[F, T2, D]`,
//!   optional per-bin energy feature `Linear(3->33)` + ReLU broadcast across `T2`, and 1-layer
//!   BiLSTM (`input=165, hidden=66` per dir) run per frequency bin keeping `[h_fwd, h_bwd]`
//!   (`132`).
//! - `SharedBandSimilarityProjection`: `feat[f] = router_feat[f] + band_embedding[band_id]`,
//!   L2-norm `W_q(feat)` and `W_k(feat)` (no bias), `0.5 * (1 - dot(q[f], k[f-1]))`, gated by `1 +
//!   sigmoid(energy_strength) * sigmoid(mean|delta_energy|)` clamped to `<= 1.0`, bin 0 = `1`.
//! - Per-region `PhysicsChunker`: `term_time`, `term_phase` (unbiased std, wrapped to `[-pi, pi)`),
//!   `term_peak`, `alpha * term_time + beta * term_phase + gamma * term_peak + residual_scale * sim
//!   + bias[f]`, `logits[0] = 10.0`, hard top-K (bin 0 forced + top `K - 1` of `1..`),
//!   `GroupNorm(1, 2, eps=1e-8)` + `Conv2d(2->132, 1x1)`, confidence-weighted `chunk_attn` pooling,
//!   and per-token `token_probs` for the dechunker's recursive smoothing.

use std::f32::consts::{PI, TAU};

use super::separator::{
  PackedLinear, fast_sigmoid, fast_sigmoid_fma, fast_tanh_fma, glob_ln_inplace,
};
use super::stft::Spectrogram;
use crate::cpu::gemm::MR;
use crate::cpu::ops::softmax_row;
use crate::cpu::par_each;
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

/// 2D convolution parameters prepacked into `[out_ch, in_ch * kh * kw]` row panels.
pub struct Conv2d {
  pub out_ch: usize,
  pub in_ch: usize,
  pub kh: usize,
  pub kw: usize,
  pub stride_f: usize,
  pub stride_t: usize,
  pub pad_f: usize,
  pub pad_t: usize,
  pub linear: PackedLinear,
}

impl Conv2d {
  #[inline]
  pub fn out_dims(&self, f_in: usize, t_in: usize) -> (usize, usize) {
    let f_out = (f_in + 2 * self.pad_f - self.kh) / self.stride_f + 1;
    let t_out = (t_in + 2 * self.pad_t - self.kw) / self.stride_t + 1;
    (f_out, t_out)
  }

  /// Writes im2col rows for output frequency row `fo` into `col[..t_out * in_ch * kh * kw]`.
  fn im2col_row(
    &self,
    x: &[f32],
    f_in: usize,
    t_in: usize,
    fo: usize,
    t_out: usize,
    col: &mut [f32],
  ) {
    let k_area = self.kh * self.kw;
    let width = self.in_ch * k_area;
    let col = &mut col[..t_out * width];
    col.fill(0.0);
    let f_base = fo * self.stride_f;
    let f_in_i = f_in as isize;
    let t_in_i = t_in as isize;

    for kh in 0..self.kh {
      let fi = (f_base + kh) as isize - self.pad_f as isize;
      if fi < 0 || fi >= f_in_i {
        continue;
      }
      let fi = fi as usize;
      let f_row = &x[fi * t_in * self.in_ch..];
      for to in 0..t_out {
        let t_base = to * self.stride_t;
        let dst = &mut col[to * width..][..width];
        for kw in 0..self.kw {
          let ti = (t_base + kw) as isize - self.pad_t as isize;
          if ti < 0 || ti >= t_in_i {
            continue;
          }
          let ti = ti as usize;
          let src = &f_row[ti * self.in_ch..][..self.in_ch];
          let k_idx = kh * self.kw + kw;
          for (ci, &xv) in src.iter().enumerate() {
            dst[ci * k_area + k_idx] = xv;
          }
        }
      }
    }
  }

  /// Runs 2D convolution into `[f_out, t_out, out_ch]` in parallel over frequency rows.
  pub fn forward_into(
    &self,
    x: &[f32],
    f_in: usize,
    t_in: usize,
    relu: bool,
    out: &mut Vec<f32>,
  ) -> (usize, usize) {
    let (f_out, t_out) = self.out_dims(f_in, t_in);
    let out_len = f_out * t_out * self.out_ch;
    out.resize(out_len, 0.0);
    let width = self.in_ch * self.kh * self.kw;
    let ep = if relu { Epilogue::Relu } else { Epilogue::Bias };
    par_each(
      out[..out_len].chunks_exact_mut(t_out * self.out_ch).enumerate(),
      || vec![0.0f32; t_out * width],
      |col, (fo, out_row)| {
        self.im2col_row(x, f_in, t_in, fo, t_out, col);
        self.linear.forward(col, width, t_out, out_row, self.out_ch, ep);
      },
    );
    (f_out, t_out)
  }
}

/// Single-direction LSTM layer with PyTorch gate order `(i, f, g, o)` and merged `bias_ih +
/// bias_hh`, split into input (`w_ih_c`, `w_ih_e`) and recurrent (`w_hh`) packed matrices.
pub struct LstmDir {
  pub hidden_size: usize,
  pub w_ih_c: PackedLinear, // embed_dim -> 4 * hidden_size (includes bias)
  pub w_ih_e: PackedLinear, // ENERGY_HIDDEN -> 4 * hidden_size (no bias)
  pub w_hh: PackedLinear,   // hidden_size -> 4 * hidden_size (no bias)
}

/// Per-region `PhysicsChunker` parameters.
pub struct RegionChunker {
  pub alpha: f32,
  pub beta: f32,
  pub gamma: f32,
  pub residual_scale: f32,
  pub boundary_pool_gain: f32,
  pub interior_pool_gain: f32,
  pub bias: Vec<f32>,      // [F_r]
  pub gn_w: Vec<f32>,      // [2]
  pub gn_b: Vec<f32>,      // [2]
  pub proj: PackedLinear,  // 2 -> embed_dim
  pub attn0: PackedLinear, // embed_dim -> embed_dim / 2
  pub attn2: PackedLinear, // embed_dim / 2 -> 1
}

/// Complete DBS chunk router weights.
pub struct Router {
  pub embed_dim: usize,
  pub max_chunks: usize,
  pub regions: Vec<RegionSpec>,
  pub conv1: Conv2d,
  pub conv2: Conv2d,
  pub conv3: PackedLinear,
  pub energy_proj: PackedLinear,
  pub lstm_fwd: LstmDir,
  pub lstm_bwd: LstmDir,
  pub band_emb: Vec<f32>, // [n_regions, embed_dim]
  pub sim_q: PackedLinear,
  pub sim_k: PackedLinear,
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

#[derive(Default)]
struct BackboneTileScratch {
  col: Vec<f32>,
  c2: Vec<f32>,
  c3: Vec<f32>,
  gi_fwd: Vec<f32>,
  gi_bwd: Vec<f32>,
  gi_e_fwd: Vec<f32>,
  gi_e_bwd: Vec<f32>,
  h_state: Vec<f32>,
  c_state: Vec<f32>,
  gh: Vec<f32>,
}

impl Router {
  /// Runs the router over the full `[n_frames, n_bins]` spectrogram, returning packed chunk tokens
  /// `[B, T, D]` and per-region partitions.
  pub fn forward(&self, spec: &Spectrogram) -> RouterOutput {
    let t_len = spec.n_frames;
    let d = self.embed_dim;
    let mut all_tokens = Vec::with_capacity(self.regions.len() * self.max_chunks * t_len * d);
    let mut partitions = Vec::with_capacity(self.regions.len());
    let mut total_chunks = 0usize;

    // Reusable per-region buffers sized by the largest region encountered.
    let mut ri_ft = Vec::new();
    let mut mag_ft = Vec::new();
    let mut phase_ft = Vec::new();
    let mut c1_buf = Vec::new();

    for (r_idx, (&region, chunker)) in self.regions.iter().zip(&self.chunkers).enumerate() {
      let f_r = region.width();
      ri_ft.resize(f_r * t_len * 2, 0.0);
      mag_ft.resize(f_r * t_len, 0.0);
      phase_ft.resize(f_r * t_len, 0.0);

      // Parallel extraction of [re, im], magnitude, and phase per frequency bin.
      let n_bins = spec.n_bins;
      let f_start = region.f_start;
      par_each(
        ri_ft[..f_r * t_len * 2]
          .chunks_exact_mut(t_len * 2)
          .zip(mag_ft[..f_r * t_len].chunks_exact_mut(t_len))
          .zip(phase_ft[..f_r * t_len].chunks_exact_mut(t_len))
          .enumerate(),
        || (),
        |_, (f, ((ri_row, mag_row), ph_row))| {
          let bin = f_start + f;
          for t in 0..t_len {
            let idx = t * n_bins + bin;
            let rv = spec.re[idx];
            let iv = spec.im[idx];
            ri_row[t * 2] = rv;
            ri_row[t * 2 + 1] = iv;
            mag_row[t] = rv.hypot(iv);
            ph_row[t] = iv.atan2(rv);
          }
        },
      );

      let energies = if region.use_energy {
        Some(compute_region_energy(&mag_ft[..f_r * t_len], f_r, t_len))
      } else {
        None
      };

      // 1. SharedChunkRouterBackbone -> [f_r, d] (tiled across 6 bins for MR=6 BiLSTM GEMMs).
      let router_feat =
        self.run_backbone(&ri_ft[..f_r * t_len * 2], energies.as_deref(), f_r, t_len, &mut c1_buf);

      // 2. SharedBandSimilarityProjection -> [f_r].
      let sim = self.similarity_projection(&router_feat, r_idx, energies.as_deref(), f_r);

      // 3. PhysicsChunker terms (match upstream PhysicsChunker.physics_features).
      let term_time = physics_term_time(&mag_ft[..f_r * t_len], f_r, t_len);
      let term_phase = physics_term_phase(&phase_ft[..f_r * t_len], f_r, t_len);
      let term_peak = physics_term_peak(&mag_ft[..f_r * t_len], f_r, t_len);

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

      // Per-region encoder_proj: GroupNorm(1, 2, eps=1e-8) on `ri_ft`, then hoist affine
      // `Conv2d(2 -> D, 1x1)` out of both `mean_t` and softmax segment pooling so the
      // 184 MiB `[F_r, T, D]` tensor is never materialized!
      let ri_slice = &mut ri_ft[..f_r * t_len * 2];
      glob_ln_inplace(ri_slice, &chunker.gn_w, &chunker.gn_b, 1e-8);

      let inv_t = if t_len > 0 { 1.0 / t_len as f32 } else { 0.0 };
      let mut mean_ri = vec![0.0f32; f_r * 2];
      for f in 0..f_r {
        let row = &ri_slice[f * t_len * 2..][..t_len * 2];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for pair in row.as_chunks::<2>().0 {
          s0 += pair[0];
          s1 += pair[1];
        }
        mean_ri[f * 2] = s0 * inv_t;
        mean_ri[f * 2 + 1] = s1 * inv_t;
      }
      let mut mean_feat = vec![0.0f32; f_r * d];
      if f_r > 0 {
        chunker.proj.forward(&mean_ri, 2, f_r, &mut mean_feat, d, Epilogue::Bias);
      }

      let b_gain = sigmoid(chunker.boundary_pool_gain);
      let i_gain = sigmoid(chunker.interior_pool_gain);
      let attn_h = chunker.attn0.n;
      let mut h_buf = vec![0.0f32; attn_h];
      let mut out_1 = [0.0f32; 1];
      let mut scores = vec![0.0f32; f_r];
      for f in 0..f_r {
        chunker.attn0.forward(&mean_feat[f * d..][..d], d, 1, &mut h_buf, attn_h, Epilogue::Bias);
        for hv in &mut h_buf {
          *hv = hv.tanh();
        }
        chunker.attn2.forward(&h_buf, attn_h, 1, &mut out_1, 1, Epilogue::Bias);
        let p = probs[f];
        let pw = 1.0 + if is_boundary[f] { b_gain * p } else { i_gain * p };
        scores[f] = out_1[0] + pw.max(1e-6).ln();
      }

      // Segment softmax pool in 2-channel space, then apply `proj` once to `[n_chunks * t_len, 2]`.
      let mut pooled_ri = vec![0.0f32; n_chunks * t_len * 2];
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

        let dst_ri = &mut pooled_ri[s * t_len * 2..][..t_len * 2];
        let mut conf_sum = 0.0f32;
        for (offset, f) in (start..end).enumerate() {
          let w = seg_weights[offset];
          conf_sum += if is_boundary[f] { probs[f] } else { 1.0 - probs[f] };
          let src_ri = &ri_slice[f * t_len * 2..][..t_len * 2];
          for (dv, &sv) in dst_ri.iter_mut().zip(src_ri) {
            *dv += w * sv;
          }
        }
        let conf_mean = conf_sum / (end - start) as f32;
        let boundary_p = probs[start];
        token_probs[s] = 0.5 * (boundary_p + conf_mean);
        token_mask[s] = true;
      }

      let base_off = all_tokens.len();
      all_tokens.resize(base_off + n_chunks * t_len * d, 0.0);
      if n_chunks > 0 && t_len > 0 {
        // Note: any empty segment (`end <= start`) doesn't happen because boundaries are strictly
        // increasing within `0..f_r`.
        chunker.proj.forward(
          &pooled_ri,
          2,
          n_chunks * t_len,
          &mut all_tokens[base_off..],
          d,
          Epilogue::Bias,
        );
      }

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

  /// Runs folded `conv1`, then fuses `conv2 -> conv3 -> w_ih_c -> energy -> batched BiLSTM` in
  /// parallel tiles of `MR = 6` frequency bins so intermediates stay L2-resident and `w_hh` runs
  /// through AVX-512F 6×32 GEMM tiles.
  fn run_backbone(
    &self,
    ri_ft: &[f32],
    energies: Option<&[[f32; 3]]>,
    f_r: usize,
    t_len: usize,
    c1_buf: &mut Vec<f32>,
  ) -> Vec<f32> {
    let d = self.embed_dim;
    if t_len == 0 || f_r == 0 {
      return vec![0.0f32; f_r * d];
    }

    let (f1, t1) = self.conv1.forward_into(ri_ft, f_r, t_len, true, c1_buf);
    let (f2, t2) = self.conv2.out_dims(f1, t1);
    debug_assert_eq!(f2, f_r);

    let c2_ch = self.conv2.out_ch;
    let c2_k = self.conv2.in_ch * self.conv2.kh * self.conv2.kw;
    let h_dim = self.lstm_fwd.hidden_size;
    let gates = 4 * h_dim;
    let zeros_gates = vec![0.0f32; gates];
    let mut out = vec![0.0f32; f_r * d];

    par_each(
      out.chunks_mut(MR * d).enumerate(),
      BackboneTileScratch::default,
      |sc, (tile_idx, out_tile)| {
        let f0 = tile_idx * MR;
        let m = out_tile.len() / d;

        if sc.col.len() < t2 * c2_k {
          sc.col.resize(t2 * c2_k, 0.0);
        }
        if sc.c2.len() < t2 * c2_ch {
          sc.c2.resize(t2 * c2_ch, 0.0);
        }
        if sc.c3.len() < t2 * d {
          sc.c3.resize(t2 * d, 0.0);
        }
        let gi_need = MR * t2 * gates;
        if sc.gi_fwd.len() < gi_need {
          sc.gi_fwd.resize(gi_need, 0.0);
          sc.gi_bwd.resize(gi_need, 0.0);
        }
        if sc.h_state.len() < MR * h_dim {
          sc.h_state.resize(MR * h_dim, 0.0);
          sc.c_state.resize(MR * h_dim, 0.0);
          sc.gh.resize(MR * gates, 0.0);
        }
        if sc.gi_e_fwd.len() < gates {
          sc.gi_e_fwd.resize(gates, 0.0);
          sc.gi_e_bwd.resize(gates, 0.0);
        }

        let mut e_out = [0.0f32; ENERGY_HIDDEN];

        for lf in 0..m {
          let fo = f0 + lf;
          self.conv2.im2col_row(&c1_buf[..f1 * t1 * self.conv2.in_ch], f1, t1, fo, t2, &mut sc.col);
          self.conv2.linear.forward(&sc.col, c2_k, t2, &mut sc.c2, c2_ch, Epilogue::Relu);
          self.conv3.forward(&sc.c2, c2_ch, t2, &mut sc.c3, d, Epilogue::Bias);

          let gi_f_slice = &mut sc.gi_fwd[lf * t2 * gates..][..t2 * gates];
          let gi_b_slice = &mut sc.gi_bwd[lf * t2 * gates..][..t2 * gates];
          self.lstm_fwd.w_ih_c.forward(&sc.c3, d, t2, gi_f_slice, gates, Epilogue::Bias);
          self.lstm_bwd.w_ih_c.forward(&sc.c3, d, t2, gi_b_slice, gates, Epilogue::Bias);

          if let Some(en) = energies {
            self.energy_proj.forward(&en[fo], 3, 1, &mut e_out, ENERGY_HIDDEN, Epilogue::Relu);
            self.lstm_fwd.w_ih_e.forward(
              &e_out,
              ENERGY_HIDDEN,
              1,
              &mut sc.gi_e_fwd[..gates],
              gates,
              Epilogue::Bias,
            );
            self.lstm_bwd.w_ih_e.forward(
              &e_out,
              ENERGY_HIDDEN,
              1,
              &mut sc.gi_e_bwd[..gates],
              gates,
              Epilogue::Bias,
            );
            for t in 0..t2 {
              let gf = &mut gi_f_slice[t * gates..][..gates];
              let gb = &mut gi_b_slice[t * gates..][..gates];
              for k in 0..gates {
                gf[k] += sc.gi_e_fwd[k];
                gb[k] += sc.gi_e_bwd[k];
              }
            }
          }
        }

        // Forward LSTM across all `m` bins simultaneously (exact MR=6 AVX-512 tile).
        run_lstm_batch(
          &self.lstm_fwd,
          &sc.gi_fwd,
          LstmBatch { m, seq_len: t2, reverse: false },
          &zeros_gates,
          LstmState {
            h: &mut sc.h_state[..m * h_dim],
            c: &mut sc.c_state[..m * h_dim],
            gh: &mut sc.gh[..m * gates],
          },
        );
        for lf in 0..m {
          out_tile[lf * d..][..h_dim].copy_from_slice(&sc.h_state[lf * h_dim..][..h_dim]);
        }

        // Backward LSTM across all `m` bins simultaneously.
        run_lstm_batch(
          &self.lstm_bwd,
          &sc.gi_bwd,
          LstmBatch { m, seq_len: t2, reverse: true },
          &zeros_gates,
          LstmState {
            h: &mut sc.h_state[..m * h_dim],
            c: &mut sc.c_state[..m * h_dim],
            gh: &mut sc.gh[..m * gates],
          },
        );
        for lf in 0..m {
          out_tile[lf * d + h_dim..][..h_dim].copy_from_slice(&sc.h_state[lf * h_dim..][..h_dim]);
        }
      },
    );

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
    if f_r > 0 {
      self.sim_q.forward(&feat, d, f_r, &mut q, d, Epilogue::Bias);
      self.sim_k.forward(&feat, d, f_r, &mut k, d, Epilogue::Bias);
    }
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

#[derive(Clone, Copy)]
struct LstmStep {
  m: usize,
  seq_len: usize,
  t: usize,
  h_dim: usize,
  gates: usize,
}

#[derive(Clone, Copy)]
struct LstmBatch {
  m: usize,
  seq_len: usize,
  reverse: bool,
}

struct LstmState<'a> {
  h: &'a mut [f32],
  c: &'a mut [f32],
  gh: &'a mut [f32],
}

#[inline(always)]
fn lstm_gate_step_body(
  gi_all: &[f32],
  gh: &[f32],
  step: LstmStep,
  h_state: &mut [f32],
  c_state: &mut [f32],
) {
  let LstmStep { m, seq_len, t, h_dim, gates } = step;
  for lf in 0..m {
    let gi = &gi_all[(lf * seq_len + t) * gates..][..gates];
    let ghr = &gh[lf * gates..][..gates];
    let h = &mut h_state[lf * h_dim..][..h_dim];
    let c = &mut c_state[lf * h_dim..][..h_dim];
    let (gi0, gi_r) = gi[..4 * h_dim].split_at(h_dim);
    let (gi1, gi_r) = gi_r.split_at(h_dim);
    let (gi2, gi3) = gi_r.split_at(h_dim);
    let (gh0, gh_r) = ghr[..4 * h_dim].split_at(h_dim);
    let (gh1, gh_r) = gh_r.split_at(h_dim);
    let (gh2, gh3) = gh_r.split_at(h_dim);
    for ((((hv, cv), (i0, h0)), ((i1, h1), (i2, h2))), (i3, h3)) in h
      .iter_mut()
      .zip(c.iter_mut())
      .zip(gi0.iter().zip(gh0))
      .zip(gi1.iter().zip(gh1).zip(gi2.iter().zip(gh2)))
      .zip(gi3.iter().zip(gh3))
    {
      let i_g = fast_sigmoid_fma(*i0 + *h0);
      let f_g = fast_sigmoid_fma(*i1 + *h1);
      let g_g = fast_tanh_fma(*i2 + *h2);
      let o_g = fast_sigmoid_fma(*i3 + *h3);
      let nc = i_g.mul_add(g_g, f_g * *cv);
      *cv = nc;
      *hv = o_g * fast_tanh_fma(nc);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn lstm_gate_step_avx2(
  gi_all: &[f32],
  gh: &[f32],
  step: LstmStep,
  h_state: &mut [f32],
  c_state: &mut [f32],
) {
  lstm_gate_step_body(gi_all, gh, step, h_state, c_state);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn lstm_gate_step_avx512(
  gi_all: &[f32],
  gh: &[f32],
  step: LstmStep,
  h_state: &mut [f32],
  c_state: &mut [f32],
) {
  lstm_gate_step_body(gi_all, gh, step, h_state, c_state);
}

fn run_lstm_batch(
  lstm: &LstmDir,
  gi_all: &[f32],
  batch: LstmBatch,
  zeros_gates: &[f32],
  state: LstmState<'_>,
) {
  let LstmBatch { m, seq_len, reverse } = batch;
  let LstmState { h: h_state, c: c_state, gh } = state;
  let h_dim = lstm.hidden_size;
  let gates = 4 * h_dim;
  h_state.fill(0.0);
  c_state.fill(0.0);
  #[cfg(target_arch = "x86_64")]
  let isa = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
    2u8
  } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
    1u8
  } else {
    0u8
  };

  for step_idx in 0..seq_len {
    let t = if reverse { seq_len - 1 - step_idx } else { step_idx };
    let step = LstmStep { m, seq_len, t, h_dim, gates };
    crate::cpu::gemm::product_bias(
      h_state,
      &lstm.w_hh.panels,
      zeros_gates,
      gh,
      crate::cpu::gemm::ProductBiasArgs {
        lda: h_dim,
        m,
        n: gates,
        k: h_dim,
        ldc: gates,
        epilogue: Epilogue::Bias,
      },
    );
    #[cfg(target_arch = "x86_64")]
    match isa {
      // SAFETY: feature detection checked above.
      2 => unsafe {
        lstm_gate_step_avx512(gi_all, gh, step, h_state, c_state);
      },
      // SAFETY: feature detection checked above.
      1 => unsafe {
        lstm_gate_step_avx2(gi_all, gh, step, h_state, c_state);
      },
      _ => lstm_gate_step_body(gi_all, gh, step, h_state, c_state),
    }
    #[cfg(not(target_arch = "x86_64"))]
    lstm_gate_step_body(gi_all, gh, step, h_state, c_state);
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
/// Note upstream adds `1e-6` to `mag`; centering cancels any constant shift cleanly.
pub fn physics_term_time(mag_ft: &[f32], f_r: usize, t_len: usize) -> Vec<f32> {
  let mut out = vec![1.0f32; f_r];
  if t_len == 0 || f_r <= 1 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let mut normed = vec![0.0f32; f_r * t_len];
  par_each(
    normed.chunks_exact_mut(t_len).zip(mag_ft.chunks_exact(t_len)),
    || (),
    |_, (dst, src)| {
      let mean = src.iter().map(|&v| v + 1e-6).sum::<f32>() * inv_t;
      for (dv, &sv) in dst.iter_mut().zip(src) {
        *dv = (sv + 1e-6) - mean;
      }
      l2_normalize_inplace(dst, 1e-12);
    },
  );
  for (f, dst) in out.iter_mut().enumerate().skip(1) {
    *dst = 1.0 - dot_f32(&normed[(f - 1) * t_len..][..t_len], &normed[f * t_len..][..t_len]);
  }
  out
}

/// `term_phase[f]` = unbiased sample std (`correction=1`) of wrapped phase differences
/// `wrap_to_pi(phase[f, t] - phase[f-1, t])`, bin 0 = `1.0`.
pub fn physics_term_phase(phase_ft: &[f32], f_r: usize, t_len: usize) -> Vec<f32> {
  let mut out = vec![1.0f32; f_r];
  if t_len <= 1 || f_r <= 1 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let inv_tm1 = 1.0 / (t_len - 1) as f32;
  par_each(
    out[1..].iter_mut().enumerate(),
    || vec![0.0f32; t_len],
    |diffs, (idx, dst)| {
      let f = idx + 1;
      let prev = &phase_ft[(f - 1) * t_len..][..t_len];
      let cur = &phase_ft[f * t_len..][..t_len];
      let mut sum = 0.0f32;
      for t in 0..t_len {
        let d = cur[t] - prev[t];
        let v = if d >= PI {
          d - TAU
        } else if d < -PI {
          d + TAU
        } else {
          d
        };
        diffs[t] = v;
        sum += v;
      }
      let mean = sum * inv_t;
      let var = diffs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_tm1;
      *dst = var.sqrt();
    },
  );
  out
}

/// `term_peak[f] = relu(2 * m[f] - m[f-1] - m[f+1])` with replicate padding at boundaries.
pub fn physics_term_peak(mag_ft: &[f32], f_r: usize, t_len: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; f_r];
  if t_len == 0 || f_r == 0 {
    return out;
  }
  let inv_t = 1.0 / t_len as f32;
  let m: Vec<f32> = (0..f_r)
    .map(|f| mag_ft[f * t_len..][..t_len].iter().map(|&v| v + 1e-6).sum::<f32>() * inv_t)
    .collect();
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
  fast_sigmoid(x)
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
