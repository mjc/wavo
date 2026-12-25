// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! DBS-TIGER-DnR dechunker (`JusperLee/DBS-TIGER-DnR`):
//! For each coarse region:
//! 1. Probability-guided recursive smoothing along the region's tokens into `[T, n_chunks, D]`.
//! 2. Deduplicate the 3-tap frequency neighborhood triples `(seg[f-1], seg[f], seg[f+1])` so
//!    `freq_refine_block` and `mask_net` evaluate only distinct triples (~94 instead of 673 on
//!    Region 3) without ever materializing `[T, F_r, D]`.
//! 3. Two-pass exact `f64` `GlobLN(D)` via parallel per-frame Chan variance merging, reusing
//!    per-worker L2-resident scratch.
//! 4. Grouped `Conv1d(2*D -> 4*S, 1, groups=S)` via strided `product_bias`, gated complex mask
//!    (`raw * sigmoid(gate)`), and exact mixture consistency (`sum_s m_s = 1 + 0j`).

use std::collections::HashMap;
use std::sync::Mutex;

use super::router::RegionPartition;
use super::separator::{GlobLn, PackedLinear, fast_sigmoid, prelu_inplace};
use super::stft::Spectrogram;
use crate::cpu::{ops, par_each};
use crate::gpu::Epilogue;

/// Number of output stems (`[music, sfx, speech]`).
pub const NUM_SOURCES: usize = 3;

/// Index of the `speech` stem in `[music, sfx, speech]`.
pub const SPEECH_STEM: usize = 2;

/// `freq_refine_block` parameters (depthwise `k=(3, 1)`, no bias + `PReLU` + pointwise `1x1` +
/// `GlobLN`). `dw_weight` is stored transposed as `[3, D]` for contiguous SIMD.
pub struct FreqRefineBlock {
  pub dim: usize,
  pub dw_weight: Vec<f32>, // [3, D]
  pub prelu: f32,
  pub pw: PackedLinear, // D -> D
  pub norm: GlobLn,
}

/// Per-region `FreqDechunker` + mask head.
pub struct RegionDechunker {
  pub refine: FreqRefineBlock,
  pub mask_prelu1: f32,
  pub mask_conv1: PackedLinear, // D -> 2*D
  pub mask_prelu2: f32,
  /// Grouped `Conv1d(2*D -> 4*S, 1, groups=S)`, stored as `S` separate `(2*D/S) -> 4` linears.
  pub mask_conv2: Vec<PackedLinear>,
}

/// All per-region dechunkers.
pub struct Dechunker {
  pub dim: usize,
  pub num_sources: usize,
  pub regions: Vec<RegionDechunker>,
}

#[derive(Default)]
struct FrameScratch {
  dw: Vec<f32>,
  refined: Vec<f32>,
  hidden: Vec<f32>,
  group_out: Vec<f32>,
  masks: Vec<[[f32; 2]; NUM_SOURCES]>,
}

/// Chan's parallel online merge of `(count, mean, m2)` in `f64`.
#[inline]
fn merge_welford(acc: &mut (f64, f64, f64), n_b: f64, mean_b: f64, m2_b: f64) {
  if n_b == 0.0 {
    return;
  }
  if acc.0 == 0.0 {
    *acc = (n_b, mean_b, m2_b);
    return;
  }
  let n_a = acc.0;
  let total = n_a + n_b;
  let delta = mean_b - acc.1;
  acc.1 += delta * (n_b / total);
  acc.2 += m2_b + delta * delta * (n_a * n_b / total);
  acc.0 = total;
}

/// Computes `refine` pre-norm outputs for one frame's unique `(left, center, right)` chunk
/// triples into `out[..n_triples * d]`.
fn compute_refine_frame(
  refine: &FreqRefineBlock,
  smoothed_t: &[f32],
  triples: &[(i32, i32, i32)],
  dw_buf: &mut [f32],
  out: &mut [f32],
) {
  let d = refine.dim;
  let n_tri = triples.len();
  let w0 = &refine.dw_weight[..d];
  let w1 = &refine.dw_weight[d..2 * d];
  let w2 = &refine.dw_weight[2 * d..3 * d];

  for (u, &(s0, s1, s2)) in triples.iter().enumerate() {
    let dst = &mut dw_buf[u * d..][..d];
    let c_src = &smoothed_t[s1 as usize * d..][..d];
    for ch in 0..d {
      dst[ch] = w1[ch] * c_src[ch];
    }
    if s0 >= 0 {
      let l_src = &smoothed_t[s0 as usize * d..][..d];
      for ch in 0..d {
        dst[ch] = ops::fma(w0[ch], l_src[ch], dst[ch]);
      }
    }
    if s2 >= 0 {
      let r_src = &smoothed_t[s2 as usize * d..][..d];
      for ch in 0..d {
        dst[ch] = ops::fma(w2[ch], r_src[ch], dst[ch]);
      }
    }
  }
  prelu_inplace(&mut dw_buf[..n_tri * d], refine.prelu);

  refine.pw.forward(&dw_buf[..n_tri * d], d, n_tri, &mut out[..n_tri * d], d, Epilogue::Bias);
  for (u, &(_, s1, _)) in triples.iter().enumerate() {
    let c_src = &smoothed_t[s1 as usize * d..][..d];
    let dst = &mut out[u * d..][..d];
    for (dv, &xv) in dst.iter_mut().zip(c_src) {
      *dv += xv;
    }
  }
}

struct UniqueTriples {
  triples: Vec<(i32, i32, i32)>,
  triple_of_bin: Vec<usize>,
  counts: Vec<usize>,
}

/// Deduplicates `(seg[f-1], seg[f], seg[f+1])` triples (`-1` sentinel for zero-padded ends).
fn build_unique_triples(seg_of_bin: &[usize]) -> UniqueTriples {
  let f_r = seg_of_bin.len();
  let mut map: HashMap<(i32, i32, i32), usize> = HashMap::with_capacity(f_r.min(128));
  let mut triples = Vec::new();
  let mut counts = Vec::new();
  let mut triple_of_bin = Vec::with_capacity(f_r);
  for f in 0..f_r {
    let s0 = if f == 0 { -1 } else { seg_of_bin[f - 1] as i32 };
    let s1 = seg_of_bin[f] as i32;
    let s2 = if f + 1 == f_r { -1 } else { seg_of_bin[f + 1] as i32 };
    let key = (s0, s1, s2);
    let idx = if let Some(&id) = map.get(&key) {
      counts[id] += 1;
      id
    } else {
      let id = triples.len();
      map.insert(key, id);
      triples.push(key);
      counts.push(1usize);
      id
    };
    triple_of_bin.push(idx);
  }
  UniqueTriples { triples, triple_of_bin, counts }
}

enum DechunkOut<'a> {
  All(&'a mut [Spectrogram; NUM_SOURCES]),
  Speech(&'a mut Spectrogram),
}

fn compute_frame_masks(
  dechunk: &RegionDechunker,
  sm_t: &[f32],
  cached_refined: Option<&[f32]>,
  triples: &[(i32, i32, i32)],
  mean: f32,
  rstd: f32,
  sc: &mut FrameScratch,
) {
  let d = dechunk.refine.dim;
  let n_tri = triples.len();
  let group_in = (2 * d) / NUM_SOURCES;
  let tri_d = n_tri * d;
  let tri_2d = n_tri * 2 * d;
  if sc.dw.len() < tri_d {
    sc.dw.resize(tri_d, 0.0);
    sc.refined.resize(tri_d, 0.0);
    sc.hidden.resize(tri_2d, 0.0);
    sc.group_out.resize(n_tri * 4, 0.0);
    sc.masks.resize(n_tri, [[0.0; 2]; NUM_SOURCES]);
  }
  let refined = &mut sc.refined[..tri_d];
  let p1 = dechunk.mask_prelu1;
  let nw = &dechunk.refine.norm.weight;
  let nb = &dechunk.refine.norm.bias;
  // Fuse GlobLN + mask_prelu1 from the Pass 1 cache when present (bit-exact).
  if let Some(src) = cached_refined {
    for (dst_row, src_row) in refined.chunks_exact_mut(d).zip(src.chunks_exact(d)) {
      for (((dv, &sv), &w), &b) in dst_row.iter_mut().zip(src_row).zip(nw).zip(nb) {
        let x = (sv - mean) * rstd * w + b;
        *dv = if x >= 0.0 { x } else { p1 * x };
      }
    }
  } else {
    compute_refine_frame(&dechunk.refine, sm_t, triples, &mut sc.dw, refined);
    for dst_row in refined.chunks_exact_mut(d) {
      for ((dv, &w), &b) in dst_row.iter_mut().zip(nw).zip(nb) {
        let x = (*dv - mean) * rstd * w + b;
        *dv = if x >= 0.0 { x } else { p1 * x };
      }
    }
  }

  // mask_conv1 + mask_prelu2.
  let hidden = &mut sc.hidden[..tri_2d];
  dechunk.mask_conv1.forward(refined, d, n_tri, hidden, 2 * d, Epilogue::Bias);
  prelu_inplace(hidden, dechunk.mask_prelu2);

  // Grouped Conv1d(2*D -> 12, 1, groups=3) via strided `lda = 2 * d` (zero copy).
  let gout = &mut sc.group_out[..n_tri * 4];
  let masks = &mut sc.masks[..n_tri];
  for s in 0..NUM_SOURCES {
    dechunk.mask_conv2[s].forward(&hidden[s * group_in..], 2 * d, n_tri, gout, 4, Epilogue::Bias);
    for u in 0..n_tri {
      let g = &gout[u * 4..][..4];
      masks[u][s] = [g[0] * fast_sigmoid(g[1]), g[2] * fast_sigmoid(g[3])];
    }
  }

  // Mixture consistency (sum_s m_s = 1 + 0j) per unique triple.
  for m in masks.iter_mut() {
    let sum_re = m[0][0] + m[1][0] + m[2][0];
    let sum_im = m[0][1] + m[1][1] + m[2][1];
    let corr_re = (1.0 - sum_re) * (1.0 / NUM_SOURCES as f32);
    let corr_im = -sum_im * (1.0 / NUM_SOURCES as f32);
    for ms in m.iter_mut() {
      ms[0] += corr_re;
      ms[1] += corr_im;
    }
  }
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
    let mut stems = [
      Spectrogram::zeros(mix_spec.n_frames, mix_spec.n_bins),
      Spectrogram::zeros(mix_spec.n_frames, mix_spec.n_bins),
      Spectrogram::zeros(mix_spec.n_frames, mix_spec.n_bins),
    ];
    self.forward_into(tokens, partitions, mix_spec, DechunkOut::All(&mut stems));
    stems
  }

  /// Reconstructs only the `speech` complex spectrogram (`SPEECH_STEM`), preserving exact
  /// mixture consistency while allocating only one stem spectrogram.
  pub fn forward_speech(
    &self,
    tokens: &[f32],
    partitions: &[RegionPartition],
    mix_spec: &Spectrogram,
  ) -> Spectrogram {
    let mut speech = Spectrogram::zeros(mix_spec.n_frames, mix_spec.n_bins);
    self.forward_into(tokens, partitions, mix_spec, DechunkOut::Speech(&mut speech));
    speech
  }

  fn forward_into(
    &self,
    tokens: &[f32],
    partitions: &[RegionPartition],
    mix_spec: &Spectrogram,
    mut out: DechunkOut<'_>,
  ) {
    assert_eq!(self.num_sources, NUM_SOURCES);
    assert_eq!(self.regions.len(), partitions.len());
    let t_len = mix_spec.n_frames;
    let n_bins = mix_spec.n_bins;
    let d = self.dim;
    if t_len == 0 {
      return;
    }

    let mut chunk_off = 0usize;
    let mut smoothed = Vec::new();
    let mut refined_cache = Vec::new();
    const MAX_CACHE_ELEMS: usize = 16 * 1024 * 1024; // 64 MiB cap

    for (dechunk, part) in self.regions.iter().zip(partitions) {
      let n_chunks = part.n_chunks;
      let f_r = part.f_end - part.f_start;
      let region_toks = &tokens[chunk_off * t_len * d..][..n_chunks * t_len * d];
      chunk_off += n_chunks;
      if n_chunks == 0 || f_r == 0 {
        continue;
      }

      // 1. Recursive smoothing directly into frame-major `[t_len, n_chunks, d]` in parallel.
      let sm_len = t_len * n_chunks * d;
      smoothed.resize(sm_len, 0.0);
      par_each(
        smoothed[..sm_len].chunks_exact_mut(n_chunks * d).enumerate(),
        || (),
        |_, (t, sm_t)| {
          sm_t[..d].copy_from_slice(&region_toks[t * d..][..d]);
          for s in 1..n_chunks {
            if !part.token_mask[s] {
              sm_t[s * d..][..d].fill(0.0);
              continue;
            }
            let p = part.token_probs[s];
            let one_minus_p = 1.0 - p;
            let src = &region_toks[(s * t_len + t) * d..][..d];
            let (prev_all, cur_all) = sm_t.split_at_mut(s * d);
            let prev = &prev_all[(s - 1) * d..][..d];
            let cur = &mut cur_all[..d];
            for ((cv, &rv), &pv) in cur.iter_mut().zip(src).zip(prev) {
              *cv = ops::fma(p, rv, one_minus_p * pv);
            }
          }
        },
      );

      // 2. Deduplicate 3-tap frequency triples.
      let UniqueTriples { triples, triple_of_bin, counts: triple_counts } =
        build_unique_triples(&part.segment_of_bin);
      let n_tri = triples.len();
      let tri_d = n_tri * d;
      let sm_ref = &smoothed[..sm_len];
      let cache_len = t_len.checked_mul(tri_d).filter(|&n| n > 0 && n <= MAX_CACHE_ELEMS);

      // 3. Pass 1: exact weighted `f64` GlobLN moments over `[t_len, f_r, d]` using unique triples.
      // Cache pre-norm `refine` outputs across Pass 1 -> Pass 2 when bounded (bit-exact).
      let stats = Mutex::new((0.0f64, 0.0f64, 0.0f64));
      let frame_moments = |out_buf: &[f32]| {
        let mut n_f = 0.0f64;
        let mut sum_f = 0.0f64;
        for (u, &cnt) in triple_counts.iter().enumerate() {
          let w = cnt as f64;
          let mut s = 0.0f64;
          for &v in &out_buf[u * d..][..d] {
            s += v as f64;
          }
          n_f += w * d as f64;
          sum_f += w * s;
        }
        let mean_f = sum_f / n_f;
        let mut m2_f = 0.0f64;
        for (u, &cnt) in triple_counts.iter().enumerate() {
          let w = cnt as f64;
          let mut s2 = 0.0f64;
          for &v in &out_buf[u * d..][..d] {
            let diff = v as f64 - mean_f;
            s2 += diff * diff;
          }
          m2_f += w * s2;
        }
        let mut guard = stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        merge_welford(&mut guard, n_f, mean_f, m2_f);
      };
      if let Some(clen) = cache_len {
        refined_cache.resize(clen, 0.0);
        par_each(
          sm_ref.chunks_exact(n_chunks * d).zip(refined_cache[..clen].chunks_exact_mut(tri_d)),
          || vec![0.0f32; tri_d],
          |dw_buf, (sm_t, out_buf)| {
            compute_refine_frame(&dechunk.refine, sm_t, &triples, dw_buf, out_buf);
            frame_moments(out_buf);
          },
        );
      } else {
        par_each(
          sm_ref.chunks_exact(n_chunks * d),
          || (vec![0.0f32; tri_d], vec![0.0f32; tri_d]),
          |(dw_buf, out_buf), sm_t| {
            compute_refine_frame(&dechunk.refine, sm_t, &triples, dw_buf, out_buf);
            frame_moments(out_buf);
          },
        );
      }
      let (total_n, mean_d, m2_d) =
        stats.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
      let mean = mean_d as f32;
      let rstd = 1.0 / ((m2_d / total_n) as f32 + 1e-8).sqrt();

      // 4. Pass 2: GlobLN -> mask_net on unique triples, then apply masks to all bins.
      let f_start = part.f_start;
      let cache_slice = cache_len.map(|clen| &refined_cache[..clen]);
      match &mut out {
        DechunkOut::All([s0, s1, s2]) => {
          let iter = sm_ref
            .chunks_exact(n_chunks * d)
            .enumerate()
            .zip(mix_spec.re.chunks_exact(n_bins))
            .zip(mix_spec.im.chunks_exact(n_bins))
            .zip(s0.re.chunks_exact_mut(n_bins).zip(s0.im.chunks_exact_mut(n_bins)))
            .zip(s1.re.chunks_exact_mut(n_bins).zip(s1.im.chunks_exact_mut(n_bins)))
            .zip(s2.re.chunks_exact_mut(n_bins).zip(s2.im.chunks_exact_mut(n_bins)));

          par_each(
            iter,
            FrameScratch::default,
            |sc,
             (
              (((((t, sm_t), mix_re), mix_im), (s0_re, s0_im)), (s1_re, s1_im)),
              (s2_re, s2_im),
            )| {
              let cached = cache_slice.map(|buf| &buf[t * tri_d..][..tri_d]);
              compute_frame_masks(dechunk, sm_t, cached, &triples, mean, rstd, sc);
              let masks = &sc.masks[..n_tri];
              for (lf, &u) in triple_of_bin.iter().enumerate() {
                let bin = f_start + lf;
                let xr = mix_re[bin];
                let xi = mix_im[bin];
                let m = &masks[u];
                s0_re[bin] = m[0][0] * xr - m[0][1] * xi;
                s0_im[bin] = m[0][0] * xi + m[0][1] * xr;
                s1_re[bin] = m[1][0] * xr - m[1][1] * xi;
                s1_im[bin] = m[1][0] * xi + m[1][1] * xr;
                s2_re[bin] = m[2][0] * xr - m[2][1] * xi;
                s2_im[bin] = m[2][0] * xi + m[2][1] * xr;
              }
            },
          );
        }
        DechunkOut::Speech(s2) => {
          let iter = sm_ref
            .chunks_exact(n_chunks * d)
            .enumerate()
            .zip(mix_spec.re.chunks_exact(n_bins))
            .zip(mix_spec.im.chunks_exact(n_bins))
            .zip(s2.re.chunks_exact_mut(n_bins).zip(s2.im.chunks_exact_mut(n_bins)));

          par_each(
            iter,
            FrameScratch::default,
            |sc, ((((t, sm_t), mix_re), mix_im), (s2_re, s2_im))| {
              let cached = cache_slice.map(|buf| &buf[t * tri_d..][..tri_d]);
              compute_frame_masks(dechunk, sm_t, cached, &triples, mean, rstd, sc);
              let masks = &sc.masks[..n_tri];
              for (lf, &u) in triple_of_bin.iter().enumerate() {
                let bin = f_start + lf;
                let xr = mix_re[bin];
                let xi = mix_im[bin];
                let m = &masks[u][SPEECH_STEM];
                s2_re[bin] = m[0] * xr - m[1] * xi;
                s2_im[bin] = m[0] * xi + m[1] * xr;
              }
            },
          );
        }
      }
    }
  }
}
