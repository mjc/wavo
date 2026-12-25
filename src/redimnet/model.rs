// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::ops::{
  FrameGrid, affine_last, aggregate_stages, astp_pool, conv2d_down, conv2d_same_1_to_c,
  layernorm_last, linear_one, linear_seq_into, run_resblock, run_tc, to1d_into,
};
use super::relink::{relink_from_reservoir, relink_speakers};
use super::reservoir::SpanReservoir;
use super::types::{DEFAULT_CLUSTER_COS, SpeakerProfile, UnitVec};
use crate::error::{Result, bail};
use crate::{AcousticEvent, Transcript, Utterance, cpu};

pub(super) const N_MELS: usize = 72;
pub(super) const WIN_LEN: usize = 400;
pub(super) const HOP_LEN: usize = 160;
pub(super) const N_FREQ: usize = 256;
pub(super) const N_HEAD: usize = 4;
pub(super) const LN_EPS: f32 = 1e-6;
pub(super) const POOL_EPS: f32 = 1e-7;
pub(super) const LOG_EPS: f32 = 1e-8;
pub(super) const HEAD_OUT: usize = 224;
pub(super) const CX_KERNELS: [usize; 4] = [7, 19, 31, 59];
pub(super) const TIME_STRIDE: usize = 4;

/// A loaded `ReDimNet2+` speaker-embedding model (`redimnet2-plus-F32.gguf`), run on the CPU to
/// extract 192-dimensional L2-normalized voiceprints and collapse matching speaker IDs across
/// scenes.
///
/// # Examples
///
/// ```no_run
/// let embedder = wavo::SpeakerEmbedder::load("redimnet2-plus-F32.gguf")?;
/// # let pcm = vec![0.0f32; 16_000 * 4];
/// # let mut transcript = wavo::Transcript::default();
/// let (before, after) = embedder.relink(&pcm, &mut transcript)?;
/// println!("speakers: {before} -> {after}");
/// # Ok::<(), wavo::Error>(())
/// ```
pub struct SpeakerEmbedder {
  pub(super) preemph: f32,
  pub(super) base_c: usize,
  pub(super) base_f: usize,
  pub(super) cf: usize,
  pub(super) mel_dft: Vec<f32>,
  pub(super) mel_bank: Vec<f32>,
  pub(super) stem: Stem,
  pub(super) stages: Vec<Stage>,
  pub(super) fin_agg: Vec<f32>,
  pub(super) head: Linear,
  pub(super) pool_l1: Linear,
  pub(super) pool_l2: Linear,
  pub(super) emb_bn_scale: Vec<f32>,
  pub(super) emb_bn_shift: Vec<f32>,
  pub(super) emb: Linear,
  pub(super) final_f: usize,
  pub(super) pool_dim: usize,
}

pub(super) struct Linear {
  pub(super) in_dim: usize,
  pub(super) out_dim: usize,
  /// Prepacked `cpu::gemm::panels` (`[ceil(out_dim/16)][in_dim][16]`).
  pub(super) w: Vec<f32>,
  pub(super) b: Vec<f32>, // [out_dim]
}

pub(super) struct LayerNorm {
  pub(super) w: Vec<f32>,
  pub(super) b: Vec<f32>,
}

pub(super) struct Stem {
  pub(super) w: Vec<f32>, // [9][base_c][1]
  pub(super) b: Vec<f32>,
  pub(super) ln: LayerNorm,
}

pub(super) struct ResBlock {
  pub(super) hc: usize,
  pub(super) dw1: Vec<f32>, // [9][hc]
  pub(super) pw1: Linear,
  pub(super) bn1_scale: Vec<f32>,
  pub(super) bn1_shift: Vec<f32>,
  pub(super) dw2: Vec<f32>, // [9][hc]
  pub(super) pw2: Linear,   // bn2 folded in at load
}

pub(super) struct ConvNeXt1d {
  pub(super) k: usize,
  pub(super) dw: Vec<f32>,  // [k][tc_h], with scale folded in at load
  pub(super) dwb: Vec<f32>, // [tc_h], with scale and shift folded in at load
  pub(super) pw: Linear,
}

pub(super) struct AttnBlock {
  pub(super) q: Linear,
  pub(super) k: Linear,
  pub(super) v: Linear,
  pub(super) o: Linear,
  pub(super) ln1: LayerNorm,
  pub(super) ff1: Linear,
  pub(super) ff2: Linear,
  pub(super) ln2: LayerNorm,
}

pub(super) struct TimeContext {
  pub(super) red: Linear,
  pub(super) ln: LayerNorm,
  pub(super) cx: [ConvNeXt1d; 4],
  pub(super) att: AttnBlock,
  pub(super) exp: Linear,
}

pub(super) struct Stage {
  pub(super) agg: Vec<f32>, // [si+1][cf]
  pub(super) in_c: usize,
  pub(super) in_f: usize,
  pub(super) out_f: usize,
  pub(super) hc: usize,
  pub(super) kf: usize,
  pub(super) kt: usize,
  pub(super) down_w: Vec<f32>, // prepacked `cpu::gemm::panels` for [hc][kf * kt * in_c]
  pub(super) down_b: Vec<f32>,
  pub(super) blocks: Vec<ResBlock>,
  pub(super) proj: Option<Linear>, // affine folded in at load
  pub(super) tc: TimeContext,
}

#[derive(Default)]
pub(super) struct TcScratch {
  pub(super) h: Vec<f32>,
  pub(super) dw: Vec<f32>,
  pub(super) pw: Vec<f32>,
  pub(super) q: Vec<f32>,
  pub(super) k: Vec<f32>,
  pub(super) v: Vec<f32>,
  pub(super) ctx: Vec<f32>,
  pub(super) exp: Vec<f32>,
  pub(super) scores: Vec<f32>,
}

#[derive(Default)]
pub(super) struct AstpScratch {
  pub(super) sum_x: Vec<f64>,
  pub(super) var_sum: Vec<f64>,
  pub(super) ctx_mean: Vec<f32>,
  pub(super) ctx_std: Vec<f32>,
  pub(super) logits: Vec<f32>,
  pub(super) x_chunk: Vec<f32>,
  pub(super) h_chunk: Vec<f32>,
  pub(super) mx: Vec<f32>,
  pub(super) exp_sum: Vec<f64>,
  pub(super) w_mean: Vec<f64>,
  pub(super) w_sq: Vec<f64>,
  pub(super) stats: Vec<f32>,
}

#[derive(Default)]
pub(super) struct EmbedScratch {
  pub(super) pe: Vec<f32>,
  pub(super) frame: Vec<f32>,
  pub(super) pow: Vec<f32>,
  pub(super) spec: Vec<f32>,
  pub(super) outs: Vec<Vec<f32>>,
  pub(super) agg: Vec<f32>,
  pub(super) h: Vec<f32>,
  pub(super) mid: Vec<f32>,
  pub(super) y1d: Vec<f32>,
  pub(super) head_out: Vec<f32>,
  pub(super) pooled_seq: Vec<f32>,
  pub(super) patch: Vec<f32>,
  pub(super) tmp: Vec<f32>,
  pub(super) tc: TcScratch,
  pub(super) astp: AstpScratch,
}

impl SpeakerEmbedder {
  /// Extracts a 192-dimensional L2-normalized speaker embedding from 16 kHz mono PCM.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if `pcm` is empty.
  pub fn embed(&self, pcm: &[f32]) -> Result<Vec<f32>> {
    let mut sc = EmbedScratch::default();
    self.embed_inner(pcm, &mut sc, true)
  }

  /// Single-threaded embedding path that reuses `sc` across calls so speaker-level parallelism in
  /// [`relink_speakers`] can keep one worker per speaker without nested thread pools or repeated
  /// allocations.
  pub(super) fn embed_with_scratch(&self, pcm: &[f32], sc: &mut EmbedScratch) -> Result<Vec<f32>> {
    self.embed_inner(pcm, sc, false)
  }

  fn embed_inner(&self, pcm: &[f32], sc: &mut EmbedScratch, parallel: bool) -> Result<Vec<f32>> {
    if pcm.is_empty() {
      bail!("cannot embed empty audio");
    }
    let t = self.frontend(pcm, sc);
    let n_outs = self.stages.len() + 1;
    sc.outs.resize_with(n_outs, Vec::new);
    let stem_len = t * self.base_f * self.base_c;
    sc.outs[0].resize(stem_len, 0.0);
    conv2d_same_1_to_c(
      &sc.spec[..t * N_MELS],
      FrameGrid { t, f: self.base_f },
      &self.stem,
      self.base_c,
      &mut sc.outs[0][..stem_len],
      parallel,
    );
    layernorm_last(&mut sc.outs[0][..stem_len], self.base_c, &self.stem.ln);
    // Backbone `to1d` / `to2d` permute to `[F][C]`, matching our `[T][F][C]` layout with no copy.
    let tcf = t * self.cf;
    sc.agg.resize(tcf, 0.0);

    for (si, st) in self.stages.iter().enumerate() {
      aggregate_stages(&sc.outs[..=si], &st.agg, t, self.cf, &mut sc.agg[..tcf], parallel);
      let t_out = t / st.kt;
      let h_len = t_out * st.out_f * st.hc;
      sc.h.resize(h_len, 0.0);
      conv2d_down(&sc.agg[..tcf], t_out, st, &mut sc.h[..h_len], &mut sc.patch, parallel);
      sc.mid.resize(h_len, 0.0);
      for blk in &st.blocks {
        run_resblock(
          &mut sc.h[..h_len],
          &mut sc.mid[..h_len],
          FrameGrid { t: t_out, f: st.out_f },
          blk,
          &mut sc.patch,
          &mut sc.tmp,
          parallel,
        );
      }
      let y1d_len = match &st.proj {
        Some(lin) => {
          let len = t_out * st.out_f * lin.out_dim;
          sc.y1d.resize(len, 0.0);
          linear_seq_into(&sc.h[..h_len], lin, &mut sc.y1d[..len], parallel);
          len
        }
        None => {
          std::mem::swap(&mut sc.y1d, &mut sc.h);
          h_len
        }
      };
      run_tc(&mut sc.y1d[..y1d_len], t_out, &st.tc, &mut sc.tc, parallel);
      // Nearest-neighbor upsample along time back to `t`.
      if st.kt == 1 {
        std::mem::swap(&mut sc.outs[si + 1], &mut sc.y1d);
      } else {
        let dst = &mut sc.outs[si + 1];
        dst.resize(tcf, 0.0);
        for fr in 0..t {
          let src = &sc.y1d[(fr / st.kt) * self.cf..][..self.cf];
          dst[fr * self.cf..(fr + 1) * self.cf].copy_from_slice(src);
        }
      }
    }

    // Final stage aggregation -> 2D head -> reshape `[C][F]` for ASTP pooling -> embedding.
    aggregate_stages(&sc.outs[..n_outs], &self.fin_agg, t, self.cf, &mut sc.agg[..tcf], parallel);
    let head_len = t * self.final_f * HEAD_OUT;
    sc.head_out.resize(head_len, 0.0);
    linear_seq_into(&sc.agg[..tcf], &self.head, &mut sc.head_out[..head_len], parallel);
    let pooled_len = t * self.pool_dim;
    sc.pooled_seq.resize(pooled_len, 0.0);
    to1d_into(
      &sc.head_out[..head_len],
      t,
      self.final_f,
      HEAD_OUT,
      &mut sc.pooled_seq[..pooled_len],
    );
    let stats_len = self.pool_dim * 2;
    astp_pool(
      &sc.pooled_seq[..pooled_len],
      t,
      self.pool_dim,
      &self.pool_l1,
      &self.pool_l2,
      &mut sc.astp,
      parallel,
    );
    affine_last(&mut sc.astp.stats[..stats_len], stats_len, &self.emb_bn_scale, &self.emb_bn_shift);
    let emb = linear_one(&sc.astp.stats[..stats_len], &self.emb);
    Ok(UnitVec::from_raw(emb, "redimnet embedding")?.into_vec())
  }

  /// Relabels matching speaker IDs in `transcript` using representative non-overlapping audio
  /// spans from `pcm` (16 kHz mono) and compacts speaker IDs in order of first appearance.
  /// Returns `(before, after)` distinct speaker counts.
  ///
  /// # Errors
  ///
  /// Returns an error if embedding a representative speech span fails.
  pub fn relink(&self, pcm: &[f32], transcript: &mut Transcript) -> Result<(usize, usize)> {
    self.relink_slice(pcm, &mut transcript.utterances, &mut transcript.events)
  }

  /// Like [`Self::relink`], operating on standalone `utterances` and `events` slices (for example
  /// utterances built from an external [`Diarizer`](crate::Diarizer)).
  ///
  /// # Errors
  ///
  /// Returns an error if embedding a representative speech span fails.
  pub fn relink_slice(
    &self,
    pcm: &[f32],
    utterances: &mut [Utterance],
    events: &mut [AcousticEvent],
  ) -> Result<(usize, usize)> {
    let (counts, _) = relink_speakers(self, pcm, utterances, events, DEFAULT_CLUSTER_COS, false)?;
    Ok(counts)
  }

  /// Like [`Self::relink_slice`], also returning per-speaker [`SpeakerProfile`] summaries
  /// (duration-weighted L2-normalized embeddings, clean speech sampled, merge count, and minimum
  /// pairwise cosine among merged raw IDs). Unlike [`Self::relink_slice`], a single-speaker input
  /// is still embedded when it has at least 1.0 s of clean speech.
  ///
  /// # Errors
  ///
  /// Returns an error if embedding a representative speech span fails.
  pub fn relink_profiles(
    &self,
    pcm: &[f32],
    utterances: &mut [Utterance],
    events: &mut [AcousticEvent],
  ) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
    relink_speakers(self, pcm, utterances, events, DEFAULT_CLUSTER_COS, true)
  }

  /// Like [`Self::relink_profiles`], consuming a streaming [`SpanReservoir`] instead of full PCM.
  /// Not part of wavo's public API.
  #[doc(hidden)]
  pub fn _relink_reservoir(
    &self,
    reservoir: &SpanReservoir,
    utterances: &mut [Utterance],
    events: &mut [AcousticEvent],
    want_profiles: bool,
  ) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
    relink_from_reservoir(self, reservoir, utterances, events, DEFAULT_CLUSTER_COS, want_profiles)
  }

  /// Computes `[t][72]` mean-normalized log-mel spectrogram into `sc.spec` using the GGUF's bundled
  /// `mel.dft` and `mel.bank`, truncated to a multiple of [`TIME_STRIDE`].
  fn frontend(&self, pcm: &[f32], sc: &mut EmbedScratch) -> usize {
    let n = pcm.len();
    // Reflect-pad 1 sample on the left for pre-emphasis: y[0] = x[0] - preemph * x[1].
    sc.pe.clear();
    sc.pe.reserve(n);
    let first_prev = if n > 1 { pcm[1] } else { pcm[0] };
    sc.pe.push(pcm[0] - self.preemph * first_prev);
    for i in 1..n {
      sc.pe.push(pcm[i] - self.preemph * pcm[i - 1]);
    }

    let t_raw = (n + HOP_LEN).saturating_sub(WIN_LEN) / HOP_LEN + 1;
    let t = (t_raw / TIME_STRIDE).max(1) * TIME_STRIDE;
    let pad = HOP_LEN / 2;

    sc.spec.resize(t * N_MELS, 0.0);
    sc.frame.resize(WIN_LEN, 0.0);
    sc.pow.resize(N_FREQ, 0.0);
    let pe = &sc.pe[..n];
    let frame = &mut sc.frame[..WIN_LEN];
    let pow = &mut sc.pow[..N_FREQ];
    let spec = &mut sc.spec[..t * N_MELS];
    for fr in 0..t {
      let start = (fr * HOP_LEN) as isize - pad as isize;
      for (i, dst) in frame.iter_mut().enumerate() {
        let idx = start + i as isize;
        *dst = if idx >= 0 && (idx as usize) < n { pe[idx as usize] } else { 0.0 };
      }
      for k in 0..N_FREQ {
        let re = cpu::dot(&self.mel_dft[k * WIN_LEN..(k + 1) * WIN_LEN], frame);
        let im = cpu::dot(&self.mel_dft[(N_FREQ + k) * WIN_LEN..(N_FREQ + k + 1) * WIN_LEN], frame);
        pow[k] = (re * re + im * im).clamp(LOG_EPS, 1.0 / LOG_EPS);
      }
      let row = &mut spec[fr * N_MELS..(fr + 1) * N_MELS];
      for m in 0..N_MELS {
        let e =
          cpu::dot(&self.mel_bank[m * N_FREQ..(m + 1) * N_FREQ], pow).clamp(LOG_EPS, 1.0 / LOG_EPS);
        row[m] = (e + LOG_EPS).ln();
      }
    }

    // Per-bin temporal mean normalization ('mn').
    let inv_t = 1.0 / t as f32;
    for m in 0..N_MELS {
      let mut sum = 0.0f64;
      for fr in 0..t {
        sum += spec[fr * N_MELS + m] as f64;
      }
      let mean = (sum * inv_t as f64) as f32;
      for fr in 0..t {
        spec[fr * N_MELS + m] -= mean;
      }
    }
    t
  }
}
