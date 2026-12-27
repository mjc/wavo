// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::gpu::GpuEncoder;
use super::load::ModelSpec;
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

/// A loaded `ReDimNet2+` speaker-embedding model (`redimnet2-plus-F32.gguf`), run on the GPU or
/// CPU to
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
  pub(super) gpu: Option<GpuEncoder>,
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
  pub(super) scores: Vec<f32>,
}

#[derive(Default)]
pub(super) struct AstpScratch {
  pub(super) sum_x: Vec<f64>,
  pub(super) var_sum: Vec<f64>,
  pub(super) ctx_mean: Vec<f32>,
  pub(super) ctx_std: Vec<f32>,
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
  activations: Vec<f32>,
  pub(super) patch: Vec<f32>,
  pub(super) tmp: Vec<f32>,
  pub(super) tc: TcScratch,
  pub(super) astp: AstpScratch,
}

fn frames(n: usize) -> usize {
  let raw = (n + HOP_LEN).saturating_sub(WIN_LEN) / HOP_LEN + 1;
  (raw / TIME_STRIDE).max(1) * TIME_STRIDE
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Execution {
  Single,
  AcrossSpeakers,
  Relink,
}

struct StageWorkspace {
  band: usize,
  work: usize,
  hidden: usize,
}

impl Stage {
  fn workspace(&self, t: usize, cf: usize, banded: bool) -> StageWorkspace {
    let rows = t / self.kt;
    let width = self.out_f * self.hc;
    // Split the wide projections for bounded workspace reuse. Two
    // bands bring their peak below the pooling head's on six-second clips.
    // A minimum band size keeps short clips whole and scratch growth monotonic.
    let band = if banded && self.proj.is_some() && width > self.kt * cf {
      rows.div_ceil(2).max(128).min(rows)
    } else {
      rows
    };
    // At most two bands, so each has at most one interior edge. Each block
    // needs two neighboring frames there (two 3x3 depthwise convolutions).
    let input = (band + 2 * self.blocks.len()).min(rows);
    let hidden = if self.proj.is_some() { input * width } else { 0 };
    let work = (rows * cf).max(input * self.kt * cf).max(hidden);
    StageWorkspace { band, work, hidden }
  }
}

impl Linear {
  fn empty() -> Self {
    Self { in_dim: 0, out_dim: 0, w: Vec::new(), b: Vec::new() }
  }
}

impl LayerNorm {
  fn empty() -> Self {
    Self { w: Vec::new(), b: Vec::new() }
  }
}

impl Stem {
  fn empty() -> Self {
    Self { w: Vec::new(), b: Vec::new(), ln: LayerNorm::empty() }
  }
}

impl SpeakerEmbedder {
  /// Builds a GPU-backed embedder holding only the frontend tensors and shape metadata needed by
  /// [`Self::frontend`], without materializing backbone weights on the CPU.
  pub(super) fn from_gpu(
    spec: &ModelSpec,
    mel_dft: Vec<f32>,
    mel_bank: Vec<f32>,
    gpu: GpuEncoder,
  ) -> Self {
    Self {
      preemph: spec.preemph,
      base_c: spec.base_c,
      base_f: spec.base_f,
      cf: spec.cf,
      mel_dft,
      mel_bank,
      stem: Stem::empty(),
      stages: Vec::new(),
      fin_agg: Vec::new(),
      head: Linear::empty(),
      pool_l1: Linear::empty(),
      pool_l2: Linear::empty(),
      emb_bn_scale: Vec::new(),
      emb_bn_shift: Vec::new(),
      emb: Linear::empty(),
      final_f: spec.final_f,
      pool_dim: spec.pool_dim,
      gpu: Some(gpu),
    }
  }

  /// Each stage keeps its output for later skip connections. Its convolution and
  /// residual temporaries occupy the unused tail until the next stage starts.
  pub(super) fn activation_len(&self, t: usize, banded: bool) -> usize {
    let full = t * self.cf;
    let mut retained = full;
    let mut peak = 0;
    for st in &self.stages {
      let rows = t / st.kt;
      retained += rows * self.cf;
      let size = st.workspace(t, self.cf, banded);
      peak = peak.max(retained + size.work + size.hidden);
    }
    let head = t * self.pool_dim;
    peak.max(retained + full.max(head) + head)
  }

  /// Limit concurrent backbone storage. Short clips still use all available cores.
  pub(super) fn embedding_workers(&self, samples: usize) -> usize {
    if self.gpu.is_some() {
      return 1;
    }
    const BUDGET: usize = (512 << 20) / size_of::<f32>();
    (BUDGET / self.activation_len(frames(samples), true)).clamp(1, cpu::threads())
  }

  /// Extracts a 192-dimensional L2-normalized speaker embedding from 16 kHz mono PCM.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if `pcm` is empty.
  pub fn embed(&self, pcm: &[f32]) -> Result<Vec<f32>> {
    let mut sc = EmbedScratch::default();
    self.embed_inner(pcm, &mut sc, Execution::Single)
  }

  /// Single-threaded embedding path that reuses `sc` across calls so speaker-level parallelism in
  /// [`super::relink::embed_jobs`] can keep one worker per speaker without nested thread pools or
  /// repeated allocations.
  pub(super) fn embed_with_scratch(&self, pcm: &[f32], sc: &mut EmbedScratch) -> Result<Vec<f32>> {
    self.embed_inner(pcm, sc, Execution::AcrossSpeakers)
  }

  pub(super) fn embed_clip(&self, pcm: &[f32], sc: &mut EmbedScratch) -> Result<Vec<f32>> {
    self.embed_inner(pcm, sc, Execution::Relink)
  }

  fn embed_inner(
    &self,
    pcm: &[f32],
    sc: &mut EmbedScratch,
    execution: Execution,
  ) -> Result<Vec<f32>> {
    let parallel = execution != Execution::AcrossSpeakers;
    let banded = execution != Execution::Single;
    if pcm.is_empty() {
      bail!("cannot embed empty audio");
    }
    let t = self.frontend(pcm, sc);
    if let Some(gpu) = &self.gpu {
      let emb = gpu.encode(&sc.spec[..t * N_MELS], t)?;
      if emb.len() != super::types::EMB_DIM {
        bail!(
          "redimnet: GPU returned {} embedding dims, expected {}",
          emb.len(),
          super::types::EMB_DIM
        );
      }
      return Ok(emb);
    }
    let tcf = t * self.cf;
    let len = self.activation_len(t, banded);
    if sc.activations.len() < len {
      sc.activations.resize(len, 0.0);
    }
    let (stem, mut free) = sc.activations.split_at_mut(tcf);
    conv2d_same_1_to_c(
      &sc.spec[..t * N_MELS],
      FrameGrid { t, f: self.base_f },
      &self.stem,
      self.base_c,
      stem,
      parallel,
    );
    layernorm_last(stem, self.base_c, &self.stem.ln);
    let mut outs: Vec<&[f32]> = Vec::with_capacity(self.stages.len() + 1);
    outs.push(stem);
    for st in &self.stages {
      let t_out = t / st.kt;
      let (out, tail) = free.split_at_mut(t_out * self.cf);
      free = tail;
      let size = st.workspace(t, self.cf, banded);
      let (work, hidden) = free.split_at_mut(size.work);
      let width = st.out_f * st.hc;
      let halo = 2 * st.blocks.len();
      for start in (0..t_out).step_by(size.band) {
        let end = (start + size.band).min(t_out);
        let first = start.saturating_sub(halo);
        let last = (end + halo).min(t_out);
        let rows = last - first;
        let input = &mut work[..rows * st.kt * self.cf];
        aggregate_stages(&outs, &st.agg, first * st.kt, self.cf, input, parallel);
        let h = if st.proj.is_some() { &mut hidden[..rows * width] } else { &mut out[..] };
        conv2d_down(input, rows, st, h, &mut sc.patch, parallel);
        for (i, blk) in st.blocks.iter().enumerate() {
          // Each block consumes two frames of overlap. Keep real clip edges
          // intact so padding is applied only at the original boundaries.
          let margin = halo - 2 * i;
          let lo = start.saturating_sub(margin) - first;
          let hi = (end + margin).min(t_out) - first;
          run_resblock(
            &mut h[lo * width..hi * width],
            &mut work[..(hi - lo) * width],
            FrameGrid { t: hi - lo, f: st.out_f },
            blk,
            &mut sc.patch,
            &mut sc.tmp,
            parallel,
          );
        }
        if let Some(lin) = &st.proj {
          let core = &hidden[(start - first) * width..(end - first) * width];
          linear_seq_into(core, lin, &mut out[start * self.cf..end * self.cf], parallel);
        }
      }
      // Attention sees the entire clip, including both sides of the split.
      run_tc(out, t_out, &st.tc, &mut sc.tc, &mut work[..t_out * self.cf], parallel);
      outs.push(out);
    }

    let pooled_len = t * self.pool_dim;
    let (work, head) = free.split_at_mut(tcf.max(pooled_len));
    let head = &mut head[..pooled_len];
    aggregate_stages(&outs, &self.fin_agg, 0, self.cf, &mut work[..tcf], parallel);
    linear_seq_into(&work[..tcf], &self.head, head, parallel);
    let pooled = &mut work[..pooled_len];
    to1d_into(head, t, self.final_f, HEAD_OUT, pooled);
    let stats_len = self.pool_dim * 2;
    astp_pool(pooled, head, self.pool_dim, &self.pool_l1, &self.pool_l2, &mut sc.astp, parallel);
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

    let t = frames(n);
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
