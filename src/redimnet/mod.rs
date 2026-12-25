// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Pure-Rust ReDimNet2+ speaker-embedding encoder (`redimnet2-plus-F32.gguf`, 192-d L2-normalized
//! voiceprints) and episode-level cosine agglomerative clustering.

mod reservoir;

use std::collections::HashMap;
use std::path::Path;

pub use reservoir::SpanReservoir;

use crate::error::{Result, bail};
use crate::gguf::{Gguf, Type};
use crate::gpu::Epilogue;
use crate::speakers::agglomerate;
use crate::{AcousticEvent, Transcript, Utterance, cpu};

const N_MELS: usize = 72;
const WIN_LEN: usize = 400;
const HOP_LEN: usize = 160;
const N_FREQ: usize = 256;
const N_HEAD: usize = 4;
const LN_EPS: f32 = 1e-6;
const POOL_EPS: f32 = 1e-7;
const LOG_EPS: f32 = 1e-8;
const HEAD_OUT: usize = 224;
pub(crate) const EMB_DIM: usize = 192;
/// Tolerance around `1.0` when validating that caller-supplied embeddings are L2-normalized.
const NORM_TOL: f64 = 1e-2;

/// A finite, non-zero, L2-normalized `f32` embedding vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct UnitVec(Vec<f32>);

impl UnitVec {
  /// L2-normalizes `raw`, rejecting empty, non-finite, or near-zero-norm vectors.
  pub(crate) fn from_raw(mut raw: Vec<f32>, label: &str) -> Result<Self> {
    if raw.is_empty() {
      bail!("{label}: embedding must not be empty");
    }
    let mut norm_sq = 0.0f64;
    for &x in &raw {
      if !x.is_finite() {
        bail!("{label}: embedding contains non-finite value");
      }
      let xf = x as f64;
      norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
      bail!("{label}: embedding must be non-zero");
    }
    for x in &mut raw {
      *x = ((*x as f64) / norm) as f32;
    }
    Ok(Self(raw))
  }

  /// Validates that `raw` is non-empty, finite, and already L2-normalized within `NORM_TOL`.
  pub(crate) fn from_normalized(raw: &[f32], label: &str) -> Result<Self> {
    if raw.is_empty() {
      bail!("{label}: embedding must not be empty");
    }
    let mut norm_sq = 0.0f64;
    for &x in raw {
      if !x.is_finite() {
        bail!("{label}: embedding contains non-finite value");
      }
      let xf = x as f64;
      norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > NORM_TOL {
      bail!("{label}: embedding is not L2-normalized (norm={norm:.4})");
    }
    Ok(Self(raw.to_vec()))
  }

  pub(crate) fn len(&self) -> usize {
    self.0.len()
  }

  pub(crate) fn into_vec(self) -> Vec<f32> {
    self.0
  }

  pub(crate) fn cosine(&self, other: &Self) -> f64 {
    debug_assert_eq!(self.0.len(), other.0.len());
    cosine(&self.0, &other.0)
  }
}

/// Raw caller/model speaker identifier before compact slot mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RawSpeaker(pub(crate) u32);

/// Compact 0-based slot mapping for distinct [`RawSpeaker`] IDs present in an utterance/event
/// slice. Prevents `max_id + 1` allocations when raw speaker IDs are sparse or large (e.g.
/// `u32::MAX`).
pub(crate) struct SpeakerTable {
  ids: Vec<RawSpeaker>,
  index: HashMap<RawSpeaker, usize>,
}

impl SpeakerTable {
  pub(crate) fn from_slices(utterances: &[Utterance], events: &[AcousticEvent]) -> Self {
    let mut ids: Vec<RawSpeaker> = utterances
      .iter()
      .filter_map(|u| u.speaker)
      .chain(events.iter().filter_map(|e| e.speaker))
      .map(RawSpeaker)
      .collect();
    ids.sort_unstable();
    ids.dedup();
    let index = ids.iter().enumerate().map(|(slot, &raw)| (raw, slot)).collect();
    Self { ids, index }
  }

  pub(crate) fn len(&self) -> usize {
    self.ids.len()
  }

  pub(crate) fn is_empty(&self) -> bool {
    self.ids.is_empty()
  }

  pub(crate) fn ids(&self) -> &[RawSpeaker] {
    &self.ids
  }

  pub(crate) fn slot(&self, raw: u32) -> usize {
    self.index[&RawSpeaker(raw)]
  }
}
const CX_KERNELS: [usize; 4] = [7, 19, 31, 59];
const TIME_STRIDE: usize = 4;
/// Minimum clean non-overlapping speech needed to embed one speaker cluster (1.0 s at 16 kHz).
/// Shorter clips (`<1 s`, e.g. single words like "Hey.") produce noisy voiceprints that merge
/// unrelated speakers.
const MIN_EMBED_SAMPLES: usize = 16_000;
/// Maximum concatenated representative audio embedded per speaker cluster (6 s at 16 kHz).
const MAX_EMBED_SAMPLES: usize = 96_000;
/// Maximum longest non-overlapping spans concatenated per speaker cluster.
const MAX_EMBED_SPANS: usize = 3;
/// Default average-linkage cosine threshold for merging ReDimNet2+ speaker embeddings.
const DEFAULT_CLUSTER_COS: f64 = 0.40;

/// Constituent raw-speaker observation merged into a [`SpeakerProfile`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct SpeakerMember {
  /// Total utterance duration attributed to this raw speaker ID, in milliseconds.
  pub speech_ms: u64,
  /// Clean non-overlapping speech sampled for embedding this raw speaker ID, in milliseconds.
  pub clean_ms: u64,
  /// Non-overlapping spans `(start_ms, end_ms)` sampled to compute `embedding` (up to 3).
  pub spans: Vec<(u32, u32)>,
  /// L2-normalized embedding for this raw speaker ID, or `None` when under 1.0 s of clean speech.
  pub embedding: Option<Vec<f32>>,
}

/// Voiceprint summary for one canonical speaker returned by [`SpeakerEmbedder::relink_profiles`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct SpeakerProfile {
  /// Canonical 0-based speaker index matching [`Utterance::speaker`].
  pub id: u32,
  /// Total utterance duration attributed to this speaker, in milliseconds.
  pub speech_ms: u64,
  /// Total clean non-overlapping speech sampled for embedding across merged raw IDs, in ms.
  pub clean_ms: u64,
  /// Number of raw speaker IDs merged into this canonical speaker.
  pub merged_from: usize,
  /// Minimum pairwise cosine similarity among embedded raw IDs merged into this speaker, or
  /// `None` when fewer than two raw IDs had embeddings.
  pub min_pair_cos: Option<f64>,
  /// L2-normalized 192-d embedding (duration-weighted mean of merged raw ID embeddings), or
  /// `None` when no raw ID had at least 1.0 s of clean non-overlapping speech.
  pub embedding: Option<Vec<f32>>,
  /// Constituent raw-speaker observations merged into this profile, ordered deterministically by
  /// first sampled span and descending speech duration.
  pub members: Vec<SpeakerMember>,
}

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
  preemph: f32,
  base_c: usize,
  base_f: usize,
  cf: usize,
  mel_dft: Vec<f32>,
  mel_bank: Vec<f32>,
  stem: Stem,
  stages: Vec<Stage>,
  fin_agg: Vec<f32>,
  head: Linear,
  pool_l1: Linear,
  pool_l2: Linear,
  emb_bn_scale: Vec<f32>,
  emb_bn_shift: Vec<f32>,
  emb: Linear,
  final_f: usize,
  pool_dim: usize,
}

struct Linear {
  in_dim: usize,
  out_dim: usize,
  /// Prepacked `cpu::gemm::panels` (`[ceil(out_dim/16)][in_dim][16]`).
  w: Vec<f32>,
  b: Vec<f32>, // [out_dim]
}

struct LayerNorm {
  w: Vec<f32>,
  b: Vec<f32>,
}

struct Stem {
  w: Vec<f32>, // [9][base_c][1]
  b: Vec<f32>,
  ln: LayerNorm,
}

struct ResBlock {
  hc: usize,
  dw1: Vec<f32>, // [9][hc]
  pw1: Linear,
  bn1_scale: Vec<f32>,
  bn1_shift: Vec<f32>,
  dw2: Vec<f32>, // [9][hc]
  pw2: Linear,   // bn2 folded in at load
}

struct ConvNeXt1d {
  k: usize,
  dw: Vec<f32>,  // [k][tc_h], with scale folded in at load
  dwb: Vec<f32>, // [tc_h], with scale and shift folded in at load
  pw: Linear,
}

struct AttnBlock {
  q: Linear,
  k: Linear,
  v: Linear,
  o: Linear,
  ln1: LayerNorm,
  ff1: Linear,
  ff2: Linear,
  ln2: LayerNorm,
}

struct TimeContext {
  red: Linear,
  ln: LayerNorm,
  cx: [ConvNeXt1d; 4],
  att: AttnBlock,
  exp: Linear,
}

struct Stage {
  agg: Vec<f32>, // [si+1][cf]
  in_c: usize,
  in_f: usize,
  out_f: usize,
  hc: usize,
  kf: usize,
  kt: usize,
  down_w: Vec<f32>, // prepacked `cpu::gemm::panels` for [hc][kf * kt * in_c]
  down_b: Vec<f32>,
  blocks: Vec<ResBlock>,
  proj: Option<Linear>, // affine folded in at load
  tc: TimeContext,
}

fn fold_depthwise_affine(dw: &mut [f32], dwb: &mut [f32], scale: &[f32], shift: &[f32]) {
  let dim = dwb.len();
  for tap in dw.chunks_exact_mut(dim) {
    for (w, &s) in tap.iter_mut().zip(scale) {
      *w *= s;
    }
  }
  for ((b, &s), &sh) in dwb.iter_mut().zip(scale).zip(shift) {
    *b = *b * s + sh;
  }
}

fn span_3(k: usize, f: usize) -> (usize, usize, usize) {
  match k {
    0 => (1, 0, f.saturating_sub(1)),
    1 => (0, 0, f),
    _ => (0, 1, f.saturating_sub(1)),
  }
}

/// Computes `dst[fr][d] = sum_j st_agg[j][d] * outs[j][fr][d]` across frame bands, avoiding a
/// separate zero-fill pass by initializing from `outs[0]`.
fn aggregate_stages(
  outs: &[Vec<f32>],
  weights: &[f32],
  t: usize,
  cf: usize,
  dst: &mut [f32],
  parallel: bool,
) {
  let band = (t / (cpu::threads() * 2)).clamp(4, 64);
  let run = |(bi, dst_band): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let rows = dst_band.len() / cf;
    let w0 = &weights[..cf];
    let s0 = &outs[0][fr0 * cf..][..rows * cf];
    for r in 0..rows {
      let drow = &mut dst_band[r * cf..(r + 1) * cf];
      let srow = &s0[r * cf..(r + 1) * cf];
      for ((d, &s), &w) in drow.iter_mut().zip(srow).zip(w0) {
        *d = s * w;
      }
    }
    for (j, prev) in outs.iter().enumerate().skip(1) {
      let w = &weights[j * cf..(j + 1) * cf];
      let sj = &prev[fr0 * cf..][..rows * cf];
      for r in 0..rows {
        let drow = &mut dst_band[r * cf..(r + 1) * cf];
        let srow = &sj[r * cf..(r + 1) * cf];
        for ((d, &s), &wv) in drow.iter_mut().zip(srow).zip(w) {
          *d += s * wv;
        }
      }
    }
  };
  if parallel {
    cpu::par_each(dst.chunks_mut(band * cf).enumerate(), || (), |_, item| run(item));
  } else {
    dst.chunks_mut(band * cf).enumerate().for_each(run);
  }
}

#[derive(Default)]
struct TcScratch {
  h: Vec<f32>,
  dw: Vec<f32>,
  pw: Vec<f32>,
  q: Vec<f32>,
  k: Vec<f32>,
  v: Vec<f32>,
  ctx: Vec<f32>,
  exp: Vec<f32>,
  scores: Vec<f32>,
}

#[derive(Default)]
struct AstpScratch {
  sum_x: Vec<f64>,
  var_sum: Vec<f64>,
  ctx_mean: Vec<f32>,
  ctx_std: Vec<f32>,
  logits: Vec<f32>,
  x_chunk: Vec<f32>,
  h_chunk: Vec<f32>,
  mx: Vec<f32>,
  exp_sum: Vec<f64>,
  w_mean: Vec<f64>,
  w_sq: Vec<f64>,
  stats: Vec<f32>,
}

#[derive(Default)]
struct EmbedScratch {
  pe: Vec<f32>,
  frame: Vec<f32>,
  pow: Vec<f32>,
  spec: Vec<f32>,
  outs: Vec<Vec<f32>>,
  agg: Vec<f32>,
  h: Vec<f32>,
  mid: Vec<f32>,
  y1d: Vec<f32>,
  head_out: Vec<f32>,
  pooled_seq: Vec<f32>,
  patch: Vec<f32>,
  tmp: Vec<f32>,
  tc: TcScratch,
  astp: AstpScratch,
}

fn fold_raw_affine(w: &mut [f32], b: &mut [f32], in_dim: usize, scale: &[f32], shift: &[f32]) {
  for o in 0..b.len() {
    let s = scale[o];
    for v in &mut w[o * in_dim..(o + 1) * in_dim] {
      *v *= s;
    }
    b[o] = b[o] * s + shift[o];
  }
}

fn pack_down_w(raw: &[f32], in_c: usize, out_c: usize, taps: usize) -> Vec<f32> {
  let k = taps * in_c;
  let mut dense = vec![0.0f32; out_c * k];
  for tap in 0..taps {
    let src_tap = &raw[tap * out_c * in_c..(tap + 1) * out_c * in_c];
    for o in 0..out_c {
      dense[o * k + tap * in_c..][..in_c].copy_from_slice(&src_tap[o * in_c..(o + 1) * in_c]);
    }
  }
  cpu::gemm::panels(&dense, k, out_c, k, k, false)
}

fn read_cx(g: &Gguf, prefix: &str, dim: usize, k: usize) -> Result<ConvNeXt1d> {
  let mut dw = read_f32(g, &format!("{prefix}.dw"), &[dim, k])?;
  let mut dwb = read_f32(g, &format!("{prefix}.dwb"), &[dim])?;
  let scale = read_f32(g, &format!("{prefix}.scale"), &[dim])?;
  let shift = read_f32(g, &format!("{prefix}.shift"), &[dim])?;
  fold_depthwise_affine(&mut dw, &mut dwb, &scale, &shift);
  Ok(ConvNeXt1d { k, dw, dwb, pw: read_linear(g, &format!("{prefix}.pw"), dim, dim)? })
}

fn read_f32(g: &Gguf, name: &str, expect_dims: &[usize]) -> Result<Vec<f32>> {
  let t = g.tensor(name, expect_dims)?;
  if t.ty != Type::F32 {
    bail!("redimnet: {name} is {:?}, expected F32", t.ty);
  }
  t.to_f32()
}

fn read_linear_affine(
  g: &Gguf,
  prefix: &str,
  in_dim: usize,
  out_dim: usize,
  affine: Option<(&[f32], &[f32])>,
) -> Result<Linear> {
  let mut raw = read_f32(g, &format!("{prefix}.w"), &[in_dim, out_dim])?;
  let mut b = read_f32(g, &format!("{prefix}.b"), &[out_dim])?;
  if let Some((scale, shift)) = affine {
    fold_raw_affine(&mut raw, &mut b, in_dim, scale, shift);
  }
  let w = cpu::gemm::panels(&raw, in_dim, out_dim, in_dim, in_dim, false);
  Ok(Linear { in_dim, out_dim, w, b })
}

fn read_linear(g: &Gguf, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
  read_linear_affine(g, prefix, in_dim, out_dim, None)
}

fn read_ln(g: &Gguf, prefix: &str, dim: usize) -> Result<LayerNorm> {
  let w = read_f32(g, &format!("{prefix}.w"), &[dim])?;
  let b = read_f32(g, &format!("{prefix}.b"), &[dim])?;
  Ok(LayerNorm { w, b })
}

fn read_i32_array(g: &Gguf, key: &str, len: usize) -> Result<Vec<usize>> {
  let vals: Vec<i32> = g.array(key)?;
  if vals.len() != len {
    bail!("redimnet: {key} has {} items, expected {len}", vals.len());
  }
  let mut out = Vec::with_capacity(len);
  for v in vals {
    if v <= 0 {
      bail!("redimnet: {key} has non-positive entry {v}");
    }
    out.push(v as usize);
  }
  Ok(out)
}

impl SpeakerEmbedder {
  /// Loads and validates a `ReDimNet2+` F32 GGUF model from `path`.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Io`](crate::Error::Io) if the file cannot be read, or
  /// [`Error::Model`](crate::Error::Model) if it is not a valid `redimnet` F32 GGUF.
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    let arch: &str = g.get("general.architecture")?;
    if arch != "redimnet" {
      bail!("expected redimnet architecture, got {arch:?}");
    }
    let preemph: f32 = g.get("redimnet.preemph")?;
    let base_c = g.get::<i32>("redimnet.C")?;
    let base_f = g.get::<i32>("redimnet.F")?;
    if base_c <= 0 || base_f != N_MELS as i32 {
      bail!("redimnet: unsupported C={base_c}, F={base_f}");
    }
    let base_c = base_c as usize;
    let base_f = base_f as usize;
    let cf = base_c * base_f;
    let kf_list = read_i32_array(&g, "redimnet.kf", 6)?;
    let kt_list = read_i32_array(&g, "redimnet.kt", 6)?;
    let blocks_list = read_i32_array(&g, "redimnet.blocks", 6)?;

    let mel_dft = read_f32(&g, "mel.dft", &[WIN_LEN, N_FREQ * 2])?;
    let mel_bank = read_f32(&g, "mel.bank", &[N_FREQ, N_MELS])?;

    let stem = Stem {
      w: read_f32(&g, "stem.w", &[1, base_c, 9])?,
      b: read_f32(&g, "stem.b", &[base_c])?,
      ln: read_ln(&g, "stem.ln", base_c)?,
    };

    let mut cur_c = base_c;
    let mut cur_f = base_f;
    let mut stages = Vec::with_capacity(6);
    for si in 0..6 {
      let sp = format!("s{si}");
      let kf = kf_list[si];
      let kt = kt_list[si];
      if !cur_f.is_multiple_of(kf) {
        bail!("redimnet: s{si} f={cur_f} not divisible by kf={kf}");
      }
      let out_c = cur_c * kf;
      let out_f = cur_f / kf;
      if out_c * out_f != cf {
        bail!("redimnet: s{si} cf mismatch");
      }
      let down_dims = g.dims(&format!("{sp}.down.w"))?;
      if down_dims.len() != 3 {
        bail!("redimnet: {sp}.down.w must be 3D");
      }
      let hc = down_dims[1];
      if hc == 0 {
        bail!("redimnet: {sp} hc is 0");
      }
      let agg = read_f32(&g, &format!("{sp}.agg"), &[cf, si + 1])?;
      let down_raw = read_f32(&g, &format!("{sp}.down.w"), &[cur_c, hc, kf * kt])?;
      let down_w = pack_down_w(&down_raw, cur_c, hc, kf * kt);
      let down_b = read_f32(&g, &format!("{sp}.down.b"), &[hc])?;

      let mut blocks = Vec::with_capacity(blocks_list[si]);
      for bi in 0..blocks_list[si] {
        let bp = format!("{sp}.b{bi}");
        let bn2_scale = read_f32(&g, &format!("{bp}.bn2.scale"), &[hc])?;
        let bn2_shift = read_f32(&g, &format!("{bp}.bn2.shift"), &[hc])?;
        blocks.push(ResBlock {
          hc,
          dw1: read_f32(&g, &format!("{bp}.dw1"), &[hc, 9])?,
          pw1: read_linear(&g, &format!("{bp}.pw1"), hc, hc)?,
          bn1_scale: read_f32(&g, &format!("{bp}.bn1.scale"), &[hc])?,
          bn1_shift: read_f32(&g, &format!("{bp}.bn1.shift"), &[hc])?,
          dw2: read_f32(&g, &format!("{bp}.dw2"), &[hc, 9])?,
          pw2: read_linear_affine(
            &g,
            &format!("{bp}.pw2"),
            hc,
            hc,
            Some((&bn2_scale, &bn2_shift)),
          )?,
        });
      }

      let proj = if g.dims(&format!("{sp}.proj.w")).is_ok() {
        let sc = read_f32(&g, &format!("{sp}.proj.scale"), &[out_c])?;
        let sh = read_f32(&g, &format!("{sp}.proj.shift"), &[out_c])?;
        Some(read_linear_affine(&g, &format!("{sp}.proj"), hc, out_c, Some((&sc, &sh)))?)
      } else if hc == out_c {
        None
      } else {
        bail!("redimnet: {sp} missing proj for hc={hc} -> out_c={out_c}");
      };

      let tc_red_dims = g.dims(&format!("{sp}.tc.red.w"))?;
      if tc_red_dims.len() != 2 {
        bail!("redimnet: {sp}.tc.red.w must be 2D");
      }
      let tc_h = tc_red_dims[1];
      if tc_h == 0 || !tc_h.is_multiple_of(N_HEAD) {
        bail!("redimnet: {sp} invalid tc_h={tc_h}");
      }
      let tcp = format!("{sp}.tc");
      let cx = [
        read_cx(&g, &format!("{tcp}.cx0"), tc_h, CX_KERNELS[0])?,
        read_cx(&g, &format!("{tcp}.cx1"), tc_h, CX_KERNELS[1])?,
        read_cx(&g, &format!("{tcp}.cx2"), tc_h, CX_KERNELS[2])?,
        read_cx(&g, &format!("{tcp}.cx3"), tc_h, CX_KERNELS[3])?,
      ];
      let ap = format!("{tcp}.att");
      let att = AttnBlock {
        q: read_linear(&g, &format!("{ap}.q"), tc_h, tc_h)?,
        k: read_linear(&g, &format!("{ap}.k"), tc_h, tc_h)?,
        v: read_linear(&g, &format!("{ap}.v"), tc_h, tc_h)?,
        o: read_linear(&g, &format!("{ap}.o"), tc_h, tc_h)?,
        ln1: read_ln(&g, &format!("{ap}.ln1"), tc_h)?,
        ff1: read_linear(&g, &format!("{ap}.ff1"), tc_h, tc_h)?,
        ff2: read_linear(&g, &format!("{ap}.ff2"), tc_h, tc_h)?,
        ln2: read_ln(&g, &format!("{ap}.ln2"), tc_h)?,
      };
      let tc = TimeContext {
        red: read_linear(&g, &format!("{tcp}.red"), cf, tc_h)?,
        ln: read_ln(&g, &format!("{tcp}.ln"), tc_h)?,
        cx,
        att,
        exp: read_linear(&g, &format!("{tcp}.exp"), tc_h, cf)?,
      };

      stages.push(Stage {
        agg,
        in_c: cur_c,
        in_f: cur_f,
        out_f,
        hc,
        kf,
        kt,
        down_w,
        down_b,
        blocks,
        proj,
        tc,
      });
      cur_c = out_c;
      cur_f = out_f;
    }

    let fin_agg = read_f32(&g, "fin.agg", &[cf, 7])?;
    let head = read_linear(&g, "head", cur_c, HEAD_OUT)?;
    let pool_dim = HEAD_OUT * cur_f;
    let pool_l1 = read_linear(&g, "pool.l1", pool_dim * 3, 128)?;
    let pool_l2 = read_linear(&g, "pool.l2", 128, pool_dim)?;
    let emb_bn_scale = read_f32(&g, "emb.bn.scale", &[pool_dim * 2])?;
    let emb_bn_shift = read_f32(&g, "emb.bn.shift", &[pool_dim * 2])?;
    let emb = read_linear(&g, "emb", pool_dim * 2, EMB_DIM)?;

    Ok(Self {
      preemph,
      base_c,
      base_f,
      cf,
      mel_dft,
      mel_bank,
      stem,
      stages,
      fin_agg,
      head,
      pool_l1,
      pool_l2,
      emb_bn_scale,
      emb_bn_shift,
      emb,
      final_f: cur_f,
      pool_dim,
    })
  }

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
  fn embed_with_scratch(&self, pcm: &[f32], sc: &mut EmbedScratch) -> Result<Vec<f32>> {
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
      t,
      self.base_f,
      &self.stem.w,
      &self.stem.b,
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
      conv2d_down(
        &sc.agg[..tcf],
        t,
        st.in_f,
        st.in_c,
        st.out_f,
        t_out,
        st.hc,
        st.kf,
        st.kt,
        &st.down_w,
        &st.down_b,
        &mut sc.h[..h_len],
        &mut sc.patch,
        parallel,
      );
      sc.mid.resize(h_len, 0.0);
      for blk in &st.blocks {
        run_resblock(
          &mut sc.h[..h_len],
          &mut sc.mid[..h_len],
          t_out,
          st.out_f,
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

/// `[T][F][C]` -> `[T][C * F]` (PyTorch `to1d`: channel outer, frequency inner).
fn to1d_into(x: &[f32], t: usize, f: usize, c: usize, out: &mut [f32]) {
  let cf = c * f;
  for fr in 0..t {
    let src = &x[fr * cf..(fr + 1) * cf];
    let dst = &mut out[fr * cf..(fr + 1) * cf];
    for fi in 0..f {
      let srow = &src[fi * c..(fi + 1) * c];
      for ci in 0..c {
        dst[ci * f + fi] = srow[ci];
      }
    }
  }
}

#[cfg(test)]
fn to1d(x: &[f32], t: usize, f: usize, c: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; t * c * f];
  to1d_into(x, t, f, c, &mut out);
  out
}

/// `[T][C * F]` -> `[T][F][C]` (inverse of `to1d`, used in unit tests).
#[cfg(test)]
fn to2d(x: &[f32], t: usize, f: usize, c: usize) -> Vec<f32> {
  let cf = c * f;
  let mut out = vec![0.0f32; t * cf];
  for fr in 0..t {
    let src = &x[fr * cf..(fr + 1) * cf];
    let dst = &mut out[fr * cf..(fr + 1) * cf];
    for ci in 0..c {
      let srow = &src[ci * f..(ci + 1) * f];
      for fi in 0..f {
        dst[fi * c + ci] = srow[fi];
      }
    }
  }
  out
}

fn layernorm_last(x: &mut [f32], dim: usize, ln: &LayerNorm) {
  let inv = 1.0 / dim as f32;
  for row in x.chunks_exact_mut(dim) {
    let mean = row.iter().sum::<f32>() * inv;
    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv;
    let rstd = 1.0 / (var + LN_EPS).sqrt();
    for ((v, &w), &b) in row.iter_mut().zip(&ln.w).zip(&ln.b) {
      *v = (*v - mean) * rstd * w + b;
    }
  }
}

fn affine_last(x: &mut [f32], dim: usize, scale: &[f32], shift: &[f32]) {
  for row in x.chunks_exact_mut(dim) {
    for ((v, &s), &b) in row.iter_mut().zip(scale).zip(shift) {
      *v = *v * s + b;
    }
  }
}

fn linear_one(x: &[f32], lin: &Linear) -> Vec<f32> {
  let mut out = vec![0.0f32; lin.out_dim];
  cpu::gemm::product_bias(
    x,
    lin.in_dim,
    1,
    &lin.w,
    lin.out_dim,
    lin.in_dim,
    &lin.b,
    &mut out,
    lin.out_dim,
    Epilogue::Bias,
  );
  out
}

fn linear_chunk(n: usize) -> usize {
  let mr = cpu::gemm::MR;
  (n / (cpu::threads() * 2)).next_multiple_of(mr).clamp(mr * 2, mr * 16)
}

fn linear_seq_into(x: &[f32], lin: &Linear, out: &mut [f32], parallel: bool) {
  let n = x.len() / lin.in_dim;
  let chunk = linear_chunk(n);
  let run = |(xc, oc): (&[f32], &mut [f32])| {
    let rows = xc.len() / lin.in_dim;
    cpu::gemm::product_bias(
      xc,
      lin.in_dim,
      rows,
      &lin.w,
      lin.out_dim,
      lin.in_dim,
      &lin.b,
      oc,
      lin.out_dim,
      Epilogue::Bias,
    );
  };
  let items = x.chunks(chunk * lin.in_dim).zip(out.chunks_mut(chunk * lin.out_dim));
  if parallel {
    cpu::par_each(items, || (), |_, item| run(item));
  } else {
    items.for_each(run);
  }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_same_1_to_c(
  spec: &[f32],
  t: usize,
  f: usize,
  w: &[f32],
  b: &[f32],
  out_c: usize,
  out: &mut [f32],
  parallel: bool,
) {
  let fc = f * out_c;
  let band = (t / (cpu::threads() * 2)).clamp(4, 32);
  let run = |(bi, dst_band): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let rows = dst_band.len() / fc;
    for r in 0..rows {
      let fr = fr0 + r;
      let dst_row = &mut dst_band[r * fc..(r + 1) * fc];
      for dst in dst_row.chunks_exact_mut(out_c) {
        dst.copy_from_slice(b);
      }
      for kt in 0..3usize {
        let st = fr as isize + kt as isize - 1;
        if st < 0 || st >= t as isize {
          continue;
        }
        let spec_row = &spec[st as usize * f..][..f];
        for kf in 0..3usize {
          let (f_start, s_start, len) = span_3(kf, f);
          let wk = &w[(kf * 3 + kt) * out_c..][..out_c];
          for i in 0..len {
            let v = spec_row[s_start + i];
            let dst = &mut dst_row[(f_start + i) * out_c..][..out_c];
            for (d, &wv) in dst.iter_mut().zip(wk) {
              *d += v * wv;
            }
          }
        }
      }
    }
  };
  if parallel {
    cpu::par_each(out.chunks_mut(band * fc).enumerate(), || (), |_, item| run(item));
  } else {
    out.chunks_mut(band * fc).enumerate().for_each(run);
  }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_down(
  x: &[f32],
  _t_in: usize,
  f_in: usize,
  in_c: usize,
  f_out: usize,
  t_out: usize,
  out_c: usize,
  kf: usize,
  kt: usize,
  w_packed: &[f32],
  b: &[f32],
  out: &mut [f32],
  patch: &mut Vec<f32>,
  parallel: bool,
) {
  let n_out = t_out * f_out;
  let k_total = kf * kt * in_c;
  let chunk = linear_chunk(n_out);
  let run = |patch: &mut Vec<f32>, (ci, dst): (usize, &mut [f32])| {
    let idx0 = ci * chunk;
    let count = dst.len() / out_c;
    patch.resize(count * k_total, 0.0);
    for i in 0..count {
      let idx = idx0 + i;
      let ot = idx / f_out;
      let of = idx % f_out;
      let prow = &mut patch[i * k_total..(i + 1) * k_total];
      for df in 0..kf {
        let sf = of * kf + df;
        for dt in 0..kt {
          let st = ot * kt + dt;
          let src = &x[(st * f_in + sf) * in_c..][..in_c];
          let tap = df * kt + dt;
          prow[tap * in_c..(tap + 1) * in_c].copy_from_slice(src);
        }
      }
    }
    cpu::gemm::product_bias(
      patch,
      k_total,
      count,
      w_packed,
      out_c,
      k_total,
      b,
      dst,
      out_c,
      Epilogue::Bias,
    );
  };
  if parallel {
    cpu::par_each(out.chunks_mut(chunk * out_c).enumerate(), Vec::<f32>::new, run);
  } else {
    for item in out.chunks_mut(chunk * out_c).enumerate() {
      run(patch, item);
    }
  }
}

/// Computes 3x3 depthwise convolution for frames starting at `fr0` into `out` (`[rows][f][c]`).
fn dwconv3x3_rows(x: &[f32], t: usize, f: usize, c: usize, w: &[f32], fr0: usize, out: &mut [f32]) {
  let fc = f * c;
  let rows = out.len() / fc;
  for r in 0..rows {
    let fr = fr0 + r;
    let dst_row = &mut out[r * fc..(r + 1) * fc];
    dst_row.fill(0.0);
    for dt in 0..3usize {
      let st = fr as isize + dt as isize - 1;
      if st < 0 || st >= t as isize {
        continue;
      }
      let src_t = &x[st as usize * fc..][..fc];
      for df in 0..3usize {
        let wk = &w[(df * 3 + dt) * c..][..c];
        let (f_start, s_start, len) = span_3(df, f);
        for i in 0..len {
          let dst = &mut dst_row[(f_start + i) * c..][..c];
          let src = &src_t[(s_start + i) * c..][..c];
          for ((d, &sv), &wv) in dst.iter_mut().zip(src).zip(wk) {
            *d += sv * wv;
          }
        }
      }
    }
  }
}

/// Fuses each depthwise 3x3 conv with its following pointwise 1x1 conv over frame bands so
/// intermediate activations stay L1/L2-resident and each ResBlock uses two parallel barriers when
/// `parallel` is true, or runs inline reusing `patch` and `tmp` when false.
#[allow(clippy::too_many_arguments)]
fn run_resblock(
  h: &mut [f32],
  mid: &mut [f32],
  t: usize,
  f: usize,
  blk: &ResBlock,
  patch: &mut Vec<f32>,
  tmp: &mut Vec<f32>,
  parallel: bool,
) {
  let c = blk.hc;
  let fc = f * c;
  let band = (t / (cpu::threads() * 2)).clamp(2, 8);
  let run1 = |patch: &mut Vec<f32>, (bi, oc): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let t_rows = oc.len() / fc;
    let n_rows = t_rows * f;
    patch.resize(oc.len(), 0.0);
    dwconv3x3_rows(h, t, f, c, &blk.dw1, fr0, patch);
    cpu::gemm::product_bias(patch, c, n_rows, &blk.pw1.w, c, c, &blk.pw1.b, oc, c, Epilogue::Relu);
    for row in oc.chunks_exact_mut(c) {
      for ((v, &sc), &sh) in row.iter_mut().zip(&blk.bn1_scale).zip(&blk.bn1_shift) {
        *v = *v * sc + sh;
      }
    }
  };
  if parallel {
    cpu::par_each(mid.chunks_mut(band * fc).enumerate(), Vec::<f32>::new, run1);
  } else {
    for item in mid.chunks_mut(band * fc).enumerate() {
      run1(patch, item);
    }
  }
  let run2 = |patch: &mut Vec<f32>, tmp: &mut Vec<f32>, (bi, hc): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let t_rows = hc.len() / fc;
    let n_rows = t_rows * f;
    patch.resize(hc.len(), 0.0);
    tmp.resize(hc.len(), 0.0);
    dwconv3x3_rows(mid, t, f, c, &blk.dw2, fr0, patch);
    cpu::gemm::product_bias(patch, c, n_rows, &blk.pw2.w, c, c, &blk.pw2.b, tmp, c, Epilogue::Bias);
    for (dst, &v) in hc.iter_mut().zip(tmp.iter()) {
      *dst = (*dst + v).max(0.0);
    }
  };
  if parallel {
    cpu::par_each(
      h.chunks_mut(band * fc).enumerate(),
      || (Vec::<f32>::new(), Vec::<f32>::new()),
      |(p, tbuf), item| run2(p, tbuf, item),
    );
  } else {
    for item in h.chunks_mut(band * fc).enumerate() {
      run2(patch, tmp, item);
    }
  }
}

fn gelu_exact(x: f32) -> f32 {
  // Exact erf approximation (max abs error < 1.5e-7) to avoid libm erf dependency portability
  // issues.
  let z = x * std::f32::consts::FRAC_1_SQRT_2;
  let s = z.signum();
  let az = z.abs();
  let t = 1.0 / (1.0 + 0.3275911 * az);
  let poly =
    ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t;
  let erf = s * (1.0 - poly * (-az * az).exp());
  0.5 * x * (1.0 + erf)
}

fn gelu_new(x: f32) -> f32 {
  let c = (2.0f32 / std::f32::consts::PI).sqrt();
  0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

fn run_tc(x: &mut [f32], t: usize, tc: &TimeContext, sc: &mut TcScratch, parallel: bool) {
  let dim = tc.red.out_dim;
  let td = t * dim;
  sc.h.resize(td, 0.0);
  sc.dw.resize(td, 0.0);
  sc.pw.resize(td, 0.0);
  sc.q.resize(td, 0.0);
  sc.k.resize(td, 0.0);
  sc.v.resize(td, 0.0);
  sc.ctx.resize(td, 0.0);
  sc.exp.resize(x.len(), 0.0);
  let (h, dw, pw, q, k, v, ctx, exp, scores_sc) = (
    &mut sc.h[..td],
    &mut sc.dw[..td],
    &mut sc.pw[..td],
    &mut sc.q[..td],
    &mut sc.k[..td],
    &mut sc.v[..td],
    &mut sc.ctx[..td],
    &mut sc.exp[..x.len()],
    &mut sc.scores,
  );

  linear_seq_into(x, &tc.red, h, parallel);
  layernorm_last(h, dim, &tc.ln);

  let tc_band = (t / (cpu::threads() * 2)).clamp(4, 64);
  for cx in &tc.cx {
    let half = cx.k / 2;
    let h_ref: &[f32] = h;
    let run_cx = |(bi, dw_band): (usize, &mut [f32])| {
      let fr0 = bi * tc_band;
      let rows = dw_band.len() / dim;
      for r in 0..rows {
        let fr = fr0 + r;
        let dst = &mut dw_band[r * dim..(r + 1) * dim];
        dst.copy_from_slice(&cx.dwb);
        for ki in 0..cx.k {
          let st = fr as isize + ki as isize - half as isize;
          if st < 0 || st >= t as isize {
            continue;
          }
          let src = &h_ref[st as usize * dim..][..dim];
          let wk = &cx.dw[ki * dim..][..dim];
          for ((d, &sv), &wv) in dst.iter_mut().zip(src).zip(wk) {
            *d += sv * wv;
          }
        }
        for d in dst {
          *d = gelu_exact(*d);
        }
      }
    };
    if parallel {
      cpu::par_each(dw.chunks_mut(tc_band * dim).enumerate(), || (), |_, item| run_cx(item));
    } else {
      dw.chunks_mut(tc_band * dim).enumerate().for_each(run_cx);
    }
    linear_seq_into(dw, &cx.pw, pw, parallel);
    for (hv, &pv) in h.iter_mut().zip(pw.iter()) {
      *hv += pv;
    }
  }

  // Post-LN TransformerEncoderLayer (4 heads, non-causal), parallelized across query frames.
  let att = &tc.att;
  linear_seq_into(h, &att.q, q, parallel);
  linear_seq_into(h, &att.k, k, parallel);
  linear_seq_into(h, &att.v, v, parallel);
  let hd = dim / N_HEAD;
  let scale = (hd as f32).powf(-0.5);
  let (q_ref, k_ref, v_ref): (&[f32], &[f32], &[f32]) = (q, k, v);
  let run_att = |scores: &mut Vec<f32>, (bi, ctx_band): (usize, &mut [f32])| {
    scores.resize(t, 0.0);
    let qt0 = bi * tc_band;
    let rows = ctx_band.len() / dim;
    for r in 0..rows {
      let qt = qt0 + r;
      let ctx_row = &mut ctx_band[r * dim..(r + 1) * dim];
      for hi in 0..N_HEAD {
        let off = hi * hd;
        let qh = &q_ref[qt * dim + off..][..hd];
        let mut mx = f32::NEG_INFINITY;
        for (kt, sslot) in scores.iter_mut().enumerate() {
          let kh = &k_ref[kt * dim + off..][..hd];
          let s = cpu::dot(qh, kh) * scale;
          *sslot = s;
          if s > mx {
            mx = s;
          }
        }
        let mut sum = 0.0f32;
        for sslot in scores.iter_mut() {
          *sslot = (*sslot - mx).exp();
          sum += *sslot;
        }
        let inv = 1.0 / sum;
        let dst = &mut ctx_row[off..][..hd];
        dst.fill(0.0);
        for (kt, &sval) in scores.iter().enumerate() {
          let p = sval * inv;
          let vh = &v_ref[kt * dim + off..][..hd];
          for (d, &vv) in dst.iter_mut().zip(vh) {
            *d += p * vv;
          }
        }
      }
    }
  };
  if parallel {
    cpu::par_each(ctx.chunks_mut(tc_band * dim).enumerate(), Vec::<f32>::new, run_att);
  } else {
    for item in ctx.chunks_mut(tc_band * dim).enumerate() {
      run_att(scores_sc, item);
    }
  }
  linear_seq_into(ctx, &att.o, pw, parallel);
  for (hv, &av) in h.iter_mut().zip(pw.iter()) {
    *hv += av;
  }
  layernorm_last(h, dim, &att.ln1);

  linear_seq_into(h, &att.ff1, dw, parallel);
  let run_gelu = |chunk: &mut [f32]| {
    for fv in chunk {
      *fv = gelu_new(*fv);
    }
  };
  if parallel {
    cpu::par_each(dw.chunks_mut(tc_band * dim), || (), |_, chunk| run_gelu(chunk));
  } else {
    dw.chunks_mut(tc_band * dim).for_each(run_gelu);
  }
  linear_seq_into(dw, &att.ff2, pw, parallel);
  for (hv, &fv) in h.iter_mut().zip(pw.iter()) {
    *hv += fv;
  }
  layernorm_last(h, dim, &att.ln2);

  linear_seq_into(h, &tc.exp, exp, parallel);
  for (xv, &ev) in x.iter_mut().zip(exp.iter()) {
    *xv += ev;
  }
}

fn astp_pool(
  x: &[f32],
  t: usize,
  dim: usize,
  l1: &Linear,
  l2: &Linear,
  sc: &mut AstpScratch,
  parallel: bool,
) {
  // Row-major mean/std passes avoid strided column reads over `[t][dim]`.
  sc.sum_x.resize(dim, 0.0);
  sc.sum_x.fill(0.0);
  for row in x.chunks_exact(dim) {
    for (s, &v) in sc.sum_x.iter_mut().zip(row) {
      *s += v as f64;
    }
  }
  let inv_t = 1.0 / t as f64;
  for s in &mut sc.sum_x {
    *s *= inv_t;
  }
  sc.ctx_mean.resize(dim, 0.0);
  for (dst, &m) in sc.ctx_mean.iter_mut().zip(&sc.sum_x) {
    *dst = m as f32;
  }
  sc.ctx_std.resize(dim, 0.0);
  if t > 1 {
    sc.var_sum.resize(dim, 0.0);
    sc.var_sum.fill(0.0);
    for row in x.chunks_exact(dim) {
      for ((vs, &v), &m) in sc.var_sum.iter_mut().zip(row).zip(&sc.sum_x) {
        let diff = v as f64 - m;
        *vs += diff * diff;
      }
    }
    let inv_tm1 = 1.0 / (t - 1) as f64;
    for (dst, &vs) in sc.ctx_std.iter_mut().zip(&sc.var_sum) {
      *dst = ((vs * inv_tm1) as f32 + POOL_EPS).sqrt();
    }
  } else {
    sc.ctx_std.fill(POOL_EPS.sqrt());
  }

  let chunk = linear_chunk(t);
  let in_dim = dim * 3;
  sc.logits.resize(t * dim, 0.0);
  let (ctx_mean, ctx_std, logits, x_chunk_sc, h_chunk_sc) = (
    &sc.ctx_mean[..dim],
    &sc.ctx_std[..dim],
    &mut sc.logits[..t * dim],
    &mut sc.x_chunk,
    &mut sc.h_chunk,
  );
  let run_logits =
    |x_chunk: &mut Vec<f32>, h_chunk: &mut Vec<f32>, (src, dst): (&[f32], &mut [f32])| {
      let n = src.len() / dim;
      x_chunk.resize(n * in_dim, 0.0);
      for (fr, row) in x_chunk.chunks_exact_mut(in_dim).enumerate() {
        row[..dim].copy_from_slice(&src[fr * dim..(fr + 1) * dim]);
        row[dim..2 * dim].copy_from_slice(ctx_mean);
        row[2 * dim..].copy_from_slice(ctx_std);
      }
      h_chunk.resize(n * l1.out_dim, 0.0);
      cpu::gemm::product_bias(
        x_chunk,
        l1.in_dim,
        n,
        &l1.w,
        l1.out_dim,
        l1.in_dim,
        &l1.b,
        h_chunk,
        l1.out_dim,
        Epilogue::Bias,
      );
      for hv in h_chunk.iter_mut() {
        *hv = hv.tanh();
      }
      cpu::gemm::product_bias(
        h_chunk,
        l2.in_dim,
        n,
        &l2.w,
        l2.out_dim,
        l2.in_dim,
        &l2.b,
        dst,
        l2.out_dim,
        Epilogue::Bias,
      );
    };
  let items = x.chunks(chunk * dim).zip(logits.chunks_mut(chunk * dim));
  if parallel {
    cpu::par_each(
      items,
      || (Vec::<f32>::new(), Vec::<f32>::new()),
      |(xc, hc), item| run_logits(xc, hc, item),
    );
  } else {
    for item in items {
      run_logits(x_chunk_sc, h_chunk_sc, item);
    }
  }

  // Row-major softmax + weighted stats: compute `exp()` once per entry instead of twice.
  sc.mx.resize(dim, f32::NEG_INFINITY);
  sc.mx.fill(f32::NEG_INFINITY);
  for row in logits.chunks_exact(dim) {
    for (m, &v) in sc.mx.iter_mut().zip(row) {
      if v > *m {
        *m = v;
      }
    }
  }
  sc.exp_sum.resize(dim, 0.0);
  sc.exp_sum.fill(0.0);
  for row in logits.chunks_exact_mut(dim) {
    for ((e, &m), s) in row.iter_mut().zip(&sc.mx).zip(sc.exp_sum.iter_mut()) {
      let ev = (*e - m).exp();
      *e = ev;
      *s += ev as f64;
    }
  }
  sc.w_mean.resize(dim, 0.0);
  sc.w_mean.fill(0.0);
  sc.w_sq.resize(dim, 0.0);
  sc.w_sq.fill(0.0);
  for (lrow, xrow) in logits.chunks_exact(dim).zip(x.chunks_exact(dim)) {
    for (((&e, &v), m), sq) in
      lrow.iter().zip(xrow).zip(sc.w_mean.iter_mut()).zip(sc.w_sq.iter_mut())
    {
      let w = e as f64;
      let vf = v as f64;
      *m += w * vf;
      *sq += w * vf * vf;
    }
  }
  sc.stats.resize(dim * 2, 0.0);
  for d in 0..dim {
    let inv = 1.0 / sc.exp_sum[d];
    let mean = sc.w_mean[d] * inv;
    let var = (sc.w_sq[d] * inv - mean * mean).max(POOL_EPS as f64);
    sc.stats[d] = mean as f32;
    sc.stats[dim + d] = var.sqrt() as f32;
  }
}

/// Cosine similarity between two L2-normalized embeddings.
pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f64 {
  let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
  for (&x, &y) in a.iter().zip(b) {
    let (x, y) = (x as f64, y as f64);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if na <= 1e-12 || nb <= 1e-12 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Episode-level average-linkage agglomerative clustering over per-speaker embeddings.
/// Returns a map `old_id -> canonical_id` (0-based), merging two clusters only when their mean
/// pairwise cosine similarity is at least `min_cos`.
///
/// Precomputes pairwise cosines once and updates inter-cluster sums incrementally (Lance-Williams
/// exact average linkage: `sum(A ∪ B, C) = sum(A, C) + sum(B, C)`).
pub(crate) fn cluster_embeddings(embeddings: &[Option<Vec<f32>>], min_cos: f64) -> Vec<u32> {
  let n = embeddings.len();
  if n <= 1 {
    return (0..n as u32).collect();
  }
  let active: Vec<bool> = embeddings.iter().map(Option::is_some).collect();
  let mut pair_sum: Vec<Option<f64>> = vec![None; n * n];
  for i in 0..n {
    let Some(ei) = embeddings[i].as_deref() else { continue };
    for j in (i + 1)..n {
      let Some(ej) = embeddings[j].as_deref() else { continue };
      let c = cosine(ei, ej);
      pair_sum[i * n + j] = Some(c);
      pair_sum[j * n + i] = Some(c);
    }
  }
  agglomerate(
    n,
    active,
    pair_sum,
    |sizes, i, j, sum| {
      let avg = sum / (sizes[i] * sizes[j]) as f64;
      (avg >= min_cos).then_some(avg)
    },
    |ac, bc| match (ac, bc) {
      (Some(x), Some(y)) => Some(x + y),
      _ => None,
    },
  )
}

/// Combines raw speaker embeddings into canonical [`SpeakerProfile`] entries matching the
/// compacted speaker IDs in `utterances`, preserving each raw ID's [`SpeakerMember`] observation.
#[allow(clippy::too_many_arguments)]
fn build_speaker_profiles(
  utterances: &[Utterance],
  table: &SpeakerTable,
  raw_speech_ms: &[u64],
  mut raw_embs: Vec<Option<Vec<f32>>>,
  raw_clean_ms: &[u64],
  mut raw_spans: Vec<Vec<(u32, u32)>>,
  remap: &[u32],
  dense: &HashMap<u32, u32>,
) -> Vec<SpeakerProfile> {
  let mut speech_by_id: HashMap<u32, u64> = HashMap::new();
  for u in utterances {
    if let Some(id) = u.speaker {
      *speech_by_id.entry(id).or_default() += u.end_ms.saturating_sub(u.start_ms) as u64;
    }
  }
  let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
  for slot in 0..table.len() {
    let target = remap.get(slot).copied().unwrap_or(slot as u32);
    if let Some(&canon) = dense.get(&target) {
      groups.entry(canon).or_default().push(slot);
    }
  }
  let mut profiles: Vec<SpeakerProfile> = groups
    .into_iter()
    .map(|(id, raws)| {
      let speech_ms = speech_by_id.get(&id).copied().unwrap_or(0);
      let merged_from = raws.len();
      let embedded: Vec<(&[f32], u64)> = raws
        .iter()
        .filter_map(|&r| raw_embs.get(r)?.as_deref().map(|e| (e, raw_clean_ms[r])))
        .collect();
      let clean_ms: u64 = embedded.iter().map(|&(_, ms)| ms).sum();
      let min_pair_cos = if embedded.len() >= 2 {
        let mut min_c = f64::INFINITY;
        for i in 0..embedded.len() {
          for j in (i + 1)..embedded.len() {
            min_c = min_c.min(cosine(embedded[i].0, embedded[j].0));
          }
        }
        Some(min_c)
      } else {
        None
      };
      let embedding = if let Some(&(first, _)) = embedded.first() {
        let mut sum = vec![0.0f64; first.len()];
        for &(vec, ms) in &embedded {
          let w = (ms.max(1)) as f64;
          for (s, &v) in sum.iter_mut().zip(vec) {
            *s += (v as f64) * w;
          }
        }
        let avg: Vec<f32> = sum.into_iter().map(|v| v as f32).collect();
        UnitVec::from_raw(avg, &format!("speaker S{} merged embedding", id + 1))
          .ok()
          .map(UnitVec::into_vec)
      } else {
        None
      };
      drop(embedded);
      let mut members: Vec<SpeakerMember> = raws
        .iter()
        .map(|&r| {
          let mut member_spans = raw_spans.get_mut(r).map(std::mem::take).unwrap_or_default();
          member_spans.sort_unstable();
          SpeakerMember {
            speech_ms: raw_speech_ms.get(r).copied().unwrap_or(0),
            clean_ms: raw_clean_ms.get(r).copied().unwrap_or(0),
            spans: member_spans,
            embedding: raw_embs.get_mut(r).and_then(Option::take),
          }
        })
        .collect();
      members.sort_by_key(|m| {
        (m.spans.first().map_or(u32::MAX, |&(a, _)| a), std::cmp::Reverse(m.speech_ms))
      });
      SpeakerProfile { id, speech_ms, clean_ms, merged_from, min_pair_cos, embedding, members }
    })
    .collect();
  profiles.sort_by_key(|p| p.id);
  profiles
}

/// Collects per-speaker non-overlapping speech spans indexed by `table` slots in `O(U log U)`.
fn collect_clean_spans(utterances: &[Utterance], table: &SpeakerTable) -> Vec<Vec<(u32, u32)>> {
  let mut spans: Vec<Vec<(u32, u32)>> = vec![Vec::new(); table.len()];
  let mut order: Vec<usize> = (0..utterances.len()).collect();
  order.sort_by_key(|&i| (utterances[i].start_ms, utterances[i].end_ms));
  let mut overlaps = vec![false; utterances.len()];
  let mut active: Vec<(u32, u32, usize)> = Vec::new(); // (end_ms, speaker, idx)
  for &i in &order {
    let u = &utterances[i];
    let Some(s) = u.speaker else { continue };
    if u.end_ms <= u.start_ms {
      continue;
    }
    active.retain(|&(end_ms, _, _)| end_ms > u.start_ms);
    for &(_, other_sp, other_idx) in &active {
      if other_sp != s {
        overlaps[i] = true;
        overlaps[other_idx] = true;
      }
    }
    active.push((u.end_ms, s, i));
  }
  for (i, u) in utterances.iter().enumerate() {
    if let Some(s) = u.speaker
      && u.end_ms > u.start_ms
      && !overlaps[i]
    {
      spans[table.slot(s)].push((u.start_ms, u.end_ms));
    }
  }
  spans
}

/// Embeds `(raw_idx, clip)` jobs: uses the multi-threaded single-clip path for 1 job, or
/// runs 1 speaker per worker via `cpu::par_each` with per-worker [`EmbedScratch`] reuse for >= 2
/// jobs, preserving exact `raw_idx` ordering in `embs`.
fn embed_jobs(
  embedder: &SpeakerEmbedder,
  jobs: &[(usize, Vec<f32>)],
  embs: &mut [Option<Vec<f32>>],
) -> Result<()> {
  match jobs {
    [] => Ok(()),
    [(idx, clip)] => {
      embs[*idx] = Some(embedder.embed(clip)?);
      Ok(())
    }
    _ => {
      let mut slots: Vec<Option<Result<Vec<f32>>>> = (0..jobs.len()).map(|_| None).collect();
      cpu::par_each(
        jobs.iter().zip(slots.iter_mut()),
        EmbedScratch::default,
        |sc, ((_, clip), slot)| {
          *slot = Some(embedder.embed_with_scratch(clip, sc));
        },
      );
      for ((idx, _), slot) in jobs.iter().zip(slots) {
        embs[*idx] = Some(slot.expect("missing speaker embedding result")?);
      }
      Ok(())
    }
  }
}

/// Shared relinking flow for full-PCM and streaming-reservoir clip sources: builds the compact
/// speaker table, delegates job preparation to `prepare`, embeds jobs, clusters, remaps IDs, and
/// optionally builds canonical [`SpeakerProfile`]s.
fn relink_with_jobs(
  embedder: &SpeakerEmbedder,
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
  want_profiles: bool,
  prepare: impl FnOnce(
    &[Utterance],
    &SpeakerTable,
  ) -> (Vec<u64>, Vec<Vec<(u32, u32)>>, Vec<(usize, Vec<f32>)>),
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  let table = SpeakerTable::from_slices(utterances, events);
  if table.is_empty() {
    return Ok(((0, 0), Vec::new()));
  }
  let n = table.len();
  let mut raw_speech_ms = vec![0u64; n];
  for u in utterances.iter() {
    if let Some(s) = u.speaker {
      raw_speech_ms[table.slot(s)] += u.end_ms.saturating_sub(u.start_ms) as u64;
    }
  }

  let before =
    utterances.iter().filter_map(|u| u.speaker).collect::<std::collections::HashSet<_>>().len();
  if before <= 1 && !want_profiles {
    return Ok(((before, before), Vec::new()));
  }

  let (clean_ms, sampled_spans, jobs) = prepare(utterances, &table);
  let mut embs: Vec<Option<Vec<f32>>> = vec![None; n];
  embed_jobs(embedder, &jobs, &mut embs)?;

  finish_relink(
    utterances,
    events,
    &table,
    &raw_speech_ms,
    embs,
    &clean_ms,
    sampled_spans,
    before,
    min_cos,
    want_profiles,
  )
}

/// Extracts representative clean non-overlapping audio for each speaker ID in `utterances`,
/// embeds each speaker with `embedder`, merges matching voices by average-linkage cosine
/// clustering at `min_cos`, and compacts speaker IDs in order of first appearance. Returns
/// `(before, after)` distinct speaker counts, plus canonical [`SpeakerProfile`]s when
/// `want_profiles` is true.
fn relink_speakers(
  embedder: &SpeakerEmbedder,
  pcm: &[f32],
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
  want_profiles: bool,
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  relink_with_jobs(embedder, utterances, events, min_cos, want_profiles, |utterances, table| {
    let n = table.len();
    let mut spans = collect_clean_spans(utterances, table);
    let mut clean_ms: Vec<u64> = vec![0; n];
    let mut sampled_spans: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n);
    let mut jobs: Vec<(usize, Vec<f32>)> = Vec::new();
    for (idx, sp) in spans.iter_mut().enumerate() {
      sp.sort_by_key(|&(a, b)| std::cmp::Reverse(b.saturating_sub(a)));
      let mut clip = Vec::new();
      let mut used = Vec::new();
      for &(a_ms, b_ms) in sp.iter().take(MAX_EMBED_SPANS) {
        let a = (a_ms as usize).saturating_mul(16).min(pcm.len());
        let b = (b_ms as usize).saturating_mul(16).min(pcm.len());
        if b <= a {
          continue;
        }
        let take = (b - a).min(MAX_EMBED_SAMPLES.saturating_sub(clip.len()));
        if take == 0 {
          break;
        }
        clip.extend_from_slice(&pcm[a..a + take]);
        used.push((a_ms, a_ms.saturating_add((take / 16) as u32)));
        if clip.len() >= MAX_EMBED_SAMPLES {
          break;
        }
      }
      if clip.len() >= MIN_EMBED_SAMPLES {
        clean_ms[idx] = (clip.len() / 16) as u64;
        jobs.push((idx, clip));
      }
      sampled_spans.push(used);
    }
    (clean_ms, sampled_spans, jobs)
  })
}

/// Clusters and optionally builds [`SpeakerProfile`]s from pre-collected streaming audio spans.
fn relink_from_reservoir(
  embedder: &SpeakerEmbedder,
  reservoir: &SpanReservoir,
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
  want_profiles: bool,
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  relink_with_jobs(embedder, utterances, events, min_cos, want_profiles, |_, table| {
    let n = table.len();
    let clips = reservoir.build_clips_for(table.ids());
    let mut clean_ms: Vec<u64> = Vec::with_capacity(n);
    let mut sampled_spans: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n);
    let mut jobs: Vec<(usize, Vec<f32>)> = Vec::new();
    for (idx, clip) in clips.into_iter().enumerate() {
      clean_ms.push(clip.clean_ms);
      sampled_spans.push(clip.spans);
      if let Some(pcm) = clip.pcm {
        jobs.push((idx, pcm));
      }
    }
    (clean_ms, sampled_spans, jobs)
  })
}

#[allow(clippy::too_many_arguments)]
fn finish_relink(
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  table: &SpeakerTable,
  raw_speech_ms: &[u64],
  embs: Vec<Option<Vec<f32>>>,
  clean_ms: &[u64],
  sampled_spans: Vec<Vec<(u32, u32)>>,
  before: usize,
  min_cos: f64,
  want_profiles: bool,
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  let n = table.len();
  let remap =
    if before <= 1 { (0..n as u32).collect() } else { cluster_embeddings(&embs, min_cos) };
  let mut dense: HashMap<u32, u32> = HashMap::new();
  let mut map_raw = |raw: u32| -> u32 {
    let slot = table.slot(raw);
    let target = remap.get(slot).copied().unwrap_or(slot as u32);
    let next = dense.len() as u32;
    *dense.entry(target).or_insert(next)
  };
  for u in utterances.iter_mut() {
    if let Some(s) = u.speaker.as_mut() {
      *s = map_raw(*s);
    }
  }
  for e in events.iter_mut() {
    if let Some(s) = e.speaker.as_mut() {
      *s = map_raw(*s);
    }
  }
  let mut seen: HashMap<u32, ()> = HashMap::new();
  for u in utterances.iter() {
    if let Some(s) = u.speaker {
      seen.insert(s, ());
    }
  }
  let profiles = if want_profiles {
    build_speaker_profiles(
      utterances,
      table,
      raw_speech_ms,
      embs,
      clean_ms,
      sampled_spans,
      &remap,
      &dense,
    )
  } else {
    Vec::new()
  };
  Ok(((before, seen.len()), profiles))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn gelu_exact_matches_known_values() {
    assert!((gelu_exact(0.0) - 0.0).abs() < 1e-6);
    assert!((gelu_exact(1.0) - 0.841_344_7).abs() < 1e-5);
    assert!((gelu_exact(-1.0) - (-0.158_655_3)).abs() < 1e-5);
    assert!((gelu_exact(3.0) - 2.995_95).abs() < 1e-4);
  }

  #[test]
  fn to1d_and_to2d_round_trip() {
    let orig: Vec<f32> = (0..2 * 3 * 4).map(|i| i as f32).collect();
    let flat = to1d(&orig, 2, 3, 4);
    assert_eq!(to2d(&flat, 2, 3, 4), orig);
  }

  #[test]
  fn cluster_embeddings_merges_only_matching_voices() {
    let a1 = Some(vec![1.0, 0.0, 0.0]);
    let b1 = Some(vec![0.0, 1.0, 0.0]);
    let a2 = Some(vec![0.96, 0.28, 0.0]); // cos = 0.96 with a1
    let missing = None;
    let map = cluster_embeddings(&[a1, b1, a2, missing], 0.65);
    assert_eq!(map, vec![0, 1, 0, 3]);
  }

  #[test]
  fn collect_clean_spans_drops_cross_speaker_overlaps() {
    let utterances = [
      Utterance { speaker: Some(0), start_ms: 0, end_ms: 2000, ..Default::default() },
      Utterance { speaker: Some(1), start_ms: 1500, end_ms: 3000, ..Default::default() },
      Utterance { speaker: Some(0), start_ms: 3000, end_ms: 5000, ..Default::default() },
      Utterance { speaker: Some(0), start_ms: 4000, end_ms: 6000, ..Default::default() },
    ];
    let events = [AcousticEvent { speaker: Some(2), start_ms: 0, end_ms: 500, label: "x".into() }];
    let table = SpeakerTable::from_slices(&utterances, &events);
    let spans = collect_clean_spans(&utterances, &table);
    assert_eq!(table.len(), 3);
    assert_eq!(spans[table.slot(0)], vec![(3000, 5000), (4000, 6000)]);
    assert!(spans[table.slot(1)].is_empty());
    assert!(spans[table.slot(2)].is_empty());
  }

  #[test]
  fn unit_vec_rejects_empty_zero_and_non_finite() {
    for bad in [
      vec![],
      vec![0.0, 0.0],
      vec![1e-15, 0.0],
      vec![f32::NAN, 0.0],
      vec![f32::INFINITY, 0.0],
      vec![f32::NEG_INFINITY, 1.0],
    ] {
      assert!(UnitVec::from_raw(bad.clone(), "raw").is_err(), "expected raw reject for {bad:?}");
      assert!(UnitVec::from_normalized(&bad, "norm").is_err(), "expected norm reject for {bad:?}");
    }
    assert!(UnitVec::from_normalized(&[2.0, 0.0], "norm").is_err());

    let huge = UnitVec::from_raw(vec![f32::MAX, f32::MAX], "huge").unwrap();
    assert!((huge.cosine(&huge) - 1.0).abs() < 1e-6);
    assert!(huge.into_vec().iter().all(|x| x.is_finite()));
  }

  #[test]
  fn relink_handles_sparse_and_huge_speaker_ids() {
    let model = synthetic_embedder();
    let pcm = vec![0.0f32; 16_000 * 2];
    let mut utterances = vec![
      Utterance { speaker: Some(u32::MAX - 1), start_ms: 0, end_ms: 500, ..Default::default() },
      Utterance { speaker: Some(1_000_000), start_ms: 600, end_ms: 1_100, ..Default::default() },
    ];
    let mut events = vec![AcousticEvent {
      speaker: Some(u32::MAX),
      start_ms: 1_200,
      end_ms: 1_500,
      label: "x".into(),
    }];
    let ((before, after), profiles) =
      relink_speakers(&model, &pcm, &mut utterances, &mut events, DEFAULT_CLUSTER_COS, true)
        .unwrap();
    assert_eq!((before, after), (2, 2));
    assert_eq!(profiles.len(), 3);
    assert_eq!(utterances[0].speaker, Some(0));
    assert_eq!(utterances[1].speaker, Some(1));
    assert_eq!(events[0].speaker, Some(2));

    let mut reservoir = SpanReservoir::new();
    reservoir.push(u32::MAX - 1, 0, 500, &pcm[..8_000]);
    reservoir.push(u32::MAX, 1_200, 1_500, &pcm[..4_800]);
    let mut u2 = vec![
      Utterance { speaker: Some(u32::MAX - 1), start_ms: 0, end_ms: 500, ..Default::default() },
      Utterance { speaker: Some(1_000_000), start_ms: 600, end_ms: 1_100, ..Default::default() },
    ];
    let mut e2 = vec![AcousticEvent {
      speaker: Some(u32::MAX),
      start_ms: 1_200,
      end_ms: 1_500,
      label: "x".into(),
    }];
    let ((b2, a2), p2) =
      relink_from_reservoir(&model, &reservoir, &mut u2, &mut e2, DEFAULT_CLUSTER_COS, true)
        .unwrap();
    assert_eq!((b2, a2), (2, 2));
    assert_eq!(p2.len(), 3);
    assert_eq!(u2[0].speaker, Some(0));
    assert_eq!(u2[1].speaker, Some(1));
    assert_eq!(e2[0].speaker, Some(2));
  }

  #[test]
  fn fold_depthwise_affine_preserves_output() {
    let mut dw = vec![1.0, -2.0, 0.5, 3.0];
    let mut dwb = vec![0.25, -0.5];
    let scale = [2.0, -3.0];
    let shift = [1.0, 0.5];
    let (x0, x1) = ([4.0, 1.0], [-1.0, 2.0]);
    let want0 = (x0[0] * dw[0] + x1[0] * dw[2] + dwb[0]) * scale[0] + shift[0];
    let want1 = (x0[1] * dw[1] + x1[1] * dw[3] + dwb[1]) * scale[1] + shift[1];
    fold_depthwise_affine(&mut dw, &mut dwb, &scale, &shift);
    let got0 = x0[0] * dw[0] + x1[0] * dw[2] + dwb[0];
    let got1 = x0[1] * dw[1] + x1[1] * dw[3] + dwb[1];
    assert!((got0 - want0).abs() < 1e-6);
    assert!((got1 - want1).abs() < 1e-6);
  }

  #[test]
  fn weighted_profiles_merge_and_track_min_pair_cos() {
    // Post-remap utterances: raw 0 and 1 merged into canonical 0; raw 2 compacted to canonical 1.
    let utterances = vec![
      Utterance { speaker: Some(0), start_ms: 0, end_ms: 3000, ..Default::default() },
      Utterance { speaker: Some(0), start_ms: 3000, end_ms: 4000, ..Default::default() },
      Utterance { speaker: Some(0), start_ms: 4000, end_ms: 5000, ..Default::default() },
      Utterance { speaker: Some(1), start_ms: 5000, end_ms: 5500, ..Default::default() },
    ];
    let table = SpeakerTable::from_slices(
      &[
        Utterance { speaker: Some(0), ..Default::default() },
        Utterance { speaker: Some(1), ..Default::default() },
        Utterance { speaker: Some(2), ..Default::default() },
      ],
      &[],
    );
    let raw_speech_ms = [3000, 2000, 500];
    let raw_embs = [Some(vec![1.0, 0.0, 0.0]), Some(vec![0.6, 0.8, 0.0]), None];
    let raw_clean_ms = [3000, 1000, 0];
    let raw_spans = [vec![(0, 3000)], vec![(3000, 4000)], Vec::new()];
    let remap = [0u32, 0, 2];
    let dense = HashMap::from([(0u32, 0u32), (2u32, 1u32)]);
    let profiles = build_speaker_profiles(
      &utterances,
      &table,
      &raw_speech_ms,
      raw_embs.to_vec(),
      &raw_clean_ms,
      raw_spans.to_vec(),
      &remap,
      &dense,
    );
    assert_eq!(profiles.len(), 2);
    assert_eq!(profiles[0].id, 0);
    assert_eq!(profiles[0].speech_ms, 5000);
    assert_eq!(profiles[0].clean_ms, 4000);
    assert_eq!(profiles[0].merged_from, 2);
    assert!((profiles[0].min_pair_cos.unwrap() - 0.6).abs() < 1e-6);
    assert_eq!(profiles[0].members.len(), 2);
    assert_eq!(profiles[0].members[0].spans, vec![(0, 3000)]);
    assert_eq!(profiles[0].members[0].speech_ms, 3000);
    assert_eq!(profiles[0].members[1].spans, vec![(3000, 4000)]);
    assert_eq!(profiles[0].members[1].speech_ms, 2000);
    let e = profiles[0].embedding.as_ref().unwrap();
    // Weighted mean: 3000*[1,0,0] + 1000*[0.6,0.8,0] = [3.6, 0.8, 0], L2-normalized.
    let norm = (3.6f32 * 3.6 + 0.8 * 0.8).sqrt();
    assert!((e[0] - 3.6 / norm).abs() < 1e-5);
    assert!((e[1] - 0.8 / norm).abs() < 1e-5);
    assert_eq!(profiles[1].id, 1);
    assert_eq!(profiles[1].speech_ms, 500);
    assert_eq!(profiles[1].clean_ms, 0);
    assert_eq!(profiles[1].merged_from, 1);
    assert_eq!(profiles[1].min_pair_cos, None);
    assert!(profiles[1].embedding.is_none());
  }

  #[test]
  fn build_speaker_profiles_moves_members_and_preserves_order() {
    // Raw slots 0, 1, 2 merge into canonical 0; slot 3 maps to canonical 1 (no embedding).
    // Slot 2 has no embedding and out-of-order spans on slot 1 exercise span sorting and
    // deterministic member ordering `(first_span_start, Reverse(speech_ms))`.
    let utterances = vec![
      Utterance { speaker: Some(0), start_ms: 0, end_ms: 6000, ..Default::default() },
      Utterance { speaker: Some(1), start_ms: 6000, end_ms: 7000, ..Default::default() },
    ];
    let table = SpeakerTable::from_slices(
      &[
        Utterance { speaker: Some(10), ..Default::default() },
        Utterance { speaker: Some(20), ..Default::default() },
        Utterance { speaker: Some(30), ..Default::default() },
        Utterance { speaker: Some(40), ..Default::default() },
      ],
      &[],
    );
    let e0 = vec![1.0f32, 0.0, 0.0];
    let e1 = vec![0.0f32, 1.0, 0.0];
    let raw_speech_ms = [1500, 2500, 2000, 1000];
    let raw_clean_ms = [1000, 3000, 0, 0];
    let raw_embs = vec![Some(e0.clone()), Some(e1.clone()), None, None];
    let raw_spans =
      vec![vec![(500, 1500)], vec![(4000, 5000), (500, 2500)], Vec::new(), Vec::new()];
    let remap = [0u32, 0, 0, 3];
    let dense = HashMap::from([(0u32, 0u32), (3u32, 1u32)]);

    let profiles = build_speaker_profiles(
      &utterances,
      &table,
      &raw_speech_ms,
      raw_embs,
      &raw_clean_ms,
      raw_spans,
      &remap,
      &dense,
    );
    assert_eq!(profiles.len(), 2);
    let p0 = &profiles[0];
    assert_eq!(p0.id, 0);
    assert_eq!(p0.speech_ms, 6000);
    assert_eq!(p0.clean_ms, 4000);
    assert_eq!(p0.merged_from, 3);
    assert!((p0.min_pair_cos.unwrap() - 0.0).abs() < 1e-6);
    // Weighted mean: 1000*[1,0,0] + 3000*[0,1,0] -> normalized [1,3,0]/sqrt(10).
    let norm = 10.0f32.sqrt();
    let merged = p0.embedding.as_ref().unwrap();
    assert!((merged[0] - 1.0 / norm).abs() < 1e-6);
    assert!((merged[1] - 3.0 / norm).abs() < 1e-6);
    assert_eq!(merged[2], 0.0);

    // Slot 1 and slot 0 both start at 500 ms; slot 1 has more speech_ms (2500 > 1500), slot 2 last.
    assert_eq!(p0.members.len(), 3);
    assert_eq!(p0.members[0].spans, vec![(500, 2500), (4000, 5000)]);
    assert_eq!(p0.members[0].embedding.as_deref(), Some(e1.as_slice()));
    assert_eq!(p0.members[1].spans, vec![(500, 1500)]);
    assert_eq!(p0.members[1].embedding.as_deref(), Some(e0.as_slice()));
    assert!(p0.members[2].spans.is_empty());
    assert_eq!(p0.members[2].speech_ms, 2000);
    assert!(p0.members[2].embedding.is_none());

    let p1 = &profiles[1];
    assert_eq!(p1.id, 1);
    assert_eq!(p1.speech_ms, 1000);
    assert_eq!(p1.clean_ms, 0);
    assert_eq!(p1.merged_from, 1);
    assert_eq!(p1.min_pair_cos, None);
    assert!(p1.embedding.is_none());
  }

  fn det_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
      .map(|_| {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
        v * scale
      })
      .collect()
  }

  fn det_linear(seed: &mut u64, in_dim: usize, out_dim: usize) -> Linear {
    let raw = det_vec(seed, in_dim * out_dim, 0.05);
    let w = cpu::gemm::panels(&raw, in_dim, out_dim, in_dim, in_dim, false);
    let b = det_vec(seed, out_dim, 0.05);
    Linear { in_dim, out_dim, w, b }
  }

  fn det_ln(seed: &mut u64, dim: usize) -> LayerNorm {
    LayerNorm {
      w: det_vec(seed, dim, 0.1).into_iter().map(|v| 1.0 + v).collect(),
      b: det_vec(seed, dim, 0.02),
    }
  }

  fn det_tc(seed: &mut u64, cf: usize, tc_h: usize) -> TimeContext {
    TimeContext {
      red: det_linear(seed, cf, tc_h),
      ln: det_ln(seed, tc_h),
      cx: std::array::from_fn(|i| {
        let k = CX_KERNELS[i];
        ConvNeXt1d {
          k,
          dw: det_vec(seed, k * tc_h, 0.05),
          dwb: det_vec(seed, tc_h, 0.05),
          pw: det_linear(seed, tc_h, tc_h),
        }
      }),
      att: AttnBlock {
        q: det_linear(seed, tc_h, tc_h),
        k: det_linear(seed, tc_h, tc_h),
        v: det_linear(seed, tc_h, tc_h),
        o: det_linear(seed, tc_h, tc_h),
        ln1: det_ln(seed, tc_h),
        ff1: det_linear(seed, tc_h, tc_h),
        ff2: det_linear(seed, tc_h, tc_h),
        ln2: det_ln(seed, tc_h),
      },
      exp: det_linear(seed, tc_h, cf),
    }
  }

  fn synthetic_embedder() -> SpeakerEmbedder {
    let mut seed = 0x5eed_cafe_1234_5678u64;
    let base_c = 1;
    let base_f = N_MELS;
    let cf = base_c * base_f;
    let stem = Stem {
      w: det_vec(&mut seed, 9 * base_c, 0.05),
      b: det_vec(&mut seed, base_c, 0.05),
      ln: det_ln(&mut seed, base_c),
    };
    // Stage 0: kt=2, proj=Some, 1 ResBlock; exercises downsampling, projection, and upsampling.
    let s0_hc = 4;
    let s0_kf = base_f;
    let s0_kt = 2;
    let s0 = Stage {
      agg: det_vec(&mut seed, cf, 0.5),
      in_c: base_c,
      in_f: base_f,
      out_f: 1,
      hc: s0_hc,
      kf: s0_kf,
      kt: s0_kt,
      down_w: pack_down_w(
        &det_vec(&mut seed, s0_kf * s0_kt * base_c * s0_hc, 0.05),
        base_c,
        s0_hc,
        s0_kf * s0_kt,
      ),
      down_b: det_vec(&mut seed, s0_hc, 0.05),
      blocks: vec![ResBlock {
        hc: s0_hc,
        dw1: det_vec(&mut seed, 9 * s0_hc, 0.05),
        pw1: det_linear(&mut seed, s0_hc, s0_hc),
        bn1_scale: det_vec(&mut seed, s0_hc, 0.1).into_iter().map(|v| 1.0 + v).collect(),
        bn1_shift: det_vec(&mut seed, s0_hc, 0.05),
        dw2: det_vec(&mut seed, 9 * s0_hc, 0.05),
        pw2: det_linear(&mut seed, s0_hc, s0_hc),
      }],
      proj: Some(det_linear(&mut seed, s0_hc, cf)),
      tc: det_tc(&mut seed, cf, 4),
    };
    // Stage 1: kt=1, proj=None, 0 ResBlocks; exercises zero-copy swaps for both proj and upsample.
    let s1_hc = cf;
    let s1 = Stage {
      agg: det_vec(&mut seed, 2 * cf, 0.5),
      in_c: cf,
      in_f: 1,
      out_f: 1,
      hc: s1_hc,
      kf: 1,
      kt: 1,
      down_w: pack_down_w(&det_vec(&mut seed, cf * s1_hc, 0.05), cf, s1_hc, 1),
      down_b: det_vec(&mut seed, s1_hc, 0.05),
      blocks: Vec::new(),
      proj: None,
      tc: det_tc(&mut seed, cf, 4),
    };
    let final_f = 1;
    let pool_dim = HEAD_OUT * final_f;
    SpeakerEmbedder {
      preemph: 0.97,
      base_c,
      base_f,
      cf,
      mel_dft: det_vec(&mut seed, N_FREQ * 2 * WIN_LEN, 0.02),
      mel_bank: det_vec(&mut seed, N_MELS * N_FREQ, 0.05).into_iter().map(f32::abs).collect(),
      stem,
      stages: vec![s0, s1],
      fin_agg: det_vec(&mut seed, 3 * cf, 0.5),
      head: det_linear(&mut seed, cf, HEAD_OUT),
      pool_l1: det_linear(&mut seed, pool_dim * 3, 128),
      pool_l2: det_linear(&mut seed, 128, pool_dim),
      emb_bn_scale: det_vec(&mut seed, pool_dim * 2, 0.1).into_iter().map(|v| 1.0 + v).collect(),
      emb_bn_shift: det_vec(&mut seed, pool_dim * 2, 0.05),
      emb: det_linear(&mut seed, pool_dim * 2, EMB_DIM),
      final_f,
      pool_dim,
    }
  }

  #[test]
  fn embed_with_scratch_matches_embed_and_jobs_preserve_order() {
    let model = synthetic_embedder();
    let mut seed = 0x1234_5678_9abc_def0u64;
    // Varying lengths (long -> short -> medium) exercise buffer reuse and stale-data resets.
    let clips = [
      det_vec(&mut seed, 6_400, 0.5),
      det_vec(&mut seed, 2_000, 0.5),
      det_vec(&mut seed, 4_800, 0.5),
      det_vec(&mut seed, 3_200, 0.5),
    ];
    let want: Vec<Vec<f32>> = clips.iter().map(|c| model.embed(c).unwrap()).collect();

    let mut sc = EmbedScratch::default();
    for (clip, w) in clips.iter().zip(&want) {
      let got = model.embed_with_scratch(clip, &mut sc).unwrap();
      assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
      );
    }

    // Sparse raw speaker indices verify deterministic slot placement with >= 2 parallel jobs.
    let jobs = vec![
      (0usize, clips[0].clone()),
      (2, clips[1].clone()),
      (3, clips[2].clone()),
      (5, clips[3].clone()),
    ];
    let mut embs: Vec<Option<Vec<f32>>> = vec![None; 6];
    embed_jobs(&model, &jobs, &mut embs).unwrap();
    assert!(embs[1].is_none());
    assert!(embs[4].is_none());
    for (slot, w) in [0usize, 2, 3, 5].into_iter().zip(&want) {
      let got = embs[slot].as_ref().unwrap();
      assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
      );
    }

    // Single-job path also preserves exact parity.
    let mut single: Vec<Option<Vec<f32>>> = vec![None; 2];
    embed_jobs(&model, &[(1, clips[1].clone())], &mut single).unwrap();
    assert!(single[0].is_none());
    assert_eq!(
      single[1].as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      want[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }

  #[test]
  #[ignore]
  fn real_model_separates_speakers() {
    fn load_wav(path: &str) -> Vec<f32> {
      let bytes = std::fs::read(path).expect("read wav");
      let mut off = 12usize;
      while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if id == b"data" {
          return bytes[off..off + sz]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c) as f32 / 32768.0)
            .collect();
        }
        off += sz + (sz & 1);
      }
      panic!("no data chunk in {path}");
    }
    let home = std::env::var("HOME").unwrap();
    let model_path = format!(
      "{home}/.cache/huggingface/hub/models--Soothsayer-CK--redimnet2-plus/snapshots/387b035792d573e32a44a0666f059bdf888d6b0c/redimnet2-plus-F32.gguf"
    );
    let t0 = std::time::Instant::now();
    let model = SpeakerEmbedder::load(&model_path).expect("load redimnet");
    eprintln!("load: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let local_samples = format!("{}/3rd/transcribe.cpp/samples", env!("CARGO_MANIFEST_DIR"));
    let samples_dir = if Path::new(&local_samples).exists() {
      local_samples
    } else {
      format!("{home}/projects/wavo/3rd/transcribe.cpp/samples")
    };
    let samples: Vec<(&str, Vec<f32>)> = [
      ("jfk", "jfk.wav"),
      ("ru", "ru-long.wav"),
      ("de", "german.wav"),
      ("en", "fleurs-en.wav"),
      ("fr", "fleurs-fr.wav"),
    ]
    .into_iter()
    .map(|(k, f)| (k, load_wav(&format!("{samples_dir}/{f}"))))
    .collect();
    let t1 = std::time::Instant::now();
    let e_jfk1 = model.embed(&samples[0].1[..16_000 * 4]).expect("jfk1");
    let dt1 = t1.elapsed().as_secs_f64() * 1e3;
    let e_jfk2 = model.embed(&samples[0].1[16_000 * 5..16_000 * 9]).expect("jfk2");
    let e_ru1 = model.embed(&samples[1].1[16_000 * 5..16_000 * 9]).expect("ru1");
    let e_ru2 = model.embed(&samples[1].1[16_000 * 12..16_000 * 16]).expect("ru2");
    let e_de1 = model.embed(&samples[2].1[..16_000 * 4]).expect("de1");
    let e_de2 = model.embed(&samples[2].1[16_000 * 8..16_000 * 12]).expect("de2");
    let e_en = model.embed(&samples[3].1[..16_000 * 4]).expect("en");
    let e_fr = model.embed(&samples[4].1[..16_000 * 4]).expect("fr");
    let same_jfk = cosine(&e_jfk1, &e_jfk2);
    let same_ru = cosine(&e_ru1, &e_ru2);
    let same_de = cosine(&e_de1, &e_de2);
    let diffs = [
      ("jfk-ru", cosine(&e_jfk1, &e_ru1)),
      ("jfk-de", cosine(&e_jfk1, &e_de1)),
      ("jfk-en", cosine(&e_jfk1, &e_en)),
      ("jfk-fr", cosine(&e_jfk1, &e_fr)),
      ("ru-de", cosine(&e_ru1, &e_de1)),
      ("ru-en", cosine(&e_ru1, &e_en)),
      ("ru-fr", cosine(&e_ru1, &e_fr)),
      ("de-en", cosine(&e_de1, &e_en)),
      ("de-fr", cosine(&e_de1, &e_fr)),
      ("en-fr", cosine(&e_en, &e_fr)),
    ];
    let min_same = same_jfk.min(same_ru).min(same_de);
    let max_diff = diffs.iter().map(|d| d.1).fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
      "embed(4s): {dt1:.1} ms | same_jfk={same_jfk:.4} same_ru={same_ru:.4} same_de={same_de:.4} | max_diff={max_diff:.4}"
    );
    for (pair, c) in diffs {
      eprintln!("  {pair:8} = {c:.4}");
    }
    assert!(min_same > 0.60, "same speaker cosine too low: {min_same}");
    assert!(max_diff < 0.20, "different speaker cosine too high: {max_diff}");

    // End-to-end relink_speakers test: scrambled IDs [0, 1, 2, 3] for [jfk1, ru1, jfk2, ru2]
    // must collapse cleanly back to [0, 1, 0, 1].
    let mut mix = Vec::with_capacity(16_000 * 16);
    mix.extend_from_slice(&samples[0].1[..16_000 * 4]);
    mix.extend_from_slice(&samples[1].1[16_000 * 5..16_000 * 9]);
    mix.extend_from_slice(&samples[0].1[16_000 * 5..16_000 * 9]);
    mix.extend_from_slice(&samples[1].1[16_000 * 12..16_000 * 16]);
    let mut t = Transcript {
      utterances: vec![
        crate::Utterance {
          speaker: Some(0),
          start_ms: 0,
          end_ms: 4_000,
          text: "jfk1".into(),
          tokens: 0..0,
        },
        crate::Utterance {
          speaker: Some(1),
          start_ms: 4_000,
          end_ms: 8_000,
          text: "ru1".into(),
          tokens: 0..0,
        },
        crate::Utterance {
          speaker: Some(2),
          start_ms: 8_000,
          end_ms: 12_000,
          text: "jfk2".into(),
          tokens: 0..0,
        },
        crate::Utterance {
          speaker: Some(3),
          start_ms: 12_000,
          end_ms: 16_000,
          text: "ru2".into(),
          tokens: 0..0,
        },
      ],
      ..Default::default()
    };
    let (before, after) = model.relink(&mix, &mut t).unwrap();
    eprintln!("relink: {before} -> {after} speakers");
    assert_eq!((before, after), (4, 2));
    assert_eq!(
      t.utterances.iter().map(|u| u.speaker).collect::<Vec<_>>(),
      [Some(0), Some(1), Some(0), Some(1)]
    );
  }
}
