// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Internal prototype of DiCoW v3.3 (Diarization-Conditioned Whisper) mapped onto Wavo's Whisper
//! frontend, encoder, decoder, and GPU/CPU backends.
//!
//! Model attribution:
//! - Source: `BUT-FIT/DiCoW_v3_3` (<https://huggingface.co/BUT-FIT/DiCoW_v3_3>)
//! - Pinned revision: `c34b64d9a9c5148c65fd355bb188d60343a6b44f`
//! - License: CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>)
//! - Reference: Polok et al. (2026), *SE-DiCoW: Self-Enrolled Diarization-Conditioned Whisper*
//!   (arXiv:2601.19194).
//!
//! Conditioning follows `FDDT.py`, `encoder.py`, `generation.py`, `utils.py`, and
//! `BUTSpeechFIT/DiCoW`'s `pipeline.py`:
//! - 4-channel STNO mask `[silence, target, non_target, overlap]` at 50 Hz (20 ms encoder frames).
//! - Diagonal affine FDDT (`use_pre_pos_fddt = true` before `embed_positions`, and one FDDT before
//!   each of the 32 encoder blocks).
//! - Standard Whisper decoder with optional EOT at position 0
//!   (`WhisperTimeStampLogitsProcessorCustom`).

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::cpu::Encoder as CpuEncoder;
use super::encoder::{self, Encoder};
use super::frontend::Frontend;
use super::search::{self, Ids};
use super::tokenizer::{self, Tokenizer};
use super::{FRAMES, LOGPROB, NO_SPEECH, SAMPLES, best};
use crate::ane::{Compute, Target};
use crate::cpu::gemm::gemm as cpu_gemm;
use crate::cpu::ops::{attention as cpu_attention, im2col as cpu_im2col, layer_norm as cpu_ln};
use crate::cpu::transformer::{self as on_cpu, Cache};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{AttentionArgs, Buffer, Epilogue, Gpu, Groups, Pass, Recorded};
use crate::speakers::Turn;
use crate::speakers::uncertain::ScoredTurn;
use crate::transformer::{Decoder, StepArgs, Steps};
use crate::{Token, Transcript, text};

/// Number of STNO conditioning channels: `[silence, target, non_target, overlap]`.
pub(crate) const STNO_CHANNELS: usize = 4;
/// Encoder / STNO frame rate in Hz (20 ms per frame).
pub(crate) const FRAME_RATE_HZ: usize = 50;
/// Duration of one STNO / Whisper encoder frame in milliseconds.
const FRAME_MS: f64 = 1000.0 / FRAME_RATE_HZ as f64;

/// 4-channel STNO mask `[4][frames]` stored channel-major:
/// channel 0 = silence, 1 = target only, 2 = non-target only, 3 = overlap.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StnoMask {
  frames: usize,
  data: Vec<f32>,
}

impl StnoMask {
  /// Constructs and validates a `[4][frames]` STNO mask.
  pub(crate) fn new(frames: usize, data: Vec<f32>) -> Result<Self> {
    if frames == 0 {
      bail!("stno mask has 0 frames");
    }
    let expected = frames
      .checked_mul(STNO_CHANNELS)
      .ok_or_else(|| crate::Error::Model("stno mask overflow".into()))?;
    if data.len() != expected {
      bail!("stno mask has {} values, expected {expected} (4 x {frames})", data.len());
    }
    if data.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
      bail!("stno mask values must be finite and in [0.0, 1.0]");
    }
    Ok(Self { frames, data })
  }

  /// Frame count at 50 Hz.
  pub(crate) fn frames(&self) -> usize {
    self.frames
  }

  /// Slice of one channel (`0 = S, 1 = T, 2 = N, 3 = O`).
  pub(crate) fn channel(&self, ch: usize) -> &[f32] {
    &self.data[ch * self.frames..(ch + 1) * self.frames]
  }

  /// Raw `[4][frames]` buffer.
  pub(crate) fn as_slice(&self) -> &[f32] {
    &self.data
  }

  /// Builds an STNO mask from per-speaker frame activity probabilities (`[speakers][frames]`,
  /// each value in `[0.0, 1.0]`). Matches `BUTSpeechFIT/DiCoW` `pipeline.py:get_stno_mask`.
  /// When `target_speaker` is `None`, the target channel is identically zero and all active
  /// speakers contribute to non-target.
  pub(crate) fn from_activity(
    activity: &[Vec<f32>],
    frames: usize,
    target_speaker: Option<usize>,
  ) -> Result<Self> {
    if frames == 0 {
      bail!("stno mask has 0 frames");
    }
    for (s, row) in activity.iter().enumerate() {
      if row.len() != frames {
        bail!("speaker {s} activity has {} frames, expected {frames}", row.len());
      }
      if row.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
        bail!("speaker {s} activity values must be finite and in [0.0, 1.0]");
      }
    }
    if let Some(t) = target_speaker
      && t >= activity.len()
    {
      bail!("target speaker index {t} out of range for {} speakers", activity.len());
    }

    let mut data = vec![0.0f32; STNO_CHANNELS * frames];
    let (sil, rest) = data.split_at_mut(frames);
    let (tgt, rest) = rest.split_at_mut(frames);
    let (non, ovl) = rest.split_at_mut(frames);

    for f in 0..frames {
      let mut anyone_else_silent = 1.0f32;
      for (s, row) in activity.iter().enumerate() {
        if Some(s) != target_speaker {
          anyone_else_silent *= 1.0 - row[f];
        }
      }
      let p_t = target_speaker.map_or(0.0, |s| activity[s][f]);
      sil[f] = (1.0 - p_t) * anyone_else_silent;
      tgt[f] = p_t * anyone_else_silent;
      non[f] = (1.0 - p_t) * (1.0 - anyone_else_silent);
      ovl[f] = p_t * (1.0 - anyone_else_silent);
    }
    Ok(Self { frames, data })
  }

  /// Builds a binary STNO mask over `[start_ms, start_ms + frames * 20 ms)` from `Turn`
  /// intervals. Uses `round_ties_even` on `ms / 20.0` to match Python `round(t * 50)`.
  pub(crate) fn from_turns(
    turns: &[Turn],
    target_speaker: u32,
    start_ms: u32,
    frames: usize,
  ) -> Result<Self> {
    let scored: Vec<ScoredTurn> = turns.iter().copied().map(ScoredTurn::from).collect();
    Self::from_scored_turns(&scored, target_speaker, start_ms, frames)
  }

  /// Builds an STNO mask from `ScoredTurn` intervals, using `confidence.unwrap_or(1.0)` as soft
  /// frame activity (taking the max across overlapping turns of the same speaker).
  pub(crate) fn from_scored_turns(
    turns: &[ScoredTurn],
    target_speaker: u32,
    start_ms: u32,
    frames: usize,
  ) -> Result<Self> {
    if frames == 0 {
      bail!("stno mask has 0 frames");
    }
    let mut by_speaker: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    let base_f = start_ms as f64 / FRAME_MS;
    for st in turns {
      let t = st.turn;
      if t.end_ms <= t.start_ms {
        continue;
      }
      let conf = st.confidence.unwrap_or(1.0);
      if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
        bail!("turn confidence {conf} must be finite and in [0.0, 1.0]");
      }
      let raw_s = (t.start_ms as f64 / FRAME_MS - base_f).round_ties_even();
      let raw_e = (t.end_ms as f64 / FRAME_MS - base_f).round_ties_even();
      let lo = raw_s.max(0.0).min(frames as f64) as usize;
      let hi = raw_e.max(0.0).min(frames as f64) as usize;
      if lo >= hi {
        continue;
      }
      let row = by_speaker.entry(t.speaker).or_insert_with(|| vec![0.0f32; frames]);
      for v in &mut row[lo..hi] {
        *v = v.max(conf);
      }
    }
    let mut target_idx = None;
    let mut activity = Vec::with_capacity(by_speaker.len());
    for (idx, (spk, row)) in by_speaker.into_iter().enumerate() {
      if spk == target_speaker {
        target_idx = Some(idx);
      }
      activity.push(row);
    }
    Self::from_activity(&activity, frames, target_idx)
  }

  /// Slices a window starting at `seek_mel_frame` (10 ms mel frames, must be even) for
  /// `window_frames` encoder frames (20 ms), padding any trailing frames with silence (`S = 1.0`),
  /// matching `generation.py:prepare_kwargs_for_generate`.
  pub(crate) fn slice_window(&self, seek_mel_frame: usize, window_frames: usize) -> Result<Self> {
    if !seek_mel_frame.is_multiple_of(2) {
      bail!("seek mel frame {seek_mel_frame} must be even for 50 Hz STNO alignment");
    }
    if window_frames == 0 {
      bail!("window_frames must be nonzero");
    }
    let seek_vad = seek_mel_frame / 2;
    let avail = self.frames.saturating_sub(seek_vad).min(window_frames);
    let mut data = vec![0.0f32; STNO_CHANNELS * window_frames];
    for ch in 0..STNO_CHANNELS {
      if avail > 0 {
        let src = &self.data[ch * self.frames + seek_vad..ch * self.frames + seek_vad + avail];
        data[ch * window_frames..ch * window_frames + avail].copy_from_slice(src);
      }
    }
    if avail < window_frames {
      data[avail..window_frames].fill(1.0);
    }
    Ok(Self { frames: window_frames, data })
  }
}

/// Diagonal FDDT weights and biases in `[4][d]` layout (`[silence, target, non_target, overlap]`).
struct FddtCpu {
  w: Vec<f32>,
  b: Vec<f32>,
}

impl FddtCpu {
  fn apply(&self, x: &mut [f32], mask: &StnoMask, t: usize, d: usize) {
    let (m0, m1, m2, m3) = (mask.channel(0), mask.channel(1), mask.channel(2), mask.channel(3));
    for f in 0..t {
      let (s, tg, n, o) = (m0[f], m1[f], m2[f], m3[f]);
      let row = &mut x[f * d..(f + 1) * d];
      for (c, slot) in row.iter_mut().enumerate() {
        let v = *slot;
        *slot = s * (v * self.w[c] + self.b[c])
          + tg * (v * self.w[d + c] + self.b[d + c])
          + n * (v * self.w[2 * d + c] + self.b[2 * d + c])
          + o * (v * self.w[3 * d + c] + self.b[3 * d + c]);
      }
    }
  }
}

struct FddtGpu {
  w: Buffer,
  b: Buffer,
}

fn load_fddt_pair(g: &Gguf, name: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>)> {
  let w = g.tensor(&format!("{name}.weight"), &[d, STNO_CHANNELS])?.to_f32()?;
  let b = g.tensor(&format!("{name}.bias"), &[d, STNO_CHANNELS])?.to_f32()?;
  if w.len() != STNO_CHANNELS * d || b.len() != STNO_CHANNELS * d {
    bail!(
      "{name} has unexpected length ({}, {}), expected {}",
      w.len(),
      b.len(),
      STNO_CHANNELS * d
    );
  }
  if w.iter().chain(&b).any(|v| !v.is_finite()) {
    bail!("{name} contains non-finite values");
  }
  Ok((w, b))
}

struct DicowMeta {
  whisper: super::Meta,
  use_pre_pos_fddt: bool,
  fddt_layers: usize,
  allow_eos_at_start: bool,
}

impl DicowMeta {
  fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &["dicow"])?;
    let whisper = super::Meta::load(g)?;
    g.check("stt.dicow.use_fddt", &[true])?;
    let use_pre_pos_fddt = g.get::<bool>("stt.dicow.use_pre_pos_fddt")?;
    g.check("stt.dicow.fddt_is_diagonal", &[true])?;
    g.check("stt.dicow.fddt_bias_only", &[false])?;
    g.check("stt.dicow.fddt_channels", &[STNO_CHANNELS as u32])?;
    g.check("stt.dicow.frame_rate_hz", &[FRAME_RATE_HZ as u32])?;
    let fddt_layers = g.get::<u32>("stt.dicow.fddt_layers")? as usize;
    if fddt_layers > whisper.enc.layers {
      bail!("stt.dicow.fddt_layers {fddt_layers} exceeds encoder layers {}", whisper.enc.layers);
    }
    let allow_eos_at_start = g.get::<bool>("stt.dicow.allow_eos_at_start")?;
    Ok(Self { whisper, use_pre_pos_fddt, fddt_layers, allow_eos_at_start })
  }
}

pub(crate) struct DiCoW {
  frontend: Frontend,
  tok: Tokenizer,
  ids: Ids,
  sot: usize,
  transcribe: usize,
  no_speech: usize,
  context: usize,
  languages: Vec<usize>,
  mels: usize,
  allow_eos_at_start: bool,
  backend: Compute<OnGpu, OnCpu>,
}

struct OnGpu {
  encoder: Encoder,
  initial_fddt: Option<FddtGpu>,
  fddts: Vec<FddtGpu>,
  decoder: Decoder,
  arena: Mutex<Arena>,
}

struct OnCpu {
  encoder: CpuEncoder,
  initial_fddt: Option<FddtCpu>,
  fddts: Vec<FddtCpu>,
  decoder: on_cpu::Decoder,
}

enum Run<'a> {
  Gpu(&'a Gpu, &'a OnGpu, MutexGuard<'a, Arena>),
  Cpu(&'a OnCpu, Option<Cache>),
}

struct Arena {
  enc: encoder::Buffers,
  stno: Buffer,
  dec: Steps,
  ids: Buffer,
  read: Buffer,
  window: Groups,
  steps: Groups,
  next: Option<(usize, Recorded)>,
}

impl DiCoW {
  pub(crate) fn load(g: &Gguf, target: Target) -> Result<Self> {
    let meta = DicowMeta::load(g)?;
    let m = meta.whisper;
    let d = m.enc.d;
    let cfg = || encoder::Config { mels: m.mels, frames: FRAMES };
    let gpu = |gpu: &Gpu| {
      let encoder = Encoder::load(gpu, g, cfg(), m.enc)?;
      let load_one = |name: &str| {
        let (w, b) = load_fddt_pair(g, name, d)?;
        Ok::<_, crate::Error>(FddtGpu { w: gpu.upload(&w)?, b: gpu.upload(&b)? })
      };
      let initial_fddt = meta.use_pre_pos_fddt.then(|| load_one("enc.initial_fddt")).transpose()?;
      let fddts = (0..meta.fddt_layers)
        .map(|i| load_one(&format!("enc.blocks.{i}.fddt")))
        .collect::<Result<Vec<_>>>()?;
      let decoder = Decoder::load(gpu, g, m.dec, m.vocab, m.context)?;
      let arena = Arena {
        enc: encoder.buffers(gpu),
        stno: gpu.buffer(STNO_CHANNELS * FRAMES),
        dec: decoder.steps(gpu, FRAMES),
        ids: gpu.buffer(2),
        read: gpu.readback(m.vocab),
        window: Groups::new(),
        steps: Groups::new(),
        next: None,
      };
      Ok(OnGpu { encoder, initial_fddt, fddts, decoder, arena: Mutex::new(arena) })
    };
    let cpu = || {
      let encoder = CpuEncoder::load(g, cfg(), m.enc)?;
      let load_one = |name: &str| {
        let (w, b) = load_fddt_pair(g, name, d)?;
        Ok::<_, crate::Error>(FddtCpu { w, b })
      };
      let initial_fddt = meta.use_pre_pos_fddt.then(|| load_one("enc.initial_fddt")).transpose()?;
      let fddts = (0..meta.fddt_layers)
        .map(|i| load_one(&format!("enc.blocks.{i}.fddt")))
        .collect::<Result<Vec<_>>>()?;
      Ok(OnCpu {
        encoder,
        initial_fddt,
        fddts,
        decoder: on_cpu::Decoder::load(g, m.dec, m.vocab, m.context)?,
      })
    };
    Ok(Self {
      frontend: m.frontend,
      tok: m.tok,
      ids: m.ids,
      sot: m.sot,
      transcribe: m.transcribe,
      no_speech: m.no_speech,
      context: m.context,
      languages: m.languages,
      mels: m.mels,
      allow_eos_at_start: meta.allow_eos_at_start,
      backend: Compute::new(target.try_into()?, gpu, cpu)?,
    })
  }

  fn lock(&self) -> Run<'_> {
    match &self.backend {
      Compute::Gpu(b) => {
        Run::Gpu(&b.0, &b.1, b.1.arena.lock().unwrap_or_else(PoisonError::into_inner))
      }
      Compute::Cpu(c) => Run::Cpu(c, None),
    }
  }

  /// Transcribes `pcm` conditioned on `mask` (50 Hz STNO mask aligned to sample 0 of `pcm`).
  pub(crate) fn transcribe(
    &self,
    pcm: &[f32],
    mask: &StnoMask,
    mut language: Option<usize>,
  ) -> Result<(Transcript, Option<usize>)> {
    let (mels, window) = (self.mels, 2 * FRAMES);
    let mel = self.frontend.compute(pcm);
    let total = mel.len() / mels;
    let mut a = self.lock();
    let mut seek = 0;
    let (mut out_text, mut out_tokens) = (Vec::new(), Vec::new());
    while seek < total {
      let frames = (total - seek).min(window);
      let mut chunk = mel[seek * mels..(seek + frames) * mels].to_vec();
      chunk.resize(window * mels, 0.0);
      let win_mask = mask.slice_window(seek, FRAMES)?;
      let sot = self.window(&mut a, &chunk, &win_mask)?;
      let no_speech = search::probability(&sot, self.no_speech);
      let prompt = if !self.languages.is_empty() {
        let i = *language.get_or_insert_with(|| {
          let lang_logits: Vec<f32> = self.languages.iter().map(|&id| sot[id]).collect();
          best(&lang_logits)
        });
        vec![self.sot, self.languages[i], self.transcribe]
      } else {
        vec![self.sot]
      };
      let logits = if prompt.len() > 1 { Self::steps(&mut a, &prompt[1..], 1)? } else { sot };
      let (generated, logprob) = search::decode_with_options(
        &self.ids,
        self.context,
        logits,
        prompt.len(),
        no_speech > NO_SPEECH,
        self.allow_eos_at_start,
        |token, pos| Self::steps(&mut a, &[token], pos),
      )?;
      if no_speech > NO_SPEECH && logprob < LOGPROB {
        seek += frames;
        continue;
      }
      let (segments, advance) = search::retrieve(&self.ids, &generated, frames);
      for s in segments {
        let pieces = text::pieces(|id| self.tok.bytes(id), &s.text);
        if tokenizer::trim(&pieces.concat()).is_empty() {
          continue;
        }
        let start_ms = (seek * 10 + s.start * 20) as u32;
        let token = |(&id, piece): (&usize, String)| Token { id: id as u32, piece, start_ms };
        out_tokens.extend(s.text.iter().zip(pieces).map(token));
      }
      out_text.extend(
        generated.iter().filter(|&&id| id < self.ids.eot).flat_map(|&id| self.tok.bytes(id)),
      );
      seek += if advance == 0 { frames } else { advance };
    }
    let text = tokenizer::trim(&String::from_utf8_lossy(&out_text)).to_string();
    Ok((Transcript { text, tokens: out_tokens, language: None, ..Default::default() }, language))
  }

  /// Convenience wrapper constructing a binary STNO mask from `turns` for `target_speaker`.
  pub(crate) fn transcribe_speaker(
    &self,
    pcm: &[f32],
    turns: &[Turn],
    target_speaker: u32,
    language: Option<usize>,
  ) -> Result<(Transcript, Option<usize>)> {
    let total_frames = pcm.len().div_ceil(160 * 2).max(FRAMES);
    let mask = StnoMask::from_turns(turns, target_speaker, 0, total_frames)?;
    self.transcribe(pcm, &mask, language)
  }

  /// Returns encoder output `[FRAMES][d]` for direct comparison against PyTorch reference dumps.
  pub(crate) fn encode_window(&self, pcm: &[f32], mask: &StnoMask) -> Result<Vec<f32>> {
    let (mels, window) = (self.mels, 2 * FRAMES);
    let mut mel = self.frontend.compute(&pcm[..pcm.len().min(SAMPLES)]);
    mel.resize(window * mels, 0.0);
    let win_mask = mask.slice_window(0, FRAMES)?;
    let mut run = self.lock();
    match &mut run {
      Run::Cpu(on, _) => Ok(encode_cpu(on, &mel, &win_mask)),
      Run::Gpu(gpu, on, a) => {
        let Arena { enc, stno, window, .. } = &mut **a;
        let d = on.encoder.blocks.cfg.d;
        let read = gpu.readback(FRAMES * d);
        gpu.write(&enc.mel, &mel);
        gpu.write(stno, win_mask.as_slice());
        gpu.run(window, &enc.t.y, &read, FRAMES * d, |p| {
          record_encoder_gpu(p, on, enc, stno, FRAMES);
        })
      }
    }
  }

  /// Returns the language index for a language code (e.g. `"en"`), if present.
  pub(crate) fn language_index(&self, code: &str) -> Option<usize> {
    let target = format!("<|{code}|>");
    self.languages.iter().position(|&id| self.tok.bytes(id) == target.as_bytes())
  }

  fn window(&self, run: &mut Run<'_>, mel: &[f32], mask: &StnoMask) -> Result<Vec<f32>> {
    let (gpu, on, a) = match run {
      Run::Gpu(gpu, on, a) => (gpu, on, &mut **a),
      Run::Cpu(on, cache) => {
        let enc = encode_cpu(on, mel, mask);
        let c = cache.insert(on.decoder.cache(&enc, FRAMES));
        return Ok(on.decoder.step(c, self.sot, 0, None, true));
      }
    };
    let Arena { enc, stno, dec, ids, read, window, .. } = a;
    gpu.write(&enc.mel, mel);
    gpu.write(stno, mask.as_slice());
    gpu.write(ids, &[f32::from_bits(self.sot as u32)]);
    gpu.run(window, &dec.logits, read, on.decoder.vocab, |p| {
      record_encoder_gpu(p, on, enc, stno, FRAMES);
      on.decoder.record_cross(p, dec, &enc.t.y, &enc.t.h, FRAMES);
      on.decoder.record_step(
        p,
        dec,
        StepArgs { token: (ids, 0), pos: 0, frames: FRAMES, rope: None, logits: true },
      );
    })
  }

  fn steps(run: &mut Run<'_>, tokens: &[usize], pos: usize) -> Result<Vec<f32>> {
    let (gpu, on, a) = match run {
      Run::Gpu(gpu, on, a) => (gpu, on, &mut **a),
      Run::Cpu(on, cache) => {
        let c = cache.as_mut().expect("a window before its steps");
        let mut logits = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
          logits = on.decoder.step(c, token, pos + i, None, true);
        }
        return Ok(logits);
      }
    };
    let Arena { dec, ids, read, steps, next, .. } = a;
    let record = |steps: &mut Groups, pos: usize, n: usize| {
      gpu.record(steps, &dec.logits, read, on.decoder.vocab, |p| {
        for i in 0..n {
          on.decoder.record_step(
            p,
            dec,
            StepArgs { token: (ids, i), pos: pos + i, frames: FRAMES, rope: None, logits: true },
          );
        }
      })
    };
    let r = match next.take() {
      Some((at, r)) if at == pos && tokens.len() == 1 => r,
      _ => record(steps, pos, tokens.len()),
    };
    let bits: Vec<f32> = tokens.iter().map(|&t| f32::from_bits(t as u32)).collect();
    gpu.write(ids, &bits);
    let after = pos + tokens.len();
    gpu.finish(r, || {
      if after < on.decoder.context {
        *next = Some((after, record(steps, after, 1)));
      }
    })
  }
}

fn record_encoder_gpu(p: &mut Pass, on: &OnGpu, b: &encoder::Buffers, stno: &Buffer, t: usize) {
  let enc = &on.encoder;
  let (d, heads, hd, mels) =
    (enc.blocks.cfg.d, enc.blocks.cfg.heads, enc.blocks.cfg.head_dim(), enc.cfg.mels);
  let a = &b.t;
  p.copy_rows(&enc.pos_buf, &a.x, &[(0, 0, t)], d);
  p.im2col(&b.mel, &a.qkv, 2 * t, mels, [3, 1, 1]);
  p.gemm(&a.qkv, &enc.conv0, &a.h, 2 * t, Epilogue::Gelu);
  p.im2col(&a.h, &a.qkv, 2 * t, d, [3, 2, 1]);
  if let Some(init) = &on.initial_fddt {
    p.gemm(&a.qkv, &enc.conv1, &a.y, t, Epilogue::Gelu);
    p.fddt(&a.y, &init.w, &init.b, stno, t, d);
    p.add_inplace(&a.x, &a.y, t, d);
  } else {
    p.gemm(&a.qkv, &enc.conv1, &a.x, t, Epilogue::GeluResidual);
  }
  p.layers_range(enc.blocks.blocks.len(), |p, i| {
    if let Some(f) = on.fddts.get(i) {
      p.fddt(&a.x, &f.w, &f.b, stno, t, d);
    }
    let k = &enc.blocks.blocks[i];
    p.layer_norm(&a.x, &k.norm_attn, &a.y, t, d, None);
    p.gemm(&a.y, &k.qkv, &a.qkv, t, Epilogue::Bias);
    p.attention(
      &a.qkv,
      Pass::attention_packed(),
      &a.s,
      &a.y,
      AttentionArgs { t, heads, head_dim: hd },
    );
    p.gemm(&a.y, &k.out, &a.x, t, Epilogue::Residual(1.0));
    p.layer_norm(&a.x, &k.norm_ffn, &a.y, t, d, None);
    p.gemm(&a.y, &k.fc1, &a.h, t, Epilogue::Gelu);
    p.gemm(&a.h, &k.fc2, &a.x, t, Epilogue::Residual(1.0));
    &a.x
  });
  p.layer_norm(&a.x, &enc.blocks.norm, &a.y, t, d, None);
}

fn encode_cpu(on: &OnCpu, mel: &[f32], mask: &StnoMask) -> Vec<f32> {
  let enc = &on.encoder;
  let (t, d, mels, heads) = (enc.cfg.frames, enc.blocks.cfg.d, enc.cfg.mels, enc.blocks.cfg.heads);
  let mut h = vec![0.0f32; 2 * t * d];
  cpu_gemm(&cpu_im2col(mel, 2 * t, mels, [3, 1, 1]), &enc.conv0, &mut h, 2 * t, Epilogue::Gelu);
  let mut x = enc.positions.clone();
  if let Some(init) = &on.initial_fddt {
    let mut conv_out = vec![0.0f32; t * d];
    cpu_gemm(&cpu_im2col(&h, 2 * t, d, [3, 2, 1]), &enc.conv1, &mut conv_out, t, Epilogue::Gelu);
    init.apply(&mut conv_out, mask, t, d);
    for (dst, src) in x.iter_mut().zip(&conv_out) {
      *dst += src;
    }
  } else {
    cpu_gemm(&cpu_im2col(&h, 2 * t, d, [3, 2, 1]), &enc.conv1, &mut x, t, Epilogue::GeluResidual);
  }
  let mut y = vec![0.0f32; t * d];
  let mut qkv = vec![0.0f32; t * 3 * d];
  let mut ff = vec![0.0f32; t * enc.blocks.cfg.d_ff];
  for (i, k) in enc.blocks.blocks.iter().enumerate() {
    if let Some(f) = on.fddts.get(i) {
      f.apply(&mut x, mask, t, d);
    }
    cpu_ln(&x, (&k.norm_attn.0, &k.norm_attn.1), &mut y, None);
    cpu_gemm(&y, &k.qkv, &mut qkv, t, Epilogue::Bias);
    cpu_attention(&qkv, 3 * d, &qkv[2 * d..], 3 * d, &mut y, t, heads);
    cpu_gemm(&y, &k.out, &mut x, t, Epilogue::Residual(1.0));
    cpu_ln(&x, (&k.norm_ffn.0, &k.norm_ffn.1), &mut y, None);
    cpu_gemm(&y, &k.fc1, &mut ff, t, Epilogue::Gelu);
    cpu_gemm(&ff, &k.fc2, &mut x, t, Epilogue::Residual(1.0));
  }
  cpu_ln(&x, (&enc.blocks.norm.0, &enc.blocks.norm.1), &mut y, None);
  y
}

#[cfg(test)]
mod tests {
  use std::path::Path;
  use std::time::Instant;

  use super::*;
  use crate::gguf::{TestValue, Type};

  fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
      assert!((x - y).abs() <= tol, "{label}[{i}]: {x} vs {y} (tol {tol})");
    }
  }

  #[test]
  fn stno_mask_matches_reference_formula_and_handles_three_way_overlap() {
    // 4 frames: silence, spk0 only, spk1+spk2 overlap (non-target), all 3 overlap.
    let activity =
      vec![vec![0.0, 1.0, 0.0, 1.0], vec![0.0, 0.0, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]];
    let mask = StnoMask::from_activity(&activity, 4, Some(0)).unwrap();
    assert_eq!(mask.channel(0), &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(mask.channel(1), &[0.0, 1.0, 0.0, 0.0]);
    assert_eq!(mask.channel(2), &[0.0, 0.0, 1.0, 0.0]);
    assert_eq!(mask.channel(3), &[0.0, 0.0, 0.0, 1.0]);

    // Soft probabilities still sum identically to 1.0 per frame.
    let soft = vec![vec![0.8, 0.2], vec![0.5, 0.4], vec![0.25, 0.5]];
    let m = StnoMask::from_activity(&soft, 2, Some(0)).unwrap();
    for f in 0..2 {
      let sum: f32 = (0..STNO_CHANNELS).map(|c| m.channel(c)[f]).sum();
      assert!((sum - 1.0).abs() < 1e-6, "frame {f} sum {sum}");
    }
    // Frame 0: p_t=0.8, anyone_else_silent=(1-0.5)*(1-0.25)=0.375
    assert_close(
      &[m.channel(0)[0], m.channel(1)[0], m.channel(2)[0], m.channel(3)[0]],
      &[0.2 * 0.375, 0.8 * 0.375, 0.2 * 0.625, 0.8 * 0.625],
      1e-6,
      "soft stno frame 0",
    );
  }

  #[test]
  fn stno_mask_from_turns_and_scored_turns_aligns_50hz_frames() {
    // Frame width is 20 ms: 0..40 -> [0, 2), 20..80 -> [1, 4).
    let turns =
      [Turn { speaker: 0, start_ms: 0, end_ms: 40 }, Turn { speaker: 1, start_ms: 20, end_ms: 80 }];
    let m = StnoMask::from_turns(&turns, 0, 0, 5).unwrap();
    // f0: T, f1: O, f2: N, f3: N, f4: S
    assert_eq!(m.channel(0), &[0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(m.channel(1), &[1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(m.channel(2), &[0.0, 0.0, 1.0, 1.0, 0.0]);
    assert_eq!(m.channel(3), &[0.0, 1.0, 0.0, 0.0, 0.0]);

    // Missing target speaker yields zero target channel and marks other speech as non-target.
    let absent = StnoMask::from_turns(&turns, 9, 0, 5).unwrap();
    assert_eq!(absent.channel(1), &[0.0; 5]);
    assert_eq!(absent.channel(2), &[1.0, 1.0, 1.0, 1.0, 0.0]);

    // Shifted window (start_ms = 20 ms -> frame 1 of original becomes frame 0).
    let shifted = StnoMask::from_turns(&turns, 0, 20, 4).unwrap();
    assert_eq!(shifted.channel(3), &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(shifted.channel(2), &[0.0, 1.0, 1.0, 0.0]);
    assert_eq!(shifted.channel(0), &[0.0, 0.0, 0.0, 1.0]);

    // ScoredTurn confidence weights feed the product formula directly.
    let scored = [
      ScoredTurn { turn: Turn { speaker: 0, start_ms: 0, end_ms: 40 }, confidence: Some(0.5) },
      ScoredTurn { turn: Turn { speaker: 1, start_ms: 20, end_ms: 60 }, confidence: Some(0.8) },
    ];
    let sm = StnoMask::from_scored_turns(&scored, 0, 0, 3).unwrap();
    assert_close(
      &[sm.channel(0)[1], sm.channel(1)[1], sm.channel(2)[1], sm.channel(3)[1]],
      &[0.1, 0.1, 0.4, 0.4],
      1e-6,
      "scored stno frame 1",
    );
  }

  #[test]
  fn stno_mask_window_slicing_and_silence_padding() {
    let turns =
      [Turn { speaker: 0, start_ms: 0, end_ms: 40 }, Turn { speaker: 1, start_ms: 40, end_ms: 80 }];
    let full = StnoMask::from_turns(&turns, 0, 0, 4).unwrap();
    // seek_mel_frame = 4 -> seek_vad = 2 (40 ms). Window of 4 frames pads frames 2..4 with silence.
    let win = full.slice_window(4, 4).unwrap();
    assert_eq!(win.frames(), 4);
    assert_eq!(win.channel(0), &[0.0, 0.0, 1.0, 1.0]);
    assert_eq!(win.channel(1), &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(win.channel(2), &[1.0, 1.0, 0.0, 0.0]);
    assert_eq!(win.channel(3), &[0.0, 0.0, 0.0, 0.0]);
    assert!(full.slice_window(3, 4).is_err());
    assert!(full.slice_window(0, 0).is_err());
  }

  #[test]
  fn stno_mask_rejects_invalid_inputs() {
    assert!(StnoMask::new(0, vec![]).is_err());
    assert!(StnoMask::new(2, vec![0.0; 7]).is_err());
    assert!(StnoMask::new(1, vec![-0.1, 0.0, 0.0, 0.0]).is_err());
    assert!(StnoMask::new(1, vec![f32::NAN, 0.0, 0.0, 0.0]).is_err());
    assert!(StnoMask::from_activity(&[vec![0.0; 2]], 3, Some(0)).is_err());
    assert!(StnoMask::from_activity(&[vec![0.0; 2]], 2, Some(1)).is_err());
    let bad_scored =
      [ScoredTurn { turn: Turn { speaker: 0, start_ms: 0, end_ms: 20 }, confidence: Some(1.5) }];
    assert!(StnoMask::from_scored_turns(&bad_scored, 0, 0, 2).is_err());
  }

  #[test]
  fn fddt_cpu_and_gpu_match_reference_formula() {
    let (t, d) = (5, 300);
    let mut w = vec![0.0f32; STNO_CHANNELS * d];
    let mut b = vec![0.0f32; STNO_CHANNELS * d];
    for ch in 0..STNO_CHANNELS {
      for c in 0..d {
        w[ch * d + c] = 0.25 + 0.1 * ch as f32 + (c % 7) as f32 * 0.03;
        b[ch * d + c] = -0.2 + 0.07 * ch as f32 + (c % 5) as f32 * 0.02;
      }
    }
    let mask = StnoMask::from_activity(
      &[vec![0.0, 1.0, 0.2, 1.0, 0.0], vec![0.0, 0.0, 0.6, 1.0, 0.8]],
      t,
      Some(0),
    )
    .unwrap();
    let x_init: Vec<f32> = (0..t * d).map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.1).collect();
    let pos: Vec<f32> = (0..t * d).map(|i| ((i * 13 % 19) as f32 - 9.0) * 0.05).collect();

    let fddt = FddtCpu { w: w.clone(), b: b.clone() };
    let mut cpu_out = x_init.clone();
    fddt.apply(&mut cpu_out, &mask, t, d);
    for (o, p) in cpu_out.iter_mut().zip(&pos) {
      *o += p;
    }

    // Independent reference calculation.
    let mut want = vec![0.0f32; t * d];
    for f in 0..t {
      for c in 0..d {
        let mut acc = 0.0f32;
        for ch in 0..STNO_CHANNELS {
          acc += mask.channel(ch)[f] * (x_init[f * d + c] * w[ch * d + c] + b[ch * d + c]);
        }
        want[f * d + c] = acc + pos[f * d + c];
      }
    }
    assert_close(&cpu_out, &want, 1e-5, "cpu fddt + pos");

    if let Ok(gpu) = Gpu::new(true, None) {
      let x_buf = gpu.buffer(t * d);
      gpu.write(&x_buf, &x_init);
      let p_buf = gpu.upload(&pos).unwrap();
      let w_buf = gpu.upload(&w).unwrap();
      let b_buf = gpu.upload(&b).unwrap();
      let m_buf = gpu.upload(mask.as_slice()).unwrap();
      let read = gpu.readback(t * d);
      let mut groups = Groups::new();
      let gpu_out = gpu
        .run(&mut groups, &x_buf, &read, t * d, |p| {
          p.fddt(&x_buf, &w_buf, &b_buf, &m_buf, t, d);
          p.add_inplace(&x_buf, &p_buf, t, d);
        })
        .unwrap();
      assert_close(&gpu_out, &want, 1e-5, "gpu fddt + add_inplace");
    }
  }

  #[test]
  fn eos_at_start_allows_early_exit_from_silence() {
    let ids =
      Ids { eot: 10, no_timestamps: 12, begin: 13, suppress: vec![11], begin_suppress: vec![] };
    let mut logits = vec![-5.0f32; 20];
    logits[ids.eot] = 4.0;
    logits[13] = 2.0; // <|0.00|>
    // Standard Whisper forbids EOT at position 0.
    let (std_out, _) =
      search::decode_with_options(&ids, 32, logits.clone(), 3, false, false, |_, _| {
        Ok(vec![10.0; 20])
      })
      .unwrap();
    assert!(!std_out.is_empty());
    // DiCoW's custom processor allows immediate EOT exit.
    let (dicow_out, _) = search::decode_with_options(&ids, 32, logits, 3, false, true, |_, _| {
      panic!("step should not run after immediate EOS");
    })
    .unwrap();
    assert!(dicow_out.is_empty());

    // Even when total timestamp probability mass beats EOS, DiCoW restores raw EOS score.
    let mut mass_logits = vec![-10.0f32; 20];
    mass_logits[ids.eot] = 1.0;
    for slot in &mut mass_logits[13..20] {
      *slot = 0.0; // 7 * exp(0) = 7 > exp(1) = 2.718
    }
    let (mass_out, _) =
      search::decode_with_options(&ids, 32, mass_logits, 3, false, true, |_, _| {
        panic!("raw EOS should still win after restoring EOS score");
      })
      .unwrap();
    assert!(mass_out.is_empty());
  }

  #[test]
  fn dicow_load_rejects_malformed_conditioning_metadata() {
    // Wrong architecture is rejected before anything else.
    let g = Gguf::with_meta(&[("general.architecture", TestValue::Str("whisper"))]);
    let Err(err) = DicowMeta::load(&g) else { panic!("expected wrong architecture error") };
    assert!(err.to_string().contains("dicow"), "{err}");

    // Missing Whisper/DiCoW metadata is rejected cleanly.
    let g_missing = Gguf::with_meta(&[("general.architecture", TestValue::Str("dicow"))]);
    assert!(DicowMeta::load(&g_missing).is_err());

    // Missing or invalid FDDT tensor shape / NaN values are rejected.
    let ok_f32: Vec<u8> = [1.0f32; 4 * 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let short_f32: Vec<u8> = [1.0f32; 3 * 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut nan_f32 = ok_f32.clone();
    nan_f32[..4].copy_from_slice(&f32::NAN.to_le_bytes());

    let bad_shape = Gguf::with_tensors(&[
      ("enc.initial_fddt.weight", &[8, 3], Type::F32, &short_f32),
      ("enc.initial_fddt.bias", &[8, 4], Type::F32, &ok_f32),
    ]);
    assert!(load_fddt_pair(&bad_shape, "enc.initial_fddt", 8).is_err());

    let bad_nan = Gguf::with_tensors(&[
      ("enc.initial_fddt.weight", &[8, 4], Type::F32, &nan_f32),
      ("enc.initial_fddt.bias", &[8, 4], Type::F32, &ok_f32),
    ]);
    assert!(
      load_fddt_pair(&bad_nan, "enc.initial_fddt", 8)
        .unwrap_err()
        .to_string()
        .contains("non-finite")
    );

    let ok = Gguf::with_tensors(&[
      ("enc.initial_fddt.weight", &[8, 4], Type::F32, &ok_f32),
      ("enc.initial_fddt.bias", &[8, 4], Type::F32, &ok_f32),
    ]);
    assert!(load_fddt_pair(&ok, "enc.initial_fddt", 8).is_ok());

    // Reject a real converted GGUF with corrupted conditioning metadata (e.g. wrong channels,
    // wrong frame rate, or fddt_layers > encoder layers).
    let raw_kv = |key: &str, ty: u32, payload: &[u8]| -> Vec<u8> {
      let mut out = Vec::new();
      out.extend_from_slice(&(key.len() as u64).to_le_bytes());
      out.extend_from_slice(key.as_bytes());
      out.extend_from_slice(&ty.to_le_bytes());
      out.extend_from_slice(payload);
      out
    };
    let mut bytes = Vec::new();
    let entries = [
      raw_kv("general.architecture", 8, &{
        let mut s = (5u64).to_le_bytes().to_vec();
        s.extend_from_slice(b"dicow");
        s
      }),
      raw_kv("stt.dicow.use_fddt", 7, &[1]),
      raw_kv("stt.dicow.use_pre_pos_fddt", 7, &[1]),
      raw_kv("stt.dicow.fddt_is_diagonal", 7, &[1]),
      raw_kv("stt.dicow.fddt_bias_only", 7, &[0]),
      raw_kv("stt.dicow.fddt_channels", 4, &3u32.to_le_bytes()),
      raw_kv("stt.dicow.frame_rate_hz", 4, &50u32.to_le_bytes()),
      raw_kv("stt.dicow.fddt_layers", 4, &1u32.to_le_bytes()),
      raw_kv("stt.dicow.allow_eos_at_start", 7, &[1]),
    ];
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for e in entries {
      bytes.extend_from_slice(&e);
    }
    let tmp = std::env::temp_dir().join(format!("wavo-dicow-bad-{}.gguf", std::process::id()));
    std::fs::write(&tmp, &bytes).unwrap();
    let parsed = Gguf::open(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let g_bad = parsed.expect("minimal gguf header parses");
    assert!(DicowMeta::load(&g_bad).is_err());
  }

  /// Reads `/tmp/dicow_verify/dicow-v3-3-Q8_0.gguf` and `/tmp/dicow_verify/cases/` (generated by
  /// the local verification script) and prints transcripts, encoder parity, load time, latency,
  /// and VmHWM.
  #[test]
  #[ignore]
  fn dicow_real_weights_verify() {
    let gguf_path = Path::new(
      &std::env::var("DICOW_GGUF")
        .unwrap_or_else(|_| "/tmp/dicow_verify/dicow-v3-3-Q8_0.gguf".into()),
    )
    .to_path_buf();
    let cases_dir =
      Path::new(&std::env::var("DICOW_CASES").unwrap_or_else(|_| "/tmp/dicow_verify/cases".into()))
        .to_path_buf();
    let target = match std::env::var("DICOW_BACKEND").as_deref() {
      Ok("cpu") => Target::Cpu,
      _ => Target::Gpu(None),
    };

    let t_load = Instant::now();
    let gguf = Gguf::open(&gguf_path).expect("open dicow gguf");
    let model = DiCoW::load(&gguf, target).expect("load dicow");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!("loaded {} on {:?} in {load_ms:.1} ms", gguf_path.display(), model.backend.device());

    let manifest = std::fs::read_to_string(cases_dir.join("manifest.txt")).expect("read manifest");
    let en = model.language_index("en");
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
      let mut parts = line.split('\t');
      let name = parts.next().expect("case name");
      let wav_file = parts.next().expect("wav file");
      let mask_file = parts.next().expect("mask file");
      let frames: usize = parts.next().expect("frames").parse().expect("parse frames");
      let pcm_bytes = std::fs::read(cases_dir.join(wav_file)).expect("read f32 pcm");
      let pcm: Vec<f32> =
        pcm_bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
      let mask_bytes = std::fs::read(cases_dir.join(mask_file)).expect("read f32 mask");
      let mask_data: Vec<f32> =
        mask_bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
      let mask = StnoMask::new(frames, mask_data).expect("valid mask");

      let enc_ref_path = cases_dir.join(format!("{name}.enc.f32"));
      if enc_ref_path.exists() {
        let enc_got = model.encode_window(&pcm, &mask).expect("encode window");
        let ref_bytes = std::fs::read(&enc_ref_path).expect("read enc ref");
        let enc_ref: Vec<f32> =
          ref_bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        let mut max_abs = 0.0f32;
        let mut sum_sq = 0.0f64;
        for (&a, &b) in enc_got.iter().zip(&enc_ref) {
          let d = (a - b).abs();
          max_abs = max_abs.max(d);
          sum_sq += (d as f64) * (d as f64);
        }
        let rmse = (sum_sq / enc_got.len() as f64).sqrt();
        println!("case={name} enc_diff max_abs={max_abs:.5} rmse={rmse:.6}");
      }

      let t0 = Instant::now();
      let (tr, _) = model.transcribe(&pcm, &mask, en).expect("transcribe");
      let ms = t0.elapsed().as_secs_f64() * 1000.0;
      println!("case={name} infer_ms={ms:.1} text={:?}", tr.text);
      if name == "clean_jfk" {
        let turns = [Turn { speaker: 0, start_ms: 0, end_ms: (pcm.len() * 1000 / 16_000) as u32 }];
        let (tr_turns, _) =
          model.transcribe_speaker(&pcm, &turns, 0, en).expect("transcribe_speaker");
        assert_eq!(
          tr_turns.text, tr.text,
          "transcribe_speaker must match explicit mask on clean_jfk"
        );
      }
    }

    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
      for line in status.lines() {
        if line.starts_with("VmHWM:") || line.starts_with("VmRSS:") {
          println!("{line}");
        }
      }
    }
  }
}
