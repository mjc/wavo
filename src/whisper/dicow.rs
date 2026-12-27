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

#[cfg(test)]
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

#[cfg(test)]
use super::SAMPLES;
use super::cpu::Encoder as CpuEncoder;
use super::encoder::{self, Encoder};
use super::frontend::Frontend;
use super::search::{self, Ids};
use super::tokenizer::{self, Tokenizer};
use super::{FRAMES, LOGPROB, NO_SPEECH};
use crate::ane::{Compute, Target};
use crate::cpu::gemm::gemm as cpu_gemm;
use crate::cpu::ops::{attention as cpu_attention, im2col as cpu_im2col, layer_norm as cpu_ln};
use crate::cpu::transformer::{self as on_cpu, Cache};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{AttentionArgs, Buffer, Epilogue, Gpu, Groups, Pass, Recorded};
#[cfg(test)]
use crate::speakers::Turn;
#[cfg(test)]
use crate::speakers::uncertain::ScoredTurn;
use crate::transformer::{Decoder, StepArgs, Steps};
use crate::{Token, Transcript, text};

/// Number of STNO conditioning channels: `[silence, target, non_target, overlap]`.
pub(crate) const STNO_CHANNELS: usize = 4;
/// Encoder / STNO frame rate in Hz (20 ms per frame).
pub(crate) const FRAME_RATE_HZ: usize = 50;
/// Duration of one STNO / Whisper encoder frame in milliseconds.
#[cfg(test)]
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
  #[cfg(test)]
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
  #[cfg(test)]
  pub(crate) fn frames(&self) -> usize {
    self.frames
  }

  /// Slice of one channel (`0 = S, 1 = T, 2 = N, 3 = O`).
  #[cfg(test)]
  pub(crate) fn channel(&self, ch: usize) -> &[f32] {
    &self.data[ch * self.frames..(ch + 1) * self.frames]
  }

  /// Raw `[4][frames]` buffer.
  #[cfg(test)]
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
  #[cfg(test)]
  pub(crate) fn from_turns(
    turns: &[Turn],
    target_speaker: u32,
    start_ms: u32,
    frames: usize,
  ) -> Result<Self> {
    Self::from_turn_iter(turns.iter().map(|&turn| (turn, 1.0)), target_speaker, start_ms, frames)
  }

  /// Builds an STNO mask from `ScoredTurn` intervals, using `confidence.unwrap_or(1.0)` as soft
  /// frame activity (taking the max across overlapping turns of the same speaker).
  #[cfg(test)]
  pub(crate) fn from_scored_turns(
    turns: &[ScoredTurn],
    target_speaker: u32,
    start_ms: u32,
    frames: usize,
  ) -> Result<Self> {
    Self::from_turn_iter(
      turns.iter().map(|st| (st.turn, st.confidence.unwrap_or(1.0))),
      target_speaker,
      start_ms,
      frames,
    )
  }

  #[cfg(test)]
  fn from_turn_iter(
    turns: impl Iterator<Item = (Turn, f32)>,
    target_speaker: u32,
    start_ms: u32,
    frames: usize,
  ) -> Result<Self> {
    if frames == 0 {
      bail!("stno mask has 0 frames");
    }
    let mut by_speaker: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    let base_f = start_ms as f64 / FRAME_MS;
    for (t, conf) in turns {
      if t.end_ms <= t.start_ms {
        continue;
      }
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
  #[cfg(test)]
  pub(crate) fn slice_window(&self, seek_mel_frame: usize, window_frames: usize) -> Result<Self> {
    let mut data = vec![0.0f32; STNO_CHANNELS * window_frames];
    self.slice_window_into(seek_mel_frame, window_frames, &mut data)?;
    Ok(Self { frames: window_frames, data })
  }

  /// Writes the sliced window into `dst` (`4 * window_frames` floats), padding trailing frames with
  /// silence (`S = 1.0`).
  pub(crate) fn slice_window_into(
    &self,
    seek_mel_frame: usize,
    window_frames: usize,
    dst: &mut [f32],
  ) -> Result<()> {
    let seek_vad = Self::validate_window(seek_mel_frame, window_frames)?;
    let expected = STNO_CHANNELS * window_frames;
    if dst.len() != expected {
      bail!("stno window buffer has {} values, expected {expected}", dst.len());
    }
    let avail = self.frames.saturating_sub(seek_vad).min(window_frames);
    dst.fill(0.0);
    for ch in 0..STNO_CHANNELS {
      if avail > 0 {
        let src = &self.data[ch * self.frames + seek_vad..ch * self.frames + seek_vad + avail];
        dst[ch * window_frames..ch * window_frames + avail].copy_from_slice(src);
      }
    }
    if avail < window_frames {
      dst[avail..window_frames].fill(1.0);
    }
    Ok(())
  }

  /// Whether any frame in the mask has nonzero target or overlap activity (channels 1 or 3).
  pub(crate) fn has_target_activity(&self) -> bool {
    range_has_target_activity(&self.data, self.frames, 0, self.frames)
  }

  /// Whether any frame in the window starting at `seek_mel_frame` has nonzero target or overlap
  /// activity (channels 1 or 3).
  pub(crate) fn window_has_target_activity(
    &self,
    seek_mel_frame: usize,
    window_frames: usize,
  ) -> Result<bool> {
    let seek_vad = Self::validate_window(seek_mel_frame, window_frames)?;
    let avail = self.frames.saturating_sub(seek_vad).min(window_frames);
    if avail == 0 {
      return Ok(false);
    }
    Ok(range_has_target_activity(&self.data, self.frames, seek_vad, avail))
  }

  fn validate_window(seek_mel_frame: usize, window_frames: usize) -> Result<usize> {
    if !seek_mel_frame.is_multiple_of(2) {
      bail!("seek mel frame {seek_mel_frame} must be even for 50 Hz STNO alignment");
    }
    if window_frames == 0 {
      bail!("window_frames must be nonzero");
    }
    Ok(seek_mel_frame / 2)
  }
}

/// Diagonal FDDT weights and biases in `[4][d]` layout (`[silence, target, non_target, overlap]`).
struct FddtCpu {
  w: Vec<f32>,
  b: Vec<f32>,
}

impl FddtCpu {
  #[cfg(test)]
  fn apply(&self, x: &mut [f32], mask: &StnoMask, t: usize, d: usize) {
    apply_fddt_slice(self, x, mask.as_slice(), t, d);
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
  conv1_cache: Option<Buffer>,
  stno: Buffer,
  dec: Steps,
  ids: Buffer,
  read: Buffer,
  #[cfg(test)]
  enc_read: Option<Buffer>,
  #[cfg(test)]
  chunk: Vec<f32>,
  win_mask: Vec<f32>,
  window: Groups,
  steps: Groups,
  next: Option<(usize, Recorded)>,
}

enum Conv1Mode {
  Uncached,
  Store,
  Reuse,
}

impl DiCoW {
  pub(crate) fn load(g: &Gguf, target: Target) -> Result<Self> {
    let meta = DicowMeta::load(g)?;
    let m = meta.whisper;
    let d = m.enc.d;
    let cfg = || encoder::Config { mels: m.mels, frames: FRAMES };
    let gpu = |gpu: &Gpu| {
      let load_one = |name: &str| {
        let (w, b) = load_fddt_pair(g, name, d)?;
        Ok::<_, crate::Error>(FddtGpu { w: gpu.upload(&w)?, b: gpu.upload(&b)? })
      };
      let ((encoder, enc), (decoder, dec), (initial_fddt, fddts)) = std::thread::scope(|s| {
        let enc_task = s.spawn(|| {
          let encoder = Encoder::load(gpu, g, cfg(), m.enc)?;
          let enc = encoder.buffers(gpu);
          Ok::<_, crate::Error>((encoder, enc))
        });
        let fddt_task = s.spawn(|| {
          let initial_fddt =
            meta.use_pre_pos_fddt.then(|| load_one("enc.initial_fddt")).transpose()?;
          let fddts = (0..meta.fddt_layers)
            .map(|i| load_one(&format!("enc.blocks.{i}.fddt")))
            .collect::<Result<Vec<_>>>()?;
          Ok::<_, crate::Error>((initial_fddt, fddts))
        });
        let decoder = Decoder::load(gpu, g, m.dec, m.vocab, m.context)?;
        let dec = decoder.steps(gpu, FRAMES);
        fn join<T>(h: std::thread::ScopedJoinHandle<'_, Result<T>>) -> Result<T> {
          match h.join() {
            Ok(r) => r,
            Err(p) => std::panic::resume_unwind(p),
          }
        }
        Ok::<_, crate::Error>((join(enc_task)?, (decoder, dec), join(fddt_task)?))
      })?;
      let arena = Arena {
        enc,
        conv1_cache: None,
        stno: gpu.buffer(STNO_CHANNELS * FRAMES),
        dec,
        ids: gpu.buffer(2),
        read: gpu.readback(m.vocab),
        #[cfg(test)]
        enc_read: None,
        #[cfg(test)]
        chunk: vec![0.0; 2 * FRAMES * m.mels],
        win_mask: vec![0.0; STNO_CHANNELS * FRAMES],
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
  /// Windows with zero target and zero overlap activity are skipped without running the encoder or
  /// decoder.
  #[cfg(test)]
  pub(crate) fn transcribe(
    &self,
    pcm: &[f32],
    mask: &StnoMask,
    language: Option<usize>,
  ) -> Result<(Transcript, Option<usize>)> {
    let (mut transcripts, lang) =
      self.transcribe_speakers(pcm, std::slice::from_ref(mask), language)?;
    Ok((transcripts.pop().unwrap_or_default(), lang))
  }

  /// Transcribes `pcm` for multiple target-speaker STNO masks, computing log-mel features once and
  /// sharing the mask-independent convolutional stem (`conv0 + conv1`) across speakers aligned on
  /// the same 30 s window.
  pub(crate) fn transcribe_speakers(
    &self,
    pcm: &[f32],
    masks: &[StnoMask],
    language: Option<usize>,
  ) -> Result<(Vec<Transcript>, Option<usize>)> {
    if masks.is_empty() {
      return Ok((Vec::new(), language));
    }
    if !masks.iter().any(StnoMask::has_target_activity) {
      let empty = (0..masks.len()).map(|_| Transcript::default()).collect();
      return Ok((empty, language));
    }
    let (mels, window) = (self.mels, 2 * FRAMES);
    let mel = self.frontend.compute(pcm);
    let total = mel.len() / mels;
    struct State<'a> {
      mask: &'a StnoMask,
      seek: usize,
      language: Option<usize>,
      text: Vec<u8>,
      tokens: Vec<Token>,
    }
    let mut states: Vec<State<'_>> = masks
      .iter()
      .map(|mask| State { mask, seek: 0, language, text: Vec::new(), tokens: Vec::new() })
      .collect();
    let mut a = self.lock();
    let mut cpu_conv1_cache = Vec::new();
    let mut win_mask_buf = vec![0.0f32; STNO_CHANNELS * FRAMES];
    let mut chunk_buf = vec![0.0f32; window * mels];
    let mut active_indices = Vec::with_capacity(states.len());
    let mut window_text = Vec::new();
    let mut text_ids = Vec::new();
    let mut text_positions = Vec::new();
    loop {
      let mut min_seek = usize::MAX;
      for st in &mut states {
        while st.seek < total && !st.mask.window_has_target_activity(st.seek, FRAMES)? {
          st.seek += (total - st.seek).min(window);
        }
        if st.seek < total {
          min_seek = min_seek.min(st.seek);
        }
      }
      if min_seek == usize::MAX {
        break;
      }
      active_indices.clear();
      for (idx, st) in states.iter().enumerate() {
        if st.seek == min_seek {
          active_indices.push(idx);
        }
      }
      let frames = (total - min_seek).min(window);
      let chunk = window_mel_slice(&mel, mels, window, min_seek, frames, &mut chunk_buf);
      let shared = active_indices.len() > 1;
      for (pos_in_group, &idx) in active_indices.iter().enumerate() {
        let conv1_mode = if !shared {
          Conv1Mode::Uncached
        } else if pos_in_group == 0 {
          Conv1Mode::Store
        } else {
          Conv1Mode::Reuse
        };
        let st = &mut states[idx];
        let (win_mask, mask_slice) = match &mut a {
          Run::Gpu(_, _, arena) => {
            st.mask.slice_window_into(min_seek, FRAMES, &mut arena.win_mask)?;
            (&[][..], &arena.win_mask[..])
          }
          Run::Cpu(_, _) => {
            st.mask.slice_window_into(min_seek, FRAMES, &mut win_mask_buf)?;
            (&win_mask_buf[..], &win_mask_buf[..])
          }
        };
        let allow_eos = allow_eos_for_window(self.allow_eos_at_start, mask_slice, FRAMES);
        let sot = self.window_cached(&mut a, chunk, win_mask, conv1_mode, &mut cpu_conv1_cache)?;
        let no_speech = search::probability(&sot, self.no_speech);
        let prompt = if !self.languages.is_empty() {
          let i = *st.language.get_or_insert_with(|| self.best_language(&sot));
          [self.sot, self.languages[i], self.transcribe]
        } else {
          [self.sot, 0, 0]
        };
        let prompt_len = if self.languages.is_empty() { 1 } else { 3 };
        let logits =
          if prompt_len > 1 { Self::steps(&mut a, &prompt[1..prompt_len], 1)? } else { sot };
        let (mut generated, logprob) = search::decode_with_options(
          &self.ids,
          self.context,
          logits,
          prompt_len,
          no_speech > NO_SPEECH,
          allow_eos,
          |token, pos| Self::steps(&mut a, &[token], pos),
        )?;
        if no_speech > NO_SPEECH && logprob < LOGPROB {
          st.seek += frames;
          continue;
        }
        let trimmed =
          trim_repeat_loop(&mut generated, self.ids.eot, &mut text_ids, &mut text_positions);
        let (mut segments, advance) = search::retrieve(&self.ids, &generated, frames);
        let step = if trimmed || advance == 0 { frames } else { advance };
        if (trimmed || advance == 0 || min_seek + step >= total)
          && let Some(tail) = trailing_unclosed_segment(&self.ids, &generated)
        {
          segments.push(tail);
        }
        collect_segments(
          &self.tok,
          &segments,
          min_seek,
          &mut st.text,
          &mut st.tokens,
          &mut window_text,
        );
        st.seek += step;
      }
    }
    let resolved_lang = language.or_else(|| states.iter().find_map(|s| s.language));
    let transcripts = states
      .into_iter()
      .map(|st| {
        let text = tokenizer::trim(&String::from_utf8_lossy(&st.text)).to_string();
        Transcript { text, tokens: st.tokens, language: None, ..Default::default() }
      })
      .collect();
    Ok((transcripts, resolved_lang))
  }

  /// Convenience wrapper constructing a binary STNO mask from `turns` for `target_speaker`.
  #[cfg(test)]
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
  #[cfg(test)]
  pub(crate) fn encode_window(&self, pcm: &[f32], mask: &StnoMask) -> Result<Vec<f32>> {
    let (mels, window) = (self.mels, 2 * FRAMES);
    let mel = self.frontend.compute(&pcm[..pcm.len().min(SAMPLES)]);
    let frames = (mel.len() / mels).min(window);
    let mut run = self.lock();
    match &mut run {
      Run::Cpu(on, _) => {
        let mut chunk_buf = vec![0.0f32; window * mels];
        let chunk = window_mel_slice(&mel, mels, window, 0, frames, &mut chunk_buf);
        let win_mask = mask.slice_window(0, FRAMES)?;
        let mut conv1_cache = Vec::new();
        Ok(encode_cpu(on, chunk, win_mask.as_slice(), Conv1Mode::Uncached, &mut conv1_cache))
      }
      Run::Gpu(gpu, on, a) => {
        let Arena { enc, stno, enc_read, chunk, win_mask, window: win_groups, .. } = &mut **a;
        let d = on.encoder.blocks.cfg.d;
        let read = enc_read.get_or_insert_with(|| gpu.readback(FRAMES * d));
        let mel_slice = window_mel_slice(&mel, mels, window, 0, frames, chunk);
        mask.slice_window_into(0, FRAMES, win_mask)?;
        gpu.write(&enc.mel, mel_slice);
        gpu.write(stno, win_mask);
        gpu.run(win_groups, &enc.t.y, read, FRAMES * d, |p| {
          record_encoder_gpu(p, on, enc, stno, None, FRAMES);
        })
      }
    }
  }

  /// Returns the language index for a language code (e.g. `"en"`), if present.
  pub(crate) fn language_index(&self, code: &str) -> Option<usize> {
    let target = format!("<|{code}|>");
    self.languages.iter().position(|&id| self.tok.bytes(id) == target.as_bytes())
  }

  fn best_language(&self, sot: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_logit = sot[self.languages[0]];
    for (i, &id) in self.languages.iter().enumerate().skip(1) {
      let logit = sot[id];
      if logit > best_logit {
        best_logit = logit;
        best_idx = i;
      }
    }
    best_idx
  }

  fn window_cached(
    &self,
    run: &mut Run<'_>,
    mel: &[f32],
    cpu_mask: &[f32],
    conv1_mode: Conv1Mode,
    cpu_conv1_cache: &mut Vec<f32>,
  ) -> Result<Vec<f32>> {
    let (gpu, on, a) = match run {
      Run::Gpu(gpu, on, a) => (gpu, on, &mut **a),
      Run::Cpu(on, cache) => {
        let enc = encode_cpu(on, mel, cpu_mask, conv1_mode, cpu_conv1_cache);
        let c = cache.insert(on.decoder.cache(&enc, FRAMES));
        return Ok(on.decoder.step(c, self.sot, 0, None, true));
      }
    };
    let Arena { enc, conv1_cache, stno, dec, ids, read, win_mask, window, next, .. } = a;
    *next = None;
    let cache = if on.initial_fddt.is_some() {
      match conv1_mode {
        Conv1Mode::Uncached => None,
        Conv1Mode::Store => {
          let buf = conv1_cache.get_or_insert_with(|| gpu.buffer(FRAMES * on.encoder.blocks.cfg.d));
          Some((&*buf, false))
        }
        Conv1Mode::Reuse => conv1_cache.as_ref().map(|buf| (buf, true)),
      }
    } else {
      None
    };
    if !matches!(cache, Some((_, true))) {
      gpu.write(&enc.mel, mel);
    }
    gpu.write(stno, win_mask);
    gpu.write(ids, &[f32::from_bits(self.sot as u32)]);
    gpu.run(window, &dec.logits, read, on.decoder.vocab, |p| {
      record_encoder_gpu(p, on, enc, stno, cache, FRAMES);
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
          let emit_logits = i + 1 == tokens.len();
          logits = on.decoder.step(c, token, pos + i, None, emit_logits);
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
            StepArgs {
              token: (ids, i),
              pos: pos + i,
              frames: FRAMES,
              rope: None,
              logits: i + 1 == n,
            },
          );
        }
      })
    };
    let r = match next.take() {
      Some((at, r)) if at == pos && tokens.len() == 1 => r,
      _ => record(steps, pos, tokens.len()),
    };
    debug_assert!(tokens.len() <= 2, "dicow steps supports at most 2 prompt tokens");
    let mut bits = [0.0f32; 2];
    for (slot, &t) in bits.iter_mut().zip(tokens) {
      *slot = f32::from_bits(t as u32);
    }
    gpu.write(ids, &bits[..tokens.len()]);
    let after = pos + tokens.len();
    gpu.finish(r, || {
      if after < on.decoder.context {
        *next = Some((after, record(steps, after, 1)));
      }
    })
  }
}

fn range_has_target_activity(data: &[f32], frames: usize, start: usize, len: usize) -> bool {
  debug_assert_eq!(data.len(), STNO_CHANNELS * frames);
  debug_assert!(start.saturating_add(len) <= frames);
  let active =
    |ch: usize| data[ch * frames + start..ch * frames + start + len].iter().any(|&v| v > 0.0);
  active(1) || active(3)
}

/// Whether step-0 EOT is permitted for a sliced `[4][frames]` STNO window.
/// Disables early EOT when target (channel 1) or overlap (channel 3) is active so late-entering
/// target speakers are not dropped at step 0.
fn allow_eos_for_window(model_allows: bool, win_mask: &[f32], frames: usize) -> bool {
  model_allows && !range_has_target_activity(win_mask, frames, 0, frames)
}

/// Appends one window's decoded text bytes to `out`, trimming leading/trailing ASCII whitespace
/// and inserting a single ASCII space between non-empty segments.
fn append_window_bytes(out: &mut Vec<u8>, chunk: &[u8]) {
  let trimmed = chunk.trim_ascii();
  if trimmed.is_empty() {
    return;
  }
  if !out.is_empty() && !out.last().is_some_and(u8::is_ascii_whitespace) {
    out.push(b' ');
  }
  out.extend_from_slice(trimmed);
}

/// Appends non-empty segments' decoded text (with normalized spacing between segments) and
/// verbatim tokens to `text_out` and `tokens_out`, reusing `scratch` to avoid per-window byte
/// buffers.
fn collect_segments(
  tok: &Tokenizer,
  segments: &[search::Segment],
  min_seek: usize,
  text_out: &mut Vec<u8>,
  tokens_out: &mut Vec<Token>,
  scratch: &mut Vec<u8>,
) {
  for s in segments {
    let pieces = text::pieces(|id| tok.bytes(id), &s.text);
    if pieces.iter().all(|p| tokenizer::trim(p).is_empty()) {
      continue;
    }
    scratch.clear();
    for p in &pieces {
      scratch.extend_from_slice(p.as_bytes());
    }
    append_window_bytes(text_out, scratch);
    let start_ms = (min_seek * 10 + s.start * 20) as u32;
    let token = |(&id, piece): (&usize, String)| Token { id: id as u32, piece, start_ms };
    tokens_out.extend(s.text.iter().zip(pieces).map(token));
  }
}

/// Returns the trailing unclosed segment after the last adjacent timestamp pair in `generated`,
/// matching what [`search::retrieve`] omits when a window does not end in a closing timestamp.
fn trailing_unclosed_segment(ids: &Ids, generated: &[usize]) -> Option<search::Segment> {
  let n = generated.len();
  let ts = |i: usize| generated[i] >= ids.begin;
  let last_pair = (0..n.saturating_sub(1)).rev().find(|&i| ts(i) && ts(i + 1))?;
  // A single closing timestamp at the end means `search::retrieve` already included this segment.
  let single = n >= 2 && !ts(n - 2) && ts(n - 1);
  if single {
    return None;
  }
  let text: Vec<usize> =
    generated[last_pair + 2..].iter().copied().filter(|&id| id < ids.eot).collect();
  if text.is_empty() {
    return None;
  }
  Some(search::Segment { start: generated[last_pair + 1] - ids.begin, text })
}

/// Trims a repeating tail of text tokens (ignoring timestamps and special tokens `>= eot`) in
/// `generated`, reusing [`crate::qwen3`]'s repetition guard at [`crate::qwen3::TRIM`].
/// Returns `true` if a repetition loop was trimmed.
fn trim_repeat_loop(
  generated: &mut Vec<usize>,
  eot: usize,
  text_ids: &mut Vec<usize>,
  text_positions: &mut Vec<usize>,
) -> bool {
  text_ids.clear();
  text_positions.clear();
  for (i, &id) in generated.iter().enumerate() {
    if id < eot {
      text_ids.push(id);
      text_positions.push(i);
    }
  }
  let Some(block) = crate::qwen3::repeating(text_ids, crate::qwen3::TRIM) else {
    return false;
  };
  let keep = crate::qwen3::trim(text_ids, block);
  generated.truncate(text_positions[keep - 1] + 1);
  true
}

fn window_mel_slice<'a>(
  mel: &'a [f32],
  mels: usize,
  window: usize,
  seek: usize,
  frames: usize,
  scratch: &'a mut [f32],
) -> &'a [f32] {
  let start = seek * mels;
  let len = frames * mels;
  if frames == window {
    &mel[start..start + len]
  } else {
    scratch[..len].copy_from_slice(&mel[start..start + len]);
    scratch[len..window * mels].fill(0.0);
    &scratch[..window * mels]
  }
}

fn record_encoder_gpu(
  p: &mut Pass,
  on: &OnGpu,
  b: &encoder::Buffers,
  stno: &Buffer,
  conv1_cache: Option<(&Buffer, bool)>,
  t: usize,
) {
  let enc = &on.encoder;
  let (d, heads, hd, mels) =
    (enc.blocks.cfg.d, enc.blocks.cfg.heads, enc.blocks.cfg.head_dim(), enc.cfg.mels);
  let a = &b.t;
  p.copy_rows(&enc.pos_buf, &a.x, &[(0, 0, t)], d);
  if let Some((cache, true)) = conv1_cache {
    p.copy_rows(cache, &a.y, &[(0, 0, t)], d);
  } else {
    p.im2col(&b.mel, &a.qkv, 2 * t, mels, [3, 1, 1]);
    p.gemm(&a.qkv, &enc.conv0, &a.h, 2 * t, Epilogue::Gelu);
    p.im2col(&a.h, &a.qkv, 2 * t, d, [3, 2, 1]);
    if on.initial_fddt.is_some() {
      p.gemm(&a.qkv, &enc.conv1, &a.y, t, Epilogue::Gelu);
      if let Some((cache, false)) = conv1_cache {
        p.copy_rows(&a.y, cache, &[(0, 0, t)], d);
      }
    } else {
      p.gemm(&a.qkv, &enc.conv1, &a.x, t, Epilogue::GeluResidual);
    }
  }
  if let Some(init) = &on.initial_fddt {
    p.fddt(&a.y, &init.w, &init.b, stno, t, d);
    p.add_inplace(&a.x, &a.y, t, d);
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

fn apply_fddt_slice(fddt: &FddtCpu, x: &mut [f32], mask: &[f32], t: usize, d: usize) {
  let (m0, rest) = mask.split_at(t);
  let (m1, rest) = rest.split_at(t);
  let (m2, m3) = rest.split_at(t);
  for f in 0..t {
    let (s, tg, n, o) = (m0[f], m1[f], m2[f], m3[f]);
    let row = &mut x[f * d..(f + 1) * d];
    for (c, slot) in row.iter_mut().enumerate() {
      let v = *slot;
      *slot = s * (v * fddt.w[c] + fddt.b[c])
        + tg * (v * fddt.w[d + c] + fddt.b[d + c])
        + n * (v * fddt.w[2 * d + c] + fddt.b[2 * d + c])
        + o * (v * fddt.w[3 * d + c] + fddt.b[3 * d + c]);
    }
  }
}

fn encode_cpu(
  on: &OnCpu,
  mel: &[f32],
  mask: &[f32],
  conv1_mode: Conv1Mode,
  conv1_cache: &mut Vec<f32>,
) -> Vec<f32> {
  let enc = &on.encoder;
  let (t, d, mels, heads) = (enc.cfg.frames, enc.blocks.cfg.d, enc.cfg.mels, enc.blocks.cfg.heads);
  let mut x = enc.positions.clone();
  if let Some(init) = &on.initial_fddt {
    let mut conv_out = if matches!(conv1_mode, Conv1Mode::Reuse) {
      conv1_cache.clone()
    } else {
      let mut h = vec![0.0f32; 2 * t * d];
      cpu_gemm(&cpu_im2col(mel, 2 * t, mels, [3, 1, 1]), &enc.conv0, &mut h, 2 * t, Epilogue::Gelu);
      let mut out = vec![0.0f32; t * d];
      cpu_gemm(&cpu_im2col(&h, 2 * t, d, [3, 2, 1]), &enc.conv1, &mut out, t, Epilogue::Gelu);
      if matches!(conv1_mode, Conv1Mode::Store) {
        conv1_cache.clear();
        conv1_cache.extend_from_slice(&out);
      }
      out
    };
    apply_fddt_slice(init, &mut conv_out, mask, t, d);
    for (dst, src) in x.iter_mut().zip(&conv_out) {
      *dst += src;
    }
  } else {
    let mut h = vec![0.0f32; 2 * t * d];
    cpu_gemm(&cpu_im2col(mel, 2 * t, mels, [3, 1, 1]), &enc.conv0, &mut h, 2 * t, Epilogue::Gelu);
    cpu_gemm(&cpu_im2col(&h, 2 * t, d, [3, 2, 1]), &enc.conv1, &mut x, t, Epilogue::GeluResidual);
  }
  let mut y = vec![0.0f32; t * d];
  let mut qkv = vec![0.0f32; t * 3 * d];
  let mut ff = vec![0.0f32; t * enc.blocks.cfg.d_ff];
  for (i, k) in enc.blocks.blocks.iter().enumerate() {
    if let Some(f) = on.fddts.get(i) {
      apply_fddt_slice(f, &mut x, mask, t, d);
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

    let mut dst = vec![0.0; 7];
    assert!(full.slice_window_into(0, 4, &mut dst).is_err());
  }

  #[test]
  fn stno_mask_target_activity_checks_target_and_overlap_only() {
    let silence = StnoMask::from_turns(&[], 0, 0, 4).unwrap();
    assert!(!silence.has_target_activity());
    assert!(!silence.window_has_target_activity(0, 4).unwrap());

    // Non-target speech only: target and overlap remain zero.
    let non_target =
      StnoMask::from_turns(&[Turn { speaker: 1, start_ms: 0, end_ms: 80 }], 0, 0, 4).unwrap();
    assert!(!non_target.has_target_activity());
    assert!(!non_target.window_has_target_activity(0, 4).unwrap());

    // Soft overlap-only activity still counts as target activity.
    let soft_ovl = StnoMask::new(
      2,
      vec![
        0.9, 0.0, // S
        0.0, 0.0, // T
        0.1, 0.99, // N
        0.0, 0.01, // O
      ],
    )
    .unwrap();
    assert!(soft_ovl.has_target_activity());
    assert!(soft_ovl.window_has_target_activity(0, 2).unwrap());
    assert!(!soft_ovl.window_has_target_activity(4, 2).unwrap());

    // Target active only in window 1 (frame 2..4 -> seek mel frame 4).
    let turns = [Turn { speaker: 0, start_ms: 40, end_ms: 80 }];
    let win1 = StnoMask::from_turns(&turns, 0, 0, 4).unwrap();
    assert!(win1.has_target_activity());
    assert!(!win1.window_has_target_activity(0, 2).unwrap());
    assert!(win1.window_has_target_activity(4, 2).unwrap());
    assert!(!win1.window_has_target_activity(8, 2).unwrap());
    assert!(win1.window_has_target_activity(1, 2).is_err());
    assert!(win1.window_has_target_activity(0, 0).is_err());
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
  fn allow_eos_for_window_disables_early_eos_when_target_active() {
    let check = |mask: &StnoMask, when_model_allows: bool| {
      assert_eq!(allow_eos_for_window(true, mask.as_slice(), mask.frames()), when_model_allows);
      assert!(!allow_eos_for_window(false, mask.as_slice(), mask.frames()));
    };

    // Late-entering target speaker near the end of a window.
    let late_entry =
      StnoMask::from_turns(&[Turn { speaker: 0, start_ms: 140, end_ms: 200 }], 0, 0, 10).unwrap();
    check(&late_entry, false);

    // Overlap-only target activity (channel 3 > 0, channel 1 == 0).
    let overlap_only = StnoMask::new(
      2,
      vec![
        1.0, 0.0, // S
        0.0, 0.0, // T
        0.0, 0.0, // N
        0.0, 1.0, // O
      ],
    )
    .unwrap();
    check(&overlap_only, false);

    // Empty / silence and non-target-only windows keep the model setting.
    let silence = StnoMask::from_turns(&[], 0, 0, 4).unwrap();
    check(&silence, true);

    let non_target =
      StnoMask::from_turns(&[Turn { speaker: 1, start_ms: 0, end_ms: 80 }], 0, 0, 4).unwrap();
    check(&non_target, true);
  }

  #[test]
  fn append_window_bytes_normalizes_segment_boundaries() {
    let cases = [
      (b"hello".as_slice(), b"world".as_slice(), b"hello world".as_slice()),
      (b"hello".as_slice(), b" world".as_slice(), b"hello world".as_slice()),
      (b"hello ".as_slice(), b"world".as_slice(), b"hello world".as_slice()),
      (b"".as_slice(), b" world".as_slice(), b"world".as_slice()),
      (b"hello".as_slice(), b"".as_slice(), b"hello".as_slice()),
    ];
    for (initial, chunk, expected) in cases {
      let mut out = initial.to_vec();
      append_window_bytes(&mut out, chunk);
      assert_eq!(out, expected);
    }

    // Sequential appends never introduce double spaces or leading/trailing whitespace.
    let mut seq = Vec::new();
    append_window_bytes(&mut seq, b"  hello ");
    append_window_bytes(&mut seq, b"   ");
    append_window_bytes(&mut seq, b" world  ");
    assert_eq!(seq, b"hello world");
  }

  #[test]
  fn collect_segments_spaces_intra_window_segments_and_preserves_tokens() {
    let tok = Tokenizer::from_tokens(&["oh", "Ġmy", "Ġyes", "ĠĠ", "helloĠ", "Ġworld"]).unwrap();
    let segments = [
      search::Segment { start: 0, text: vec![0, 1] },
      search::Segment { start: 10, text: vec![3] },
      search::Segment { start: 20, text: vec![0, 2] },
      search::Segment { start: 30, text: vec![4] },
      search::Segment { start: 40, text: vec![5] },
    ];
    let mut text_out = Vec::new();
    let mut tokens_out = Vec::new();
    let mut scratch = Vec::new();
    collect_segments(&tok, &segments, 100, &mut text_out, &mut tokens_out, &mut scratch);
    assert_eq!(String::from_utf8(text_out).unwrap(), "oh my oh yes hello world");
    let got: Vec<(u32, &str, u32)> =
      tokens_out.iter().map(|t| (t.id, t.piece.as_str(), t.start_ms)).collect();
    assert_eq!(
      got,
      [
        (0, "oh", 1000),
        (1, " my", 1000),
        (0, "oh", 1400),
        (2, " yes", 1400),
        (4, "hello ", 1600),
        (5, " world", 1800),
      ]
    );
  }

  #[test]
  fn trailing_unclosed_segment_handles_open_and_closed_tails() {
    const T: usize = 13;
    let ids =
      Ids { eot: 10, no_timestamps: 12, begin: T, suppress: vec![], begin_suppress: vec![] };
    assert_eq!(trailing_unclosed_segment(&ids, &[]), None);
    assert_eq!(trailing_unclosed_segment(&ids, &[1, 2]), None);
    assert_eq!(trailing_unclosed_segment(&ids, &[T, 1, 2, T + 3]), None);
    assert_eq!(trailing_unclosed_segment(&ids, &[T, 1, T + 2, T + 2, 3, T + 5]), None);
    assert_eq!(trailing_unclosed_segment(&ids, &[T, 1, T + 2, T + 2]), None);
    assert_eq!(
      trailing_unclosed_segment(&ids, &[T, 1, T + 2, T + 2, 3, 4]),
      Some(search::Segment { start: 2, text: vec![3, 4] })
    );
    assert_eq!(
      trailing_unclosed_segment(&ids, &[T, T, 5]),
      Some(search::Segment { start: 0, text: vec![5] })
    );
  }

  #[test]
  fn trim_repeat_loop_trims_runaway_loops_and_keeps_short_repeats() {
    const EOT: usize = 50;
    const T: usize = 53;
    let ids =
      Ids { eot: EOT, no_timestamps: 52, begin: T, suppress: vec![], begin_suppress: vec![] };
    let mut text_ids = Vec::new();
    let mut text_positions = Vec::new();

    // Empty and normal non-repeating sequences stay intact.
    let mut empty = Vec::new();
    assert!(!trim_repeat_loop(&mut empty, EOT, &mut text_ids, &mut text_positions));
    let mut normal: Vec<usize> = [T].into_iter().chain(0..40).chain([T + 50]).collect();
    let normal_want = normal.clone();
    assert!(!trim_repeat_loop(&mut normal, EOT, &mut text_ids, &mut text_positions));
    assert_eq!(normal, normal_want);

    // 2x and 3x intentional short repeats stay intact.
    for seq in [
      vec![T, 1, 1, T + 2],
      vec![T, 1, 1, 1, T + 2],
      vec![T, 1, 2, 1, 2, T + 2],
      vec![T, 1, 2, 1, 2, 1, 2, T + 2],
      [T].into_iter().chain([1, 2, 3].repeat(3)).chain([T + 2]).collect(),
    ] {
      let mut g = seq.clone();
      assert!(!trim_repeat_loop(&mut g, EOT, &mut text_ids, &mut text_positions), "{seq:?}");
      assert_eq!(g, seq);
    }

    // 1-token loop: 31 copies stay, 32 copies trim to 1 copy.
    let mut one_31 = vec![T];
    one_31.extend([7; 31]);
    assert!(!trim_repeat_loop(&mut one_31, EOT, &mut text_ids, &mut text_positions));
    let mut one_32 = vec![T];
    one_32.extend([7; 32]);
    assert!(trim_repeat_loop(&mut one_32, EOT, &mut text_ids, &mut text_positions));
    assert_eq!(one_32, [T, 7]);

    // 2-token loop: 15 copies stay, 16 copies trim to 1 copy.
    let mut two_15 = vec![T];
    two_15.extend([10, 11].repeat(15));
    assert!(!trim_repeat_loop(&mut two_15, EOT, &mut text_ids, &mut text_positions));
    let mut two_16 = vec![T];
    two_16.extend([10, 11].repeat(16));
    assert!(trim_repeat_loop(&mut two_16, EOT, &mut text_ids, &mut text_positions));
    assert_eq!(two_16, [T, 10, 11]);

    // 3-token loop: 10 copies stay, 11 copies trim to 1 copy.
    let mut three_10 = vec![T];
    three_10.extend([1, 2, 3].repeat(10));
    assert!(!trim_repeat_loop(&mut three_10, EOT, &mut text_ids, &mut text_positions));
    let mut three_11 = vec![T, 9];
    three_11.extend([1, 2, 3].repeat(11));
    assert!(trim_repeat_loop(&mut three_11, EOT, &mut text_ids, &mut text_positions));
    assert_eq!(three_11, [T, 9, 1, 2, 3]);

    // Cross-segment loop with changing timestamps: trimmed to the first occurrence and
    // end-to-end retrieval + spacing preserves both prefix and first looped phrase.
    let mut xseg = vec![T, 0, 1];
    for k in 1..=16 {
      xseg.extend([T + k, T + k, 2, 3]);
    }
    assert!(trim_repeat_loop(&mut xseg, EOT, &mut text_ids, &mut text_positions));
    assert_eq!(xseg, [T, 0, 1, T + 1, T + 1, 2, 3]);
    let (mut segments, _advance) = search::retrieve(&ids, &xseg, 3000);
    if let Some(tail) = trailing_unclosed_segment(&ids, &xseg) {
      segments.push(tail);
    }
    let tok = Tokenizer::from_tokens(&["hi", "Ġthere", "oh", "Ġmy"]).unwrap();
    let (mut text_out, mut tokens_out, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
    collect_segments(&tok, &segments, 0, &mut text_out, &mut tokens_out, &mut scratch);
    assert_eq!(String::from_utf8(text_out).unwrap(), "hi there oh my");
    assert_eq!(tokens_out.len(), 4);
    assert_eq!(tokens_out[2].start_ms, 20);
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
