// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Prompt assembly, window decoding plans, and single-window GPU/CPU decode orchestration for
//! MOSS-Transcribe-Diarize.

use std::borrow::Cow;
use std::sync::{MutexGuard, PoisonError};

use super::arena::{Arena, Batched, EncBuffers, OnGpu, alloc_enc_arena};
use super::config::{AHEAD, Config, MIN_GEN_RESERVE, Ms, Samples, language_name};
use super::encoder::{
  ChunkEncoder, EncoderInput, EncoderSite, compute_mel, compute_mel_chunk, compute_mel_chunk_i16,
  encode_chunks_and_adapt, is_silent, run_ane,
};
use super::guard::{DecodeGuard, is_unstructured_artifact, parse_window_output};
use super::{Moss, long, parse};
use crate::ane::Compute;
use crate::error::{Error, Result};
use crate::gpu::{Gpu, Groups};
use crate::qwen3::lm::Lm;
use crate::transformer::rope_table;
use crate::whisper::frontend::HOP;
use crate::whisper::tokenizer::Merges;
use crate::{Transcript, text};

/// One window's inference result: its raw text, parsed segments and compact mel profiles.
pub(super) type WindowOutput = (String, Vec<parse::Segment>, long::WindowProfiles);

pub(super) enum AudioPart {
  Audio { start: usize, len: usize },
  Digit(u32),
}

#[derive(Clone)]
pub(super) struct Plan {
  pub(super) text_ids: Vec<u32>,
  /// `(ids_offset, lm_row, len)` for text/digit spans placed into `lm.x` before the last token.
  pub(super) text_spans: Vec<(usize, usize, usize)>,
  /// `(adaptor_row, lm_row, len)` for audio slices copied into `lm.x`.
  pub(super) audio_copies: Vec<(usize, usize, usize)>,
  pub(super) prompt_len: usize,
}

/// One prepared window: its audio slice, chunk token counts, prompt plan and caps.
/// Its mel frames are computed lazily when it enters decode.
pub(super) struct Prepared<'a> {
  pub(super) pcm: &'a [f32],
  pub(super) chunk_toks: Vec<usize>,
  pub(super) plan: Plan,
  pub(super) budget: usize,
  pub(super) cols: usize,
  pub(super) clip_ms: Ms,
  pub(super) max_duration_ms: Ms,
}

/// One decoded window before its mel frames are collapsed into speaker profiles or dropped.
pub(super) struct Decoded {
  pub(super) clip_ms: Ms,
  pub(super) max_duration_ms: Ms,
  pub(super) mel: Vec<f32>,
  pub(super) out: Vec<u32>,
}

/// Encodes the chat turn suffix after `<|audio_end|>` for `prompt`.
pub(super) fn encode_suffix(
  merges: &Merges,
  audio_end: u32,
  im_end: u32,
  im_start: u32,
  prompt: &str,
) -> Vec<u32> {
  let mut suffix = vec![audio_end];
  suffix.extend(merges.encode(&format!("\n{prompt}")));
  suffix.push(im_end);
  suffix.extend(merges.encode("\n"));
  suffix.push(im_start);
  suffix.extend(merges.encode("assistant\n"));
  suffix
}

/// Appends optional language and hotword hints to `base` using OpenMOSS's prompt conventions.
fn format_prompt(base: &str, language: Option<&str>, hotwords: &[&str]) -> String {
  let mut prompt = base.to_string();
  if let Some(code) = language {
    prompt.push_str("主要语言：");
    prompt.push_str(language_name(code));
    prompt.push('。');
  }
  if !hotwords.is_empty() {
    prompt.push_str("热词提示：");
    prompt.push_str(&hotwords.join(", "));
    prompt.push('。');
  }
  prompt
}

/// Interleaves numeric time markers into the merged audio token stream (truncating
/// `tokens_per_second * every_seconds` to an integer, matching `localai-org/moss-transcribe.cpp`).
fn audio_segments(cfg: &Config, audio_tokens: usize) -> Vec<AudioPart> {
  let mut parts = Vec::new();
  if !cfg.enable_time_marker {
    if audio_tokens > 0 {
      parts.push(AudioPart::Audio { start: 0, len: audio_tokens });
    }
    return parts;
  }
  let per_marker = cfg.tokens_per_marker();
  let every = cfg.time_marker_every_seconds as usize;
  let duration_s = (audio_tokens as f64 / cfg.audio_tokens_per_second as f64) as usize;
  let mut consumed = 0usize;
  let mut sec = every;
  while sec <= duration_s && per_marker > 0 {
    let pos = (sec / every) * per_marker;
    if pos > consumed && pos <= audio_tokens {
      parts.push(AudioPart::Audio { start: consumed, len: pos - consumed });
      consumed = pos;
      for b in sec.to_string().bytes() {
        parts.push(AudioPart::Digit(cfg.digit_token_ids[(b - b'0') as usize]));
      }
    }
    sec += every;
  }
  if consumed < audio_tokens {
    parts.push(AudioPart::Audio { start: consumed, len: audio_tokens - consumed });
  }
  parts
}

/// Lays out text/digit spans and audio slices across the prompt rows before `last_token`.
pub(super) fn build_plan(
  cfg: &Config,
  prefix: &[u32],
  suffix: &[u32],
  audio_tokens: usize,
) -> Plan {
  let mut text_ids = Vec::with_capacity(prefix.len() + suffix.len() + 32);
  let mut text_spans = Vec::new();
  let mut audio_copies = Vec::new();
  let mut row = 0usize;

  let push_text =
    |ids: &mut Vec<u32>, spans: &mut Vec<(usize, usize, usize)>, r: &mut usize, slice: &[u32]| {
      if slice.is_empty() {
        return;
      }
      let off = ids.len();
      ids.extend_from_slice(slice);
      spans.push((off, *r, slice.len()));
      *r += slice.len();
    };

  push_text(&mut text_ids, &mut text_spans, &mut row, prefix);
  let mut pending_digits = Vec::new();
  for part in audio_segments(cfg, audio_tokens) {
    match part {
      AudioPart::Digit(d) => pending_digits.push(d),
      AudioPart::Audio { start, len } => {
        if !pending_digits.is_empty() {
          push_text(&mut text_ids, &mut text_spans, &mut row, &pending_digits);
          pending_digits.clear();
        }
        audio_copies.push((start, row, len));
        row += len;
      }
    }
  }
  if !pending_digits.is_empty() {
    push_text(&mut text_ids, &mut text_spans, &mut row, &pending_digits);
  }
  let (suf_head, suf_last) = suffix.split_at(suffix.len() - 1);
  push_text(&mut text_ids, &mut text_spans, &mut row, suf_head);
  text_ids.push(suf_last[0]);
  let prompt_len = row + 1;
  Plan { text_ids, text_spans, audio_copies, prompt_len }
}

impl Moss {
  pub(super) fn transcript_from_window(
    &self,
    raw: String,
    segments: Vec<parse::Segment>,
    clip_ms: Ms,
    language: Option<&str>,
  ) -> Transcript {
    let lang = language.map(str::to_string);
    if segments.is_empty() {
      let mut out = Transcript { language: lang, ..Default::default() };
      let trimmed = raw.trim();
      if !trimmed.is_empty() && !is_unstructured_artifact(trimmed) {
        long::append_fallback(&mut out, trimmed, 0, clip_ms.get());
      }
      return out;
    }
    parse::to_transcript_with(&segments, lang, true)
  }

  /// Builds the prompt suffix for `language` and `hotwords`, borrowing the cached default when
  /// neither hint is set.
  pub(super) fn prompt_suffix(
    &self,
    language: Option<&str>,
    hotwords: &[String],
  ) -> Cow<'_, [u32]> {
    let terms: Vec<&str> = hotwords.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if language.is_none() && terms.is_empty() {
      return Cow::Borrowed(&self.suffix);
    }
    let Some(merges) = &self.merges else {
      return Cow::Borrowed(&self.suffix);
    };
    let prompt = format_prompt(&self.cfg.default_prompt, language, &terms);
    Cow::Owned(encode_suffix(merges, self.audio_end, self.im_end, self.im_start, &prompt))
  }

  /// Prepares one window: its audio chunk lengths, prompt plan, context columns and caps;
  /// `None` for audio shorter than a hop or silent. Its mel frames are computed only when it
  /// enters decode.
  pub(super) fn prepare<'a>(
    &'a self,
    pcm: &'a [f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Option<Prepared<'a>>> {
    let suffix = self.prompt_suffix(language, hotwords);
    self.prepare_with_suffix(pcm, &suffix)
  }

  /// [`prepare`](Self::prepare) with the prompt suffix already encoded, so a batch of windows
  /// pays its BPE once instead of once per window.
  pub(super) fn prepare_with_suffix<'a>(
    &'a self,
    pcm: &'a [f32],
    suffix: &[u32],
  ) -> Result<Option<Prepared<'a>>> {
    if pcm.len() < HOP || is_silent(pcm) {
      return Ok(None);
    }
    self.prepare_len_with_suffix(pcm, pcm.len(), suffix)
  }

  /// Prepares a window plan from its sample count alone (caller already checked silence).
  pub(super) fn prepare_len_with_suffix<'a>(
    &'a self,
    pcm: &'a [f32],
    sample_len: usize,
    suffix: &[u32],
  ) -> Result<Option<Prepared<'a>>> {
    if sample_len < HOP {
      return Ok(None);
    }
    let samples = Samples::new(sample_len);
    let chunk_samples = self.cfg.frontend.n_samples;
    let chunks = samples.get().div_ceil(chunk_samples);
    let chunk_toks = self.chunk_toks(samples);
    let total_audio: usize = chunk_toks.iter().sum();
    let plan = build_plan(&self.cfg, &self.prefix, suffix, total_audio);
    if plan.prompt_len + MIN_GEN_RESERVE > self.max_ctx || chunks > 16 {
      let ms = samples.ms_ceil_u64();
      let approx_max_ms =
        (self.max_ctx.saturating_sub(MIN_GEN_RESERVE + self.prefix.len() + suffix.len()) as f64
          / self.cfg.audio_tokens_per_second as f64
          * 1000.0) as u32;
      return Err(Error::AudioTooLong { ms, max_ms: approx_max_ms.min(16 * 30_000) });
    }
    let budget = self.window_budget(samples, plan.prompt_len);
    let clip_ms = samples.ms_ceil();
    let max_duration_ms = clip_ms.saturating_add(Ms::new(10_000));
    let cols = (plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
    Ok(Some(Prepared { pcm, chunk_toks, plan, budget, cols, clip_ms, max_duration_ms }))
  }

  /// Computes chunk `ci` of `pcm` (`f32`) into `slot` (`mel_frames * mels`).
  pub(super) fn compute_window_mel_chunk(&self, pcm: &[f32], ci: usize, slot: &mut [f32]) {
    compute_mel_chunk(&self.frontend, pcm, self.cfg.frontend.n_samples, ci, slot);
  }

  /// Computes chunk `ci` of `pcm` (`i16`) into `slot` (`mel_frames * mels`) via `chunk_f32`.
  pub(super) fn compute_window_mel_chunk_i16(
    &self,
    pcm: &[i16],
    ci: usize,
    chunk_f32: &mut Vec<f32>,
    slot: &mut [f32],
  ) {
    compute_mel_chunk_i16(&self.frontend, pcm, self.cfg.frontend.n_samples, ci, chunk_f32, slot);
  }

  /// Computes chunk-stacked log-mel frames for one window's PCM.
  pub(super) fn compute_window_mel(&self, pcm: &[f32]) -> Vec<f32> {
    compute_mel(
      &self.frontend,
      pcm,
      self.cfg.frontend.n_samples,
      self.cfg.frontend.nb_max_frames,
      self.cfg.audio.mel_bins,
    )
  }

  /// Empty output for a silent or speech-free window.
  pub(super) fn empty_output(&self) -> WindowOutput {
    (String::new(), Vec::new(), long::WindowProfiles::empty(self.cfg.audio.mel_bins))
  }

  /// Runs one decode pass with `run`, retrying at `max_budget` when a dense window fills its
  /// scaled budget without EOS, a repeat stop, or a trimmed budget tail.
  fn decode_with_retry(
    &self,
    mut prep: Prepared<'_>,
    mel: Vec<f32>,
    mut run: impl FnMut(&Prepared<'_>, &[f32], &mut DecodeGuard<'_>) -> Result<Vec<u32>>,
  ) -> Result<Decoded> {
    let max_budget =
      (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
    loop {
      let mut decode_guard = DecodeGuard::new(
        &self.tok,
        self.cfg.eos_token_id,
        prep.budget,
        Some(prep.max_duration_ms.get()),
      );
      let ids = run(&prep, &mel, &mut decode_guard)?;
      if decode_guard.should_retry(ids.len(), max_budget) {
        // Rare hyper-dense window filled its scaled budget without EOS: retry at full budget.
        prep.budget = max_budget;
        continue;
      }
      return Ok(Decoded {
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        mel,
        out: ids,
      });
    }
  }

  /// Runs one prepared window to its decode (retrying at the full budget when a dense window
  /// filled its scaled one), computing its mel frames once.
  pub(super) fn decode_prepared(&self, prep: Prepared<'_>) -> Result<Decoded> {
    let mel = self.compute_window_mel(prep.pcm);
    self.decode_with_retry(prep, mel, |prep, mel, guard| match &self.backend {
      Compute::Gpu(b) => self.on_gpu(&b.0, &b.1, mel, prep, guard),
      Compute::Cpu(on) => on.run(&self.cfg, mel, &prep.chunk_toks, &prep.plan, prep.budget, guard),
    })
  }

  /// Runs one prepared window with precomputed `mel` on an already-locked GPU arena (retrying at
  /// full budget when a dense window filled its scaled one).
  pub(super) fn decode_prepared_on_gpu(
    &self,
    batched: Batched<'_>,
    mut guard: MutexGuard<'_, Option<Arena>>,
    prep: Prepared<'_>,
    mel: Vec<f32>,
  ) -> Result<Decoded> {
    self.decode_with_retry(prep, mel, |prep, mel, decode_guard| {
      let enc_input =
        EncoderInput::Gpu { encoder: batched.encoder, adaptor: batched.adaptor, mel_all: mel };
      self.on_gpu_locked(batched.gpu, batched.lm, &mut guard, enc_input, prep, decode_guard)
    })
  }

  /// The window's text and clipped segments from its decoded tokens.
  pub(super) fn window_text(
    &self,
    clip_ms: Ms,
    max_duration_ms: Ms,
    ids: &[u32],
  ) -> (String, Vec<parse::Segment>) {
    let tok_ids: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
    let pieces =
      text::pieces(|id| if id < self.tok.len() { self.tok.bytes(id) } else { &[] }, &tok_ids);
    let raw = pieces.concat();
    let mut segments = parse_window_output(&raw, Some(max_duration_ms.get()));
    let cap = clip_ms.get();
    for seg in &mut segments {
      seg.start_ms = seg.start_ms.min(cap);
      seg.end_ms = seg.end_ms.min(cap).max(seg.start_ms);
    }
    (raw, segments)
  }

  /// Parses a decoded window's text and collapses its mel frames into compact speaker profiles.
  pub(super) fn finish_window(
    &self,
    clip_ms: Ms,
    max_duration_ms: Ms,
    ids: &[u32],
    mel: &[f32],
  ) -> WindowOutput {
    let (raw, segments) = self.window_text(clip_ms, max_duration_ms, ids);
    let profiles = long::WindowProfiles::compute(
      &segments,
      mel,
      self.cfg.frontend.nb_max_frames,
      self.cfg.audio.mel_bins,
    );
    (raw, segments, profiles)
  }

  /// Merged audio tokens per 30 s encoder chunk of `samples`.
  pub(super) fn chunk_toks(&self, samples: Samples) -> Vec<usize> {
    let n = samples.get();
    let chunk_samples = self.cfg.frontend.n_samples;
    let samples_per_tok = self.cfg.frontend.hop * 2 * self.cfg.adaptor.merge_size;
    let max_tok = self.cfg.audio.max_src_pos / self.cfg.adaptor.merge_size;
    (0..n.div_ceil(chunk_samples))
      .map(|i| ((n - i * chunk_samples).min(chunk_samples) - 1) / samples_per_tok + 1)
      .map(|toks| toks.min(max_tok))
      .collect()
  }

  /// Token budget scaled to window duration (28 tok/s + 256 headroom, clamped to `[512, max]`),
  /// so shorter windows allocate compact KV caches and fit larger concurrent batches.
  pub(super) fn window_budget(&self, samples: Samples, prompt_len: usize) -> usize {
    let est = (samples.seconds() * 28.0 + 256.0).ceil() as usize;
    let max = self.cfg.default_max_new_tokens as usize;
    est.clamp(512, max).min(self.max_ctx - prompt_len)
  }

  fn on_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mel_all: &[f32],
    prep: &Prepared<'_>,
    decode_guard: &mut DecodeGuard<'_>,
  ) -> Result<Vec<u32>> {
    match &on.encoder {
      EncoderSite::Ane(model) => {
        let emb = run_ane(model, &self.cfg, mel_all, &prep.chunk_toks)?;
        let mut guard = on.arena.lock().unwrap_or_else(PoisonError::into_inner);
        self.on_gpu_locked(
          gpu,
          &on.lm,
          &mut guard,
          EncoderInput::Ane { audio_emb: &emb },
          prep,
          decode_guard,
        )
      }
      EncoderSite::Gpu { encoder, adaptor } => {
        let mut guard = on.arena.lock().unwrap_or_else(PoisonError::into_inner);
        self.on_gpu_locked(
          gpu,
          &on.lm,
          &mut guard,
          EncoderInput::Gpu { encoder, adaptor, mel_all },
          prep,
          decode_guard,
        )
      }
    }
  }

  fn on_gpu_locked(
    &self,
    gpu: &Gpu,
    lm_model: &Lm,
    guard: &mut MutexGuard<'_, Option<Arena>>,
    enc_input: EncoderInput<'_>,
    prep: &Prepared<'_>,
    decode_guard: &mut DecodeGuard<'_>,
  ) -> Result<Vec<u32>> {
    let chunk_toks = &prep.chunk_toks;
    let plan = &prep.plan;
    let budget = prep.budget;
    let chunks = chunk_toks.len();
    let total_audio: usize = chunk_toks.iter().sum();
    let prefill = plan.prompt_len - 1;
    let cols = (plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
    let ids_len = plan.text_ids.len() + budget;
    let h = self.cfg.text.hidden;
    let hd = self.cfg.audio.d_model / self.cfg.audio.heads;
    let is_ane = matches!(enc_input, EncoderInput::Ane { .. });

    let fit = |n: usize, prev: Option<usize>| n.max(prev.unwrap_or(0));
    let a = match guard.take() {
      Some(mut a)
        if a.enc.fits_chunks(chunks)
          && a.max_audio >= total_audio
          && (a.lm.is_q8() || (a.lm.rows >= prefill && a.lm.cols >= cols))
          && a.ids_len >= ids_len =>
      {
        if a.lm.is_q8() && !a.single.as_ref().is_some_and(|s| s.rows >= prefill && s.cols >= cols) {
          let s_rows = fit(prefill, a.single.as_ref().map(|s| s.rows));
          let s_cols = fit(cols, a.single.as_ref().map(|s| s.cols)).min(self.max_ctx);
          a.single = None;
          a.steps_groups.clear();
          let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, s_cols);
          a.single = Some(lm_model.buffers(gpu, s_rows, s_cols, &table));
        }
        guard.insert(a)
      }
      old => {
        let enc_chunks = fit(chunks, old.as_ref().and_then(|a| a.enc.enc_chunks()));
        let max_audio = fit(total_audio, old.as_ref().map(|a| a.max_audio));
        let ids_len = fit(ids_len, old.as_ref().map(|a| a.ids_len));
        let (lm, single) = match old {
          Some(mut prev) if prev.lm.is_q8() => {
            let s_rows = fit(prefill, prev.single.as_ref().map(|s| s.rows));
            let s_cols = fit(cols, prev.single.as_ref().map(|s| s.cols)).min(self.max_ctx);
            let single = match prev.single.take() {
              Some(s) if s.rows >= prefill && s.cols >= cols => s,
              _ => {
                let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, s_cols);
                lm_model.buffers(gpu, s_rows, s_cols, &table)
              }
            };
            (prev.lm, Some(single))
          }
          old => {
            let rows = fit(prefill, old.as_ref().map(|a| a.lm.rows));
            let cols = fit(cols, old.as_ref().map(|a| a.lm.cols)).min(self.max_ctx);
            drop(old);
            let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, cols);
            (lm_model.buffers(gpu, rows, cols, &table), None)
          }
        };

        let audio_rows = max_audio.next_multiple_of(64);
        let enc = if is_ane {
          EncBuffers::Ane
        } else {
          EncBuffers::Gpu(Box::new(alloc_enc_arena(gpu, &self.cfg, enc_chunks, audio_rows)))
        };
        guard.insert(Arena {
          enc,
          adaptor_h: gpu.buffer(audio_rows * h),
          max_audio,
          lm,
          single,
          ids: gpu.buffer(ids_len),
          ids_len,
          read: gpu.readback(ids_len),
          steps_groups: Groups::new(),
          wave_groups: Groups::new(),
          wave_out: None,
          prefill_x: Vec::new(),
        })
      }
    };
    let lm = a.single.as_ref().unwrap_or(&a.lm);

    match enc_input {
      EncoderInput::Ane { audio_emb } => gpu.write(&a.adaptor_h, audio_emb),
      EncoderInput::Gpu { mel_all, .. } => {
        if let EncBuffers::Gpu(enc) = &a.enc {
          gpu.write(&enc.enc_mels, mel_all);
        }
      }
    }
    let bits: Vec<f32> = plan.text_ids.iter().map(|&id| f32::from_bits(id)).collect();
    gpu.write(&a.ids, &bits);

    let vocab = lm_model.vocab;
    let last_slot = plan.text_ids.len() - 1;
    let mut first_groups = Groups::new();
    let mut out = Vec::new();
    let start_pos = plan.prompt_len - 1;
    let mut push_batch = |out: &mut Vec<u32>, vals: &[f32]| -> bool {
      vals.iter().any(|&val| decode_guard.push(out, val.to_bits()).is_some())
    };

    if budget == 0 {
      return Ok(out);
    }
    let n0 = AHEAD.min(budget);
    let batch_max = if gpu.supports_batched_attention(hd) { 4 } else { 1 };
    let got = gpu.run(&mut first_groups, &a.ids, &a.read, last_slot + n0 + 1, |pass| {
      if let (EncoderInput::Gpu { encoder, adaptor, .. }, EncBuffers::Gpu(enc)) =
        (&enc_input, &a.enc)
      {
        let stage = ChunkEncoder { cfg: &self.cfg, batch_max, enc, encoder, adaptor };
        encode_chunks_and_adapt(pass, &stage, chunk_toks, &a.adaptor_h);
      }
      pass.copy_rows(&a.adaptor_h, &lm.x, &plan.audio_copies, h);
      for &(ids_off, row, len) in &plan.text_spans {
        lm_model.record_embed(pass, lm, (&a.ids, ids_off), len, row);
      }
      lm_model.record_rows(pass, lm, prefill, 0);
      for i in 0..n0 {
        lm_model.record_step(pass, lm, (&a.ids, last_slot + i), start_pos + i);
        pass.argmax(&lm.logits, (&a.ids, last_slot + i + 1), vocab);
      }
    })?;
    if push_batch(&mut out, &got[last_slot + 1..]) || out.len() >= budget {
      return Ok(out);
    }

    let step_batch = |off: usize| AHEAD.min(budget - off);
    let mut cur_off = out.len();
    let mut cur_n = step_batch(cur_off);
    let mut rec =
      gpu.record(&mut a.steps_groups, &a.ids, &a.read, last_slot + cur_off + cur_n + 1, |pass| {
        for i in 0..cur_n {
          lm_model.record_step(
            pass,
            lm,
            (&a.ids, last_slot + cur_off + i),
            start_pos + cur_off + i,
          );
          pass.argmax(&lm.logits, (&a.ids, last_slot + cur_off + i + 1), vocab);
        }
      });
    loop {
      let next_off = cur_off + cur_n;
      let next_n = step_batch(next_off);
      let mut next_rec = None;
      let got = gpu.finish(rec, || {
        if next_n > 0 {
          next_rec = Some(gpu.record(
            &mut a.steps_groups,
            &a.ids,
            &a.read,
            last_slot + next_off + next_n + 1,
            |pass| {
              for i in 0..next_n {
                lm_model.record_step(
                  pass,
                  lm,
                  (&a.ids, last_slot + next_off + i),
                  start_pos + next_off + i,
                );
                pass.argmax(&lm.logits, (&a.ids, last_slot + next_off + i + 1), vocab);
              }
            },
          ));
        }
      })?;
      if push_batch(&mut out, &got[last_slot + cur_off + 1..]) {
        return Ok(out);
      }
      let Some(nr) = next_rec else {
        break;
      };
      cur_off = next_off;
      cur_n = next_n;
      rec = nr;
    }
    Ok(out)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::tests::parse;
  use crate::moss::config::tests::valid_builder;

  #[test]
  fn audio_segments_interleave_markers_every_62_tokens() {
    let cfg = Config::load(&parse(valid_builder().build()).unwrap()).unwrap();
    let parts = audio_segments(&cfg, 138);
    let summary: Vec<_> = parts
      .iter()
      .map(|p| match *p {
        AudioPart::Audio { start, len } => (true, start, len),
        AudioPart::Digit(id) => (false, id as usize, 1),
      })
      .collect();
    assert_eq!(
      summary,
      vec![
        (true, 0, 62),
        (false, 20, 1), // "5"
        (true, 62, 62),
        (false, 16, 1), // "1"
        (false, 15, 1), // "0"
        (true, 124, 14),
      ]
    );

    let short = audio_segments(&cfg, 40);
    assert!(matches!(short.as_slice(), [AudioPart::Audio { start: 0, len: 40 }]));
  }

  #[test]
  fn build_plan_partitions_prefill_rows_without_gaps() {
    let cfg = Config::load(&parse(valid_builder().build()).unwrap()).unwrap();
    let plan = build_plan(&cfg, &[1, 2, 3], &[8, 9], 138);
    // prefix(3) + audio(138) + digits("5","10" -> 3) + suffix head(1) + last(1)
    assert_eq!(plan.prompt_len, 146);
    assert_eq!(plan.text_ids.last().copied(), Some(9));
    assert_eq!(plan.text_ids.last(), Some(&9));

    let mut covered = vec![false; plan.prompt_len - 1];
    for &(off, row, len) in &plan.text_spans {
      assert!(off + len < plan.text_ids.len());
      for flag in &mut covered[row..row + len] {
        assert!(!*flag, "overlapping span");
        *flag = true;
      }
    }
    for &(_src, row, len) in &plan.audio_copies {
      for flag in &mut covered[row..row + len] {
        assert!(!*flag, "overlapping audio copy");
        *flag = true;
      }
    }
    assert!(covered.into_iter().all(|c| c));
  }

  #[test]
  fn prompt_formatting_and_silence_guard() {
    assert_eq!(format_prompt("Base.", None, &[]), "Base.");
    assert_eq!(format_prompt("Base.", Some("en"), &[]), "Base.主要语言：English。");
    assert_eq!(
      format_prompt("Base.", Some("tl"), &["QuirkQuid", "Wavo"]),
      "Base.主要语言：Tagalog。热词提示：QuirkQuid, Wavo。"
    );
    assert!(is_silent(&[0.0; 1600]));
    assert!(!is_silent(&[0.0, 0.01, 0.0]));
    assert!(is_unstructured_artifact("[8.00][S01]I'm sorry, I can't assist with that request."));
    assert!(is_unstructured_artifact("I'm sorry, I can't assist with that request."));
    assert!(!is_unstructured_artifact("Plain spoken fallback"));
  }
}
