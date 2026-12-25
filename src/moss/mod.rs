// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS-Transcribe-Diarize 0.9B: Whisper 24-layer audio encoder, 4× temporal merge + `VQAdaptor`
//! MLP bridge (`Linear -> SiLU -> Linear -> LayerNorm(1e-6)`), and Qwen3-0.6B causal LM with
//! interleaved numeric time markers, outputting timestamped speaker-labeled segments parsed by
//! [`parse`].
//!
//! Targets the published Apache-2.0 weights converted to GGUF (MIT converter in
//! `localai-org/moss-transcribe.cpp`):
//! - repo: `mudler/moss-transcribe.cpp-gguf`
//! - revision: `54e4bbd17da3f84adf1c1bcf7791b9b9266f741e`
//! - file: `moss-transcribe-q8_0.gguf` (986881024 bytes, F32 + Q8_0 tensors only)
//! - sha256: `ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c`

use std::ops::ControlFlow;
use std::sync::{Mutex, PoisonError, TryLockError, mpsc};
use std::time::Duration;

use arena::{Batched, OnGpu};
use config::{MAX_GPU_CTX, MIN_GEN_RESERVE, Samples, kv_budget_for_vram, max_lanes_for_vram};
use encoder::{Adaptor, AudioEncoder, EncoderSite, periodic_hann};
use plan::{build_plan, encode_suffix};
use probe::{DirectGuard, ProbeJob, ProbeOutcome, ProbeQueue};

use crate::ane::{Compute, Target};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::Gpu;
use crate::qwen3::lm::{Config as LmConfig, Lm};
use crate::whisper::frontend::{Frontend, HOP, N_FFT};
use crate::whisper::tokenizer::{Merges, Tokenizer};
use crate::{Device, Piece, Transcript};

pub mod ane;
mod arena;
mod config;
mod cpu;
mod encoder;
mod guard;
pub(crate) mod long;
pub(crate) mod parse;
mod plan;
mod probe;
mod wave;

#[cfg(test)]
use config::ARCH;
use config::{AdaptorConfig, AudioConfig, Config, MAX_LANES, lm_layer_name};
pub(crate) use config::{GPU_LONG_WINDOW_MS, LANGUAGES, WINDOW_MS};
use guard::{DecodeGuard, is_unstructured_artifact};
use plan::Plan;

pub struct Moss {
  cfg: Config,
  frontend: Frontend,
  tok: Tokenizer,
  merges: Option<Merges>,
  im_start: u32,
  im_end: u32,
  audio_end: u32,
  prefix: Vec<u32>,
  suffix: Vec<u32>,
  max_ctx: usize,
  backend: Compute<OnGpu, cpu::OnCpu>,
  /// Priority queue of language-detection probes that piggyback on active GPU waves.
  probes: ProbeQueue,
}

impl Moss {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    cfg.check_top_tensors(g)?;
    // On the Neural Engine the Qwen3 LM runs on the GPU wavo picks.
    let (target, ane) = match target {
      Target::Ane(model) => (Target::Gpu(None), Some(model)),
      target => (target, None),
    };
    let bins = cfg.frontend.n_fft / 2 + 1;
    let mel_tensor = g.tensor("mel_filters", &[bins, cfg.audio.mel_bins])?;
    let header_only = !mel_tensor.has_data();
    let filters = mel_tensor.to_f32()?;
    let window = periodic_hann(N_FFT);
    let frontend =
      Frontend::from_parts(cfg.audio.mel_bins, cfg.frontend.n_samples, window, filters);
    let max_ctx = cfg.text.max_pos.min(MAX_GPU_CTX);

    let lm_cfg = LmConfig {
      d: cfg.text.hidden,
      heads: cfg.text.heads,
      kv_heads: cfg.text.kv_heads,
      hd: cfg.text.head_dim,
      layers: cfg.text.layers,
      d_ff: cfg.text.ffn,
      eps: cfg.text.rms_eps,
      rope_first: false,
      qk_norm: true,
    };
    let load_tok = || {
      let tokens = g.array::<&str>("tokenizer.tokens")?;
      if tokens.len() > cfg.text.vocab_size {
        bail!(
          "tokenizer.tokens ({}) exceeds mtd.text.vocab_size ({})",
          tokens.len(),
          cfg.text.vocab_size
        );
      }
      let merges_raw = g.array::<&str>("tokenizer.merges")?;
      let tok = Tokenizer::from_tokens(&tokens)?;

      let find = |piece: &str| match tok.find(piece) {
        Some(id) => Ok(id as u32),
        None => bail!("MOSS vocabulary lacks {piece:?}"),
      };
      let [im_start, im_end, audio_start, audio_end] =
        ["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>"].map(find);
      let (im_start, im_end, audio_start, audio_end) =
        (im_start?, im_end?, audio_start?, audio_end?);

      if header_only {
        return Ok((tok, None, im_start, im_end, audio_end, Vec::new(), Vec::new()));
      }
      let merges = Merges::from_raw(&tokens, &merges_raw)?;

      let mut prefix = vec![im_start];
      prefix.extend(merges.encode("system\nYou are a helpful assistant."));
      prefix.push(im_end);
      prefix.extend(merges.encode("\n"));
      prefix.push(im_start);
      prefix.extend(merges.encode("user\n"));
      prefix.push(audio_start);

      let suffix = encode_suffix(&merges, audio_end, im_end, im_start, &cfg.default_prompt);
      Ok((tok, Some(merges), im_start, im_end, audio_end, prefix, suffix))
    };
    let gpu = |gpu: &Gpu| {
      let load_lm = || {
        Lm::load_with(
          gpu,
          g,
          lm_cfg,
          cfg.text.vocab_size,
          "token_embd.weight",
          "qwen3.output_norm.weight",
          lm_layer_name,
        )
      };
      let (encoder, lm) = match ane {
        Some(model) => (EncoderSite::Ane(model), load_lm()?),
        None => {
          let (enc_res, adp_res, lm_res) = std::thread::scope(|s| {
            let enc = s.spawn(|| AudioEncoder::load(gpu, g, &cfg.audio));
            let adp = s.spawn(|| Adaptor::load(gpu, g, &cfg.adaptor, cfg.text.hidden));
            let lm = load_lm();
            (enc.join().unwrap(), adp.join().unwrap(), lm)
          });
          (EncoderSite::Gpu { encoder: Box::new(enc_res?), adaptor: Box::new(adp_res?) }, lm_res?)
        }
      };
      Ok(OnGpu { encoder, lm, arena: Mutex::new(None) })
    };
    let target = target.try_into()?;
    let (tok_res, backend) = std::thread::scope(|s| {
      let tok = s.spawn(load_tok);
      let backend = Compute::new(target, gpu, || cpu::OnCpu::load(g, &cfg, lm_cfg, header_only));
      (tok.join().unwrap(), backend)
    });
    let (tok, merges, im_start, im_end, audio_end, prefix, suffix) = tok_res?;
    Ok(Self {
      cfg,
      frontend,
      tok,
      merges,
      im_start,
      im_end,
      audio_end,
      prefix,
      suffix,
      max_ctx,
      backend: backend?,
      probes: ProbeQueue::new(),
    })
  }

  pub fn device(&self) -> &Device {
    match &self.backend {
      Compute::Gpu(b) => b.1.encoder.device(&b.0),
      Compute::Cpu(_) => self.backend.device(),
    }
  }

  /// Transcribes 16 kHz mono PCM in one pass, returning speaker-attributed utterances and
  /// separated acoustic events.
  pub fn transcribe(
    &self,
    pcm: &[f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Transcript> {
    let (raw, segments) = self.infer_window(pcm, language, hotwords)?;
    Ok(self.transcript_from_window(raw, segments, Samples::new(pcm.len()).ms_floor(), language))
  }

  /// Transcribes several single-window 16 kHz mono clips together in one GPU wave when the
  /// backend batches, returning one result per clip in input order. Silent clips and per-clip
  /// preparation errors (e.g. `AudioTooLong`) stay isolated from GPU errors in sibling clips.
  pub(crate) fn transcribe_batch(
    &self,
    clips: &[&[f32]],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Vec<Result<Transcript>> {
    if clips.is_empty() {
      return Vec::new();
    }
    let mut results: Vec<Option<Result<Transcript>>> = (0..clips.len()).map(|_| None).collect();
    let mut active = Vec::new();
    let suffix = self.prompt_suffix(language, hotwords);
    for (idx, pcm) in clips.iter().enumerate() {
      match self.prepare_with_suffix(pcm, &suffix) {
        Ok(Some(prep)) => active.push((idx, prep)),
        Ok(None) => {
          results[idx] = Some(Ok(self.transcript_from_window(
            String::new(),
            Vec::new(),
            Samples::new(pcm.len()).ms_floor(),
            language,
          )));
        }
        Err(e) => results[idx] = Some(Err(e)),
      }
    }

    const MAX_WAVE: usize = 64;
    if let Some(batched) = self.batched() {
      let mut rest = active;
      while !rest.is_empty() {
        let take = rest.len().min(MAX_WAVE);
        let tail = rest.split_off(take);
        let mut indices = Vec::with_capacity(rest.len());
        let mut preps = Vec::with_capacity(rest.len());
        for (idx, prep) in rest {
          indices.push(idx);
          preps.push(prep);
        }
        rest = tail;
        if preps.len() == 1 {
          let idx = indices[0];
          let prep = preps.pop().expect("len is 1");
          results[idx] = Some(self.decode_prepared(prep).map(|decoded| {
            let (raw, segments) =
              self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out);
            self.transcript_from_window(raw, segments, decoded.clip_ms, language)
          }));
          continue;
        }
        match self.on_gpu_group(batched, preps) {
          Ok(outputs) => {
            for (idx, (raw, segments, _)) in indices.into_iter().zip(outputs) {
              results[idx] = Some(Ok(self.transcript_from_window(
                raw,
                segments,
                Samples::new(clips[idx].len()).ms_floor(),
                language,
              )));
            }
          }
          Err(e) => {
            let msg = e.to_string();
            for idx in indices {
              results[idx] = Some(Err(Error::Model(msg.clone())));
            }
          }
        }
      }
    } else {
      for (idx, prep) in active {
        results[idx] = Some(self.decode_prepared(prep).map(|decoded| {
          let (raw, segments) =
            self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out);
          self.transcript_from_window(raw, segments, decoded.clip_ms, language)
        }));
      }
    }

    results.into_iter().map(|r| r.expect("every clip receives a result")).collect()
  }

  /// Transcribes a short language-detection probe window, piggybacking on an open lane of an
  /// active [`on_gpu_group`](Self::on_gpu_group) wave instead of waiting behind the whole wave.
  /// Computes mel frames once on the caller thread so no PCM copy is queued and the GPU-feeding
  /// thread does no FFT work during slot refill.
  pub(crate) fn probe_batched(&self, pcm: &[f32]) -> Result<Transcript> {
    let Some(batched) = self.batched() else {
      return self.transcribe(pcm, None, &[]);
    };
    let Some(mut prep) = self.prepare(pcm, None, &[])? else {
      return Ok(Transcript::default());
    };
    let max_budget =
      (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
    let mut mel = Some(self.compute_window_mel(pcm));
    let mut direct: Option<DirectGuard<'_>> = None;
    loop {
      let guard = if direct.is_some() {
        let g = batched.arena.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(mut dg) = direct.take() {
          dg.release();
        }
        Some(g)
      } else {
        match batched.arena.try_lock() {
          Ok(guard) => Some(guard),
          Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
          Err(TryLockError::WouldBlock) => None,
        }
      };
      if let Some(guard) = guard {
        let mel = mel.take().unwrap();
        let decoded = self.decode_prepared_on_gpu(batched, guard, prep, mel)?;
        let (raw, segments) =
          self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out);
        return Ok(self.transcript_from_window(raw, segments, decoded.clip_ms, None));
      }
      let (tx, rx) = mpsc::sync_channel(1);
      let mut state = self.probes.lock();
      if state.active_waves == 0 {
        let _ = self.probes.wake.wait_timeout(state, Duration::from_millis(5));
        continue;
      }
      state.queue.push_back(ProbeJob {
        mel: mel.take().unwrap(),
        chunk_toks: prep.chunk_toks.clone(),
        plan: prep.plan.clone(),
        budget: prep.budget,
        max_budget,
        cols: prep.cols,
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        reply: tx,
      });
      drop(state);
      match rx.recv() {
        Ok(ProbeOutcome::Done(res)) => return res,
        Ok(ProbeOutcome::Retry { mel: returned, direct: go_direct }) => {
          mel = Some(returned);
          if go_direct {
            direct = Some(DirectGuard::new(&self.probes));
          }
          continue;
        }
        Ok(ProbeOutcome::RetryFullBudget(returned)) => {
          mel = Some(returned);
          prep.budget = max_budget;
          prep.cols = (prep.plan.prompt_len + prep.budget).next_multiple_of(256).min(self.max_ctx);
          continue;
        }
        // In-flight wave errored out: run directly to surface the real GPU error.
        Err(_) => return self.transcribe(pcm, None, &[]),
      }
    }
  }

  /// Transcribes audio of any length in overlapping windows centered on quiet pauses, stitching
  /// speaker IDs across window boundaries.
  pub fn transcribe_long(
    &self,
    pcm: &[f32],
    window_ms: u32,
    language: Option<&str>,
    hotwords: &[String],
    on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
  ) -> Result<Transcript> {
    long::transcribe_long(self, pcm, window_ms, language, hotwords, on_piece)
  }

  /// Transcribes pre-segmented VAD pieces while reconciling speaker IDs across pieces and mapping
  /// timestamps back into the original audio.
  pub fn transcribe_pieces(
    &self,
    pcm: &[f32],
    pieces: &[Vec<std::ops::Range<usize>>],
    language: Option<&str>,
    hotwords: &[String],
    on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
  ) -> Result<Transcript> {
    long::transcribe_pieces(self, pcm, pieces, language, hotwords, on_piece)
  }

  /// Runs inference on one window, returning `(raw_text, parsed_segments)`.
  pub(crate) fn infer_window(
    &self,
    pcm: &[f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<(String, Vec<parse::Segment>)> {
    let Some(prep) = self.prepare(pcm, language, hotwords)? else {
      return Ok((String::new(), Vec::new()));
    };
    let decoded = self.decode_prepared(prep)?;
    Ok(self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out))
  }

  /// Returns a [`Batched`] proof when the Qwen3 LM, audio encoder, and adaptor all run on GPU
  /// (never on the Neural Engine) with a head dim accepted by `batch_buffers_q8`.
  fn batched(&self) -> Option<Batched<'_>> {
    match &self.backend {
      Compute::Gpu(b) => match &b.1.encoder {
        EncoderSite::Gpu { encoder, adaptor }
          if self.cfg.text.head_dim.is_multiple_of(32) && self.cfg.text.head_dim <= 128 =>
        {
          Some(Batched { gpu: &b.0, encoder, adaptor, lm: &b.1.lm, arena: &b.1.arena })
        }
        EncoderSite::Gpu { .. } | EncoderSite::Ane(_) => None,
      },
      Compute::Cpu(_) => None,
    }
  }

  /// Whether this model runs batched GPU window decoding (GPU without ANE, and a head dim
  /// accepted by `batch_buffers_q8`).
  pub(crate) fn gpu_batched(&self) -> bool {
    self.batched().is_some()
  }

  /// KV-cache budget for batched decoding on the active backend, sized from reported dedicated
  /// VRAM when available so 4–6 GiB cards stay well within VRAM and 8+ GiB cards fill 8 lanes.
  fn kv_budget(&self) -> usize {
    match &self.backend {
      Compute::Gpu(b) => kv_budget_for_vram(b.0.vram_bytes()),
      _ => kv_budget_for_vram(crate::gpu::Vram::Unknown),
    }
  }

  /// Lanes that fit `cols` Q8_0 KV caches within the backend's KV budget, up to the backend's
  /// VRAM-scaled cap ([`MAX_LANES`] at most).
  fn lanes_for(&self, cols: usize) -> usize {
    let sc_pairs = (self.cfg.text.head_dim / 32).div_ceil(2);
    let per_lane = self.cfg.text.layers
      * self.cfg.text.kv_heads
      * cols
      * (2 * self.cfg.text.head_dim + 8 * sc_pairs);
    let max_lanes = match &self.backend {
      Compute::Gpu(b) => max_lanes_for_vram(b.0.vram_bytes()),
      // The ANE and CPU paths decode one window at a time; keep their old ceiling.
      _ => 8,
    };
    (self.kv_budget() / per_lane.max(1)).clamp(1, max_lanes)
  }

  /// Windows [`infer_windows`](Self::infer_windows) can decode together for a window of `samples`
  /// samples, at least 1: the lanes its expected context columns fit in the backend KV budget.
  pub(crate) fn batch_limit(
    &self,
    samples: usize,
    language: Option<&str>,
    hotwords: &[String],
  ) -> usize {
    if samples < HOP {
      return 1;
    }
    let samples = Samples::new(samples);
    let audio: usize = self.chunk_toks(samples).iter().sum();
    let suffix = self.prompt_suffix(language, hotwords);
    let plan = build_plan(&self.cfg, &self.prefix, &suffix, audio);
    if plan.prompt_len + MIN_GEN_RESERVE > self.max_ctx {
      return 1;
    }
    let budget = self.window_budget(samples, plan.prompt_len);
    let cols = (plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
    self.lanes_for(cols)
  }
}
